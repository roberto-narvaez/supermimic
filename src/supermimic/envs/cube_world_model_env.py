"""Differentiable world-model env for the OGBench single-cube task.

Exposes the interface the BPTT / actor-critic policy learners drive
(``sample_initial_states`` / ``reset`` / ``step`` plus ``dynamics``,
``representation`` and ``max_step_reward``) without the motion-tracking
machinery of :class:`supermimic.envs.world_model_env.WorldModelEnv`: start
states and goals come from the offline dataset, the reward is the dense
pick-and-place reward, and there is no failure termination (the demos never
terminate early).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.cube_layout import GOAL_DIM
from supermimic.cube_representation import REP_STATE_DIM, CubeRepresentation
from supermimic.utils.cube_reward import CubeRewardCfg, cube_reward_terms

if TYPE_CHECKING:
  from supermimic.cube_dataset import CubeOfflineDataset
  from supermimic.models import Dynamics


def cube_observation(
  representation: CubeRepresentation,
  rep_state: torch.Tensor,
  goal: torch.Tensor,
  last_action: torch.Tensor,
) -> torch.Tensor:
  """Policy input ``[rep_state, goal, goal - cube_pos, last_action]``.

  Shared by imagination and real-env deployment so both build it identically.
  """
  cube = representation.field(rep_state, "cube_pos")
  return torch.cat([rep_state, goal, goal - cube, last_action], dim=-1)


def _decay_grad(x: torch.Tensor, decay: float) -> torch.Tensor:
  """Identity forward; scales the gradient flowing back through ``x`` by ``decay``.

  Applied to the state carried between imagined steps, so a gradient that
  crosses k model steps is damped by ``decay**k`` and long chains through
  sharp contact dynamics cannot explode.
  """
  return x.detach() + decay * (x - x.detach())


def cube_observation_dim(num_actions: int) -> int:
  return REP_STATE_DIM + 2 * GOAL_DIM + num_actions


class CubeBCRegularizer:
  """Behaviour cloning on dataset actions, the anchor of offline training.

  The expert-only dataset never shows failed grasps or an empty closed
  gripper, so the world model cannot predict them and BPTT would exploit that
  (e.g. closing the gripper short of the cube and letting the model drag it).
  Pulling the actor toward the expert's actions keeps it where the model is
  accurate. Used as the policy learner's ``regularizer`` on the ``"bc"`` batch
  :meth:`CubeOfflineDataset.sample_starts` attaches, and alone for pretraining.
  """

  def __init__(self, representation: CubeRepresentation, weight: float) -> None:
    self.representation = representation
    self.weight = weight

  def loss(self, actor: nn.Module, bc: TensorDict) -> torch.Tensor:
    """Mean squared distance between the actor's and the expert's actions."""
    rep_state = self.representation.represent(bc["state"])
    obs = cube_observation(
      self.representation, rep_state, bc["goal"], bc["prev_action"]
    )
    action = actor(TensorDict({"actor": obs}, batch_size=obs.shape[:1]))
    return ((action - bc["action"]) ** 2).sum(-1).mean()

  def __call__(
    self, actor: nn.Module, start: TensorDict
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mse = self.loss(actor, start["bc"])
    return self.weight * mse, {"bc_mse": mse.detach()}


class CubeWorldModelEnv:
  """Imagination env: learned dynamics, dataset starts, dense cube reward."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: CubeRepresentation,
    dataset: CubeOfflineDataset,
    batch_size: int,
    reward_cfg: CubeRewardCfg,
    device: str = "cpu",
    with_bc: bool = False,
    grad_decay: float = 1.0,
  ) -> None:
    if not 0.0 < grad_decay <= 1.0:
      raise ValueError(f"grad_decay must be in (0, 1], got {grad_decay}")
    self.dynamics = dynamics
    self.representation = representation
    self.dataset = dataset
    self.num_envs = batch_size
    self.reward_cfg = reward_cfg
    self.device = device
    self.with_bc = with_bc
    self.grad_decay = grad_decay
    self._num_actions = dynamics.num_actions
    # Analytic per-step reward ceiling: positive weights, dt-scaled.
    self.max_step_reward = representation.dt * reward_cfg.positive_weight_sum()

  @property
  def num_actions(self) -> int:
    return self._num_actions

  @property
  def obs_dim(self) -> int:
    return cube_observation_dim(self._num_actions)

  def sample_initial_states(self) -> TensorDict:
    return self.dataset.sample_starts(self.num_envs, with_bc=self.with_bc)

  def observe_start(self, batch: TensorDict) -> TensorDict:
    """Observation of a start batch without touching the env state."""
    rep_state = self.representation.represent(batch["state"])
    obs = cube_observation(
      self.representation, rep_state, batch["goal"], batch["prev_action"]
    )
    return self._obs_td(obs)

  def reset(self, batch: TensorDict | None = None) -> TensorDict:
    if batch is None:
      batch = self.sample_initial_states()
    full_state = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_state).detach()
    self.rep_state = self.representation.represent(full_state).detach()
    self.last_actions = batch["prev_action"].detach()
    self.goal = batch["goal"].detach()
    self.sim_ctx = batch["sim_ctx"]
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    next_aux, next_rep = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx
    )
    terms = cube_reward_terms(
      self.representation,
      next_rep,
      self.goal,
      actions,
      self.last_actions,
      self.reward_cfg,
    )
    reward = self.representation.dt * torch.stack(list(terms.values())).sum(0)
    if self.grad_decay < 1.0:
      next_aux = _decay_grad(next_aux, self.grad_decay)
      next_rep = _decay_grad(next_rep, self.grad_decay)
    self.aux_state, self.rep_state, self.last_actions = next_aux, next_rep, actions
    return self.get_observations(), reward, torch.zeros_like(reward), terms

  def get_observations(self) -> TensorDict:
    obs = cube_observation(
      self.representation, self.rep_state, self.goal, self.last_actions
    )
    return self._obs_td(obs)

  def _obs_td(self, obs: torch.Tensor) -> TensorDict:
    # Every channel is observable, so the critic sees the actor's input.
    return TensorDict(
      {"actor": obs, "critic": obs}, batch_size=[obs.shape[0]], device=obs.device
    )
