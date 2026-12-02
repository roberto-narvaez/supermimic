import numpy as np
import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
  gae_returns,
)

NUM_ENVS = 2


class _DummyActor(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.zeros(()))

  def forward(self, obs: TensorDict) -> torch.Tensor:
    return obs["actor"] * self.weight


class _DummyRepresentation(nn.Module):
  dt = 1.0


class _TwoStepEnv:
  """Reward 1 per step; the first step terminates with probability 0.5."""

  num_envs = NUM_ENVS
  num_actions = 1
  max_step_reward = float("inf")

  def __init__(self):
    self.dynamics = nn.Linear(1, 1)
    self.representation = _DummyRepresentation()
    self.step_idx = 0

  def sample_initial_states(self) -> TensorDict:
    return TensorDict({}, batch_size=[NUM_ENVS])

  def reset(self, batch: TensorDict) -> TensorDict:
    del batch
    self.step_idx = 0
    return self._obs()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    rewards = 1.0 + actions.squeeze(-1)
    term_prob = torch.full((NUM_ENVS,), 0.5 if self.step_idx == 0 else 0.0)
    self.step_idx += 1
    return self._obs(), rewards, term_prob, {}

  def _obs(self) -> TensorDict:
    obs = {"actor": torch.zeros(NUM_ENVS, 1), "critic": torch.zeros(NUM_ENVS, 1)}
    return TensorDict(obs, batch_size=[NUM_ENVS])


class _ConstantCritic(nn.Module):
  def __init__(self, value: float):
    super().__init__()
    self.value = nn.Parameter(torch.tensor(value))

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return obs * 0.0 + self.value


def test_survival_masking_counts_current_transition_reward_before_done():
  learner = BpttPolicyLearner(
    _DummyActor(),
    _TwoStepEnv(),
    BpttPolicyLearnerCfg(horizon=2, gamma=1.0, survival_masking=True),
  )

  stats = learner.update()

  # Return 1 + (1 - 0.5) * 1, averaged over the horizon.
  assert stats["Policy/reward"].item() == pytest.approx(1.5 / 2)


def test_actor_critic_bootstraps_the_surviving_last_state():
  learner = ActorCriticPolicyLearner(
    _DummyActor(),
    _ConstantCritic(1.0),
    _TwoStepEnv(),
    ActorCriticPolicyLearnerCfg(horizon=2, gamma=0.99, survival_masking=True),
  )

  stats = learner.update()

  # Return 1 + 0.99 * 0.5 * 1, plus the value 1 discounted by 0.99^2 and by
  # survival 0.5, averaged over the horizon.
  assert stats["Policy/reward"].item() == pytest.approx((1.495 + 0.49005) / 2)
  assert torch.isfinite(stats["Policy/value_function"])


def test_regularizer_joins_the_actor_loss_and_reports_stats():
  def pull_weight_to_one(actor: nn.Module, start: TensorDict):
    assert start.batch_size == torch.Size([NUM_ENVS])
    gap = (actor.weight - 1.0) ** 2
    return 1e3 * gap, {"gap": gap.detach()}

  actor = _DummyActor()
  learner = BpttPolicyLearner(
    actor,
    _TwoStepEnv(),
    BpttPolicyLearnerCfg(horizon=2, gamma=1.0),
    regularizer=pull_weight_to_one,
  )

  stats = learner.update()

  # The rollout gradient is zero (actor input is zero), so only the
  # regularizer moves the weight, toward one.
  assert stats["Policy/gap"].item() == pytest.approx(1.0)
  assert 0.0 < actor.weight.item() < 1.0


class _SpikyEnv(_TwoStepEnv):
  """Reward ``-1e6 * action`` on a unit observation: a huge return gradient
  pushing the actor's weight down."""

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    obs, _, term_prob, info = super().step(actions)
    return obs, -1e6 * actions.squeeze(-1), torch.zeros_like(term_prob), info

  def _obs(self) -> TensorDict:
    obs = {"actor": torch.ones(NUM_ENVS, 1), "critic": torch.zeros(NUM_ENVS, 1)}
    return TensorDict(obs, batch_size=[NUM_ENVS])


def _pull_weight_up(actor: nn.Module, start: TensorDict):
  del start
  gap = (actor.weight - 1.0) ** 2
  return 1e3 * gap, {"gap": gap.detach()}


@pytest.mark.parametrize(
  ("clip", "skip", "weight_rises"),
  [(0.0, 0.0, False), (1.0, 0.0, True), (0.0, 10.0, True)],
)
def test_rollout_gradient_spike_cannot_scale_regularizer_away(clip, skip, weight_rises):
  actor = _DummyActor()
  learner = BpttPolicyLearner(
    actor,
    _SpikyEnv(),
    BpttPolicyLearnerCfg(
      horizon=2, gamma=1.0, rollout_grad_clip=clip, rollout_grad_skip=skip
    ),
    regularizer=_pull_weight_up,
  )

  stats = learner.update()

  # Under one global clip the spike dominates the step; clipping or skipping
  # the rollout gradient on its own lets the regularizer win.
  assert (actor.weight.item() > 0.0) is weight_rises
  assert stats["Policy/grad_norm"].item() > 1e5
  if skip:
    assert stats["Policy/rollout_skipped"].item() == 1.0


def test_relative_skip_follows_drift_and_drops_spikes():
  cfg = BpttPolicyLearnerCfg(
    rollout_grad_skip_ratio=20.0, rollout_grad_ema=0.5, rollout_grad_skip_warmup=3
  )
  learner = BpttPolicyLearner(_DummyActor(), _TwoStepEnv(), cfg)
  zero = torch.zeros(())

  def skip(norm: float) -> float:
    skipped, _ = learner._relative_skip(torch.tensor(norm), zero)
    return skipped.item()

  # Warmup: even a huge norm only feeds the mean.
  assert [skip(n) for n in (100.0, 100.0, 1e5)] == [0.0, 0.0, 0.0]
  for _ in range(20):  # the mean settles back near 100
    skip(100.0)
  mean_before = learner._log_norm_ema.exp().item()
  assert skip(1e5) == 1.0  # 1000x the mean: a spike
  assert learner._log_norm_ema.exp().item() == pytest.approx(mean_before)
  # Gradual drift to 1000 is followed, so it is never skipped.
  assert not any(skip(n) for n in np.geomspace(100.0, 1000.0, 30))
  assert learner._log_norm_ema.exp().item() > 500.0


def test_gae_returns_discount_by_soft_done():
  returns = gae_returns(
    values=torch.zeros(2, 1),
    last_value=torch.zeros(1),
    rewards=torch.ones(2, 1),
    dones=torch.tensor([[0.5], [0.0]]),
    gamma=0.99,
    lam=1.0,
  )

  assert torch.allclose(returns, torch.tensor([[1.495], [1.0]]))
