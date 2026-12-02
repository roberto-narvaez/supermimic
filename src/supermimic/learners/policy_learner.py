"""Policy learners using a differentiable world model."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)

ActorRegularizer = Callable[
  [nn.Module, TensorDict], tuple[torch.Tensor, dict[str, torch.Tensor]]
]
"""``(actor, start) -> (loss, stats)``: an extra actor loss on a rollout's start
batch (e.g. behaviour cloning on dataset actions), added to the rollout loss.
It runs inside the captured update, so it must read only ``start`` and the
actor's tensors."""


@dataclass
class BpttPolicyLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 1
  batch_size: int = 4096
  horizon: int = 32
  gamma: float = 1.0
  survival_masking: bool = True
  beta2: float = 0.95  # faster Adam EMA recovery after gradient spikes
  grad_clip_value: float = 0.1  # per-parameter gradient element clipping
  rollout_grad_clip: float = 0.0
  """Clip the rollout-return gradient to this norm on its own, before the
  regularizer's gradient joins it; otherwise one global clip of the summed
  gradient lets a spike in the return scale the regularizer away. 0 keeps the
  single global clip."""
  rollout_grad_skip: float = 0.0
  """Drop the rollout-return gradient of an update whose norm (before
  clipping) exceeds this, keeping the regularizer's; 0 disables. Spikes of
  backprop through a learned model point nowhere useful."""
  rollout_grad_skip_ratio: float = 0.0
  """Also drop the rollout-return gradient when its norm exceeds this multiple
  of a running geometric mean of recent kept norms; 0 disables. Unlike
  ``rollout_grad_skip`` it follows the norm's drift as the world model
  sharpens."""
  rollout_grad_ema: float = 0.99
  """Decay of the running mean of log rollout-gradient norms."""
  rollout_grad_skip_warmup: int = 50
  """Updates that only feed the running mean before relative skips start."""


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
  gamma: float = 0.99
  lam: float = 0.95


def gae_returns(
  values: torch.Tensor,
  last_value: torch.Tensor,
  rewards: torch.Tensor,
  dones: torch.Tensor,
  gamma: float,
  lam: float,
) -> torch.Tensor:
  """GAE returns ``A_t + V(s_t)`` of a time-major rollout. A soft done ``p_t``
  discounts the next state by ``(1 - p_t) * gamma``."""
  returns = torch.empty_like(values)
  advantage = 0.0
  next_value = last_value
  for t in reversed(range(values.shape[0])):
    not_done = 1.0 - dones[t]
    delta = rewards[t] + not_done * gamma * next_value - values[t]
    advantage = delta + not_done * gamma * lam * advantage
    returns[t] = advantage + values[t]
    next_value = values[t]
  return returns


class BpttPolicyLearner:
  """Policy Learner using direct Backpropagation Through Time (BPTT)."""

  def __init__(
    self,
    policy: nn.Module,
    wm_env: WorldModelEnv,
    cfg: BpttPolicyLearnerCfg,
    device: str = "cpu",
    regularizer: ActorRegularizer | None = None,
  ):
    self.actor = policy
    self.wm_env = wm_env
    self.cfg = cfg
    self.regularizer = regularizer
    self.actor_params = list(self.actor.parameters())
    self.actor_optimizers = build_optimizers(
      [self.actor], self.cfg.lr, betas=(0.9, self.cfg.beta2), device=device
    )
    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )
    # Running mean of log rollout-gradient norms (relative spike skipping),
    # updated in place inside the captured update.
    self._log_norm_ema = torch.zeros((), device=device)
    self._log_norm_count = torch.zeros((), device=device)
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def update(self) -> dict[str, torch.Tensor]:
    self.actor.train()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    starts = [self.wm_env.sample_initial_states() for _ in range(self.cfg.num_batches)]
    return self._captured_update(torch.stack(starts))

  def _update_from(self, starts: TensorDict) -> dict[str, torch.Tensor]:
    totals: dict[str, torch.Tensor] = {}
    for start in starts.unbind(0):
      for k, v in self._train_batch(start).items():
        totals[k] = totals[k] + v if k in totals else v
    n = self.cfg.num_batches
    reward = totals.pop("return") / self.cfg.horizon / n / self.wm_env.representation.dt
    return {"Policy/reward": reward} | {f"Policy/{k}": v / n for k, v in totals.items()}

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    """Imagine one rollout from ``start`` and take one actor step on its return."""
    cfg = self.cfg
    obs = self.wm_env.reset(start)
    ret, aux_loss, survival = 0.0, 0.0, 1.0
    rollout: list[TensorDict] = []
    for t in range(cfg.horizon):
      actions = self._rollout_actor(obs)
      next_obs, reward, term_prob, _ = self.wm_env.step(actions)
      step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      ret = ret + cfg.gamma**t * survival * reward
      aux_loss = aux_loss + getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
      if cfg.survival_masking:
        survival = survival * (1 - term_prob)
      obs = next_obs
    ret = ret + self._bootstrap(obs, survival, term_prob)
    loss = (-ret + aux_loss).mean()
    reg_loss: torch.Tensor | None = None
    reg_stats: dict[str, torch.Tensor] = {}
    if self.regularizer is not None:
      reg_loss, reg_stats = self.regularizer(self.actor, start)
    if (
      cfg.rollout_grad_clip > 0.0
      or cfg.rollout_grad_skip > 0.0
      or cfg.rollout_grad_skip_ratio > 0.0
    ):
      grad_norm, step_stats = self._separate_clip_step(loss, reg_loss)
    else:
      step_stats = {}
      if reg_loss is not None:
        loss = loss + reg_loss
      grad_norm = _optimize_step(
        self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value
      )
    return {
      "return": ret.mean().detach(),
      "grad_norm": grad_norm,
      **self._fit_critic(rollout, obs),
      **getattr(self.actor, "auxiliary_stats", lambda: {})(),
      **reg_stats,
      **step_stats,
    }

  def _separate_clip_step(
    self, rollout_loss: torch.Tensor, reg_loss: torch.Tensor | None
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Actor step with the rollout gradient clipped / skipped on its own.

    Branch-free so it stays capturable: a skipped rollout gradient is scaled
    by zero, and the regularizer's gradient is then added unscaled. Returns
    the rollout gradient's norm before clipping (comparable to ``grad_norm``
    of the single-clip step) and the skip indicator.
    """
    cfg = self.cfg
    params = self.actor_params

    def grads_of(loss: torch.Tensor) -> list[torch.Tensor]:
      grads = torch.autograd.grad(loss, params, allow_unused=True)
      return [
        torch.zeros_like(p) if g is None else g
        for p, g in zip(params, grads, strict=True)
      ]

    rollout_grads = grads_of(rollout_loss)
    rollout_norm = torch.linalg.vector_norm(
      torch.stack([torch.linalg.vector_norm(g) for g in rollout_grads])
    )
    scale = torch.ones_like(rollout_norm)
    if cfg.rollout_grad_clip > 0.0:
      scale = (cfg.rollout_grad_clip / (rollout_norm + 1e-6)).clamp(max=1.0)
    skipped = torch.zeros_like(rollout_norm)
    if cfg.rollout_grad_skip > 0.0:
      skipped = (rollout_norm > cfg.rollout_grad_skip).to(rollout_norm.dtype)
    stats: dict[str, torch.Tensor] = {}
    if cfg.rollout_grad_skip_ratio > 0.0:
      skipped, stats = self._relative_skip(rollout_norm.detach(), skipped)
    scale = scale * (1.0 - skipped)
    grads = [g * scale for g in rollout_grads]
    if reg_loss is not None:
      grads = [g + r for g, r in zip(grads, grads_of(reg_loss), strict=True)]
    _optimize_step(
      self.actor_optimizers,
      None,
      params,
      1.0,
      cfg.grad_clip_value,
      grads=grads,
    )
    return rollout_norm.detach(), {"rollout_skipped": skipped.detach(), **stats}

  def _relative_skip(
    self, norm: torch.Tensor, skipped: torch.Tensor
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Skip a norm above ``ratio`` times the running geometric mean; kept norms
    update the mean. Branch-free and in place so it stays capturable."""
    cfg = self.cfg
    log_norm = torch.log(norm.clamp(min=1e-12))
    count = self._log_norm_count
    ema = torch.where(count > 0, self._log_norm_ema, log_norm)
    armed = (count >= cfg.rollout_grad_skip_warmup).to(norm.dtype)
    spike = (log_norm > ema + math.log(cfg.rollout_grad_skip_ratio)).to(norm.dtype)
    skipped = torch.maximum(skipped, armed * spike)
    keep = 1.0 - skipped
    decay = cfg.rollout_grad_ema
    self._log_norm_ema.copy_(
      keep * (decay * ema + (1.0 - decay) * log_norm) + (1.0 - keep) * ema
    )
    self._log_norm_count.add_(1.0)
    return skipped, {"rollout_grad_norm_mean": torch.exp(self._log_norm_ema).detach()}

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor | float:
    """Value of the rollout's last state, discounted into its return."""
    del obs, survival, term_prob
    return 0.0

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    """Fit a critic to the rollout after the actor step."""
    del rollout, last_obs
    return {}

  def _graph_state(self) -> list[torch.Tensor]:
    """What the captured update reads that Python can rebind."""
    wm = self.wm_env
    modules = [self.actor, wm.dynamics, wm.representation]
    return graph_state(modules, self.actor_optimizers) + [
      self._log_norm_ema,
      self._log_norm_count,
    ]


class ActorCriticPolicyLearner(BpttPolicyLearner):
  """Actor-critic variant that adds a critic bootstrap and GAE critic update."""

  def __init__(
    self,
    policy: nn.Module,
    critic: nn.Module,
    wm_env: WorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    device: str = "cpu",
    regularizer: ActorRegularizer | None = None,
  ):
    super().__init__(policy, wm_env, cfg, device, regularizer)
    self.critic = critic
    self.critic_optimizers = build_optimizers([critic], self.cfg.lr, device=device)
    self._v_max = self.wm_env.max_step_reward / (1 - self.cfg.gamma)

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor:
    self.critic.requires_grad_(False)
    value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
    alive = survival if self.cfg.survival_masking else 1.0 - term_prob
    return self.cfg.gamma**self.cfg.horizon * value * alive

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    steps = torch.stack(rollout)
    with torch.no_grad():
      values = self.critic(steps["critic"])
      last_value = self.critic(last_obs["critic"])
    returns = gae_returns(
      values,
      last_value,
      steps["reward"].unsqueeze(-1),
      steps["done"].unsqueeze(-1),
      self.cfg.gamma,
      self.cfg.lam,
    ).clamp(max=self._v_max)
    obs, returns = steps["critic"].flatten(0, 1), returns.flatten(0, 1)
    perm = torch.randperm(len(returns) // 4 * 4, device=returns.device)
    self.critic.requires_grad_(True)
    losses = []
    for _ in range(5):
      for idx in perm.view(4, -1):
        loss = (returns[idx] - self.critic(obs[idx])).pow(2).mean()
        _optimize_step(
          self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0
        )
        losses.append(loss.detach())
    return {"value_function": torch.stack(losses).mean()}

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + graph_state([self.critic], self.critic_optimizers)
