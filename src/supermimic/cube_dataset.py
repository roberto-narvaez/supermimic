"""Offline transitions of the OGBench cube-single task, loaded from HDF5.

The file is a stable-worldmodel HDF5 export: one row per step, episodes stored
contiguously and indexed by ``ep_offset`` / ``ep_len``. Row ``t`` holds the
state at step ``t`` and the action applied there (NaN on an episode's final
row), which is the ``(state, action)`` pairing the world-model learner consumes.

The whole low-dimensional slice of the dataset lives on the training device;
pixels are never read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from tensordict import TensorDict

from supermimic.cube_layout import (
  FULL,
  FULL_STATE_DIM,
  NUM_ACTIONS,
  STATE_FIELDS,
  build_full_state,
)
from supermimic.cube_representation import (
  PREDICTION_DIM,
  SUPPORT_DIM,
  CubeRepresentation,
)

TARGET_FIELD = "privileged_target_block_pos"
REQUIRED_COLUMNS = (*STATE_FIELDS, "action", TARGET_FIELD, "ep_len")
"""Every column the loader reads (plus the optional ``ep_offset``)."""


@dataclass
class CubeDatasetCfg:
  path: str = ""
  """HDF5 file exported by stable-worldmodel (e.g. ``cube_expert_2.h5``)."""
  max_episodes: int | None = None
  """Load only the first N episodes (debugging / smoke tests)."""
  val_fraction: float = 0.02
  """Episodes held out from training to score the world model."""
  seed: int = 0
  """Seed of the train / validation episode split."""
  read_chunk_rows: int = 200_000


@dataclass
class CubeGoalCfg:
  """Mixture the imagined rollouts draw their goal from."""

  dataset_fraction: float = 0.5
  """Goal = the dataset's own target at the start step."""
  hindsight_fraction: float = 0.3
  """Goal = the cube's position at a later step of the same episode, put down on
  the table. The remaining share is uniform over the target region."""
  low: tuple[float, float] = (0.3, -0.3)
  """Target region lower xy corner (OGBench's target sampling bounds)."""
  high: tuple[float, float] = (0.55, 0.3)
  height: float = 0.02
  """Target height: the cube's centre resting on the table."""


class CubeOfflineDataset:
  """Device-resident offline buffer with episode-aware sampling."""

  def __init__(
    self, cfg: CubeDatasetCfg, goals: CubeGoalCfg, device: str = "cpu"
  ) -> None:
    if not cfg.path:
      raise ValueError("CubeDatasetCfg.path is required")
    path = Path(cfg.path).expanduser()
    if not path.is_file():
      raise FileNotFoundError(f"dataset not found: {path}")
    fractions = (goals.dataset_fraction, goals.hindsight_fraction)
    if min(fractions) < 0.0 or sum(fractions) > 1.0 + 1e-6:
      raise ValueError(f"goal fractions must be >= 0 and sum to <= 1, got {fractions}")
    self.cfg = cfg
    self.goals = goals
    self.device = device

    state, action, target, lengths = self._load(path, cfg)
    num_rows = state.shape[0]
    num_episodes = lengths.shape[0]
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])

    valid_action = ~np.isnan(action).any(-1)
    action = np.nan_to_num(action, nan=0.0)
    row_episode = np.repeat(np.arange(num_episodes), lengths)
    episode_first = offsets[row_episode]
    episode_last = (offsets + lengths - 1)[row_episode]
    prev_action = np.zeros_like(action)
    prev_action[1:] = action[:-1]
    prev_action[np.arange(num_rows) == episode_first] = 0.0

    rng = np.random.default_rng(cfg.seed)
    num_val = int(round(num_episodes * cfg.val_fraction))
    if cfg.val_fraction > 0.0 and num_episodes > 1:
      num_val = min(max(num_val, 1), num_episodes - 1)
    is_val_episode = np.zeros(num_episodes, dtype=bool)
    is_val_episode[rng.permutation(num_episodes)[:num_val]] = True

    def to_dev(x: np.ndarray) -> torch.Tensor:
      return torch.from_numpy(np.ascontiguousarray(x)).to(device)

    self.num_rows = num_rows
    self.num_episodes = num_episodes
    self.state = to_dev(state)
    self.action = to_dev(action)
    self.prev_action = to_dev(prev_action)
    self.target = to_dev(target)
    self.valid_action = to_dev(valid_action)
    self.episode_last = to_dev(episode_last)
    self.row_is_val = to_dev(is_val_episode[row_episode])
    self._goal_low = torch.tensor(goals.low, device=device, dtype=torch.float32)
    self._goal_high = torch.tensor(goals.high, device=device, dtype=torch.float32)
    # Policy starts / BC rows: training rows with a real action and a later step.
    self._start_rows = torch.nonzero(
      ~self.row_is_val
      & self.valid_action
      & (torch.arange(num_rows, device=device) < self.episode_last)
    ).squeeze(-1)
    self._window_rows: dict[tuple[int, bool], torch.Tensor] = {}
    print(
      f"[INFO] Cube dataset: {num_episodes} episodes, {num_rows} rows "
      f"({num_val} validation episodes) from {path}"
    )

  @staticmethod
  def _load(
    path: Path, cfg: CubeDatasetCfg
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
      missing = [k for k in REQUIRED_COLUMNS if k not in f]
      if missing:
        raise KeyError(f"{path} lacks columns {missing}")
      lengths = f["ep_len"][:].astype(np.int64)
      offsets = (
        f["ep_offset"][:].astype(np.int64)
        if "ep_offset" in f
        else np.concatenate([[0], np.cumsum(lengths)[:-1]])
      )
      if cfg.max_episodes is not None:
        lengths, offsets = lengths[: cfg.max_episodes], offsets[: cfg.max_episodes]
      expected = np.concatenate([[0], np.cumsum(lengths)[:-1]])
      if not np.array_equal(offsets, expected):
        raise ValueError("episodes must be stored contiguously from row 0")
      num_rows = int(lengths.sum())
      if f["action"].shape[-1] != NUM_ACTIONS:
        raise ValueError(f"expected {NUM_ACTIONS}-D actions, got {f['action'].shape}")

      state = np.empty((num_rows, FULL_STATE_DIM), dtype=np.float32)
      action = np.empty((num_rows, NUM_ACTIONS), dtype=np.float32)
      target = np.empty((num_rows, 3), dtype=np.float32)
      for lo in range(0, num_rows, cfg.read_chunk_rows):
        hi = min(lo + cfg.read_chunk_rows, num_rows)
        state[lo:hi] = build_full_state({k: f[k][lo:hi] for k in STATE_FIELDS})
        action[lo:hi] = f["action"][lo:hi]
        target[lo:hi] = f[TARGET_FIELD][lo:hi]
    return state, action, target, lengths

  # ------------------------------------------------------------------
  # World-model windows
  # ------------------------------------------------------------------

  def _window_starts(self, length: int, val: bool) -> torch.Tensor:
    """Rows starting an in-episode window whose first ``length - 1`` actions
    are real (the window's last action is never consumed)."""
    key = (length, val)
    if key not in self._window_rows:
      rows = torch.arange(self.num_rows, device=self.device)
      invalid = torch.cat(
        [
          torch.zeros(1, dtype=torch.long, device=self.device),
          (~self.valid_action).long().cumsum(0),
        ]
      )
      end = rows + length - 1
      in_episode = end <= self.episode_last
      end_c = end.clamp(max=self.num_rows - 1)
      actions_ok = invalid[end_c] - invalid[rows] == 0
      split_ok = self.row_is_val if val else ~self.row_is_val
      starts = torch.nonzero(in_episode & actions_ok & split_ok).squeeze(-1)
      if starts.numel() == 0:
        split = "validation" if val else "training"
        raise RuntimeError(f"no {split} windows of length {length}")
      self._window_rows[key] = starts
    return self._window_rows[key]

  def sample_windows(
    self, length: int, batch_size: int, val: bool = False
  ) -> TensorDict:
    """``(B, L)`` windows of ``state`` / ``action`` / ``sim_ctx`` for the WM learner."""
    starts = self._window_starts(length, val)
    pick = starts[torch.randint(starts.numel(), (batch_size,), device=self.device)]
    rows = pick[:, None] + torch.arange(length, device=self.device)
    return TensorDict(
      {
        "state": self.state[rows],
        "action": self.action[rows],
        "sim_ctx": self.state.new_zeros(batch_size, length, 0),
      },
      batch_size=[batch_size, length],
      device=self.device,
    )

  @property
  def has_validation(self) -> bool:
    return bool(self.row_is_val.any())

  # ------------------------------------------------------------------
  # Policy starts and goals
  # ------------------------------------------------------------------

  def _random_start_rows(self, batch_size: int) -> torch.Tensor:
    pick = torch.randint(self._start_rows.numel(), (batch_size,), device=self.device)
    return self._start_rows[pick]

  def sample_starts(self, batch_size: int, with_bc: bool = False) -> TensorDict:
    """Imagination start states with a sampled goal each.

    ``with_bc`` attaches an independent :meth:`sample_bc` batch of the same size
    under ``"bc"`` for the policy's behaviour-cloning regularizer.
    """
    rows = self._random_start_rows(batch_size)
    td = TensorDict(
      {
        "state": self.state[rows],
        "prev_action": self.prev_action[rows],
        "goal": self.sample_goals(rows),
        "sim_ctx": self.state.new_zeros(batch_size, 0),
      },
      batch_size=[batch_size],
      device=self.device,
    )
    if with_bc:
      td["bc"] = self.sample_bc(batch_size)
    return td

  def sample_bc(self, batch_size: int) -> TensorDict:
    """Training ``(state, prev_action, goal, action)`` with the expert's action
    and the dataset target it was pursuing as the goal."""
    rows = self._random_start_rows(batch_size)
    return TensorDict(
      {
        "state": self.state[rows],
        "prev_action": self.prev_action[rows],
        "goal": self.target[rows],
        "action": self.action[rows],
      },
      batch_size=[batch_size],
      device=self.device,
    )

  def sample_goals(self, rows: torch.Tensor) -> torch.Tensor:
    batch = rows.shape[0]
    cfg = self.goals
    height = torch.full((batch, 1), cfg.height, device=self.device)

    # Hindsight: a uniformly drawn later step of the same episode.
    span = (self.episode_last[rows] - rows).clamp(min=1)
    later = rows + 1 + (torch.rand(batch, device=self.device) * span).long()
    later = torch.minimum(later, self.episode_last[rows])
    cube_xy = self.state[later][:, FULL["cube_pos"]][:, :2]
    hindsight = torch.cat(
      [torch.maximum(torch.minimum(cube_xy, self._goal_high), self._goal_low), height],
      dim=-1,
    )

    uniform_xy = self._goal_low + torch.rand(batch, 2, device=self.device) * (
      self._goal_high - self._goal_low
    )
    uniform = torch.cat([uniform_xy, height], dim=-1)

    u = torch.rand(batch, 1, device=self.device)
    use_dataset = u < cfg.dataset_fraction
    use_hindsight = u < cfg.dataset_fraction + cfg.hindsight_fraction
    return torch.where(
      use_dataset, self.target[rows], torch.where(use_hindsight, hindsight, uniform)
    )

  # ------------------------------------------------------------------
  # Statistics
  # ------------------------------------------------------------------

  def normalization_batch(self, num_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random training ``(state, action)`` rows with real actions."""
    rows = torch.nonzero(self.valid_action & ~self.row_is_val).squeeze(-1)
    pick = rows[
      torch.randint(rows.numel(), (min(num_samples, rows.numel()),), device=self.device)
    ]
    return self.state[pick], self.action[pick]

  @torch.no_grad()
  def statistics(
    self,
    representation: CubeRepresentation,
    delta_floor: float = 1e-3,
    chunk_rows: int = 500_000,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel std of one-step residuals and the min / max of the support
    channels, both over the training episodes."""
    total = torch.zeros(PREDICTION_DIM, dtype=torch.float64, device=self.device)
    total_sq = torch.zeros_like(total)
    count = 0
    low = torch.full((SUPPORT_DIM,), float("inf"), device=self.device)
    high = torch.full((SUPPORT_DIM,), -float("inf"), device=self.device)
    train_rows = ~self.row_is_val
    for lo in range(0, self.num_rows, chunk_rows):
      hi = min(lo + chunk_rows, self.num_rows)
      rows = torch.arange(lo, hi, device=self.device)
      keep = train_rows[rows]
      support = representation.support(representation.represent(self.state[rows[keep]]))
      if support.numel():
        low = torch.minimum(low, support.amin(0))
        high = torch.maximum(high, support.amax(0))
      pairs = rows[keep & (rows < self.episode_last[rows])]
      if pairs.numel() == 0:
        continue
      delta = representation.prediction_targets(
        self.state[pairs], self.state[pairs + 1]
      ).double()
      total += delta.sum(0)
      total_sq += (delta**2).sum(0)
      count += pairs.numel()
    if count < 2:
      raise RuntimeError("not enough training transitions for statistics")
    mean = total / count
    std = (total_sq / count - mean**2).clamp(min=0.0).sqrt()
    return std.float().clamp(min=delta_floor), torch.stack([low, high])
