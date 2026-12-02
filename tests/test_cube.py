import math

import h5py
import numpy as np
import pytest
import torch

from supermimic.cube_dataset import CubeDatasetCfg, CubeGoalCfg, CubeOfflineDataset
from supermimic.cube_layout import (
  FULL,
  FULL_STATE_DIM,
  STATE_FIELDS,
  build_full_state,
  fields_from_info,
)
from supermimic.cube_representation import PREDICTION_DIM, CubeRepresentation
from supermimic.envs.cube_world_model_env import _decay_grad, cube_observation
from supermimic.runners.cube_exporter import export_cube_policy_onnx
from supermimic.runners.cube_runner import (
  CubeRunner,
  CubeRunnerCfg,
  build_cube_models,
  load_checkpoint,
)
from supermimic.utils.cube_reward import CubeRewardCfg, cube_reward_terms, cube_success

EPISODES = 6
LENGTH = 12


def _random_quat(rng: np.random.Generator, n: int) -> np.ndarray:
  q = rng.normal(size=(n, 4))
  return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _write_dataset(path, episodes: int = EPISODES, length: int = LENGTH) -> dict:
  """Synthetic stable-worldmodel export; ``proprio_gripper_vel`` holds the row id."""
  rng = np.random.default_rng(0)
  n = episodes * length
  qpos = rng.normal(size=(n, 21)) * 0.1
  qpos[:, 14:17] = [0.4, 0.0, 0.02] + rng.normal(size=(n, 3)) * 0.05
  qpos[:, 17:21] = _random_quat(rng, n)
  action = rng.uniform(-1, 1, size=(n, 5))
  action[length - 1 :: length] = np.nan
  target = np.repeat(
    np.stack(
      [
        rng.uniform(0.3, 0.55, episodes),
        rng.uniform(-0.3, 0.3, episodes),
        np.full(episodes, 0.02),
      ],
      -1,
    ),
    length,
    axis=0,
  )
  columns = {
    "qpos": qpos,
    "qvel": rng.normal(size=(n, 20)) * 0.1,
    "proprio_effector_pos": rng.normal(size=(n, 3)) * 0.05 + [0.4, 0.0, 0.1],
    "proprio_effector_yaw": rng.uniform(-math.pi, math.pi, size=(n, 1)),
    "proprio_gripper_opening": rng.uniform(0, 0.58, size=(n, 1)),
    "proprio_gripper_vel": np.arange(n, dtype=np.float64)[:, None],
    "proprio_gripper_contact": rng.integers(0, 2, size=(n, 1)).astype(np.float64),
    "action": action.astype(np.float32),
    "privileged_target_block_pos": target,
    "success": np.zeros(n, dtype=bool),
    "ep_len": np.full(episodes, length, dtype=np.int32),
    "ep_offset": np.arange(episodes, dtype=np.int64) * length,
  }
  with h5py.File(path, "w") as f:
    for name, value in columns.items():
      f.create_dataset(name, data=value)
  return columns


@pytest.fixture
def dataset_path(tmp_path):
  path = tmp_path / "cube.h5"
  _write_dataset(path)
  return path


def _dataset(path, goals: CubeGoalCfg | None = None, **kwargs) -> CubeOfflineDataset:
  cfg = CubeDatasetCfg(
    path=str(path), val_fraction=kwargs.pop("val_fraction", 0.2), **kwargs
  )
  return CubeOfflineDataset(cfg, goals or CubeGoalCfg())


def _row_ids(state: torch.Tensor) -> torch.Tensor:
  return state[..., FULL["gripper_vel"]].squeeze(-1).long()


# ---------------------------------------------------------------------------
# Representation
# ---------------------------------------------------------------------------


def _random_full_states(n: int, seed: int = 0) -> torch.Tensor:
  rng = np.random.default_rng(seed)
  state = rng.normal(size=(n, FULL_STATE_DIM))
  state[:, FULL["effector_yaw"]] = rng.uniform(-math.pi, math.pi, size=(n, 1))
  state[:, FULL["gripper_contact"]] = rng.integers(0, 2, size=(n, 1))
  state[:, FULL["cube_quat"]] = _random_quat(rng, n)
  return torch.tensor(state, dtype=torch.float32)


def test_prediction_targets_invert_apply_prediction():
  rep = CubeRepresentation(dt=0.05)
  rep.delta_scale.copy_(torch.linspace(0.01, 2.0, PREDICTION_DIM))
  # Small steps so the cube's rotation stays well inside the rotation-vector chart.
  state = _random_full_states(64)
  nxt = state + 0.05 * _random_full_states(64, seed=1)
  nxt[:, FULL["effector_yaw"]] = (
    torch.remainder(state[:, FULL["effector_yaw"]] + 0.3 + math.pi, 2 * math.pi)
    - math.pi
  )
  nxt[:, FULL["gripper_contact"]] = 1.0 - state[:, FULL["gripper_contact"]]
  nxt[:, FULL["cube_quat"]] = torch.nn.functional.normalize(
    nxt[:, FULL["cube_quat"]], dim=-1
  )
  targets = rep.prediction_targets(state, nxt)
  aux, rep_state = rep.apply_prediction(
    rep.extract_aux_state(state), rep.represent(state), targets / rep.delta_scale, 0.05
  )
  torch.testing.assert_close(rep_state, rep.represent(nxt), atol=2e-5, rtol=0)
  torch.testing.assert_close(
    rep.reconstruct_full_state(aux, rep_state)[:, FULL["cube_pos"]],
    nxt[:, FULL["cube_pos"]],
  )


def test_zero_prediction_keeps_state():
  rep = CubeRepresentation(dt=0.05)
  state = _random_full_states(16)
  rep_state = rep.represent(state)
  _, nxt = rep.apply_prediction(
    rep.extract_aux_state(state), rep_state, torch.zeros(16, PREDICTION_DIM), 0.05
  )
  torch.testing.assert_close(nxt, rep_state, atol=1e-5, rtol=0)


def test_loss_blocks_follow_config_order():
  rep = CubeRepresentation(dt=0.05)
  state = _random_full_states(4)
  blocks = rep.loss_blocks(rep.represent(state), rep.extract_aux_state(state))
  assert list(blocks) == list(rep.LOSS_WEIGHT_CONFIG)


def test_build_full_state_single_step_matches_batch(dataset_path):
  with h5py.File(dataset_path, "r") as f:
    batch = build_full_state({k: f[k][:3] for k in STATE_FIELDS})
    single = build_full_state({k: f[k][1] for k in STATE_FIELDS})
  np.testing.assert_array_equal(single, batch[1])


def test_env_info_keys_map_to_dataset_columns(dataset_path):
  with h5py.File(dataset_path, "r") as f:
    row = {k: f[k][2] for k in STATE_FIELDS}
  info = {k.replace("proprio_", "proprio/"): v for k, v in row.items()}
  info["privileged/target_block_pos"] = np.zeros(3)
  np.testing.assert_array_equal(
    build_full_state(fields_from_info(info)), build_full_state(row)
  )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def test_windows_stay_in_episode_with_real_actions(dataset_path):
  torch.manual_seed(0)
  columns = _write_dataset(dataset_path)
  ds = _dataset(dataset_path)
  td = ds.sample_windows(5, 400)
  rows = _row_ids(td["state"])
  assert (rows.diff(dim=1) == 1).all()
  assert (rows // LENGTH == rows[:, :1] // LENGTH).all()
  # The first L-1 actions of a window are the dataset's, never the NaN tail.
  expected = torch.from_numpy(columns["action"])[rows[:, :-1]]
  assert torch.isfinite(expected).all()
  torch.testing.assert_close(td["action"][:, :-1], expected)
  assert not ds.row_is_val[rows].any()


def test_validation_split_is_disjoint(dataset_path):
  torch.manual_seed(0)
  ds = _dataset(dataset_path)
  val_rows = _row_ids(ds.sample_windows(5, 200, val=True)["state"])
  assert ds.row_is_val[val_rows].all()
  assert ds.has_validation
  start_rows = _row_ids(ds.sample_starts(400)["state"])
  assert not ds.row_is_val[start_rows].any()


def test_starts_prev_action_and_dataset_goal(dataset_path):
  torch.manual_seed(0)
  columns = _write_dataset(dataset_path)
  ds = _dataset(dataset_path, CubeGoalCfg(dataset_fraction=1.0, hindsight_fraction=0.0))
  td = ds.sample_starts(400)
  rows = _row_ids(td["state"])
  first = rows % LENGTH == 0
  assert first.any() and (~first).any()
  assert (td["prev_action"][first] == 0).all()
  prev = torch.from_numpy(columns["action"])[rows[~first] - 1]
  torch.testing.assert_close(td["prev_action"][~first], prev)
  target = torch.from_numpy(columns["privileged_target_block_pos"]).float()[rows]
  torch.testing.assert_close(td["goal"], target)
  assert (rows % LENGTH < LENGTH - 1).all()
  assert "bc" not in td.keys()


def test_bc_batch_pairs_expert_action_with_dataset_goal(dataset_path):
  torch.manual_seed(0)
  columns = _write_dataset(dataset_path)
  ds = _dataset(dataset_path)
  bc = ds.sample_starts(300, with_bc=True)["bc"]
  rows = _row_ids(bc["state"])
  assert not ds.row_is_val[rows].any()
  action = torch.from_numpy(columns["action"])[rows]
  assert torch.isfinite(action).all()
  torch.testing.assert_close(bc["action"], action)
  target = torch.from_numpy(columns["privileged_target_block_pos"]).float()[rows]
  torch.testing.assert_close(bc["goal"], target)
  torch.testing.assert_close(bc["prev_action"], ds.prev_action[rows])


@pytest.mark.parametrize("fractions", [(0.0, 1.0), (0.0, 0.0)])
def test_relabelled_goals_rest_on_table_in_region(dataset_path, fractions):
  torch.manual_seed(0)
  goals = CubeGoalCfg(dataset_fraction=fractions[0], hindsight_fraction=fractions[1])
  ds = _dataset(dataset_path, goals)
  goal = ds.sample_starts(500)["goal"]
  low, high = torch.tensor(goals.low), torch.tensor(goals.high)
  assert ((goal[:, :2] >= low) & (goal[:, :2] <= high)).all()
  assert (goal[:, 2] == goals.height).all()


def test_hindsight_goal_comes_from_a_later_step(dataset_path):
  torch.manual_seed(0)
  goals = CubeGoalCfg(
    dataset_fraction=0.0, hindsight_fraction=1.0, low=(-10.0, -10.0), high=(10.0, 10.0)
  )
  ds = _dataset(dataset_path, goals)
  rows = ds._start_rows
  goal = ds.sample_goals(rows)
  cube_xy = ds.state[:, FULL["cube_pos"]][:, :2]
  for row, g in zip(rows.tolist(), goal, strict=True):
    last = (row // LENGTH + 1) * LENGTH - 1
    later = cube_xy[row + 1 : last + 1]
    assert ((later - g[:2]).abs().amax(-1) < 1e-6).any()


def test_statistics_are_positive_and_ordered(dataset_path):
  ds = _dataset(dataset_path)
  delta, bounds = ds.statistics(CubeRepresentation(dt=0.05), delta_floor=1e-3)
  assert delta.shape == (PREDICTION_DIM,) and (delta >= 1e-3).all()
  assert (bounds[0] <= bounds[1]).all() and torch.isfinite(bounds).all()


def test_bad_goal_fractions_rejected(dataset_path):
  with pytest.raises(ValueError):
    _dataset(dataset_path, CubeGoalCfg(dataset_fraction=0.8, hindsight_fraction=0.5))


def test_stripped_dataset_loads_identically(dataset_path, tmp_path):
  from supermimic.scripts.strip_cube_dataset import strip

  stripped = tmp_path / "lowdim.h5"
  strip(dataset_path, stripped, chunk_rows=7)
  with h5py.File(stripped, "r") as f:
    assert "success" not in f and "ep_offset" in f
  full, small = _dataset(dataset_path), _dataset(stripped)
  for name in ("state", "action", "prev_action", "target", "row_is_val"):
    torch.testing.assert_close(getattr(small, name), getattr(full, name))


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


def _scene(cube, effector, opening):
  state = torch.zeros(len(cube), FULL_STATE_DIM)
  state[:, FULL["cube_pos"]] = torch.tensor(cube)
  state[:, FULL["effector_pos"]] = torch.tensor(effector)
  state[:, FULL["gripper_opening"]] = torch.tensor(opening)[:, None]
  state[:, FULL["cube_quat"]] = torch.tensor([1.0, 0.0, 0.0, 0.0])
  return state


def _reward(rep, rep_state, goal, cfg):
  action = torch.zeros(rep_state.shape[0], 5)
  terms = cube_reward_terms(rep, rep_state, goal, action, action, cfg)
  return rep.dt * torch.stack(list(terms.values())).sum(0)


def test_reward_prefers_cube_released_at_goal():
  rep, cfg = CubeRepresentation(dt=0.05), CubeRewardCfg()
  goal = torch.tensor([[0.45, 0.1, 0.02]]).repeat(3, 1)
  state = _scene(
    cube=[[0.45, 0.1, 0.02], [0.45, 0.1, 0.02], [0.35, -0.1, 0.02]],
    effector=[[0.45, 0.1, 0.04]] * 2 + [[0.5, 0.2, 0.2]],
    opening=[0.0, 0.56, 0.0],
  )
  rep_state = rep.represent(state)
  reward = _reward(rep, rep_state, goal, cfg)
  assert reward[0] > reward[1] > reward[2]
  assert cube_success(rep_state, goal, cfg).tolist() == [True, True, False]
  assert (reward <= rep.dt * cfg.positive_weight_sum()).all()


def test_reward_gradient_pulls_cube_to_goal_from_afar():
  rep, cfg = CubeRepresentation(dt=0.05), CubeRewardCfg()
  goal = torch.tensor([[0.45, 0.1, 0.02]])
  rep_state = rep.represent(
    _scene([[0.45, -0.1, 0.02]], [[0.45, -0.1, 0.04]], [0.56])
  ).requires_grad_(True)
  _reward(rep, rep_state, goal, cfg).sum().backward()
  grad = rep.field(rep_state.grad, "cube_pos")[0]
  assert torch.isfinite(rep_state.grad).all()
  assert grad[1] > 0  # +y moves the cube toward the goal


def test_support_penalty_only_outside_bounds():
  rep, cfg = CubeRepresentation(dt=0.05), CubeRewardCfg()
  inside = rep.represent(_scene([[0.45, 0.0, 0.02]], [[0.45, 0.0, 0.1]], [0.0]))
  support = rep.support(inside)[0]
  rep.set_statistics(rep.delta_scale, torch.stack([support - 0.1, support + 0.1]))
  zero = torch.zeros(1, 5)
  goal = torch.tensor([[0.45, 0.0, 0.02]])
  assert cube_reward_terms(rep, inside, goal, zero, zero, cfg)["support"].item() == 0.0
  outside = rep.represent(_scene([[0.45, 0.0, 0.02]], [[0.45, 0.0, 0.5]], [0.0]))
  penalty = cube_reward_terms(rep, outside, goal, zero, zero, cfg)["support"].item()
  assert penalty == pytest.approx(-cfg.support_weight * 0.3, rel=1e-4)


# ---------------------------------------------------------------------------
# Runner (eager: compile disabled to keep the test fast)
# ---------------------------------------------------------------------------


def _runner_cfg(path) -> CubeRunnerCfg:
  cfg = CubeRunnerCfg(
    dataset=CubeDatasetCfg(path=str(path), val_fraction=0.2),
    max_iterations=3,
    wm_warmup_iterations=1,
    log_interval=1,
    save_interval=2,
    eval_batch_size=8,
    eval_horizon=4,
    normalization_samples=64,
    dynamics_hidden_dims=(32, 32),
    actor_hidden_dims=(32,),
    critic_hidden_dims=(16,),
  )
  cfg.wm.batch_size, cfg.wm.num_batches, cfg.wm.horizon = 8, 2, 4
  cfg.policy.batch_size, cfg.policy.horizon = 16, 4
  return cfg


@pytest.fixture
def eager(monkeypatch):
  monkeypatch.setattr(torch._dynamo.config, "disable", True)


def test_runner_updates_and_checkpoint_roundtrip(dataset_path, tmp_path, eager):
  torch.manual_seed(0)
  cfg = _runner_cfg(dataset_path)
  runner = CubeRunner(cfg, device="cpu")
  wm_logs = runner.wm_learner.update(
    runner.dataset.sample_windows(cfg.wm.horizon, cfg.wm.batch_size) for _ in range(2)
  )
  policy_logs = runner.policy_learner.update()
  assert all(torch.isfinite(v).all() for v in (wm_logs | policy_logs).values())
  assert "Policy/bc_mse" in policy_logs
  metrics = runner.evaluate()
  assert {"Imagined/success_final", "Reward/goal_fine"} <= metrics.keys()
  assert any(k.startswith("WM/val_cube_pos_err") for k in metrics)
  assert all(math.isfinite(v) for v in metrics.values())

  obs = runner.eval_env.reset()
  action = runner.actor(obs)
  assert action.abs().max() <= 1.0

  runner.save(tmp_path)
  assert (tmp_path / "policy.onnx").is_file()
  fresh = build_cube_models(cfg, "cpu")
  load_checkpoint(fresh, tmp_path, "cpu")
  torch.testing.assert_close(fresh.actor(obs), action)
  torch.testing.assert_close(
    fresh.representation.delta_scale, runner.representation.delta_scale
  )
  start = runner.dataset.sample_starts(4)
  state, act = start["state"], start["prev_action"]
  rep_state = runner.representation.represent(state)
  aux = runner.representation.extract_aux_state(state)
  torch.testing.assert_close(
    fresh.dynamics(rep_state, act, aux, start["sim_ctx"]),
    runner.dynamics(rep_state, act, aux, start["sim_ctx"]),
  )


def test_runner_run_writes_checkpoints(dataset_path, tmp_path, monkeypatch, eager):
  torch.manual_seed(0)
  monkeypatch.setenv("WANDB_MODE", "disabled")
  monkeypatch.chdir(tmp_path)
  log_dir = CubeRunner(_runner_cfg(dataset_path), device="cpu").run()
  for name in ("world_model.pt", "actor.pt", "critic.pt", "policy.onnx", "config.json"):
    assert (tmp_path / log_dir / name).is_file()
  # max_iterations=3, save_interval=2: the only save is iteration 2 (also the last).
  history = sorted(p.name for p in (tmp_path / log_dir / "policies").iterdir())
  assert history == ["policy_0000002.onnx"]


def test_bc_pretraining_fits_dataset_actions(dataset_path, eager):
  torch.manual_seed(0)
  cfg = _runner_cfg(dataset_path)
  cfg.bc_pretrain_batch_size = 32
  cfg.policy.lr = 1e-2
  runner = CubeRunner(cfg, device="cpu")
  fixed = runner.dataset.sample_bc(64)
  before = runner.bc.loss(runner.actor, fixed).item()
  for _ in range(60):
    stats = runner.bc_pretrain_step()
  assert torch.isfinite(stats["Policy/bc_mse"])
  assert runner.bc.loss(runner.actor, fixed).item() < 0.5 * before


def test_bc_weight_zero_disables_regularizer(dataset_path, eager):
  torch.manual_seed(0)
  cfg = _runner_cfg(dataset_path)
  cfg.bc_weight = 0.0
  runner = CubeRunner(cfg, device="cpu")
  assert runner.policy_learner.regularizer is None
  assert "bc" not in runner.wm_env.sample_initial_states().keys()
  assert "Policy/bc_mse" not in runner.policy_learner.update()


def test_decay_grad_keeps_values_and_damps_each_step():
  x = torch.randn(4, 3, requires_grad=True)
  y = x
  for _ in range(3):
    y = _decay_grad(y, 0.5)
  torch.testing.assert_close(y, x)
  y.sum().backward()
  torch.testing.assert_close(x.grad, torch.full_like(x, 0.5**3))


def test_policy_guard_rolls_back_in_place(dataset_path, eager):
  torch.manual_seed(0)
  cfg = _runner_cfg(dataset_path)
  cfg.rollback_bc_mse, cfg.snapshot_bc_mse, cfg.snapshot_interval = 1.0, 0.4, 10
  runner = CubeRunner(cfg, device="cpu")
  runner.policy_learner.update()  # creates the optimizer state
  weight = next(runner.actor.parameters())
  address, healthy = weight.data_ptr(), weight.detach().clone()

  runner.guard_policy(5, {"Policy/bc_mse": torch.tensor(0.2)})
  with torch.no_grad():
    weight.add_(1.0)
  runner.guard_policy(8, {"Policy/bc_mse": torch.tensor(0.3)})  # too soon
  runner.guard_policy(9, {"Policy/bc_mse": torch.tensor(2.0)})

  assert runner.rollbacks == 1
  assert weight.data_ptr() == address
  torch.testing.assert_close(weight.detach(), healthy)
  runner.guard_policy(20, {"Policy/bc_mse": torch.tensor(0.5)})  # not healthy
  assert runner._last_snapshot == 5


def test_viewer_reward_matches_training_reward():
  from dataclasses import asdict

  from supermimic.scripts.play_cube import reward_terms

  torch.manual_seed(0)
  rep, cfg = CubeRepresentation(dt=0.05), CubeRewardCfg()
  state = _random_full_states(16) * 0.1
  state[:, FULL["cube_pos"]] += torch.tensor([0.42, 0.0, 0.03])
  state[:, FULL["effector_pos"]] += torch.tensor([0.42, 0.0, 0.05])
  state[:, FULL["gripper_opening"]] = torch.rand(16, 1) * 0.58
  goal = state[:, FULL["cube_pos"]] + torch.randn(16, 3) * 0.03
  action, prev = torch.rand(16, 5) * 2 - 1, torch.rand(16, 5) * 2 - 1
  support = rep.support(rep.represent(state))
  bounds = torch.stack([support.mean(0) - 0.05, support.mean(0) + 0.05])
  rep.set_statistics(rep.delta_scale, bounds)

  expected = cube_reward_terms(rep, rep.represent(state), goal, action, prev, cfg)
  for i in range(16):
    got = reward_terms(
      state[i].numpy(),
      goal[i].numpy(),
      action[i].numpy(),
      prev[i].numpy(),
      asdict(cfg),
      bounds.numpy(),
    )
    assert list(got) == list(expected)
    for name, value in got.items():
      assert value == pytest.approx(expected[name][i].item(), rel=1e-4, abs=1e-6)
  assert any(expected["support"] < 0)


def test_onnx_policy_matches_actor(tmp_path):
  from onnx.reference import ReferenceEvaluator

  torch.manual_seed(0)
  models = build_cube_models(_runner_cfg("unused.h5"), "cpu")
  models.actor.obs_normalizer._mean.normal_()
  path = export_cube_policy_onnx(
    models.representation, models.actor, tmp_path / "policy.onnx"
  )
  state = _random_full_states(5)
  goal, prev = torch.randn(5, 3), torch.rand(5, 5) * 2 - 1
  rep_state = models.representation.represent(state)
  expected = models.actor.act(
    cube_observation(models.representation, rep_state, goal, prev)
  )
  inputs = {"state": state.numpy(), "goal": goal.numpy(), "prev_action": prev.numpy()}
  (actual,) = ReferenceEvaluator(str(path)).run(None, inputs)
  np.testing.assert_allclose(actual, expected.detach().numpy(), atol=1e-5)
