"""Offline SuperMimic runner for the OGBench single-cube task.

There is no simulator in the loop: the world model fits the dataset's
transitions and the policy learns by backpropagating the dense cube reward
through imagined rollouts that start from dataset states. Each iteration takes
one world-model update and, after ``wm_warmup_iterations``, one policy update
(before that, one behaviour-cloning step on the actor). A behaviour-cloning
term on dataset actions stays in the policy loss throughout (``bc_weight``).
"""

from __future__ import annotations

import json
import shutil
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated

import torch
import torch.nn as nn
import tyro
import wandb

from supermimic.cube_dataset import (
  NUM_ACTIONS,
  CubeDatasetCfg,
  CubeGoalCfg,
  CubeOfflineDataset,
)
from supermimic.cube_representation import CubeRepresentation
from supermimic.envs.cube_world_model_env import (
  CubeBCRegularizer,
  CubeWorldModelEnv,
  cube_observation_dim,
)
from supermimic.learners.learner_utils import _optimize_step
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, GoalConditionedActor, build_normalized_mlp
from supermimic.runners.cube_exporter import export_cube_policy_onnx
from supermimic.utils.cube_reward import CubeRewardCfg, cube_success
from supermimic.utils.wandb_artifacts import log_model_artifact

TASK_ID = "SuperMimic-Cube-OGBench"


@dataclass
class CubeWorldModelLearnerCfg(WorldModelLearnerCfg):
  """Bryson's-rule nominal errors of the cube representation's loss groups."""

  nominal_error_arm_joint_pos: float = 0.01
  nominal_error_arm_joint_vel: float = 0.2
  nominal_error_effector_pos: float = 0.003
  nominal_error_effector_yaw: float = 0.02
  nominal_error_gripper_opening: float = 0.02
  nominal_error_gripper_vel: float = 1.0
  nominal_error_gripper_contact: float = 0.2
  nominal_error_cube_pos: float = 0.003
  nominal_error_cube_ori: float = 0.05
  nominal_error_cube_lin_vel: float = 0.05
  nominal_error_cube_ang_vel: float = 0.5


BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]


@dataclass
class CubeRunnerCfg:
  dataset: CubeDatasetCfg = field(default_factory=CubeDatasetCfg)
  goals: CubeGoalCfg = field(default_factory=CubeGoalCfg)
  reward: CubeRewardCfg = field(default_factory=CubeRewardCfg)
  wm: CubeWorldModelLearnerCfg = field(default_factory=CubeWorldModelLearnerCfg)
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticPolicyLearnerCfg)

  wandb_project: str = "supermimic-cube"
  run_name: str | None = None
  init_checkpoint: str | None = None
  """Directory with ``world_model.pt`` (and optionally ``actor.pt`` /
  ``critic.pt``) to warm-start from, e.g. a previous run's log dir."""
  max_iterations: int = 20_000
  wm_warmup_iterations: int = 2_000
  """World-model-only iterations before the policy starts learning from
  imagination; the actor is behaviour-cloned meanwhile (``bc_pretrain``)."""
  bc_weight: float = 10.0
  """Weight of behaviour cloning on dataset actions in the policy loss (0
  disables). An expert-only dataset never shows failed grasps, so the world
  model cannot predict them and BPTT alone learns to exploit that; this anchor
  keeps the actor where the model is accurate (see ``CubeBCRegularizer``). On
  ``cube_expert_2.h5``, 1 drifted from the data and degraded after ~1000
  policy iterations while 10 kept improving on behaviour cloning."""
  bc_pretrain: bool = True
  """Behaviour-clone the actor during ``wm_warmup_iterations``."""
  bc_pretrain_batch_size: int = 4096
  log_interval: int = 50
  save_interval: int = 1_000
  eval_batch_size: int = 1024
  eval_horizon: int = 64
  """Steps of the logged open-loop WM validation and imagined policy rollouts."""
  normalization_samples: int = 500_000
  delta_scale_floor: float = 1e-3
  dt: float = 0.05
  """OGBench control period."""
  dynamics_hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256)
  compile: bool = True
  """``torch.compile`` the imagination env step on CUDA."""


@dataclass
class CubeModels:
  representation: CubeRepresentation
  dynamics: Dynamics
  actor: GoalConditionedActor
  critic: nn.Sequential


def build_cube_models(cfg: CubeRunnerCfg, device: str) -> CubeModels:
  """Networks sized by ``cfg``; dataset statistics are loaded separately."""
  representation = CubeRepresentation(cfg.dt).to(device)
  dynamics = Dynamics(
    representation,
    NUM_ACTIONS,
    sim_ctx_dim=0,
    action_scale=torch.ones(NUM_ACTIONS),
    action_offset=torch.zeros(NUM_ACTIONS),
    hidden_dims=cfg.dynamics_hidden_dims,
  ).to(device)
  obs_dim = cube_observation_dim(NUM_ACTIONS)
  actor = GoalConditionedActor(obs_dim, NUM_ACTIONS, cfg.actor_hidden_dims).to(device)
  critic = build_normalized_mlp(obs_dim, cfg.critic_hidden_dims, 1).to(device)
  return CubeModels(representation, dynamics, actor, critic)


def load_checkpoint(models: CubeModels, directory: str | Path, device: str) -> None:
  """Load a run directory's ``world_model.pt`` and, when present, actor / critic."""
  directory = Path(directory).expanduser()
  bundle = torch.load(directory / "world_model.pt", map_location=device)
  models.dynamics.load_state_dict(bundle["dynamics"])
  models.representation.load_state_dict(bundle["representation"])
  for name in ("actor", "critic"):
    path = directory / f"{name}.pt"
    if path.is_file():
      getattr(models, name).load_state_dict(torch.load(path, map_location=device))
  print(f"[INFO] Loaded checkpoint from {directory}")


class CubeRunner:
  def __init__(self, cfg: CubeRunnerCfg, device: str = "cuda:0") -> None:
    self.cfg = cfg
    self.device = device

    self.dataset = CubeOfflineDataset(cfg.dataset, cfg.goals, device)
    self.models = build_cube_models(cfg, device)
    self.representation = self.models.representation
    self.dynamics = self.models.dynamics
    self.actor = self.models.actor
    self.critic = self.models.critic

    delta_scale, support_bounds = self.dataset.statistics(
      self.representation, cfg.delta_scale_floor
    )
    self.representation.set_statistics(delta_scale, support_bounds)

    self.wm_learner = WorldModelLearner(
      self.dynamics, self.representation, cfg.wm, device=device
    )
    states, actions = self.dataset.normalization_batch(cfg.normalization_samples)
    self.wm_learner.update_normalization(states, actions)

    self.bc = CubeBCRegularizer(self.representation, cfg.bc_weight)
    use_bc = cfg.bc_weight > 0.0
    self.wm_env = CubeWorldModelEnv(
      self.dynamics,
      self.representation,
      self.dataset,
      cfg.policy.batch_size,
      cfg.reward,
      device,
      with_bc=use_bc,
    )
    self.eval_env = CubeWorldModelEnv(
      self.dynamics,
      self.representation,
      self.dataset,
      cfg.eval_batch_size,
      cfg.reward,
      device,
    )
    self._init_policy_normalization()

    # Overrides the dataset statistics and normalizers above with the checkpoint's.
    if cfg.init_checkpoint:
      load_checkpoint(self.models, cfg.init_checkpoint, device)

    if cfg.compile and torch.device(device).type == "cuda":
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    regularizer = self.bc if use_bc else None
    if isinstance(cfg.policy, ActorCriticPolicyLearnerCfg):
      self.policy_learner: BpttPolicyLearner = ActorCriticPolicyLearner(
        self.actor, self.critic, self.wm_env, cfg.policy, device, regularizer
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        self.actor, self.wm_env, cfg.policy, device, regularizer
      )

  def bc_pretrain_step(self) -> dict[str, torch.Tensor]:
    """One behaviour-cloning step on dataset actions, with the policy's optimizers."""
    self.actor.train()
    batch = self.dataset.sample_bc(self.cfg.bc_pretrain_batch_size)
    mse = self.bc.loss(self.actor, batch)
    learner = self.policy_learner
    _optimize_step(learner.actor_optimizers, mse, learner.actor_params, max_norm=1.0)
    return {"Policy/bc_mse": mse.detach()}

  def _init_policy_normalization(self, num_batches: int = 32) -> None:
    """Fit the actor / critic input normalizers once on dataset starts."""
    normalizers = [self.actor.obs_normalizer, self.critic[0]]
    for n in normalizers:
      n.train()
    with torch.no_grad():
      for _ in range(num_batches):
        obs = self.eval_env.observe_start(
          self.dataset.sample_starts(self.cfg.eval_batch_size)
        )
        for n in normalizers:
          n.update(obs["actor"])
    for n in normalizers:
      n.eval()

  # ------------------------------------------------------------------
  # Evaluation
  # ------------------------------------------------------------------

  @torch.no_grad()
  def evaluate(self) -> dict[str, float]:
    metrics: dict[str, torch.Tensor] = {}
    if self.dataset.has_validation:
      metrics |= self._validate_world_model()
    metrics |= self._imagine()
    return {k: float(v) for k, v in metrics.items()}

  def _validate_world_model(self) -> dict[str, torch.Tensor]:
    """Open-loop prediction error on held-out episodes."""
    horizon = self.cfg.eval_horizon
    rep = self.representation
    window = self.dataset.sample_windows(
      horizon + 1, self.cfg.eval_batch_size, val=True
    )
    gt_rep = rep.represent(window["state"])
    rep_state = gt_rep[:, 0]
    aux_state = rep.extract_aux_state(window["state"][:, 0])
    sim_ctx = window["sim_ctx"][:, 0]
    report = sorted({1, max(self.cfg.wm.horizon - 1, 1), horizon})
    metrics = {}
    for k in range(1, horizon + 1):
      aux_state, rep_state = self.dynamics(
        rep_state, window["action"][:, k - 1], aux_state, sim_ctx
      )
      if k in report:
        for name in ("cube_pos", "effector_pos"):
          err = (rep.field(rep_state, name) - rep.field(gt_rep[:, k], name)).norm(
            dim=-1
          )
          metrics[f"WM/val_{name}_err_step{k}"] = err.mean()
    return metrics

  def _imagine(self) -> dict[str, torch.Tensor]:
    """Roll the current actor out in the world model from dataset starts."""
    env = self.eval_env
    self.actor.eval()
    obs = env.reset()
    term_sums: dict[str, torch.Tensor] = defaultdict(
      lambda: torch.zeros((), device=self.device)
    )
    total = torch.zeros(env.num_envs, device=self.device)
    ever = cube_success(env.rep_state, env.goal, self.cfg.reward)
    at_start = ever.float().mean()
    for _ in range(self.cfg.eval_horizon):
      obs, reward, _, terms = env.step(self.actor(obs))
      total += reward
      ever |= cube_success(env.rep_state, env.goal, self.cfg.reward)
      for name, value in terms.items():
        term_sums[name] += value.mean()
    self.actor.train()
    cube = self.representation.field(env.rep_state, "cube_pos")
    metrics = {
      "Imagined/return": total.mean(),
      "Imagined/success_final": cube_success(env.rep_state, env.goal, self.cfg.reward)
      .float()
      .mean(),
      "Imagined/success_any": ever.float().mean(),
      "Imagined/success_start": at_start,
      "Imagined/goal_dist_final": (cube - env.goal).norm(dim=-1).mean(),
    }
    metrics |= {f"Reward/{k}": v / self.cfg.eval_horizon for k, v in term_sums.items()}
    return metrics

  # ------------------------------------------------------------------
  # Training loop
  # ------------------------------------------------------------------

  def save(self, log_dir: Path, iteration: int | None = None) -> list[str]:
    """Write the checkpoint and the deployable ``policy.onnx``; returns the files.

    With ``iteration``, the policy is also kept as ``policies/policy_<it>.onnx``:
    imagined success can keep rising while the real one drops, so the best
    checkpoint is picked afterwards with ``eval_cube.py``.
    """
    paths = {
      "world_model": log_dir / "world_model.pt",
      "actor": log_dir / "actor.pt",
      "critic": log_dir / "critic.pt",
    }
    torch.save(
      {
        "dynamics": self.dynamics.state_dict(),
        "representation": self.representation.state_dict(),
      },
      paths["world_model"],
    )
    torch.save(self.actor.state_dict(), paths["actor"])
    torch.save(self.critic.state_dict(), paths["critic"])
    onnx_path = export_cube_policy_onnx(
      self.representation, self.actor, log_dir / "policy.onnx"
    )
    if iteration is not None:
      history = log_dir / "policies"
      history.mkdir(exist_ok=True)
      shutil.copyfile(onnx_path, history / f"policy_{iteration:07d}.onnx")
    files = [str(p) for p in (*paths.values(), onnx_path)]
    config = log_dir / "config.json"
    return files + [str(config)] if config.is_file() else files

  def run(self) -> Path:
    cfg = self.cfg
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs", TASK_ID, timestamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"[INFO] Logging to {log_dir}")
    wandb.init(
      project=cfg.wandb_project,
      name=cfg.run_name or f"{TASK_ID}-{timestamp}",
      config={"runner_cfg": asdict(cfg)},
    )
    upload_enabled = wandb.run is not None and wandb.run.settings.mode != "disabled"
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    wm_time = policy_time = 0.0
    window_start = time.time()
    logs: dict[str, torch.Tensor] = {}
    last = cfg.max_iterations - 1
    for it in range(cfg.max_iterations):
      start = time.time()
      batches = (
        self.dataset.sample_windows(cfg.wm.horizon, cfg.wm.batch_size)
        for _ in range(cfg.wm.num_batches)
      )
      logs.update(self.wm_learner.update(batches))
      wm_time += time.time() - start

      if it >= cfg.wm_warmup_iterations:
        start = time.time()
        logs.update(self.policy_learner.update())
        policy_time += time.time() - start
      elif cfg.bc_pretrain:
        start = time.time()
        logs.update(self.bc_pretrain_step())
        policy_time += time.time() - start

      if it % cfg.log_interval == 0 or it == last:
        eval_start = time.time()
        metrics = self.evaluate()
        eval_time = time.time() - eval_start
        values = (
          torch.stack([v.float() for v in logs.values()]).tolist() if logs else []
        )
        row = dict(zip(logs.keys(), values, strict=True)) | metrics
        row |= {
          "Perf/wm_learning_time": wm_time,
          "Perf/policy_learning_time": policy_time,
          "Perf/eval_time": eval_time,
          "Perf/window_time": time.time() - window_start,
        }
        wandb.log(row, step=it)
        self._print(it, row)
        wm_time = policy_time = 0.0
        window_start = time.time()

      if (it > 0 and it % cfg.save_interval == 0) or it == last:
        if upload is not None:
          upload.result()
        files = self.save(log_dir, iteration=it)
        if upload_enabled:
          upload = uploader.submit(log_model_artifact, files)

    uploader.shutdown()
    wandb.finish()
    return log_dir

  def _print(self, it: int, row: dict[str, float], pad: int = 36) -> None:
    lines = [f"{'#' * 72}", f" Iteration {it}/{self.cfg.max_iterations}"]
    if it >= self.cfg.wm_warmup_iterations:
      phase = "world model + policy"
    elif self.cfg.bc_pretrain:
      phase = "world model + BC pretraining"
    else:
      phase = "world model"
    lines.append(f"{'Phase:':>{pad}} {phase}")
    lines += [f"{k + ':':>{pad}} {v:.5g}" for k, v in sorted(row.items())]
    print("\n".join(lines), flush=True)
