"""Play an exported cube policy in the real OGBench simulator, viewed with Viser.

The cube counterpart of ``play.py``. The policy drives the simulator; when the
run directory holds ``world_model.onnx`` (``export_cube_world_model.py``), the
world model is also rolled out closed-loop with the same policy from its own
predicted state and drawn as a translucent ghost, resynced to the simulator on
reset, on each new target and every ``--resync-steps`` steps (only on reset
with ``--no-auto-resync`` or the Auto resync box off). Where the ghost
drifts from the real arm and cube is where the policy could exploit the model.

Like ``eval_cube.py`` this runs in a stable-worldmodel environment (the
simulator needs ``dm_control``), with ``viser`` and ``mjviser`` added:

  python supermimic/src/supermimic/scripts/play_cube.py \
    supermimic/logs/SuperMimic-Cube-OGBench/<run> --port 8080
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

try:
  from supermimic.cube_layout import (
    FULL,
    NUM_ACTIONS,
    build_full_state,
    fields_from_info,
  )
  from supermimic.scripts.eval_cube import TARGET_KEY, seeded_layout, set_next_target
except ImportError:  # running from a foreign env: use this checkout's sources
  sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
  from supermimic.cube_layout import (
    FULL,
    NUM_ACTIONS,
    build_full_state,
    fields_from_info,
  )
  from supermimic.scripts.eval_cube import TARGET_KEY, seeded_layout, set_next_target

SPEEDS = {"1/4x": 0.25, "1/2x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}
GHOST_COLOR = (80, 200, 255)
TARGET_RGBA = (0.2, 0.85, 0.3, 0.45)
ZONE_COLOR = (90, 160, 255)
TARGET_ZONE_COLOR = (60, 200, 90)
TABLE_HEIGHT = 0.02


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("run", type=Path, help="run directory or policy.onnx")
  parser.add_argument(
    "--world-model",
    type=Path,
    help="world_model.onnx (default: next to the policy, if present)",
  )
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--port", type=int, default=8080)
  parser.add_argument("--hold-steps", type=int, default=10)
  parser.add_argument("--resync-steps", type=int, default=50)
  parser.add_argument(
    "--no-auto-resync",
    action="store_true",
    help="never resync the world-model ghost on its own (only on episode reset "
    "and the Resync now button)",
  )
  parser.add_argument("--dt", type=float, default=0.05, help="control period (s)")
  return parser.parse_args(argv)


TASK_TERMS = ("reach", "grasp", "lift", "goal_coarse", "goal_fine", "release")
PENALTY_TERMS = ("action_rate", "action_l2", "settle", "support")
TERM_COLORS = ("#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#2ca02c", "#17becf")
HISTORY_STEPS = 200


def reward_terms(
  state: np.ndarray,
  goal: np.ndarray,
  action: np.ndarray,
  prev_action: np.ndarray,
  cfg: dict,
  support_bounds: np.ndarray | None,
) -> dict[str, float]:
  """NumPy twin of ``supermimic.utils.cube_reward.cube_reward_terms`` on one
  full state (weighted, not ``dt``-scaled), so the viewer needs no torch.
  Without ``support_bounds`` the support penalty reads 0."""
  effector = state[FULL["effector_pos"]]
  cube = state[FULL["cube_pos"]]
  grip = float(state[FULL["gripper_opening"]][0])
  reach_sq = float(np.sum((cube - effector) ** 2))
  goal_sq = float(np.sum((cube - goal) ** 2))
  closed = np.clip(grip / cfg["gripper_grasp_opening"], 0.0, 1.0)
  grasped = np.exp(-reach_sq / cfg["grasp_std"] ** 2) * closed
  lifted = np.clip((cube[2] - cfg["table_height"]) / cfg["lift_height"], 0.0, 1.0)
  at_goal = np.exp(-goal_sq / cfg["goal_fine_std"] ** 2)
  opened = np.clip(1.0 - grip / cfg["gripper_closed_opening"], 0.0, 1.0)
  excess = 0.0
  if support_bounds is not None:
    support = np.concatenate(
      [state[FULL["arm_joint_pos"]], effector, cube]
    )  # SUPPORT_CHANNELS order
    low, high = support_bounds
    excess = float(
      np.sum(np.clip(low - support, 0.0, None) + np.clip(support - high, 0.0, None))
    )
  action, prev_action = np.ravel(action), np.ravel(prev_action)
  terms = {
    "reach": cfg["reach_weight"] * np.exp(-reach_sq / cfg["reach_std"] ** 2),
    "grasp": cfg["grasp_weight"] * grasped * (1.0 - at_goal),
    "lift": cfg["lift_weight"] * grasped * lifted * (1.0 - at_goal),
    "goal_coarse": cfg["goal_coarse_weight"]
    * np.exp(-goal_sq / cfg["goal_coarse_std"] ** 2),
    "goal_fine": cfg["goal_fine_weight"] * at_goal,
    "release": cfg["release_weight"] * at_goal * opened,
    "action_rate": -cfg["action_rate_weight"]
    * float(np.sum((action - prev_action) ** 2)),
    "action_l2": -cfg["action_l2_weight"] * float(np.sum(action**2)),
    "settle": -cfg["settle_weight"]
    * at_goal
    * float(np.sum(state[FULL["cube_lin_vel"]] ** 2)),
    "support": -cfg["support_weight"] * excess,
  }
  return {k: float(v) for k, v in terms.items()}


class RewardPanel:
  """Rewards tab: running-mean bars per term, totals and history plots."""

  def __init__(self, server, dt: float, has_support: bool) -> None:
    import viser.uplot as uplot

    self.dt = dt
    self.window = max(1, round(1.0 / dt))
    self.summary = server.gui.add_markdown("")
    self.bars = server.gui.add_html("")
    note = (
      "" if has_support else " Support penalty unavailable (re-export the world model)."
    )
    server.gui.add_markdown(
      "<small>Bars: 1 s running mean of each weighted term (same scale as W&B "
      f"`Reward/*`); step reward = dt × sum.{note}</small>"
    )
    x = np.zeros(0)
    scale_x = uplot.Scale(time=False, auto=False, range=(-HISTORY_STEPS, 0))
    self.total_plot = server.gui.add_uplot(
      data=(x, x),
      series=(
        uplot.Series(label="Steps"),
        uplot.Series(label="sum of terms", stroke="#e45756", width=2),
      ),
      scales={"x": scale_x, "y": uplot.Scale(auto=True)},
      legend=uplot.Legend(show=True),
      title="Total reward",
      aspect=2.0,
    )
    self.task_plot = server.gui.add_uplot(
      data=(x, *[x] * len(TASK_TERMS)),
      series=(
        uplot.Series(label="Steps"),
        *[
          uplot.Series(label=name, stroke=color, width=1.5)
          for name, color in zip(TASK_TERMS, TERM_COLORS, strict=True)
        ],
      ),
      scales={"x": scale_x, "y": uplot.Scale(auto=True)},
      legend=uplot.Legend(show=True),
      title="Task terms",
      aspect=1.5,
    )
    self.reset()

  def reset(self) -> None:
    self.history: dict[str, list[float]] = {
      k: [] for k in (*TASK_TERMS, *PENALTY_TERMS)
    }
    self.totals: list[float] = []
    self.episode_return = 0.0
    self.goal_return = 0.0

  def new_goal(self) -> None:
    self.goal_return = 0.0

  def push(self, terms: dict[str, float]) -> None:
    for name, value in terms.items():
      self.history[name] = (self.history[name] + [value])[-HISTORY_STEPS:]
    total = sum(terms.values())
    self.totals = (self.totals + [total])[-HISTORY_STEPS:]
    self.episode_return += self.dt * total
    self.goal_return += self.dt * total

  def render(self) -> None:
    if not self.totals:
      self.summary.content = "Waiting for the first step…"
      self.bars.content = ""
      return
    means = {k: float(np.mean(v[-self.window :])) for k, v in self.history.items()}
    self.summary.content = "  \n".join(
      [
        f"**Step reward** {self.dt * self.totals[-1]:+.3f} "
        f"(sum of terms {self.totals[-1]:+.2f})",
        f"**Return** episode {self.episode_return:.2f} &nbsp; "
        f"this goal {self.goal_return:.2f}",
      ]
    )
    self.bars.content = _bars_html(means)
    n = len(self.totals)
    x = np.arange(-n + 1, 1, dtype=np.float64)
    self.total_plot.data = (x, np.asarray(self.totals))
    self.task_plot.data = (x, *[np.asarray(self.history[k][-n:]) for k in TASK_TERMS])


def _bars_html(means: dict[str, float]) -> str:
  scale = max(max(abs(v) for v in means.values()), 1e-9)
  rows = []
  for name, value in means.items():
    pct = abs(value) / scale * 100.0
    color = "#4caf50" if value >= 0 else "#f44336"
    rows.append(
      '<div style="display:flex;align-items:center;margin:2px 0;">'
      f'<span style="min-width:90px;font-size:0.78em;text-align:right;'
      f'padding-right:6px;">{name}</span>'
      '<div style="flex:1;background:#eee;border-radius:3px;height:16px;'
      'position:relative;overflow:hidden;">'
      f'<div style="width:{pct:.1f}%;height:100%;background:{color};"></div>'
      '<span style="position:absolute;right:4px;top:0;line-height:16px;'
      f'font-size:0.72em;">{value:+.3f}</span></div></div>'
    )
  return (
    '<div style="padding:0.3em 0.2em;font-family:monospace;">'
    + "".join(rows)
    + "</div>"
  )


def _load_reward_cfg(policy: Path) -> dict | None:
  """The run's ``reward`` config from ``config.json`` next to the policy."""
  for directory in (policy.parent, policy.parent.parent):
    config = directory / "config.json"
    if config.is_file():
      return json.loads(config.read_text()).get("reward")
  return None


def _resolve(args: argparse.Namespace) -> tuple[Path, Path | None]:
  policy = args.run / "policy.onnx" if args.run.is_dir() else args.run
  if args.world_model is not None:
    return policy, args.world_model
  default = policy.parent / "world_model.onnx"
  if not default.is_file() and policy.parent.name == "policies":
    default = policy.parent.parent / "world_model.onnx"
  return policy, default if default.is_file() else None


class WorldModelGhost:
  """Closed-loop world-model rollout drawn as translucent body meshes."""

  def __init__(self, server, model, session, fit: dict | None) -> None:
    import mujoco
    import viser.transforms as vtf
    from mjviser.conversions import is_fixed_body, merge_geoms

    self._mujoco, self._vtf = mujoco, vtf
    self.session = session
    self.model = model
    self.data = mujoco.MjData(model)
    self.fit = fit
    self.state: np.ndarray | None = None
    self.prev_action = np.zeros((1, NUM_ACTIONS), dtype=np.float32)
    self.steps_since_sync = 0
    self.handles: dict[int, object] = {}
    for body in range(1, model.nbody):
      if is_fixed_body(model, body) or model.body_mocapid[body] >= 0:
        continue
      geoms = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == body
        and model.geom_rgba[g, 3] > 0
        and model.geom_group[g] < 3
      ]
      if not geoms:
        continue
      mesh = merge_geoms(model, geoms)
      self.handles[body] = server.scene.add_mesh_simple(
        f"/world_model_ghost/body_{body}",
        mesh.vertices,
        mesh.faces,
        color=GHOST_COLOR,
        opacity=0.35,
        cast_shadow=False,
        receive_shadow=False,
      )

  def sync(self, state: np.ndarray, prev_action: np.ndarray) -> None:
    self.state = state[None].astype(np.float32)
    self.prev_action = prev_action.astype(np.float32)
    self.steps_since_sync = 0

  def step(self, policy, goal: np.ndarray) -> None:
    if self.state is None:
      return
    (action,) = policy.run(
      ["action"],
      {"state": self.state, "goal": goal[None], "prev_action": self.prev_action},
    )
    (self.state,) = self.session.run(
      ["next_state"], {"state": self.state, "action": action}
    )
    self.prev_action = action.astype(np.float32)
    self.steps_since_sync += 1

  def cube_pos(self) -> np.ndarray | None:
    return None if self.state is None else self.state[0, FULL["cube_pos"]]

  def render(self, real_qpos: np.ndarray, visible: bool) -> None:
    if self.state is None or not visible:
      for handle in self.handles.values():
        handle.visible = False
      return
    s = self.state[0]
    qpos = real_qpos.copy()
    qpos[0:6] = s[FULL["arm_joint_pos"]]
    if self.fit is not None:
      start = self.fit["qpos_start"]
      opening = float(s[FULL["gripper_opening"]][0])
      fingers = (
        np.asarray(self.fit["intercept"]) + np.asarray(self.fit["slope"]) * opening
      )
      qpos[start : start + fingers.size] = fingers
    quat = s[FULL["cube_quat"]]
    qpos[14:17] = s[FULL["cube_pos"]]
    qpos[17:21] = quat / max(np.linalg.norm(quat), 1e-6)
    self.data.qpos[:] = qpos
    self._mujoco.mj_kinematics(self.model, self.data)
    for body, handle in self.handles.items():
      handle.position = self.data.xpos[body].copy()
      handle.wxyz = self._vtf.SO3.from_matrix(self.data.xmat[body].reshape(3, 3)).wxyz
      handle.visible = True


class CubePlayer:
  def __init__(self, args: argparse.Namespace) -> None:
    import gymnasium as gym
    import onnxruntime as ort
    import stable_worldmodel  # noqa: F401  (registers swm/* envs)
    import viser
    from mjviser import ViserMujocoScene

    self.args = args
    policy_path, wm_path = _resolve(args)
    providers = ["CPUExecutionProvider"]
    self.policy = ort.InferenceSession(str(policy_path), providers=providers)
    self.env = gym.make(
      "swm/OGBCube-v0",
      env_type="single",
      ob_type="states",
      mode="data_collection",
      terminate_at_goal=False,
    )
    self.lock = threading.RLock()
    self.seed = args.seed
    self._reset_episode()
    self.model = self.env.unwrapped._model

    self.server = viser.ViserServer(port=args.port)
    # The env repaints the target on every reset, so the scene draws a copy
    # with the target recoloured instead of the live model.
    scene_model = copy.deepcopy(self.model)
    for geom in self.env.unwrapped._cube_target_geom_ids_list[0]:
      scene_model.geom_rgba[geom] = TARGET_RGBA
    self.scene = ViserMujocoScene(self.server, scene_model, num_envs=1)
    tabs = self.scene.create_visualization_gui(
      camera_distance=1.4, camera_azimuth=200.0, camera_elevation=25.0
    )

    self.ghost: WorldModelGhost | None = None
    self.support_bounds: np.ndarray | None = None
    if wm_path is not None:
      session = ort.InferenceSession(str(wm_path), providers=providers)
      meta = session.get_modelmeta().custom_metadata_map
      fit = json.loads(meta["gripper_qpos_fit"]) if "gripper_qpos_fit" in meta else None
      if "support_bounds" in meta:
        self.support_bounds = np.asarray(json.loads(meta["support_bounds"]))
      self.ghost = WorldModelGhost(self.server, self.model, session, fit)
      self.ghost.sync(self.state, self.prev_action)
    self.reward_cfg = _load_reward_cfg(policy_path)
    print(f"[INFO] Policy: {policy_path}")
    print(f"[INFO] World model: {wm_path or 'none (no ghost)'}")
    if self.reward_cfg is None:
      print("[WARN] No config.json next to the policy: Rewards tab disabled")

    self.target_zone = _variation_bounds(self.env, "cube.goal_position")
    self._draw_zones()
    with tabs.add_tab("Policy", icon=viser.Icon.ROBOT):
      self._build_gui()
    self.rewards: RewardPanel | None = None
    if self.reward_cfg is not None:
      with tabs.add_tab("Rewards", icon=viser.Icon.CHART_BAR):
        self.rewards = RewardPanel(
          self.server, args.dt, has_support=self.support_bounds is not None
        )
    self._render()

  def _draw_zones(self) -> None:
    """Floor patches where OGBench places the cube and samples targets."""
    start = _variation_bounds(self.env, "cube.start_position")
    target = self.target_zone
    if np.allclose(start, target):
      zones = [("cube_and_target_zone", "cube & target zone", target, ZONE_COLOR)]
    else:
      zones = [
        ("cube_zone", "cube start zone", start, ZONE_COLOR),
        ("target_zone", "target zone", target, TARGET_ZONE_COLOR),
      ]
    for name, label, (low, high), color in zones:
      center = (low + high) / 2
      size = high - low
      self.server.scene.add_box(
        f"/zones/{name}",
        dimensions=(size[0], size[1], 0.002),
        color=color,
        opacity=0.25,
        position=(center[0], center[1], 0.001),
        cast_shadow=False,
        receive_shadow=False,
      )
      corners = np.array(
        [[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]]
      )
      ring = np.concatenate([corners, np.full((4, 1), 0.003)], axis=-1)
      self.server.scene.add_line_segments(
        f"/zones/{name}_outline",
        points=np.stack([ring, np.roll(ring, -1, axis=0)], axis=1),
        colors=color,
        line_width=2.0,
      )
      self.server.scene.add_label(
        f"/zones/{name}_label", label, position=(high[0], high[1], 0.01)
      )

  # ------------------------------------------------------------------
  # Episode control
  # ------------------------------------------------------------------

  def _reset_episode(self) -> None:
    env = self.env
    env.unwrapped.np_random = np.random.default_rng(self.seed)
    _, info = env.reset(options={"variation_values": seeded_layout(env, self.seed)})
    self._apply_info(info)
    self.prev_action = np.zeros((1, NUM_ACTIONS), dtype=np.float32)
    self.step_count = 0
    self.goals_reached = 0
    self.held = 0
    if getattr(self, "rewards", None) is not None:
      self.rewards.reset()
    # OGBench recompiles the model on reset; every episode compiles the same
    # structure, so the scene and ghost built on the first model stay valid.
    model = env.unwrapped._model
    if hasattr(self, "model") and (model.nbody, model.ngeom) != (
      self.model.nbody,
      self.model.ngeom,
    ):
      raise RuntimeError("the simulator's model changed structure on reset")
    self.data = env.unwrapped._data

  def _apply_info(self, info: dict) -> None:
    self.info = info
    self.state = build_full_state(fields_from_info(info))
    self.goal = np.asarray(info[TARGET_KEY], dtype=np.float32)

  def _set_goal(self, goal: np.ndarray) -> None:
    self.env.unwrapped.set_target_pos(0, np.asarray(goal, dtype=np.float64))
    self.goal = np.asarray(goal, dtype=np.float32)
    self.held = 0
    self._on_new_goal()

  def _on_new_goal(self) -> None:
    """Restart the per-goal return and, with auto resync on, resync the ghost."""
    if getattr(self, "rewards", None) is not None:
      self.rewards.new_goal()
    self._auto_resync()

  def _auto_resync(self) -> None:
    if self.auto_resync_box.value:
      self._resync_ghost()

  def _resync_ghost(self) -> None:
    if self.ghost is not None:
      self.ghost.sync(self.state, self.prev_action)

  def step(self) -> None:
    (action,) = self.policy.run(
      ["action"],
      {
        "state": self.state[None],
        "goal": self.goal[None],
        "prev_action": self.prev_action,
      },
    )
    if self.ghost is not None:
      self.ghost.step(self.policy, self.goal)
    goal = self.goal.copy()
    _, _, _, _, info = self.env.step(action[0])
    self._apply_info(info)
    if self.rewards is not None:
      # Scored like training: the post-step state against the step's goal.
      self.rewards.push(
        reward_terms(
          self.state,
          goal,
          action,
          self.prev_action,
          self.reward_cfg,
          self.support_bounds,
        )
      )
    self.prev_action = action.astype(np.float32)
    self.step_count += 1
    if info["success"]:
      self.held += 1
      if self.chain_box.value and self.held >= self.args.hold_steps:
        self.goals_reached += 1
        self.held = 0
        self._apply_info(set_next_target(self.env))
        self._on_new_goal()
    else:
      self.held = 0
    resync = int(self.resync_slider.value)
    if self.ghost is not None and resync > 0 and self.ghost.steps_since_sync >= resync:
      self._auto_resync()

  # ------------------------------------------------------------------
  # GUI
  # ------------------------------------------------------------------

  def _build_gui(self) -> None:
    gui = self.server.gui
    self.status = gui.add_markdown("")
    with gui.add_folder("Playback"):
      self.pause_button = gui.add_button("Pause")
      step_button = gui.add_button("Step")
      self.speed = gui.add_dropdown("Speed", tuple(SPEEDS), initial_value="1x")
      self.seed_input = gui.add_number("Seed", initial_value=self.seed, step=1)
      reset_button = gui.add_button("Reset episode")
      next_button = gui.add_button("Next episode")
    with gui.add_folder("Goal"):
      self.chain_box = gui.add_checkbox("Chain goals", initial_value=True)
      self.pick_box = gui.add_checkbox(
        "Click floor to set target",
        initial_value=False,
        hint="While on, each click on the floor moves the green target there.",
      )
      self.clamp_box = gui.add_checkbox(
        "Keep target in zone",
        initial_value=True,
        hint="The policy only saw targets inside the target zone.",
      )
      random_button = gui.add_button("Random target")
      low, high = self.target_zone
      self.target_x = gui.add_slider(
        "Target x",
        float(low[0]),
        float(high[0]),
        step=0.01,
        initial_value=float(self.goal[0]),
      )
      self.target_y = gui.add_slider(
        "Target y",
        float(low[1]),
        float(high[1]),
        step=0.01,
        initial_value=float(self.goal[1]),
      )
      set_button = gui.add_button("Set target")
    with gui.add_folder("World model"):
      self.ghost_box = gui.add_checkbox(
        "Show prediction", initial_value=True, disabled=self.ghost is None
      )
      self.auto_resync_box = gui.add_checkbox(
        "Auto resync",
        initial_value=not self.args.no_auto_resync,
        disabled=self.ghost is None,
        hint="Off: the ghost keeps imagining from its own predictions, through "
        "goal changes, until an episode reset or Resync now.",
      )
      self.resync_slider = gui.add_slider(
        "Resync every",
        min=0,
        max=200,
        step=10,
        initial_value=self.args.resync_steps,
        disabled=self.ghost is None or self.args.no_auto_resync,
        hint="Steps between automatic resyncs; 0 resyncs only on goal changes.",
      )
      resync_button = gui.add_button("Resync now", disabled=self.ghost is None)

    @self.auto_resync_box.on_update
    def _(_) -> None:
      self.resync_slider.disabled = not self.auto_resync_box.value

    self.paused = False

    @self.pause_button.on_click
    def _(_) -> None:
      self.paused = not self.paused
      self.pause_button.label = "Resume" if self.paused else "Pause"

    @step_button.on_click
    def _(_) -> None:
      with self.lock:
        self.step()
        self._render()

    @reset_button.on_click
    def _(_) -> None:
      with self.lock:
        self.seed = int(self.seed_input.value)
        self._reset_episode()
        self._resync_ghost()
        self._render()

    @next_button.on_click
    def _(_) -> None:
      self.seed_input.value = int(self.seed_input.value) + 1
      with self.lock:
        self.seed = int(self.seed_input.value)
        self._reset_episode()
        self._resync_ghost()
        self._render()

    @random_button.on_click
    def _(_) -> None:
      with self.lock:
        self._apply_info(set_next_target(self.env))
        self.held = 0
        self._on_new_goal()
        self._render()

    @set_button.on_click
    def _(_) -> None:
      with self.lock:
        self._set_goal(
          np.array([self.target_x.value, self.target_y.value, TABLE_HEIGHT])
        )
        self._render()

    @self.server.scene.on_click()
    def _(event) -> None:
      if not self.pick_box.value:
        return
      # Camera tracking translates the rendered world; undo it for sim coordinates.
      offset = np.asarray(self.scene.fixed_bodies_frame.position)
      point = _floor_point(event.ray_origin, event.ray_direction, offset[2])
      if point is None:
        return
      point = point - offset[:2]
      low, high = self.target_zone
      if self.clamp_box.value:
        point = np.clip(point, low, high)
      with self.lock:
        if np.all(point >= low) and np.all(point <= high):
          self.target_x.value, self.target_y.value = float(point[0]), float(point[1])
        self._set_goal(np.array([point[0], point[1], TABLE_HEIGHT]))
        self._render()

    @resync_button.on_click
    def _(_) -> None:
      with self.lock:
        self._resync_ghost()
        self._render()

  def _render(self) -> None:
    self.scene.update_from_mjdata(self.data)
    if self.ghost is not None:
      self.ghost.render(self.data.qpos, self.ghost_box.value)
    cube = self.state[FULL["cube_pos"]]
    dist = float(np.linalg.norm(cube - self.goal))
    lines = [
      f"**Step** {self.step_count} &nbsp; **Seed** {self.seed}",
      f"**At goal** {'yes' if self.info['success'] else 'no'} "
      f"&nbsp; **Goals reached** {self.goals_reached}",
      f"**Cube → goal** {dist * 100:.1f} cm",
    ]
    if self.ghost is not None and self.ghost.cube_pos() is not None:
      err = float(np.linalg.norm(self.ghost.cube_pos() - cube))
      lines.append(
        f"**Predicted cube error** {err * 100:.1f} cm "
        f"({self.ghost.steps_since_sync} steps since resync)"
      )
    self.status.content = "  \n".join(lines)
    if self.rewards is not None:
      self.rewards.render()

  def run(self) -> None:
    print(f"[INFO] Viser running on http://localhost:{self.args.port}")
    next_time = time.perf_counter()
    while True:
      period = self.args.dt / SPEEDS[self.speed.value]
      if self.paused:
        time.sleep(0.05)
        next_time = time.perf_counter()
        continue
      with self.lock:
        self.step()
        self._render()
      next_time += period
      time.sleep(max(0.0, next_time - time.perf_counter()))
      next_time = max(next_time, time.perf_counter() - period)


def _variation_bounds(env, key: str) -> tuple[np.ndarray, np.ndarray]:
  """``(low, high)`` xy corners of a single-cube variation space."""
  space = env.unwrapped.variation_space
  for part in key.split("."):
    space = space[part]
  return np.asarray(space.low).reshape(-1, 2)[0], np.asarray(space.high).reshape(-1, 2)[
    0
  ]


def _floor_point(origin, direction, floor_z: float) -> np.ndarray | None:
  """Where a click ray meets the floor plane, or None if it points away."""
  if abs(direction[2]) < 1e-6:
    return None
  t = (floor_z - origin[2]) / direction[2]
  if t <= 0:
    return None
  return np.array([origin[0] + t * direction[0], origin[1] + t * direction[1]])


def main(argv: list[str] | None = None) -> None:
  CubePlayer(parse_args(argv)).run()


if __name__ == "__main__":
  main()
