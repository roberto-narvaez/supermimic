"""World-model state representation for the OGBench single-cube task.

The scene is OGBench ``cube-single``: a fixed-base UR5e arm with a Robotiq
gripper and one free cube. There is no floating base, so every channel lives in
the fixed world frame and the world model predicts per-step residuals. Each
residual is scaled by the per-channel standard deviation of the dataset's
one-step deltas (``delta_scale``), so a zero network output keeps the state.

Full state: the dataset / simulator layout of :mod:`supermimic.cube_layout`.
Rep state (network input, 38):
  [arm_joint_pos(6), arm_joint_vel(6), effector_pos(3), effector_yaw_cs(2),
   gripper_opening(1), gripper_vel(1), gripper_contact(1),
   cube_pos(3), cube_rot6d(6), cube_lin_vel(3), cube_ang_vel(3),
   effector_to_cube(3)]
Aux state: cube_quat(4), kept outside the network input so orientation is
integrated exactly on the quaternion.
Prediction (31): residuals of every full-state channel, with the effector yaw
as a wrapped angle delta and the cube orientation as a world-frame rotation
vector.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import matrix_from_quat, quat_box_minus, wrap_to_pi

from supermimic.cube_layout import FULL, FULL_STATE_DIM, layout
from supermimic.utils.helpers import quat_integrate, quat_to_rot6d

REP_STATE_SPEC = (
  ("arm_joint_pos", 6),
  ("arm_joint_vel", 6),
  ("effector_pos", 3),
  ("effector_yaw_cs", 2),
  ("gripper_opening", 1),
  ("gripper_vel", 1),
  ("gripper_contact", 1),
  ("cube_pos", 3),
  ("cube_rot6d", 6),
  ("cube_lin_vel", 3),
  ("cube_ang_vel", 3),
  ("effector_to_cube", 3),
)
PREDICTION_SPEC = (
  ("arm_joint_pos", 6),
  ("arm_joint_vel", 6),
  ("effector_pos", 3),
  ("effector_yaw", 1),
  ("gripper_opening", 1),
  ("gripper_vel", 1),
  ("gripper_contact", 1),
  ("cube_pos", 3),
  ("cube_rot", 3),
  ("cube_lin_vel", 3),
  ("cube_ang_vel", 3),
)
REP, REP_STATE_DIM = layout(REP_STATE_SPEC)
PRED, PREDICTION_DIM = layout(PREDICTION_SPEC)

# Rep channels whose dataset range bounds the reward's support penalty.
SUPPORT_CHANNELS = ("arm_joint_pos", "effector_pos", "cube_pos")
SUPPORT_DIM = sum(REP[name].stop - REP[name].start for name in SUPPORT_CHANNELS)


class CubeRepresentation(nn.Module):
  """Residual world-frame representation for the arm + cube scene.

  Provides the interface :class:`supermimic.models.Dynamics` and
  :class:`supermimic.learners.wm_learner.WorldModelLearner` consume.
  """

  LOSS_WEIGHT_CONFIG = {
    "arm_joint_pos": "nominal_error_arm_joint_pos",
    "arm_joint_vel": "nominal_error_arm_joint_vel",
    "effector_pos": "nominal_error_effector_pos",
    "effector_yaw": "nominal_error_effector_yaw",
    "gripper_opening": "nominal_error_gripper_opening",
    "gripper_vel": "nominal_error_gripper_vel",
    "gripper_contact": "nominal_error_gripper_contact",
    "cube_pos": "nominal_error_cube_pos",
    "cube_ori": "nominal_error_cube_ori",
    "cube_lin_vel": "nominal_error_cube_lin_vel",
    "cube_ang_vel": "nominal_error_cube_ang_vel",
  }

  full_state_dim = FULL_STATE_DIM
  rep_state_dim = REP_STATE_DIM
  prediction_dim = PREDICTION_DIM
  num_joints = 6

  def __init__(self, dt: float):
    super().__init__()
    self.dt = dt
    self.register_buffer("delta_scale", torch.ones(PREDICTION_DIM))
    bounds = torch.tensor([-math.inf, math.inf]).unsqueeze(-1).repeat(1, SUPPORT_DIM)
    self.register_buffer("support_bounds", bounds)

  def set_statistics(
    self, delta_scale: torch.Tensor, support_bounds: torch.Tensor
  ) -> None:
    """Load dataset statistics in place (keeps captured-graph pointers valid)."""
    self.delta_scale.copy_(delta_scale)
    self.support_bounds.copy_(support_bounds)

  @staticmethod
  def field(state: torch.Tensor, name: str) -> torch.Tensor:
    """Named rep-state channel group."""
    return state[..., REP[name]]

  def support(self, rep_state: torch.Tensor) -> torch.Tensor:
    """Channels bounded by ``support_bounds``, in ``SUPPORT_CHANNELS`` order."""
    return torch.cat([rep_state[..., REP[n]] for n in SUPPORT_CHANNELS], dim=-1)

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    yaw = full_state[..., FULL["effector_yaw"]]
    effector_pos = full_state[..., FULL["effector_pos"]]
    cube_pos = full_state[..., FULL["cube_pos"]]
    return torch.cat(
      [
        full_state[..., FULL["arm_joint_pos"]],
        full_state[..., FULL["arm_joint_vel"]],
        effector_pos,
        torch.cos(yaw),
        torch.sin(yaw),
        full_state[..., FULL["gripper_opening"]],
        full_state[..., FULL["gripper_vel"]],
        full_state[..., FULL["gripper_contact"]],
        cube_pos,
        quat_to_rot6d(full_state[..., FULL["cube_quat"]]),
        full_state[..., FULL["cube_lin_vel"]],
        full_state[..., FULL["cube_ang_vel"]],
        cube_pos - effector_pos,
      ],
      dim=-1,
    )

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    return full_state[..., FULL["cube_quat"]]

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Add the scaled residuals; ``dt`` is unused since residuals are per step."""
    del dt
    delta = prediction * self.delta_scale

    def step(name: str, pred_name: str | None = None) -> torch.Tensor:
      return curr_rep_state[..., REP[name]] + delta[..., PRED[pred_name or name]]

    effector_pos = step("effector_pos")
    cs = curr_rep_state[..., REP["effector_yaw_cs"]]
    d_yaw = delta[..., PRED["effector_yaw"]]
    cos_d, sin_d = torch.cos(d_yaw), torch.sin(d_yaw)
    cos_y, sin_y = cs[..., 0:1], cs[..., 1:2]
    next_cs = torch.cat(
      [cos_y * cos_d - sin_y * sin_d, sin_y * cos_d + cos_y * sin_d], dim=-1
    )
    next_cs = next_cs / next_cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    cube_pos = step("cube_pos")
    next_quat = quat_integrate(aux_state, delta[..., PRED["cube_rot"]], 1.0)
    next_rep = torch.cat(
      [
        step("arm_joint_pos"),
        step("arm_joint_vel"),
        effector_pos,
        next_cs,
        step("gripper_opening"),
        step("gripper_vel"),
        step("gripper_contact").clamp(0.0, 1.0),
        cube_pos,
        quat_to_rot6d(next_quat),
        step("cube_lin_vel"),
        step("cube_ang_vel"),
        cube_pos - effector_pos,
      ],
      dim=-1,
    )
    return next_quat, next_rep

  def prediction_targets(
    self, full_state: torch.Tensor, next_full_state: torch.Tensor
  ) -> torch.Tensor:
    """Unscaled residuals ``apply_prediction`` maps ``full_state`` to
    ``next_full_state`` with (``prediction = targets / delta_scale``)."""
    diff = next_full_state - full_state
    names = (
      "arm_joint_pos",
      "arm_joint_vel",
      "effector_pos",
    )
    parts = [diff[..., FULL[name]] for name in names]
    parts.append(wrap_to_pi(diff[..., FULL["effector_yaw"]]))
    parts += [
      diff[..., FULL[name]]
      for name in ("gripper_opening", "gripper_vel", "gripper_contact", "cube_pos")
    ]
    parts.append(
      quat_box_minus(
        next_full_state[..., FULL["cube_quat"]].contiguous(),
        full_state[..., FULL["cube_quat"]].contiguous(),
      )
    )
    parts += [diff[..., FULL[name]] for name in ("cube_lin_vel", "cube_ang_vel")]
    return torch.cat(parts, dim=-1)

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    cs = rep_state[..., REP["effector_yaw_cs"]]
    yaw = torch.atan2(cs[..., 1:2], cs[..., 0:1])
    return torch.cat(
      [
        rep_state[..., REP["arm_joint_pos"]],
        rep_state[..., REP["arm_joint_vel"]],
        rep_state[..., REP["effector_pos"]],
        yaw,
        rep_state[..., REP["gripper_opening"]],
        rep_state[..., REP["gripper_vel"]],
        rep_state[..., REP["gripper_contact"]],
        rep_state[..., REP["cube_pos"]],
        aux_state,
        rep_state[..., REP["cube_lin_vel"]],
        rep_state[..., REP["cube_ang_vel"]],
      ],
      dim=-1,
    )

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    """Scored channel groups in ``LOSS_WEIGHT_CONFIG`` order (the learner logs
    them by that order); the derived ``effector_to_cube`` is excluded.

    The cube rotation is scaled by sqrt(1/2) so its squared difference is
    ~theta^2, a nominal in radians.
    """
    special = {
      "effector_yaw": rep_state[..., REP["effector_yaw_cs"]],
      "cube_ori": matrix_from_quat(aux_state).flatten(-2, -1) * math.sqrt(0.5),
    }
    return {
      name: special[name] if name in special else rep_state[..., REP[name]]
      for name in self.LOSS_WEIGHT_CONFIG
    }
