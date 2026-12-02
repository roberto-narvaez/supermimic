"""State layout of the OGBench single-cube task (numpy only).

Kept free of torch / mjlab imports so the real-env evaluation script can build
the policy input inside a stable-worldmodel environment.

Full state (32):
  [arm_joint_pos(6), arm_joint_vel(6), effector_pos(3), effector_yaw(1),
   gripper_opening(1), gripper_vel(1), gripper_contact(1),
   cube_pos(3), cube_quat(4, wxyz), cube_lin_vel(3), cube_ang_vel(3)]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def layout(spec: tuple[tuple[str, int], ...]) -> tuple[dict[str, slice], int]:
  slices: dict[str, slice] = {}
  offset = 0
  for name, width in spec:
    slices[name] = slice(offset, offset + width)
    offset += width
  return slices, offset


FULL_STATE_SPEC = (
  ("arm_joint_pos", 6),
  ("arm_joint_vel", 6),
  ("effector_pos", 3),
  ("effector_yaw", 1),
  ("gripper_opening", 1),
  ("gripper_vel", 1),
  ("gripper_contact", 1),
  ("cube_pos", 3),
  ("cube_quat", 4),
  ("cube_lin_vel", 3),
  ("cube_ang_vel", 3),
)
FULL, FULL_STATE_DIM = layout(FULL_STATE_SPEC)
NUM_ACTIONS = 5
GOAL_DIM = 3

# MuJoCo qpos / qvel columns of OGBench cube-single: 6 arm joints, 8 gripper
# joints, then the cube's free joint.
ARM_QPOS = slice(0, 6)
ARM_QVEL = slice(0, 6)
CUBE_QPOS = slice(14, 21)
CUBE_QVEL = slice(14, 20)

STATE_FIELDS = (
  "qpos",
  "qvel",
  "proprio_effector_pos",
  "proprio_effector_yaw",
  "proprio_gripper_opening",
  "proprio_gripper_vel",
  "proprio_gripper_contact",
)
"""Dataset columns the full state is built from; the env's info dict carries the
same values under ``proprio/...`` keys."""


def build_full_state(fields: Mapping[str, Any]) -> np.ndarray:
  """Assemble the float32 full state from dataset-named columns.

  Accepts batched ``(..., width)`` arrays or a single step's arrays.
  """

  def col(name: str) -> np.ndarray:
    value = np.asarray(fields[name], dtype=np.float64)
    return value[..., None] if value.ndim == 0 else value

  qpos, qvel = col("qpos"), col("qvel")
  parts = [
    qpos[..., ARM_QPOS],
    qvel[..., ARM_QVEL],
    col("proprio_effector_pos"),
    col("proprio_effector_yaw"),
    col("proprio_gripper_opening"),
    col("proprio_gripper_vel"),
    col("proprio_gripper_contact"),
    qpos[..., CUBE_QPOS],
    qvel[..., CUBE_QVEL],
  ]
  state = np.concatenate(parts, axis=-1).astype(np.float32)
  if state.shape[-1] != FULL_STATE_DIM:
    raise ValueError(f"full state has {state.shape[-1]} dims, want {FULL_STATE_DIM}")
  return state


def fields_from_info(info: Mapping[str, Any]) -> dict[str, Any]:
  """Dataset-named columns from an OGBench env info dict (``proprio/x`` -> ``proprio_x``)."""
  return {key.replace("/", "_"): value for key, value in info.items()}
