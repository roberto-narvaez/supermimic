"""Dense, differentiable pick-and-place reward for the cube world model.

The dataset's own reward is a 0/1 success flag whose gradient is zero almost
everywhere, so BPTT through the world model cannot use it. These terms shape
the same objective (cube within ``success_threshold`` of the goal) with
Gaussian kernels, as :mod:`supermimic.utils.tracking_reward` does for motion
tracking, and smooth gates in place of stage switches. Defaults are calibrated
on ``cube_expert_2.h5``: grasps keep the effector within ~0.015 m of the cube
centre with ``gripper_opening`` ~0.56, and goals rest on the table (z = 0.02).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from supermimic.cube_representation import CubeRepresentation


@dataclass
class CubeRewardCfg:
  reach_weight: float = 1.0
  reach_std: float = 0.1
  grasp_weight: float = 1.0
  """Holding the cube (effector on the cube, gripper closed) away from the goal."""
  grasp_std: float = 0.015
  gripper_grasp_opening: float = 0.56
  """``gripper_opening`` while holding the cube (0 = fully open)."""
  gripper_closed_opening: float = 0.58
  lift_weight: float = 0.5
  """Holding the cube above the table away from the goal, as the demos do."""
  lift_height: float = 0.05
  goal_coarse_weight: float = 2.0
  goal_coarse_std: float = 0.1
  goal_fine_weight: float = 3.0
  goal_fine_std: float = 0.04
  release_weight: float = 1.0
  """Opening the gripper once the cube is at the goal."""
  action_rate_weight: float = 0.1
  action_l2_weight: float = 0.01
  settle_weight: float = 0.5
  """Cube speed at the goal."""
  support_weight: float = 20.0
  """Arm joints, effector and cube leaving the dataset's range, per unit
  excess. Keeps the policy where the world model was trained."""
  table_height: float = 0.02
  success_threshold: float = 0.04
  """The task's success radius; used for metrics only."""

  def positive_weight_sum(self) -> float:
    return sum(
      w
      for w in (
        self.reach_weight,
        self.grasp_weight,
        self.lift_weight,
        self.goal_coarse_weight,
        self.goal_fine_weight,
        self.release_weight,
      )
      if w > 0.0
    )


def cube_reward_terms(
  representation: CubeRepresentation,
  rep_state: torch.Tensor,
  goal: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  cfg: CubeRewardCfg,
) -> dict[str, torch.Tensor]:
  """Weighted per-step terms (not yet ``dt``-scaled); penalties are negative."""
  field = representation.field
  effector = field(rep_state, "effector_pos")
  cube = field(rep_state, "cube_pos")
  grip = field(rep_state, "gripper_opening")[..., 0]

  reach_sq = ((cube - effector) ** 2).sum(-1)
  goal_sq = ((cube - goal) ** 2).sum(-1)
  closed = (grip / cfg.gripper_grasp_opening).clamp(0.0, 1.0)
  grasped = torch.exp(-reach_sq / cfg.grasp_std**2) * closed
  lifted = ((cube[..., 2] - cfg.table_height) / cfg.lift_height).clamp(0.0, 1.0)
  at_goal = torch.exp(-goal_sq / cfg.goal_fine_std**2)
  opened = (1.0 - grip / cfg.gripper_closed_opening).clamp(0.0, 1.0)

  support = representation.support(rep_state)
  low, high = representation.support_bounds.unbind(0)
  excess = (low - support).clamp(min=0.0) + (support - high).clamp(min=0.0)

  return {
    "reach": cfg.reach_weight * torch.exp(-reach_sq / cfg.reach_std**2),
    "grasp": cfg.grasp_weight * grasped * (1.0 - at_goal),
    "lift": cfg.lift_weight * grasped * lifted * (1.0 - at_goal),
    "goal_coarse": cfg.goal_coarse_weight
    * torch.exp(-goal_sq / cfg.goal_coarse_std**2),
    "goal_fine": cfg.goal_fine_weight * at_goal,
    "release": cfg.release_weight * at_goal * opened,
    "action_rate": -cfg.action_rate_weight * ((action - last_action) ** 2).sum(-1),
    "action_l2": -cfg.action_l2_weight * (action**2).sum(-1),
    "settle": -cfg.settle_weight
    * at_goal
    * (field(rep_state, "cube_lin_vel") ** 2).sum(-1),
    "support": -cfg.support_weight * excess.sum(-1),
  }


def cube_success(
  rep_state: torch.Tensor, goal: torch.Tensor, cfg: CubeRewardCfg
) -> torch.Tensor:
  """The task's success test: cube centre within ``success_threshold`` of the goal."""
  cube = CubeRepresentation.field(rep_state, "cube_pos")
  return (cube - goal).norm(dim=-1) <= cfg.success_threshold
