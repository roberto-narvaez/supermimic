"""ONNX export of the cube policy for real-env deployment.

Graph: ``(state, goal, prev_action) -> action`` where ``state`` is the
:mod:`supermimic.cube_layout` full state, so a deployment only has to gather
the env's info columns (see ``scripts/eval_cube.py``); the representation,
observation assembly, normalizer and tanh bound are baked in.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn

from supermimic.cube_layout import FULL, FULL_STATE_DIM, GOAL_DIM, NUM_ACTIONS
from supermimic.cube_representation import CubeRepresentation
from supermimic.envs.cube_world_model_env import cube_observation
from supermimic.models import GoalConditionedActor

INPUT_NAMES = ["state", "goal", "prev_action"]
OUTPUT_NAMES = ["action"]


class CubePolicyOnnx(nn.Module):
  def __init__(self, representation: CubeRepresentation, actor: GoalConditionedActor):
    super().__init__()
    self.representation = representation
    self.actor = actor

  def forward(
    self, state: torch.Tensor, goal: torch.Tensor, prev_action: torch.Tensor
  ) -> torch.Tensor:
    rep_state = self.representation.represent(state)
    obs = cube_observation(self.representation, rep_state, goal, prev_action)
    return self.actor.act(obs)


def export_cube_policy_onnx(
  representation: CubeRepresentation, actor: GoalConditionedActor, path: str | Path
) -> Path:
  # Export CPU copies; captured training updates read the live parameters by address.
  module = CubePolicyOnnx(
    copy.deepcopy(representation).cpu(), copy.deepcopy(actor).cpu()
  ).eval()
  state = torch.zeros(1, FULL_STATE_DIM)
  state[:, FULL["cube_quat"].start] = 1.0
  sample = (state, torch.zeros(1, GOAL_DIM), torch.zeros(1, NUM_ACTIONS))
  path = Path(path)
  torch.onnx.export(
    module,
    sample,
    str(path),
    export_params=True,
    opset_version=18,
    input_names=INPUT_NAMES,
    output_names=OUTPUT_NAMES,
    dynamic_axes={name: {0: "batch"} for name in INPUT_NAMES + OUTPUT_NAMES},
    dynamo=False,
  )
  return path
