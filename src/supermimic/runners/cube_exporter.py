"""ONNX export of the cube policy and world model.

Policy graph: ``(state, goal, prev_action) -> action`` where ``state`` is the
:mod:`supermimic.cube_layout` full state, so a deployment only has to gather
the env's info columns (see ``scripts/eval_cube.py``); the representation,
observation assembly, normalizer and tanh bound are baked in. The world-model
graph ``(state, action) -> next_state`` lets ``scripts/play_cube.py`` draw the
model's prediction next to the simulator without SuperMimic's venv.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn

from supermimic.cube_layout import FULL, FULL_STATE_DIM, GOAL_DIM, NUM_ACTIONS
from supermimic.cube_representation import CubeRepresentation
from supermimic.envs.cube_world_model_env import cube_observation
from supermimic.models import Dynamics, GoalConditionedActor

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


WM_INPUT_NAMES = ["state", "action"]
WM_OUTPUT_NAMES = ["next_state"]


class CubeWorldModelOnnx(nn.Module):
  """One world-model step on full states, for viewers outside SuperMimic's venv."""

  def __init__(self, representation: CubeRepresentation, dynamics: Dynamics):
    super().__init__()
    self.representation = representation
    self.dynamics = dynamics

  def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    rep = self.representation
    sim_ctx = action[:, :0]  # the cube world model has no sim context
    next_aux, next_rep = self.dynamics(
      rep.represent(state), action, rep.extract_aux_state(state), sim_ctx
    )
    return rep.reconstruct_full_state(next_aux, next_rep)


def export_cube_world_model_onnx(
  representation: CubeRepresentation,
  dynamics: Dynamics,
  path: str | Path,
  metadata: dict[str, str] | None = None,
) -> Path:
  """Graph ``(state, action) -> next_state`` on :mod:`supermimic.cube_layout`
  full states; ``metadata`` is stored as ONNX metadata properties."""
  import onnx

  module = CubeWorldModelOnnx(
    copy.deepcopy(representation).cpu(), copy.deepcopy(dynamics).cpu()
  ).eval()
  state = torch.zeros(1, FULL_STATE_DIM)
  state[:, FULL["cube_quat"].start] = 1.0
  path = Path(path)
  torch.onnx.export(
    module,
    (state, torch.zeros(1, NUM_ACTIONS)),
    str(path),
    export_params=True,
    opset_version=18,
    input_names=WM_INPUT_NAMES,
    output_names=WM_OUTPUT_NAMES,
    dynamic_axes={name: {0: "batch"} for name in WM_INPUT_NAMES + WM_OUTPUT_NAMES},
    dynamo=False,
  )
  if metadata:
    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, metadata)
    onnx.save(model, str(path))
  return path
