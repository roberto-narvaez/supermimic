"""Export a cube run's world model to ONNX for ``play_cube.py``.

Writes ``<run_dir>/world_model.onnx``: one step ``(state, action) -> next_state``
on :mod:`supermimic.cube_layout` full states. The world model predicts the
gripper opening but not the 8 finger joints, so a per-joint linear fit
``finger_qpos = intercept + slope * opening`` from the dataset is stored in the
ONNX metadata (``gripper_qpos_fit``) for drawing the prediction, next to the
dataset ranges the reward's support penalty uses (``support_bounds``).

  uv run src/supermimic/scripts/export_cube_world_model.py \
    logs/SuperMimic-Cube-OGBench/<run> --dataset cube_expert_2.h5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from supermimic.cube_layout import CUBE_QPOS
from supermimic.runners.cube_exporter import export_cube_world_model_onnx
from supermimic.runners.cube_runner import (
  CubeRunnerCfg,
  build_cube_models,
  load_checkpoint,
)

FINGER_QPOS = slice(6, CUBE_QPOS.start)


def fit_gripper_qpos(dataset: Path, rows: int) -> dict:
  """Least-squares ``qpos[6:14] = intercept + slope * gripper_opening``."""
  with h5py.File(dataset, "r") as f:
    n = min(rows, f["qpos"].shape[0])
    fingers = f["qpos"][:n, FINGER_QPOS]
    opening = f["proprio_gripper_opening"][:n].reshape(-1)
  design = np.stack([np.ones_like(opening), opening], axis=-1)
  coef, *_ = np.linalg.lstsq(design, fingers, rcond=None)
  return {
    "qpos_start": FINGER_QPOS.start,
    "intercept": coef[0].tolist(),
    "slope": coef[1].tolist(),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("run_dir", type=Path, help="directory with world_model.pt")
  parser.add_argument("--dataset", type=Path, required=True)
  parser.add_argument("--fit-rows", type=int, default=200_000)
  args = parser.parse_args()

  raw = json.loads((args.run_dir / "config.json").read_text())
  cfg = CubeRunnerCfg(
    dt=raw["dt"],
    dynamics_hidden_dims=tuple(raw["dynamics_hidden_dims"]),
    actor_hidden_dims=tuple(raw["actor_hidden_dims"]),
    critic_hidden_dims=tuple(raw["critic_hidden_dims"]),
  )
  models = build_cube_models(cfg, "cpu")
  load_checkpoint(models, args.run_dir, "cpu")
  fit = fit_gripper_qpos(args.dataset.expanduser(), args.fit_rows)
  path = export_cube_world_model_onnx(
    models.representation,
    models.dynamics,
    args.run_dir / "world_model.onnx",
    metadata={
      "gripper_qpos_fit": json.dumps(fit),
      "dt": str(cfg.dt),
      "support_bounds": json.dumps(models.representation.support_bounds.cpu().tolist()),
    },
  )
  print(f"[INFO] Wrote {path}")


if __name__ == "__main__":
  main()
