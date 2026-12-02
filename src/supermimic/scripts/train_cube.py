"""Train SuperMimic's world model and policy offline on an OGBench cube dataset.

Example:
  uv run src/supermimic/scripts/train_cube.py \
    --runner.dataset.path ~/datasets/cube_expert_2.h5 --runner.run-name cube
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mjlab
import tyro

from supermimic.runners.cube_runner import CubeRunner, CubeRunnerCfg
from supermimic.scripts.train_utils import setup_device


@dataclass
class CubeTrainConfig:
  runner: CubeRunnerCfg = field(default_factory=CubeRunnerCfg)
  device: str | None = None


def main() -> None:
  args = tyro.cli(CubeTrainConfig, config=mjlab.TYRO_FLAGS)
  device = setup_device(args.device)
  CubeRunner(args.runner, device=device).run()


if __name__ == "__main__":
  main()
