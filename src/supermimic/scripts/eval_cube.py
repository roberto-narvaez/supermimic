"""Evaluate an exported cube policy in the real OGBench simulator.

Runs ``policy.onnx`` (written next to every training checkpoint) in
stable-worldmodel's ``swm/OGBCube-v0`` (single cube, ``data_collection`` mode:
random start and random target, the distribution the dataset was recorded
on). The simulator needs ``dm_control``, which has no Python 3.13 wheels, so
run this from a stable-worldmodel environment rather than SuperMimic's venv; it
needs only numpy, onnxruntime, gymnasium and stable_worldmodel:

  python supermimic/src/supermimic/scripts/eval_cube.py \
    supermimic/logs/SuperMimic-Cube-OGBench/<run>/policy.onnx --episodes 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
  from supermimic.cube_layout import (
    FULL,
    NUM_ACTIONS,
    build_full_state,
    fields_from_info,
  )
except ImportError:  # running from a foreign env: use this checkout's sources
  sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
  from supermimic.cube_layout import (
    FULL,
    NUM_ACTIONS,
    build_full_state,
    fields_from_info,
  )

TARGET_KEY = "privileged/target_block_pos"
LAYOUT_KEYS = (
  "cube.start_position",
  "cube.start_yaw",
  "cube.goal_position",
  "cube.goal_yaw",
)
GOAL_KEYS = ("cube.goal_position", "cube.goal_yaw")


def _variation(env, key: str):
  space = env.unwrapped.variation_space
  for part in key.split("."):
    space = space[part]
  return space


def seeded_layout(env, seed: int) -> dict:
  """Episode start / goal values drawn from seeded copies of the variation spaces.

  The env reseeds its variation space from OS entropy on every reset, so
  ``reset(seed=...)`` alone does not fix the layout; passing these values does,
  which makes every policy face the same episodes.
  """
  values = {}
  for i, key in enumerate(LAYOUT_KEYS):
    space = _variation(env, key)
    space.seed(seed * len(LAYOUT_KEYS) + i)
    values[key] = space.sample(set_value=False)
  return values


def set_next_target(env) -> dict:
  """Resample the goal, then set it; ``set_new_target`` alone reuses the reset goal."""
  for key in GOAL_KEYS:
    _variation(env, key).sample()
  _, info = env.unwrapped.set_new_target()
  return info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("policy", type=Path, help="policy.onnx or a run directory")
  parser.add_argument("--episodes", type=int, default=50)
  parser.add_argument("--steps", type=int, default=200, help="steps per episode")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
    "--chain-goals",
    action="store_true",
    help="after each success held --hold-steps, set a new target as the demos do",
  )
  parser.add_argument("--hold-steps", type=int, default=10)
  parser.add_argument("--output", type=Path, help="write the summary as JSON here")
  return parser.parse_args(argv)


def run_episode(env, session, seed: int, args: argparse.Namespace) -> dict:
  # CubeEnv.reset drops ``seed`` before it reaches the RNG that places the arm.
  env.unwrapped.np_random = np.random.default_rng(seed)
  _, info = env.reset(options={"variation_values": seeded_layout(env, seed)})
  # Seeds the chained targets; the reset above reseeded these spaces at random.
  for i, key in enumerate(GOAL_KEYS):
    _variation(env, key).seed(10**6 + seed * len(GOAL_KEYS) + i)
  prev_action = np.zeros((1, NUM_ACTIONS), dtype=np.float32)
  first_success: int | None = None
  goals_reached, held = 0, 0
  for t in range(args.steps):
    inputs = {
      "state": build_full_state(fields_from_info(info))[None],
      "goal": np.asarray(info[TARGET_KEY], dtype=np.float32)[None],
      "prev_action": prev_action,
    }
    (action,) = session.run(["action"], inputs)
    _, _, terminated, truncated, info = env.step(action[0])
    prev_action = action.astype(np.float32)
    if info["success"]:
      first_success = t + 1 if first_success is None else first_success
      held += 1
      if args.chain_goals and held >= args.hold_steps:
        goals_reached += 1
        held = 0
        info = set_next_target(env)
    else:
      held = 0
    if terminated or truncated:
      break
  state = build_full_state(fields_from_info(info))
  cube = state[FULL["cube_pos"]]
  return {
    "success_final": bool(info["success"]),
    "success_any": first_success is not None,
    "first_success_step": first_success,
    "goal_dist_final": float(np.linalg.norm(cube - np.asarray(info[TARGET_KEY]))),
    "goals_reached": goals_reached,
  }


def summarize(results: list[dict]) -> dict:
  firsts = [r["first_success_step"] for r in results if r["success_any"]]
  return {
    "episodes": len(results),
    "success_final": float(np.mean([r["success_final"] for r in results])),
    "success_any": float(np.mean([r["success_any"] for r in results])),
    "first_success_step_mean": float(np.mean(firsts)) if firsts else None,
    "goal_dist_final_mean": float(np.mean([r["goal_dist_final"] for r in results])),
    "goals_reached_mean": float(np.mean([r["goals_reached"] for r in results])),
  }


def main(argv: list[str] | None = None) -> dict:
  args = parse_args(argv)
  import gymnasium as gym
  import onnxruntime as ort
  import stable_worldmodel  # noqa: F401  (registers swm/* envs)

  path = args.policy / "policy.onnx" if args.policy.is_dir() else args.policy
  session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  # The dataset episodes continue past success (new targets are set), so the
  # env must not end the episode at the first success either.
  env = gym.make(
    "swm/OGBCube-v0",
    env_type="single",
    ob_type="states",
    mode="data_collection",
    terminate_at_goal=False,
  )
  results = []
  for episode in range(args.episodes):
    results.append(run_episode(env, session, args.seed + episode, args))
    r = results[-1]
    print(
      f"episode {episode:4d}: success_final={r['success_final']} "
      f"first_success={r['first_success_step']} dist={r['goal_dist_final']:.3f}"
      + (f" goals={r['goals_reached']}" if args.chain_goals else ""),
      flush=True,
    )
  env.close()
  summary = summarize(results)
  print(json.dumps(summary, indent=2))
  if args.output:
    args.output.write_text(json.dumps({"summary": summary, "episodes": results}))
  return summary


if __name__ == "__main__":
  main()
