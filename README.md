# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## Offline cube manipulation (OGBench)

`train_cube.py` trains SuperMimic offline on an OGBench `cube-single`
dataset exported by [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel)
(UR5e arm, one cube, 5-D end-effector actions at 20 Hz). There is no simulator
in the loop: the world model fits the dataset's transitions, and the policy
learns by backpropagating a dense pick-and-place reward through imagined
rollouts that start from dataset states.

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train_cube.py \
  --runner.dataset.path <PATH>/cube_expert_2.h5 --runner.run-name <description>
```

The dataset's own reward is a 0/1 success flag, which gives BPTT no gradient,
so `CubeRewardCfg` (`--runner.reward.*`) shapes the same goal with smooth
terms: reaching the cube, holding and lifting it, two Gaussian kernels on the
cube-to-goal distance (0.10 m and the 0.04 m success radius), and releasing it
at the goal, minus action-rate, action-size, cube-speed-at-goal and
dataset-support penalties. The support penalty keeps the arm, effector and
cube inside the range the world model was trained on. Goals mix the
dataset's own targets, hindsight cube positions from later in the same episode,
and uniform targets (`--runner.goals.*`).

The data are expert demonstrations only, so the world model never sees a
failed grasp or an empty gripper closing, and it learns that a closed gripper
carries the cube. BPTT alone exploits this: such a policy closes the gripper
short of the cube, scores 97% imagined success and 6% in the real simulator. A
behaviour-cloning term on the dataset's actions anchors the policy
(`--runner.bc-weight`, default 3; 0 disables it). During the first
`--runner.wm-warmup-iterations` iterations only the world model trains and the
actor is behaviour-cloned (`--runner.bc-pretrain`); the policy then learns
from imagination with the anchor in its loss.

Backpropagating through the learned dynamics occasionally produces gradient
spikes (1e5-1e6 against a typical ~1e2-1e3). Under one global clip they
scaled the anchor away and collapsed the policy, so the cube defaults clip the
imagination gradient on its own before adding the anchor's
(`--runner.policy.rollout-grad-clip`), drop it when it exceeds 20 times a
running mean of recent norms (`--runner.policy.rollout-grad-skip-ratio`), and
restore the last healthy actor and critic when `Policy/bc_mse` jumps
(`--runner.rollback-bc-mse`). With these, 20,000-iteration GPU runs no longer
collapse and reach 4.5-4.9 goals per episode in the real simulator against
3.4 for behaviour cloning.

Logged metrics include the world model's open-loop error on held-out episodes
(`WM/val_*`), imagined success of the current policy (`Imagined/*`, with
`Imagined/success_start` as the share of starts already at the goal) and the
behaviour-cloning error (`Policy/bc_mse`). Imagined success above what the
real simulator reports means the policy is exploiting the world model. Each
checkpoint directory under `logs/SuperMimic-Cube-OGBench/` also holds
`policy.onnx`, which maps `(state, goal, prev_action)` to an action, and keeps
every saved policy under `policies/` so the best one can be picked in the real
simulator.

Evaluate it in the real simulator from a stable-worldmodel environment
(`dm_control` has no Python 3.13 wheels, so this cannot share SuperMimic's
venv; it needs numpy, onnxruntime, gymnasium and stable_worldmodel):

```bash
python src/supermimic/scripts/eval_cube.py \
  logs/SuperMimic-Cube-OGBench/<RUN>/policy.onnx --episodes 100 [--chain-goals]
```

Episodes run for `--steps` without ending at the goal, as in the dataset.
`--seed` fixes every episode's layout, so policies are compared on the same
episodes. `success_final` asks the cube to still be at the goal at the end;
with `--chain-goals` a new target is set after each success held for
`--hold-steps`, as the demos do, and `goals_reached_mean` counts them.

To watch a policy in the simulator with Viser, the way `play.py` does for the
humanoid, first export the run's world model, then start the viewer from the
same environment as `eval_cube.py`, with `viser` and `mjviser` added:

```bash
uv run src/supermimic/scripts/export_cube_world_model.py \
  logs/SuperMimic-Cube-OGBench/<RUN> --dataset <PATH>/cube_expert_2.h5
python src/supermimic/scripts/play_cube.py logs/SuperMimic-Cube-OGBench/<RUN> --port 8080
```

The policy drives the simulator, and the world model, driven by the same
policy from its own prediction, is drawn as a translucent ghost that resyncs
to the simulator on reset, on each new target and every `--resync-steps`
steps; turn Auto resync off (or pass `--no-auto-resync`) to let it imagine
the whole episode from the reset. The floor patch marks where OGBench places
the cube and samples targets, and the target block is drawn in green. The
Policy tab pauses, steps and speeds up playback, resets episodes by seed,
chains targets, sets them with sliders or by clicking the floor (kept inside
the zone by default), and shows the predicted cube's error. The Rewards tab
scores every simulator step with the run's training reward: running-mean bars
per term, the step reward and returns, and plots of the last 200 steps.

The full export is mostly pixels. To stage it on a cluster, copy just the
columns the trainer reads:

```bash
uv run src/supermimic/scripts/strip_cube_dataset.py cube_expert_2.h5 cube_lowdim.h5
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
