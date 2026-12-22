# GTPO on LIBERO

Train OpenVLA-OFT with Group Teaching Policy Optimization (GTPO) or its matched GRPO baseline. Each LIBERO suite supports two supervised initializations, giving 16 training configurations.

GTPO matches a failed rollout to the closest successful rollout in its group using temporal optimal transport over pooled visual features. It assigns more of the negative GRPO advantage to action chunks with higher transport cost. Successful rollouts keep uniform weights. The final valid chunk has unit weight because there is no subsequent observation to align.

## Choose an initialization

| Suite argument | LIBERO suite | All demonstrations | One demonstration per task |
| --- | --- | --- | --- |
| `spatial` | Spatial | [all](examples/embodiment/config/gtpo_libero/all/spatial.yaml) | [1traj](examples/embodiment/config/gtpo_libero/1traj/spatial.yaml) |
| `object` | Object | [all](examples/embodiment/config/gtpo_libero/all/object.yaml) | [1traj](examples/embodiment/config/gtpo_libero/1traj/object.yaml) |
| `goal` | Goal | [all](examples/embodiment/config/gtpo_libero/all/goal.yaml) | [1traj](examples/embodiment/config/gtpo_libero/1traj/goal.yaml) |
| `long` | Long (LIBERO-10) | [all](examples/embodiment/config/gtpo_libero/all/long.yaml) | [1traj](examples/embodiment/config/gtpo_libero/1traj/long.yaml) |

Use the same local SFT checkpoint for both methods in each pair. For `all`, use a LIBERO-130 checkpoint trained on the full demonstrations. For `1traj`, choose a suite-specific checkpoint trained on one demonstration per task. Each preset supplies the corresponding action normalization key.

## Data and checkpoints

This release targets LIBERO. Supply your own OpenVLA-OFT checkpoint directory with `config.json`, model weights, tokenizer, processor and action normalization statistics. For optional environments, set `BEHAVIOR_TASKS_FILE` to a task description JSONL file or `METAWORLD_CONFIG_FILE` to a benchmark JSON file. RoboTwin accepts a separate seed file via `seeds_path`.

## Install and inspect

Run from the repository root on each node. Replace the example path with a checkpoint directory accessible on both nodes.

```bash
bash requirements/install.sh embodied --model openvla-oft --env maniskill_libero
source .venv/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export GTPO_MODEL_PATH=/shared/models/libero-130-base
bash examples/embodiment/run_gtpo_libero.sh gtpo object all --cfg job --resolve
```

The last command prints the resolved configuration before Ray initialization. For this example, check that the suite is `libero_object`, the model path is `/shared/models/libero-130-base` and the action normalization key is `libero_130_no_noops_trajall`.

## Train and evaluate

The shared preset uses two nodes with eight GPUs each. Environment workers use ranks 0–7, rollout workers 8–15 and FSDP actors 0–15. Set `HEAD_IP` to the head node address on both nodes. Activate the environment and set the platform variables above before starting Ray.

```bash
# Head node
RLINF_NODE_RANK=0 ray start --head --node-ip-address="$HEAD_IP" --port=6379
```

```bash
# Worker node
RLINF_NODE_RANK=1 ray start --address="$HEAD_IP:6379"
```

Run GTPO and GRPO on LIBERO-Object with full demonstrations (`all`). Launch one experiment at a time on the head node. The arguments are method, suite and initialization. Additional arguments are Hydra overrides.

```bash
bash examples/embodiment/run_gtpo_libero.sh gtpo object all
bash examples/embodiment/run_gtpo_libero.sh grpo object all
```

Validation runs after each training iteration. Inspect `eval/success_once` in TensorBoard with `tensorboard --logdir ./logs/gtpo-libero`. Each method, suite, initialization and actor seed has its own log directory. Use a fresh `runner.logger.log_path` for repeat runs with the same seed. For a single training iteration, append `runner.max_steps=1`. Resume with `runner.resume_dir=/shared/path/to/checkpoints/global_step_500`.

## Training settings

The GTPO preset uses a group of 8, nearest-neighbor teachers, cosine distance, temporal window k = 30, Sinkhorn regularization 0.01, 100 iterations and exponential OT temperature annealing from 0.05 to 1.0 across simulation suites. The sampling temperature is a separate parameter. [GTPO configuration](examples/embodiment/config/gtpo_method/gtpo.yaml) · [GRPO configuration](examples/embodiment/config/gtpo_method/grpo.yaml)

The shared RLinf training preset uses actor seed 1234, learning rate 2e-5, 128 training environments, 192 evaluation environments, 8 rollout epochs and sampling temperature 1.6. Episodes allow 320 actions, or 400 for Long. The default annealing duration is 200 training iterations. Override the duration with `algorithm.ot_temperature_schedule_steps` for GTPO. [Shared settings](examples/embodiment/config/gtpo_libero/base.yaml)

## Source and tests

The launcher maps `gtpo` to RLinf’s `grpo_ot` advantage and `grpo` to the original `grpo`. The rollout model records visual features only for GTPO training. [OpenVLA-OFT](rlinf/models/embodiment/openvla_oft/rlinf/openvla_oft_action_model.py) · [Transport and teacher selection](rlinf/algorithms/ot_rewards.py) · [Advantages](rlinf/algorithms/advantages.py) · [Actor](rlinf/workers/actor/fsdp_actor_worker.py)

Run the following in the installed environment with pytest available. The tests use synthetic tensors and compose all 16 configurations without downloading checkpoints.

```bash
python -m pytest tests/unit_tests/test_gtpo_libero.py tests/unit_tests/test_grpo_ot.py
```

Source code is distributed under the [Apache 2.0 license](LICENSE).

## Acknowledgments

We thank the [RLinf](https://github.com/RLinf/RLinf) team and contributors for open-sourcing the distributed reinforcement learning framework we use to collect rollouts and train GTPO. We also thank the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [OpenVLA-OFT](https://github.com/moojink/openvla-oft) teams for sharing their benchmark and policy implementation.
