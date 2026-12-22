#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 {gtpo|grpo} {spatial|object|goal|long} {all|1traj} [Hydra overrides...]" >&2
    echo "Set GTPO_MODEL_PATH to the local directory of the OpenVLA-OFT SFT checkpoint." >&2
    exit 2
fi

method=$1
suite=$2
init=$3
shift 3

case "$method" in gtpo|grpo) ;; *) echo "Unknown method: $method" >&2; exit 2 ;; esac
case "$suite" in spatial|object|goal|long) ;; *) echo "Unknown LIBERO suite: $suite" >&2; exit 2 ;; esac
case "$init" in all|1traj) ;; *) echo "Unknown SFT initialization: $init" >&2; exit 2 ;; esac

: "${GTPO_MODEL_PATH:?Set GTPO_MODEL_PATH to the local OpenVLA-OFT checkpoint directory}"
if [[ ! -f "$GTPO_MODEL_PATH/config.json" ]]; then
    echo "Missing checkpoint config.json in $GTPO_MODEL_PATH" >&2
    exit 2
fi
GTPO_MODEL_PATH="$(cd -- "$GTPO_MODEL_PATH" && pwd -P)"

embodied_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_dir="$(cd -- "$embodied_dir/../.." && pwd -P)"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export ROBOT_PLATFORM=LIBERO
export LIBERO_TYPE=standard
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

exec python "$embodied_dir/train_embodied_agent.py" \
    --config-name "gtpo_libero/${init}/${suite}" "gtpo_method=$method" \
    "actor.model.model_path='$GTPO_MODEL_PATH'" "$@"
