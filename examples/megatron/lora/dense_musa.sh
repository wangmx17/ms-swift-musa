#!/usr/bin/env bash
set -euo pipefail

# Qwen2.5-7B-Instruct Megatron LoRA TP2 + SP on 2 MUSA devices.
# Requires Megatron-MUSA Titan and Megatron-LM on PYTHONPATH.
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export PRETRAIN_MUSA_PATCH_AT_STARTUP=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/dense.sh"
