#!/usr/bin/env bash
set -euo pipefail

# Qwen3.5-35B-A3B Megatron LoRA EP4 on 4 MUSA devices.
# Requires Megatron-MUSA Titan and Megatron-LM on PYTHONPATH.
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export PRETRAIN_MUSA_PATCH_AT_STARTUP=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/mcore.sh"
