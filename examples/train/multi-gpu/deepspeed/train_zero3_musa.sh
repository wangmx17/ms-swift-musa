#!/usr/bin/env bash
set -euo pipefail

# Qwen2.5-7B-Instruct LoRA with ZeRO-3 on 2 MUSA devices.
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export TORCHADA_FORCE_CUDA_AVAILABLE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/train_zero3.sh"
