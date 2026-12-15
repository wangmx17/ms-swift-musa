#!/usr/bin/env bash
set -euo pipefail

# Megatron TP2 LoRA merge to Hugging Face on 2 MUSA devices.
# Requires Megatron-MUSA Titan and Megatron-LM on PYTHONPATH.
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export PRETRAIN_MUSA_PATCH_AT_STARTUP=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1}"

: "${ADAPTERS:?Set ADAPTERS to the LoRA checkpoint directory}"

export NPROC_PER_NODE=2
exec megatron export \
    --adapters "$ADAPTERS" \
    --tensor_model_parallel_size 2 \
    --to_hf true \
    --merge_lora true \
    --torch_dtype bfloat16 \
    --output_dir "${OUTPUT_DIR:-${ADAPTERS%/}-merged}"
