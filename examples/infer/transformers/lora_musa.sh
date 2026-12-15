#!/usr/bin/env bash
set -euo pipefail

# Transformers inference with a LoRA adapter on 1 MUSA device.
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export TORCHADA_FORCE_CUDA_AVAILABLE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}"

: "${ADAPTERS:?Set ADAPTERS to the LoRA checkpoint directory}"

exec swift infer \
    --adapters "$ADAPTERS" \
    --infer_backend transformers \
    --stream true \
    --temperature 0 \
    --max_new_tokens 2048
