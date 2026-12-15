#!/usr/bin/env bash
set -euo pipefail

# resuming Qwen2.5-7B-Instruct LoRA SFT on 1 MUSA device.
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export TORCHADA_FORCE_CUDA_AVAILABLE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}"

: "${CHECKPOINT:?Set CHECKPOINT to a LoRA SFT training checkpoint, e.g. output/v0-.../checkpoint-50}"

exec swift sft \
    --model Qwen/Qwen2.5-7B-Instruct \
    --tuner_type lora \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
              'AI-ModelScope/alpaca-gpt4-data-en#500' \
              'swift/self-cognition#500' \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 16 \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2048 \
    --output_dir output \
    --system 'You are a helpful assistant.' \
    --warmup_ratio 0.05 \
    --dataset_num_proc 4 \
    --dataloader_num_workers 4 \
    --model_author swift \
    --model_name swift-robot \
    --resume_from_checkpoint "$CHECKPOINT"
