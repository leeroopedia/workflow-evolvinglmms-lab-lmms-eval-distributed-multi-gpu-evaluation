#!/bin/bash
# Quick validation test with --limit flag
#
# Use --limit to evaluate only a few samples per rank for fast
# validation that the distributed setup is working correctly.
# With 2 GPUs and --limit 8, the total evaluated is 8 samples
# (4 per rank).
#
# Requirements:
#   pip install lmms-eval accelerate
#
# Usage:
#   bash examples/quick_test.sh

accelerate launch --num_processes=2 --main_process_port=12346 \
    -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=12845056,attn_implementation=sdpa \
    --tasks mme \
    --batch_size 1 \
    --limit 8 \
    --log_samples \
    --output_path ./output
