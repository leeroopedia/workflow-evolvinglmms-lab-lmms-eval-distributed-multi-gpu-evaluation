#!/bin/bash
# Distributed evaluation with 2 GPUs using HuggingFace Accelerate
#
# This is the simplest multi-GPU setup. Each GPU processes half the
# evaluation dataset independently, and results are gathered to rank 0.
#
# Requirements:
#   pip install lmms-eval accelerate
#
# Usage:
#   bash examples/accelerate_2gpu.sh

accelerate launch --num_processes=2 --main_process_port=12346 \
    -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=12845056,attn_implementation=sdpa \
    --tasks mme \
    --batch_size 1 \
    --log_samples \
    --output_path ./output
