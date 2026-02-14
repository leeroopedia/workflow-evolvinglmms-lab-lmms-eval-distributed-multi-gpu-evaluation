#!/bin/bash
# Distributed evaluation with 4 GPUs using PyTorch torchrun
#
# Alternative to accelerate for users who prefer PyTorch's native
# distributed launcher. The behavior is identical; only the launch
# mechanism differs.
#
# Requirements:
#   pip install lmms-eval torch
#
# Usage:
#   bash examples/torchrun_4gpu.sh

torchrun --nproc_per_node=4 \
    -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=12845056,attn_implementation=sdpa \
    --tasks mme \
    --batch_size 1 \
    --log_samples \
    --output_path ./output
