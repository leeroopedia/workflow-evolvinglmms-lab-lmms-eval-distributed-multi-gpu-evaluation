#!/bin/bash
# Distributed evaluation with 8 GPUs using HuggingFace Accelerate
#
# Full-scale multi-GPU evaluation across multiple benchmarks.
# Each GPU processes 1/8 of the dataset, significantly reducing
# wall-clock time for large benchmarks.
#
# Requirements:
#   pip install lmms-eval accelerate
#   8x NVIDIA GPUs (e.g., A100 80GB)
#
# Usage:
#   bash examples/accelerate_8gpu.sh

accelerate launch --num_processes=8 --main_process_port=12346 \
    -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=12845056,attn_implementation=sdpa \
    --tasks mmmu,mme,mmlu_flan_n_shot_generative \
    --batch_size 128 \
    --log_samples \
    --output_path ./output
