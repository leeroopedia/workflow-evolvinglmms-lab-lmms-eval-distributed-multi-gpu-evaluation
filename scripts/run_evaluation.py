#!/usr/bin/env python3
"""
Run distributed multi-GPU evaluation using lmms-eval.

Generates and executes the appropriate launch command (accelerate or torchrun)
based on the provided configuration.

Usage:
    python scripts/run_evaluation.py --config config/default.yaml
    python scripts/run_evaluation.py --model qwen2_5_vl --tasks mme --num_gpus 4
    python scripts/run_evaluation.py --help
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import (
    get_distributed_settings,
    get_model_args_string,
    get_tasks_list,
    load_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_accelerate_command(
    model: str,
    model_args: str,
    tasks: List[str],
    num_gpus: int,
    batch_size: int = 1,
    limit: Optional[int] = None,
    log_samples: bool = True,
    output_dir: str = "./output",
    main_process_port: int = 12346,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """Build an ``accelerate launch`` command for distributed evaluation.

    This generates the command used to launch lmms-eval across multiple
    GPUs using HuggingFace Accelerate, as shown in the example scripts::

        accelerate launch --num_processes=8 --main_process_port=12346 \\
            -m lmms_eval --model qwen2_5_vl \\
            --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct \\
            --tasks mme --batch_size 1

    Args:
        model: Registered model name (e.g., ``"qwen2_5_vl"``).
        model_args: Comma-separated model arguments string.
        tasks: List of evaluation task names.
        num_gpus: Number of GPU processes to launch.
        batch_size: Batch size per GPU.
        limit: Per-rank sample limit (``None`` = all samples).
        log_samples: Whether to log per-sample outputs.
        output_dir: Directory for evaluation results.
        main_process_port: Port for the main process.
        extra_args: Additional CLI arguments to pass through.

    Returns:
        Command as a list of strings.
    """
    cmd = [
        "accelerate", "launch",
        f"--num_processes={num_gpus}",
        f"--main_process_port={main_process_port}",
        "-m", "lmms_eval",
        "--model", model,
        f"--model_args={model_args}",
        "--tasks", ",".join(tasks),
        "--batch_size", str(batch_size),
        "--output_path", output_dir,
    ]

    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    if log_samples:
        cmd.append("--log_samples")
    if extra_args:
        cmd.extend(extra_args)

    return cmd


def build_torchrun_command(
    model: str,
    model_args: str,
    tasks: List[str],
    num_gpus: int,
    batch_size: int = 1,
    limit: Optional[int] = None,
    log_samples: bool = True,
    output_dir: str = "./output",
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """Build a ``torchrun`` command for distributed evaluation.

    Alternative to accelerate for users who prefer PyTorch's native
    distributed launcher::

        torchrun --nproc_per_node=4 -m lmms_eval \\
            --model qwen2_5_vl --tasks mme --batch_size 1

    Args:
        model: Registered model name.
        model_args: Comma-separated model arguments string.
        tasks: List of evaluation task names.
        num_gpus: Number of GPU processes per node.
        batch_size: Batch size per GPU.
        limit: Per-rank sample limit.
        log_samples: Whether to log per-sample outputs.
        output_dir: Directory for evaluation results.
        extra_args: Additional CLI arguments.

    Returns:
        Command as a list of strings.
    """
    cmd = [
        "torchrun",
        f"--nproc_per_node={num_gpus}",
        "-m", "lmms_eval",
        "--model", model,
        f"--model_args={model_args}",
        "--tasks", ",".join(tasks),
        "--batch_size", str(batch_size),
        "--output_path", output_dir,
    ]

    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    if log_samples:
        cmd.append("--log_samples")
    if extra_args:
        cmd.extend(extra_args)

    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (overrides config)",
    )
    parser.add_argument(
        "--model_args",
        type=str,
        default=None,
        help="Comma-separated model args (overrides config)",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated task names (overrides config)",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=None,
        help="Number of GPUs (overrides config)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size per GPU (overrides config)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Per-rank sample limit for quick testing",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["accelerate", "torchrun"],
        default=None,
        help="Distributed backend (overrides config)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the command without executing it",
    )

    args, extra_args = parser.parse_known_args()

    # Load config if provided
    config = {}
    if args.config:
        config = load_config(args.config)

    # Resolve parameters (CLI overrides config)
    dist_settings = get_distributed_settings(config)
    eval_settings = config.get("evaluation", {})

    model = args.model or config.get("model", {}).get("name", "qwen2_5_vl")
    model_args = args.model_args or get_model_args_string(config)
    tasks = (
        args.tasks.split(",") if args.tasks else get_tasks_list(config)
    ) or ["mme"]
    num_gpus = args.num_gpus or dist_settings["num_gpus"]
    batch_size = args.batch_size or eval_settings.get("batch_size", 1)
    limit = args.limit or eval_settings.get("limit")
    backend = args.backend or dist_settings["backend"]
    output_dir = args.output_dir or config.get("output", {}).get(
        "dir", "./output"
    )
    port = dist_settings.get("main_process_port", 12346)

    if not model_args:
        model_args = "pretrained=Qwen/Qwen2.5-VL-3B-Instruct"

    # Build command
    if backend == "torchrun":
        cmd = build_torchrun_command(
            model=model,
            model_args=model_args,
            tasks=tasks,
            num_gpus=num_gpus,
            batch_size=batch_size,
            limit=limit,
            output_dir=output_dir,
            extra_args=extra_args if extra_args else None,
        )
    else:
        cmd = build_accelerate_command(
            model=model,
            model_args=model_args,
            tasks=tasks,
            num_gpus=num_gpus,
            batch_size=batch_size,
            limit=limit,
            output_dir=output_dir,
            main_process_port=port,
            extra_args=extra_args if extra_args else None,
        )

    cmd_str = " \\\n    ".join(cmd)
    logger.info(f"Launch command:\n    {cmd_str}")

    if args.dry_run:
        print(f"\n{' '.join(cmd)}\n")
        return

    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
