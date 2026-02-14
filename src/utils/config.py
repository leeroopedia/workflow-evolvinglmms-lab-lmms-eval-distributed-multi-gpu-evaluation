"""
Configuration loading and validation.

Loads YAML configuration files and provides typed access to evaluation
parameters including model settings, distributed options, and output paths.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")
    return config


def get_model_args_string(config: Dict[str, Any]) -> str:
    """Convert model args dict to comma-separated key=value string.

    This matches the format expected by lmms-eval's ``--model_args``
    CLI parameter.

    Args:
        config: Configuration dictionary with a ``model.args`` section.

    Returns:
        Comma-separated string of key=value pairs.

    Example::

        config = {"model": {"args": {"pretrained": "Qwen/...", "max_pixels": 12845056}}}
        get_model_args_string(config)
        # "pretrained=Qwen/...,max_pixels=12845056"
    """
    model_args = config.get("model", {}).get("args", {})
    return ",".join(f"{k}={v}" for k, v in model_args.items())


def get_tasks_list(config: Dict[str, Any]) -> List[str]:
    """Extract the list of evaluation tasks from config.

    Args:
        config: Configuration dictionary.

    Returns:
        List of task name strings.
    """
    return config.get("evaluation", {}).get("tasks", [])


def get_distributed_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract distributed execution settings.

    Args:
        config: Configuration dictionary.

    Returns:
        Dictionary with keys: ``backend``, ``num_gpus``,
        ``timeout_seconds``, ``main_process_port``.
    """
    defaults = {
        "backend": "accelerate",
        "num_gpus": 1,
        "timeout_seconds": 60000,
        "main_process_port": 12346,
    }
    dist_config = config.get("distributed", {})
    return {**defaults, **dist_config}
