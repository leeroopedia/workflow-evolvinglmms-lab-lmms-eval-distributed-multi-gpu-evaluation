"""
Distributed computing primitives for multi-GPU evaluation.

Provides environment setup, data sharding, request padding,
and result gathering across distributed processes.
"""

from src.distributed.environment import DistributedEnvironment
from src.distributed.sharding import create_iterator, shard_dataset
from src.distributed.padding import compute_padding, apply_padding
from src.distributed.gathering import gather_results, gather_metrics

__all__ = [
    "DistributedEnvironment",
    "create_iterator",
    "shard_dataset",
    "compute_padding",
    "apply_padding",
    "gather_results",
    "gather_metrics",
]
