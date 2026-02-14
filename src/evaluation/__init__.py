"""
Evaluation orchestration for distributed multi-GPU benchmarking.

Contains the main evaluation pipeline that coordinates data sharding,
parallel inference, result gathering, and metric aggregation.
"""

from src.evaluation.evaluator import DistributedEvaluator
from src.evaluation.aggregation import (
    aggregate_metrics,
    bootstrap_stderr,
    consolidate_results,
)

__all__ = [
    "DistributedEvaluator",
    "aggregate_metrics",
    "bootstrap_stderr",
    "consolidate_results",
]
