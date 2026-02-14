"""
Metric aggregation for distributed evaluation results.

After gathering per-sample scores from all ranks, rank 0 computes
aggregated metrics including means, standard errors (via bootstrap),
and group-level consolidation.

Reference: lmms_eval/evaluator_utils.py (L115-132, L382-567)
"""

import logging
import math
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.evaluation.evaluator import TaskResult

logger = logging.getLogger(__name__)


def aggregate_metrics(
    sample_metrics: Optional[Dict[str, List[float]]],
    bootstrap_iters: int = 100000,
) -> Dict[str, Dict[str, float]]:
    """Aggregate per-sample metrics into summary statistics.

    Computes the mean and bootstrap standard error for each metric.
    This mirrors lmms-eval's ``TaskOutput.calculate_aggregate_metric()``:

    .. code-block:: python

        agg_fn = task.aggregation()[metric]  # typically mean
        self.agg_metrics[metric_key] = agg_fn(items)
        stderr_fn = stderr_for_metric(metric=agg_fn, bootstrap_iters=N)
        self.agg_metrics[f"{metric}_stderr"] = stderr_fn(items)

    Args:
        sample_metrics: Dictionary mapping metric names to lists of
            per-sample scores. ``None`` on non-rank-0 processes.
        bootstrap_iters: Number of bootstrap resampling iterations
            for standard error estimation. Default is 100,000.

    Returns:
        Dictionary mapping metric names to their aggregated statistics::

            {
                "accuracy": {"value": 0.75, "stderr": 0.02, "count": 1000},
                "exact_match": {"value": 0.68, "stderr": 0.03, "count": 1000},
            }
    """
    if sample_metrics is None:
        return {}

    aggregated: Dict[str, Dict[str, float]] = {}

    for metric_name, scores in sample_metrics.items():
        if not scores:
            continue

        mean_val = float(np.mean(scores))
        stderr = bootstrap_stderr(scores, np.mean, bootstrap_iters)

        aggregated[metric_name] = {
            "value": mean_val,
            "stderr": stderr,
            "count": len(scores),
        }

        logger.info(
            f"  {metric_name}: {mean_val:.4f} "
            f"(±{stderr:.4f}, n={len(scores)})"
        )

    return aggregated


def bootstrap_stderr(
    values: List[float],
    statistic_fn: Callable = np.mean,
    num_iters: int = 100000,
    seed: int = 42,
) -> float:
    """Compute bootstrap standard error for a statistic.

    Estimates the standard error of a statistic (e.g., mean) by
    resampling with replacement and computing the standard deviation
    of the resampled statistics.

    Args:
        values: List of sample values.
        statistic_fn: Function to compute the statistic (default: mean).
        num_iters: Number of bootstrap iterations.
        seed: Random seed for reproducibility.

    Returns:
        Bootstrap standard error estimate.
    """
    if len(values) <= 1:
        return 0.0

    rng = np.random.RandomState(seed)
    arr = np.array(values)
    bootstrapped = []

    for _ in range(num_iters):
        sample = rng.choice(arr, size=len(arr), replace=True)
        bootstrapped.append(float(statistic_fn(sample)))

    return float(np.std(bootstrapped))


def consolidate_results(
    task_name: str,
    samples: Optional[List[Dict[str, Any]]],
    aggregated_metrics: Dict[str, Dict[str, float]],
    sample_metrics: Optional[Dict[str, List[float]]],
) -> TaskResult:
    """Consolidate gathered results into a TaskResult.

    Assembles the final result structure from gathered samples and
    aggregated metrics. This mirrors ``consolidate_results()`` in
    ``lmms_eval/evaluator_utils.py``.

    Args:
        task_name: Name of the evaluation task.
        samples: All per-sample logs from all ranks.
        aggregated_metrics: Aggregated metric statistics.
        sample_metrics: Raw per-sample metric scores.

    Returns:
        Populated :class:`TaskResult` with all results.
    """
    flat_metrics = {
        name: stats["value"] for name, stats in aggregated_metrics.items()
    }

    return TaskResult(
        task_name=task_name,
        samples=samples or [],
        metrics=flat_metrics,
        sample_metrics=sample_metrics or {},
    )
