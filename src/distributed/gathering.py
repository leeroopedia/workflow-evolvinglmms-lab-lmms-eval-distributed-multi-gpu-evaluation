"""
Result gathering across distributed GPU ranks.

After each rank completes inference on its shard, results must be collected
to rank 0 for final metric aggregation. This module implements the
gather operations using ``torch.distributed.gather_object()``.

Reference: lmms_eval/evaluator.py (L714-756)
"""

import itertools
import logging
from typing import Any, Dict, List, Optional

import torch.distributed as dist

logger = logging.getLogger(__name__)


def gather_results(
    per_rank_samples: List[Dict[str, Any]],
    rank: int,
    world_size: int,
) -> Optional[List[Dict[str, Any]]]:
    """Gather logged samples from all ranks to rank 0.

    Uses ``torch.distributed.gather_object()`` to collect per-rank sample
    logs into a single flat list on rank 0. Non-rank-0 processes receive
    ``None``.

    In lmms-eval, this pattern is::

        full_samples = [None] * WORLD_SIZE if RANK == 0 else None
        torch.distributed.gather_object(
            obj=per_rank_samples,
            object_gather_list=full_samples,
            dst=0,
        )
        if RANK == 0:
            all_samples = list(chain.from_iterable(full_samples))

    Args:
        per_rank_samples: List of sample dictionaries from this rank.
        rank: Current process rank.
        world_size: Total number of processes.

    Returns:
        On rank 0: flattened list of all samples from all ranks.
        On other ranks: ``None``.
    """
    if world_size <= 1:
        return per_rank_samples

    gather_list = [None] * world_size if rank == 0 else None

    dist.gather_object(
        obj=per_rank_samples,
        object_gather_list=gather_list,
        dst=0,
    )

    if rank == 0:
        all_samples = list(itertools.chain.from_iterable(gather_list))
        logger.info(
            f"Gathered {len(all_samples)} samples from {world_size} ranks"
        )
        return all_samples

    return None


def gather_metrics(
    per_rank_metrics: Dict[str, List[float]],
    rank: int,
    world_size: int,
) -> Optional[Dict[str, List[float]]]:
    """Gather per-metric score lists from all ranks to rank 0.

    Each metric key maps to a list of scores computed on this rank's shard.
    After gathering, rank 0 has the full score lists across all samples.

    In lmms-eval, metrics are gathered per key::

        for metrics in task_output.sample_metrics:
            metric_list = [None] * WORLD_SIZE if RANK == 0 else None
            torch.distributed.gather_object(
                obj=task_output.sample_metrics[metrics],
                object_gather_list=metric_list,
                dst=0,
            )
            if RANK == 0:
                task_output.sample_metrics[metrics] = list(
                    chain.from_iterable(metric_list)
                )

    Args:
        per_rank_metrics: Dictionary mapping metric names to score lists
            for this rank's shard.
        rank: Current process rank.
        world_size: Total number of processes.

    Returns:
        On rank 0: dictionary with full score lists across all ranks.
        On other ranks: ``None``.
    """
    if world_size <= 1:
        return per_rank_metrics

    gathered: Dict[str, List[float]] = {}

    for metric_name, scores in per_rank_metrics.items():
        metric_gather_list = [None] * world_size if rank == 0 else None

        dist.gather_object(
            obj=scores,
            object_gather_list=metric_gather_list,
            dst=0,
        )

        if rank == 0:
            gathered[metric_name] = list(
                itertools.chain.from_iterable(metric_gather_list)
            )

    if rank == 0:
        total_samples = sum(len(v) for v in gathered.values()) // max(
            len(gathered), 1
        )
        logger.info(
            f"Gathered metrics for {len(gathered)} metric types, "
            f"~{total_samples} samples total"
        )
        return gathered

    return None
