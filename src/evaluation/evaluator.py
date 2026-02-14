"""
Distributed evaluation orchestrator.

Coordinates the full multi-GPU evaluation pipeline: environment setup,
data sharding, request padding, parallel inference, result gathering,
and metric aggregation. This mirrors the evaluation flow in
``lmms_eval/evaluator.py``.
"""

import collections
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch

from src.distributed.environment import DistributedEnvironment
from src.distributed.gathering import gather_metrics, gather_results
from src.distributed.padding import apply_padding, compute_padding
from src.distributed.sharding import shard_dataset
from src.evaluation.aggregation import (
    aggregate_metrics,
    consolidate_results,
)

logger = logging.getLogger(__name__)


@dataclass
class EvalRequest:
    """A single evaluation request to be processed by the model.

    Represents one input sample that the model must generate a response for.
    In lmms-eval, this corresponds to the ``Instance`` dataclass.

    Attributes:
        doc_id: Unique identifier for the source document.
        request_type: Type of request (``"generate_until"`` or ``"loglikelihood"``).
        context: The input prompt or context string.
        args: Additional arguments (generation kwargs, visual inputs, etc.).
        response: Model's response, populated after inference.
    """

    doc_id: int
    request_type: str
    context: str
    args: Dict[str, Any] = field(default_factory=dict)
    response: Optional[str] = None


@dataclass
class TaskResult:
    """Results from evaluating a single task.

    Attributes:
        task_name: Name of the evaluation task.
        samples: Per-sample logs with inputs and outputs.
        metrics: Aggregated metric scores.
        sample_metrics: Per-sample metric scores by metric name.
    """

    task_name: str
    samples: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    sample_metrics: Dict[str, List[float]] = field(default_factory=dict)


class DistributedEvaluator:
    """Orchestrates distributed multi-GPU evaluation.

    Implements the six-step evaluation pipeline:

    1. **Environment Setup**: Initialize distributed process group.
    2. **Data Sharding**: Partition evaluation data across ranks.
    3. **Request Padding**: Balance workload for FSDP/DDP sync.
    4. **Parallel Inference**: Execute model on each rank's shard.
    5. **Result Gathering**: Collect results to rank 0.
    6. **Metric Aggregation**: Compute final metrics on rank 0.

    Args:
        env: Initialized :class:`DistributedEnvironment`.
        model_fn: Callable that processes a list of
            :class:`EvalRequest` objects and returns responses.
        metric_fns: Mapping from metric name to a callable that takes
            ``(document, response)`` and returns a float score.

    Example::

        env = DistributedEnvironment()
        env.initialize()

        evaluator = DistributedEvaluator(
            env=env,
            model_fn=my_model.generate,
            metric_fns={"accuracy": compute_accuracy},
        )
        results = evaluator.evaluate(
            task_name="mme",
            documents=eval_docs,
        )
    """

    def __init__(
        self,
        env: DistributedEnvironment,
        model_fn: Callable[[List[EvalRequest]], List[str]],
        metric_fns: Optional[Dict[str, Callable]] = None,
    ) -> None:
        self.env = env
        self.model_fn = model_fn
        self.metric_fns = metric_fns or {}

    def evaluate(
        self,
        task_name: str,
        documents: List[Dict[str, Any]],
        request_type: str = "generate_until",
        limit: Optional[int] = None,
        offset: int = 0,
        bootstrap_iters: int = 100000,
    ) -> Optional[TaskResult]:
        """Run distributed evaluation on a task.

        Executes the full pipeline from data sharding through metric
        aggregation. Only rank 0 returns populated results; all other
        ranks return ``None``.

        Args:
            task_name: Name of the evaluation task.
            documents: Full list of evaluation documents.
            request_type: Type of model request.
            limit: Maximum total documents across all ranks.
            offset: Starting index offset.
            bootstrap_iters: Number of bootstrap iterations for stderr.

        Returns:
            :class:`TaskResult` on rank 0, ``None`` on other ranks.
        """
        start_time = time.time()
        logger.info(
            f"[Rank {self.env.rank}] Starting evaluation: {task_name} "
            f"({len(documents)} total documents)"
        )

        # Step 2: Data Sharding
        rank_documents = shard_dataset(
            documents,
            rank=self.env.rank,
            world_size=self.env.world_size,
            limit=limit,
            offset=offset,
        )

        # Build requests from sharded documents
        requests = self._build_requests(rank_documents, request_type)
        instance_counts = {request_type: len(requests)}

        # Step 3: Request Padding
        if self.env.is_distributed:
            device = torch.device(f"cuda:{self.env.local_rank}")
            padding_counts = compute_padding(
                instance_counts=instance_counts,
                rank=self.env.rank,
                world_size=self.env.world_size,
                device=device,
                backend=self.env.backend,
                accelerator=self.env.accelerator,
            )
            padded = apply_padding(
                {request_type: requests}, padding_counts
            )
            requests = padded[request_type]

        # Step 4: Parallel Inference
        logger.info(
            f"[Rank {self.env.rank}] Running {len(requests)} requests "
            f"({request_type})"
        )
        responses = self.model_fn(requests)
        for req, resp in zip(requests, responses):
            req.response = resp

        # Synchronize after inference
        self.env.barrier()
        logger.info(f"[Rank {self.env.rank}] Inference complete")

        # Compute per-sample metrics on this rank's shard
        rank_samples, rank_metrics = self._compute_sample_metrics(
            rank_documents, requests[: len(rank_documents)]
        )

        # Step 5: Result Gathering
        if self.env.is_distributed:
            all_samples = gather_results(
                rank_samples, self.env.rank, self.env.world_size
            )
            all_metrics = gather_metrics(
                rank_metrics, self.env.rank, self.env.world_size
            )
            self.env.barrier()
        else:
            all_samples = rank_samples
            all_metrics = rank_metrics

        # Step 6: Metric Aggregation (rank 0 only)
        if self.env.is_main_process:
            aggregated = aggregate_metrics(all_metrics, bootstrap_iters)
            result = consolidate_results(
                task_name=task_name,
                samples=all_samples,
                aggregated_metrics=aggregated,
                sample_metrics=all_metrics,
            )
            elapsed = time.time() - start_time
            logger.info(
                f"Evaluation complete: {task_name} "
                f"({elapsed:.1f}s, {len(all_samples)} samples)"
            )
            return result

        return None

    def _build_requests(
        self,
        documents: List[Dict[str, Any]],
        request_type: str,
    ) -> List[EvalRequest]:
        """Build evaluation requests from documents.

        Args:
            documents: List of document dictionaries.
            request_type: Type of model request.

        Returns:
            List of :class:`EvalRequest` objects.
        """
        requests = []
        for i, doc in enumerate(documents):
            context = doc.get("question", doc.get("text", ""))
            req = EvalRequest(
                doc_id=doc.get("id", i),
                request_type=request_type,
                context=context,
                args={
                    "doc": doc,
                    "visual": doc.get("image"),
                },
            )
            requests.append(req)
        return requests

    def _compute_sample_metrics(
        self,
        documents: List[Dict[str, Any]],
        requests: List[EvalRequest],
    ) -> tuple:
        """Compute metrics for each sample on this rank.

        Args:
            documents: Source documents for this rank.
            requests: Completed requests with responses.

        Returns:
            Tuple of (sample_logs, per_metric_scores).
        """
        sample_logs: List[Dict[str, Any]] = []
        per_metric_scores: Dict[str, List[float]] = collections.defaultdict(
            list
        )

        for doc, req in zip(documents, requests):
            sample = {
                "doc_id": req.doc_id,
                "context": req.context,
                "response": req.response,
                "target": doc.get("answer", doc.get("target", "")),
            }

            for metric_name, metric_fn in self.metric_fns.items():
                try:
                    score = metric_fn(doc, req.response)
                    sample[metric_name] = score
                    per_metric_scores[metric_name].append(score)
                except Exception as e:
                    logger.warning(
                        f"Metric '{metric_name}' failed for doc "
                        f"{req.doc_id}: {e}"
                    )
                    per_metric_scores[metric_name].append(0.0)

            sample_logs.append(sample)

        return sample_logs, dict(per_metric_scores)
