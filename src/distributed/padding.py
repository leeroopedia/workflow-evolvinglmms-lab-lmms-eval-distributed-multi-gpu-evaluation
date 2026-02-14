"""
Request padding for balanced workload distribution across GPU ranks.

FSDP and DDP require synchronized forward passes, meaning all ranks must
process the same number of batches. When data is unevenly distributed
(due to dataset size not dividing evenly), shorter queues are padded with
duplicate requests to prevent deadlocks.

Reference: lmms_eval/evaluator.py (L463, L547-577)
"""

import collections
import logging
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def compute_padding(
    instance_counts: Dict[str, int],
    rank: int,
    world_size: int,
    device: torch.device,
    backend: str = "accelerate",
    accelerator: Optional[object] = None,
) -> Dict[str, int]:
    """Compute the number of padding requests needed per request type.

    Each rank reports how many instances it has for each request type.
    The maximum across ranks is found, and each rank pads up to that
    maximum. This ensures all ranks process the same number of forward
    passes, which is required for FSDP/DDP synchronization.

    In lmms-eval, this is computed as::

        instances_rnk = torch.tensor(len(task._instances), device=lm.device)
        gathered_item = accelerator.gather(instances_rnk)
        numpad = max(gathered_item) - gathered_item[lm.rank]

    Args:
        instance_counts: Mapping from request type (e.g., ``"generate_until"``,
            ``"loglikelihood"``) to the number of instances on this rank.
        rank: Current process rank.
        world_size: Total number of processes.
        device: Torch device for tensor operations.
        backend: Distributed backend (``"accelerate"`` or ``"torchrun"``).
        accelerator: HuggingFace Accelerator instance (required if
            backend is ``"accelerate"``).

    Returns:
        Dictionary mapping request type to the number of padding
        instances this rank needs to add.
    """
    if world_size <= 1:
        return {}

    padding_requests: Dict[str, int] = {}

    for reqtype, count in instance_counts.items():
        instances_tensor = torch.tensor(count, device=device)
        gathered = _gather_counts(
            instances_tensor, world_size, backend, accelerator
        )

        max_count = max(gathered)
        numpad = max_count - gathered[rank]
        if numpad > 0:
            padding_requests[reqtype] = numpad
            logger.info(
                f"Rank {rank}: padding '{reqtype}' with {numpad} requests "
                f"(local={gathered[rank]}, max={max_count})"
            )

    return padding_requests


def _gather_counts(
    local_count: torch.Tensor,
    world_size: int,
    backend: str,
    accelerator: Optional[object],
) -> List[int]:
    """Gather instance counts from all ranks.

    Args:
        local_count: Scalar tensor with this rank's count.
        world_size: Number of processes.
        backend: ``"accelerate"`` or ``"torchrun"``.
        accelerator: Accelerator instance for the ``"accelerate"`` backend.

    Returns:
        List of counts, one per rank.
    """
    if backend == "accelerate" and accelerator is not None:
        gathered = accelerator.gather(local_count)
        return gathered.cpu().detach().numpy().tolist()
    else:
        gathered = torch.zeros(
            world_size, dtype=local_count.dtype, device=local_count.device
        )
        torch.distributed.all_gather_into_tensor(gathered, local_count)
        return gathered.cpu().detach().numpy().tolist()


def apply_padding(
    requests: Dict[str, List],
    padding_counts: Dict[str, int],
) -> Dict[str, List]:
    """Apply padding to request lists by duplicating the last request.

    For each request type that needs padding, the last request in the
    list is duplicated the required number of times. The padded requests
    will be processed by the model but their results are discarded
    during aggregation.

    Args:
        requests: Mapping from request type to list of request objects.
        padding_counts: Mapping from request type to number of padding
            copies needed (from :func:`compute_padding`).

    Returns:
        New dictionary with padded request lists.

    Example::

        requests = {"generate_until": [req1, req2, req3]}
        padding = {"generate_until": 2}
        padded = apply_padding(requests, padding)
        # padded["generate_until"] == [req1, req2, req3, req3, req3]
    """
    padded_requests: Dict[str, List] = {}

    for reqtype, reqs in requests.items():
        padded = list(reqs)
        numpad = padding_counts.get(reqtype, 0)
        if numpad > 0 and len(reqs) > 0:
            template = reqs[-1]
            padded.extend([template] * numpad)
            logger.info(
                f"Padded '{reqtype}': {len(reqs)} -> {len(padded)} requests"
            )
        padded_requests[reqtype] = padded

    return padded_requests
