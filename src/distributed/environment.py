"""
Distributed environment setup for multi-GPU evaluation.

Initializes the distributed process group using either HuggingFace Accelerate
or PyTorch torchrun. Handles rank detection, world size configuration, and
process group timeout settings.

Reference: lmms_eval/__main__.py (L493-503)
"""

import logging
import os
from datetime import timedelta
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


class DistributedEnvironment:
    """Manages the distributed execution environment for multi-GPU evaluation.

    Supports two backends:
    - ``accelerate``: Uses HuggingFace Accelerate to manage process groups.
    - ``torchrun``: Uses PyTorch's native distributed launch utility.

    The backend is auto-detected from environment variables set by the
    launcher (``accelerate launch`` or ``torchrun``).

    Args:
        backend: Distributed backend to use. One of ``"accelerate"`` or
            ``"torchrun"``. If ``None``, auto-detects from the environment.
        timeout_seconds: Process group initialization timeout in seconds.
            A generous default (60000s) prevents timeouts during long evals.

    Example::

        env = DistributedEnvironment(timeout_seconds=60000)
        env.initialize()
        print(f"Rank {env.rank}/{env.world_size}")
    """

    def __init__(
        self,
        backend: Optional[str] = None,
        timeout_seconds: int = 60000,
    ) -> None:
        self.backend = backend
        self.timeout_seconds = timeout_seconds
        self.accelerator = None
        self._rank: int = 0
        self._local_rank: int = 0
        self._world_size: int = 1
        self._is_initialized: bool = False

    @property
    def rank(self) -> int:
        """Global rank of the current process."""
        return self._rank

    @property
    def local_rank(self) -> int:
        """Local rank on the current node."""
        return self._local_rank

    @property
    def world_size(self) -> int:
        """Total number of distributed processes."""
        return self._world_size

    @property
    def is_main_process(self) -> bool:
        """Whether this is the main (rank 0) process."""
        return self._rank == 0

    @property
    def is_distributed(self) -> bool:
        """Whether running in distributed mode (world_size > 1)."""
        return self._world_size > 1

    def initialize(self) -> None:
        """Initialize the distributed environment.

        If ``torch.distributed`` is already initialized (e.g., by the launcher),
        reads rank/world_size from the existing process group. Otherwise,
        creates a new Accelerator with the configured timeout.

        This mirrors the initialization logic in ``lmms_eval/__main__.py``:

        .. code-block:: python

            if torch.distributed.is_initialized():
                accelerator = None
                is_main_process = torch.distributed.get_rank() == 0
            else:
                kwargs_handler = InitProcessGroupKwargs(
                    timeout=timedelta(seconds=60000)
                )
                accelerator = Accelerator(kwargs_handlers=[kwargs_handler])
        """
        if self._is_initialized:
            logger.warning("Distributed environment already initialized")
            return

        if dist.is_available() and dist.is_initialized():
            self._init_from_existing_process_group()
        elif self.backend == "torchrun" or self._detect_torchrun():
            self._init_torchrun()
        else:
            self._init_accelerate()

        self._is_initialized = True
        logger.info(
            "Distributed environment initialized: "
            f"rank={self._rank}, local_rank={self._local_rank}, "
            f"world_size={self._world_size}, backend={self.backend}"
        )

    def _detect_torchrun(self) -> bool:
        """Detect if launched via torchrun from environment variables."""
        return "LOCAL_RANK" in os.environ and "RANK" in os.environ

    def _init_from_existing_process_group(self) -> None:
        """Read rank/world_size from an already-initialized process group."""
        self._rank = dist.get_rank()
        self._world_size = dist.get_world_size()
        self._local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.backend = "torchrun"
        logger.info("Using existing distributed process group")

    def _init_torchrun(self) -> None:
        """Initialize from torchrun environment variables."""
        self._rank = int(os.environ.get("RANK", 0))
        self._local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self._world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.backend = "torchrun"

        if not dist.is_initialized() and self._world_size > 1:
            dist.init_process_group(
                backend="nccl",
                timeout=timedelta(seconds=self.timeout_seconds),
            )

    def _init_accelerate(self) -> None:
        """Initialize using HuggingFace Accelerate.

        Creates an ``Accelerator`` instance with a generous timeout to handle
        long-running evaluation workloads without process group expiration.
        """
        try:
            from accelerate import Accelerator
            from accelerate.utils import InitProcessGroupKwargs
        except ImportError:
            logger.info("Accelerate not available, running in single-GPU mode")
            self.backend = "single"
            return

        kwargs_handler = InitProcessGroupKwargs(
            timeout=timedelta(seconds=self.timeout_seconds),
        )
        self.accelerator = Accelerator(kwargs_handlers=[kwargs_handler])
        self._rank = self.accelerator.process_index
        self._local_rank = self.accelerator.local_process_index
        self._world_size = self.accelerator.num_processes
        self.backend = "accelerate"

    def barrier(self) -> None:
        """Synchronize all processes at a barrier point.

        Uses the appropriate barrier mechanism depending on the backend.
        This is critical after inference to ensure all ranks complete before
        result gathering, and after gathering before metric aggregation.
        """
        if not self.is_distributed:
            return

        if self.backend == "accelerate" and self.accelerator is not None:
            self.accelerator.wait_for_everyone()
        elif dist.is_initialized():
            dist.barrier()

    def cleanup(self) -> None:
        """Clean up the distributed environment."""
        if dist.is_initialized():
            dist.destroy_process_group()
        self._is_initialized = False
        logger.info("Distributed environment cleaned up")
