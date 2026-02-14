"""
Data sharding utilities for distributing evaluation samples across GPU ranks.

Implements the round-robin interleaved sharding strategy used by lmms-eval
to partition evaluation datasets across distributed processes.

Reference: lmms_eval/utils.py (L857-870)
"""

import logging
from itertools import islice
from typing import Iterator, List, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def create_iterator(
    raw_iterator: Iterator[T],
    rank: int,
    world_size: int,
    limit: Optional[int] = None,
    offset: int = 0,
) -> Iterator[T]:
    """Create a rank-specific iterator by slicing the dataset with stride.

    Partitions an iterator across ranks using interleaved (round-robin)
    sharding. Each rank receives every ``world_size``-th element starting
    from its rank index plus the offset.

    For example, with ``world_size=4`` and 16 samples::

        Rank 0: indices [0, 4, 8, 12]
        Rank 1: indices [1, 5, 9, 13]
        Rank 2: indices [2, 6, 10, 14]
        Rank 3: indices [3, 7, 11, 15]

    This is equivalent to the lmms-eval implementation::

        islice(raw_iterator, rank + offset, offset + limit, world_size)

    Args:
        raw_iterator: The full dataset iterator to partition.
        rank: The rank of the current process (0-indexed).
        world_size: Total number of distributed processes.
        limit: Maximum number of items across all ranks. If ``None``,
            iterates through all items. Applied *after* offset.
        offset: Starting index offset applied *before* rank sharding.

    Returns:
        An iterator yielding only this rank's portion of the data.

    Raises:
        ValueError: If offset is negative.
    """
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")

    start = rank + offset
    stop = None if limit is None else offset + limit
    return islice(raw_iterator, start, stop, world_size)


def shard_dataset(
    documents: List[T],
    rank: int,
    world_size: int,
    limit: Optional[int] = None,
    offset: int = 0,
) -> List[T]:
    """Shard a list of documents across ranks.

    Convenience wrapper around :func:`create_iterator` that materializes
    the result into a list.

    Args:
        documents: Full list of evaluation documents.
        rank: Current process rank.
        world_size: Total number of processes.
        limit: Maximum total documents (across all ranks).
        offset: Starting index offset.

    Returns:
        List of documents assigned to this rank.

    Example::

        docs = list(range(100))
        rank_0_docs = shard_dataset(docs, rank=0, world_size=4)
        # rank_0_docs = [0, 4, 8, 12, ..., 96]
        rank_1_docs = shard_dataset(docs, rank=1, world_size=4)
        # rank_1_docs = [1, 5, 9, 13, ..., 97]
    """
    sharded = list(
        create_iterator(
            iter(documents),
            rank=rank,
            world_size=world_size,
            limit=limit,
            offset=offset,
        )
    )
    logger.info(
        f"Rank {rank}: sharded {len(documents)} documents -> "
        f"{len(sharded)} for this rank"
    )
    return sharded
