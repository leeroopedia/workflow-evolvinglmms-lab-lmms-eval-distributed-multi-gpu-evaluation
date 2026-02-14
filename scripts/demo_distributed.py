#!/usr/bin/env python3
"""
Demonstrate the distributed evaluation pipeline with simulated data.

This script shows how the distributed components work together without
requiring actual GPUs or model weights. Useful for understanding the
data flow through the pipeline.

Usage:
    python scripts/demo_distributed.py
    python scripts/demo_distributed.py --num_samples 50 --world_size 4
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.distributed.sharding import create_iterator, shard_dataset
from src.distributed.padding import apply_padding
from src.evaluation.aggregation import aggregate_metrics, bootstrap_stderr
from src.utils.formatting import format_results_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_mock_documents(num_samples: int) -> List[Dict[str, Any]]:
    """Create mock evaluation documents for demonstration.

    Args:
        num_samples: Number of mock samples to generate.

    Returns:
        List of document dictionaries with question/answer pairs.
    """
    documents = []
    for i in range(num_samples):
        documents.append({
            "id": i,
            "question": f"What is shown in image_{i:04d}.jpg?",
            "answer": f"answer_{i}",
            "image": f"image_{i:04d}.jpg",
        })
    return documents


def mock_model_fn(requests: list) -> List[str]:
    """Simulate model inference by returning deterministic responses.

    Args:
        requests: List of evaluation requests.

    Returns:
        List of mock response strings.
    """
    import random
    random.seed(42)
    return [f"answer_{req.doc_id}" if random.random() > 0.3 else "wrong"
            for req in requests]


def mock_accuracy(doc: Dict[str, Any], response: str) -> float:
    """Compute exact match accuracy between response and target.

    Args:
        doc: Document dictionary with ``"answer"`` key.
        response: Model's response string.

    Returns:
        1.0 if exact match, 0.0 otherwise.
    """
    return 1.0 if response == doc.get("answer", "") else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--num_samples", type=int, default=20,
        help="Number of mock evaluation samples",
    )
    parser.add_argument(
        "--world_size", type=int, default=4,
        help="Simulated number of GPU ranks",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Distributed Multi-GPU Evaluation - Demo")
    print("=" * 60)

    # Create mock data
    documents = create_mock_documents(args.num_samples)
    print(f"\nTotal documents: {len(documents)}")
    print(f"Simulated GPU ranks: {args.world_size}")

    # Step 1: Demonstrate Data Sharding
    print(f"\n--- Step 1: Data Sharding ---")
    for rank in range(args.world_size):
        shard = shard_dataset(
            documents, rank=rank, world_size=args.world_size
        )
        doc_ids = [d["id"] for d in shard]
        print(f"  Rank {rank}: {len(shard)} docs, IDs: {doc_ids[:5]}...")

    # Step 2: Demonstrate Padding Calculation
    print(f"\n--- Step 2: Request Padding ---")
    # Simulate uneven distribution (e.g., 20 docs across 4 ranks)
    shards = {
        rank: shard_dataset(documents, rank=rank, world_size=args.world_size)
        for rank in range(args.world_size)
    }
    max_count = max(len(s) for s in shards.values())
    for rank, shard in shards.items():
        pad = max_count - len(shard)
        print(
            f"  Rank {rank}: {len(shard)} instances, "
            f"padding needed: {pad}"
        )

    # Step 3: Demonstrate Metric Aggregation
    print(f"\n--- Step 3: Simulated Metric Aggregation ---")
    import random
    random.seed(42)
    # Simulate per-sample accuracy scores gathered from all ranks
    all_scores = [1.0 if random.random() > 0.3 else 0.0
                  for _ in range(args.num_samples)]
    sample_metrics = {"accuracy": all_scores}

    aggregated = aggregate_metrics(sample_metrics, bootstrap_iters=1000)

    # Format results
    task_results = {
        "mock_benchmark": {
            metric: stats["value"]
            for metric, stats in aggregated.items()
        }
    }
    table = format_results_table(task_results, title="Demo Results")
    print(table)

    # Summary
    print(f"\n--- Pipeline Summary ---")
    print(f"  Documents per rank: ~{args.num_samples // args.world_size}")
    print(f"  Total evaluated: {args.num_samples}")
    print(f"  Accuracy: {aggregated['accuracy']['value']:.4f} "
          f"(±{aggregated['accuracy']['stderr']:.4f})")
    print(f"  Bootstrap stderr iterations: 1000 (demo; default: 100000)")
    print()


if __name__ == "__main__":
    main()
