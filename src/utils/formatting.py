"""
Result formatting utilities.

Formats evaluation results into readable tables for console output,
similar to lmms-eval's ``make_table()`` utility.

Reference: lmms_eval/utils.py (L528-678)
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def format_results_table(
    results: Dict[str, Dict[str, float]],
    title: str = "Evaluation Results",
) -> str:
    """Format evaluation results as a markdown-style table.

    Args:
        results: Nested dictionary of task_name -> metric_name -> value.
        title: Table title.

    Returns:
        Formatted string with aligned columns.

    Example::

        results = {
            "mme": {"accuracy": 0.75, "exact_match": 0.68},
            "mmmu": {"accuracy": 0.62},
        }
        print(format_results_table(results))
        # | Task | accuracy | exact_match |
        # |------|----------|-------------|
        # | mme  | 0.7500   | 0.6800      |
        # | mmmu | 0.6200   | -           |
    """
    if not results:
        return f"{title}\n(no results)"

    # Collect all metric names
    all_metrics: List[str] = []
    for task_metrics in results.values():
        for metric in task_metrics:
            if metric not in all_metrics:
                all_metrics.append(metric)

    # Build header
    header = ["Task"] + all_metrics
    col_widths = [max(len(h), 8) for h in header]

    # Measure column widths
    for task_name in results:
        col_widths[0] = max(col_widths[0], len(task_name))
    for i, metric in enumerate(all_metrics, 1):
        for task_metrics in results.values():
            val = task_metrics.get(metric)
            if val is not None:
                formatted = f"{val:.4f}" if isinstance(val, float) else str(val)
                col_widths[i] = max(col_widths[i], len(formatted))

    # Format table
    lines = [f"\n{title}", "=" * len(title)]

    # Header row
    header_row = " | ".join(
        h.ljust(w) for h, w in zip(header, col_widths)
    )
    lines.append(f"| {header_row} |")

    # Separator
    sep_row = " | ".join("-" * w for w in col_widths)
    lines.append(f"| {sep_row} |")

    # Data rows
    for task_name, task_metrics in results.items():
        cells = [task_name.ljust(col_widths[0])]
        for i, metric in enumerate(all_metrics, 1):
            val = task_metrics.get(metric)
            if val is not None:
                formatted = (
                    f"{val:.4f}" if isinstance(val, float) else str(val)
                )
            else:
                formatted = "-"
            cells.append(formatted.ljust(col_widths[i]))
        lines.append(f"| {' | '.join(cells)} |")

    return "\n".join(lines)


def save_results_json(
    results: Dict[str, Any],
    output_dir: str,
    model_name: str,
) -> Path:
    """Save evaluation results as a JSON file.

    Args:
        results: Results dictionary to save.
        output_dir: Output directory path.
        model_name: Model name for filename.

    Returns:
        Path to the saved JSON file.
    """
    output_path = Path(output_dir) / model_name
    output_path.mkdir(parents=True, exist_ok=True)

    results_file = output_path / "results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Results saved to {results_file}")
    return results_file
