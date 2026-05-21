"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_metric_comparison(results: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a bar chart comparing selected evaluation metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = ["f1", "roc_auc", "average_precision"]
    available_metrics = [m for m in metrics if m in results.columns]
    ax = results.set_index("model")[available_metrics].plot(kind="bar", figsize=(9, 5))
    ax.set_title("Procurement Risk Scoring: Baseline vs Distributed Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path
