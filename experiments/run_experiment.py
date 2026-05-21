"""Run the reproducible procurement distributed risk audit experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import train_centralized_logistic, train_majority_baseline
from src.data_generator import generate_procurement_data
from src.evaluation import build_results_table, evaluate_binary_model
from src.model import train_distributed_weighted_model
from src.preprocessing import split_data
from src.visualization import plot_metric_comparison


def main() -> None:
    """Generate data, train models, evaluate, and save outputs."""
    output_dir = ROOT / "outputs"
    data_dir = ROOT / "data"
    output_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    df = generate_procurement_data(n_records=5000, n_regions=6, random_state=42)
    data_path = data_dir / "synthetic_procurement.csv"
    df.to_csv(data_path, index=False)

    X_train, X_test, y_train, y_test = split_data(df, random_state=42)

    models = {
        "majority_baseline": train_majority_baseline(X_train, y_train),
        "centralized_logistic": train_centralized_logistic(X_train, y_train),
        "distributed_weighted_nodes": train_distributed_weighted_model(X_train, y_train),
    }

    results = [evaluate_binary_model(name, model, X_test, y_test) for name, model in models.items()]
    results_table = build_results_table(results)

    results_path = output_dir / "metrics.csv"
    plot_path = output_dir / "metric_comparison.png"
    results_table.to_csv(results_path, index=False)
    plot_metric_comparison(results_table, plot_path)

    print("Synthetic data saved to:", data_path)
    print("Evaluation metrics saved to:", results_path)
    print("Metric chart saved to:", plot_path)
    print("\nResults:")
    print(results_table.to_string(index=False))

    distributed_model = models["distributed_weighted_nodes"]
    print("\nDistributed node weights:")
    for node, weight in distributed_model.node_weights.items():
        print(f"  {node}: {weight:.3f}")


if __name__ == "__main__":
    main()
