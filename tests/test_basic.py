"""Basic tests for the research prototype."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import train_centralized_logistic
from src.data_generator import generate_procurement_data
from src.evaluation import evaluate_binary_model
from src.model import train_distributed_weighted_model
from src.preprocessing import split_data


def test_data_generator_has_expected_columns():
    df = generate_procurement_data(n_records=300, n_regions=3, random_state=7)
    expected = {
        "record_id",
        "region",
        "supplier_id",
        "category",
        "procedure_type",
        "estimated_value",
        "num_bidders",
        "bid_spread",
        "award_delay_days",
        "contract_modifications",
        "supplier_prior_awards",
        "synthetic_risk_label",
    }
    assert expected.issubset(df.columns)
    assert len(df) == 300
    assert set(df["synthetic_risk_label"].unique()).issubset({0, 1})


def test_centralized_model_runs_end_to_end():
    df = generate_procurement_data(n_records=600, n_regions=4, random_state=11)
    X_train, X_test, y_train, y_test = split_data(df, random_state=11)
    model = train_centralized_logistic(X_train, y_train)
    metrics = evaluate_binary_model("centralized", model, X_test, y_test)
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["average_precision"] <= 1


def test_distributed_model_trains_local_nodes():
    df = generate_procurement_data(n_records=900, n_regions=4, random_state=13)
    X_train, X_test, y_train, _ = split_data(df, random_state=13)
    model = train_distributed_weighted_model(X_train, y_train, random_state=13)
    probabilities = model.predict_proba(X_test)[:, 1]
    assert len(model.local_models) >= 2
    assert abs(sum(model.node_weights.values()) - 1.0) < 1e-6
    assert len(probabilities) == len(X_test)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
