"""Evaluation utilities for procurement risk-scoring experiments."""

from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary_model(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float | str]:
    """Evaluate a model exposing predict and optionally predict_proba."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = y_pred

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score) if len(np.unique(y_test)) == 2 else np.nan,
        "average_precision": average_precision_score(y_test, y_score),
    }


def build_results_table(results: list[Dict[str, float | str]]) -> pd.DataFrame:
    """Convert metric dictionaries into a rounded results table."""
    df = pd.DataFrame(results)
    metric_cols = [c for c in df.columns if c != "model"]
    df[metric_cols] = df[metric_cols].astype(float).round(4)
    return df
