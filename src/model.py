"""Lightweight distributed-learning model using partitioned procurement nodes.

This module simulates a distributed computing setting on a laptop. Each region
trains a local logistic-regression model. The improved method aggregates local
probability estimates using validation-derived node weights, avoiding direct
pooling of all raw node records during model fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import NODE_COLUMN, make_pipeline


@dataclass
class LocalNodeModel:
    """Container for one regional node model."""

    node_name: str
    model: Pipeline
    validation_ap: float
    n_train: int


class WeightedDistributedRiskModel:
    """Aggregate region-level models with validation-weighted probabilities."""

    def __init__(self, min_node_records: int = 80, random_state: int = 42):
        self.min_node_records = min_node_records
        self.random_state = random_state
        self.local_models: List[LocalNodeModel] = []
        self.node_weights: Dict[str, float] = {}

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "WeightedDistributedRiskModel":
        """Train local models on regional partitions and compute aggregation weights."""
        train_df = X_train.copy()
        train_df["_target"] = y_train.to_numpy()
        self.local_models = []

        for node_name, node_df in train_df.groupby(NODE_COLUMN):
            if len(node_df) < self.min_node_records or node_df["_target"].nunique() < 2:
                continue

            local_X = node_df.drop(columns=["_target"])
            local_y = node_df["_target"]
            X_local_train, X_local_val, y_local_train, y_local_val = train_test_split(
                local_X,
                local_y,
                test_size=0.25,
                random_state=self.random_state,
                stratify=local_y,
            )

            pipe = make_pipeline(
                LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")
            )
            pipe.fit(X_local_train, y_local_train)
            val_scores = pipe.predict_proba(X_local_val)[:, 1]
            validation_ap = average_precision_score(y_local_val, val_scores)

            self.local_models.append(
                LocalNodeModel(
                    node_name=str(node_name),
                    model=pipe,
                    validation_ap=float(validation_ap),
                    n_train=len(X_local_train),
                )
            )

        if not self.local_models:
            raise ValueError("No valid local node models were trained. Increase dataset size.")

        raw_weights = np.array(
            [max(0.001, m.validation_ap) * np.sqrt(m.n_train) for m in self.local_models]
        )
        normalized = raw_weights / raw_weights.sum()
        self.node_weights = {
            m.node_name: float(w) for m, w in zip(self.local_models, normalized)
        }
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probabilities from validation-weighted local models."""
        if not self.local_models:
            raise ValueError("Model must be fitted before prediction.")

        weighted_scores = np.zeros(len(X))
        for local in self.local_models:
            weight = self.node_weights[local.node_name]
            weighted_scores += weight * local.model.predict_proba(X)[:, 1]
        return np.column_stack([1 - weighted_scores, weighted_scores])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels using a probability threshold."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def train_distributed_weighted_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> WeightedDistributedRiskModel:
    """Train the improved distributed risk-scoring model."""
    model = WeightedDistributedRiskModel(random_state=random_state)
    model.fit(X_train, y_train)
    return model
