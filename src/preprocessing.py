"""Preprocessing utilities for procurement risk models."""

from __future__ import annotations

from typing import Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "synthetic_risk_label"
NODE_COLUMN = "region"

NUMERIC_FEATURES = [
    "estimated_value",
    "num_bidders",
    "bid_spread",
    "award_delay_days",
    "contract_modifications",
    "supplier_prior_awards",
]
CATEGORICAL_FEATURES = ["region", "category", "procedure_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create a reusable preprocessing transformer."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into train/test sets with stratification."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def make_pipeline(estimator) -> Pipeline:
    """Attach preprocessing to an estimator."""
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("model", estimator)])
