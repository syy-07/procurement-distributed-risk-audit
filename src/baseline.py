"""Centralized baseline model for procurement risk scoring."""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import make_pipeline


def train_majority_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Train a simple majority-class baseline."""
    model = DummyClassifier(strategy="most_frequent")
    pipe = make_pipeline(model)
    pipe.fit(X_train, y_train)
    return pipe


def train_centralized_logistic(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Train a centralized logistic regression model on pooled records."""
    model = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")
    pipe = make_pipeline(model)
    pipe.fit(X_train, y_train)
    return pipe
