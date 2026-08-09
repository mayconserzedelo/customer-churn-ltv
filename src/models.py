"""Churn model training."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

from src.config import METRICS_FILE, MODEL_FILE, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE

logger = logging.getLogger(__name__)


def build_pipeline(num_cols: list[str], cat_cols: list[str], model: Any) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )
    return Pipeline([("prep", pre), ("model", model)])


def train_churn_models(
    X: pd.DataFrame,
    y: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
) -> tuple[Pipeline, dict, pd.DataFrame]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    candidates: dict[str, Any] = {
        "logistic": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    if XGBClassifier is not None:
        spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        candidates["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=spw,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="auc",
        )

    rows = []
    best_auc = -1.0
    best_pipe = None
    best_name = None
    best_metrics: dict = {}

    for name, clf in candidates.items():
        pipe = build_pipeline(num_cols, cat_cols, clf)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        pr = average_precision_score(y_test, proba)
        metrics = {"model": name, "auc": round(float(auc), 4), "pr_auc": round(float(pr), 4)}
        rows.append(metrics)
        logger.info("%s | AUC=%.4f PR-AUC=%.4f", name, auc, pr)
        if auc > best_auc:
            best_auc = auc
            best_pipe = pipe
            best_name = name
            best_metrics = metrics

    results = pd.DataFrame(rows).sort_values("auc", ascending=False)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": best_pipe,
            "model_name": best_name,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "metrics": best_metrics,
        },
        MODELS_DIR / MODEL_FILE,
    )
    with open(REPORTS_DIR / METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump({"best": best_metrics, "all": results.to_dict(orient="records")}, f, indent=2)

    # Full-data probabilities for prioritization
    full_proba = pd.Series(best_pipe.predict_proba(X)[:, 1], index=X.index)

    return best_pipe, best_metrics, full_proba  # type: ignore
