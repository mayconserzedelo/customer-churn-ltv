"""Build modeling table for churn."""

from __future__ import annotations

import pandas as pd

from src.config import TARGET
from src.rfm import compute_rfm


def build_feature_table(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    rfm = compute_rfm(transactions)
    df = customers.merge(rfm, on="customer_id", how="left")

    # Fill customers with no tx edge case
    for col, val in {
        "recency": df["tenure_days"].median() if "tenure_days" in df else 999,
        "frequency": 0,
        "monetary": 0,
        "avg_ticket": 0,
        "R_score": 1,
        "F_score": 1,
        "M_score": 1,
        "RFM_score": 3,
        "segment": "Lost",
    }.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)

    return df


def get_model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    y = df[TARGET]
    num_cols = [
        c
        for c in [
            "tenure_days",
            "recency",
            "frequency",
            "monetary",
            "avg_ticket",
            "R_score",
            "F_score",
            "M_score",
            "RFM_score",
        ]
        if c in df.columns
    ]
    cat_cols = [c for c in ["region", "channel", "plan", "segment"] if c in df.columns]
    X = df[num_cols + cat_cols].copy()
    return X, y, num_cols, cat_cols
