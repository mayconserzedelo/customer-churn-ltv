"""Simple LTV estimates."""

from __future__ import annotations

import pandas as pd


def historical_ltv(rfm: pd.DataFrame) -> pd.Series:
    """Proxy: monetary value observed so far."""
    return rfm.set_index("customer_id")["monetary"].rename("ltv_historical")


def predictive_ltv_simple(
    rfm: pd.DataFrame,
    churn_proba: pd.Series,
    horizon_orders: float = 3.0,
) -> pd.Series:
    """
    Very simple predictive LTV:
    expected remaining value ≈ (1 - p_churn) * avg_ticket * expected future orders.
    """
    df = rfm.set_index("customer_id").copy()
    p = churn_proba.reindex(df.index).fillna(churn_proba.mean())
    expected = (1 - p) * df["avg_ticket"] * horizon_orders
    # Blend with history
    ltv = df["monetary"] * 0.5 + expected * 0.5
    return ltv.rename("ltv_pred")


def prioritize_retention(
    features: pd.DataFrame,
    churn_proba: pd.Series,
    ltv: pd.Series,
    top_n: int = 100,
) -> pd.DataFrame:
    """
    Rank customers by risk × value (high churn prob and high LTV first).
    """
    df = features[["customer_id"]].copy()
    if "segment" in features.columns:
        df["segment"] = features["segment"].values
    df["churn_proba"] = churn_proba.values
    df["ltv"] = ltv.reindex(features["customer_id"]).values
    df["priority_score"] = df["churn_proba"] * df["ltv"]
    return df.sort_values("priority_score", ascending=False).head(top_n)
