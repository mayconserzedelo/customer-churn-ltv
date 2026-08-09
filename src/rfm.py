"""RFM segmentation."""

from __future__ import annotations

import pandas as pd


def compute_rfm(
    transactions: pd.DataFrame,
    snapshot_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Recency (days since last order), Frequency (n orders), Monetary (sum amount).
    """
    snapshot_date = snapshot_date or transactions["order_date"].max() + pd.Timedelta(days=1)

    rfm = (
        transactions.groupby("customer_id")
        .agg(
            recency=("order_date", lambda s: (snapshot_date - s.max()).days),
            frequency=("order_date", "count"),
            monetary=("amount", "sum"),
            avg_ticket=("amount", "mean"),
            first_order=("order_date", "min"),
            last_order=("order_date", "max"),
        )
        .reset_index()
    )

    # Quintile scores (5 = best)
    rfm["R_score"] = pd.qcut(rfm["recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(
        int
    )
    rfm["M_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(
        int
    )
    rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]

    def segment(row):
        if row["R_score"] >= 4 and row["F_score"] >= 4:
            return "Champions"
        if row["R_score"] >= 3 and row["F_score"] >= 3 and row["M_score"] >= 3:
            return "Loyal"
        if row["R_score"] >= 4 and row["F_score"] <= 2:
            return "Promising"
        if row["R_score"] <= 2 and row["F_score"] >= 3:
            return "At Risk"
        if row["R_score"] <= 2 and row["F_score"] <= 2:
            return "Lost"
        return "Need Attention"

    rfm["segment"] = rfm.apply(segment, axis=1)
    return rfm
