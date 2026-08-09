"""Train churn model and export prioritization table."""

from __future__ import annotations

import logging
import sys

import pandas as pd

from src.config import DATA_PROCESSED, REPORTS_DIR
from src.data import load_customers_transactions
from src.features import build_feature_table, get_model_matrix
from src.ltv import historical_ltv, predictive_ltv_simple, prioritize_retention
from src.models import train_churn_models
from src.rfm import compute_rfm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train")


def main() -> None:
    logger.info("=== Customer Churn + LTV training ===")
    customers, transactions = load_customers_transactions()
    features = build_feature_table(customers, transactions)
    X, y, num_cols, cat_cols = get_model_matrix(features)

    logger.info("Features shape=%s | churn rate=%.1f%%", X.shape, 100 * y.mean())
    pipe, metrics, proba = train_churn_models(X, y, num_cols, cat_cols)

    rfm = compute_rfm(transactions)
    hist = historical_ltv(rfm)
    # align proba to customer_id
    proba_by_id = pd.Series(proba.values, index=features["customer_id"].values)
    ltv_pred = predictive_ltv_simple(rfm, proba_by_id)

    top = prioritize_retention(features, proba, ltv_pred, top_n=50)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    features.assign(DATA_PROCESSED / "customer_features.csv", index=False)
    top.to_csv(REPORTS_DIR / "retention_priority_top50.csv", index=False)

    print("\nBest model:", metrics)
    print("\nTop 10 retention priorities:")
    print(top.head(10).to_string(index=False))
    logger.info("=== Done ===")


if __name__ == "__main__":
    main()
