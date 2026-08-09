"""Load or generate synthetic customer + transaction data."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import CUSTOMERS_FILE, DATA_RAW, RANDOM_STATE, TARGET, TRANSACTIONS_FILE

logger = logging.getLogger(__name__)


def _generate_synthetic(
    n_customers: int = 5000,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    customer_ids = np.arange(1, n_customers + 1)

    signup = pd.Series(
        pd.to_datetime("2022-01-01")
        + pd.to_timedelta(rng.integers(0, 900, n_customers), unit="D")
    )
    snapshot = pd.Timestamp("2025-12-31")
    tenure_days = (snapshot - signup).dt.days.clip(lower=30).astype(int).to_numpy()

    engagement = rng.beta(2, 2, n_customers)
    avg_ticket = rng.lognormal(4.2, 0.5, n_customers).clip(15, 800)
    n_orders = rng.poisson(3 + 8 * engagement, n_customers).clip(1, 60)

    logit = (
        -1.2
        - 1.5 * engagement
        - 0.002 * tenure_days
        + 0.015 * (avg_ticket / 10)
        + rng.normal(0, 0.3, n_customers)
    )
    logit = logit - 0.08 * n_orders + 1.2 * (engagement < 0.35).astype(float)
    p_churn = 1 / (1 + np.exp(-logit))
    churned = rng.binomial(1, p_churn)

    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "signup_date": signup.values,
            "tenure_days": tenure_days,
            "region": rng.choice(
                ["Sudeste", "Sul", "Nordeste", "Centro-Oeste", "Norte"], n_customers
            ),
            "channel": rng.choice(
                ["organic", "paid", "referral", "partner"],
                n_customers,
                p=[0.4, 0.3, 0.2, 0.1],
            ),
            "plan": rng.choice(["basic", "plus", "pro"], n_customers, p=[0.5, 0.35, 0.15]),
            TARGET: churned,
        }
    )

    rows = []
    for i, cid in enumerate(customer_ids):
        k = int(n_orders[i])
        max_day = max(int(tenure_days[i]), 1)
        offset = np.sort(rng.integers(0, max_day, k))
        dates = signup.iloc[i] + pd.to_timedelta(offset, unit="D")
        values = rng.lognormal(np.log(avg_ticket[i]), 0.35, k).clip(5, 2000)
        for d, v in zip(dates, values):
            rows.append(
                {"customer_id": int(cid), "order_date": d, "amount": round(float(v), 2)}
            )

    transactions = pd.DataFrame(rows)
    logger.info(
        "Synthetic data | customers=%s transactions=%s churn_rate=%.1f%%",
        len(customers),
        len(transactions),
        100 * customers[TARGET].mean(),
    )
    return customers, transactions


def load_customers_transactions() -> tuple[pd.DataFrame, pd.DataFrame]:
    c_path = DATA_RAW / CUSTOMERS_FILE
    t_path = DATA_RAW / TRANSACTIONS_FILE

    if c_path.exists() and t_path.exists():
        logger.info("Loading CSVs from data/raw")
        customers = pd.read_csv(c_path, parse_dates=["signup_date"])
        transactions = pd.read_csv(t_path, parse_dates=["order_date"])
        return customers, transactions

    customers, transactions = _generate_synthetic()
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    customers.to_csv(c_path, index=False)
    transactions.to_csv(t_path, index=False)
    logger.info("Saved synthetic CSVs to %s", DATA_RAW)
    return customers, transactions
