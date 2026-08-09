"""Executive dashboard – Churn + LTV."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DATA_PROCESSED, MODEL_FILE, MODELS_DIR, REPORTS_DIR
from src.data import load_customers_transactions
from src.features import build_feature_table, get_model_matrix
from src.ltv import historical_ltv, predictive_ltv_simple, prioritize_retention
from src.rfm import compute_rfm

st.set_page_config(page_title="Churn + LTV", page_icon="👥", layout="wide")
st.title("👥 Customer Churn + LTV")
st.markdown("**Autor:** Maycon Serzedelo | Analytics de retenção e valor de cliente")
st.markdown("---")


@st.cache_data
def load_all():
    customers, transactions = load_customers_transactions()
    features = build_feature_table(customers, transactions)
    rfm = compute_rfm(transactions)
    return customers, transactions, features, rfm


customers, transactions, features, rfm = load_all()

model_path = MODELS_DIR / MODEL_FILE
if model_path.exists():
    artifact = joblib.load(model_path)
    pipe = artifact["pipeline"]
    X, y, _, _ = get_model_matrix(features)
    proba = pd.Series(pipe.predict_proba(X)[:, 1], index=features.index)
    model_name = artifact.get("model_name", "?")
    metrics = artifact.get("metrics", {})
else:
    pipe = None
    proba = pd.Series(0.2, index=features.index)
    model_name = "não treinado"
    metrics = {}
    st.warning("Modelo não encontrado. Rode: `python -m src.train`")

ltv_hist = historical_ltv(rfm)
proba_by_id = pd.Series(proba.values, index=features["customer_id"].values)
ltv_pred = predictive_ltv_simple(rfm, proba_by_id)

tab1, tab2, tab3, tab4 = st.tabs(["📊 Visão geral", "RFM", "🎯 Priorização", "ℹ️ Sobre"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clientes", f"{len(features):,}")
    c2.metric("Churn rate", f"{100 * features['churned'].mean():.1f}%")
    c3.metric("Ticket médio", f"R$ {rfm['avg_ticket'].mean():.0f}")
    c4.metric("Modelo", model_name)
    if metrics:
        st.caption(f"AUC={metrics.get('auc')} · PR-AUC={metrics.get('pr_auc')}")

    fig = px.histogram(proba, nbins=30, title="Distribuição da probabilidade de churn")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    seg = features["segment"].value_counts().reset_index()
    seg.columns = ["segment", "count"]
    fig = px.bar(seg, x="segment", y="count", title="Segmentos RFM")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        features.groupby("segment")
        .agg(customers=("customer_id", "count"), churn_rate=("churned", "mean"), monetary=("monetary", "mean"))
        .round(3),
        use_container_width=True,
    )

with tab3:
    top_n = st.slider("Top N para retenção", 20, 200, 50)
    top = prioritize_retention(features, proba, ltv_pred, top_n=top_n)
    st.subheader("Prioridade = P(churn) × LTV")
    st.dataframe(top, use_container_width=True)
    st.download_button(
        "Download CSV",
        top.to_csv(index=False).encode(),
        file_name="retention_priority.csv",
        mime="text/csv",
    )

with tab4:
    st.markdown(
        """
        Projeto de portfólio — **Maycon Serzedelo**.

        - RFM + modelo de churn + LTV simples
        - Priorização de campanhas de retenção
        - Dados sintéticos realistas se não houver CSV

        🔗 [GitHub](https://github.com/mayconserzedelo/customer-churn-ltv)
        """
    )

st.sidebar.caption("Maycon Serzedelo · Portfolio")
