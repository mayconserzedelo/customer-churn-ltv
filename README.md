# Customer Churn + LTV

**Pipeline de analytics de clientes: churn, RFM e Lifetime Value**  
Autor: **Maycon Serzedelo** — Economista em transição para Data Science

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red.svg)](https://streamlit.io/)

---

## Problema de negócio

Reter clientes costuma ser mais barato do que adquirir novos. Este projeto une:

1. **RFM** — segmentação por Recência, Frequência e Valor Monetário
2. **Churn model** — probabilidade de cancelamento
3. **LTV** — valor esperado do cliente (histórico + preditivo simples)
4. **Ações recomendadas** — quem priorizar em campanhas de retenção

---

## Arquitetura

```
Transações / clientes (sintético ou CSV)
        ↓
  RFM features + behavioural features
        ↓
  Churn classifier (Logistic / RF / XGBoost)
        ↓
  LTV estimates + risk segments
        ↓
  Streamlit (visão executiva + priorização)
```

---

## Como executar

```bash
git clone https://github.com/mayconserzedelo/customer-churn-ltv.git
cd customer-churn-ltv
pip install -r requirements.txt

python -m src.train
streamlit run app/streamlit_app.py
```

Se não houver CSV em `data/raw/`, o projeto **gera dados sintéticos realistas** de e-commerce/SaaS.

---

## Entregáveis

| Módulo | Função |
|--------|--------|
| `src/data.py` | Load / synthetic transactions + customers |
| `src/rfm.py` | RFM scoring e segmentos |
| `src/features.py` | Features de churn |
| `src/models.py` | Treino e avaliação |
| `src/ltv.py` | LTV histórico e preditivo simples |
| `app/streamlit_app.py` | Dashboard executivo |

---

## Por que importa no portfólio

- Visão de **negócio + dados** (não só modelo)
- RFM clássico de CRM combinado com ML
- Priorização de retenção com base em **risco × valor**
- Código modular e demonstrável

---

## Autor

**Maycon Serzedelo**  
[GitHub](https://github.com/mayconserzedelo) · [LinkedIn](https://www.linkedin.com/in/maycon-serzedelo-854972215/)
