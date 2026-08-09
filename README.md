# Customer Churn + LTV

**Analytics de clientes: RFM, churn e Lifetime Value**  
Autor: **Maycon Serzedelo** — Economista · Data Science orientado a negócio

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red.svg)](https://streamlit.io/)

---

## Em uma frase

Segmenta clientes com **RFM**, estima **probabilidade de churn**, calcula **LTV** simples e prioriza retenção por **risco × valor** (`P(churn) × LTV`).

---

## Problema de negócio

Reter costuma ser mais barato do que adquirir. O time de CRM precisa saber **quem** contatar primeiro: alto risco de sair **e** alto valor.

---

## Resultados (treino de referência)

Dados sintéticos · 5.000 clientes · ~35k transações · churn ≈ 3,4%

| Modelo | AUC | PR-AUC |
|--------|-----|--------|
| **Logistic** | **0.722** | 0.123 |
| Random Forest | 0.646 | 0.067 |
| XGBoost | 0.621 | 0.068 |

Saídas: `reports/retention_priority_top50.csv` · features em `data/processed/`.

---

## Arquitetura

```
Clientes + transações (CSV ou sintético)
    → RFM (R/F/M + segmentos)
    → features comportamentais
    → churn model (Logistic / RF / XGBoost)
    → LTV histórico + preditivo simples
    → ranking de retenção
    → Streamlit executivo
```

**Segmentos RFM:** Champions · Loyal · Promising · Need Attention · At Risk · Lost

---

## Quick start

```bash
git clone https://github.com/mayconserzedelo/customer-churn-ltv.git
cd customer-churn-ltv
pip install -r requirements.txt

python -m src.train
streamlit run app/streamlit_app.py
```

Sem CSV em `data/raw/`, o projeto gera dados sintéticos automaticamente.

---

## Estrutura

```
src/data.py features.py rfm.py models.py ltv.py train.py
app/streamlit_app.py
reports/retention_priority_top50.csv
```

---

## Por que importa no portfólio

- Une **CRM clássico (RFM)** com **ML**  
- Métrica de priorização legível para negócio  
- Pipeline reproduzível e dashboard pronto  

---

## Autor

**Maycon Serzedelo**  
[GitHub](https://github.com/mayconserzedelo) · [LinkedIn](https://www.linkedin.com/in/maycon-serzedelo-854972215/)

Projeto educacional / portfólio.
