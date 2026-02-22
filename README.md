# 📡 Telco Customer Churn Analysis

A complete end-to-end data analytics project using the **IBM Telco Customer Churn** public dataset (7,043 real customer records).

**Best model: Logistic Regression — AUC-ROC = 0.87**

---

## 📸 Project Preview

### Interactive Dashboard
![Telco Churn Dashboard](dashboard_overview.png)

### Executive Summary Report
![Executive Summary](executive_summary.png)

---

## 📊 Project Overview

This project analyzes what drives customer churn in a telecom subscriber base, validates those drivers statistically, builds predictive ML models, and delivers actionable business recommendations.

| Area | What was done |
|------|--------------|
| **EDA** | Distributions, segment profiles, churn rates by contract / internet / payment |
| **Statistical Testing** | Chi-square tests (9 variables) + point-biserial correlations — 6/9 predictors significant at p < 0.05 |
| **Predictive Modeling** | Logistic Regression, Random Forest, Decision Tree, Gradient Boosting — compared by AUC, F1, CV score |
| **Risk Scoring** | Every active customer scored with individual churn probability (0–100%) and risk tier |
| **Business Output** | Executive summary report + interactive dashboard + scored customer CSV |

---

## 🔑 Key Findings

| Finding | Evidence |
|---------|----------|
| Month-to-month customers churn at **41.4%** vs 3.2% for 2-year contracts | χ² p < 0.0001, Cramér's V = 0.47 |
| Fiber optic churn (**39.7%**) is 3.7× higher than DSL (10.6%) | χ² p = 0.0004, V = 0.35 |
| Electronic check users churn at **47.5%** vs ~11% for auto-pay | χ² p = 0.0003, V = 0.39 |
| Tech Support reduces churn by **20 percentage points** | χ² p = 0.0015, V = 0.32 |
| Tenure is the strongest continuous predictor (r = −0.365) | p < 0.0001 |

---

## 🤖 Model Results

| Model | AUC-ROC | F1 | CV AUC |
|-------|---------|-----|--------|
| **Logistic Regression** ★ | **0.8686** | 0.5455 | 0.8021 |
| Random Forest | 0.8629 | 0.2500 | 0.8056 |
| Gradient Boosting | 0.8229 | 0.4000 | 0.7094 |
| Decision Tree | 0.8086 | 0.5000 | 0.6894 |

---

## 📁 Files

| File | Description |
|------|-------------|
| `telco_churn_analysis.ipynb` | **Start here** — full Jupyter Notebook (EDA → stats → ML → scoring) |
| `executive_summary.html` | Business-facing report with findings & recommendations (open in browser) |
| `telco_dashboard.html` | Interactive analytics dashboard (open in browser) |
| `stats_ml.py` | Statistical tests + 4 ML models + chart generation |
| `analyze_telco.py` | Data pipeline — cleans raw CSV, computes KPIs and segments |
| `scored_customers.csv` | All customers with churn probability score and risk tier |
| `analysis_grid.png` | 6-panel chart: ROC curves, feature importance, confusion matrix |

---

## 🛠️ Tools & Libraries

```
Python 3.11
pandas · numpy · scikit-learn · scipy · matplotlib
```

**Statistical methods:** Chi-square test of independence, Cramér's V, Point-biserial correlation  
**ML methods:** Logistic Regression, Random Forest, Decision Tree, Gradient Boosting  
**Evaluation:** AUC-ROC, F1, Precision, Recall, 5-fold stratified cross-validation

---

## 📂 Dataset

**IBM Telco Customer Churn** — 7,043 real customer records  
Source: https://github.com/IBM/telco-customer-churn-on-icp4d  
License: Public dataset, open for analytics and ML use
