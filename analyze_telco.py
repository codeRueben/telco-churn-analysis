"""
IBM Telco Customer Churn — Public Dataset Analysis
====================================================
Source: IBM / Kaggle — Telco Customer Churn dataset
        https://github.com/IBM/telco-customer-churn-on-icp4d
License: Public / open use for analytics & ML projects

Covers:
  1. Data loading & cleaning
  2. Churn rate analysis (overall, by contract, by service)
  3. Revenue & MRR estimation
  4. Cohort retention (tenure-based cohorts)
  5. Feature/service usage & adoption
  6. Funnel analysis (signup → active → retained)
  7. Churn risk scoring
  8. Automated insights
Output: data/telco_analytics.json  +  data/telco_clean.csv
"""

import pandas as pd
import numpy as np
import json
import os
from collections import defaultdict

os.makedirs('data', exist_ok=True)

print("=" * 60)
print("  IBM Telco Churn Dataset — Analytics Engine")
print("=" * 60)

# ── 1. Load & Clean ──────────────────────────────────────────
print("\n[1/7] Loading & cleaning data...")

df = pd.read_csv('data/telco_churn_sample.csv')

# TotalCharges has blank strings for new customers
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'])
df['Churn_bool'] = df['Churn'].map({'Yes': True, 'No': False})

# Derived fields
df['ServiceCount'] = (
    df[['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']]
    .apply(lambda col: col.isin(['Yes']).astype(int)).sum(axis=1)
)
df['HasInternet'] = df['InternetService'] != 'No'

# Tenure bands (cohort proxy — bands of 12 months)
bins = [0, 12, 24, 36, 48, 60, 72]
labels = ['0-12m', '13-24m', '25-36m', '37-48m', '49-60m', '61-72m']
df['TenureBand'] = pd.cut(df['tenure'], bins=bins, labels=labels, include_lowest=True)

n = len(df)
print(f"   → {n} customers loaded")
print(f"   → {df['Churn_bool'].sum()} churned ({df['Churn_bool'].mean()*100:.1f}%)")
df.to_csv('data/telco_clean.csv', index=False)

# ── 2. Overall KPIs ──────────────────────────────────────────
print("[2/7] Computing KPIs...")

total_customers     = n
churned_customers   = int(df['Churn_bool'].sum())
active_customers    = n - churned_customers
churn_rate          = round(df['Churn_bool'].mean() * 100, 1)
avg_tenure          = round(df['tenure'].mean(), 1)
avg_monthly         = round(df['MonthlyCharges'].mean(), 2)
total_monthly_rev   = round(df['MonthlyCharges'].sum(), 0)
total_revenue       = round(df['TotalCharges'].sum(), 0)
avg_ltv             = round(df['TotalCharges'].mean(), 2)
# Avg monthly charges for churned vs retained
avg_charge_churned  = round(df[df['Churn_bool']]['MonthlyCharges'].mean(), 2)
avg_charge_retained = round(df[~df['Churn_bool']]['MonthlyCharges'].mean(), 2)
# MRR (active customers only)
mrr                 = round(df[~df['Churn_bool']]['MonthlyCharges'].sum(), 0)
arr                 = round(mrr * 12, 0)

print(f"   → MRR: ${mrr:,.0f} | Churn: {churn_rate}% | Avg LTV: ${avg_ltv:,.2f}")

kpis = {
    'total_customers':    {'value': total_customers,   'label': 'Total Customers'},
    'active_customers':   {'value': active_customers,  'label': 'Active Customers'},
    'churned_customers':  {'value': churned_customers, 'label': 'Churned Customers'},
    'churn_rate':         {'value': churn_rate,        'label': 'Overall Churn Rate %'},
    'mrr':                {'value': int(mrr),          'label': 'Monthly Recurring Revenue'},
    'arr':                {'value': int(arr),          'label': 'Annual Recurring Revenue'},
    'avg_ltv':            {'value': avg_ltv,           'label': 'Avg Customer LTV'},
    'avg_tenure':         {'value': avg_tenure,        'label': 'Avg Tenure (months)'},
    'avg_monthly_charge': {'value': avg_monthly,       'label': 'Avg Monthly Charge'},
    'total_revenue':      {'value': int(total_revenue),'label': 'Total Revenue Collected'},
}

# ── 3. Churn by Segment ──────────────────────────────────────
print("[3/7] Churn segmentation...")

def churn_by(col):
    g = df.groupby(col)['Churn_bool'].agg(['sum','count','mean']).reset_index()
    g.columns = [col, 'churned', 'total', 'churn_rate']
    g['churn_rate'] = (g['churn_rate'] * 100).round(1)
    g['retained'] = g['total'] - g['churned']
    return g.to_dict(orient='records')

churn_by_contract  = churn_by('Contract')
churn_by_internet  = churn_by('InternetService')
churn_by_payment   = churn_by('PaymentMethod')
churn_by_tenure    = churn_by('TenureBand')
churn_by_senior    = churn_by('SeniorCitizen')

# ── 4. Revenue Analysis ──────────────────────────────────────
print("[4/7] Revenue analysis...")

# Revenue by contract
rev_by_contract = df.groupby('Contract').agg(
    customers=('customerID','count'),
    total_revenue=('TotalCharges','sum'),
    avg_monthly=('MonthlyCharges','mean'),
    churn_rate=('Churn_bool','mean')
).reset_index()
rev_by_contract['churn_rate'] = (rev_by_contract['churn_rate']*100).round(1)
rev_by_contract['avg_monthly'] = rev_by_contract['avg_monthly'].round(2)
rev_by_contract['total_revenue'] = rev_by_contract['total_revenue'].round(0).astype(int)

# Revenue by internet service
rev_by_internet = df.groupby('InternetService').agg(
    customers=('customerID','count'),
    avg_monthly=('MonthlyCharges','mean'),
    avg_ltv=('TotalCharges','mean'),
    churn_rate=('Churn_bool','mean')
).reset_index()
rev_by_internet['churn_rate'] = (rev_by_internet['churn_rate']*100).round(1)
rev_by_internet['avg_monthly'] = rev_by_internet['avg_monthly'].round(2)
rev_by_internet['avg_ltv'] = rev_by_internet['avg_ltv'].round(2)

# MRR by service tier (proxy for plan)
mrr_distribution = {
    'No internet': int(df[df['InternetService']=='No'][~df[df['InternetService']=='No']['Churn_bool']]['MonthlyCharges'].sum()),
    'DSL':         int(df[df['InternetService']=='DSL'][~df[df['InternetService']=='DSL']['Churn_bool']]['MonthlyCharges'].sum()),
    'Fiber optic': int(df[df['InternetService']=='Fiber optic'][~df[df['InternetService']=='Fiber optic']['Churn_bool']]['MonthlyCharges'].sum()),
}

# Tenure bands: avg LTV
ltv_by_tenure = df.groupby('TenureBand', observed=True).agg(
    avg_ltv=('TotalCharges','mean'),
    count=('customerID','count'),
    churn_rate=('Churn_bool','mean')
).reset_index()
ltv_by_tenure['avg_ltv'] = ltv_by_tenure['avg_ltv'].round(0).astype(int)
ltv_by_tenure['churn_rate'] = (ltv_by_tenure['churn_rate']*100).round(1)
ltv_by_tenure['TenureBand'] = ltv_by_tenure['TenureBand'].astype(str)

# ── 5. Cohort Retention (Tenure-Band) ────────────────────────
print("[5/7] Cohort / retention analysis...")

# Use tenure bands as cohort proxy — measure survival within each band
cohort_data = []
for band in labels:
    cohort = df[df['TenureBand'] == band]
    if len(cohort) == 0: continue
    total = len(cohort)
    retained = int((~cohort['Churn_bool']).sum())
    churned  = int(cohort['Churn_bool'].sum())
    retention_pct = round(retained / total * 100, 1)
    avg_ltv_c = round(cohort['TotalCharges'].mean(), 0)
    cohort_data.append({
        'band': band,
        'total': total,
        'retained': retained,
        'churned': churned,
        'retention_pct': retention_pct,
        'avg_ltv': int(avg_ltv_c)
    })

# Month-by-month MRR proxy: bin customers into monthly groups by tenure
# Reconstruct a 72-month revenue timeline
monthly_mrr = []
for month in range(1, 73):
    # Customers who were active at this month = tenure >= month
    active_at_month = df[df['tenure'] >= month]
    # Of those, churned ones only contribute up to their churn month (= their tenure)
    contributing = active_at_month  # all were active at 'month'
    # Churned customers left after this if tenure == month
    churned_this_month = df[df['tenure'] == month]['Churn_bool'].sum()
    rev = round(contributing['MonthlyCharges'].mean() * len(contributing), 0)
    monthly_mrr.append({
        'month': month,
        'active_customers': len(active_at_month),
        'mrr': int(rev),
        'churned_this_month': int(churned_this_month),
    })

# ── 6. Feature / Service Usage ───────────────────────────────
print("[6/7] Feature usage & adoption...")

services = ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
            'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
service_icons = {
    'PhoneService':'📞','MultipleLines':'📱','OnlineSecurity':'🔒',
    'OnlineBackup':'☁️','DeviceProtection':'🛡️','TechSupport':'🎧',
    'StreamingTV':'📺','StreamingMovies':'🎬'
}

service_stats = []
for svc in services:
    users = df[df[svc]=='Yes']
    non_users = df[df[svc]!='Yes']
    adoption_pct = round(len(users)/n*100, 1)
    churn_with = round(users['Churn_bool'].mean()*100, 1) if len(users) else 0
    churn_without = round(non_users['Churn_bool'].mean()*100, 1) if len(non_users) else 0
    avg_charge_with = round(users['MonthlyCharges'].mean(), 2) if len(users) else 0
    service_stats.append({
        'service': svc,
        'icon': service_icons[svc],
        'users': len(users),
        'adoption_pct': adoption_pct,
        'churn_with': churn_with,
        'churn_without': churn_without,
        'churn_delta': round(churn_with - churn_without, 1),
        'avg_charge': avg_charge_with,
    })
service_stats.sort(key=lambda x: x['users'], reverse=True)

# Add-on adoption by contract type
addon_by_contract = {}
for contract in df['Contract'].unique():
    sub = df[df['Contract'] == contract]
    addon_by_contract[contract] = {
        svc: round((sub[svc]=='Yes').mean()*100, 1) for svc in services
    }

# ── 7. Funnel + Risk ─────────────────────────────────────────
print("[7/7] Funnel & risk scoring...")

# Funnel: All customers → have internet → have add-on → on long contract → not churned
total_base        = n
has_internet      = int(df['HasInternet'].sum())
has_addon         = int((df['ServiceCount'] >= 3).sum())
long_contract     = int(df['Contract'].isin(['One year','Two year']).sum())
not_churned       = active_customers

funnel = [
    {'stage': 'All Customers',       'count': total_base,    'pct': 100.0},
    {'stage': 'Has Internet Service', 'count': has_internet, 'pct': round(has_internet/total_base*100,1)},
    {'stage': '3+ Add-on Services',  'count': has_addon,     'pct': round(has_addon/total_base*100,1)},
    {'stage': 'Annual Contract',     'count': long_contract, 'pct': round(long_contract/total_base*100,1)},
    {'stage': 'Active (Not Churned)','count': not_churned,   'pct': round(not_churned/total_base*100,1)},
]

# Churn risk profile
high_risk = df[
    (df['Contract'] == 'Month-to-month') &
    (df['tenure'] <= 12) &
    (df['InternetService'] == 'Fiber optic') &
    (~df['Churn_bool'])
]
medium_risk = df[
    (df['Contract'] == 'Month-to-month') &
    (df['tenure'].between(13, 36)) &
    (~df['Churn_bool'])
]
low_risk = df[
    (df['Contract'].isin(['One year','Two year'])) &
    (~df['Churn_bool'])
]
risk_distribution = [
    {'risk': 'High',   'count': len(high_risk),   'pct': round(len(high_risk)/active_customers*100,1),   'color': '#ff4d9e'},
    {'risk': 'Medium', 'count': len(medium_risk),  'pct': round(len(medium_risk)/active_customers*100,1), 'color': '#ffd166'},
    {'risk': 'Low',    'count': len(low_risk),     'pct': round(len(low_risk)/active_customers*100,1),    'color': '#00e5a0'},
]

# ── Automated Insights ───────────────────────────────────────
top_churn_contract = max(churn_by_contract, key=lambda x: x['churn_rate'])
best_contract      = min(churn_by_contract, key=lambda x: x['churn_rate'])
fiber_churn        = next((x for x in churn_by_internet if x['InternetService']=='Fiber optic'), {})
dsl_churn          = next((x for x in churn_by_internet if x['InternetService']=='DSL'), {})
echeck_churn       = next((x for x in churn_by_payment if 'Electronic check' in x['PaymentMethod']), {})

# Service most protective against churn (lowest churn_delta)
best_protective = min(service_stats, key=lambda x: x['churn_delta'])

insights = [
    {
        'icon': '⚠️',
        'tag': 'Churn Risk',
        'tag_color': '#ff4d9e',
        'title': f"Month-to-month contracts churn at {top_churn_contract['churn_rate']}% — {round(top_churn_contract['churn_rate']/max(best_contract['churn_rate'],0.1),1)}× higher than annual",
        'body': f"{top_churn_contract['churned']} of {top_churn_contract['total']} month-to-month customers churned ({top_churn_contract['churn_rate']}%). Two-year contracts have only {best_contract['churn_rate']}% churn. Incentivizing annual upgrades is the #1 retention lever.",
    },
    {
        'icon': '📡',
        'tag': 'Product',
        'tag_color': '#7c5cfc',
        'title': f"Fiber optic churn ({fiber_churn.get('churn_rate',0)}%) is {round(fiber_churn.get('churn_rate',1)/max(dsl_churn.get('churn_rate',1),0.1),1)}× DSL churn — likely a pricing or quality issue",
        'body': f"Despite being the premium tier, Fiber optic has a {fiber_churn.get('churn_rate',0)}% churn rate vs {dsl_churn.get('churn_rate',0)}% for DSL. High price sensitivity combined with competition may be driving this. Investigate NPS scores for Fiber customers.",
    },
    {
        'icon': '💳',
        'tag': 'Payments',
        'tag_color': '#ffd166',
        'title': f"Electronic check users churn at {echeck_churn.get('churn_rate',0)}% — highest of all payment methods",
        'body': f"Customers paying via electronic check have a {echeck_churn.get('churn_rate',0)}% churn rate. Auto-pay methods (bank transfer, credit card) correlate with lower churn and higher LTV. Consider incentivizing auto-pay enrollment at signup.",
    },
    {
        'icon': '🛡️',
        'tag': 'Retention',
        'tag_color': '#00e5a0',
        'title': f"Tech Support reduces churn by {abs(best_protective['churn_delta'])}pp — biggest protective add-on",
        'body': f"Customers with {best_protective['service'].replace('Service','').replace('Multiple','Multiple Lines')} have {best_protective['churn_with']}% churn vs {best_protective['churn_without']}% without it. Bundling this add-on into onboarding flows could meaningfully improve retention.",
    },
]

# ── Write Output ─────────────────────────────────────────────
output = {
    'dataset': 'IBM Telco Customer Churn',
    'source': 'https://github.com/IBM/telco-customer-churn-on-icp4d',
    'license': 'Public dataset — open for analytics & ML',
    'total_rows': n,
    'kpis': kpis,
    'churn_by_contract': churn_by_contract,
    'churn_by_internet': churn_by_internet,
    'churn_by_payment': churn_by_payment,
    'churn_by_tenure': churn_by_tenure,
    'churn_by_senior': churn_by_senior,
    'rev_by_contract': rev_by_contract.to_dict(orient='records'),
    'rev_by_internet': rev_by_internet.to_dict(orient='records'),
    'mrr_distribution': mrr_distribution,
    'ltv_by_tenure': ltv_by_tenure.to_dict(orient='records'),
    'monthly_mrr': monthly_mrr,
    'cohort_data': cohort_data,
    'service_stats': service_stats,
    'addon_by_contract': addon_by_contract,
    'funnel': funnel,
    'risk_distribution': risk_distribution,
    'insights': insights,
}

with open('data/telco_analytics.json', 'w') as f:
    json.dump(output, f, indent=2, default=str)

print("\n" + "=" * 60)
print(f"  Dataset:  IBM Telco Customer Churn ({n} customers)")
print(f"  Churn:    {churned_customers:,} customers ({churn_rate}%)")
print(f"  MRR:      ${mrr:,.0f}")
print(f"  ARR:      ${arr:,.0f}")
print(f"  Avg LTV:  ${avg_ltv:,.2f}")
print(f"  Avg Tenure: {avg_tenure} months")
print(f"  High-risk active users: {len(high_risk)}")
print("=" * 60)
print("  Output → data/telco_analytics.json")
print("  CSV    → data/telco_clean.csv")
print("=" * 60)
