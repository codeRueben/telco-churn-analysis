"""
IBM Telco Churn — Statistical Analysis & ML Prediction
=======================================================
Covers:
  1. Chi-square tests — are churn differences statistically significant?
  2. Point-biserial correlations — which features most correlate with churn?
  3. Logistic Regression churn model with evaluation
  4. Decision Tree churn model with feature importance
  5. Random Forest model (best performer)
  6. Model comparison & final metrics
  7. Individual churn probability scoring
Output: data/stats_output.json, data/model_report.json, charts/
"""

import pandas as pd
import numpy as np
import json, os, warnings
warnings.filterwarnings('ignore')
from scipy import stats
from scipy.stats import chi2_contingency, pointbiserialr
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, precision_recall_curve,
                              average_precision_score, f1_score)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

os.makedirs('data', exist_ok=True)
os.makedirs('charts', exist_ok=True)

PALETTE = {
    'violet': '#7c5cfc', 'cyan': '#00d4ff', 'green': '#00e5a0',
    'orange': '#ff7c3b', 'pink': '#ff4d9e', 'yellow': '#ffd166',
    'bg': '#08090d', 'surface': '#0f1117', 'border': '#232b3e',
    'text': '#f0f2fa', 'muted': '#8491b0'
}

plt.rcParams.update({
    'figure.facecolor': PALETTE['surface'],
    'axes.facecolor':   PALETTE['bg'],
    'axes.edgecolor':   PALETTE['border'],
    'axes.labelcolor':  PALETTE['muted'],
    'axes.titlecolor':  PALETTE['text'],
    'xtick.color':      PALETTE['muted'],
    'ytick.color':      PALETTE['muted'],
    'grid.color':       PALETTE['border'],
    'grid.alpha':       0.5,
    'text.color':       PALETTE['text'],
    'font.family':      'monospace',
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'xtick.labelsize':  10,
    'ytick.labelsize':  10,
})

print("=" * 60)
print("  Statistical Analysis & ML — IBM Telco Churn")
print("=" * 60)

# ── Load ─────────────────────────────────────────────────────
df = pd.read_csv('data/telco_clean.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(df['MonthlyCharges'])
df['Churn_bool'] = df['Churn'].map({'Yes': True, 'No': False})
n = len(df)
print(f"\n[Data] {n} customers loaded ({df['Churn_bool'].sum()} churned)")

# ── 1. Chi-Square Tests ──────────────────────────────────────
print("\n[1/6] Chi-square tests...")

cat_vars = ['Contract', 'InternetService', 'PaymentMethod',
            'PaperlessBilling', 'Partner', 'Dependents',
            'PhoneService', 'TechSupport', 'OnlineSecurity']

chi2_results = []
for var in cat_vars:
    ct = pd.crosstab(df[var], df['Churn_bool'])
    chi2, p, dof, expected = chi2_contingency(ct)
    cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    chi2_results.append({
        'variable':  var,
        'chi2':      round(chi2, 3),
        'p_value':   round(p, 6),
        'dof':       int(dof),
        'cramers_v': round(cramers_v, 4),
        'significant': bool(p < 0.05),
        'strength':  'Strong' if cramers_v > 0.3 else 'Moderate' if cramers_v > 0.15 else 'Weak'
    })
    print(f"   {var:25s} χ²={chi2:7.2f}  p={p:.4f}  V={cramers_v:.3f}  {'✓ sig' if p<0.05 else '✗'}")

chi2_df = pd.DataFrame(chi2_results).sort_values('cramers_v', ascending=False)

# ── 2. Correlations ───────────────────────────────────────────
print("\n[2/6] Point-biserial correlations...")

num_vars = ['tenure', 'MonthlyCharges', 'TotalCharges', 'ServiceCount']
df['ServiceCount'] = (
    df[['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']]
    .apply(lambda col: col.isin(['Yes']).astype(int)).sum(axis=1)
)

corr_results = []
for var in num_vars:
    r, p = pointbiserialr(df['Churn_bool'].astype(int), df[var])
    corr_results.append({
        'variable': var, 'r': round(r, 4), 'p_value': round(p, 6),
        'significant': bool(p < 0.05),
        'direction': 'Negative' if r < 0 else 'Positive'
    })
    print(f"   {var:20s} r={r:+.4f}  p={p:.4f}")

# ── 3. Feature Engineering ────────────────────────────────────
print("\n[3/6] Feature engineering & model prep...")

le = LabelEncoder()
binary_cols = ['gender','Partner','Dependents','PhoneService','PaperlessBilling','Churn']
df_model = df.copy()
for col in binary_cols:
    df_model[col + '_enc'] = le.fit_transform(df_model[col])

# Multi-class categoricals → one-hot
ohe_cols = ['MultipleLines','InternetService','OnlineSecurity','OnlineBackup',
            'DeviceProtection','TechSupport','StreamingTV','StreamingMovies',
            'Contract','PaymentMethod']
df_ohe = pd.get_dummies(df_model[ohe_cols], drop_first=True)

feature_cols = (['tenure','MonthlyCharges','TotalCharges','ServiceCount',
                 'SeniorCitizen'] +
                [c + '_enc' for c in binary_cols if c != 'Churn'] +
                list(df_ohe.columns))
X = pd.concat([df_model[['tenure','MonthlyCharges','TotalCharges','ServiceCount','SeniorCitizen'] +
                          [c + '_enc' for c in binary_cols if c != 'Churn']], df_ohe], axis=1)
y = df_model['Churn_enc']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"   Train: {len(X_train)} | Test: {len(X_test)}")
print(f"   Features: {X.shape[1]}")
print(f"   Class balance — Train churn: {y_train.mean()*100:.1f}%")

# ── 4. Models ─────────────────────────────────────────────────
print("\n[4/6] Training models...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=0.1),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42),
}

model_results = {}
for name, model in models.items():
    Xt = X_train_s if 'Logistic' in name else X_train
    Xs = X_test_s  if 'Logistic' in name else X_test
    cv_X = X_train_s if 'Logistic' in name else X_train

    cv_auc  = cross_val_score(model, cv_X, y_train, cv=cv, scoring='roc_auc').mean()
    cv_f1   = cross_val_score(model, cv_X, y_train, cv=cv, scoring='f1').mean()

    model.fit(Xt, y_train)
    y_pred  = model.predict(Xs)
    y_prob  = model.predict_proba(Xs)[:,1]

    auc     = roc_auc_score(y_test, y_prob)
    f1      = f1_score(y_test, y_pred)
    ap      = average_precision_score(y_test, y_prob)
    cm      = confusion_matrix(y_test, y_pred)
    report  = classification_report(y_test, y_pred, output_dict=True)

    model_results[name] = {
        'model': model, 'y_pred': y_pred, 'y_prob': y_prob,
        'auc': round(auc,4), 'f1': round(f1,4), 'ap': round(ap,4),
        'cv_auc': round(cv_auc,4), 'cv_f1': round(cv_f1,4),
        'cm': cm.tolist(),
        'precision': round(report['1']['precision'],4),
        'recall':    round(report['1']['recall'],4),
        'report': report
    }
    print(f"   {name:25s} AUC={auc:.4f}  F1={f1:.4f}  CV-AUC={cv_auc:.4f}")

# Best model
best_name = max(model_results, key=lambda k: model_results[k]['auc'])
best = model_results[best_name]
print(f"\n   → Best model: {best_name} (AUC={best['auc']})")

# ── 5. Feature Importance (RF) ────────────────────────────────
print("\n[5/6] Feature importance...")
rf = model_results['Random Forest']['model']
feat_imp = pd.DataFrame({
    'feature': X.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False).head(15)
print(feat_imp.head(8).to_string(index=False))

# ── 6. Charts ─────────────────────────────────────────────────
print("\n[6/6] Generating charts...")

fig_w, fig_h = 14, 10
fig = plt.figure(figsize=(fig_w, fig_h), facecolor=PALETTE['surface'])
fig.suptitle('IBM Telco Churn — Statistical & ML Analysis', 
             fontsize=15, color=PALETTE['text'], fontweight='bold', y=0.98)

axes = []
positions = [(0,0),(0,1),(0,2),(1,0),(1,1),(1,2)]
for r,c in positions:
    ax = fig.add_subplot(2, 3, len(axes)+1)
    axes.append(ax)

# Chart 1 — Chi2 Cramér's V
ax1 = axes[0]
top_chi2 = chi2_df.head(8)
colors_bar = [PALETTE['violet'] if s else PALETTE['muted'] for s in top_chi2['significant']]
bars = ax1.barh(top_chi2['variable'], top_chi2['cramers_v'], color=colors_bar, height=0.6)
ax1.axvline(0.15, color=PALETTE['yellow'], linestyle='--', alpha=0.7, linewidth=1, label='Moderate threshold')
ax1.axvline(0.30, color=PALETTE['green'],  linestyle='--', alpha=0.7, linewidth=1, label='Strong threshold')
ax1.set_title("Cramér's V — Feature Association with Churn")
ax1.set_xlabel("Cramér's V")
ax1.legend(fontsize=8)
ax1.grid(axis='x', alpha=0.3)
for bar, p in zip(bars, top_chi2['p_value']):
    ax1.text(bar.get_width()+0.005, bar.get_y()+bar.get_height()/2,
             f'p={p:.3f}', va='center', fontsize=8, color=PALETTE['muted'])

# Chart 2 — ROC curves
ax2 = axes[1]
model_colors = [PALETTE['violet'], PALETTE['cyan'], PALETTE['green'], PALETTE['orange']]
for (name, res), col in zip(model_results.items(), model_colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax2.plot(fpr, tpr, color=col, linewidth=2, label=f"{name} ({res['auc']:.3f})")
ax2.plot([0,1],[0,1], color=PALETTE['muted'], linestyle='--', linewidth=1, alpha=0.5)
ax2.fill_between([0,1],[0,1],[0,1], alpha=0.05, color=PALETTE['muted'])
ax2.set_title('ROC Curves — All Models')
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.legend(fontsize=8, loc='lower right')
ax2.grid(alpha=0.3)

# Chart 3 — Feature Importance
ax3 = axes[2]
top_feat = feat_imp.head(10)
feat_colors = [PALETTE['cyan'] if 'tenure' in f or 'Charges' in f 
               else PALETTE['violet'] if 'Contract' in f or 'Internet' in f
               else PALETTE['green'] for f in top_feat['feature']]
bars3 = ax3.barh(top_feat['feature'], top_feat['importance'], color=feat_colors, height=0.6)
ax3.set_title('Random Forest Feature Importance (Top 10)')
ax3.set_xlabel('Importance Score')
ax3.grid(axis='x', alpha=0.3)

# Chart 4 — Churn rate by contract+internet
ax4 = axes[3]
pivot = df.groupby(['Contract','InternetService'])['Churn_bool'].mean().unstack()*100
colors_pivot = [PALETTE['cyan'], PALETTE['violet'], PALETTE['yellow']]
pivot.plot(kind='bar', ax=ax4, color=colors_pivot, width=0.7, edgecolor='none')
ax4.set_title('Churn Rate by Contract × Internet Service')
ax4.set_xlabel('')
ax4.set_ylabel('Churn Rate %')
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=20, ha='right')
ax4.legend(title='Internet', fontsize=8, title_fontsize=8)
ax4.grid(axis='y', alpha=0.3)
ax4.axhline(df['Churn_bool'].mean()*100, color=PALETTE['pink'],
            linestyle='--', linewidth=1.2, alpha=0.8, label='Avg churn')

# Chart 5 — Confusion matrix (best model)
ax5 = axes[4]
cm = np.array(best['cm'])
im = ax5.imshow(cm, cmap='RdPu', aspect='auto')
ax5.set_title(f'Confusion Matrix — {best_name}')
ax5.set_xlabel('Predicted')
ax5.set_ylabel('Actual')
ax5.set_xticks([0,1]); ax5.set_xticklabels(['Retained','Churned'])
ax5.set_yticks([0,1]); ax5.set_yticklabels(['Retained','Churned'])
for i in range(2):
    for j in range(2):
        ax5.text(j, i, str(cm[i,j]), ha='center', va='center',
                 fontsize=18, fontweight='bold', color=PALETTE['text'])
fig.colorbar(im, ax=ax5, fraction=0.046)

# Chart 6 — Tenure vs Monthly Charges (scatter colored by churn)
ax6 = axes[5]
churned = df[df['Churn_bool']]
retained = df[~df['Churn_bool']]
ax6.scatter(retained['tenure'], retained['MonthlyCharges'],
            c=PALETTE['cyan'], alpha=0.35, s=15, label='Retained')
ax6.scatter(churned['tenure'],  churned['MonthlyCharges'],
            c=PALETTE['pink'],  alpha=0.55, s=18, label='Churned', zorder=3)
ax6.set_title('Tenure vs Monthly Charges (by Churn Status)')
ax6.set_xlabel('Tenure (months)')
ax6.set_ylabel('Monthly Charges ($)')
ax6.legend(fontsize=9)
ax6.grid(alpha=0.3)

plt.tight_layout(rect=[0,0,1,0.96])
plt.savefig('charts/analysis_grid.png', dpi=150, bbox_inches='tight',
            facecolor=PALETTE['surface'])
plt.close()
print("   → charts/analysis_grid.png")

# ── Churn Probability Scoring ─────────────────────────────────
best_model_obj = model_results[best_name]['model']
is_lr = best_name == 'Logistic Regression'
X_all_s = scaler.transform(X) if is_lr else X
churn_probs = best_model_obj.predict_proba(X_all_s if is_lr else X)[:,1]
df['churn_probability'] = churn_probs
df['risk_tier'] = pd.cut(churn_probs, bins=[0,.25,.5,.75,1.0],
                          labels=['Low','Medium','High','Critical'])

risk_counts = df[~df['Churn_bool']].groupby('risk_tier', observed=True).size().to_dict()
high_risk_customers = df[
    (~df['Churn_bool']) & (df['churn_probability'] >= 0.6)
][['customerID','tenure','MonthlyCharges','Contract',
   'InternetService','churn_probability']].sort_values('churn_probability', ascending=False)

# ── Save JSON output ──────────────────────────────────────────
stats_output = {
    'chi2_tests': chi2_results,
    'correlations': corr_results,
    'model_comparison': {
        name: {k: v for k, v in res.items() if k not in ('model','y_pred','y_prob','report','cm')}
        for name, res in model_results.items()
    },
    'best_model': {
        'name': best_name,
        'auc': best['auc'],
        'f1': best['f1'],
        'precision': best['precision'],
        'recall': best['recall'],
        'cv_auc': best['cv_auc'],
        'confusion_matrix': best['cm'],
    },
    'feature_importance': feat_imp.to_dict(orient='records'),
    'risk_distribution': {str(k): int(v) for k, v in risk_counts.items()},
    'high_risk_count': len(high_risk_customers),
    'high_risk_customers': high_risk_customers.head(20).to_dict(orient='records'),
    'churn_rate': round(df['Churn_bool'].mean()*100, 1),
}

with open('data/stats_output.json', 'w') as f:
    json.dump(stats_output, f, indent=2, default=str)

df[['customerID','tenure','Contract','InternetService','MonthlyCharges',
    'Churn','churn_probability','risk_tier']].to_csv('data/scored_customers.csv', index=False)

print("\n" + "=" * 60)
print(f"  Best model:   {best_name}")
print(f"  AUC-ROC:      {best['auc']}")
print(f"  F1 Score:     {best['f1']}")
print(f"  Precision:    {best['precision']}")
print(f"  Recall:       {best['recall']}")
print(f"  CV AUC:       {best['cv_auc']}")
print(f"  High-risk customers (active): {len(high_risk_customers)}")
print("=" * 60)
print("  Outputs → data/stats_output.json")
print("           → data/scored_customers.csv")
print("           → charts/analysis_grid.png")
print("=" * 60)
