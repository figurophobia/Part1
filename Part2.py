"""
Mental Health in Tech Survey — Data Mining Project
Part 2: Data Preparation + Modelling
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, accuracy_score
)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams.update({'figure.dpi': 150, 'font.family': 'DejaVu Sans'})

BLUE   = '#2E86AB'
TEAL   = '#44BBA4'
PURPLE = '#6B3FA0'
ACCENT = '#F18F01'
RED    = '#C73E1D'
DARK   = '#1A1A2E'
GREY   = '#7A8095'
PALETTE = [BLUE, TEAL, PURPLE, ACCENT, RED]

import os, sys
OUT = os.path.join(os.getcwd(), 'figures2')
# candidate data locations (workspace-first fallbacks)
candidates = [
    '/mnt/user-data/uploads/1776358244605_survey.csv',
    './survey.csv',
    './data/survey.csv',
    './1776358244605_survey.csv',
]
DATA_PATH = None
for p in candidates:
    if os.path.isfile(p):
        DATA_PATH = p
        break
if DATA_PATH is None:
    print('Error: data CSV not found. Checked paths:')
    for c in candidates:
        print(' -', c)
    print('\nPlace the survey CSV in the project root or one of the listed paths and re-run.')
    sys.exit(2)
os.makedirs(OUT, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# 1. LOAD & CLEAN
# ═══════════════════════════════════════════════════════════════════════════
df_raw = pd.read_csv(DATA_PATH)
df = df_raw.copy()

# --- Age ---
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df.loc[(df['Age'] < 16) | (df['Age'] > 75), 'Age'] = np.nan
df['Age'].fillna(df['Age'].median(), inplace=True)

# --- Gender normalisation ---
def clean_gender(g):
    if pd.isna(g): return 'Other'
    g = str(g).strip().lower()
    if any(k in g for k in ['female','woman','girl','femail','femake']) and 'trans' not in g: return 'Female'
    if any(k in g for k in ['male','man','cis m','m']) or g in ['m','male']: return 'Male'
    return 'Other'
df['Gender'] = df['Gender'].apply(clean_gender)

# --- work_interfere: MNAR → indicator + fill ---
df['work_interfere_missing'] = df['work_interfere'].isna().astype(int)
wi_map = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Often': 3}
df['work_interfere'] = df['work_interfere'].map(wi_map).fillna(-1)  # -1 = not applicable

# --- Drop low-value columns ---
df.drop(columns=['Timestamp', 'state', 'comments'], inplace=True)

# --- Encode target ---
df['treatment'] = (df['treatment'] == 'Yes').astype(int)

# --- Encode remaining categoricals ---
# Binary Yes/No → 1/0
for col in ['self_employed', 'family_history', 'remote_work', 'tech_company', 'obs_consequence']:
    df[col] = (df[col] == 'Yes').astype(int)

# Three-way: Yes/No/Maybe or Yes/No/Don't know → 2/0/1
three_way_map = {'Yes': 2, 'Maybe': 1, "Don't know": 1, 'Not sure': 1, 'No': 0}
for col in ['mental_health_consequence','phys_health_consequence',
            'mental_health_interview','phys_health_interview','mental_vs_physical',
            'benefits','care_options','wellness_program','seek_help','anonymity']:
    df[col] = df[col].map(three_way_map).fillna(1)

# coworkers / supervisor: Yes/Some/No
cw_map = {'Yes': 2, 'Some of them': 1, 'No': 0}
df['coworkers']  = df['coworkers'].map(cw_map).fillna(1)
df['supervisor'] = df['supervisor'].map(cw_map).fillna(1)

# leave: Very easy → Very difficult
leave_map = {'Very easy': 4, 'Somewhat easy': 3, "Don't know": 2, 'Somewhat difficult': 1, 'Very difficult': 0}
df['leave'] = df['leave'].map(leave_map).fillna(2)

# no_employees ordinal
emp_map = {'1-5': 0, '6-25': 1, '26-100': 2, '100-500': 3, '500-1000': 4, 'More than 1000': 5}
df['no_employees'] = df['no_employees'].map(emp_map).fillna(2)

# Country: keep top 5, rest = 'Other'
top5 = df_raw['Country'].value_counts().head(5).index
df['country_grp'] = df_raw['Country'].apply(lambda x: x if x in top5 else 'Other')
le_country = LabelEncoder()
df['country_enc'] = le_country.fit_transform(df['country_grp'])
df.drop(columns=['Country', 'country_grp'], inplace=True)

# Gender encode
le_gender = LabelEncoder()
df['gender_enc'] = le_gender.fit_transform(df['Gender'])
df.drop(columns=['Gender'], inplace=True)

print("Cleaned shape:", df.shape)
print("Null counts:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nFeature list:", [c for c in df.columns if c != 'treatment'])

# ═══════════════════════════════════════════════════════════════════════════
# 2. TRAIN / TEST SPLIT
# ═══════════════════════════════════════════════════════════════════════════
FEATURES = [c for c in df.columns if c != 'treatment']
from sklearn.impute import SimpleImputer
X_raw = df[FEATURES]
imp = SimpleImputer(strategy="median")
X = pd.DataFrame(imp.fit_transform(X_raw), columns=FEATURES)
y = df['treatment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape}  Test: {X_test.shape}")
print(f"Train class balance: {y_train.mean():.3f}  Test: {y_test.mean():.3f}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ═══════════════════════════════════════════════════════════════════════════
# 3. BASELINE — DECISION TREE
# ═══════════════════════════════════════════════════════════════════════════
dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_prob = dt.predict_proba(X_test)[:, 1]

dt_acc  = accuracy_score(y_test, dt_pred)
dt_auc  = roc_auc_score(y_test, dt_prob)
dt_cv   = cross_val_score(dt, X, y, cv=cv, scoring='roc_auc').mean()
print(f"\nDecision Tree  Acc={dt_acc:.3f}  AUC={dt_auc:.3f}  CV-AUC={dt_cv:.3f}")
print(classification_report(y_test, dt_pred, target_names=['No Treatment','Treatment']))

# Plot tree
fig, ax = plt.subplots(figsize=(22, 9))
plot_tree(dt, feature_names=FEATURES, class_names=['No','Yes'],
          filled=True, rounded=True, fontsize=8, ax=ax,
          impurity=False, proportion=True)
ax.set_title('Decision Tree (max_depth=5)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/fig1_decision_tree.png', bbox_inches='tight', dpi=120)
plt.close()
print("→ fig1_decision_tree.png")

# ═══════════════════════════════════════════════════════════════════════════
# 4. RANDOM FOREST
# ═══════════════════════════════════════════════════════════════════════════
rf = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=10,
                             random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

rf_acc  = accuracy_score(y_test, rf_pred)
rf_auc  = roc_auc_score(y_test, rf_prob)
rf_cv   = cross_val_score(rf, X, y, cv=cv, scoring='roc_auc').mean()
print(f"\nRandom Forest  Acc={rf_acc:.3f}  AUC={rf_auc:.3f}  CV-AUC={rf_cv:.3f}")

# ═══════════════════════════════════════════════════════════════════════════
# 5. GRADIENT BOOSTING
# ═══════════════════════════════════════════════════════════════════════════
gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                  max_depth=4, random_state=42)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
gb_prob = gb.predict_proba(X_test)[:, 1]

gb_acc  = accuracy_score(y_test, gb_pred)
gb_auc  = roc_auc_score(y_test, gb_prob)
gb_cv   = cross_val_score(gb, X, y, cv=cv, scoring='roc_auc').mean()
print(f"\nGrad Boosting  Acc={gb_acc:.3f}  AUC={gb_auc:.3f}  CV-AUC={gb_cv:.3f}")

# ═══════════════════════════════════════════════════════════════════════════
# 6. LOGISTIC REGRESSION (baseline linear)
# ═══════════════════════════════════════════════════════════════════════════
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_prob = lr.predict_proba(X_test)[:, 1]

lr_acc  = accuracy_score(y_test, lr_pred)
lr_auc  = roc_auc_score(y_test, lr_prob)
lr_cv   = cross_val_score(lr, X, y, cv=cv, scoring='roc_auc').mean()
print(f"\nLogistic Reg   Acc={lr_acc:.3f}  AUC={lr_auc:.3f}  CV-AUC={lr_cv:.3f}")

# ═══════════════════════════════════════════════════════════════════════════
# 7. FIGURE: MODEL COMPARISON BAR
# ═══════════════════════════════════════════════════════════════════════════
models = ['Decision\nTree', 'Logistic\nRegression', 'Random\nForest', 'Gradient\nBoosting']
accs   = [dt_acc,  lr_acc,  rf_acc,  gb_acc]
aucs   = [dt_auc,  lr_auc,  rf_auc,  gb_auc]
cv_aucs= [dt_cv,   lr_cv,   rf_cv,   gb_cv]

x = np.arange(len(models))
w = 0.28
fig, ax = plt.subplots(figsize=(11, 5))
b1 = ax.bar(x - w, accs,    w, label='Accuracy',    color=BLUE,   alpha=0.9)
b2 = ax.bar(x,     aucs,    w, label='Test AUC',    color=TEAL,   alpha=0.9)
b3 = ax.bar(x + w, cv_aucs, w, label='CV AUC (5-fold)', color=PURPLE, alpha=0.9)
ax.set_xticks(x); ax.set_xticklabels(models, fontsize=11)
ax.set_ylim(0.55, 0.92)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Comparison — Accuracy, Test AUC, CV AUC', fontweight='bold', fontsize=13)
ax.legend(fontsize=10)
ax.axhline(0.5, color='grey', linestyle='--', lw=0.8, alpha=0.5)
for bars in [b1, b2, b3]:
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUT}/fig2_model_comparison.png', bbox_inches='tight')
plt.close()
print("→ fig2_model_comparison.png")

# ═══════════════════════════════════════════════════════════════════════════
# 8. ROC CURVES
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 6))
for name, prob, col in [
    ('Decision Tree',       dt_prob, BLUE),
    ('Logistic Regression', lr_prob, ACCENT),
    ('Random Forest',       rf_prob, TEAL),
    ('Gradient Boosting',   gb_prob, PURPLE),
]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    ax.plot(fpr, tpr, lw=2, color=col, label=f'{name} (AUC={auc:.3f})')
ax.plot([0,1],[0,1],'--', color='grey', lw=1, alpha=0.7)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — All Models', fontweight='bold', fontsize=13)
ax.legend(fontsize=10, loc='lower right')
plt.tight_layout()
plt.savefig(f'{OUT}/fig3_roc_curves.png', bbox_inches='tight')
plt.close()
print("→ fig3_roc_curves.png")

# ═══════════════════════════════════════════════════════════════════════════
# 9. CONFUSION MATRIX (best model = RF)
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, pred, col) in zip(axes, [
    ('Decision Tree', dt_pred, BLUE),
    ('Random Forest', rf_pred, TEAL),
]):
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['No Treatment', 'Treatment'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'Confusion Matrix — {name}', fontweight='bold', fontsize=11)
plt.tight_layout()
plt.savefig(f'{OUT}/fig4_confusion_matrices.png', bbox_inches='tight')
plt.close()
print("→ fig4_confusion_matrices.png")

# ═══════════════════════════════════════════════════════════════════════════
# 10. FEATURE IMPORTANCE (RF)
# ═══════════════════════════════════════════════════════════════════════════
fi = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=True)
fi_top = fi.tail(15)

fig, ax = plt.subplots(figsize=(9, 6))
colors = [TEAL if v >= fi.quantile(0.75) else BLUE if v >= fi.quantile(0.5) else GREY
          for v in fi_top.values]
bars = ax.barh(fi_top.index, fi_top.values, color=colors)
for bar in bars:
    ax.text(bar.get_width() + 0.001, bar.get_y()+bar.get_height()/2,
            f'{bar.get_width():.3f}', va='center', fontsize=8)
ax.set_title('Feature Importance — Random Forest (top 15)', fontweight='bold', fontsize=13)
ax.set_xlabel('Importance Score')
patches = [mpatches.Patch(color=TEAL, label='Top quartile'),
           mpatches.Patch(color=BLUE, label='Upper-mid quartile'),
           mpatches.Patch(color=GREY, label='Lower half')]
ax.legend(handles=patches, fontsize=9, loc='lower right')
plt.tight_layout()
plt.savefig(f'{OUT}/fig5_feature_importance.png', bbox_inches='tight')
plt.close()
print("→ fig5_feature_importance.png")
print("\nTop 5 features:")
print(fi.tail(5).iloc[::-1].to_string())

# ═══════════════════════════════════════════════════════════════════════════
# 11. EXPERIMENT A — DT depth sensitivity
# ═══════════════════════════════════════════════════════════════════════════
depths = range(2, 16)
train_aucs, test_aucs = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=42)
    m.fit(X_train, y_train)
    train_aucs.append(roc_auc_score(y_train, m.predict_proba(X_train)[:,1]))
    test_aucs.append(roc_auc_score(y_test,  m.predict_proba(X_test)[:,1]))

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(list(depths), train_aucs, 'o-', color=BLUE,   lw=2, label='Train AUC')
ax.plot(list(depths), test_aucs,  's-', color=ACCENT,  lw=2, label='Test AUC')
best_d = list(depths)[int(np.argmax(test_aucs))]
ax.axvline(best_d, color=RED, linestyle='--', lw=1.5, alpha=0.7, label=f'Best depth={best_d}')
ax.axvline(5, color=GREY, linestyle=':', lw=1.2, alpha=0.7, label='Baseline depth=5')
ax.set_xlabel('max_depth', fontsize=12)
ax.set_ylabel('AUC', fontsize=12)
ax.set_title('Decision Tree — Depth vs AUC (overfitting analysis)', fontweight='bold', fontsize=13)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(f'{OUT}/fig6_dt_depth_experiment.png', bbox_inches='tight')
plt.close()
print(f"→ fig6_dt_depth_experiment.png  (best test depth={best_d})")

# ═══════════════════════════════════════════════════════════════════════════
# 12. EXPERIMENT B — Top-N features only
# ═══════════════════════════════════════════════════════════════════════════
fi_sorted = fi.sort_values(ascending=False)
ns = [3, 5, 7, 10, 15, len(FEATURES)]
rf_n_aucs = []
for n in ns:
    top_feat = fi_sorted.head(n).index.tolist()
    m = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=10,
                                random_state=42, n_jobs=-1)
    m.fit(X_train[top_feat], y_train)
    rf_n_aucs.append(roc_auc_score(y_test, m.predict_proba(X_test[top_feat])[:,1]))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(ns, rf_n_aucs, 'o-', color=TEAL, lw=2.5, markersize=8)
for xi, yi in zip(ns, rf_n_aucs):
    ax.annotate(f'{yi:.3f}', (xi, yi), textcoords='offset points',
                xytext=(4, 6), fontsize=9, color=DARK)
ax.set_xlabel('Number of features used', fontsize=12)
ax.set_ylabel('Test AUC', fontsize=12)
ax.set_title('Random Forest — Feature Subset Experiment', fontweight='bold', fontsize=13)
ax.set_xticks(ns)
plt.tight_layout()
plt.savefig(f'{OUT}/fig7_feature_subset_experiment.png', bbox_inches='tight')
plt.close()
print("→ fig7_feature_subset_experiment.png")

# ═══════════════════════════════════════════════════════════════════════════
# 13. CLASSIFICATION REPORT TABLE — best model RF
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== RANDOM FOREST CLASSIFICATION REPORT ===")
print(classification_report(y_test, rf_pred, target_names=['No Treatment','Treatment']))

# ═══════════════════════════════════════════════════════════════════════════
# 14. SUMMARY TABLE for report
# ═══════════════════════════════════════════════════════════════════════════
results = {
    'Decision Tree':       {'Accuracy': dt_acc, 'Test AUC': dt_auc, 'CV AUC': dt_cv},
    'Logistic Regression': {'Accuracy': lr_acc, 'Test AUC': lr_auc, 'CV AUC': lr_cv},
    'Random Forest':       {'Accuracy': rf_acc, 'Test AUC': rf_auc, 'CV AUC': rf_cv},
    'Gradient Boosting':   {'Accuracy': gb_acc, 'Test AUC': gb_auc, 'CV AUC': gb_cv},
}
res_df = pd.DataFrame(results).T
print("\n=== MODEL RESULTS ===")
print(res_df.round(4).to_string())

# ═══════════════════════════════════════════════════════════════════════════
# 15. FIGURE: Data pipeline summary (Sankey-style text bar)
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.axis('off')
steps = [
    ('Raw\nDataset\n1,259 × 27', BLUE),
    ('Drop 3\ncols', GREY),
    ('Clean\nAge & Gender', TEAL),
    ('Encode\n24 features', PURPLE),
    ('Train / Test\n80% / 20%', ACCENT),
    ('4 Models\ntrained', RED),
]
box_w, box_h, gap = 1.55, 0.7, 0.12
total = len(steps)*(box_w+gap) - gap
x0 = (11 - total) / 2
for i, (label, col) in enumerate(steps):
    x = x0 + i*(box_w+gap)
    rect = mpatches.FancyBboxPatch((x, 1.3), box_w, box_h,
                                    boxstyle='round,pad=0.05',
                                    facecolor=col, alpha=0.85, edgecolor='white', lw=1.5)
    ax.add_patch(rect)
    ax.text(x+box_w/2, 1.3+box_h/2, label, ha='center', va='center',
            color='white', fontsize=10, fontweight='bold')
    if i < total - 1:
        ax.annotate('', xy=(x+box_w+gap-0.02, 1.3+box_h/2),
                    xytext=(x+box_w+0.02, 1.3+box_h/2),
                    arrowprops=dict(arrowstyle='->', color=DARK, lw=1.5))
ax.set_xlim(0, 11); ax.set_ylim(0.9, 2.5)
ax.set_title('Data Preparation & Modelling Pipeline', fontweight='bold', fontsize=13, y=0.98)
plt.tight_layout()
plt.savefig(f'{OUT}/fig0_pipeline.png', bbox_inches='tight')
plt.close()
print("→ fig0_pipeline.png")

print("\n\nAll Part 2 figures saved to /home/claude/figures2/")
print("Script complete.")