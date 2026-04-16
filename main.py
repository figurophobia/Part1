import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ── Color palette ──────────────────────────────────────────────────────────
PALETTE = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B',
           '#44BBA4', '#E94F37', '#393E41', '#F5A623', '#7BC67E']
PRIMARY   = '#2E86AB'
SECONDARY = '#A23B72'
ACCENT    = '#F18F01'

sns.set_theme(style='whitegrid', font_scale=1.1)
plt.rcParams.update({'figure.dpi': 150, 'font.family': 'DejaVu Sans'})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(BASE_DIR, 'figures')
os.makedirs(OUTPUT, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(BASE_DIR, 'survey.csv')
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ═══════════════════════════════════════════════════════════════════════════
# 1. GENERAL DESCRIPTION
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== DATASET OVERVIEW ===")
print(df.dtypes)
print("\nFirst 3 rows:")
print(df.head(3).to_string())

# ═══════════════════════════════════════════════════════════════════════════
# 2. ATTRIBUTE DESCRIPTION
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== VALUE COUNTS PER COLUMN ===")
for col in df.columns:
    if col not in ['Timestamp', 'comments', 'state']:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).head(10))

# ═══════════════════════════════════════════════════════════════════════════
# 3. MISSING DATA
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== MISSING DATA ===")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing %', ascending=False)
print(missing_df)

# Figure: missing data heatmap
fig, ax = plt.subplots(figsize=(10, 4))
missing_plot = missing_df[missing_df['Missing Count'] > 0]
colors = [PRIMARY if p < 20 else SECONDARY if p < 50 else ACCENT for p in missing_plot['Missing %']]
bars = ax.barh(missing_plot.index, missing_plot['Missing %'], color=colors)
ax.set_xlabel('Missing Values (%)')
ax.set_title('Missing Data per Column', fontsize=14, fontweight='bold')
for bar, val in zip(bars, missing_plot['Missing %']):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}%', va='center', fontsize=9)
patches = [
    mpatches.Patch(color=PRIMARY,   label='< 20% missing'),
    mpatches.Patch(color=SECONDARY, label='20-50% missing'),
    mpatches.Patch(color=ACCENT,    label='> 50% missing'),
]
ax.legend(handles=patches, loc='lower right', fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig1_missing_data.png', bbox_inches='tight')
plt.close()
print("→ fig1_missing_data.png saved")

# ═══════════════════════════════════════════════════════════════════════════
# 4. AGE DISTRIBUTION & OUTLIERS
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== AGE STATS ===")
print(df['Age'].describe())

# Clean age for visualisation (outliers exist)
age_clean = df['Age'][(df['Age'] >= 16) & (df['Age'] <= 75)]
print(f"\nAge outliers removed: {len(df) - len(age_clean)}")
print(f"Valid age range: {age_clean.min()} – {age_clean.max()}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(age_clean, bins=25, color=PRIMARY, edgecolor='white', alpha=0.85)
axes[0].set_title('Age Distribution (cleaned)', fontweight='bold')
axes[0].set_xlabel('Age')
axes[0].set_ylabel('Count')
axes[0].axvline(age_clean.mean(), color=ACCENT, linestyle='--', lw=2, label=f'Mean: {age_clean.mean():.1f}')
axes[0].legend()

# Boxplot raw vs cleaned to show outliers
axes[1].boxplot([df['Age'].dropna(), age_clean],
                labels=['Raw', 'Cleaned (16-75)'],
                patch_artist=True,
                boxprops=dict(facecolor=PRIMARY, alpha=0.6),
                medianprops=dict(color=ACCENT, lw=2))
axes[1].set_title('Age Boxplot: Raw vs Cleaned', fontweight='bold')
axes[1].set_ylabel('Age')
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig2_age_distribution.png', bbox_inches='tight')
plt.close()
print("→ fig2_age_distribution.png saved")

# ═══════════════════════════════════════════════════════════════════════════
# 5. GENDER CLEANING & DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════
def clean_gender(g):
    if pd.isna(g): return 'Unknown'
    g = str(g).strip().lower()
    male_kws   = ['male', 'm', 'man', 'cis male', 'cis man', 'maile', 'mal', 'male (cis)', 'make']
    female_kws = ['female', 'f', 'woman', 'cis female', 'cis woman', 'femail', 'femake', 'female (cis)', 'female/woman']
    if any(k == g for k in male_kws) or g in ['m', 'male']:  return 'Male'
    if any(k in g for k in ['male']) and 'fe' not in g and 'trans' not in g: return 'Male'
    if any(k in g for k in female_kws) or 'female' in g: return 'Female'
    return 'Other/Non-binary'

df['Gender_clean'] = df['Gender'].apply(clean_gender)
print("\n=== GENDER DISTRIBUTION (cleaned) ===")
print(df['Gender_clean'].value_counts())

gender_counts = df['Gender_clean'].value_counts()
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(gender_counts.index, gender_counts.values,
              color=[PRIMARY, SECONDARY, ACCENT][:len(gender_counts)],
              edgecolor='white', width=0.55)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'{int(bar.get_height())}', ha='center', va='bottom', fontweight='bold')
ax.set_title('Gender Distribution (Cleaned)', fontweight='bold')
ax.set_ylabel('Count')
ax.set_xlabel('Gender')
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig3_gender_distribution.png', bbox_inches='tight')
plt.close()
print("→ fig3_gender_distribution.png saved")

# ═══════════════════════════════════════════════════════════════════════════
# 6. TOP COUNTRIES
# ═══════════════════════════════════════════════════════════════════════════
top_countries = df['Country'].value_counts().head(10)
print("\n=== TOP 10 COUNTRIES ===")
print(top_countries)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(top_countries.index[::-1], top_countries.values[::-1],
               color=sns.color_palette('Blues_r', len(top_countries))[::-1])
for bar in bars:
    ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
            f'{int(bar.get_width())}', va='center', fontsize=9)
ax.set_title('Top 10 Countries by Respondents', fontweight='bold')
ax.set_xlabel('Number of Respondents')
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig4_top_countries.png', bbox_inches='tight')
plt.close()
print("→ fig4_top_countries.png saved")

# ═══════════════════════════════════════════════════════════════════════════
# 7. TREATMENT RATE (TARGET VARIABLE)
# ═══════════════════════════════════════════════════════════════════════════
treat = df['treatment'].value_counts()
print("\n=== TREATMENT (target) ===")
print(treat)
print(f"Treatment rate: {treat.get('Yes',0)/len(df)*100:.1f}%")

# ═══════════════════════════════════════════════════════════════════════════
# 8. KEY CATEGORICAL DISTRIBUTIONS (grid)
# ═══════════════════════════════════════════════════════════════════════════
cat_cols = ['family_history', 'treatment', 'remote_work', 'tech_company',
            'self_employed', 'obs_consequence']
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, col in enumerate(cat_cols):
    vc = df[col].fillna('N/A').value_counts(dropna=False)
    colors_col = sns.color_palette('Set2', len(vc))
    axes[i].bar(vc.index.astype(str), vc.values, color=colors_col, edgecolor='white')
    axes[i].set_title(col.replace('_', ' ').title(), fontweight='bold', fontsize=10)
    axes[i].tick_params(axis='x', rotation=20, labelsize=8)
    for bar in axes[i].patches:
        axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=7)
plt.suptitle('Distribution of Key Binary/Categorical Variables', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig5_categorical_dist.png', bbox_inches='tight')
plt.close()
print("→ fig5_categorical_dist.png saved")

# ═══════════════════════════════════════════════════════════════════════════
# 9. WORK INTERFERENCE & COMPANY SIZE
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

wi_order = ['Never', 'Rarely', 'Sometimes', 'Often', 'NA']
wi = df['work_interfere'].fillna('NA').value_counts()
wi = wi.reindex([o for o in wi_order if o in wi.index])
axes[0].bar(wi.index, wi.values, color=sns.color_palette('RdYlGn_r', len(wi)), edgecolor='white')
axes[0].set_title('Work Interference by Mental Health', fontweight='bold')
axes[0].set_xlabel('Frequency')
axes[0].set_ylabel('Count')

emp_order = ['1-5', '6-25', '26-100', '100-500', '500-1000', 'More than 1000']
emp = df['no_employees'].value_counts()
emp = emp.reindex([o for o in emp_order if o in emp.index])
axes[1].bar(emp.index, emp.values, color=sns.color_palette('Blues', len(emp)), edgecolor='white')
axes[1].set_title('Company Size Distribution', fontweight='bold')
axes[1].set_xlabel('Employees')
axes[1].set_ylabel('Count')
axes[1].tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig6_work_interference_compsize.png', bbox_inches='tight')
plt.close()
print("→ fig6_work_interference_compsize.png saved")

# ═══════════════════════════════════════════════════════════════════════════
# 10. CORRELATION HEATMAP (encoded categoricals)
# ═══════════════════════════════════════════════════════════════════════════
encode_map = {
    'treatment':              {'Yes': 1, 'No': 0},
    'family_history':         {'Yes': 1, 'No': 0},
    'remote_work':            {'Yes': 1, 'No': 0},
    'tech_company':           {'Yes': 1, 'No': 0},
    'self_employed':          {'Yes': 1, 'No': 0},
    'obs_consequence':        {'Yes': 1, 'No': 0},
    'mental_health_consequence': {'Yes': 1, 'No': 0, 'Maybe': 0.5},
    'phys_health_consequence':   {'Yes': 1, 'No': 0, 'Maybe': 0.5},
    'mental_health_interview':   {'Yes': 1, 'No': 0, 'Maybe': 0.5},
    'phys_health_interview':     {'Yes': 1, 'No': 0, 'Maybe': 0.5},
    'mental_vs_physical':        {'Yes': 1, "Don't know": 0.5, 'No': 0},
    'benefits':                  {'Yes': 1, "Don't know": 0.5, 'No': 0},
}

df_enc = df.copy()
for col, mapping in encode_map.items():
    df_enc[col] = df_enc[col].map(mapping)

corr_cols = list(encode_map.keys()) + ['Age']
df_corr = df_enc[corr_cols].copy()
df_corr['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df_corr['Age'] = df_corr['Age'].where((df_corr['Age'] >= 16) & (df_corr['Age'] <= 75))

corr_matrix = df_corr.corr()
print("\n=== TOP CORRELATIONS WITH 'treatment' ===")
print(corr_matrix['treatment'].sort_values(ascending=False).to_string())

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1,
            mask=mask, ax=ax, linewidths=0.5,
            annot_kws={'size': 8})
ax.set_title('Correlation Matrix — Key Variables', fontweight='bold', fontsize=13)
ax.tick_params(axis='x', rotation=45, labelsize=8)
ax.tick_params(axis='y', rotation=0, labelsize=8)
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig7_correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("→ fig7_correlation_heatmap.png saved")

# ═══════════════════════════════════════════════════════════════════════════
# 11. TREATMENT RATE BY GENDER & FAMILY HISTORY
# ═══════════════════════════════════════════════════════════════════════════
df_enc['Gender_clean'] = df['Gender_clean']
df_enc['treatment_bin'] = (df['treatment'] == 'Yes').astype(int)
df_enc['family_history_bin'] = (df['family_history'] == 'Yes').astype(int)

# Treatment by gender
treat_gender = df_enc.groupby('Gender_clean')['treatment_bin'].mean().sort_values(ascending=False)
# Treatment by family history
treat_fh = df_enc.groupby('family_history')['treatment_bin'].mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(treat_gender.index, treat_gender.values * 100,
            color=[PRIMARY, SECONDARY, ACCENT][:len(treat_gender)], edgecolor='white')
axes[0].set_title('Treatment-Seeking Rate by Gender', fontweight='bold')
axes[0].set_ylabel('% Sought Treatment')
axes[0].set_ylim(0, 100)
for bar in axes[0].patches:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{bar.get_height():.1f}%', ha='center', va='bottom', fontweight='bold')

axes[1].bar(treat_fh.index, treat_fh.values * 100,
            color=[PRIMARY, SECONDARY], edgecolor='white')
axes[1].set_title('Treatment-Seeking Rate by Family History', fontweight='bold')
axes[1].set_ylabel('% Sought Treatment')
axes[1].set_ylim(0, 100)
for bar in axes[1].patches:
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{bar.get_height():.1f}%', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig8_treatment_by_gender_fh.png', bbox_inches='tight')
plt.close()
print("→ fig8_treatment_by_gender_fh.png saved")

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY STATISTICS TABLE
# ═══════════════════════════════════════════════════════════════════════════
summary = {
    'Total respondents':         len(df),
    'Countries represented':     df['Country'].nunique(),
    'Columns (attributes)':      df.shape[1],
    'Sought treatment (Yes)':    f"{(df['treatment']=='Yes').sum()} ({(df['treatment']=='Yes').mean()*100:.1f}%)",
    'Have family history':       f"{(df['family_history']=='Yes').sum()} ({(df['family_history']=='Yes').mean()*100:.1f}%)",
    'Work in tech company':      f"{(df['tech_company']=='Yes').sum()} ({(df['tech_company']=='Yes').mean()*100:.1f}%)",
    'Work remotely':             f"{(df['remote_work']=='Yes').sum()} ({(df['remote_work']=='Yes').mean()*100:.1f}%)",
    'Self-employed':             f"{(df['self_employed']=='Yes').sum()} ({(df['self_employed']=='Yes').mean()*100:.1f}%)",
    'Mean age (cleaned)':        f"{age_clean.mean():.1f} years",
    'Age std dev (cleaned)':     f"{age_clean.std():.1f} years",
    'Age outliers':              len(df) - len(age_clean),
    'Rows with any missing':     df.isnull().any(axis=1).sum(),
}

print("\n=== FINAL SUMMARY ===")
for k, v in summary.items():
    print(f"  {k:40s}: {v}")

print(f"\n\nAll figures saved to {OUTPUT}")
print("Script completed successfully.")
