"""
notebooks/analysis_01_full_trace.py

Analysis of ProfilingUD features on GPQA-Diamond reasoning traces.
Compares linguistically correct vs. incorrect reasoning at full-trace level.

Sections
--------
  1. Setup & data loading
  2. Feature name cleanup + category mapping
  3. Data quality: variance filtering
  4. Descriptive stats per group
  5. PCA: do the two groups cluster?
  6. Statistical testing: Mann-Whitney U + BH-FDR + Cohen's d per feature
  7. Results table: features ranked by effect size
  8. Violin plots for top features, grouped by category

Run from the project root:
  python code/analysis/analysis_01_full_trace.py
Figures saved to results/
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# 0. Paths
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='gpqa_main',
                   help='Dataset prefix, e.g. gpqa_main, gpqa_main_budget512 (default: gpqa_main)')
    p.add_argument('--model', default='qwen3-8b',
                   help='Model slug, e.g. qwen3-8b, qwen3-0.6b (default: qwen3-8b)')
    p.add_argument('--profile-suffix', default='full',
                   help="feature-file suffix: 'full' (default) or 'trajectory'. "
                        "Non-full reads {ds}_<suffix>.csv and writes to a "
                        "<name>_<suffix> results folder.")
    return p.parse_args()

args   = _parse_args()
SUBSET = args.dataset.replace('gpqa_', '')
MODEL  = args.model
SUFFIX = args.profile_suffix
DISPLAY = f'{args.dataset}, {MODEL}'

ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_PATH   = os.path.join(ROOT, 'data', 'profiled', MODEL, f'{args.dataset}_{SUFFIX}.csv')
_res_name   = '01_full_trace_features' if SUFFIX == 'full' else f'01_full_trace_features_{SUFFIX}'
RESULTS_DIR = os.path.join(ROOT, 'results', MODEL, SUBSET, _res_name)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)
print(f'Loaded: {df.shape[0]} traces × {df.shape[1]} columns')
print(f'Correct: {df["is_correct"].sum()}  |  Incorrect: {(~df["is_correct"]).sum()}')

METADATA = ['id', 'is_correct', 'correct_answer', 'predicted_answer',
            'thinking_budget', 'thinking_tokens', 'answer_entropy',
            'answer_logprob', 'answer_entropy_ok', 'model']
if SUFFIX != 'full':
    METADATA = METADATA + ['n_sentences', 'thinking_token_entropies']
feat_cols_raw = [c for c in df.columns
                 if c not in METADATA and pd.api.types.is_numeric_dtype(df[c])]

# ---------------------------------------------------------------------------
# 2. Feature name cleanup
#    ProfilingUD's flatten produces doubled prefixes like upos_dist_upos_dist_NOUN.
#    Strip the first occurrence of a repeated segment.
# ---------------------------------------------------------------------------

def clean_col(name: str) -> str:
    parts = name.split('_')
    # Find the longest prefix that repeats itself
    for i in range(1, len(parts)):
        prefix = '_'.join(parts[:i])
        rest   = '_'.join(parts[i:])
        if rest.startswith(prefix + '_') or rest == prefix:
            return rest
    return name

rename_map = {c: clean_col(c) for c in feat_cols_raw}
df = df.rename(columns=rename_map)
feat_cols = [rename_map[c] for c in feat_cols_raw]
print(f'Features after cleanup: {len(feat_cols)}')

# ---------------------------------------------------------------------------
# 3. Feature category mapping
#    Based on profiling-legend.txt
# ---------------------------------------------------------------------------

def get_category(feat: str) -> str:
    if feat in ('n_sentences', 'n_tokens', 'tokens_per_sent', 'char_per_tok', 'chars'):
        return 'Raw Text'
    if feat.startswith('ttr_'):
        return 'Lexical Variety'
    if feat.startswith('upos_dist_') or feat == 'lexical_density':
        return 'Morphosyntactic (POS)'
    if feat.startswith('verbs_') or feat.startswith('aux_'):
        return 'Morphology (Verbal)'
    if feat in ('verbal_head_per_sent', 'verbal_root_perc', 'avg_token_per_clause',
                'avg_links_len', 'max_links_len', 'avg_max_links_len', 'avg_max_depth',
                'avg_verb_edges') or feat.startswith('verb_edges_'):
        return 'Syntactic (Global)'
    if feat.startswith('dep_dist_'):
        return 'Dependency Relations'
    if feat in ('subj_pre', 'subj_post', 'obj_pre', 'obj_post',
                'n_subj_pre', 'n_subj_post', 'n_obj_pre', 'n_obj_post'):
        return 'Word Order'
    if 'prepositional' in feat or feat == 'n_prepositional_chains':
        return 'Prepositional Chains'
    if 'subordinate' in feat or 'principal_proposition' in feat or feat == 'avg_subordinate_chain_len':
        return 'Subordination'
    return 'Other'

category_map = {f: get_category(f) for f in feat_cols}
categories   = sorted(set(category_map.values()))
print('\nFeatures per category:')
for cat in categories:
    n = sum(1 for v in category_map.values() if v == cat)
    print(f'  {cat}: {n}')

# ---------------------------------------------------------------------------
# 4. Data quality: remove near-zero-variance features
# ---------------------------------------------------------------------------

X = df[feat_cols].copy()
variance = X.var()
low_var_mask = variance < 1e-6
n_removed = low_var_mask.sum()
feat_cols = [f for f in feat_cols if not low_var_mask[f]]
X = X[feat_cols]
print(f'\nRemoved {n_removed} near-zero-variance features. Remaining: {len(feat_cols)}')

# ---------------------------------------------------------------------------
# 5. Descriptive stats per group
# ---------------------------------------------------------------------------

correct   = X[df['is_correct'] == True]
incorrect = X[df['is_correct'] == False]

desc = pd.DataFrame({
    'mean_correct':   correct.mean(),
    'mean_incorrect': incorrect.mean(),
    'std_correct':    correct.std(),
    'std_incorrect':  incorrect.std(),
})
desc['mean_diff'] = desc['mean_correct'] - desc['mean_incorrect']
desc['category']  = [category_map.get(f, 'Other') for f in desc.index]
print('\nDescriptive stats (top 10 by |mean_diff|):')
print(desc.reindex(desc['mean_diff'].abs().nlargest(10).index)[
    ['category', 'mean_correct', 'mean_incorrect', 'mean_diff']
].to_string())

# ---------------------------------------------------------------------------
# 6. PCA: do the two groups cluster?
# ---------------------------------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
var_explained = pca.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(7, 5))
colors = {True: '#2196F3', False: '#F44336'}
labels = {True: f'Correct (n={correct.shape[0]})', False: f'Incorrect (n={incorrect.shape[0]})'}
for label, group_df in df.groupby('is_correct'):
    idx = group_df.index
    ax.scatter(X_pca[idx, 0], X_pca[idx, 1],
               c=colors[label], label=labels[label], alpha=0.7, s=40, edgecolors='none')
ax.set_xlabel(f'PC1 ({var_explained[0]*100:.1f}% var)')
ax.set_ylabel(f'PC2 ({var_explained[1]*100:.1f}% var)')
ax.set_title(f'PCA of ProfilingUD features\n{DISPLAY} (full trace)')
ax.legend()
plt.tight_layout()
pca_path = os.path.join(RESULTS_DIR, 'pca_full_trace.png')
plt.savefig(pca_path, dpi=150)
plt.close()
print(f'\nPCA plot saved → {pca_path}')

# ---------------------------------------------------------------------------
# 7. Statistical testing: Mann-Whitney U + BH-FDR + Cohen's d
# ---------------------------------------------------------------------------

def cohens_d(a, b):
    """Cohen's d effect size (pooled std)."""
    na, nb = len(a), len(b)
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1)**2 + (nb - 1) * b.std(ddof=1)**2) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled_std if pooled_std > 0 else 0.0

results = []
for feat in feat_cols:
    a = correct[feat].dropna().values
    b = incorrect[feat].dropna().values
    if len(a) < 3 or len(b) < 3:
        continue
    stat, p = mannwhitneyu(a, b, alternative='two-sided')
    d = cohens_d(pd.Series(a), pd.Series(b))
    results.append({
        'feature':  feat,
        'category': category_map.get(feat, 'Other'),
        'mean_correct':   a.mean(),
        'mean_incorrect': b.mean(),
        'cohen_d':  d,
        'abs_d':    abs(d),
        'p_raw':    p,
    })

results_df = pd.DataFrame(results)

# BH-FDR correction
reject, p_fdr, _, _ = multipletests(results_df['p_raw'], alpha=0.05, method='fdr_bh')
results_df['p_fdr']    = p_fdr
results_df['rejected'] = reject
results_df = results_df.sort_values('abs_d', ascending=False).reset_index(drop=True)

n_sig = results_df['rejected'].sum()
print(f'\nStatistical testing: {len(results_df)} features tested')
print(f'  Significant after BH-FDR (α=0.05): {n_sig}')

# Save full results table
table_path = os.path.join(RESULTS_DIR, 'feature_stats_full_trace.csv')
results_df.to_csv(table_path, index=False)
print(f'  Full table saved → {table_path}')

# Print top 20
print('\nTop 20 features by |Cohen\'s d|:')
print(results_df[['feature', 'category', 'mean_correct', 'mean_incorrect',
                   'cohen_d', 'p_raw', 'p_fdr', 'rejected']].head(20).to_string(index=False))

# ---------------------------------------------------------------------------
# 8. Summary: significant features by category
# ---------------------------------------------------------------------------

print('\nSignificant features (after FDR) by category:')
sig_df = results_df[results_df['rejected']]
if len(sig_df) == 0:
    print('  None — likely underpowered at n=100. Top features by effect size:')
    sig_df = results_df.head(20)

cat_summary = (sig_df.groupby('category')
               .agg(n_features=('feature', 'count'),
                    mean_abs_d=('abs_d', 'mean'),
                    max_abs_d=('abs_d', 'max'))
               .sort_values('mean_abs_d', ascending=False))
print(cat_summary.to_string())

# ---------------------------------------------------------------------------
# 9. Violin plots: top 12 features by |Cohen's d|
# ---------------------------------------------------------------------------

top_feats = results_df.head(12)['feature'].tolist()
n_cols = 4
n_rows = int(np.ceil(len(top_feats) / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows))
axes = axes.flatten()

for i, feat in enumerate(top_feats):
    ax = axes[i]
    data_c = correct[feat].dropna().values
    data_i = incorrect[feat].dropna().values
    parts = ax.violinplot([data_c, data_i], positions=[0, 1], showmedians=True,
                          showextrema=True)
    parts['bodies'][0].set_facecolor('#2196F3')
    parts['bodies'][1].set_facecolor('#F44336')
    for pc in parts['bodies']:
        pc.set_alpha(0.7)

    row = results_df[results_df['feature'] == feat].iloc[0]
    sig_marker = '***' if row['p_fdr'] < 0.001 else ('**' if row['p_fdr'] < 0.01 else
                  ('*' if row['p_fdr'] < 0.05 else f"d={row['cohen_d']:.2f}"))
    short_name = feat.replace('dep_dist_', '').replace('upos_dist_', '').replace('verbs_', '')
    cat = category_map.get(feat, '')
    ax.set_title(f'{short_name}\n[{cat}]  {sig_marker}', fontsize=7.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Correct', 'Incorrect'], fontsize=8)
    ax.tick_params(axis='y', labelsize=7)

for j in range(len(top_feats), len(axes)):
    axes[j].set_visible(False)

fig.suptitle(f'Top 12 features by |Cohen\'s d|\n{DISPLAY} (full trace)', y=1.01)
plt.tight_layout()
violin_path = os.path.join(RESULTS_DIR, 'violin_top_features_full_trace.png')
plt.savefig(violin_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nViolin plots saved → {violin_path}')

# ---------------------------------------------------------------------------
# 10. Category-level summary bar chart: mean |Cohen's d| per category
# ---------------------------------------------------------------------------

cat_d = (results_df.groupby('category')['abs_d']
         .mean()
         .sort_values(ascending=True))

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.barh(cat_d.index, cat_d.values, color='steelblue', edgecolor='white')
ax.set_xlabel("|Cohen's d| (mean over features in category)")
ax.set_title(f'Mean effect size per feature category\n{DISPLAY} (full trace)')
ax.axvline(0.2, color='gray', linestyle='--', linewidth=0.8, label='small (d=0.2)')
ax.axvline(0.5, color='gray', linestyle='-.',  linewidth=0.8, label='medium (d=0.5)')
ax.legend(fontsize=8)
plt.tight_layout()
cat_path = os.path.join(RESULTS_DIR, 'category_effect_size_full_trace.png')
plt.savefig(cat_path, dpi=150)
plt.close()
print(f'Category bar chart saved → {cat_path}')

print('\nDone. All results saved to results/')
