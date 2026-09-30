"""
notebooks/analysis_00_descriptive.py

Aggregate descriptive analyses — all 4 datasets pooled.

Pools gpqa_main, musr_murder_mysteries, strategyqa_train and bbh_selected
with per-dataset z-scoring (so cross-dataset scale differences cannot act
as a proxy for correctness labels).

Sections
--------
  A. Data loading & per-dataset z-scoring
  B. Analysis 01 — Per-feature Mann-Whitney U + BH-FDR + Cohen's d
       Violin plots for top-20 features by |d|, coloured by category
  C. Analysis 02 — Centroid permutation test (global + per category)
       Bar chart of observed vs. permutation-null centroid distances
  D. Analysis 03 — Sentence-level decile drift
       Divergence curve, cumulative AUC (how early can we predict correctness?)
  E. Analysis 05 — Step-level quintile drift
       Same analyses as D, but on reasoning steps instead of sentences

Outputs → results/aggregate/descriptive/
  feature_stats.csv
  top_feature_violins.png
  centroid_permtest.csv
  centroid_permtest.png
  sentence_divergence_curve.csv
  sentence_divergence_curve.png
  sentence_per_decile_tests.csv
  sentence_cumulative_auc.csv
  sentence_cumulative_auc.png
  step_divergence_curve.csv
  step_divergence_curve.png
  step_per_decile_tests.csv
  step_cumulative_auc.csv
  step_cumulative_auc.png

Usage
-----
  python notebooks/analysis_00_descriptive.py
"""

import argparse
import os
import re
import warnings

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, sem
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

# ===========================================================================
# 0. Configuration
# ===========================================================================

def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='qwen3-8b',
                   help='Model slug, e.g. qwen3-8b')
    p.add_argument('--datasets', nargs='+',
                   default=['gpqa_main', 'musr_murder_mysteries',
                            'strategyqa_train', 'bbh_selected'],
                   help='Dataset prefixes to include')
    p.add_argument('--profile-suffix', default='full',
                   help="feature-file suffix: 'full' (trace-level, default) or "
                        "'trajectory' (temporal-trajectory features). Non-full "
                        "suffixes write to descriptive_<suffix>/ and skip the "
                        "sentence/step drift sections.")
    return p.parse_args()

args = _parse_args()

MODEL  = args.model
SUFFIX = args.profile_suffix

ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_desc_dir   = 'descriptive' if SUFFIX == 'full' else f'descriptive_{SUFFIX}'
RESULTS_DIR = os.path.join(ROOT, 'results', MODEL, 'aggregate', _desc_dir)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Datasets to pool — must all have profiled CSVs
DATASETS = args.datasets

DATASET_LABELS = {
    'gpqa_main':              'GPQA-Main',
    'musr_murder_mysteries':  'MuSR Murder',
    'strategyqa_train':       'StrategyQA',
    'bbh_selected':           'BBH (selected)',
}

RANDOM_SEED = 42
N_PERM         = 2000  # permutations per centroid/decile test (moderate: ~1 min)
N_DECILES_SENT = 10    # deciles for sentence-level analysis
N_REPEATS_AUC  =  3   # repeated K-fold CV for cumulative AUC
N_FOLDS_AUC    =  5

# Colour palette for linguistic feature categories
CAT_COLORS = {
    'Raw Text':             '#607D8B',
    'Lexical Variety':      '#9C27B0',
    'Morphosyntactic (POS)':'#FF9800',
    'Morphology (Verbal)':  '#F44336',
    'Syntactic (Global)':   '#2196F3',
    'Dependency Relations': '#009688',
    'Word Order':           '#795548',
    'Prepositional Chains': '#CDDC39',
    'Subordination':        '#E91E63',
    'Other':                '#9E9E9E',
}

METADATA = {'id', 'is_correct', 'correct_answer', 'predicted_answer'}
if SUFFIX != 'full':
    # trajectory CSVs carry n_sentences as a covariate, not a trajectory feature
    METADATA = METADATA | {'n_sentences'}

# ===========================================================================
# Shared helpers
# ===========================================================================

def clean_col(name: str) -> str:
    """Strip repeated prefix artifacts from ProfilingUD column names.
    E.g. 'upos_dist_upos_dist_NOUN' → 'upos_dist_NOUN'."""
    parts = name.split('_')
    for i in range(1, len(parts)):
        prefix = '_'.join(parts[:i])
        rest   = '_'.join(parts[i:])
        if rest.startswith(prefix + '_') or rest == prefix:
            return rest
    return name


def get_category(feat: str) -> str:
    """Map a ProfilingUD feature name to a high-level linguistic category."""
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
    if 'subordinate' in feat or 'principal_proposition' in feat:
        return 'Subordination'
    return 'Other'


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled-SD Cohen's d (correct group − incorrect group)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled_sd = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 +
                         (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled_sd if pooled_sd > 1e-10 else 0.0


def short_name(feat: str) -> str:
    """Human-readable feature label for plot titles."""
    return (feat.replace('dep_dist_', '').replace('upos_dist_', '')
                .replace('verbs_', '').replace('aux_', ''))


# ===========================================================================
# A. Data loading & per-dataset z-scoring
# ===========================================================================

def load_full_pooled() -> tuple[pd.DataFrame, list[str]]:
    """
    Load full-trace profiled CSVs for all datasets, z-score features within
    each dataset, then concatenate.  Returns (pooled_df, feat_cols).

    Per-dataset z-scoring is crucial: it removes cross-dataset scale effects
    so that the pooled label signal reflects within-dataset correct/incorrect
    differences rather than dataset identity.
    """
    print('=' * 60)
    print('A. Loading full-trace data (all datasets)')
    print('=' * 60)

    frames = []
    for ds in DATASETS:
        path = os.path.join(ROOT, 'data', 'profiled', MODEL, f'{ds}_{SUFFIX}.csv')
        assert os.path.exists(path), f'Missing: {path}'
        df = pd.read_csv(path)

        # Clean doubled-prefix column names
        feat_raw = [c for c in df.columns if c not in METADATA
                    and pd.api.types.is_numeric_dtype(df[c])]
        rmap = {c: clean_col(c) for c in feat_raw}
        df = df.rename(columns=rmap)
        df['dataset'] = ds
        frames.append(df)
        print(f'  {DATASET_LABELS[ds]:25s}: {len(df):4d} traces  '
              f'({df["is_correct"].sum()} correct)')

    # Find common feature columns across all datasets (numeric only)
    common_feats = None
    for df in frames:
        this_feats = set(c for c in df.columns
                         if c not in METADATA and c != 'dataset'
                         and pd.api.types.is_numeric_dtype(df[c]))
        common_feats = this_feats if common_feats is None else common_feats & this_feats
    feat_cols = sorted(common_feats)

    # Remove near-zero-variance features (computed before z-scoring)
    all_data = pd.concat(frames, ignore_index=True)
    low_var = all_data[feat_cols].var() < 1e-6
    feat_cols = [f for f in feat_cols if not low_var[f]]

    # Per-dataset z-scoring: standardize each feature within each dataset
    z_frames = []
    for df in frames:
        z_df = df.copy()
        scaler = StandardScaler()
        z_df[feat_cols] = scaler.fit_transform(df[feat_cols].fillna(0))
        z_frames.append(z_df)

    pooled = pd.concat(z_frames, ignore_index=True)
    print(f'\nPooled: {len(pooled)} traces, {len(feat_cols)} features '
          f'({pooled["is_correct"].sum()} correct, '
          f'{(~pooled["is_correct"].astype(bool)).sum()} incorrect)\n')
    return pooled, feat_cols


def load_subword_pooled(level: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Load sentence-level or step-level profiled CSVs for all datasets,
    z-score features within each dataset, then concatenate.
    level: 'sentences' or 'steps'
    Returns (pooled_df, feat_cols).
    """
    level_meta = {
        'sentences': {'id_col': 'sent_index', 'extra_meta': {'sent_index'}},
        'steps':     {'id_col': 'step_index',  'extra_meta': {'step_index', 'n_steps'}},
    }
    extra = level_meta[level]['extra_meta']
    all_meta = METADATA | extra

    def _load_level_file(path_stem: str) -> pd.DataFrame | None:
        for ext in ('.parquet', '.csv'):
            p = path_stem + ext
            if os.path.exists(p) and os.path.getsize(p) > 0:
                return pd.read_parquet(p) if ext == '.parquet' else pd.read_csv(p)
        return None

    frames = []
    for ds in DATASETS:
        stem = os.path.join(ROOT, 'data', 'profiled', MODEL, f'{ds}_{level}')
        df = _load_level_file(stem)
        if df is None:
            print(f'  [WARN] Missing {level} file for {ds}, skipping.')
            continue
        feat_raw = [c for c in df.columns if c not in all_meta
                    and pd.api.types.is_numeric_dtype(df[c])]
        rmap = {c: clean_col(c) for c in feat_raw}
        df = df.rename(columns=rmap)
        df['dataset'] = ds
        frames.append(df)

    if not frames:
        print(f'  [WARN] No {level} files found — skipping this analysis.')
        return pd.DataFrame(), []

    common_feats = None
    for df in frames:
        this_feats = set(c for c in df.columns
                         if c not in all_meta and c != 'dataset'
                         and pd.api.types.is_numeric_dtype(df[c]))
        common_feats = this_feats if common_feats is None else common_feats & this_feats
    feat_cols = sorted(common_feats)

    all_data = pd.concat(frames, ignore_index=True)
    low_var = all_data[feat_cols].var() < 1e-6
    feat_cols = [f for f in feat_cols if not low_var[f]]

    # Per-dataset z-scoring on the subword-level data
    z_frames = []
    for df in frames:
        z_df = df.copy()
        scaler = StandardScaler()
        z_df[feat_cols] = scaler.fit_transform(df[feat_cols].fillna(0))
        z_frames.append(z_df)

    pooled = pd.concat(z_frames, ignore_index=True)
    return pooled, feat_cols


# ===========================================================================
# B. Analysis 01 — Per-feature Mann-Whitney U + BH-FDR + Cohen's d
# ===========================================================================

def run_analysis_01(pooled: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """
    For each feature, compare correct vs. incorrect traces using Mann-Whitney U
    on the pooled z-scored data.  Apply Benjamini-Hochberg FDR correction.
    Compute Cohen's d for effect size.  Save results and violin plots.
    """
    print('=' * 60)
    print('B. Analysis 01: Per-feature Mann-Whitney + BH-FDR + Cohen\'s d')
    print('=' * 60)

    labels = pooled['is_correct'].astype(bool).values
    corr_mask  = labels
    incorr_mask = ~labels

    rows = []
    for feat in feat_cols:
        a = pooled.loc[corr_mask,  feat].dropna().values
        b = pooled.loc[incorr_mask, feat].dropna().values
        if len(a) < 5 or len(b) < 5:
            rows.append({'feature': feat, 'mw_p': np.nan, 'cohens_d': np.nan,
                         'mean_correct': np.nan, 'mean_incorrect': np.nan})
            continue
        _, p = mannwhitneyu(a, b, alternative='two-sided')
        d    = cohens_d(a, b)
        rows.append({'feature': feat, 'mw_p': p, 'cohens_d': d,
                     'mean_correct': a.mean(), 'mean_incorrect': b.mean()})

    stats_df = pd.DataFrame(rows)
    stats_df['abs_d'] = stats_df['cohens_d'].abs()
    stats_df['category'] = stats_df['feature'].apply(get_category)

    # BH-FDR correction
    valid = stats_df['mw_p'].notna()
    reject, q_vals, _, _ = multipletests(stats_df.loc[valid, 'mw_p'], alpha=0.05, method='fdr_bh')
    stats_df.loc[valid, 'fdr_q']   = q_vals
    stats_df.loc[valid, 'fdr_sig'] = reject
    stats_df['fdr_q']   = stats_df['fdr_q'].fillna(np.nan)
    stats_df['fdr_sig'] = stats_df['fdr_sig'].fillna(False)

    stats_df = stats_df.sort_values('abs_d', ascending=False).reset_index(drop=True)
    out_csv = os.path.join(RESULTS_DIR, 'feature_stats.csv')
    stats_df.to_csv(out_csv, index=False)

    n_sig = int(stats_df['fdr_sig'].sum())
    print(f'FDR-significant features: {n_sig} / {len(stats_df)}')
    print('\nTop-15 features by |Cohen\'s d|:')
    print(stats_df[['feature', 'category', 'cohens_d', 'mw_p', 'fdr_sig']].head(15).to_string(index=False))

    # --- Violin plots for top-20 features ---
    top20 = stats_df.head(20)
    ncols = 4
    nrows = int(np.ceil(len(top20) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.5, nrows * 3.2))
    axes_flat = axes.flatten()

    for i, (_, row) in enumerate(top20.iterrows()):
        ax = axes_flat[i]
        feat = row['feature']
        a = pooled.loc[corr_mask,  feat].dropna().values
        b = pooled.loc[incorr_mask, feat].dropna().values
        cat_color = CAT_COLORS.get(row['category'], '#9E9E9E')

        # Draw violin for each group separately at x=0 (incorrect) and x=1 (correct)
        parts_b = ax.violinplot(b, positions=[0], showmedians=True)
        parts_a = ax.violinplot(a, positions=[1], showmedians=True)
        for pc in parts_b['bodies']:
            pc.set_facecolor('#F44336')
            pc.set_alpha(0.6)
        for pc in parts_a['bodies']:
            pc.set_facecolor('#2196F3')
            pc.set_alpha(0.6)

        sig_marker = ' *' if row['fdr_sig'] else ''
        ax.set_title(f'{short_name(feat)}{sig_marker}\n'
                     f'd={row["cohens_d"]:.2f}  [{row["category"]}]',
                     fontsize=7.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Incorrect', 'Correct'], fontsize=8)
        ax.tick_params(axis='y', labelsize=7)

    # Legend patches
    legend_patches = [
        mpatches.Patch(color='#2196F3', label='Correct'),
        mpatches.Patch(color='#F44336', label='Incorrect'),
    ]
    axes_flat[0].legend(handles=legend_patches, fontsize=7, loc='upper right')

    for j in range(len(top20), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        f'Top-20 features by |Cohen\'s d|  (all 4 datasets pooled, z-scored per dataset)\n'
        f'n={len(pooled)} traces  |  {n_sig} FDR-significant features  |  * = p_FDR<0.05',
        fontsize=10, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'top_feature_violins.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nSaved: feature_stats.csv, top_feature_violins.png\n')
    return stats_df


# ===========================================================================
# C. Analysis 02 — Centroid permutation test
# ===========================================================================

def run_analysis_02(pooled: pd.DataFrame, feat_cols: list[str]) -> None:
    """
    Compute the Euclidean centroid distance between correct and incorrect
    traces in the full feature space (after z-scoring), then test it against
    a permutation null (N_PERM label shuffles).

    Also run the same test separately within each linguistic category.
    This shows which *types* of features drive the multivariate separation.
    """
    print('=' * 60)
    print('C. Analysis 02: Centroid permutation test (global + per category)')
    print('=' * 60)

    rng    = np.random.default_rng(RANDOM_SEED)
    labels = pooled['is_correct'].astype(bool).values
    X      = pooled[feat_cols].fillna(0).values

    def _centroid_dist(X: np.ndarray, labels: np.ndarray) -> float:
        return float(np.linalg.norm(X[labels].mean(0) - X[~labels].mean(0)))

    def _perm_test(X: np.ndarray, labels: np.ndarray, n_perm: int) -> tuple[float, float]:
        obs = _centroid_dist(X, labels)
        null = np.array([_centroid_dist(X, rng.permutation(labels)) for _ in range(n_perm)])
        p    = (np.sum(null >= obs) + 1) / (n_perm + 1)
        return obs, p

    # --- Global test ---
    obs_global, p_global = _perm_test(X, labels, N_PERM)
    print(f'\nGlobal centroid distance: {obs_global:.4f}  (p={p_global:.4f})')

    # --- Per-category tests ---
    category_map = {f: get_category(f) for f in feat_cols}
    categories   = sorted(set(category_map.values()))

    cat_rows = [{'category': 'ALL', 'obs_dist': obs_global, 'p_value': p_global,
                 'significant': p_global < 0.05, 'n_features': len(feat_cols)}]

    for cat in categories:
        cat_feats = [f for f in feat_cols if category_map[f] == cat]
        if len(cat_feats) < 2:
            continue
        X_cat = pooled[cat_feats].fillna(0).values
        obs, p = _perm_test(X_cat, labels, N_PERM)
        sig = p < 0.05
        cat_rows.append({'category': cat, 'obs_dist': obs, 'p_value': p,
                         'significant': sig, 'n_features': len(cat_feats)})
        print(f'  {cat:30s}  n={len(cat_feats):3d}  dist={obs:.4f}  p={p:.4f}  {"*" if sig else ""}')

    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(os.path.join(RESULTS_DIR, 'centroid_permtest.csv'), index=False)

    # --- Bar chart: observed distance per category ---
    fig, ax = plt.subplots(figsize=(11, 5))
    cat_labels_plot = cat_df['category'].tolist()
    colors_plot = [
        CAT_COLORS.get(c, '#9E9E9E') if c != 'ALL' else '#37474F'
        for c in cat_labels_plot
    ]
    bars = ax.bar(range(len(cat_labels_plot)), cat_df['obs_dist'].values,
                  color=colors_plot, alpha=0.85, edgecolor='white')
    for i, (bar, row) in enumerate(zip(bars, cat_df.itertuples())):
        if row.significant:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.003, '*',
                    ha='center', va='bottom', fontsize=13, color='crimson')
    ax.set_xticks(range(len(cat_labels_plot)))
    ax.set_xticklabels(cat_labels_plot, rotation=35, ha='right', fontsize=9)
    ax.set_ylabel('Centroid distance (correct vs. incorrect)')
    ax.set_title('Multivariate centroid distance by feature category\n'
                 f'All 4 datasets pooled  |  n={len(pooled)}  |  * = p<0.05 (permutation, {N_PERM} shuffles)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'centroid_permtest.png'), dpi=150)
    plt.close()
    print(f'\nSaved: centroid_permtest.csv, centroid_permtest.png\n')


# ===========================================================================
# D. Analysis 03 — Sentence-level decile drift
# ===========================================================================

def _run_drift_analysis(
    pooled_sub: pd.DataFrame,
    feat_cols: list[str],
    pos_col: str,
    n_bins: int,
    prefix: str,
    bin_label: str,
    top_feats: list[str],
) -> None:
    """
    Generic drift analysis for a sub-word granularity level (sentences or steps).

    For each trace, maps position indices to equal-width bins (deciles/quintiles),
    averages features within each bin, then:
      1. Divergence curve: centroid distance correct vs. incorrect per bin
         (with per-bin permutation p-value).
      2. Per-bin Mann-Whitney: how many features are significant at each bin?
      3. Cumulative AUC: RF trained on mean features from first 1..K bins.

    Parameters
    ----------
    pooled_sub : z-scored, pooled sub-word dataframe
    feat_cols  : feature column names
    pos_col    : 'sent_index' or 'step_index'
    n_bins     : number of bins (10 for sentences, 5 for steps)
    prefix     : output file prefix ('sentence' or 'step')
    bin_label  : label for bins in plots ('D' for deciles, 'Q' for quintiles)
    top_feats  : features to include in trajectory plots (derived from Analysis 01)
    """
    rng = np.random.default_rng(RANDOM_SEED)

    # Relative position → bin index
    n_pos = pooled_sub.groupby('id')[pos_col].transform('max') + 1
    pooled_sub = pooled_sub.copy()
    pooled_sub['_bin'] = ((pooled_sub[pos_col] / n_pos) * n_bins).clip(upper=n_bins - 0.001).astype(int)

    # Aggregate to (trace × bin) level: mean features per bin
    meta_cols = ['is_correct', 'correct_answer', 'predicted_answer', 'dataset']
    meta_per_trace = pooled_sub.groupby('id')[meta_cols].first()
    bin_df = (pooled_sub.groupby(['id', '_bin'])[feat_cols]
                        .mean()
                        .reset_index()
                        .merge(meta_per_trace.reset_index(), on='id'))

    # Keep only traces that have all bins populated (drop traces shorter than n_bins positions)
    bin_counts = bin_df.groupby('id')['_bin'].nunique()
    full_ids   = bin_counts[bin_counts == n_bins].index
    bin_full   = bin_df[bin_df['id'].isin(full_ids)].copy()

    n_full  = bin_full['id'].nunique()
    labels  = bin_full[bin_full['_bin'] == 0]['is_correct'].astype(bool)
    n_corr  = labels.sum()
    n_incorr = n_full - n_corr
    print(f'  Traces with all {n_bins} bins: {n_full}  ({n_corr} correct, {n_incorr} incorrect)')

    if n_full < 20:
        print(f'  [WARN] Too few traces ({n_full}) for reliable drift analysis — skipping {prefix}.')
        return

    # -----------------------------------------------------------------------
    # D1. Divergence curve — centroid distance per bin + permutation test
    # -----------------------------------------------------------------------
    print(f'  Computing divergence curve ({n_bins} bins × {N_PERM} permutations)...')
    div_rows = []
    for b in range(n_bins):
        sub     = bin_full[bin_full['_bin'] == b]
        lbl     = sub['is_correct'].astype(bool).values
        X_b     = sub[feat_cols].values
        if lbl.sum() < 3 or (~lbl).sum() < 3:
            div_rows.append({'bin': b, 'dist': np.nan, 'p_value': np.nan, 'significant': False})
            continue
        scaler  = StandardScaler()
        X_std   = scaler.fit_transform(X_b)
        obs     = float(np.linalg.norm(X_std[lbl].mean(0) - X_std[~lbl].mean(0)))
        null    = np.array([
            np.linalg.norm(X_std[rng.permutation(lbl)].mean(0) - X_std[~rng.permutation(lbl)].mean(0))
            for _ in range(N_PERM)
        ])
        # Correct permutation (one draw per iteration)
        null = np.empty(N_PERM)
        for k in range(N_PERM):
            perm = rng.permutation(lbl)
            null[k] = np.linalg.norm(X_std[perm].mean(0) - X_std[~perm].mean(0))
        p_val = (np.sum(null >= obs) + 1) / (N_PERM + 1)
        sig   = p_val < 0.05
        div_rows.append({'bin': b, 'dist': obs, 'p_value': p_val, 'significant': sig})
        print(f'    {bin_label}{b} [{"*" if sig else " "}]  dist={obs:.3f}  p={p_val:.4f}')

    div_df = pd.DataFrame(div_rows)
    div_df.to_csv(os.path.join(RESULTS_DIR, f'{prefix}_divergence_curve.csv'), index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    bar_colors = ['#1565C0' if s else '#90CAF9' for s in div_df['significant']]
    ax.bar(div_df['bin'], div_df['dist'].fillna(0), color=bar_colors, edgecolor='white')
    ax.set_xticks(range(n_bins))
    step_pct = 100 // n_bins
    ax.set_xticklabels([f'{bin_label}{b}\n({b*step_pct}–{b*step_pct+step_pct}%)'
                        for b in range(n_bins)], fontsize=8)
    ax.set_xlabel('Position in reasoning trace')
    ax.set_ylabel('Centroid distance (correct vs. incorrect)')

    sig_bins = div_df[div_df['significant']]['bin'].values
    if len(sig_bins) > 0:
        first_sig = sig_bins[0]
        peak_bin  = int(div_df.loc[div_df['dist'].idxmax(), 'bin'])
        ax.axvline(first_sig, color='crimson', linestyle='--', linewidth=1.2,
                   label=f'First significant: {bin_label}{first_sig}')
        ax.axvline(peak_bin,  color='darkorange', linestyle=':', linewidth=1.5,
                   label=f'Peak: {bin_label}{peak_bin}')
        ax.legend(fontsize=8)

    level_str = 'sentence' if prefix == 'sentence' else 'step'
    ax.set_title(f'Linguistic divergence over trace position ({level_str} level)\n'
                 f'All datasets pooled  |  dark blue = p<0.05 permutation  |  n={n_full} traces')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{prefix}_divergence_curve.png'), dpi=150)
    plt.close()

    # -----------------------------------------------------------------------
    # D2. Per-bin Mann-Whitney: which features are significant at each bin?
    # -----------------------------------------------------------------------
    print(f'  Per-bin feature significance tests...')
    test_rows = []
    for b in range(n_bins):
        sub = bin_full[bin_full['_bin'] == b]
        lbl = sub['is_correct'].astype(bool).values
        res = []
        for feat in feat_cols:
            a = sub.loc[lbl,  feat].dropna().values
            c = sub.loc[~lbl, feat].dropna().values
            if len(a) < 3 or len(c) < 3:
                continue
            _, p = mannwhitneyu(a, c, alternative='two-sided')
            d    = cohens_d(a, c)
            res.append({'feature': feat, 'p_raw': p, 'cohen_d': d})
        if not res:
            continue
        res_df = pd.DataFrame(res)
        _, p_fdr, _, _ = multipletests(res_df['p_raw'], alpha=0.05, method='fdr_bh')
        res_df['p_fdr']    = p_fdr
        res_df['rejected'] = p_fdr < 0.05
        res_df['bin']      = b
        test_rows.append(res_df)

    if test_rows:
        all_tests = pd.concat(test_rows, ignore_index=True)
        all_tests.to_csv(os.path.join(RESULTS_DIR, f'{prefix}_per_decile_tests.csv'), index=False)
        n_sig = all_tests[all_tests['rejected']].groupby('bin').size().reindex(range(n_bins), fill_value=0)
        print(f'  Significant features (BH-FDR) per bin: {n_sig.to_dict()}')
    else:
        print('  [WARN] No per-bin tests produced.')

    # -----------------------------------------------------------------------
    # D3. Cumulative AUC — RF trained on first 1..K bins
    #     "How early in the trace can we predict correctness?"
    #     For each K, concatenate mean features from bins 0..K-1 per trace,
    #     then run repeated stratified K-fold CV with a Random Forest.
    # -----------------------------------------------------------------------
    print(f'  Computing cumulative AUC (first 1..{n_bins} bins)...')
    auc_rows = []
    for k in range(1, n_bins + 1):
        # Build feature matrix: mean of each feature over bins 0..k-1 per trace
        early = bin_full[bin_full['_bin'] < k]
        X_k   = early.groupby('id')[feat_cols].mean()
        y_k   = bin_full[bin_full['_bin'] == 0].set_index('id')['is_correct'].astype(int)
        # Align
        idx   = X_k.index.intersection(y_k.index)
        X_k, y_k = X_k.loc[idx].values, y_k.loc[idx].values

        if y_k.sum() < 5 or (len(y_k) - y_k.sum()) < 5:
            auc_rows.append({'bins_used': k, 'mean_auc': np.nan, 'std_auc': np.nan})
            continue

        aucs = []
        for seed_offset in range(N_REPEATS_AUC):
            cv  = StratifiedKFold(n_splits=N_FOLDS_AUC, shuffle=True,
                                  random_state=RANDOM_SEED + seed_offset)
            rf  = RandomForestClassifier(n_estimators=200, max_features='sqrt',
                                         random_state=RANDOM_SEED, n_jobs=-1)
            scores = cross_val_score(rf, X_k, y_k, cv=cv, scoring='roc_auc')
            aucs.extend(scores.tolist())
        auc_rows.append({'bins_used': k, 'mean_auc': np.mean(aucs), 'std_auc': np.std(aucs)})
        print(f'    First {k:2d} {bin_label}(s): AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}')

    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(os.path.join(RESULTS_DIR, f'{prefix}_cumulative_auc.csv'), index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(auc_df['bins_used'], auc_df['mean_auc'], yerr=auc_df['std_auc'],
                marker='o', color='#1565C0', linewidth=1.8, markersize=6, capsize=4)
    ax.set_xlabel(f'Number of {level_str} bins used (first K of {n_bins})')
    ax.set_ylabel('ROC-AUC (mean ± SD)')
    ax.set_xticks(auc_df['bins_used'])
    ax.set_xticklabels([f'{bin_label}{k}' for k in auc_df['bins_used']], fontsize=8)
    valid_auc = auc_df['mean_auc'].dropna()
    y_min = max(0.0, valid_auc.min() - valid_auc.std() * 2)
    y_max = min(1.0, valid_auc.max() + valid_auc.std() * 2)
    ax.set_ylim(y_min, y_max)
    ax.set_title(f'Cumulative AUC — {level_str} level ({n_bins}-bin scheme)\n'
                 f'All datasets pooled  |  {N_REPEATS_AUC}×{N_FOLDS_AUC}-fold RF, n={n_full} traces')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{prefix}_cumulative_auc.png'), dpi=150)
    plt.close()

    print(f'  Saved: {prefix}_divergence_curve.csv/png, '
          f'{prefix}_per_decile_tests.csv, '
          f'{prefix}_cumulative_auc.csv/png\n')


def run_analysis_03(stats_df: pd.DataFrame) -> None:
    """Analysis 03: sentence-level decile drift on the pooled z-scored data."""
    print('=' * 60)
    print('D. Analysis 03: Sentence-level decile drift')
    print('=' * 60)

    pooled_sent, feat_cols_sent = load_subword_pooled('sentences')
    if pooled_sent is None or len(pooled_sent) == 0:
        print('  No sentence data — skipping analysis_03.')
        return

    # Pick top-12 features from Analysis 01 (sorted by |d|), excluding pure length features
    length_feats = {'n_tokens', 'chars', 'n_sentences', 'tokens_per_sent', 'char_per_tok'}
    top_feats = (stats_df[~stats_df['feature'].isin(length_feats) &
                           stats_df['feature'].isin(feat_cols_sent)]
                 .head(12)['feature'].tolist())
    if len(top_feats) < 6:
        top_feats = feat_cols_sent[:12]

    _run_drift_analysis(
        pooled_sub=pooled_sent,
        feat_cols=feat_cols_sent,
        pos_col='sent_index',
        n_bins=N_DECILES_SENT,
        prefix='sentence',
        bin_label='D',
        top_feats=top_feats,
    )


# ===========================================================================
# Main
# ===========================================================================
# E. Analysis 09 — Decile-concatenated classifier (pooled)
# ===========================================================================

_N_REPEATS_IMP_09 = 3
_N_PERM_IMP_09    = 5
_TOP_K_09         = 10

def _base_feat_name(col):
    m = re.match(r'^(.+)_d(\d+)$', col)
    return m.group(1) if m else col

def _decile_of(col):
    m = re.match(r'^(.+)_d(\d+)$', col)
    return int(m.group(2)) if m else -1

def run_analysis_09() -> None:
    """
    Build a decile-concatenated feature matrix from pooled sentence-level data
    (per-dataset z-scored), fit a RF classifier, extract permutation importance,
    and plot how each feature's importance evolves across deciles.
    """
    print('=' * 60)
    print('E. Analysis 09: Decile-concatenated classifier (pooled)')
    print('=' * 60)

    pooled_sent, feat_cols_sent = load_subword_pooled('sentences')
    if pooled_sent is None or len(pooled_sent) == 0:
        print('  No sentence data — skipping analysis_09.')
        return

    length_feats = {'n_tokens', 'chars', 'n_sentences', 'tokens_per_sent', 'char_per_tok'}

    # Assign deciles
    n_pos = pooled_sent.groupby('id')['sent_index'].transform('max') + 1
    pooled_sent = pooled_sent.copy()
    pooled_sent['_decile'] = (
        (pooled_sent['sent_index'] / n_pos) * N_DECILES_SENT
    ).clip(upper=N_DECILES_SENT - 0.001).astype(int)

    # Average per (trace, decile)
    bin_df = pooled_sent.groupby(['id', '_decile'])[feat_cols_sent].mean().reset_index()

    # Drop traces without all deciles
    full_ids  = bin_df.groupby('id')['_decile'].nunique()
    full_ids  = full_ids[full_ids == N_DECILES_SENT].index
    n_dropped = pooled_sent['id'].nunique() - len(full_ids)
    bin_df    = bin_df[bin_df['id'].isin(full_ids)]
    print(f'  Traces with all {N_DECILES_SENT} deciles: {len(full_ids)}  (dropped {n_dropped})')

    # Pivot to wide
    wide = bin_df.pivot(index='id', columns='_decile', values=feat_cols_sent)
    wide.columns = [f'{feat}_d{dec}' for feat, dec in wide.columns]
    wide = wide.reset_index()

    meta   = pooled_sent.groupby('id')['is_correct'].first()
    wide   = wide.merge(meta.reset_index(), on='id')

    wide_feat_cols  = [c for c in wide.columns if c not in ('id', 'is_correct')]
    wide_nolen_cols = [c for c in wide_feat_cols if _base_feat_name(c) not in length_feats]

    y       = wide['is_correct'].astype(int).values
    X_nolen = wide[wide_nolen_cols].values
    print(f'  Feature matrix (no-length): {X_nolen.shape}  |  '
          f'{y.sum()} correct, {(1-y).sum()} incorrect')

    # CV
    aucs = []
    for rep in range(N_REPEATS_AUC):
        cv = StratifiedKFold(n_splits=N_FOLDS_AUC, shuffle=True,
                             random_state=RANDOM_SEED + rep)
        for tr, te in cv.split(X_nolen, y):
            sc  = StandardScaler()
            Xtr = sc.fit_transform(X_nolen[tr])
            Xte = sc.transform(X_nolen[te])
            rf  = RandomForestClassifier(n_estimators=200, max_features='sqrt',
                                         random_state=RANDOM_SEED, n_jobs=-1)
            rf.fit(Xtr, y[tr])
            aucs.append(roc_auc_score(y[te], rf.predict_proba(Xte)[:, 1]))
    m_auc, s_auc = np.mean(aucs), np.std(aucs)
    print(f'  AUC = {m_auc:.3f} ± {s_auc:.3f}  ({N_REPEATS_AUC}×{N_FOLDS_AUC}-fold CV)')
    pd.DataFrame([{'features': 'no-length', 'auc_mean': m_auc, 'auc_std': s_auc,
                   'n_traces': len(y), 'n_features': X_nolen.shape[1]}]
                 ).to_csv(os.path.join(RESULTS_DIR, 'decile_clf_summary.csv'), index=False)

    # Permutation importance
    print(f'  Computing permutation importance ({_N_REPEATS_IMP_09}×{N_FOLDS_AUC}-fold)...')
    fold_imps = []
    for rep in range(_N_REPEATS_IMP_09):
        cv = StratifiedKFold(n_splits=N_FOLDS_AUC, shuffle=True,
                             random_state=RANDOM_SEED + rep)
        for tr, te in cv.split(X_nolen, y):
            sc  = StandardScaler()
            Xtr = sc.fit_transform(X_nolen[tr])
            Xte = sc.transform(X_nolen[te])
            rf  = RandomForestClassifier(n_estimators=150, max_features='sqrt',
                                         random_state=RANDOM_SEED, n_jobs=-1)
            rf.fit(Xtr, y[tr])
            perm = permutation_importance(rf, Xte, y[te],
                                          n_repeats=_N_PERM_IMP_09,
                                          random_state=RANDOM_SEED,
                                          scoring='roc_auc', n_jobs=-1)
            fold_imps.append(perm.importances_mean)

    imp_matrix = np.array(fold_imps)
    imp_df = pd.DataFrame({
        'feature':         wide_nolen_cols,
        'base_feature':    [_base_feat_name(f) for f in wide_nolen_cols],
        'decile':          [_decile_of(f)       for f in wide_nolen_cols],
        'category':        [get_category(_base_feat_name(f)) for f in wide_nolen_cols],
        'importance_mean': imp_matrix.mean(axis=0),
        'importance_std':  imp_matrix.std(axis=0),
    })
    imp_df.to_csv(os.path.join(RESULTS_DIR, 'decile_clf_importance.csv'), index=False)

    # Evolution matrices
    evo_mean = imp_df.pivot(index='base_feature', columns='decile',
                             values='importance_mean').fillna(0)
    evo_std  = imp_df.pivot(index='base_feature', columns='decile',
                             values='importance_std').fillna(0)

    mean_rank = evo_mean.mean(axis=1).sort_values(ascending=False)
    var_rank  = evo_mean.std(axis=1).sort_values(ascending=False)

    def _short(feat):
        return (feat.replace('dep_dist_', '').replace('upos_dist_', '')
                    .replace('verbs_', '').replace('aux_', ''))

    def _plot_evo(selected, title, out_path):
        fig, ax = plt.subplots(figsize=(11, 5))
        for feat in selected:
            cat   = get_category(feat)
            color = CAT_COLORS.get(cat, '#9E9E9E')
            vals  = evo_mean.loc[feat].values.astype(float)
            stds  = evo_std.loc[feat].values.astype(float)
            ax.plot(range(N_DECILES_SENT), vals, marker='o', color=color,
                    linewidth=1.6, markersize=4, label=f'{_short(feat)}  [{cat}]')
            ax.fill_between(range(N_DECILES_SENT),
                            vals - stds, vals + stds, alpha=0.12, color=color)
        ax.set_xticks(range(N_DECILES_SENT))
        ax.set_xticklabels([f'D{d}' for d in range(N_DECILES_SENT)], fontsize=9)
        ax.set_xlabel('Decile (position in reasoning trace)')
        ax.set_ylabel('Permutation importance (mean ΔAUC)')
        ax.axhline(0, color='gray', linewidth=0.7, linestyle=':')
        ax.set_title(f'{title}\nAll datasets pooled  |  '
                     f'shading = ±1 SD over {_N_REPEATS_IMP_09}×{N_FOLDS_AUC} folds')
        ax.legend(fontsize=7.5, loc='upper left', bbox_to_anchor=(1.01, 1),
                  borderaxespad=0)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()

    _plot_evo(mean_rank.head(_TOP_K_09).index.tolist(),
              f'Top-{_TOP_K_09} features by mean importance across deciles',
              os.path.join(RESULTS_DIR, 'decile_clf_evolution_top_mean.png'))
    _plot_evo(var_rank.head(_TOP_K_09).index.tolist(),
              f'Top-{_TOP_K_09} features by importance variance across deciles',
              os.path.join(RESULTS_DIR, 'decile_clf_evolution_top_var.png'))

    print(f'  Saved: decile_clf_summary.csv, decile_clf_importance.csv, '
          f'decile_clf_evolution_top_mean.png, decile_clf_evolution_top_var.png\n')


# ===========================================================================
# Main
# ===========================================================================

if __name__ == '__main__':
    # A. Load full-trace data (per-dataset z-scored)
    pooled_full, feat_cols_full = load_full_pooled()

    # B. Analysis 01: per-feature Mann-Whitney + Cohen's d
    stats_df = run_analysis_01(pooled_full, feat_cols_full)

    # C. Analysis 02: centroid permutation test
    run_analysis_02(pooled_full, feat_cols_full)

    # D/E only apply to raw sentence-level features, not trajectory summaries
    if SUFFIX == 'full':
        # D. Analysis 03: sentence-level drift
        run_analysis_03(stats_df)
        # E. Analysis 09: decile-concatenated classifier
        run_analysis_09()

    print('=' * 60)
    print(f'All done. Results saved to {RESULTS_DIR}')
    print('=' * 60)
