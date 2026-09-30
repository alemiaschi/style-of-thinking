"""
notebooks/analysis_sentence_edge_significance.py

Sentence-level analogue of the decile U-shape (decile_significance_B.png), but at
ABSOLUTE sentence positions from each edge instead of relative deciles.

For sentence position p from the START (1=first ... K) and q from the END
(1=last ... K), we test every ProfilingUD feature (Mann-Whitney U, correct vs
incorrect, at that exact sentence position across traces), BH-FDR correct across
features, and report the % of features significant at that position. This shows
whether the discriminative signal really concentrates in the literal first/last
few sentences (the sharp edges), at true sentence granularity.

Methodology matches analysis_03_sentence_drift.py: all numeric ProfilingUD
sentence features (length included), features_to_remove dropped, low-variance
dropped; MWU two-sided (>=3 per group) -> BH-FDR (alpha 0.05) across features.
Per dataset (like the decile figure). Only traces with >= 2*K sentences are used,
so the first-K and last-K windows never overlap.

Outputs -> results/qwen3-8b/aggregate/  (alongside decile_significance*)
  sentence_edge_significance.csv   dataset x position -> pct_significant, n_feat
  sentence_edge_significance.png/pdf

Usage
-----
  python code/analysis/analysis_sentence_edge_significance.py --k 10
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='qwen3-8b')
    p.add_argument('--datasets', nargs='+',
                   default=['gpqa_main', 'musr_murder_mysteries',
                            'strategyqa_train', 'bbh_selected'])
    p.add_argument('--k', type=int, default=10, help='sentences from each edge')
    p.add_argument('--metric', default='pct_sig', choices=['pct_sig','abs_d'],
                   help='pct_sig = %% FDR-significant; abs_d = mean |Cohen d|')
    return p.parse_args()

args = _parse_args()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODEL, K = args.model, args.k
OUT = os.path.join(ROOT, 'results', MODEL, 'aggregate')
os.makedirs(OUT, exist_ok=True)

METADATA = {'id', 'is_correct', 'correct_answer', 'predicted_answer', 'sent_index',
            'thinking_budget', 'thinking_tokens', 'answer_entropy', 'answer_logprob',
            'answer_entropy_ok', 'model', 'thinking_token_entropies'}
DL = {'gpqa_main': 'GPQA', 'musr_murder_mysteries': 'MuSR',
      'strategyqa_train': 'StrategyQA', 'bbh_selected': 'BBH'}
COLORS = {'GPQA': '#1976D2', 'MuSR': '#E64A19', 'StrategyQA': '#388E3C', 'BBH': '#7B1FA2'}

def clean_col(name):
    parts = name.split('_')
    for i in range(1, len(parts)):
        pre, rest = '_'.join(parts[:i]), '_'.join(parts[i:])
        if rest.startswith(pre + '_') or rest == pre:
            return rest
    return name

def load_remove():
    p = os.path.join(ROOT, 'features_to_remove.tsv')
    return {ln.strip() for ln in open(p)} if os.path.isfile(p) else set()

REMOVE = load_remove()

def _load(stem):
    pq, cv = stem + '.parquet', stem + '.csv'
    return pd.read_parquet(pq) if os.path.isfile(pq) else pd.read_csv(cv)

def pct_sig_at(sub, feats):
    """% of features FDR-significant (correct vs incorrect) in a slice of sentences."""
    lbl = sub['is_correct'].astype(bool).values
    pvals = []
    for f in feats:
        a = sub.loc[lbl, f].dropna().values
        c = sub.loc[~lbl, f].dropna().values
        if len(a) < 3 or len(c) < 3:
            continue
        try:
            _, p = mannwhitneyu(a, c, alternative='two-sided')
            pvals.append(p)
        except ValueError:
            continue
    if not pvals:
        return np.nan, 0
    rej, _, _, _ = multipletests(pvals, alpha=0.05, method='fdr_bh')
    return 100.0 * rej.mean(), len(pvals)


def cohens_d(a, c):
    na, nc = len(a), len(c)
    if na < 2 or nc < 2:
        return np.nan
    sp = np.sqrt(((na-1)*a.std(ddof=1)**2 + (nc-1)*c.std(ddof=1)**2)/(na+nc-2))
    return (a.mean()-c.mean())/sp if sp > 1e-10 else np.nan

def mean_absd_at(sub, feats):
    lbl = sub['is_correct'].astype(bool).values
    ds = []
    for f in feats:
        a = sub.loc[lbl, f].dropna().values
        c = sub.loc[~lbl, f].dropna().values
        if len(a) < 3 or len(c) < 3:
            continue
        d = cohens_d(a, c)
        if not np.isnan(d):
            ds.append(abs(d))
    return (np.mean(ds) if ds else np.nan), len(ds)

METRIC = args.metric
rows = []
for ds in args.datasets:
    df = _load(os.path.join(ROOT, 'data', 'profiled', MODEL, f'{ds}_sentences'))
    df['id'] = df['id'].astype(str)
    raw = [c for c in df.columns if c not in METADATA and pd.api.types.is_numeric_dtype(df[c])]
    rmap = {c: clean_col(c) for c in raw}
    df = df.rename(columns=rmap)
    feats = [f for f in (rmap[c] for c in raw)
             if f not in REMOVE and df[f].var() > 1e-6]

    n = df.groupby('id')['sent_index'].transform('max') + 1
    df['from_start'] = df['sent_index'] + 1          # 1 = first
    df['from_end']   = n - df['sent_index']          # 1 = last
    long = df[n >= 2 * K]                             # non-overlapping windows
    n_traces = long['id'].nunique()

    for p in range(1, K + 1):
        fn = pct_sig_at if METRIC=='pct_sig' else mean_absd_at
        pct, nf = fn(long[long['from_start'] == p], feats)
        rows.append({'dataset': DL[ds], 'edge': 'start', 'pos': p,
                     'pct_sig': pct, 'n_feat': nf, 'n_traces': n_traces})
    for q in range(1, K + 1):
        pct, nf = fn(long[long['from_end'] == q], feats)
        rows.append({'dataset': DL[ds], 'edge': 'end', 'pos': q,
                     'pct_sig': pct, 'n_feat': nf, 'n_traces': n_traces})
    print(f'{DL[ds]:11s}: {len(feats)} features, {n_traces} traces (>= {2*K} sentences)')

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, ('sentence_edge_significance.csv' if METRIC=='pct_sig' else 'sentence_edge_cohend.csv')), index=False)

# ---------------------------------------------------------------------------
# Plot: x = S1..SK  (gap)  EK..E1   (E1 = last sentence)
# ---------------------------------------------------------------------------
x_start = np.arange(1, K + 1)
x_end   = np.arange(K + 2, 2 * K + 2)            # leave a gap column at K+1
fig, ax = plt.subplots(figsize=(11, 5))
for ds in args.datasets:
    lbl = DL[ds]
    sub = res[res.dataset == lbl]
    ys = sub[sub.edge == 'start'].sort_values('pos')['pct_sig'].values
    ye = sub[sub.edge == 'end'].sort_values('pos', ascending=False)['pct_sig'].values  # EK..E1
    ax.plot(x_start, ys, '-o', color=COLORS[lbl], ms=4, lw=1.6, label=lbl)
    ax.plot(x_end,   ye, '-o', color=COLORS[lbl], ms=4, lw=1.6)
ax.axvspan(K + 0.5, K + 1.5, color='#f0f0f0')       # visual break = skipped middle
ax.text(K + 1, ax.get_ylim()[1] * 0.5, '…middle…', ha='center', va='center',
        fontsize=8, color='#999', rotation=90)
labels = [f'S{p}' for p in range(1, K + 1)] + [f'E{q}' for q in range(K, 0, -1)]
ax.set_xticks(list(x_start) + list(x_end))
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_xlabel(f'sentence position: S1..S{K} from start   |   E{K}..E1 from end (E1 = last)')
ax.set_ylabel('% FDR-significant features' if METRIC=='pct_sig' else 'mean |Cohen d|')
ax.set_title(f'Discriminative features by absolute sentence position — {MODEL}\n'
             f'(correct vs incorrect, MWU + BH-FDR, per dataset)')
ax.legend(fontsize=9, ncol=4)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
for ext in ('png', 'pdf'):
    plt.savefig(os.path.join(OUT, (f'sentence_edge_significance.{ext}' if METRIC=='pct_sig' else f'sentence_edge_cohend.{ext}')), dpi=200, bbox_inches='tight')
plt.close()
print(f'\nSaved -> {OUT}/sentence_edge_significance.png')
