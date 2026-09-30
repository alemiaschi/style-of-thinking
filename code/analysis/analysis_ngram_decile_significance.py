"""
notebooks/analysis_ngram_decile_significance.py

Lexical counterpart of decile_significance_B.png (ProfilingUD): per positional
DECILE of the reasoning trace, the % of n-grams whose per-trace frequency differs
significantly (Mann-Whitney U, BH-FDR) between successful and unsuccessful traces.

Percentages are made comparable across datasets by using a single FIXED common
vocabulary everywhere: n-grams present in >= MIN_DF_FRAC of ALL traces (pooled over
every model and dataset) -- standard, assumption-free. No correctness/domain filter,
so all 5 models are kept (one panel each, one line per dataset), mirroring
decile_significance_B. Two thresholds produced: 1% and 5%.

Decile = positional bin of SENTENCES (decile = floor(sent_index / n_sentences * 10)).
Only traces with >= 10 sentences kept.

Output -> results/ngram_correctness/
  ngram_decile_significance_B.{png,pdf}        (1% common vocab)
  ngram_decile_significance_B_5pct.{png,pdf}   (5% common vocab)
  ngram_decile_significance{,_5pct}.csv

Usage
-----
  OMP_NUM_THREADS=3 python code/analysis/analysis_ngram_decile_significance.py
"""
import json
import os
import re
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu
from sklearn.feature_extraction.text import CountVectorizer
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/ngram_correctness'
MODELS = [('qwen3-1.7b', 'Qwen3-1.7B'), ('qwen3-4b', 'Qwen3-4B'), ('qwen3-8b', 'Qwen3-8B'),
          ('olmo-3-7b-think', 'OLMo-3-7B'), ('glm-z1-9b-0414', 'GLM-Z1-9B')]
DATASETS = [('gpqa_main', 'GPQA'), ('musr_murder_mysteries', 'MuSR'),
            ('strategyqa_train', 'Strat.QA'), ('bbh_selected', 'BBH')]
DSCOL = {'GPQA': '#2471a3', 'MuSR': '#1a8a4a', 'Strat.QA': '#e67e22', 'BBH': '#c0392b'}
N_DEC = 10
TOK = re.compile(r"[a-z']+")
SENT = re.compile(r'(?<=[.!?])\s+|\n+')


def sentences(t):
    return [s.strip() for s in SENT.split(t) if s.strip()]


# ---- load once: pooled texts (for vocab) + per-(model,dataset) decile cache ----
all_texts, CACHE = [], {}
for slug, _ in MODELS:
    for ds, _ in DATASETS:
        texts, y = [], []
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            r = json.loads(line); t = r.get('thinking_trace', '').strip()
            if t:
                texts.append(t); y.append(int(r['is_correct']))
        all_texts.extend(texts)
        dec = {d: [] for d in range(N_DEC)}; yk = []
        for t, lab in zip(texts, y):
            s = sentences(t); n = len(s)
            if n < N_DEC:
                continue
            b = [''] * N_DEC
            for i, sent in enumerate(s):
                b[min(int(i / n * N_DEC), N_DEC - 1)] += ' ' + sent
            for d in range(N_DEC):
                dec[d].append(b[d])
            yk.append(lab)
        CACHE[(slug, ds)] = (dec, np.array(yk))


def run(frac, suffix):
    cv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2), min_df=frac)
    cv.fit(all_texts); VOC = list(cv.get_feature_names_out())
    CVv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2), vocabulary=VOC)
    print(f'[{frac:.0%}] common vocab: {len(VOC)} n-grams', flush=True)
    res, rows = {}, []
    for slug, lbl in MODELS:
        for ds, dname in DATASETS:
            dec, yk = CACHE[(slug, ds)]
            if len(yk) < 20 or yk.sum() < 5 or (1 - yk).sum() < 5:
                res[(lbl, dname)] = np.full(N_DEC, np.nan); continue
            pcts = []
            for d in range(N_DEC):
                X = CVv.transform(dec[d])
                ntok = np.array([len(TOK.findall(s.lower())) for s in dec[d]], float)
                Xf = (sp.diags(1.0 / np.maximum(ntok, 1.0)) @ X).tocsr()
                _, p = mannwhitneyu(Xf[yk == 1].toarray(), Xf[yk == 0].toarray(), axis=0, alternative='two-sided')
                rej = multipletests(np.nan_to_num(p, nan=1.0), alpha=0.05, method='fdr_bh')[0]
                pcts.append(100.0 * rej.sum() / len(VOC))
            res[(lbl, dname)] = np.array(pcts)
            for d in range(N_DEC):
                rows.append({'model': lbl, 'dataset': dname, 'decile': d + 1, 'pct_sig': res[(lbl, dname)][d]})
    pd.DataFrame(rows).to_csv(f'{OUT}/ngram_decile_significance{suffix}.csv', index=False)

    xs = np.arange(N_DEC)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(len(MODELS) * 1.9, 2.8), sharex=True, sharey=True,
                             gridspec_kw={'wspace': 0.12})
    for ax, (slug, lbl) in zip(axes, MODELS):
        curves = []
        for dname in [d for _, d in DATASETS]:
            c = res[(lbl, dname)]
            ax.plot(xs, c, color=DSCOL[dname], lw=1.5, marker='o', ms=3.5, markeredgewidth=0)
            curves.append(c)
        ax.plot(xs, np.nanmean(curves, axis=0), color='#555', ls='--', lw=1.7, zorder=6)   # mean over datasets
        ax.set_title(lbl, fontsize=8.5, pad=4)
        ax.set_xticks(xs); ax.set_xticklabels([f'D{i+1}' for i in range(N_DEC)], fontsize=7, rotation=90)
        ax.tick_params(labelsize=7.5, length=2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('% FDR-significant n-grams', fontsize=8)
    handles = [mlines.Line2D([], [], color=DSCOL[d], lw=1.5, marker='o', ms=3.5, label=d) for _, d in DATASETS]
    handles.append(mlines.Line2D([], [], color='#555', ls='--', lw=1.7, label='mean'))
    fig.legend(handles=handles, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.14),
               fontsize=7.5, frameon=True, framealpha=1.0, edgecolor='#cccccc', borderpad=0.5)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/ngram_decile_significance_B{suffix}.{e}', dpi=300, bbox_inches='tight')
    plt.close()


for _frac in (0.01, 0.05, 0.10, 0.15, 0.20):
    run(_frac, f'_{int(_frac*100):02d}pct')
print(f'\nSaved -> {OUT}/ngram_decile_significance_B_{{01,05,10,15,20}}pct.{{png,pdf}} + .csv')
