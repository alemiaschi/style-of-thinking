"""
notebooks/analysis_ngram_correctness.py

Correct vs incorrect reasoning — LEXICAL (n-gram) version, using the SAME pipeline
as the ProfilingUD correct/incorrect experiments: per n-gram, Cohen's d + Mann-Whitney
U (BH-FDR), so the two are directly comparable in the paper.

- Variable: per-trace n-gram RELATIVE FREQUENCY (count / trace tokens), 1-2 grams.
- Cross-domain filter: keep only n-grams present (>= MIN_DF_DS) in >= 3 datasets
  (removes topic-specific terms), computed per model.
- Cohen's d sign: >0 = more frequent in CORRECT traces, <0 = in INCORRECT.
- Done OVERALL (all datasets pooled per model) and PER DATASET.

Outputs -> results/ngram_correctness/
  ngram_correctness_{model}_overall.csv       ngram, cohen_d, mw_p, fdr_q, sig
  ngram_correctness_{model}_perdataset.csv     ngram, dataset, cohen_d, mw_p, fdr_q, sig
  ngram_correctness_cohend_grid.{png,pdf}      5x4 (models x datasets): top n-grams by |d| (sig only)

Usage
-----
  OMP_NUM_THREADS=3 python code/analysis/analysis_ngram_correctness.py
"""
import json
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu
from sklearn.feature_extraction.text import CountVectorizer
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/ngram_correctness'
os.makedirs(OUT, exist_ok=True)
MODELS = [('qwen3-1.7b', 'Qwen3-1.7B'), ('qwen3-4b', 'Qwen3-4B'), ('qwen3-8b', 'Qwen3-8B'),
          ('olmo-3-7b-think', 'OLMo-3-7B'), ('glm-z1-9b-0414', 'GLM-Z1-9B')]
DS = ['gpqa_main', 'musr_murder_mysteries', 'strategyqa_train', 'bbh_selected']
DL = {'gpqa_main': 'GPQA', 'musr_murder_mysteries': 'MuSR',
      'strategyqa_train': 'StratQA', 'bbh_selected': 'BBH'}
MLBL = [lbl for _, lbl in MODELS]
DSHORT = [DL[d] for d in DS]
MIN_DF, MAX_DF, MIN_DF_DS, MIN_DATASETS = 20, 0.9, 5, 3
TOP_SIDE = 3   # per panel: top-k correct + top-k incorrect
import re
TOK = re.compile(r"[a-z']+")


def cohend_mw(X, y):
    """Cohen's d (correct-incorrect) + Mann-Whitney p (vectorized, chunked) + FDR q, per column."""
    c, i = y == 1, y == 0
    Xc, Xi = X[c], X[i]
    nc, ni = int(c.sum()), int(i.sum())
    mc = np.asarray(Xc.mean(0)).ravel(); mi = np.asarray(Xi.mean(0)).ravel()
    vc = (np.asarray(Xc.multiply(Xc).sum(0)).ravel() - nc * mc ** 2) / max(nc - 1, 1)
    vi = (np.asarray(Xi.multiply(Xi).sum(0)).ravel() - ni * mi ** 2) / max(ni - 1, 1)
    spool = np.sqrt(((nc - 1) * vc + (ni - 1) * vi) / max(nc + ni - 2, 1))
    d = np.where(spool > 1e-12, (mc - mi) / spool, 0.0)
    p = np.ones(X.shape[1])
    for s in range(0, X.shape[1], 3000):
        e = min(s + 3000, X.shape[1])
        Ac, Ai = Xc[:, s:e].toarray(), Xi[:, s:e].toarray()
        _, pv = mannwhitneyu(Ac, Ai, axis=0, alternative='two-sided')
        p[s:e] = np.nan_to_num(pv, nan=1.0)
    q = multipletests(p, alpha=0.05, method='fdr_bh')[1]
    return d, p, q


def load_model(slug):
    texts, dat, y = [], [], []
    for ds in DS:
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            r = json.loads(line); t = r.get('thinking_trace', '').strip()
            if t:
                texts.append(t); dat.append(DL[ds]); y.append(int(r['is_correct']))
    dat, y = np.array(dat), np.array(y)
    cv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2),
                         min_df=MIN_DF, max_df=MAX_DF)
    X = cv.fit_transform(texts); voc = np.array(cv.get_feature_names_out())
    Xb = (X > 0).astype(int)
    pres = sum((np.asarray(Xb[dat == d].sum(0)).ravel() >= MIN_DF_DS).astype(int) for d in DSHORT)
    keep = pres >= MIN_DATASETS
    ntok = np.array([len(TOK.findall(t.lower())) for t in texts], float)
    Xf = (sp.diags(1.0 / np.maximum(ntok, 1.0)) @ X[:, keep]).tocsr()
    return Xf, voc[keep], dat, y


grid = {}     # (model,dataset) -> DataFrame(ngram, cohen_d, sig)
for slug, lbl in MODELS:
    Xf, voc, dat, y = load_model(slug)
    print(f'{lbl}: {Xf.shape[0]} traces, {len(voc)} cross-domain n-grams', flush=True)
    # overall
    d, p, q = cohend_mw(Xf, y)
    pd.DataFrame({'ngram': voc, 'cohen_d': d, 'mw_p': p, 'fdr_q': q, 'sig': q < 0.05}
                 ).sort_values('cohen_d').to_csv(f'{OUT}/ngram_correctness_{slug}_overall.csv', index=False)
    # per dataset
    rows = []
    for ds in DSHORT:
        m = dat == ds
        if m.sum() < 10 or len(np.unique(y[m])) < 2:
            grid[(lbl, ds)] = pd.DataFrame(columns=['ngram', 'cohen_d', 'sig']); continue
        dd, pp, qq = cohend_mw(Xf[m], y[m])
        sub = pd.DataFrame({'ngram': voc, 'dataset': ds, 'cohen_d': dd, 'mw_p': pp, 'fdr_q': qq, 'sig': qq < 0.05})
        rows.append(sub); grid[(lbl, ds)] = sub[['ngram', 'cohen_d', 'sig']]
    pd.concat(rows).to_csv(f'{OUT}/ngram_correctness_{slug}_perdataset.csv', index=False)

# ---------------------------------------------------------------------------
# 5x4 grid figure: rows=models, cols=datasets; top-k correct/incorrect by Cohen's d (sig only)
# ---------------------------------------------------------------------------
# pre-select top n-grams per panel and get a shared x-limit from the data
panel_show = {}
for slug, lbl in MODELS:
    for ds in DSHORT:
        sigp = grid[(lbl, ds)].query('sig')
        pos = sigp[sigp.cohen_d > 0].nlargest(TOP_SIDE, 'cohen_d')
        neg = sigp[sigp.cohen_d < 0].nsmallest(TOP_SIDE, 'cohen_d')
        panel_show[(lbl, ds)] = pd.concat([pos, neg]).sort_values('cohen_d')
alld = pd.concat(panel_show.values()).cohen_d if panel_show else pd.Series([0.6])
xlim = float(np.abs(alld).max()) * 1.08 if len(alld) else 0.6

fig, axes = plt.subplots(len(MODELS), len(DSHORT), figsize=(len(DSHORT) * 2.6, len(MODELS) * 1.7))
for r, (slug, lbl) in enumerate(MODELS):
    for cix, ds in enumerate(DSHORT):
        ax = axes[r][cix]
        show = panel_show[(lbl, ds)]
        if len(show):
            yy = np.arange(len(show))
            ax.barh(yy, show.cohen_d, color=['#1565C0' if v > 0 else '#C62828' for v in show.cohen_d], height=0.7)
            for k, (_, rr) in enumerate(show.iterrows()):
                ax.text(0.02 if rr.cohen_d < 0 else -0.02, k, rr.ngram, va='center',
                        ha='left' if rr.cohen_d < 0 else 'right', fontsize=4.2, fontfamily='monospace')
            ax.set_xlim(-xlim, xlim); ax.set_ylim(-0.6, len(show) - 0.4)
        else:
            ax.text(0, 0.5, 'n.s.', ha='center', va='center', fontsize=6, color='#999'); ax.set_xlim(-xlim, xlim)
        ax.axvline(0, color='#333', lw=0.5)
        ax.set_yticks([]); ax.tick_params(labelsize=4.5, length=2)
        if r == 0: ax.set_title(ds, fontsize=7)
        if cix == 0: ax.set_ylabel(lbl, fontsize=6.5)
        if r < len(MODELS) - 1: ax.set_xticklabels([])
        for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
fig.text(0.5, 0.055, "Cohen's d  (<0 incorrect-associated · >0 correct-associated)", ha='center', fontsize=7)
fig.subplots_adjust(wspace=0.12, hspace=0.22, bottom=0.09)
for e in ('png', 'pdf'):
    fig.savefig(f'{OUT}/ngram_correctness_cohend_grid.{e}', dpi=250, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------------------
# Per-model: n-grams significant (FDR) in >= 3 datasets, consistent direction.
# One figure per model: n-grams as rows, 4 bars each (one per dataset), drawn
# only where significant. Bar length = Cohen's d.
# ---------------------------------------------------------------------------
DSCOL = {'GPQA': '#1565C0', 'MuSR': '#2E7D32', 'StratQA': '#C62828', 'BBH': '#F57C00'}
TOP_DIR = 8   # cap: top-N per direction (correct / incorrect) shown per model
disp = {}     # lbl -> (order, D, S)
for slug, lbl in MODELS:
    D = pd.DataFrame({ds: grid[(lbl, ds)].set_index('ngram')['cohen_d'] for ds in DSHORT})
    S = pd.DataFrame({ds: grid[(lbl, ds)].set_index('ngram')['sig'] for ds in DSHORT}).fillna(False)
    cand = D.index[S.sum(axis=1) >= MIN_DATASETS]
    keep, meand = [], {}
    for ng in cand:
        vals = [D.loc[ng, ds] for ds in DSHORT if S.loc[ng, ds]]
        if all(v > 0 for v in vals) or all(v < 0 for v in vals):     # consistent direction
            keep.append(ng); meand[ng] = float(np.mean(vals))
    # full CSV for later table
    full = sorted(keep, key=lambda n: meand[n], reverse=True)
    tab = D.loc[full].copy()
    for ds in DSHORT:
        tab[f'sig_{ds}'] = S.loc[full, ds].values
    tab['n_sig'] = [int(S.loc[ng].sum()) for ng in full]
    tab['mean_d'] = [meand[ng] for ng in full]
    tab.to_csv(f'{OUT}/ngram_correctness_{slug}_shared3.csv')
    # capped display set: top-N each direction
    pos = sorted([n for n in keep if meand[n] > 0], key=lambda n: meand[n], reverse=True)[:TOP_DIR]
    neg = sorted([n for n in keep if meand[n] < 0], key=lambda n: meand[n])[:TOP_DIR]
    order = sorted(pos + neg, key=lambda n: meand[n], reverse=True)
    disp[lbl] = (order, D, S)
    print(f'  {lbl}: {len(keep)} sig in >={MIN_DATASETS} ds ({len(pos)}+/{len(neg)}-); showing {len(order)}', flush=True)

MODELS4 = [(s, l) for s, l in MODELS if s != 'qwen3-1.7b']   # drop the small model
xlim = max(abs(disp[l][1].loc[ng, ds]) for _, l in MODELS4 for ng in disp[l][0]
           for ds in DSHORT if disp[l][2].loc[ng, ds]) * 1.08

fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.2))
off = np.linspace(-0.28, 0.28, len(DSHORT))
for k, (slug, lbl) in enumerate(MODELS4):
    ax = axes[k // 2][k % 2]; order, D, S = disp[lbl]
    for i, ng in enumerate(order):
        for j, ds in enumerate(DSHORT):
            if S.loc[ng, ds]:
                ax.barh(i + off[j], D.loc[ng, ds], height=0.16, color=DSCOL[ds])
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=6.0, fontfamily='monospace')
    ax.invert_yaxis(); ax.axvline(0, color='#333', lw=0.5); ax.set_xlim(-xlim, xlim)
    ax.set_title(lbl, fontsize=8.5); ax.tick_params(labelsize=6.5, length=2)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    if k // 2 == 1:
        ax.set_xlabel("Cohen's d  (<0 incorrect · >0 correct)", fontsize=7.5)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=DSCOL[ds]) for ds in DSHORT], DSHORT,
           ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.03), fontsize=8)
fig.subplots_adjust(wspace=0.5, hspace=0.18)
for e in ('png', 'pdf'):
    fig.savefig(f'{OUT}/ngram_correctness_shared3_allmodels.{e}', dpi=250, bbox_inches='tight')
plt.close()
print(f'\nAll outputs -> {OUT}/')
