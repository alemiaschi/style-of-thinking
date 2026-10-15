"""
notebooks/analysis_ngram_significance_heatmap_common.py

Valid, comparable version of the n-gram significance heatmap: % of n-grams whose
per-trace frequency differs significantly (Mann-Whitney U, BH-FDR) between successful
and unsuccessful traces, per (model, dataset). Uses a SINGLE FIXED common vocabulary
(n-grams present in >= MIN_DF_FRAC of ALL traces), so the denominator is identical for
every model and dataset -> percentages are directly comparable (unlike the per-model
full-vocab version).

Output -> results/ngram_correctness/
  ngram_significance_heatmap_common10.{png,pdf}
  ngram_significance_heatmap_common10.csv

Usage
-----
  OMP_NUM_THREADS=3 python code/analysis/analysis_ngram_significance_heatmap_common.py
"""
import json, os, re, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import mannwhitneyu
from sklearn.feature_extraction.text import CountVectorizer
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'{ROOT}/results/ngram_correctness'
# model list extended to the seven-model setting
MODELS = [('qwen3-1.7b','Qwen3-1.7B'),('qwen3-4b','Qwen3-4B'),('qwen3-8b','Qwen3-8B'),
          ('qwen3-14b','Qwen3-14B'),('qwen3-32b','Qwen3-32B'),
          ('olmo-3-7b-think','OLMo-3-7B'),('glm-z1-9b-0414','GLM-Z1-9B')]
DATASETS = [('gpqa_main', 'GPQA'), ('musr_murder_mysteries', 'MuSR'),
            ('strategyqa_train', 'Strat.QA'), ('bbh_selected', 'BBH')]
MLBL = [l for _, l in MODELS]; DSHORT = [d for _, d in DATASETS]
MIN_DF_FRAC = 0.10
TOK = re.compile(r"[a-z']+")

all_texts, store = [], {}
for slug, lbl in MODELS:
    for ds, dn in DATASETS:
        texts, y, ntok = [], [], []
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            r = json.loads(line); t = r.get('thinking_trace', '').strip()
            if t:
                texts.append(t); y.append(int(r['is_correct'])); ntok.append(len(TOK.findall(t.lower())))
        all_texts.extend(texts); store[(lbl, dn)] = (texts, np.array(y), np.array(ntok, float))
cv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2), min_df=MIN_DF_FRAC).fit(all_texts)
VOC = list(cv.get_feature_names_out())
CVv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2), vocabulary=VOC)
print(f'common vocab (>= {MIN_DF_FRAC:.0%}): {len(VOC)} n-grams', flush=True)

M = np.full((len(MLBL), len(DSHORT)), np.nan)
for i, lbl in enumerate(MLBL):
    for j, dn in enumerate(DSHORT):
        texts, y, ntok = store[(lbl, dn)]
        if len(y) < 20 or y.sum() < 5 or (1 - y).sum() < 5:
            continue
        Xf = (sp.diags(1.0 / np.maximum(ntok, 1.0)) @ CVv.transform(texts)).tocsr()
        _, p = mannwhitneyu(Xf[y == 1].toarray(), Xf[y == 0].toarray(), axis=0, alternative='two-sided')
        q = multipletests(np.nan_to_num(p, nan=1.0), alpha=0.05, method='fdr_bh')[1]
        M[i, j] = 100.0 * (q < 0.05).mean()

COLS = DSHORT + ['Mean']
mat = np.column_stack([M, np.nanmean(M, axis=1)])
pd.DataFrame(mat, index=MLBL, columns=COLS).round(2).to_csv(f'{OUT}/ngram_significance_heatmap_common10.csv')

vmax = np.nanmax(mat); cmap = plt.cm.YlOrRd.copy(); cmap.set_bad('#eeeeee')
fig, ax = plt.subplots(figsize=(len(COLS) * 1.15, len(MLBL) * 0.5 + 1.0))
im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect='auto')
ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, fontsize=9)
ax.set_yticks(range(len(MLBL))); ax.set_yticklabels(MLBL, fontsize=9)
ax.set_title('% n-grams significant (Mann–Whitney U, FDR)\ncommon vocabulary ($\\geq$10% of all traces, ' + str(len(VOC)) + ' n-grams)', fontsize=9.5, pad=8)
for i in range(len(MLBL)):
    for j in range(len(COLS)):
        v = mat[i, j]
        ax.text(j, i, ('—' if np.isnan(v) else f'{v:.0f}%'), ha='center', va='center', fontsize=8.5,
                fontweight='bold', color=('#888' if np.isnan(v) else ('white' if v > 0.6 * vmax else 'black')))
fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
plt.tight_layout()
for e in ('png', 'pdf'):
    fig.savefig(f'{OUT}/ngram_significance_heatmap_common10.{e}', dpi=200, bbox_inches='tight')
plt.close()
print(f'Saved -> {OUT}/ngram_significance_heatmap_common10.{{png,pdf}} + .csv')
