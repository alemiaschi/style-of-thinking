"""
notebooks/analysis_fig3_decile_combined.py

Figure 3: percentage of significant Profiling-UD features and n-grams at each decile
of the reasoning trace, per model and benchmark.

The original generator of `decile_significance_combined` was lost; this is a fresh,
self-contained implementation, validated against the two surviving artefacts:
  results/ngram_correctness/ngram_decile_significance_10pct.csv  (per model/dataset)
  results/tables/decile_mean_significance.csv                    (paper Table 7)

Method (paper §3.3 and §4.2.2)
  Each trace is split into 10 equal-width bins over its sentence sequence. Within a
  bin every feature (or n-gram frequency) is averaged, giving one value per trace.
  Correct and incorrect traces are then compared per decile with a Mann-Whitney U
  test, BH-FDR corrected within each (model, dataset, decile, view). The plotted
  quantity is the percentage of features / n-grams that come out significant.

  UD-P  needs data/profiled/{model}/{ds}_sentences.parquet
  Lex-P needs only data/traces/{model}/{ds}.jsonl (sentences are split here)

Models without sentence-level profiles are skipped in the UD-P panel and reported.

Usage
  python code/analysis/analysis_fig3_decile_combined.py --models <slugs...> \
      --out results/fig3_decile --width 3.07          # ACL single column
"""
import argparse, json, os, re, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu, false_discovery_control
from sklearn.feature_extraction.text import CountVectorizer
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LABELS = {'qwen3-1.7b':'Qwen3-1.7B','qwen3-4b':'Qwen3-4B','qwen3-8b':'Qwen3-8B',
          'qwen3-14b':'Qwen3-14B','qwen3-32b':'Qwen3-32B',
          'olmo-3-7b-think':'OLMo-3-7B','glm-z1-9b-0414':'GLM-Z1-9B'}
ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', default=['qwen3-1.7b','qwen3-4b','qwen3-8b',
                'olmo-3-7b-think','glm-z1-9b-0414'])
ap.add_argument('--out', default='results/fig3_decile')
ap.add_argument('--width', type=float, default=3.07, help='final width (in): ACL column 3.07, textwidth 6.3')
ap.add_argument('--min-df-frac', type=float, default=0.10, help='n-gram vocabulary threshold')
ap.add_argument('--views', nargs='+', default=['ud','lex'], choices=['ud','lex'],
                help='which panels to compute (UD-P needs the sentence parquets)')
ap.add_argument('--layout', default='grid', choices=['grid','mean'],
                help="grid = one panel per model (paper layout); mean = all models in one panel per view")
A = ap.parse_args()
MODELS = [(s, LABELS.get(s, s)) for s in A.models]
OUT = A.out if os.path.isabs(A.out) else f'{ROOT}/{A.out}'; os.makedirs(OUT, exist_ok=True)
DS = ['gpqa_main','musr_murder_mysteries','strategyqa_train','bbh_selected']
DL = {'gpqa_main':'GPQA','musr_murder_mysteries':'MuSR','strategyqa_train':'StratQA','bbh_selected':'BBH'}
META = {'id','is_correct','correct_answer','predicted_answer','thinking_budget','thinking_tokens',
        'answer_entropy','answer_logprob','answer_entropy_ok','model','thinking_token_entropies',
        'sent_index','n_sentences'}
REMOVE = {l.strip() for l in open(f'{ROOT}/features_to_remove.tsv') if l.strip()}
NDEC = 10
SENT = re.compile(r'(?<=[.!?])\s+')

def clean(n):
    p = n.split('_')
    for i in range(1, len(p)):
        pre, rest = '_'.join(p[:i]), '_'.join(p[i:])
        if rest.startswith(pre+'_') or rest == pre: return rest
    return n
def tonum(s): return pd.to_numeric(s.map({True:1,False:0,'True':1,'False':0,1:1,0:0}), errors='coerce')

def pct_sig(A_, B_):
    """% of columns whose correct/incorrect difference survives BH-FDR."""
    if len(A_) < 5 or len(B_) < 5 or A_.shape[1] == 0: return np.nan
    p = []
    for j in range(A_.shape[1]):
        a, b = A_[:, j], B_[:, j]
        if np.allclose(a.var(), 0) and np.allclose(b.var(), 0): p.append(1.0); continue
        try: p.append(mannwhitneyu(a, b).pvalue)
        except ValueError: p.append(1.0)
    p = np.nan_to_num(np.array(p), nan=1.0)
    return 100.0 * float((false_discovery_control(p) < 0.05).mean())

# ---------------- UD-P panel ----------------
rows_ud, skipped = [], []
for slug, lbl in (MODELS if 'ud' in A.views else []):
    if not all(os.path.isfile(f'{ROOT}/data/profiled/{slug}/{ds}_sentences.parquet') for ds in DS):
        skipped.append(lbl); continue
    for ds in DS:
        # Read only the columns we need. The parquets carry thinking_token_entropies,
        # a per-row list that accounts for almost all of their size (a 14 GB file is
        # ~110 MB of actual feature data), so selecting columns is what makes this
        # tractable rather than an out-of-memory read.
        pqf = f'{ROOT}/data/profiled/{slug}/{ds}_sentences.parquet'
        allcols = pq.ParquetFile(pqf).schema_arrow.names  # arrow schema: top-level columns only
        # (ParquetFile.schema is the flat parquet schema and exposes nested leaves
        #  such as 'element' from list columns, which are not selectable)
        want = [c for c in allcols if c not in ('thinking_token_entropies', 'model',
                                                'correct_answer', 'predicted_answer')]
        s = pd.read_parquet(pqf, columns=want).rename(columns=clean)
        s = s.loc[:, ~s.columns.duplicated()]
        feats = [c for c in s.columns if c not in META and c not in REMOVE
                 and pd.api.types.is_numeric_dtype(s[c]) and s[c].var() > 1e-6]
        cnt = s.groupby('id').sent_index.transform('max') + 1
        s['_d'] = np.minimum((NDEC * s.sent_index / cnt.clip(lower=1)).astype(int), NDEC-1)
        B = s.groupby(['id','_d'])[feats].mean().reset_index()
        B['y'] = B.id.map(tonum(s.groupby('id').is_correct.first()))
        B = B.dropna(subset=['y'])
        for d in range(NDEC):
            g = B[B._d == d]
            rows_ud.append(dict(view='UD-P', model=lbl, dataset=DL[ds], decile=d+1,
                                pct_sig=pct_sig(g[g.y==1][feats].values, g[g.y==0][feats].values)))
    print(f'  UD-P done: {lbl}', flush=True)
if skipped:
    print(f'  !! UD-P skipped (no sentence-level profiles): {", ".join(skipped)}')

# ---------------- Lex-P panel ----------------
texts, meta = [], []
for slug, lbl in (MODELS if 'lex' in A.views else []):
    for ds in DS:
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            r = json.loads(line); t = (r.get('thinking_trace') or '').strip()
            if t: texts.append(t); meta.append((lbl, DL[ds], int(bool(r.get('is_correct')))))
if not texts:
    rows_lx = []
cv = None if not texts else CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1,2),
                     min_df=max(1, int(A.min_df_frac*len(texts))), binary=True)
if cv is None:
    VOC = []
else:
    cv.fit(texts)
    VOC = list(cv.get_feature_names_out())
if cv is not None: print(f'  Lex-P vocabulary (>= {A.min_df_frac:.0%} of {len(texts)} traces): {len(VOC)} n-grams')
cnt_v = None if cv is None else CountVectorizer(vocabulary=VOC, token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1,2))
rows_lx = []
for lbl_m in ([l for _, l in MODELS] if cv is not None else []):
    for dsl in [DL[d] for d in DS]:
        idx = [i for i,(m,dd,_) in enumerate(meta) if m == lbl_m and dd == dsl]
        if not idx: continue
        y = np.array([meta[i][2] for i in idx])
        per_dec = [[] for _ in range(NDEC)]
        for i in idx:
            ss = [x for x in SENT.split(texts[i]) if x.strip()]
            if not ss: ss = [texts[i]]
            b = np.minimum((NDEC*np.arange(len(ss))/len(ss)).astype(int), NDEC-1)
            for d in range(NDEC):
                chunk = ' '.join(s_ for s_, bb in zip(ss, b) if bb == d)
                per_dec[d].append(chunk)
        for d in range(NDEC):
            X = cnt_v.transform(per_dec[d]).toarray().astype(float)
            n = np.maximum(X.sum(1, keepdims=True), 1.0)
            X = X / n
            rows_lx.append(dict(view='Lex-P', model=lbl_m, dataset=dsl, decile=d+1,
                                pct_sig=pct_sig(X[y==1], X[y==0])))
    print(f'  Lex-P done: {lbl_m}', flush=True)

T = pd.DataFrame(rows_ud + rows_lx)
T.to_csv(f'{OUT}/decile_significance.csv', index=False)
mean_tbl = T.groupby(['view','decile']).pct_sig.mean().unstack(0).round(2)
mean_tbl.to_csv(f'{OUT}/decile_mean_significance.csv')
print('\n  mean over models and benchmarks (paper Table 7):')
print(mean_tbl.to_string())

# ---------------- figure ----------------
VIEWS = [v for v in ['UD-P', 'Lex-P'] if v in set(T.view)]
DCOL = {'GPQA': '#C62828', 'MuSR': '#1565C0', 'StratQA': '#2E7D32', 'BBH': '#F57C00'}
DORD = ['GPQA', 'MuSR', 'StratQA', 'BBH']

def style(ax, ylab, xlab, fs):
    ax.set_xticks([1, 3, 5, 7, 9]); ax.tick_params(labelsize=fs - 0.6, length=1.5, pad=1)
    ax.grid(alpha=.18, lw=.3)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_linewidth(.4)
    if ylab: ax.set_ylabel(ylab, fontsize=fs)
    if xlab: ax.set_xlabel(xlab, fontsize=fs)

def save(fig, tag, width):
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w0, h0 = fig.get_size_inches()
    fig.set_size_inches(w0 * width / bb.width, h0 * width / bb.width)
    for e in ('pdf', 'png'):
        fig.savefig(f'{OUT}/fig3_{tag}.{e}', dpi=400, bbox_inches='tight', pad_inches=.015)
    fig.canvas.draw()
    f2 = fig.get_tightbbox(fig.canvas.get_renderer())
    plt.close(); print(f'  fig3_{tag}: {f2.width:.2f} x {f2.height:.2f} in')

MLB = [l for _, l in MODELS]
# (a) aggregated over models: one panel per view, one line per benchmark + mean
fig, axes = plt.subplots(len(VIEWS), 1, figsize=(A.width, 1.05 * len(VIEWS) + .35), sharex=True)
axes = np.atleast_1d(axes)
for ax, v in zip(axes, VIEWS):
    sub = T[T.view == v]
    for d in [x for x in DORD if x in set(sub.dataset)]:
        g = sub[sub.dataset == d].groupby('decile').pct_sig.mean()
        ax.plot(g.index, g.values, color=DCOL[d], lw=.9, marker='o', ms=1.8, label=d)
    g = sub.groupby('decile').pct_sig.mean()
    ax.plot(g.index, g.values, color='#555', lw=.9, ls='--', label='Mean')
    style(ax, f'% sig. {v}', 'Decile' if v == VIEWS[-1] else None, 5.6)
axes[0].legend(fontsize=4.4, ncol=5, frameon=False, loc='lower center',
               bbox_to_anchor=(.5, 1.0), columnspacing=.9, handlelength=1.2, handletextpad=.4)
save(fig, 'a_aggregated', A.width)

# (b) one panel per benchmark, one line per model
DS_P = [d for d in DORD if d in set(T.dataset)]
fig, axes = plt.subplots(len(VIEWS) * 2, 2, figsize=(A.width, 1.0 * len(VIEWS) * 2 + .4),
                         sharex=True, sharey='row')
cm = plt.cm.viridis(np.linspace(0, .9, len(MLB)))
for vi, v in enumerate(VIEWS):
    for di, d in enumerate(DS_P):
        ax = axes[vi * 2 + di // 2][di % 2]
        for mi, m in enumerate(MLB):
            g = T[(T.view == v) & (T.dataset == d) & (T.model == m)].groupby('decile').pct_sig.mean()
            if len(g): ax.plot(g.index, g.values, color=cm[mi], lw=.7, label=m if (vi == 0 and di == 0) else None)
        ax.set_title(f'{d} · {v}', fontsize=5.0, pad=1.5)
        style(ax, '% sig.' if di % 2 == 0 else None,
              'Decile' if vi == len(VIEWS) - 1 and di >= 2 else None, 4.8)
fig.legend(fontsize=4.2, ncol=4, frameon=False, loc='lower center', bbox_to_anchor=(.5, -.055))
fig.subplots_adjust(hspace=.55, wspace=.18)
save(fig, 'b_per_benchmark', A.width)

# (c) paper layout: one panel per model, for a two-column figure*
fig, axes = plt.subplots(len(VIEWS), len(MLB), figsize=(6.3, 1.25 * len(VIEWS) + .4),
                         sharex=True, sharey='row', squeeze=False)
for vi, v in enumerate(VIEWS):
    for mi, m in enumerate(MLB):
        ax = axes[vi][mi]; sub = T[(T.view == v) & (T.model == m)]
        for d in [x for x in DORD if x in set(sub.dataset)]:
            g = sub[sub.dataset == d].groupby('decile').pct_sig.mean()
            ax.plot(g.index, g.values, color=DCOL[d], lw=.7, label=d if (vi == 0 and mi == 0) else None)
        if len(sub):
            g = sub.groupby('decile').pct_sig.mean()
            ax.plot(g.index, g.values, color='#555', lw=.7, ls='--',
                    label='Mean' if (vi == 0 and mi == 0) else None)
        if vi == 0: ax.set_title(m, fontsize=5.0, pad=2)
        style(ax, f'% sig. {v}' if mi == 0 else None,
              'Decile' if vi == len(VIEWS) - 1 else None, 4.8)
fig.legend(fontsize=4.4, ncol=5, frameon=False, loc='lower center', bbox_to_anchor=(.5, -.06))
fig.subplots_adjust(wspace=.18, hspace=.35)
save(fig, 'c_per_model_2col', 6.3)
# (d) COMPACT: one panel per view; one line per benchmark (mean over models) with a
#     min-max band showing the spread across models. Nothing the text claims is lost:
#     per-decile shape, per-benchmark contrast, and cross-model consistency (the band).
fig, axes = plt.subplots(len(VIEWS), 1, figsize=(A.width, 1.25 * len(VIEWS) + .35), sharex=True)
axes = np.atleast_1d(axes)
for ax, v in zip(axes, VIEWS):
    sub = T[T.view == v]
    for d in [x for x in DORD if x in set(sub.dataset)]:
        g = sub[sub.dataset == d].groupby('decile').pct_sig
        lo, hi, mu = g.min(), g.max(), g.mean()
        ax.fill_between(mu.index, lo.values, hi.values, color=DCOL[d], alpha=.13, lw=0)
        ax.plot(mu.index, mu.values, color=DCOL[d], lw=1.1, marker='o', ms=2.0, label=d)
    g = sub.groupby('decile').pct_sig.mean()
    ax.plot(g.index, g.values, color='#444', lw=1.0, ls='--', label='Mean')
    style(ax, f'% sig. {v}', 'Decile' if v == VIEWS[-1] else None, 6.2)
axes[0].legend(fontsize=5.0, ncol=5, frameon=False, loc='lower center',
               bbox_to_anchor=(.5, 1.0), columnspacing=1.0, handlelength=1.3, handletextpad=.4)
save(fig, 'd_band_compact', A.width)

# (e) HEATMAP: every (model, benchmark, decile) value is still shown, just re-encoded
#     as colour instead of 14 line panels. Strictly no information loss.
from matplotlib.colors import Normalize
fig, axes = plt.subplots(1, len(VIEWS), figsize=(6.3, .115 * len(MLB) * len(DS_P) + .95),
                         squeeze=False)
for vi, v in enumerate(VIEWS):
    ax = axes[0][vi]
    rows_, labs = [], []
    for d in DS_P:
        for m in MLB:
            g = T[(T.view == v) & (T.dataset == d) & (T.model == m)].set_index('decile').pct_sig
            rows_.append([g.get(k, np.nan) for k in range(1, NDEC+1)]); labs.append(f'{d} · {m}')
    M = np.array(rows_, float)
    im = ax.imshow(M, cmap='magma_r', aspect='auto', norm=Normalize(0, np.nanpercentile(M, 98)))
    ax.set_xticks(range(NDEC)); ax.set_xticklabels(range(1, NDEC+1), fontsize=4.4)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs if vi == 0 else [], fontsize=3.5, fontfamily='monospace')
    for b in range(1, len(DS_P)): ax.axhline(b*len(MLB)-.5, color='w', lw=.8)
    ax.set_title(v, fontsize=6.5, pad=3); ax.set_xlabel('Decile', fontsize=5.4)
    ax.tick_params(length=0, pad=1)
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.028, pad=.02)
    cb.ax.tick_params(labelsize=4.0, length=1.2); cb.set_label('% significant', fontsize=4.6)
fig.subplots_adjust(wspace=.08)
save(fig, 'e_heatmap', 6.3)
print(f'\n-> {OUT}/')
