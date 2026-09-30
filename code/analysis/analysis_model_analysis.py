"""
notebooks/analysis_model_analysis.py

Consolidated MODEL-PROFILE analysis (descriptive, no correct/incorrect split).
Everything writes to results/model_analysis/ so it is self-contained.

Covers:
  - ProfilingUD + lexical (n-gram) model fingerprints, OVERALL and PER DATASET
  - distinctiveness (mean|z| over ALL features) vs task accuracy, len(models)x4 points
  - per-FEATURE correlation: each feature's per-(model,dataset) gain vs accuracy

Conventions (no rounding that hides model differences):
  - z / gain values in cells: 2 decimals ; mean|z| summary rows: 3 decimals
  - accuracy: percentage with 2 decimals ; correlations: 3 decimals
  - fingerprints are z-scored WITHIN dataset (removes task baseline); the OVERALL
    fingerprint is the equal-weight mean of the 4 per-dataset fingerprints.

Usage
-----
  OMP_NUM_THREADS=3 python code/analysis/analysis_model_analysis.py

  # any model subset / order (columns of every fingerprint), own output dir:
  ... notebooks/analysis_model_analysis.py --models qwen3-1.7b qwen3-4b qwen3-8b \\
        olmo-3-7b-think glm-z1-9b-0414 deepseek-r1-distill-llama-70b qwen3-32b \\
        --out results/model_analysis_7models
"""
import argparse
import json
import os
import re
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr, t as tdist
from sklearn.feature_extraction.text import CountVectorizer

warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LABELS = {'qwen3-1.7b': 'Qwen3-1.7B', 'qwen3-4b': 'Qwen3-4B', 'qwen3-8b': 'Qwen3-8B',
          'qwen3-14b': 'Qwen3-14B', 'qwen3-32b': 'Qwen3-32B',
          'olmo-3-7b-think': 'OLMo-3-7B', 'glm-z1-9b-0414': 'GLM-Z1-9B',
          'deepseek-r1-distill-llama-70b': 'DS-R1-70B',
          'deepseek-r1-distill-qwen-32b': 'DS-R1-Q32B'}
DEFAULT_MODELS = ['qwen3-1.7b', 'qwen3-4b', 'qwen3-8b', 'olmo-3-7b-think', 'glm-z1-9b-0414']
_ap = argparse.ArgumentParser(description='Model-profile analysis (fingerprints + distinctiveness).')
_ap.add_argument('--models', nargs='+', default=DEFAULT_MODELS,
                 help='model slugs; order = column order in every fingerprint')
_ap.add_argument('--out', default='results/model_analysis',
                 help='output dir, absolute or relative to repo root')
ARGS = _ap.parse_args()
MODELS = [(s, LABELS.get(s, s)) for s in ARGS.models]
OUT = ARGS.out if os.path.isabs(ARGS.out) else f'{ROOT}/{ARGS.out}'
os.makedirs(OUT, exist_ok=True)
DS = ['gpqa_main', 'musr_murder_mysteries', 'strategyqa_train', 'bbh_selected']
DL = {'gpqa_main': 'GPQA', 'musr_murder_mysteries': 'MuSR',
      'strategyqa_train': 'StratQA', 'bbh_selected': 'BBH'}
MLBL = [lbl for _, lbl in MODELS]
DSHORT = [DL[d] for d in DS]
PAIRS = [(m, d) for m in MLBL for d in DSHORT]          # len(MLBL)*4 (model,dataset) points
NMD = len(PAIRS)
META = {'id', 'is_correct', 'correct_answer', 'predicted_answer', 'thinking_budget',
        'thinking_tokens', 'answer_entropy', 'answer_logprob', 'answer_entropy_ok',
        'model', 'thinking_token_entropies'}
TOPK = 15
TOK = re.compile(r"[a-z']+")

def clean(n):
    p = n.split('_')
    for i in range(1, len(p)):
        pre, rest = '_'.join(p[:i]), '_'.join(p[i:])
        if rest.startswith(pre + '_') or rest == pre:
            return rest
    return n
REMOVE = {l.strip() for l in open(f'{ROOT}/features_to_remove.tsv') if l.strip()}
FSHORT = {p[1]: p[0] for p in (l.rstrip('\n').split('\t') for l in open(f'{ROOT}/feature_names.tsv')) if len(p) >= 2}
def short(n): return FSHORT.get(n, n)
def z(s): return (s - s.mean()) / (s.std(ddof=0) + 1e-12)
def eta2_model(F, mod):                                  # marginal model eta^2 per column
    g = F.mean(0); idx = np.array([MLBL.index(m) for m in mod])
    G = sp.csr_matrix((np.ones(len(mod)), (idx, np.arange(len(mod)))), shape=(len(MLBL), len(mod)))
    nm = np.asarray(G.sum(1)).ravel(); mean_m = (G @ F) / nm[:, None]
    SSm = ((mean_m - g) ** 2 * nm[:, None]).sum(0)
    SSt = np.maximum(((F - g) ** 2).sum(0), 1e-12)
    return np.asarray(SSm / SSt).ravel()
def eta2_model_sparse(Xsp, mod):                         # marginal model eta^2, sparse-safe
    N = Xsp.shape[0]; idx = np.array([MLBL.index(m) for m in mod])
    G = sp.csr_matrix((np.ones(N), (idx, np.arange(N))), shape=(len(MLBL), N))
    nm = np.asarray(G.sum(1)).ravel(); g = np.asarray(Xsp.mean(0)).ravel()
    mean_m = (G @ Xsp).toarray() / nm[:, None]
    SSm = ((mean_m - g) ** 2 * nm[:, None]).sum(0)
    SSt = np.maximum(np.asarray(Xsp.multiply(Xsp).sum(0)).ravel() - N * g ** 2, 1e-12)
    return SSm / SSt
def vcorr(X, y):                                         # row-wise Pearson of X(p,n) vs y(n)
    Xc = X - X.mean(1, keepdims=True); yc = y - y.mean()
    r = (Xc @ yc) / (np.sqrt((Xc ** 2).sum(1) * (yc ** 2).sum()) + 1e-12)
    n = len(y); tt = r * np.sqrt((n - 2) / np.maximum(1 - r ** 2, 1e-12))
    return r, 2 * tdist.sf(np.abs(tt), n - 2)

# ---------------------------------------------------------------------------
# LOAD: ProfilingUD (dense) + accuracy per (model,dataset)
# ---------------------------------------------------------------------------
frames, fsets = [], []
for slug, lbl in MODELS:
    for ds in DS:
        d = pd.read_csv(f'{ROOT}/data/profiled/{slug}/{ds}_full.csv',
                        usecols=lambda c: c not in ('thinking_token_entropies', 'model')).rename(columns=lambda c: clean(c))
        f = [c for c in d.columns if c not in META and c not in REMOVE
             and pd.api.types.is_numeric_dtype(d[c]) and d[c].var() > 1e-6]
        fsets.append(set(f))
        sub = d[f + ['is_correct']].copy(); sub['model'] = lbl; sub['dataset'] = DL[ds]
        frames.append(sub)
FE = sorted(set.intersection(*fsets))
long = pd.concat(frames, ignore_index=True)
accMD = {(m, ds): float(long[(long.model == m) & (long.dataset == ds)]['is_correct'].mean()) for m, ds in PAIRS}
accModel = {m: float(np.mean([accMD[(m, ds)] for ds in DSHORT])) for m in MLBL}

# per-dataset PUD fingerprints (features x models), and overall = mean over datasets
fp_ds = {}
for ds in DSHORT:
    s = long[long.dataset == ds]
    Z = s[FE].apply(z); Z['model'] = s.model.values
    fp_ds[ds] = Z.groupby('model')[FE].mean().T[MLBL]
fp = sum(fp_ds.values()) / len(DSHORT)
fp.to_csv(f'{OUT}/pud_fingerprint_overall.csv')
order = list(fp.index[np.argsort(-eta2_model(long[FE].values, long.model.values))])  # by model eta^2

# ---------------------------------------------------------------------------
# LOAD: lexical (cross-domain n-gram frequencies)
# ---------------------------------------------------------------------------
texts, lmod, ldat, ntok = [], [], [], []
for slug, lbl in MODELS:
    for ds in DS:
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            t = json.loads(line).get('thinking_trace', '').strip()
            if t:
                texts.append(t); lmod.append(lbl); ldat.append(DL[ds]); ntok.append(len(TOK.findall(t.lower())))
lmod, ldat, ntok = np.array(lmod), np.array(ldat), np.array(ntok, float)
cv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2), min_df=20, max_df=0.9)
Xc = cv.fit_transform(texts); voc = np.array(cv.get_feature_names_out())
Xb = (Xc > 0).astype(int)
pres = sum((np.asarray(Xb[ldat == d].sum(0)).ravel() >= 5).astype(int) for d in DSHORT)
keep = pres >= 3
Xc, voc = Xc[:, keep], voc[keep]
Xf = (sp.diags(1.0 / np.maximum(ntok, 1.0)) @ Xc).tocsr()
print(f'{len(texts)} traces | PUD feats {len(FE)} | cross-domain n-grams {len(voc)}')

# per-dataset lexical fingerprints (ngram x model)
fpl_ds = {}
for ds in DSHORT:
    dm = ldat == ds; Xd = Xf[dm]
    mu = np.asarray(Xd.mean(0)).ravel()
    sd = np.sqrt(np.maximum(np.asarray(Xd.multiply(Xd).mean(0)).ravel() - mu ** 2, 1e-12))
    idx = np.array([MLBL.index(x) for x in lmod[dm]])
    G = sp.csr_matrix((np.ones(dm.sum()), (idx, np.arange(dm.sum()))), shape=(len(MLBL), dm.sum()))
    mean_md = (G @ Xd).toarray() / np.asarray(G.sum(1))
    fpl_ds[ds] = pd.DataFrame(((mean_md - mu) / sd).T, index=voc, columns=MLBL)   # ngram x model
fpl = sum(fpl_ds.values()) / len(DSHORT)
orderl = list(fpl.index[np.argsort(-eta2_model(Xf.toarray(), lmod))])

# ---------------------------------------------------------------------------
# distinctiveness (mean|z| over ALL features) per (model,dataset)
# ---------------------------------------------------------------------------
def distinct(fp_ds_dict):
    return {(m, ds): float(fp_ds_dict[ds][m].abs().mean()) for m, ds in PAIRS}
dist_pud, dist_lex = distinct(fp_ds), distinct(fpl_ds)

# ---------------------------------------------------------------------------
# FIGURE helper
# ---------------------------------------------------------------------------
def panel(ax, M, ylabels, lim, summary, show_y, cellf=4.0, bold=None, yfont=4.4):
    nf = M.shape[0]
    ax.imshow(M, cmap='RdBu_r', aspect='auto', extent=(-0.5, len(MLBL) - 0.5, nf - 0.5, -0.5),
              norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
    for i in range(nf):
        for j in range(len(MLBL)):
            ax.text(j, i, f'{M[i,j]:+.2f}', ha='center', va='center', fontsize=cellf,
                    color='white' if abs(M[i, j]) > 0.6 * lim else '#111')
    yt, ytl = list(range(nf)), list(ylabels)
    base = nf - 0.5 + 0.7
    if summary:
        ax.axhline(nf - 0.5 + 0.15, color='#333', lw=0.5)
        for k, (lab, vals, fmt) in enumerate(summary):
            for j, m in enumerate(MLBL):
                ax.text(j, base + k, fmt.format(vals[m]), ha='center', va='center', fontsize=cellf, color='#111')
            yt.append(base + k); ytl.append(lab)
        ax.set_ylim(base + len(summary) - 0.5 + 0.3, -0.5)
    ax.set_xticks(range(len(MLBL))); ax.set_xticklabels(MLBL, fontsize=5.2, rotation=30, ha='right')
    ax.set_yticks(yt); ax.set_yticklabels(ytl if show_y else [''] * len(ytl), fontsize=yfont, fontfamily='monospace')
    if show_y and bold:
        for lab in ax.get_yticklabels():
            if lab.get_text() in bold:
                lab.set_fontweight('bold')
    ax.tick_params(length=0, pad=1)
    for s in ax.spines.values(): s.set_visible(False)


def overall_fig(fp_mat, feats, tag, title):
    M = fp_mat.loc[feats].values
    lim = np.nanpercentile(np.abs(M), 98)
    meanabs_top = {m: float(fp_mat.loc[feats, m].abs().mean()) for m in MLBL}
    meanabs_all = {m: float(fp_mat[m].abs().mean()) for m in MLBL}
    accpct = {m: accModel[m] * 100 for m in MLBL}
    fig, ax = plt.subplots(figsize=(1.0 + 0.48 * len(MLBL), 0.16 * (len(feats) + 3.8) + 0.6))
    panel(ax, M, [short(f) for f in feats], lim,
          [(f'mean|z| top{TOPK}', meanabs_top, '{:.3f}'), ('mean|z| all', meanabs_all, '{:.3f}'),
           ('accuracy %', accpct, '{:.2f}')], show_y=True)
    ax.set_title(title, fontsize=6.6, pad=4)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{tag}_fingerprint_overall.{e}', dpi=300, bbox_inches='tight')
    plt.close()


def bydataset_fig(fp_ds_dict, dist, feats, tag, title):
    lim = np.nanpercentile(np.abs(np.concatenate([fp_ds_dict[d].loc[feats].values.ravel() for d in DSHORT])), 98)
    fig, axes = plt.subplots(2, 2, figsize=(2 * 0.35 * len(MLBL) + 0.5, 2 * (0.13 * (len(feats) + 3.0) + 0.4)))
    for k, ds in enumerate(DSHORT):
        ax = axes[k // 2][k % 2]
        accpct = {m: accMD[(m, ds)] * 100 for m in MLBL}
        mad_all = {m: dist[(m, ds)] for m in MLBL}
        mad_top = {m: float(fp_ds_dict[ds].loc[feats, m].abs().mean()) for m in MLBL}
        panel(ax, fp_ds_dict[ds].loc[feats].values, [short(f) for f in feats], lim,
              [(f'mean|z| top{TOPK}', mad_top, '{:.3f}'), ('mean|z| all', mad_all, '{:.3f}'),
               ('accuracy %', accpct, '{:.2f}')], show_y=(k % 2 == 0), cellf=3.7, yfont=3.9)
        ax.set_title(ds, fontsize=6.5)
    fig.subplots_adjust(wspace=0.08, hspace=0.30)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{tag}_fingerprint_by_dataset.{e}', dpi=300, bbox_inches='tight')
    plt.close()


def bydataset_selected_fig(fp_ds_dict, topfeats, dist, tag, title):
    """Per-dataset panels, each showing that dataset's OWN top model-discriminative features."""
    lim = np.nanpercentile(np.abs(np.concatenate(
        [fp_ds_dict[ds].loc[topfeats[ds]].values.ravel() for ds in DSHORT])), 98)
    shared = set.intersection(*[set(topfeats[ds]) for ds in DSHORT])   # in all 4 datasets -> bold
    BOLD = {short(f) for f in shared}
    fig, axes = plt.subplots(2, 2, figsize=(2 * 0.30 * len(MLBL), 2 * (0.13 * (TOPK + 1.0) + 0.4)))
    for k, ds in enumerate(DSHORT):
        ax = axes[k // 2][k % 2]
        feats = topfeats[ds]
        mad_all = {m: dist[(m, ds)] for m in MLBL}
        panel(ax, fp_ds_dict[ds].loc[feats].values, [short(f) for f in feats], lim,
              [('mean|z| all', mad_all, '{:.3f}')], show_y=True, bold=BOLD, cellf=3.6, yfont=3.4)
        ax.set_title(ds, fontsize=6.5)
        if k % 2 == 1:                       # right column: y-labels on the far right -> tiny middle gap
            ax.yaxis.tick_right()
        for lab in ax.get_yticklabels():     # (re-)apply bold: tick_right regenerates the labels
            if lab.get_text() in BOLD:
                lab.set_fontweight('bold')
    print(f'  [{tag}] features shared across all 4 datasets ({len(shared)}): {sorted(shared)}')
    fig.subplots_adjust(wspace=0.08, hspace=0.30)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{tag}_fingerprint_by_dataset_selected.{e}', dpi=300, bbox_inches='tight')
    plt.close()

# per-dataset top features (model-discriminativeness computed WITHIN each dataset)
topfeats_pud, topfeats_lex = {}, {}
for ds in DSHORT:
    s = long[long.dataset == ds]
    topfeats_pud[ds] = list(np.array(FE)[np.argsort(-eta2_model(s[FE].values, s.model.values))][:TOPK])
    dm = ldat == ds
    topfeats_lex[ds] = list(voc[np.argsort(-eta2_model_sparse(Xf[dm], lmod[dm]))][:TOPK])

overall_fig(fp, order[:TOPK], 'pud', f'ProfilingUD fingerprint (top {TOPK} model-discriminative)')
overall_fig(fpl, orderl[:TOPK], 'lexical', f'Lexical fingerprint (top {TOPK} model-discriminative n-grams)')
bydataset_fig(fp_ds, dist_pud, order[:TOPK], 'pud', 'ProfilingUD fingerprint per dataset (top 22 OVERALL features)')
bydataset_fig(fpl_ds, dist_lex, orderl[:TOPK], 'lexical', 'Lexical fingerprint per dataset (top 22 OVERALL n-grams)')
bydataset_selected_fig(fp_ds, topfeats_pud, dist_pud, 'pud',
                       f'ProfilingUD fingerprint per dataset (top {TOPK} features selected WITHIN each dataset)')
bydataset_selected_fig(fpl_ds, topfeats_lex, dist_lex, 'lexical',
                       f'Lexical fingerprint per dataset (top {TOPK} n-grams selected WITHIN each dataset)')

# ---- combined single figure: ProfilingUD (left) + N-grams (right) ----
def _selected_block(sf, fp_ds_dict, topfeats, dist, title):
    lim = np.nanpercentile(np.abs(np.concatenate(
        [fp_ds_dict[ds].loc[topfeats[ds]].values.ravel() for ds in DSHORT])), 98)
    axes = sf.subplots(2, 2)
    for k, ds in enumerate(DSHORT):
        ax = axes[k // 2][k % 2]; feats = topfeats[ds]
        mad_all = {m: dist[(m, ds)] for m in MLBL}
        panel(ax, fp_ds_dict[ds].loc[feats].values, [short(f) for f in feats], lim,
              [(r'$\overline{|z|}$', mad_all, '{:.3f}')], show_y=True, bold=None, cellf=3.6, yfont=3.4)
        ax.set_title(ds, fontsize=6.5)
        if k < 2:                                          # model names only on bottom heatmaps (shared)
            ax.set_xticklabels([])
        else:
            ax.set_xticklabels(MLBL, fontsize=4.6, rotation=30, ha='right')
        if k % 2 == 1:
            ax.yaxis.tick_right()
    sf.subplots_adjust(wspace=0.08, hspace=0.08)
    sf.suptitle(title, fontsize=8.5, y=0.955)

KSEL = 10                                                    # this combined figure uses top-10 (others keep TOPK)
tp10 = {ds: topfeats_pud[ds][:KSEL] for ds in DSHORT}
tl10 = {ds: topfeats_lex[ds][:KSEL] for ds in DSHORT}
figc = plt.figure(figsize=(2 * (1.5 + 0.36 * len(MLBL)), 2 * (0.13 * (KSEL + 1.0) + 0.4) + 0.3))
sfL, sfR = figc.subfigures(1, 2, wspace=0.16)
_selected_block(sfL, fp_ds, tp10, dist_pud, 'UD-P')
_selected_block(sfR, fpl_ds, tl10, dist_lex, 'Lex-P')
for e in ('png', 'pdf'):
    figc.savefig(f'{OUT}/combined_fingerprint_by_dataset_selected.{e}', dpi=300, bbox_inches='tight')
plt.close()

# --- TRANSPOSED variant: models as rows, features as columns (wide/short), keeps mean|z| all col ---
def transposed_combined():
    fig = plt.figure(figsize=(14, 1.0 + 0.72 * len(MLBL)))
    gs = fig.add_gridspec(2, len(DSHORT), hspace=1.05, wspace=0.10)
    for r, (mtitle, FPD, TF, DIST) in enumerate([('ProfilingUD', fp_ds, topfeats_pud, dist_pud),
                                                 ('$n$-grams', fpl_ds, topfeats_lex, dist_lex)]):
        lim = np.nanpercentile(np.abs(np.concatenate([FPD[ds].loc[TF[ds]].values.ravel() for ds in DSHORT])), 98)
        BOLD = {short(f) for f in set.intersection(*[set(TF[ds]) for ds in DSHORT])}
        for c, ds in enumerate(DSHORT):
            ax = fig.add_subplot(gs[r, c]); feats = TF[ds]; nf = len(feats)
            M = FPD[ds].loc[feats, MLBL].values.T                       # models x features
            ax.imshow(M, cmap='RdBu_r', aspect='auto', norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim),
                      extent=(-0.5, nf - 0.5, len(MLBL) - 0.5, -0.5))
            for i in range(len(MLBL)):
                for j in range(nf):
                    ax.text(j, i, f'{M[i, j]:+.2f}', ha='center', va='center', fontsize=3.1,
                            color='white' if abs(M[i, j]) > 0.6 * lim else '#111')
            xz = nf + 0.2                                               # mean|z| column (text only)
            ax.axvline(nf - 0.4, color='#333', lw=0.5)
            for i, m in enumerate(MLBL):
                ax.text(xz, i, f'{DIST[(m, ds)]:.3f}', ha='center', va='center', fontsize=3.1, color='#111')
            ax.set_xlim(-0.5, xz + 0.7); ax.set_ylim(len(MLBL) - 0.5, -0.5)
            ax.set_xticks(list(range(nf)) + [xz])
            ax.set_xticklabels([short(f) for f in feats] + ['mean|z|'], fontsize=3.3, rotation=90, fontfamily='monospace')
            for lab in ax.get_xticklabels():
                if lab.get_text() in BOLD: lab.set_fontweight('bold')
            ax.set_yticks(range(len(MLBL))); ax.set_yticklabels(MLBL if c == 0 else [], fontsize=5)
            ax.tick_params(length=0)
            if r == 0: ax.set_title(ds, fontsize=7, pad=3)
            if c == 0: ax.set_ylabel(mtitle, fontsize=8.5)
            for s in ax.spines.values(): s.set_visible(False)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/combined_fingerprint_transposed.{e}', dpi=300, bbox_inches='tight')
    plt.close()
transposed_combined()

# ---------------------------------------------------------------------------
# (3) distinctiveness vs accuracy: NMD points (models x datasets), mean|z| ALL, full precision
# ---------------------------------------------------------------------------
def corr_report(dist, tag):
    x = np.array([dist[p] for p in PAIRS]); y = np.array([accMD[p] for p in PAIRS])
    xm = np.array([np.mean([dist[(m, d)] for d in DSHORT]) for m in MLBL])
    ym = np.array([accModel[m] for m in MLBL])
    rs20, ps20 = spearmanr(x, y); rp20, pp20 = pearsonr(x, y)
    rs5, ps5 = spearmanr(xm, ym); rp5, pp5 = pearsonr(xm, ym)
    return dict(tag=tag, spearman_20=rs20, p_spearman_20=ps20, pearson_20=rp20, p_pearson_20=pp20,
               spearman_5=rs5, p_spearman_5=ps5, pearson_5=rp5, p_pearson_5=pp5), x, y
rows, XY = [], {}
for dist, tag in [(dist_pud, 'ProfilingUD'), (dist_lex, 'lexical')]:
    r, x, y = corr_report(dist, tag); rows.append(r); XY[tag] = (x, y)
# combined = mean of the two distinctiveness measures, each standardized over the NMD points
xp = np.array([dist_pud[p] for p in PAIRS]); xl = np.array([dist_lex[p] for p in PAIRS])
dist_comb = {p: 0.5 * ((xp[i] - xp.mean()) / xp.std() + (xl[i] - xl.mean()) / xl.std())
             for i, p in enumerate(PAIRS)}
rc, _, _ = corr_report(dist_comb, 'combined'); rows.append(rc)
net_pud = {p: float(fp_ds[p[1]][p[0]].mean()) for p in PAIRS}      # signed mean z (runs above/below group)
net_lex = {p: float(fpl_ds[p[1]][p[0]].mean()) for p in PAIRS}
up = lambda v: float(v.clip(lower=0).mean())                       # mean z+ (mass above group)
dn = lambda v: float((-v.clip(upper=0)).mean())                    # mean |z-| (mass below group); up+dn = mean|z|
up_pud = {p: up(fp_ds[p[1]][p[0]]) for p in PAIRS}; dn_pud = {p: dn(fp_ds[p[1]][p[0]]) for p in PAIRS}
up_lex = {p: up(fpl_ds[p[1]][p[0]]) for p in PAIRS}; dn_lex = {p: dn(fpl_ds[p[1]][p[0]]) for p in PAIRS}
pd.DataFrame({'model': [p[0] for p in PAIRS], 'dataset': [p[1] for p in PAIRS],
              'dist_pud': xp, 'dist_lex': xl,
              'net_pud': [net_pud[p] for p in PAIRS], 'net_lex': [net_lex[p] for p in PAIRS],
              'up_pud': [up_pud[p] for p in PAIRS], 'down_pud': [dn_pud[p] for p in PAIRS],
              'up_lex': [up_lex[p] for p in PAIRS], 'down_lex': [dn_lex[p] for p in PAIRS],
              'accuracy': [accMD[p] for p in PAIRS]}
             ).to_csv(f'{OUT}/distinctiveness_points.csv', index=False)
print(f'  corr(dist_pud, dist_lex) over {NMD} points = {spearmanr(xp, xl)[0]:+.3f}  (redundancy check)')
cr = pd.DataFrame(rows)
cr.to_csv(f'{OUT}/distinctiveness_vs_accuracy_correlation.csv', index=False)
print(f'\n=== distinctiveness (mean|z| ALL) vs accuracy, {NMD} points ({len(MLBL)}x{len(DSHORT)}) ===')
for r in rows:
    print(f"  {r['tag']:11s}  Spearman r={r['spearman_20']:+.3f} (p={r['p_spearman_20']:.3f})  "
          f"Pearson r={r['pearson_20']:+.3f} (p={r['p_pearson_20']:.3f})")

PALETTE = ['#1565C0', '#2E7D32', '#111', '#C62828', '#F57C00', '#6A1B9A', '#00838F', '#AD1457']
colc = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(MLBL)}
MARK = {'GPQA': 'o', 'MuSR': 's', 'StratQA': '^', 'BBH': 'D'}     # shape = dataset
DISP = {'ProfilingUD': 'ProfilingUD', 'lexical': 'Ngrams'}
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.7))
for ax, tag in zip(axes, ['ProfilingUD', 'lexical']):
    x, y = XY[tag]
    for i, (m, d) in enumerate(PAIRS):
        ax.scatter(x[i], y[i] * 100, s=22, color=colc[m], marker=MARK[d], edgecolor='none', alpha=0.9)
    for m in MLBL:                                                # per-model mean over datasets
        xm = np.mean([XY[tag][0][PAIRS.index((m, d))] for d in DSHORT]); ym = accModel[m] * 100
        ax.scatter(xm, ym, s=120, marker='*', color=colc[m], edgecolor='k', linewidth=0.5, zorder=5)
    rr = [r for r in rows if r['tag'] == tag][0]
    ax.set_title(f"{DISP[tag]}\nr={rr['spearman_20']:+.3f} (p={rr['p_spearman_20']:.3f})", fontsize=7.5)
    ax.set_xlabel('distinctiveness  mean|z|', fontsize=7)
    ax.set_ylabel('accuracy (%)', fontsize=7); ax.tick_params(labelsize=6)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.subplots_adjust(wspace=0.32)
h_model = [plt.Line2D([], [], marker='o', ls='', color=colc[m], label=m) for m in MLBL]
h_ds = [plt.Line2D([], [], marker=MARK[d], ls='', color='#555', label=d) for d in DSHORT]
h_star = [plt.Line2D([], [], marker='*', ls='', color='#555', markeredgecolor='k', label='model mean')]
leg1 = fig.legend(handles=h_model, fontsize=6, frameon=False, loc='lower center',
                  ncol=len(MLBL) if len(MLBL) <= 5 else (len(MLBL) + 1) // 2,
                  bbox_to_anchor=(0.5, 1.0))
fig.legend(handles=h_ds + h_star, fontsize=6, frameon=False, loc='upper center',
           ncol=5, bbox_to_anchor=(0.5, -0.02))
fig.add_artist(leg1)
for e in ('png', 'pdf'):
    fig.savefig(f'{OUT}/distinctiveness_vs_accuracy_scatter.{e}', dpi=200, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------------------
# (4) per-FEATURE correlation: each feature's per-(model,dataset) gain vs accuracy
# ---------------------------------------------------------------------------
y20 = np.array([accMD[p] for p in PAIRS])
def per_feature(fp_ds_dict, names, tag):
    X = np.array([[fp_ds_dict[d].loc[f, m] for (m, d) in PAIRS] for f in names])   # p x NMD
    r, p = vcorr(X, y20)
    df = pd.DataFrame({'feature': names, 'pearson_r': r, 'p_value': p}).sort_values(
        'pearson_r').reset_index(drop=True)
    df.to_csv(f'{OUT}/perfeature_corr_{tag}.csv', index=False)
    # figure: top +/- by r
    show = pd.concat([df.head(15), df.tail(15)]).drop_duplicates('feature')
    fig, ax = plt.subplots(figsize=(4.2, 0.20 * len(show) + 0.8))
    yy = np.arange(len(show))[::-1]
    ax.barh(yy, show.pearson_r, color=['#C62828' if v < 0 else '#1565C0' for v in show.pearson_r], height=0.75)
    ax.set_yticks(yy); ax.set_yticklabels(show.feature, fontsize=5.0, fontfamily='monospace')
    ax.axvline(0, color='#333', lw=0.6); ax.set_xlim(-1, 1)
    ax.set_xlabel(f'Pearson r (feature gain vs accuracy, {NMD} points)', fontsize=7.5)
    ax.set_title(f'Per-feature correlation with accuracy — {tag}', fontsize=8, pad=4)
    ax.tick_params(labelsize=6.5, length=2)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/perfeature_corr_{tag}.{e}', dpi=200, bbox_inches='tight')
    plt.close()
    return df
pf_pud = per_feature(fp_ds, FE, 'pud')
pf_lex = per_feature(fpl_ds, list(voc), 'lexical')
print('\nPUD features most +correlated with accuracy:', ', '.join(pf_pud.tail(5).feature[::-1]))
print('PUD features most -correlated with accuracy:', ', '.join(pf_pud.head(5).feature))
print('Lexical n-grams most +correlated:', ', '.join(pf_lex.tail(5).feature[::-1]))
print('Lexical n-grams most -correlated:', ', '.join(pf_lex.head(5).feature))
print(f'\nAll outputs -> {OUT}/')

# ===========================================================================
# APPENDIX 1 — full-feature fingerprint heatmaps (per-dataset 2x2, colour only)
# ===========================================================================
def appendix_heat(fp_ds_dict, feats, fname, title):
    lim = np.nanpercentile(np.abs(np.concatenate(
        [fp_ds_dict[ds].loc[feats].values.ravel() for ds in DSHORT])), 99)
    nr = len(feats); yf = float(np.clip(360.0 / nr, 2.3, 4.5))
    fig, axes = plt.subplots(2, 2, figsize=(4.0 + 0.56 * len(MLBL), 2 * (0.052 * nr + 0.5)))
    im = None
    for k, ds in enumerate(DSHORT):
        ax = axes[k // 2][k % 2]
        im = ax.imshow(fp_ds_dict[ds].loc[feats].values, cmap='RdBu_r', aspect='auto',
                       norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
        ax.set_xticks(range(len(MLBL)))
        ax.set_xticklabels(MLBL if k // 2 == 1 else [], fontsize=5.5, rotation=90)
        ax.set_yticks(range(nr))
        ax.set_yticklabels([short(f) for f in feats] if k % 2 == 0 else [], fontsize=yf, fontfamily='monospace')
        ax.tick_params(length=0); ax.set_title(ds, fontsize=8, pad=3)
        for s in ax.spines.values(): s.set_visible(False)
    fig.subplots_adjust(wspace=0.06, hspace=0.08)
    cb = fig.colorbar(im, ax=axes, fraction=0.014, pad=0.02)
    cb.set_label('dataset-normalized value (z)', fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=10, y=0.995)
    for e in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{fname}.{e}', dpi=250, bbox_inches='tight')
    plt.close()

appendix_heat(fp_ds, order, 'appendix_pud_all_features',
              'ProfilingUD fingerprint — all features, per dataset (dataset-normalized)')
appendix_heat(fpl_ds, orderl[:50], 'appendix_lexical_top50',
              'Lexical fingerprint — top 50 n-grams, per dataset (dataset-normalized)')

# ===========================================================================
# APPENDIX 2 — actual MEAN feature values per model x dataset (tables + CSVs)
# ===========================================================================
means = long.groupby(['model', 'dataset'])[FE].mean()
def _fmt(v):
    a = abs(v)
    return f'{v:.0f}' if a >= 100 else f'{v:.1f}' if a >= 10 else f'{v:.2f}' if a >= 1 else f'{v:.3f}'
def _esc(s): return s.replace('_', r'\_')
for ds in DSHORT:
    df = pd.DataFrame({m: [means.loc[(m, ds), f] for f in FE] for m in MLBL}, index=[short(f) for f in FE])
    df.to_csv(f'{OUT}/appendix_means_{ds.replace(".", "")}.csv')
    hdr = ' & '.join(r'\textbf{%s}' % m for m in MLBL)
    L = [r'\begin{longtable}{l' + 'r' * len(MLBL) + '}',
         r'\caption{Mean ProfilingUD feature values on %s.}\label{tab:means-%s}\\' % (ds, ds.replace('.', '').lower()),
         r'\toprule', r'\textbf{Feature} & ' + hdr + r' \\', r'\midrule', r'\endfirsthead',
         r'\toprule', r'\textbf{Feature} & ' + hdr + r' \\', r'\midrule', r'\endhead',
         r'\midrule \multicolumn{%d}{r}{\emph{(continues)}}\\' % (len(MLBL) + 1), r'\endfoot',
         r'\bottomrule', r'\endlastfoot']
    for f in order:                                   # ordered by model-discriminativeness
        L.append(_esc(short(f)) + ' & ' + ' & '.join(_fmt(means.loc[(m, ds), f]) for m in MLBL) + r' \\')
    L.append(r'\end{longtable}')
    open(f'{OUT}/appendix_means_{ds.replace(".", "")}.tex', 'w').write('\n'.join(L))
print(f'Appendix -> {OUT}/appendix_pud_all_features, appendix_lexical_top50, appendix_means_*.{{tex,csv}}')
