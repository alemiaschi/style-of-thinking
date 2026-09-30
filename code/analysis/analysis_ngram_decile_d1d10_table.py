"""
notebooks/analysis_ngram_decile_d1d10_table.py

D1/D10 n-gram table, matching the ProfilingUD D1/D10 feature table. For each model
and each of the first (D1) and last (D10) deciles, list the n-grams that are
FDR-significant (correct vs incorrect, Mann-Whitney U) with a CONSISTENT direction
in >= 3 of the 4 benchmarks AT THAT DECILE, with Cohen's d per benchmark (blank if
not significant there). Base vocabulary = common vocab (n-grams in >= MIN_DF_FRAC of
all traces), consistent with the decile-significance figure.

Output -> results/ngram_correctness/ngram_decile_d1d10_table.tex
"""
import json, os, re, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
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
DS = [d for _, d in DATASETS]
MIN_DF_FRAC, N_DEC, TOP = 0.10, 10, 8
TOK = re.compile(r"[a-z']+"); SENT = re.compile(r'(?<=[.!?])\s+|\n+')
def sents(t): return [s.strip() for s in SENT.split(t) if s.strip()]

def cohend_mw(X, y):
    Xc, Xi = X[y == 1], X[y == 0]; nc, ni = int((y == 1).sum()), int((y == 0).sum())
    mc, mi = np.asarray(Xc.mean(0)).ravel(), np.asarray(Xi.mean(0)).ravel()
    vc = (np.asarray(Xc.multiply(Xc).sum(0)).ravel() - nc * mc ** 2) / max(nc - 1, 1)
    vi = (np.asarray(Xi.multiply(Xi).sum(0)).ravel() - ni * mi ** 2) / max(ni - 1, 1)
    spool = np.sqrt(((nc - 1) * vc + (ni - 1) * vi) / max(nc + ni - 2, 1))
    d = np.where(spool > 1e-12, (mc - mi) / spool, 0.0)
    p = np.ones(X.shape[1])
    for s in range(0, X.shape[1], 3000):
        e = min(s + 3000, X.shape[1])
        _, pv = mannwhitneyu(Xc[:, s:e].toarray(), Xi[:, s:e].toarray(), axis=0, alternative='two-sided')
        p[s:e] = np.nan_to_num(pv, nan=1.0)
    return d, multipletests(p, alpha=0.05, method='fdr_bh')[1]

# common vocab + per (model, dataset) decile texts for D1 (0) and D10 (9)
all_texts, CACHE = [], {}
for slug, _ in MODELS:
    for ds, dn in DATASETS:
        texts, y = [], []
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            r = json.loads(line); t = r.get('thinking_trace', '').strip()
            if t: texts.append(t); y.append(int(r['is_correct']))
        all_texts.extend(texts)
        d1, d10, yk = [], [], []
        for t, lab in zip(texts, y):
            s = sents(t); n = len(s)
            if n < N_DEC: continue
            b = [''] * N_DEC
            for i, se in enumerate(s): b[min(int(i / n * N_DEC), N_DEC - 1)] += ' ' + se
            d1.append(b[0]); d10.append(b[9]); yk.append(lab)
        CACHE[(slug, dn)] = (d1, d10, np.array(yk))
cv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2), min_df=MIN_DF_FRAC).fit(all_texts)
VOC = list(cv.get_feature_names_out())
CVv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2), vocabulary=VOC)
print(f'common vocab (>= {MIN_DF_FRAC:.0%}): {len(VOC)}')

def select(slug, which):   # which: 0=D1, 1=D10
    dsel = {}; sig = {}
    for ds, dn in DATASETS:
        d1, d10, yk = CACHE[(slug, dn)]
        texts = (d1 if which == 0 else d10)
        if len(yk) < 20 or yk.sum() < 5 or (1 - yk).sum() < 5:
            dsel[dn] = np.full(len(VOC), np.nan); sig[dn] = np.zeros(len(VOC), bool); continue
        X = CVv.transform(texts); ntok = np.array([len(TOK.findall(s.lower())) for s in texts], float)
        Xf = (sp.diags(1.0 / np.maximum(ntok, 1.0)) @ X).tocsr()
        d, q = cohend_mw(Xf, yk); dsel[dn] = d; sig[dn] = q < 0.05
    keep = []
    for j, ng in enumerate(VOC):
        ssig = [dsel[dn][j] for dn in DS if sig[dn][j]]
        if len(ssig) >= 3 and (all(x > 0 for x in ssig) or all(x < 0 for x in ssig)):
            keep.append((ng, float(np.mean(ssig)), {dn: (dsel[dn][j] if sig[dn][j] else None) for dn in DS}))
    pos = sorted([k for k in keep if k[1] > 0], key=lambda z: -abs(z[1]))[:TOP // 2]
    neg = sorted([k for k in keep if k[1] < 0], key=lambda z: -abs(z[1]))[:TOP // 2]
    return sorted(pos + neg, key=lambda z: -z[1])   # correct-associated (positive) first

L = [r'\begin{table}[t!]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
     r'\begin{tabular}{ll|rrrr}', r'\toprule',
     r'\textbf{Model} & \textbf{N-gram} & ' + ' & '.join(r'\textbf{%s}' % d for d in DS) + r' \\']
for wi, wlabel in [(0, 'D1 -- Initial reasoning stage'), (1, 'D10 -- Final reasoning stage')]:
    L += [r'\midrule', r'\multicolumn{6}{c}{\textbf{%s}} \\' % wlabel, r'\midrule']
    for mi, (slug, lbl) in enumerate(MODELS):
        rows = select(slug, wi)
        if not rows:
            L.append(lbl + r' & \multicolumn{4}{c}{\textit{No n-gram significant in $\geq$3 benchmarks}} \\')
        else:
            L.append(r'\multirow{%d}{*}{%s}' % (len(rows), lbl))
            for ng, _, dd in rows:
                cells = ' & '.join((f'{dd[dn]:.2f}' if dd[dn] is not None else '') for dn in DS)
                L.append(r' & %s & %s \\' % (ng, cells))
        if mi < len(MODELS) - 1: L.append(r'\midrule')
    print(f'[{wlabel[:3]}] counts:', {lbl: len(select(slug, wi)) for slug, lbl in MODELS})
L += [r'\bottomrule', r'\end{tabular}',
      r"\caption{Cohen's $d$ of n-grams significant (Mann--Whitney U, FDR) with a consistent direction "
      r"in $\geq$3 benchmarks, in the first (D1) and last (D10) deciles of the reasoning trace (top %d per "
      r"model, ranked by $|d|$). Blank = not significant in that benchmark at that decile; negative = less "
      r"frequent in successful traces.}" % TOP, r'\label{tab:ngram-decili}', r'\end{table}']
open(f'{OUT}/ngram_decile_d1d10_table.tex', 'w').write('\n'.join(L))
print('\n' + '\n'.join(L))
