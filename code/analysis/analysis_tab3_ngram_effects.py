"""
notebooks/analysis_tab3_ngram_effects.py

Table 3: Cohen's d of n-grams whose per-trace frequency differs significantly
between successful and unsuccessful traces.

Method (paper §4.2.1): n-grams lack the fixed denominator of the Profiling-UD
inventory, so a shared vocabulary is defined once over the whole corpus, keeping
every n-gram occurring in at least MIN_DF_FRAC of all traces (the paper reports
554 at 10%). Each trace is represented by the relative frequency of those n-grams;
per model and benchmark a Mann-Whitney U test with BH-FDR gives significance and
Cohen's d the magnitude. An n-gram is listed for a model when it is significant in
at least MIN_BENCH benchmarks; at most TOP_PER_DIR are shown per direction.

Emits the full (stacked blocks) and wide (one row per n-gram, model x benchmark
columns) variants, matching the layouts produced for Table 2.

Usage
  python code/analysis/analysis_tab3_ngram_effects.py --models <slugs...> --out results/tab3
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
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
ap.add_argument('--out', default='results/tab3')
ap.add_argument('--min-bench', type=int, default=3)
ap.add_argument('--min-df-frac', type=float, default=0.10)
ap.add_argument('--top-per-dir', type=int, default=8)
A = ap.parse_args()
MODELS = [(s, LABELS.get(s, s)) for s in A.models]
OUT = A.out if os.path.isabs(A.out) else f'{ROOT}/{A.out}'; os.makedirs(OUT, exist_ok=True)
DS = ['gpqa_main','musr_murder_mysteries','strategyqa_train','bbh_selected']
DL = {'gpqa_main':'GPQA','musr_murder_mysteries':'MuSR','strategyqa_train':'Strat.QA','bbh_selected':'BBH'}
DSH = [DL[d] for d in DS]
MLB = [l for _, l in MODELS]

texts, mod, dat, yv = [], [], [], []
for slug, lbl in MODELS:
    for ds in DS:
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            r = json.loads(line); t = (r.get('thinking_trace') or '').strip()
            if t:
                texts.append(t); mod.append(lbl); dat.append(DL[ds])
                yv.append(int(bool(r.get('is_correct'))))
mod, dat, yv = np.array(mod), np.array(dat), np.array(yv)
print(f'  {len(texts)} traces')

# shared vocabulary: n-grams present in >= MIN_DF_FRAC of ALL traces
cvb = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2),
                      binary=True, min_df=A.min_df_frac)
cvb.fit(texts); VOC = list(cvb.get_feature_names_out())
print(f'  shared vocabulary (>= {A.min_df_frac:.0%} of traces): {len(VOC)} n-grams')

cnt = CountVectorizer(vocabulary=VOC, token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2))
X = cnt.transform(texts).astype(float)
ntok = np.asarray(cnt.transform(texts).sum(1)).ravel()     # tokens matched in vocabulary
import re as _re
_TOK = _re.compile(r"[a-z']+")
# denominator = regex token count, matching the n-gram tokenizer; using whitespace
# tokens instead shifts every d by ~0.03
den = np.maximum(np.array([len(_TOK.findall(t.lower())) for t in texts], float), 1.0)
X = sp.diags(1.0 / den) @ X                                 # per-trace relative frequency
X = np.asarray(X.todense())

def cohen(a, b):
    na, nb = len(a), len(b)
    sp_ = np.sqrt(((na-1)*a.var(ddof=1) + (nb-1)*b.var(ddof=1)) / max(na+nb-2, 1))
    return (a.mean() - b.mean()) / (sp_ + 1e-12)

rows = []
for lbl in MLB:
    for d in DSH:
        m = (mod == lbl) & (dat == d)
        if m.sum() < 20: continue
        Xa, Xb = X[m & (yv == 1)], X[m & (yv == 0)]
        if len(Xa) < 5 or len(Xb) < 5: continue
        ps, dd = [], []
        for j in range(X.shape[1]):
            a, b = Xa[:, j], Xb[:, j]
            try: ps.append(mannwhitneyu(a, b).pvalue)
            except ValueError: ps.append(1.0)
            dd.append(cohen(a, b))
        q = false_discovery_control(np.nan_to_num(np.array(ps), nan=1.0))
        for ng, v, qq in zip(VOC, dd, q):
            rows.append(dict(model=lbl, dataset=d, ngram=ng, cohen_d=v, q=qq, sig=qq < .05))
    print(f'  done: {lbl}', flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/ngram_effects_all.csv', index=False)

keep = R[R.sig].groupby(['model','ngram']).size().rename('n_sig').reset_index()
keep = keep[keep.n_sig >= A.min_bench]
mean_d = R[R.sig].groupby(['model','ngram']).cohen_d.mean().rename('mean_d').reset_index()
keep = keep.merge(mean_d, on=['model','ngram'])
sel = {}
for m in MLB:
    k = keep[keep.model == m]
    pos = k[k.mean_d > 0].nlargest(A.top_per_dir, 'mean_d')
    neg = k[k.mean_d < 0].nsmallest(A.top_per_dir, 'mean_d')
    sel[m] = list(pos.sort_values('mean_d', ascending=False).ngram) + \
             list(neg.sort_values('mean_d', ascending=False).ngram)
print('\n  n-grams shown per model (<= %d per direction):' % A.top_per_dir)
for m in MLB: print(f'    {m:<12} {len(sel[m])}')

def esc(x): return x.replace('_', r'\_').replace('&', r'\&').replace("'", "'")
def num(v): return f'{v:.2f}'.replace('-0.', '-.').replace('0.', '.')
def cell(m, d, ng):
    r_ = R[(R.model == m) & (R.dataset == d) & (R.ngram == ng)]
    return num(float(r_.cohen_d.iloc[0])) if len(r_) and bool(r_.sig.iloc[0]) else ''

# ---- full (stacked blocks, paper layout) ----
L = [r'\begin{table}[t!]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
     r'\begin{tabular}{ll|rrrr}', r'\toprule',
     r'\textbf{Model} & \textbf{N-gram} & ' + ' & '.join(r'\textbf{%s}' % d for d in DSH) + r' \\',
     r'\midrule']
for mi, m in enumerate(MLB):
    if mi: L.append(r'\midrule')
    if not sel[m]:
        L.append(m + r' & \multicolumn{%d}{c}{\textit{No n-gram significant in $\geq$%d benchmarks}} \\'
                 % (len(DSH)+1, A.min_bench)); continue
    L.append(r'\multirow{%d}{*}{%s}' % (len(sel[m]), m))
    for ng in sel[m]:
        L.append(' & ' + esc(ng).ljust(20) + ' & ' +
                 ' & '.join(cell(m, d, ng).rjust(5) for d in DSH) + r' \\')
L += [r'\bottomrule', r'\end{tabular}',
      r"\caption{Cohen's $d$ of n-grams whose per-trace frequency differs significantly "
      r'between successful and unsuccessful reasoning traces per model '
      r'(top %d per direction shown).}' % A.top_per_dir,
      r'\label{tab:effect-size-ngram}', r'\end{table}']
open(f'{OUT}/table3_full.tex','w').write('\n'.join(L))
print(f'  full table: {sum(1 for l in L if l.startswith(" & "))} n-gram rows')

# ---- wide (one row per n-gram, model x benchmark columns) ----
allng = sorted({ng for m in MLB for ng in sel[m]},
               key=lambda n: (-R[(R.ngram == n) & R.sig].cohen_d.mean(), n))
shown = [m for m in MLB if sel[m]]
empty = [m for m in MLB if not sel[m]]
BSH = {'GPQA':'G','MuSR':'M','Strat.QA':'S','BBH':'B'}
W = [r'\begin{table*}[t!]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{1.5pt}',
     r'\begin{tabular}{@{}l' + ('|rrrr'*len(shown)) + '@{}}', r'\toprule',
     r'\textbf{N-gram} & ' + ' & '.join(
         r'\multicolumn{4}{c%s}{\textbf{%s}}' % ('|' if i < len(shown)-1 else '', m)
         for i, m in enumerate(shown)) + r' \\',
     ' & '.join([''] + [r'\textit{%s}' % BSH[d] for _ in shown for d in DSH]) + r' \\',
     r'\midrule']
for ng in allng:
    cells = [cell(m, d, ng) if ng in sel[m] else '' for m in shown for d in DSH]
    W.append(esc(ng).ljust(20) + ' & ' + ' & '.join(c.rjust(4) for c in cells) + r' \\')
note = (' No n-gram reaches significance in $\\geq$%d benchmarks for %s.'
        % (A.min_bench, ', '.join(empty))) if empty else ''
W += [r'\bottomrule', r'\end{tabular}',
      r"\caption{Cohen's $d$ of n-grams whose per-trace frequency differs significantly "
      r'between successful and unsuccessful traces, per model and benchmark '
      r'(G: GPQA, M: MuSR, S: Strat.QA, B: BBH); top %d per direction per model.%s}'
      % (A.top_per_dir, note),
      r'\label{tab:effect-size-ngram-wide}', r'\end{table*}']
open(f'{OUT}/table3_wide.tex','w').write('\n'.join(W))
EM = 7.0
def w(t, b=False):
    return sum(EM*(0.50 if c.isdigit() else 0.33 if c == '-' else 0.25 if c == '.'
                   else 0.28 if c == ' ' else 0.44) for c in t) * (1.06 if b else 1.0)
wl = max(max(w(n) for n in allng), w('N-gram', True))
print(f'  wide table: {len(allng)} rows x {4*len(shown)} numeric columns')
print(f'    width estimate: {wl + 4*len(shown)*(w("-.67") + 3.0):.0f}pt  (textwidth 455pt)')
print(f'\n-> {OUT}/')
