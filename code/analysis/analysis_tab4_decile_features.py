"""
notebooks/analysis_tab4_decile_features.py

Table 4: Profiling-UD features that differ significantly between successful and
unsuccessful traces in the first (D1) and last (D10) decile of the reasoning trace.

Each trace is split into 10 equal-width bins over its sentence sequence; within D1
and D10 every feature is averaged per trace, then compared correct vs incorrect
with a Mann-Whitney U test (BH-FDR across features within model x benchmark x
decile) and sized with Cohen's d. A feature is listed for a model when it is
significant in at least MIN_BENCH benchmarks at that decile.

Emits the full (stacked blocks, paper layout) and wide (one row per feature,
model x benchmark columns) variants.

Usage
  python code/analysis/analysis_tab4_decile_features.py --models <slugs...> --out results/tab4
"""
import argparse, os, warnings
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu, false_discovery_control
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LABELS = {'qwen3-1.7b':'Qwen3-1.7B','qwen3-4b':'Qwen3-4B','qwen3-8b':'Qwen3-8B',
          'qwen3-14b':'Qwen3-14B','qwen3-32b':'Qwen3-32B',
          'olmo-3-7b-think':'OLMo-3-7B','glm-z1-9b-0414':'GLM-Z1-9B'}
ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', default=['qwen3-1.7b','qwen3-4b','qwen3-8b',
                'olmo-3-7b-think','glm-z1-9b-0414'])
ap.add_argument('--out', default='results/tab4')
ap.add_argument('--min-bench', type=int, default=3)
ap.add_argument('--top-global', type=int, default=0,
                help='rank ALL (model, feature) pairs of a decile by |d| and keep the top N '
                     'BEFORE applying the >=min-bench significance filter; this is the '
                     '"top 20 then filter" order, which yields fewer than N rows')
ap.add_argument('--min-abs-d', type=float, default=0.0,
                help='drop features whose mean |d| over the significant benchmarks is below this')
ap.add_argument('--cap', type=int, default=0,
                help='max features per model per decile, ranked by |d| (0 = no cap)')
ap.add_argument('--split', action='store_true',
                help='write D1 and D10 as two separate tables instead of one')
ap.add_argument('--min-models', type=int, default=1,
                help='only show features recurring in at least this many models at that '
                     'decile; >1 keeps the cross-model argument of 4.2.2 and drops one-offs')
ap.add_argument('--top-per-dir', type=int, default=0,
                help='max features shown per direction, per model, per decile; '
                     'matches the rule used for the n-gram D1/D10 table (Table 5)')
A = ap.parse_args()
MODELS = [(s, LABELS.get(s, s)) for s in A.models]
OUT = A.out if os.path.isabs(A.out) else f'{ROOT}/{A.out}'; os.makedirs(OUT, exist_ok=True)
DS = ['gpqa_main','musr_murder_mysteries','strategyqa_train','bbh_selected']
DL = {'gpqa_main':'GPQA','musr_murder_mysteries':'MuSR','strategyqa_train':'Strat.QA','bbh_selected':'BBH'}
DSH = [DL[d] for d in DS]; MLB = [l for _, l in MODELS]
META = {'id','is_correct','correct_answer','predicted_answer','thinking_budget','thinking_tokens',
        'answer_entropy','answer_logprob','answer_entropy_ok','model','thinking_token_entropies',
        'sent_index','n_sentences'}
REMOVE = {l.strip() for l in open(f'{ROOT}/features_to_remove.tsv') if l.strip()}
FSHORT = {p[1]: p[0] for p in (l.rstrip('\n').split('\t')
          for l in open(f'{ROOT}/feature_names.tsv')) if len(p) >= 2}
NDEC = 10
def clean(n):
    p = n.split('_')
    for i in range(1, len(p)):
        pre, rest = '_'.join(p[:i]), '_'.join(p[i:])
        if rest.startswith(pre+'_') or rest == pre: return rest
    return n
def short(n): return FSHORT.get(n, n)
def tonum(s): return pd.to_numeric(s.map({True:1,False:0,'True':1,'False':0,1:1,0:0}), errors='coerce')
def cohen(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na-1)*a.var(ddof=1) + (nb-1)*b.var(ddof=1)) / max(na+nb-2, 1))
    return (a.mean() - b.mean()) / (sp + 1e-12)

rows = []
for slug, lbl in MODELS:
    for ds in DS:
        f_ = f'{ROOT}/data/profiled/{slug}/{ds}_sentences.parquet'
        if not os.path.isfile(f_): print(f'  !! missing sentences: {lbl}/{DL[ds]}'); continue
        cols = [c for c in pq.ParquetFile(f_).schema_arrow.names
                if c not in ('thinking_token_entropies','model','correct_answer','predicted_answer')]
        s = pd.read_parquet(f_, columns=cols).rename(columns=clean)
        s = s.loc[:, ~s.columns.duplicated()]
        feats = [c for c in s.columns if c not in META and c not in REMOVE
                 and pd.api.types.is_numeric_dtype(s[c]) and s[c].var() > 1e-6]
        cnt = s.groupby('id').sent_index.transform('max') + 1
        s['_d'] = np.minimum((NDEC * s.sent_index / cnt.clip(lower=1)).astype(int), NDEC-1)
        s = s[s._d.isin([0, NDEC-1])]                      # only D1 and D10 are needed
        B = s.groupby(['id','_d'])[feats].mean().reset_index()
        B['y'] = B.id.map(tonum(s.groupby('id').is_correct.first()))
        B = B.dropna(subset=['y'])
        for dec, name in ((0, 'D1'), (NDEC-1, 'D10')):
            g = B[B._d == dec]
            Aa, Bb = g[g.y == 1], g[g.y == 0]
            if len(Aa) < 5 or len(Bb) < 5: continue
            ps, dd = [], []
            for f in feats:
                try: ps.append(mannwhitneyu(Aa[f], Bb[f]).pvalue)
                except ValueError: ps.append(1.0)
                dd.append(cohen(Aa[f], Bb[f]))
            q = false_discovery_control(np.nan_to_num(np.array(ps), nan=1.0))
            for f, v, qq in zip(feats, dd, q):
                rows.append(dict(decile=name, model=lbl, dataset=DL[ds], feature=f,
                                 cohen_d=v, q=qq, sig=qq < .05))
    print(f'  done: {lbl}', flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/decile_feature_effects.csv', index=False)

if A.top_global:
    # top-N first, significance filter second: rank every (model, feature) pair of the
    # decile by its largest |d| across benchmarks, keep the N strongest, and only then
    # require significance in >= min_bench benchmarks. Fewer than N rows survive.
    rk = R.groupby(['decile','model','feature']).agg(
        rank_d=('cohen_d', lambda s: s.abs().max()),
        n=('sig', 'sum')).reset_index()
    keep = (rk.sort_values('rank_d', ascending=False)
              .groupby('decile', as_index=False).head(A.top_global))
    keep = keep[keep.n >= A.min_bench][['decile','model','feature','n']]
else:
    keep = R[R.sig].groupby(['decile','model','feature']).size().rename('n').reset_index()
    keep = keep[keep.n >= A.min_bench]
md = R[R.sig].groupby(['decile','model','feature']).cohen_d.apply(lambda s: s.abs().mean()).rename('absd').reset_index()
keep = keep.merge(md, on=['decile','model','feature'])
# signed mean d, to split the top-N by direction as the Table 5 generator does
sd = R[R.sig].groupby(['decile','model','feature']).cohen_d.mean().rename('mean_d').reset_index()
keep = keep.merge(sd, on=['decile','model','feature'])
if A.min_abs_d > 0:
    keep = keep[keep.absd >= A.min_abs_d]
if A.cap:
    keep = (keep.sort_values('absd', ascending=False)
                .groupby(['decile','model'], as_index=False).head(A.cap))
if A.top_per_dir:
    sel = []
    for (dec, m), g in keep.groupby(['decile','model']):
        sel.append(g[g.mean_d > 0].nlargest(A.top_per_dir, 'mean_d'))
        sel.append(g[g.mean_d < 0].nsmallest(A.top_per_dir, 'mean_d'))
    keep = pd.concat(sel, ignore_index=True) if sel else keep.iloc[:0]
if A.min_models > 1:
    nm = keep.groupby(['decile','feature']).model.nunique().rename('nm').reset_index()
    keep = keep.merge(nm, on=['decile','feature'])
    keep = keep[keep.nm >= A.min_models].drop(columns='nm')
print('\n  features significant in >= %d benchmarks:' % A.min_bench)
for dec in ['D1','D10']:
    tot = 0
    for m in MLB:
        n = int(((keep.decile == dec) & (keep.model == m)).sum()); tot += n
        print(f'    {dec:<4} {m:<12} {n}')
    print(f'    {dec:<4} {"TOTALE":<12} {tot}')

def esc(x): return x.replace('_', r'\_')
def num(v): return f'{v:.2f}'.replace('-0.', '-.').replace('0.', '.')
def cell(dec, m, d, f):
    r_ = R[(R.decile == dec) & (R.model == m) & (R.dataset == d) & (R.feature == f)]
    return num(float(r_.cohen_d.iloc[0])) if len(r_) and bool(r_.sig.iloc[0]) else ''

L = [r'\begin{table}[t!]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
     r'\begin{tabular}{ll|rrrr}', r'\toprule',
     r'\textbf{Model} & \textbf{Feature} & ' + ' & '.join(r'\textbf{%s}' % d for d in DSH) + r' \\']
for dec, title in (('D1', 'D1 -- Initial reasoning stage'), ('D10', 'D10 -- Final reasoning stage')):
    L += [r'\midrule', r'\multicolumn{6}{c}{\textbf{%s}} \\' % title, r'\midrule']
    for mi, m in enumerate(MLB):
        fs = list(keep[(keep.decile == dec) & (keep.model == m)].sort_values('absd', ascending=False).feature)
        if mi: L.append(r'\midrule')
        if not fs:
            L.append(m + r' & \multicolumn{%d}{c}{\textit{No feature significant in $\geq$%d benchmarks}} \\'
                     % (len(DSH)+1, A.min_bench)); continue
        if len(fs) == 1:
            L.append(m + ' & ' + esc(short(fs[0])) + ' & ' +
                     ' & '.join(cell(dec, m, d, fs[0]).rjust(5) for d in DSH) + r' \\'); continue
        L.append(r'\multirow{%d}{*}{%s}' % (len(fs), m))
        for f in fs:
            L.append(' & ' + esc(short(f)).ljust(20) + ' & ' +
                     ' & '.join(cell(dec, m, d, f).rjust(5) for d in DSH) + r' \\')
L += [r'\bottomrule', r'\end{tabular}',
      r"\caption{Linguistic features ranked by absolute Cohen's $d$ in the first (D1) and "
      r'last (D10) deciles of the reasoning trace, varying significantly between successful '
      r'and unsuccessful reasoning traces.}', r'\label{tab:decili-top20}', r'\end{table}']
open(f'{OUT}/table4_full.tex','w').write('\n'.join(L))
if A.split:
    for dec, title in (('D1', 'D1 -- Initial reasoning stage'),
                       ('D10', 'D10 -- Final reasoning stage')):
        S = [r'\begin{table}[t!]', r'\centering', r'\scriptsize',
             r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{ll|rrrr}', r'\toprule',
             r'\textbf{Model} & \textbf{Feature} & ' +
             ' & '.join(r'\textbf{%s}' % d for d in DSH) + r' \\', r'\midrule']
        for mi, m in enumerate(MLB):
            fs = list(keep[(keep.decile == dec) & (keep.model == m)]
                      .sort_values('absd', ascending=False).feature)
            if mi: S.append(r'\midrule')
            if not fs:
                S.append(m + r' & \multicolumn{%d}{c}{\textit{No feature significant in '
                         r'$\geq$%d benchmarks}} \\' % (len(DSH)+1, A.min_bench)); continue
            if len(fs) == 1:
                S.append(m + ' & ' + esc(short(fs[0])) + ' & ' +
                         ' & '.join(cell(dec, m, d, fs[0]).rjust(5) for d in DSH) + r' \\'); continue
            S.append(r'\multirow{%d}{*}{%s}' % (len(fs), m))
            for f in fs:
                S.append(' & ' + esc(short(f)).ljust(20) + ' & ' +
                         ' & '.join(cell(dec, m, d, f).rjust(5) for d in DSH) + r' \\')
        S += [r'\bottomrule', r'\end{tabular}',
              r"\caption{Profiling-UD features in the %s of the reasoning trace, ranked by "
              r"absolute Cohen's $d$, varying significantly between successful and unsuccessful "
              r'traces in at least %d benchmarks.}' % (title.split(' -- ')[1].lower(), A.min_bench),
              r'\label{tab:decili-%s}' % dec.lower(), r'\end{table}']
        open(f'{OUT}/table4_{dec}.tex','w').write('\n'.join(S))
        print(f'  {dec} table: {sum(1 for l in S if l.startswith(" & ") or (l[:1].isalpha() and " & " in l))} rows')
print(f'\n  full table: {sum(1 for l in L if l.startswith(" & ") or (l and l[0].isalpha() and " & " in l and "textbf" not in l))} rows')

# ---- wide: one row per feature, model x benchmark columns, one block per decile ----
BSH = {'GPQA':'G','MuSR':'M','Strat.QA':'S','BBH':'B'}
shown = [m for m in MLB if ((keep.model == m)).any()]
W = [r'\begin{table*}[t!]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{1.5pt}',
     r'\begin{tabular}{@{}l' + ('|rrrr'*len(shown)) + '@{}}', r'\toprule',
     r'\textbf{Feature} & ' + ' & '.join(
         r'\multicolumn{4}{c%s}{\textbf{%s}}' % ('|' if i < len(shown)-1 else '', m)
         for i, m in enumerate(shown)) + r' \\',
     ' & '.join([''] + [r'\textit{%s}' % BSH[d] for _ in shown for d in DSH]) + r' \\']
for dec, title in (('D1', 'D1 -- Initial reasoning stage'), ('D10', 'D10 -- Final reasoning stage')):
    W += [r'\midrule', r'\multicolumn{%d}{c}{\textbf{%s}} \\' % (1+4*len(shown), title), r'\midrule']
    fs = sorted(set(keep[keep.decile == dec].feature),
                key=lambda f: -keep[(keep.decile == dec) & (keep.feature == f)].absd.max())
    for f in fs:
        cells = [cell(dec, m, d, f) if ((keep.decile == dec) & (keep.model == m)
                 & (keep.feature == f)).any() else '' for m in shown for d in DSH]
        W.append(esc(short(f)).ljust(20) + ' & ' + ' & '.join(c.rjust(4) for c in cells) + r' \\')
W += [r'\bottomrule', r'\end{tabular}',
      r"\caption{Cohen's $d$ of Profiling-UD features in the first (D1) and last (D10) deciles "
      r'of the reasoning trace (G: GPQA, M: MuSR, S: Strat.QA, B: BBH), for features significant '
      r'in at least %d benchmarks for at least one model.}' % A.min_bench,
      r'\label{tab:decili-wide}', r'\end{table*}']
open(f'{OUT}/table4_wide.tex','w').write('\n'.join(W))
nr = sum(len(set(keep[keep.decile == d].feature)) for d in ['D1','D10'])
print(f'  wide table: {nr} rows x {4*len(shown)} numeric columns')
print(f'\n-> {OUT}/')
