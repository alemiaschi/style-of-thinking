"""
notebooks/analysis_tab2_effect_sizes.py

Table 2: Cohen's d of Profiling-UD features that differ significantly between
successful and unsuccessful traces, for features significant in >= MIN_BENCH of the
four benchmarks (paper uses 3).

Method (paper §3.3): per model and benchmark, Mann-Whitney U on each UD-P feature
(correct vs incorrect) with Benjamini-Hochberg FDR applied across features within
that model x benchmark; Cohen's d gives the magnitude. A feature is listed for a
model when it is significant in at least MIN_BENCH benchmarks; the cell is blank
where it is not significant in that benchmark.

Emits both the full LaTeX table and a compact variant (one row per feature, one
column per model, holding the mean d over the benchmarks where it is significant).

Usage
  python code/analysis/analysis_tab2_effect_sizes.py --models <slugs...> --out results/tab2
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, false_discovery_control
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LABELS = {'qwen3-1.7b':'Qwen3-1.7B','qwen3-4b':'Qwen3-4B','qwen3-8b':'Qwen3-8B',
          'qwen3-14b':'Qwen3-14B','qwen3-32b':'Qwen3-32B',
          'olmo-3-7b-think':'OLMo-3-7B','glm-z1-9b-0414':'GLM-Z1-9B'}
ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', default=['qwen3-1.7b','qwen3-4b','qwen3-8b',
                'olmo-3-7b-think','glm-z1-9b-0414'])
ap.add_argument('--out', default='results/tab2')
ap.add_argument('--min-bench', type=int, default=3)
A = ap.parse_args()
MODELS = [(s, LABELS.get(s, s)) for s in A.models]
OUT = A.out if os.path.isabs(A.out) else f'{ROOT}/{A.out}'; os.makedirs(OUT, exist_ok=True)
DS = ['gpqa_main','musr_murder_mysteries','strategyqa_train','bbh_selected']
DL = {'gpqa_main':'GPQA','musr_murder_mysteries':'MuSR','strategyqa_train':'Strat.QA','bbh_selected':'BBH'}
META = {'id','is_correct','correct_answer','predicted_answer','thinking_budget','thinking_tokens',
        'answer_entropy','answer_logprob','answer_entropy_ok','model','thinking_token_entropies'}
REMOVE = {l.strip() for l in open(f'{ROOT}/features_to_remove.tsv') if l.strip()}
FSHORT = {p[1]: p[0] for p in (l.rstrip('\n').split('\t')
          for l in open(f'{ROOT}/feature_names.tsv')) if len(p) >= 2}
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
        d = pd.read_csv(f'{ROOT}/data/profiled/{slug}/{ds}_full.csv',
                        usecols=lambda c: c not in ('thinking_token_entropies','model')).rename(columns=clean)
        d = d.loc[:, ~d.columns.duplicated()]
        feats = [c for c in d.columns if c not in META and c not in REMOVE
                 and pd.api.types.is_numeric_dtype(d[c]) and d[c].var() > 1e-6]
        y = tonum(d.is_correct)
        A_, B_ = d[y == 1], d[y == 0]
        if len(A_) < 5 or len(B_) < 5: continue
        ps, ds_ = [], []
        for f in feats:
            try: ps.append(mannwhitneyu(A_[f], B_[f]).pvalue)
            except ValueError: ps.append(1.0)
            ds_.append(cohen(A_[f], B_[f]))
        q = false_discovery_control(np.nan_to_num(np.array(ps), nan=1.0))
        for f, dd, qq in zip(feats, ds_, q):
            rows.append(dict(model=lbl, dataset=DL[ds], feature=f, cohen_d=dd, q=qq, sig=qq < .05))
    print(f'  done: {lbl}', flush=True)
R = pd.DataFrame(rows)
R.to_csv(f'{OUT}/effect_sizes_all.csv', index=False)

# features significant in >= MIN_BENCH benchmarks, per model
keep = (R[R.sig].groupby(['model','feature']).size().rename('n_sig').reset_index())
keep = keep[keep.n_sig >= A.min_bench]
print(f'\n  features significant in >= {A.min_bench} benchmarks, per model:')
for _, l in MODELS:
    print(f'    {l:<12} {int((keep.model == l).sum())}')

ORDER = ['n_chars','n_tokens','n_sentences','tokens_per_sent','char_per_tok']
def sortkey(f):
    s_ = short(f)
    pre = ['n_','tokens','char','ttr','upos','lexical','aux','verb','dep','subj','obj','subord','princ','avg','max']
    for i, p_ in enumerate(pre):
        if s_.startswith(p_): return (i, s_)
    return (len(pre), s_)

def esc(x): return x.replace('_', r'\_').replace('+', '+')
DSH = [DL[d] for d in DS]
lines = [r'\begin{table}[t!]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{tabular}{ll|rrrr}', r'\toprule',
         r'\textbf{Model} & \textbf{Feature} & ' + ' & '.join(r'\textbf{%s}' % d for d in DSH) + r' \\',
         r'\midrule']
for mi, (_, lbl) in enumerate(MODELS):
    fs = sorted(keep[keep.model == lbl].feature, key=sortkey)
    if mi: lines.append(r'\midrule')
    if not fs:
        lines.append(lbl + r' & \multicolumn{%d}{c}{\textit{No feature significant in $\geq$%d benchmarks}} \\'
                     % (len(DSH)+1, A.min_bench)); continue
    lines.append(r'\multirow{%d}{*}{%s}' % (len(fs), lbl))
    for f in fs:
        cells = []
        for d in DSH:
            r_ = R[(R.model == lbl) & (R.dataset == d) & (R.feature == f)]
            cells.append(f'{float(r_.cohen_d.iloc[0]):.2f}' if len(r_) and bool(r_.sig.iloc[0]) else '')
        lines.append(' & ' + esc(short(f)).ljust(20) + ' & ' + ' & '.join(c.rjust(5) for c in cells) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}',
          r"\caption{Cohen's $d$ values of Profiling-UD features that vary significantly "
          r'between successful and unsuccessful reasoning traces.}',
          r'\label{tab:effect-size-ud}', r'\end{table}']
open(f'{OUT}/table2_full.tex','w').write('\n'.join(lines))
print(f'  full table: {sum(1 for l in lines if l.startswith(" & "))} feature rows')

# ---- compact variant: features as rows, models as columns -------------------
# Width matters: the ACL column is 221pt and the naive layout overflows it. Four
# reductions, none of which costs information:
#   @{} drops the outer padding, tabcolsep 2pt tightens the gutters, leading zeros
#   are stripped (-.67 reads the same as -0.67), and a model column that is empty
#   throughout is moved to the caption rather than occupying width.
allf = sorted(set(keep.feature), key=sortkey)
MLB = [l for _, l in MODELS]
cells_by_model = {m: {f: (R[(R.model == m) & (R.feature == f) & R.sig].cohen_d.mean()
                          if ((keep.model == m) & (keep.feature == f)).any() else None)
                      for f in allf} for m in MLB}
empty = [m for m in MLB if all(v is None for v in cells_by_model[m].values())]
shown = [m for m in MLB if m not in empty]
def hdr(m):
    return m.replace('Qwen3-', '').replace('OLMo-3-7B', 'OLMo').replace('GLM-Z1-9B', 'GLM')
def num(v):
    # strip the leading zero (-.67 reads the same as -0.67 and saves a character
    # per cell); keep a plain hyphen, NOT '--', which LaTeX sets as an en-dash
    return '' if v is None else f'{v:.2f}'.replace('-0.', '-.').replace('0.', '.')
cl = [r'\begin{table}[t!]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{2pt}',
      r'\begin{tabular}{@{}l' + 'r'*len(shown) + '@{}}', r'\toprule',
      r'\textbf{Feature} & ' + ' & '.join(r'\textbf{%s}' % hdr(m) for m in shown) + r' \\',
      r'\midrule']
for f in allf:
    cl.append(esc(short(f)).ljust(18) + ' & ' +
              ' & '.join(num(cells_by_model[m][f]).rjust(5) for m in shown) + r' \\')
note = ''
if empty:
    note = (' No feature reaches significance in $\\geq$%d benchmarks for %s.'
            % (A.min_bench, ', '.join(empty)))
cl += [r'\bottomrule', r'\end{tabular}',
       r"\caption{Mean Cohen's $d$ across the benchmarks where the feature is significant "
       r'(blank: significant in fewer than %d benchmarks for that model).%s}' % (A.min_bench, note),
       r'\label{tab:effect-size-ud-compact}', r'\end{table}']
open(f'{OUT}/table2_compact.tex','w').write('\n'.join(cl))

# width estimate from Times metrics at \scriptsize (7pt); no LaTeX here to compile with
EM = 7.0
def w(txt, bold=False):
    tot = 0.0
    for ch in txt:
        tot += EM * (0.50 if ch.isdigit() else 0.33 if ch == '-' else 0.25 if ch == '.'
                     else 0.50 if ch == '_' else 0.44)
    return tot * (1.06 if bold else 1.0)
wlab = max([w(short(f))] + [w('Feature', True)] for f in allf) if False else max(
    max(w(short(f)) for f in allf), w('Feature', True))
wcols = [max(w(hdr(m), True), max((w(num(cells_by_model[m][f])) for f in allf), default=0)) for m in shown]
total = wlab + sum(wcols) + 2 * 2.0 * len(shown)     # tabcolsep 2pt between columns
print(f'  compact width estimate: {total:.0f}pt  (ACL column 221pt)'
      f"  {'OK' if total < 221 else 'STILL OVERFLOWS'}")
print(f'    longest label: {max(allf, key=lambda f: w(short(f)))} ({wlab:.0f}pt)')
if empty: print(f'    empty columns moved to caption: {", ".join(empty)}')
print(f'  compact table: {len(allf)} feature rows x {len(MLB)} models')
# ---- wide variant: one row per feature, columns grouped model x benchmark ----
# Keeps every per-benchmark value (unlike the compact variant, which averaged them
# away) while collapsing the seven stacked model blocks of the full table into one
# row per feature: 26 rows instead of 58. Needs the two-column table* environment.
BSH = {'GPQA': 'G', 'MuSR': 'M', 'Strat.QA': 'S', 'BBH': 'B'}
wide_models = [m for m in MLB if m not in empty]
wl = [r'\begin{table*}[t!]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{1.5pt}',
      r'\begin{tabular}{@{}l' + ('|rrrr' * len(wide_models)) + '@{}}', r'\toprule',
      r'\textbf{Feature} & ' +
      ' & '.join(r'\multicolumn{4}{c%s}{\textbf{%s}}' % ('|' if i < len(wide_models)-1 else '', m)
                 for i, m in enumerate(wide_models)) + r' \\',
      ' & '.join([''] + [r'\textit{%s}' % BSH[d] for _ in wide_models for d in DSH]) + r' \\',
      r'\midrule']
for f in allf:
    cells = []
    for m in wide_models:
        for d in DSH:
            r_ = R[(R.model == m) & (R.dataset == d) & (R.feature == f)]
            ok = len(r_) and bool(r_.sig.iloc[0]) and ((keep.model == m) & (keep.feature == f)).any()
            cells.append(num(float(r_.cohen_d.iloc[0])) if ok else '')
    wl.append(esc(short(f)).ljust(18) + ' & ' + ' & '.join(c.rjust(4) for c in cells) + r' \\')
wl += [r'\bottomrule', r'\end{tabular}',
       r"\caption{Cohen's $d$ of Profiling-UD features that differ significantly between "
       r'successful and unsuccessful traces, per model and benchmark '
       r'(G: GPQA, M: MuSR, S: Strat.QA, B: BBH). A feature is listed when it is significant '
       r'in at least %d benchmarks for at least one model; blank cells are not significant.%s}'
       % (A.min_bench, note),
       r'\label{tab:effect-size-ud-wide}', r'\end{table*}']
open(f'{OUT}/table2_wide.tex','w').write('\n'.join(wl))
ncol = 4 * len(wide_models)
wwide = wlab + ncol * (w('-.67') + 2 * 1.5)
print(f'  wide table: {len(allf)} rows x {ncol} numeric columns')
print(f'    width estimate: {wwide:.0f}pt  (ACL textwidth 455pt)'
      f"  {'OK' if wwide < 455 else 'OVERFLOWS'}")

print(f'\n-> {OUT}/')
