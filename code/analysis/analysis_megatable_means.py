"""
notebooks/analysis_megatable_means.py

Appendix "mega table" of ACTUAL mean ProfilingUD feature values.
Rows = all P-UD features, ordered by (pooled) model eta^2 (descending).
Columns = dataset x model (multicolumn). Cell = mean value of that feature for
that model on that dataset.

Outputs (results/model_analysis/):
  megatable_pud.csv              full table, 2-row header (dataset, model) + eta2 col
  megatable_pud_wide.tex         single multicolumn longtable (LANDSCAPE, \\tiny)
  megatable_pud_by_dataset.tex   fallback: 4 per-dataset longtables (portrait), same order

Usage
-----
  OMP_NUM_THREADS=3 python code/analysis/analysis_megatable_means.py
"""
import os, re
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA = f'{ROOT}/results/model_analysis'                     # source data (fingerprint pipeline)
OUT = f'{ROOT}/results/appendix_megatables'                 # dedicated output dir for these tables
os.makedirs(OUT, exist_ok=True)
MODELS = [('qwen3-1.7b', 'Qwen3-1.7B'), ('qwen3-4b', 'Qwen3-4B'), ('qwen3-8b', 'Qwen3-8B'),
          ('olmo-3-7b-think', 'OLMo-3-7B'), ('glm-z1-9b-0414', 'GLM-Z1-9B')]
MSHORT = {'Qwen3-1.7B': '1.7B', 'Qwen3-4B': '4B', 'Qwen3-8B': '8B', 'OLMo-3-7B': 'OLMo', 'GLM-Z1-9B': 'GLM'}
DS = ['gpqa_main', 'musr_murder_mysteries', 'strategyqa_train', 'bbh_selected']
DL = {'gpqa_main': 'GPQA', 'musr_murder_mysteries': 'MuSR', 'strategyqa_train': 'StratQA', 'bbh_selected': 'BBH'}
MLBL = [l for _, l in MODELS]; DSHORT = [DL[d] for d in DS]
META = {'id', 'is_correct', 'correct_answer', 'predicted_answer', 'thinking_budget', 'thinking_tokens',
        'answer_entropy', 'answer_logprob', 'answer_entropy_ok', 'model', 'thinking_token_entropies'}
REMOVE = {l.strip() for l in open(f'{ROOT}/features_to_remove.tsv') if l.strip()}
FSHORT = {p[1]: p[0] for p in (l.rstrip('\n').split('\t') for l in open(f'{ROOT}/feature_names.tsv')) if len(p) >= 2}
def short(n): return FSHORT.get(n, n)
def clean(n):
    p = n.split('_')
    for i in range(1, len(p)):
        pre, rest = '_'.join(p[:i]), '_'.join(p[i:])
        if rest.startswith(pre + '_') or rest == pre: return rest
    return n

def eta2_model(F, mod):
    g = F.mean(0); idx = np.array([MLBL.index(m) for m in mod])
    G = sp.csr_matrix((np.ones(len(mod)), (idx, np.arange(len(mod)))), shape=(len(MLBL), len(mod)))
    nm = np.asarray(G.sum(1)).ravel(); mean_m = (G @ F) / nm[:, None]
    SSm = ((mean_m - g) ** 2 * nm[:, None]).sum(0); SSt = np.maximum(((F - g) ** 2).sum(0), 1e-12)
    return np.asarray(SSm / SSt).ravel()

# ---- load P-UD feature values -> long ----
frames, fsets = [], []
for slug, lbl in MODELS:
    for ds in DS:
        d = pd.read_csv(f'{ROOT}/data/profiled/{slug}/{ds}_full.csv',
                        usecols=lambda c: c not in ('thinking_token_entropies', 'model')).rename(columns=lambda c: clean(c))
        f = [c for c in d.columns if c not in META and c not in REMOVE and pd.api.types.is_numeric_dtype(d[c]) and d[c].var() > 1e-6]
        fsets.append(set(f)); sub = d[f].copy(); sub['model'] = lbl; sub['dataset'] = DL[ds]; frames.append(sub)
FE = sorted(set.intersection(*fsets)); long = pd.concat(frames, ignore_index=True)
e2 = dict(zip(FE, eta2_model(long[FE].values, long.model.values)))         # pooled (single wide-table order)
order = sorted(FE, key=lambda f: -e2[f])
e2_ds, order_ds = {}, {}                                                    # within-dataset eta^2 + own order
for dn in DSHORT:
    s = long[long.dataset == dn]
    e2_ds[dn] = dict(zip(FE, eta2_model(s[FE].values, s.model.values)))
    order_ds[dn] = sorted(FE, key=lambda f: -e2_ds[dn][f])
means = long.groupby(['model', 'dataset'])[FE].mean()
print(f'{len(FE)} features | {len(MLBL)} models x {len(DSHORT)} datasets = {len(MLBL)*len(DSHORT)} value columns')

# ---- mega CSV (multiindex columns): pooled order; per-dataset eta^2 + model means ----
col_tuples, col_data = [('', 'eta2_pooled')], [[round(e2[f], 4) for f in order]]
for ds in DSHORT:
    col_tuples.append((ds, 'eta2')); col_data.append([round(e2_ds[ds][f], 4) for f in order])
    for m in MLBL:
        col_tuples.append((ds, m)); col_data.append([means.loc[(m, ds), f] for f in order])
mega = pd.DataFrame({i: col_data[i] for i in range(len(col_data))}, index=[short(f) for f in order])
mega.columns = pd.MultiIndex.from_tuples(col_tuples, names=['dataset', 'model'])
mega.index.name = 'feature'
mega.to_csv(f'{OUT}/megatable_pud.csv')

# ---- per-dataset CSVs (readable): within-dataset eta^2 order, eta2 + per-model means ----
for ds in DSHORT:
    df = pd.DataFrame({'eta2': [round(e2_ds[ds][f], 4) for f in order_ds[ds]],
                       **{m: [means.loc[(m, ds), f] for f in order_ds[ds]] for m in MLBL}},
                      index=[short(f) for f in order_ds[ds]])
    df.index.name = 'feature'
    df.to_csv(f'{OUT}/megatable_pud_{ds.replace(".", "")}.csv')

# ---- formatting helpers ----
def fmt(v):
    a = abs(v)
    return f'{v:.0f}' if a >= 100 else f'{v:.1f}' if a >= 10 else f'{v:.2f}' if a >= 1 else f'{v:.3f}'
def esc(s): return re.sub(r'([_%&#])', r'\\\1', s)

# ---- WIDE multicolumn longtable (landscape) ----
grp = 'r' * len(MLBL)
colspec = 'l r ' + ' '.join([grp for _ in DSHORT])
mrow = ' & '.join(r'\multicolumn{%d}{c}{\textbf{%s}}' % (len(MLBL), ds) for ds in DSHORT)
cmids = ' '.join(r'\cmidrule(lr){%d-%d}' % (3 + i * len(MLBL), 2 + (i + 1) * len(MLBL)) for i in range(len(DSHORT)))
subrow = ' & '.join(MSHORT[m] for m in MLBL)
subhdr = r'\textbf{Feature} & $\eta^2$ & ' + ' & '.join([subrow for _ in DSHORT]) + r' \\'
ncw = 2 + len(MLBL) * len(DSHORT)
cap_w = (r'\caption{Mean ProfilingUD feature values per model and dataset, all %d features '
         r'ordered by pooled model $\eta^2$.}\label{tab:megatable-pud}\\' % len(FE))
head = [r'% ACL two-column: wide table -> one-column landscape. Requires \usepackage{longtable,booktabs,pdflscape}.',
        r'% Placed in a \onecolumn region so longtable compiles; caption is at the BOTTOM (\endlastfoot).',
        r'\onecolumn', r'\begin{landscape}\footnotesize', r'\begin{longtable}{%s}' % colspec,
        r'\toprule', ' & & ' + mrow + r' \\', cmids, subhdr, r'\midrule', r'\endfirsthead',
        r'\toprule', ' & & ' + mrow + r' \\', cmids, subhdr, r'\midrule', r'\endhead',
        r'\midrule \multicolumn{%d}{r}{\emph{(continues)}}\\' % ncw, r'\endfoot',
        r'\bottomrule', cap_w, r'\endlastfoot']
for f in order:
    row = [esc(short(f)), f'{e2[f]:.3f}'] + [fmt(means.loc[(m, ds), f]) for ds in DSHORT for m in MLBL]
    head.append(' & '.join(row) + r' \\')
head += [r'\end{longtable}', r'\end{landscape}', r'\twocolumn']
open(f'{OUT}/megatable_pud_wide.tex', 'w').write('\n'.join(head))

# ---- fallback: per-dataset longtables (portrait) ----
hdr = r'\textbf{Feature} & $\eta^2$ & ' + ' & '.join(r'\textbf{%s}' % MSHORT[m] for m in MLBL) + r' \\'
ncd = 2 + len(MLBL)
P = [r'% ACL two-column: longtable needs one-column mode. Requires \usepackage{longtable,booktabs}.',
     r'% This \onecolumn region hosts the 4 tables; captions are at the BOTTOM (\endlastfoot). \twocolumn resumes after.',
     r'\onecolumn']
for ds in DSHORT:
    cap = (r'\caption{Mean ProfilingUD feature values on %s (all features, ordered by within-dataset model '
           r'$\eta^2$).}\label{tab:means-%s}\\' % (ds, ds.replace('.', '').lower()))
    P += [r'\begin{longtable}{l r %s}' % ('r' * len(MLBL)),
          r'\toprule', hdr, r'\midrule', r'\endfirsthead',
          r'\toprule', hdr, r'\midrule', r'\endhead',
          r'\midrule \multicolumn{%d}{r}{\emph{(continues)}}\\' % ncd, r'\endfoot',
          r'\bottomrule', cap, r'\endlastfoot']
    for f in order_ds[ds]:
        P.append(esc(short(f)) + ' & ' + f'{e2_ds[ds][f]:.3f}' + ' & ' + ' & '.join(fmt(means.loc[(m, ds), f]) for m in MLBL) + r' \\')
    P += [r'\end{longtable}', '']
P += [r'\twocolumn']
open(f'{OUT}/megatable_pud_by_dataset.tex', 'w').write('\n'.join(P))

print(f'Saved -> {OUT}/megatable_pud.csv')
print(f'Saved -> {OUT}/megatable_pud_wide.tex  (landscape, {2 + len(MLBL)*len(DSHORT)} cols)')
print(f'Saved -> {OUT}/megatable_pud_by_dataset.tex  (4 tables x {2 + len(MLBL)} cols)')
