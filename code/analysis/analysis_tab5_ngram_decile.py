"""
notebooks/analysis_tab5_ngram_decile.py

Table 5: Cohen's d of n-grams whose per-decile frequency differs significantly
between successful and unsuccessful traces, in the first (D1) and last (D10) decile.

Same shared-vocabulary logic as Table 3 (n-grams in >= MIN_DF_FRAC of all traces),
applied within each decile: each trace is split into 10 equal-width bins over its
sentence sequence, the n-gram frequencies of D1 and D10 are taken per trace, and
correct vs incorrect are compared per model and benchmark (Mann-Whitney + BH-FDR).

Writes a tidy CSV with the same schema as the Table 4 effects file, so the dot-plot
script renders it with --section decile.

Usage
  python code/analysis/analysis_tab5_ngram_decile.py --models <slugs...> --out results/tab5
"""
import argparse, json, os, re, warnings
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, false_discovery_control
from sklearn.feature_extraction.text import CountVectorizer
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LABELS = {'qwen3-1.7b':'Qwen3-1.7B','qwen3-4b':'Qwen3-4B','qwen3-8b':'Qwen3-8B',
          'qwen3-14b':'Qwen3-14B','qwen3-32b':'Qwen3-32B',
          'olmo-3-7b-think':'OLMo-3-7B','glm-z1-9b-0414':'GLM-Z1-9B'}
ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', default=list(LABELS))
ap.add_argument('--out', default='results/tab5')
ap.add_argument('--min-df-frac', type=float, default=0.05)
A = ap.parse_args()
MODELS = [(s, LABELS.get(s, s)) for s in A.models]
OUT = A.out if os.path.isabs(A.out) else f'{ROOT}/{A.out}'; os.makedirs(OUT, exist_ok=True)
DS = ['gpqa_main','musr_murder_mysteries','strategyqa_train','bbh_selected']
DL = {'gpqa_main':'GPQA','musr_murder_mysteries':'MuSR',
      'strategyqa_train':'Strat.QA','bbh_selected':'BBH'}
NDEC = 10
SENT = re.compile(r'(?<=[.!?])\s+')
TOK = re.compile(r"[a-z']+")

texts, meta = [], []
for slug, lbl in MODELS:
    for ds in DS:
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            r = json.loads(line); t = (r.get('thinking_trace') or '').strip()
            if t: texts.append(t); meta.append((lbl, DL[ds], int(bool(r.get('is_correct')))))
print(f'  {len(texts)} traces', flush=True)
cvb = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2),
                      binary=True, min_df=A.min_df_frac)
cvb.fit(texts); VOC = list(cvb.get_feature_names_out())
print(f'  shared vocabulary: {len(VOC)} n-grams', flush=True)
cnt = CountVectorizer(vocabulary=VOC, token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1, 2))

# D1 and D10 text of every trace
d1, d10 = [], []
for t in texts:
    ss = [x for x in SENT.split(t) if x.strip()] or [t]
    b = np.minimum((NDEC * np.arange(len(ss)) / len(ss)).astype(int), NDEC - 1)
    d1.append(' '.join(s for s, bb in zip(ss, b) if bb == 0))
    d10.append(' '.join(s for s, bb in zip(ss, b) if bb == NDEC - 1))

def cohen(a, b):
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / max(len(a)+len(b)-2, 1))
    return (a.mean() - b.mean()) / (sp + 1e-12)

rows = []
for dec_name, chunks in (('D1', d1), ('D10', d10)):
    X = cnt.transform(chunks).toarray().astype(float)
    den = np.maximum(np.array([len(TOK.findall(c.lower())) for c in chunks], float), 1.0)
    X = X / den[:, None]
    for lbl in [l for _, l in MODELS]:
        for dsl in [DL[d] for d in DS]:
            idx = [i for i, (m, dd, _) in enumerate(meta) if m == lbl and dd == dsl]
            if not idx: continue
            y = np.array([meta[i][2] for i in idx]); Xi = X[idx]
            Aa, Bb = Xi[y == 1], Xi[y == 0]
            if len(Aa) < 5 or len(Bb) < 5: continue
            ps, dd_ = [], []
            for j in range(Xi.shape[1]):
                try: ps.append(mannwhitneyu(Aa[:, j], Bb[:, j]).pvalue)
                except ValueError: ps.append(1.0)
                dd_.append(cohen(Aa[:, j], Bb[:, j]))
            q = false_discovery_control(np.nan_to_num(np.array(ps), nan=1.0))
            for ng, v, qq in zip(VOC, dd_, q):
                rows.append(dict(decile=dec_name, model=lbl, dataset=dsl, ngram=ng,
                                 cohen_d=v, q=qq, sig=qq < .05))
        print(f'  {dec_name} done: {lbl}', flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/ngram_decile_effects.csv', index=False)
k = R[R.sig].groupby(['decile','model','ngram']).size().rename('n').reset_index()
k = k[k.n >= 3]
print('\n  n-grams significant in >= 3 benchmarks:')
for dec in ['D1','D10']:
    for _, m in MODELS:
        print(f'    {dec:<4} {m:<12} {int(((k.decile==dec)&(k.model==m)).sum())}')
print(f'\n-> {OUT}/ngram_decile_effects.csv')
