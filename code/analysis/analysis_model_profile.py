"""
notebooks/analysis_model_profile.py

Descriptive overview of the LINGUISTIC PROFILE OF REASONING across models
(independent of correctness). Every model ran the same 4 datasets, so dataset is
a shared factor we control for; the question is how the profile differs by MODEL
and how it moves across the Qwen size ladder (1.7B -> 4B -> 8B).

Control: z-score each feature WITHIN dataset, then pool -> removes the large
task/topic differences, leaving model differences in comparable units. Length /
verbosity features are KEPT here (a model's elaboration is an interesting axis).

Analyses
--------
1. Model fingerprint heatmap  (rows=features, cols=models, cell=mean dataset-z value)
   -> full (all features) + compact (top-K most model-discriminative).
2. Variance partition per feature: how much variance is explained by MODEL vs
   DATASET (two-way ANOVA eta^2 on RAW values) -> ranks features + scatter that
   separates model-driven from task-driven features. This eta^2_model is the
   selection rule for the compact fingerprint.

Outputs -> results/tables/
  model_profile_fingerprint.csv            feature x model mean dataset-z value
  model_profile_variance_partition.csv     feature, eta2_model, eta2_dataset, eta2_resid
  model_profile_fingerprint_full.{png,pdf}
  model_profile_fingerprint_compact.{png,pdf}
  model_profile_variance_scatter.{png,pdf}

Usage
-----
  OMP_NUM_THREADS=3 python code/analysis/analysis_model_profile.py
"""
import json
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODELS = [('qwen3-1.7b', 'Qwen3-1.7B'), ('qwen3-4b', 'Qwen3-4B'), ('qwen3-8b', 'Qwen3-8B'),
          ('olmo-3-7b-think', 'OLMo-3-7B'), ('glm-z1-9b-0414', 'GLM-Z1-9B')]
DS = ['gpqa_main', 'musr_murder_mysteries', 'strategyqa_train', 'bbh_selected']
DL = {'gpqa_main': 'GPQA', 'musr_murder_mysteries': 'MuSR',
      'strategyqa_train': 'StratQA', 'bbh_selected': 'BBH'}
# non-feature / meta columns to drop (length features are intentionally KEPT)
META = {'id', 'is_correct', 'correct_answer', 'predicted_answer', 'thinking_budget',
        'thinking_tokens', 'answer_entropy', 'answer_logprob', 'answer_entropy_ok',
        'model', 'thinking_token_entropies'}
TOPK = 22

def clean(n):
    p = n.split('_')
    for i in range(1, len(p)):
        pre, rest = '_'.join(p[:i]), '_'.join(p[i:])
        if rest.startswith(pre + '_') or rest == pre:
            return rest
    return n
REMOVE = {l.strip() for l in open(f'{ROOT}/features_to_remove.tsv') if l.strip()}


def load_long():
    frames, fsets = [], []
    for slug, lbl in MODELS:
        for ds in DS:
            d = pd.read_csv(f'{ROOT}/data/profiled/{slug}/{ds}_full.csv',
                            usecols=lambda c: c not in ('thinking_token_entropies', 'model')).rename(columns=lambda c: clean(c))
            feats = [c for c in d.columns if c not in META and c not in REMOVE
                     and pd.api.types.is_numeric_dtype(d[c]) and d[c].var() > 1e-6]
            fsets.append(set(feats))
            sub = d[feats].copy(); sub['model'] = lbl; sub['dataset'] = DL[ds]
            frames.append(sub)
    common = sorted(set.intersection(*fsets))
    long = pd.concat(frames, ignore_index=True)[common + ['model', 'dataset']]
    return long, common


long, feats = load_long()
print(f'{len(long)} traces, {len(feats)} features, {len(MODELS)} models x {len(DS)} datasets')

# ---- dataset-controlled fingerprint: z within dataset, then mean per model ----
z = long.copy()
for f in feats:
    z[f] = long.groupby('dataset')[f].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
MLBL = [lbl for _, lbl in MODELS]
fp = z.groupby('model')[feats].mean().T[MLBL]        # rows=features, cols=models
fp.to_csv(f'{ROOT}/results/tables/model_profile_fingerprint.csv')

# ---- variance partition (RAW values): eta^2 model vs dataset ----
rows = []
for f in feats:
    dd = long[[f, 'model', 'dataset']].rename(columns={f: 'y'})
    aov = anova_lm(smf.ols('y ~ C(model) + C(dataset)', data=dd).fit(), typ=2)
    ss = aov['sum_sq']; tot = ss.sum()
    rows.append({'feature': f,
                 'eta2_model': ss['C(model)'] / tot,
                 'eta2_dataset': ss['C(dataset)'] / tot,
                 'eta2_resid': ss['Residual'] / tot})
vp = pd.DataFrame(rows).sort_values('eta2_model', ascending=False).reset_index(drop=True)
vp.to_csv(f'{ROOT}/results/tables/model_profile_variance_partition.csv', index=False)
print('\nTop 12 MODEL-discriminative features (eta^2_model):')
print(vp.head(12)[['feature', 'eta2_model', 'eta2_dataset']].to_string(index=False))

order = vp.feature.tolist()          # features ordered by model-discriminativeness


def model_accuracy():
    acc = {}
    for slug, lbl in MODELS:
        a = [np.mean([json.loads(l)['is_correct']
                      for l in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl')]) for ds in DS]
        acc[lbl] = float(np.mean(a))
    return acc
ACC = model_accuracy()


def heatmap(features, path, title, annotate, height_per=0.12,
            width=None, cellf=4.2, yf=None, titlef=7.0, summary=None):
    M = fp.loc[features].values
    lim = np.nanpercentile(np.abs(M), 98)
    W = width if width else (0.5 * len(MLBL) + 2.6)
    nf, ns = len(features), (len(summary) if summary else 0)
    fig, ax = plt.subplots(figsize=(W, height_per * (nf + ns + 0.8) + 0.6))
    ax.imshow(M, cmap='RdBu_r', aspect='auto', extent=(-0.5, len(MLBL) - 0.5, nf - 0.5, -0.5),
              norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
    if annotate:
        for i in range(nf):
            for j in range(len(MLBL)):
                ax.text(j, i, f'{M[i,j]:+.1f}', ha='center', va='center', fontsize=cellf,
                        color='white' if abs(M[i, j]) > 0.6 * lim else '#111')
    yt, ytl = list(range(nf)), list(features)
    if summary:
        base = nf - 0.5 + 0.7
        ax.axhline(nf - 0.5 + 0.15, color='#333', lw=0.6)
        for k, (lab, vals, fmt) in enumerate(summary):
            yy = base + k
            for j, m in enumerate(MLBL):
                ax.text(j, yy, fmt.format(vals[m]), ha='center', va='center', fontsize=cellf, color='#111')
            yt.append(yy); ytl.append(lab)
        ax.set_ylim(base + ns - 0.5 + 0.3, -0.5)
    ax.set_xticks(range(len(MLBL))); ax.set_xticklabels(MLBL, fontsize=5.6, rotation=30, ha='right')
    ax.set_yticks(yt); ax.set_yticklabels(ytl, fontsize=(yf or (4.6 if annotate else 3.6)), fontfamily='monospace')
    ax.tick_params(length=0, pad=1)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=titlef, pad=4)
    for ext in ('png', 'pdf'):
        fig.savefig(path + '.' + ext, dpi=300, bbox_inches='tight')
    plt.close()


heatmap(order, f'{ROOT}/results/tables/model_profile_fingerprint_full',
        'Reasoning profile across models — all features',
        annotate=False, height_per=0.10)
meanabs_top = fp.loc[order[:TOPK]].abs().mean(axis=0)
meanabs_all = fp.abs().mean(axis=0)
heatmap(order[:TOPK], f'{ROOT}/results/tables/model_profile_fingerprint_compact',
        f'Most model-discriminative profile features (top {TOPK})',
        annotate=True, height_per=0.155, width=3.15, cellf=4.0, yf=4.6, titlef=6.6,
        summary=[('mean|z| (top22)', meanabs_top, '{:.2f}'),
                 ('mean|z| (all)', meanabs_all, '{:.2f}'),
                 ('accuracy', ACC, '{:.2f}')])

# ---- variance partition, two views ----
# (a) grouped horizontal bar for the top-K features: model vs dataset eta^2
top = vp.head(TOPK).iloc[::-1]
y = np.arange(len(top)); h = 0.4
fig, ax = plt.subplots(figsize=(4.6, 0.28 * len(top) + 0.9))
ax.barh(y + h / 2, top.eta2_model, height=h, color='#C62828', label='MODEL  (model-driven)')
ax.barh(y - h / 2, top.eta2_dataset, height=h, color='#1565C0', label='DATASET (task-driven)')
ax.set_yticks(y); ax.set_yticklabels(top.feature, fontsize=5.6, fontfamily='monospace')
ax.set_xlabel('variance explained  $\\eta^2$', fontsize=8)
ax.set_title(f'Model- vs task-driven variance — top {TOPK} model-discriminative features',
             fontsize=8, pad=5)
ax.legend(fontsize=6.5, frameon=False, loc='lower right')
ax.tick_params(labelsize=6.5, length=2)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for ext in ('png', 'pdf'):
    fig.savefig(f'{ROOT}/results/tables/model_profile_variance_bar.{ext}', dpi=200, bbox_inches='tight')
plt.close()

# (b) all-features cloud (decluttered): shows model eta^2 << dataset eta^2 everywhere
fig, ax = plt.subplots(figsize=(4.0, 3.6))
ax.scatter(vp.eta2_dataset, vp.eta2_model, s=13, c='#aaa', alpha=0.6, edgecolor='none')
ax.scatter(vp.head(TOPK).eta2_dataset, vp.head(TOPK).eta2_model, s=20, c='#C62828', edgecolor='none',
           label=f'top {TOPK} by model $\\eta^2$')
mx = vp.eta2_dataset.max() * 1.08
ax.plot([0, mx], [0, mx], ls=':', lw=0.6, color='#ccc')
ax.set_xlim(-0.01, mx); ax.set_ylim(-0.005, vp.eta2_model.max() * 1.2)
ax.set_xlabel('DATASET (task-driven)  $\\eta^2$', fontsize=8)
ax.set_ylabel('MODEL (model-driven)  $\\eta^2$', fontsize=8)
ax.set_title('All 124 features: model effect $\\ll$ task effect', fontsize=8.5)
ax.legend(fontsize=6.5, frameon=False, loc='upper right')
ax.tick_params(labelsize=7)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for ext in ('png', 'pdf'):
    fig.savefig(f'{ROOT}/results/tables/model_profile_variance_scatter.{ext}', dpi=200, bbox_inches='tight')
plt.close()
print('\nSaved -> results/tables/model_profile_{fingerprint.csv, variance_partition.csv, '
      'fingerprint_full, fingerprint_compact, variance_scatter}')
