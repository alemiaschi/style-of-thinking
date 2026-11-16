"""
notebooks/analysis_fig3_direction.py

Direction-split version of the decile significance figure: at each decile, how much
of the significant signal points to successful reasoning and how much to unsuccessful
reasoning.

Diverging layout: the share of features (or n-grams) significantly higher in
successful traces is drawn above the zero line, the share higher in unsuccessful
traces below it. Total height is the overall percentage of the existing figure, so
the two are directly comparable; the split is the new information.

Reads results/fig3_decile/decile_significance.csv, which carries pct_pos / pct_neg
alongside pct_sig (analysis_fig3_decile_combined.py).

Usage
  python code/analysis/analysis_fig3_direction.py --out results/fig3_decile --width 3.01
"""
import argparse, os, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--csv', default='results/fig3_decile/decile_significance.csv')
ap.add_argument('--out', default='results/fig3_decile')
ap.add_argument('--width', type=float, default=3.01)
ap.add_argument('--facet', default='none', choices=['none', 'benchmark', 'model'],
                help='none: pool everything; benchmark/model: one column of panels each')
ap.add_argument('--tag', default=None, help='output filename stem')
A = ap.parse_args()
OUT = A.out if os.path.isabs(A.out) else f'{ROOT}/{A.out}'; os.makedirs(OUT, exist_ok=True)
T = pd.read_csv(A.csv if os.path.isabs(A.csv) else f'{ROOT}/{A.csv}')
VIEWS = [v for v in ['UD-P', 'Lex-P'] if v in set(T.view)]
NDEC = int(T.decile.max())
POS, NEG = '#2166ac', '#b2182b'          # same diverging pair as the dot plots

def panel(ax, sub, fs, ylab, title, annotate, xlab):
    g = sub.groupby('decile')[['pct_pos', 'pct_neg']].mean().reindex(range(1, NDEC + 1))
    x = g.index.values
    ax.bar(x, g.pct_pos.values, color=POS, width=.68, lw=0, label='higher in successful')
    ax.bar(x, -g.pct_neg.values, color=NEG, width=.68, lw=0, label='higher in unsuccessful')
    ax.axhline(0, color='#555', lw=.6, zorder=3)
    if annotate:
        share = 100 * g.pct_pos / (g.pct_pos + g.pct_neg)
        for xi, s_, h in zip(x, share.values, g.pct_pos.values):
            if np.isfinite(s_):
                ax.text(xi, h + .9, f'{s_:.0f}', ha='center', va='bottom',
                        fontsize=fs - 1.2, color=POS)
    ax.set_xticks([1, 3, 5, 7, 9] if not annotate else list(x))
    ax.set_xticklabels([1, 3, 5, 7, 9] if not annotate else list(x), fontsize=fs - .4)
    ax.tick_params(axis='x', length=0, pad=2)
    ax.tick_params(axis='y', labelsize=fs - .4, length=2, pad=1.5)
    if ylab: ax.set_ylabel(ylab, fontsize=fs)
    if title: ax.set_title(title, fontsize=fs + .6, pad=2.5)
    if xlab: ax.set_xlabel('Decile', fontsize=fs)
    ax.grid(axis='y', color='#eeeeec', lw=.3, zorder=0)
    for sp in ('top', 'right', 'bottom'): ax.spines[sp].set_visible(False)
    ax.spines['left'].set_linewidth(.4)
    hi = (g.pct_pos.max() or 1) * (1.55 if annotate else 1.25)
    ax.set_ylim(-(g.pct_neg.max() or 1) * 1.12, hi)
    # The axis is signed only to separate the two directions, so it is labelled with
    # absolute values. Panels whose range is small (MuSR) need a decimal, otherwise
    # rounding to integers prints several ticks as '0'.
    rng = ax.get_ylim()[1] - ax.get_ylim()[0]
    dec = 1 if rng < 8 else 0
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _, d=dec: f'{abs(t):.{d}f}'))

if A.facet == 'none':
    cols, width, fs, ann = [None], A.width, 6.0, True
else:
    key = 'dataset' if A.facet == 'benchmark' else 'model'
    order = (['GPQA', 'MuSR', 'StratQA', 'BBH'] if A.facet == 'benchmark' else
             ['Qwen3-1.7B', 'Qwen3-4B', 'Qwen3-8B', 'Qwen3-14B', 'Qwen3-32B',
              'OLMo-3-7B', 'GLM-Z1-9B'])
    cols = [c for c in order if c in set(T[key])]
    width, fs, ann = 6.3, 5.2, False

fig, axes = plt.subplots(len(VIEWS), len(cols), squeeze=False, sharex=True,
                         figsize=(width, 1.35 * len(VIEWS) + .55))
for vi, v in enumerate(VIEWS):
    for ci, c in enumerate(cols):
        sub = T[T.view == v]
        if c is not None: sub = sub[sub[key] == c]
        lab = (c.replace('Qwen3-', '') if A.facet == 'model' else c) if vi == 0 else None
        panel(axes[vi][ci], sub, fs, f'% sig. {v}' if ci == 0 else None, lab, ann,
              vi == len(VIEWS) - 1 and ci == len(cols) // 2)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, fontsize=fs - 1.0, frameon=False, loc='upper center', ncol=2,
           bbox_to_anchor=(.5, 1.0), columnspacing=1.2, handlelength=1.1, handletextpad=.4)
fig.subplots_adjust(hspace=.22, wspace=.30, top=.88)
fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
w0, h0 = fig.get_size_inches(); fig.set_size_inches(w0 * width / bb.width, h0 * width / bb.width)
tag = A.tag or f'fig3_direction{"" if A.facet == "none" else "_by_" + A.facet}'
for e in ('pdf', 'png'):
    fig.savefig(f'{OUT}/{tag}.{e}', dpi=400, bbox_inches='tight', pad_inches=.015)
fig.canvas.draw(); f2 = fig.get_tightbbox(fig.canvas.get_renderer())
print(f'  {tag}: {f2.width:.2f} x {f2.height:.2f} in')
for v in VIEWS:
    for c in cols:
        sub = T[T.view == v]
        if c is not None: sub = sub[sub[key] == c]
        g = sub.groupby('decile')[['pct_pos', 'pct_neg']].mean()
        sh = 100 * g.pct_pos / (g.pct_pos + g.pct_neg)
        nm = c or 'all'
        print(f'    {v:<6} {nm:<12} share positive  D1={sh.get(1, float("nan")):.0f}%  '
              f'D2-D9={sh.loc[2:9].mean():.0f}%  D10={sh.get(10, float("nan")):.0f}%')
