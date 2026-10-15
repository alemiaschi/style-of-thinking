"""
notebooks/analysis_tab2_dotplot.py

Dot-plot rendering of Table 2: Profiling-UD features that differ significantly
between successful and unsuccessful traces.

Encoding
  dot area  -> |Cohen's d|   (magnitude)
  dot hue   -> sign of d     (diverging blue<->red, neutral grey at zero)
  empty     -> not significant in that model x benchmark

Blue/red rather than the green/red first considered: green vs red separate by only
dE 5.7 under deuteranopia (threshold 8), i.e. indistinguishable for ~5% of male
readers, while blue vs red separate by 22.2. It also matches the colour scheme
already used by the fingerprint heatmaps.

Reads the effect sizes produced by analysis_tab2_effect_sizes.py.

Usage
  python code/analysis/analysis_tab2_dotplot.py --csv results/tab2/effect_sizes_all.csv \
      --out results/tab2 --layout grouped --width 6.3
"""
import argparse, os, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--csv', default='results/tab2/effect_sizes_all.csv')
ap.add_argument('--out', default='results/tab2')
ap.add_argument('--min-bench', type=int, default=3)
ap.add_argument('--width', type=float, default=6.3, help='final width in inches')
ap.add_argument('--key', default='feature', choices=['feature', 'ngram'],
                help='row entity: ProfilingUD features (Table 2) or n-grams (Table 3)')
ap.add_argument('--tag', default='table2', help='output filename stem')
ap.add_argument('--top-features', type=int, default=0,
                help='keep only the top N rows; 0 = all (default: mirror the table)')
ap.add_argument('--section', default=None,
                help="column that splits the plot into stacked blocks (e.g. 'decile' for "
                     'Tables 4 and 5, which have a D1 and a D10 section)')
ap.add_argument('--top-global', type=int, default=0,
                help='rank all (model, entity) pairs of a section by |d| and keep the top N '
                     'BEFORE the >=min-bench filter (the "top 20 then filter" rule); '
                     'fewer than N rows survive')
ap.add_argument('--cap', type=int, default=0,
                help='per model (and per section), keep the N rows with the largest |d| - '
                     "the Table 4 generator's rule")
ap.add_argument('--gap', type=float, default=1.0,
                help='blank x-units between model groups (lower = narrower plot)')
ap.add_argument('--dot-max', type=float, default=34.0,
                help='area in pt^2 of the largest dot; shrink it when packing tightly')
ap.add_argument('--abbrev-benchmarks', action='store_true',
                help='label benchmarks G/M/S/B instead of spelling them out; the full '
                     'names fit because the labels are rotated')
ap.add_argument('--short-models', action='store_true',
                help='abbreviate model names (needed below ~4in of width)')
ap.add_argument('--top-per-dir', type=int, default=0,
                help='per model, keep the N strongest rows per direction - the same cap '
                     'the Table 3 generator applies, so figure and table show the same rows')
ap.add_argument('--layout', default='grouped', choices=['grouped', 'facet'],
                help='grouped: one panel, columns are model x benchmark; '
                     'facet: one panel per benchmark, columns are models')
A = ap.parse_args()
OUT = A.out if os.path.isabs(A.out) else f'{ROOT}/{A.out}'; os.makedirs(OUT, exist_ok=True)
CSV = A.csv if os.path.isabs(A.csv) else f'{ROOT}/{A.csv}'
FSHORT = {p[1]: p[0] for p in (l.rstrip('\n').split('\t')
          for l in open(f'{ROOT}/feature_names.tsv')) if len(p) >= 2}
def short(n):
    # n-grams are already readable; only UD feature names need the short-name map
    return n if A.key == 'ngram' else FSHORT.get(n, n)

R = pd.read_csv(CSV).rename(columns={A.key: 'feature'})
MLB = list(dict.fromkeys(R.model))
DSH = list(dict.fromkeys(R.dataset))
keep = R[R.sig].groupby(['model', 'feature']).size().rename('n').reset_index()
keep = keep[keep.n >= A.min_bench]
# order by how many models share the feature first, magnitude second: the rows that
# carry the cross-model argument then sit at the top instead of sparse strong ones
_nm = keep.groupby('feature').model.nunique()
feats = sorted(set(keep.feature),
               key=lambda f: (-int(_nm.get(f, 0)),
                              -R[(R.feature == f) & R.sig].cohen_d.abs().mean()))
SEC = sorted(set(R[A.section])) if A.section else [None]
if A.top_global:
    # top-N first, significance filter second
    gb = ([A.section, 'model', 'feature'] if A.section else ['model', 'feature'])
    rk = R.groupby(gb).agg(rank_d=('cohen_d', lambda z: z.abs().max()),
                           n=('sig', 'sum'), mean_d=('cohen_d', 'mean'),
                           absd=('cohen_d', lambda z: z.abs().mean())).reset_index()
    sec_key = [A.section] if A.section else []
    rk = (rk.sort_values('rank_d', ascending=False)
            .groupby(sec_key, as_index=False).head(A.top_global) if sec_key
          else rk.nlargest(A.top_global, 'rank_d'))
    keep = rk[rk.n >= A.min_bench]
    feats = [f for f in feats if f in set(keep.feature)]
if A.section:
    SEC = [x for x in ['D1', 'D10'] if x in set(R[A.section])] or SEC
if A.section and not A.top_global:
    base = R[R.sig].groupby([A.section, 'model', 'feature']).agg(
        n=('cohen_d', 'size'), absd=('cohen_d', lambda z: z.abs().mean()),
        mean_d=('cohen_d', 'mean')).reset_index()
    keep = base[base.n >= A.min_bench]
if A.cap:
    grp = ([A.section, 'model'] if A.section else ['model'])
    if 'absd' not in keep.columns:
        md = R[R.sig].groupby(['model', 'feature']).cohen_d.apply(
            lambda z: z.abs().mean()).rename('absd').reset_index()
        keep = keep.merge(md, on=['model', 'feature'])
    keep = keep.sort_values('absd', ascending=False).groupby(grp, as_index=False).head(A.cap)
if A.top_per_dir:
    # replicate the table's own selection so the figure shows exactly its rows.
    # With --section, keep already carries mean_d from the section aggregation;
    # merging again would produce mean_d_x / mean_d_y.
    if 'mean_d' not in keep.columns:
        md = R[R.sig].groupby(['model', 'feature']).cohen_d.mean().rename('mean_d').reset_index()
        keep = keep.merge(md, on=['model', 'feature'])
    grp = ([A.section, 'model'] if A.section else ['model'])
    sel = []
    for _, g in keep.groupby(grp):
        sel.append(g[g.mean_d > 0].nlargest(A.top_per_dir, 'mean_d'))
        sel.append(g[g.mean_d < 0].nsmallest(A.top_per_dir, 'mean_d'))
    keep = pd.concat(sel, ignore_index=True)
    feats = [f for f in feats if f in set(keep.feature)]
if A.top_features:
    feats = feats[:A.top_features]
    keep = keep[keep.feature.isin(feats)]
shown = [m for m in MLB if (keep.model == m).any()]
empty = [m for m in MLB if m not in shown]
print(f'{len(feats)} features x {len(shown)} models x {len(DSH)} benchmarks')

# diverging ramp: two hues, neutral grey midpoint (never a hue at the middle)
# blue at the POSITIVE end so the sign reads as intended: blue = more frequent in
# successful traces, red = more frequent in unsuccessful ones. Neutral grey midpoint.
CMAP = LinearSegmentedColormap.from_list('rd_gy_bu',
        ['#b2182b', '#e08b7d', '#e8e6e1', '#7fb0d3', '#2166ac'])
LIM = float(np.nanpercentile(R[R.sig].cohen_d.abs(), 98))
NORM = TwoSlopeNorm(vcenter=0, vmin=-LIM, vmax=LIM)
SMAX = A.dot_max                              # area in pt^2 for |d| == LIM

def dot(ax, x, y, d):
    s = SMAX * min(abs(d) / LIM, 1.25)
    ax.scatter(x, y, s=max(s, 1.2), c=[CMAP(NORM(d))], marker='o',
               linewidths=.25, edgecolors='white', zorder=3)

def frame(ax, yl, xticks, xlabels, title, fs):
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([short(f) for f in feats] if yl else [], fontsize=fs,
                       fontfamily='monospace')
    ax.set_xticks(xticks); ax.set_xticklabels(xlabels, fontsize=fs + .4, rotation=90)
    ax.set_ylim(len(feats) - .5, -.5)
    ax.grid(axis='y', color='#e9e9e6', lw=.3, zorder=0)
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=fs + 1.6, pad=3)

def legend(fig, fs):
    """Two separate legends: matplotlib fills a multi-column legend column-major,
    so a single ncol=3 box interleaves the size keys with the colour keys."""
    narrow = A.width < 4.2
    sizes = [0.2, 0.4, 0.6]
    hs = [Line2D([], [], marker='o', ls='', markersize=np.sqrt(SMAX * s / LIM),
                 markerfacecolor='#9a9a96', markeredgecolor='white', markeredgewidth=.25,
                 label=f'|d| = {s:.1f}') for s in sizes]
    lbl = (('higher in correct', 'higher in incorrect') if narrow else
           ('higher in successful traces', 'higher in unsuccessful traces'))
    hc = [Line2D([], [], marker='o', ls='', markersize=np.sqrt(SMAX * .6 / LIM),
                 markerfacecolor=c, markeredgecolor='white', markeredgewidth=.25, label=l)
          for c, l in ((CMAP(NORM(LIM)), lbl[0]), (CMAP(NORM(-LIM)), lbl[1]))]
    # Place the legends just below the x tick labels instead of guessing an offset:
    # measure where the labels actually end (figure coords) and anchor from there.
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    # the bottom axes carries the tick labels; with stacked sections fig.axes[0] is
    # the top one and its labels are empty, which put the legend mid-figure
    axb = fig.axes[-1]
    low = min((t.get_window_extent(r).y0 for t in axb.get_xticklabels() if t.get_text()),
              default=axb.get_window_extent(r).y0)
    y0 = fig.transFigure.inverted().transform((0, low))[1] - .012
    dy = .040 if narrow else .036
    l1 = fig.legend(handles=hs, fontsize=fs, frameon=False, loc='upper center', ncol=3,
                    bbox_to_anchor=(.5, y0), columnspacing=1.0, handletextpad=.25,
                    borderpad=.1, labelspacing=.2)
    fig.add_artist(l1)
    fig.legend(handles=hc, fontsize=fs, frameon=False, loc='upper center', ncol=2,
               bbox_to_anchor=(.5, y0 - dy), columnspacing=1.0, handletextpad=.25,
               borderpad=.1, labelspacing=.2)

def save(fig, tag):
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w0, h0 = fig.get_size_inches()
    fig.set_size_inches(w0 * A.width / bb.width, h0 * A.width / bb.width)
    for e in ('pdf', 'png'):
        fig.savefig(f'{OUT}/{tag}.{e}', dpi=400, bbox_inches='tight', pad_inches=.015)
    fig.canvas.draw(); f2 = fig.get_tightbbox(fig.canvas.get_renderer())
    plt.close(); print(f'  {tag}: {f2.width:.2f} x {f2.height:.2f} in')

_ABB = {'GPQA': 'G', 'MuSR': 'M', 'StratQA': 'S', 'Strat.QA': 'S', 'BBH': 'B'}
BSH = _ABB if A.abbrev_benchmarks else {}
if A.layout == 'grouped':
    # one block per section (Tables 4/5 have D1 and D10); a single block otherwise
    rows_per = {sec: [f for f in feats
                      if ((keep[A.section] == sec) & (keep.feature == f)).any()] if A.section
                     else feats for sec in SEC}
    nrow = sum(len(v) for v in rows_per.values())
    hr = [max(len(rows_per[s_]), 1) for s_ in SEC]
    fig, axs = plt.subplots(len(SEC), 1, figsize=(A.width, .105 * nrow + 1.25 + .18 * len(SEC)),
                            squeeze=False, height_ratios=hr)
    for si, sec in enumerate(SEC):
        ax = axs[si][0]; rws = rows_per[sec]
        xt, xl = [], []
        for mi, m in enumerate(shown):
            for di, d in enumerate(DSH):
                x = mi * (len(DSH) + A.gap) + di
                if si == len(SEC) - 1: xt.append(x); xl.append(BSH.get(d, d))
                for fi, f in enumerate(rws):
                    q = R[(R.model == m) & (R.dataset == d) & (R.feature == f)]
                    if A.section: q = q[q[A.section] == sec]
                    ok = ((keep.model == m) & (keep.feature == f) &
                          ((keep[A.section] == sec) if A.section else True)).any()
                    if len(q) and bool(q.sig.iloc[0]) and ok:
                        dot(ax, x, fi, float(q.cohen_d.iloc[0]))
            if mi < len(shown) - 1:
                ax.axvline(mi * (len(DSH) + A.gap) + len(DSH) - 1 + (1 + A.gap) / 2,
                           color='#d8d8d4', lw=.5, zorder=1)
            if si == 0:
                lab = (m.replace('Qwen3-', '').replace('-3-7B', '').replace('-Z1-9B', '')
                       if A.short_models else m)
                ax.text(mi * (len(DSH) + A.gap) + (len(DSH) - 1) / 2, -1.1, lab,
                        ha='center', va='bottom', fontsize=4.8 if A.short_models else 5.2)
        ax.set_yticks(range(len(rws)))
        ax.set_yticklabels([short(f) for f in rws], fontsize=4.6 if A.key == 'feature' else 5.0,
                           fontfamily='monospace')
        ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=5.0, rotation=90)
        ax.set_ylim(len(rws) - .5, -.5 if si else -1.3)
        ax.set_xlim(-.8, (len(shown) - 1) * (len(DSH) + A.gap) + len(DSH) - .4)
        ax.grid(axis='y', color='#e9e9e6', lw=.3, zorder=0)
        ax.tick_params(length=0, pad=1.5)
        for sp in ax.spines.values(): sp.set_visible(False)
        if A.section:
            ax.set_ylabel(sec, fontsize=5.8, fontweight='bold', labelpad=2)
    fig.subplots_adjust(hspace=.10)
    legend(fig, 4.8)
    save(fig, f'{A.tag}_dotplot_grouped')
else:
    fig, axes = plt.subplots(1, len(DSH), figsize=(A.width, .105 * len(feats) + 1.05),
                             sharey=True)
    for di, (ax, d) in enumerate(zip(np.atleast_1d(axes), DSH)):
        for mi, m in enumerate(shown):
            for fi, f in enumerate(feats):
                r = R[(R.model == m) & (R.dataset == d) & (R.feature == f)]
                if len(r) and bool(r.sig.iloc[0]) and ((keep.model == m) & (keep.feature == f)).any():
                    dot(ax, mi, fi, float(r.cohen_d.iloc[0]))
        frame(ax, di == 0, range(len(shown)),
              [m.replace('Qwen3-', '').replace('-3-7B', '').replace('-Z1-9B', '') for m in shown],
              d, 4.6)
        ax.set_xlim(-.7, len(shown) - .3)
    fig.subplots_adjust(wspace=.12)
    legend(fig, 4.8)
    save(fig, f'{A.tag}_dotplot_facet')
if empty: print(f'  models with nothing to show: {", ".join(empty)}')
