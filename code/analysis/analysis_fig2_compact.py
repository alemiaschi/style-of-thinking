"""
notebooks/analysis_fig2_compact.py

Compact variants of Figure 2 (combined UD-P / Lex-P distinctiveness heatmaps) sized
to ACL \textwidth (6.3in) so LaTeX does NOT rescale them and shrink the fonts.

The 7-model version of the original layout is 8.19in wide: included at \textwidth it
is scaled to 77%, dropping cell text to ~2.8pt. Here the figure is drawn at final
size instead, and the per-cell numbers are dropped (a shared colourbar replaces
them); only the mean|z| summary row keeps numbers, since the text cites it.

Variants
  A  colour-only, 10 features/panel, shared colourbar      (closest to the original)
  B  colour-only, 8 features/panel                          (shorter)
  C  colour + numbers, 8 features/panel, 2-decimal stripped (keeps values, tightest)

Usage
  python code/analysis/analysis_fig2_compact.py --models <slugs...> --out results/fig2_compact
"""
import argparse, os, re, json, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LABELS = {'qwen3-1.7b':'Qwen3-1.7B','qwen3-4b':'Qwen3-4B','qwen3-8b':'Qwen3-8B',
          'qwen3-14b':'Qwen3-14B','qwen3-32b':'Qwen3-32B',
          'olmo-3-7b-think':'OLMo-3-7B','glm-z1-9b-0414':'GLM-Z1-9B'}
ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', default=['qwen3-1.7b','qwen3-4b','qwen3-8b',
                'qwen3-14b','qwen3-32b','olmo-3-7b-think','glm-z1-9b-0414'])
ap.add_argument('--out', default='results/fig2_compact')
ap.add_argument('--width', type=float, default=6.3, help='final width in inches (ACL textwidth)')
A = ap.parse_args()
MODELS = [(s, LABELS.get(s, s)) for s in A.models]
OUT = A.out if os.path.isabs(A.out) else f'{ROOT}/{A.out}'; os.makedirs(OUT, exist_ok=True)
DS = ['gpqa_main','musr_murder_mysteries','strategyqa_train','bbh_selected']
DL = {'gpqa_main':'GPQA','musr_murder_mysteries':'MuSR','strategyqa_train':'StratQA','bbh_selected':'BBH'}
MLBL = [l for _, l in MODELS]; DSHORT = [DL[d] for d in DS]
META = {'id','is_correct','correct_answer','predicted_answer','thinking_budget','thinking_tokens',
        'answer_entropy','answer_logprob','answer_entropy_ok','model','thinking_token_entropies'}
REMOVE = {l.strip() for l in open(f'{ROOT}/features_to_remove.tsv') if l.strip()}
FSHORT = {p[1]: p[0] for p in (l.rstrip('\n').split('\t')
          for l in open(f'{ROOT}/feature_names.tsv')) if len(p) >= 2}
TOK = re.compile(r"[a-z']+")
def clean(n):
    p = n.split('_')
    for i in range(1, len(p)):
        pre, rest = '_'.join(p[:i]), '_'.join(p[i:])
        if rest.startswith(pre+'_') or rest == pre: return rest
    return n
def short(n): return FSHORT.get(n, n)
def z(s): return (s - s.mean()) / (s.std(ddof=0) + 1e-12)
def eta2(F, mod):
    g = F.mean(0); idx = np.array([MLBL.index(m) for m in mod])
    G = sp.csr_matrix((np.ones(len(mod)), (idx, np.arange(len(mod)))), shape=(len(MLBL), len(mod)))
    nm = np.asarray(G.sum(1)).ravel(); mean_m = (G @ F) / nm[:, None]
    SSm = ((mean_m - g)**2 * nm[:, None]).sum(0)
    SSt = np.maximum(((F - g)**2).sum(0), 1e-12)
    return np.asarray(SSm / SSt).ravel()
def eta2_sp(X, mod):
    N = X.shape[0]; idx = np.array([MLBL.index(x) for x in mod])
    G = sp.csr_matrix((np.ones(N), (idx, np.arange(N))), shape=(len(MLBL), N))
    nm = np.asarray(G.sum(1)).ravel(); g = np.asarray(X.mean(0)).ravel()
    mean_m = (G @ X).toarray() / nm[:, None]
    SSm = ((mean_m - g)**2 * nm[:, None]).sum(0)
    SSt = np.maximum(np.asarray(X.multiply(X).sum(0)).ravel() - N*g**2, 1e-12)
    return SSm / SSt

# ---- load UD-P ----
frames, fsets = [], []
for slug, lbl in MODELS:
    for ds in DS:
        d = pd.read_csv(f'{ROOT}/data/profiled/{slug}/{ds}_full.csv',
                        usecols=lambda c: c not in ('thinking_token_entropies','model')).rename(columns=clean)
        d = d.loc[:, ~d.columns.duplicated()]
        f = [c for c in d.columns if c not in META and c not in REMOVE
             and pd.api.types.is_numeric_dtype(d[c]) and d[c].var() > 1e-6]
        fsets.append(set(f))
        sub = d[f].copy(); sub['model'] = lbl; sub['dataset'] = DL[ds]; frames.append(sub)
FE = sorted(set.intersection(*fsets)); long = pd.concat(frames, ignore_index=True)
fp_ds = {}
for ds in DSHORT:
    s = long[long.dataset == ds]; Z = s[FE].apply(z); Z['model'] = s.model.values
    fp_ds[ds] = Z.groupby('model')[FE].mean().T[MLBL]
# ---- load Lex-P ----
texts, lmod, ldat, ntok = [], [], [], []
for slug, lbl in MODELS:
    for ds in DS:
        for line in open(f'{ROOT}/data/traces/{slug}/{ds}.jsonl', encoding='utf-8'):
            t = json.loads(line).get('thinking_trace', '').strip()
            if t: texts.append(t); lmod.append(lbl); ldat.append(DL[ds]); ntok.append(len(TOK.findall(t.lower())))
lmod, ldat, ntok = np.array(lmod), np.array(ldat), np.array(ntok, float)
cv = CountVectorizer(token_pattern=r"[a-z']+", lowercase=True, ngram_range=(1,2), min_df=20, max_df=0.9)
Xc = cv.fit_transform(texts); voc = np.array(cv.get_feature_names_out())
Xb = (Xc > 0).astype(int)
keep = sum((np.asarray(Xb[ldat == d].sum(0)).ravel() >= 5).astype(int) for d in DSHORT) >= 3
Xc, voc = Xc[:, keep], voc[keep]
Xf = (sp.diags(1.0/np.maximum(ntok,1.0)) @ Xc).tocsr()
fpl_ds = {}
for ds in DSHORT:
    dm = ldat == ds; Xd = Xf[dm]
    mu = np.asarray(Xd.mean(0)).ravel()
    sd = np.sqrt(np.maximum(np.asarray(Xd.multiply(Xd).mean(0)).ravel() - mu**2, 1e-12))
    idx = np.array([MLBL.index(x) for x in lmod[dm]])
    G = sp.csr_matrix((np.ones(dm.sum()), (idx, np.arange(dm.sum()))), shape=(len(MLBL), dm.sum()))
    fpl_ds[ds] = pd.DataFrame((((G @ Xd).toarray()/np.asarray(G.sum(1)) - mu)/sd).T, index=voc, columns=MLBL)
print(f'{len(texts)} traces | UD-P {len(FE)} | Lex-P {len(voc)}')
top_p = {ds: list(np.array(FE)[np.argsort(-eta2(long[long.dataset==ds][FE].values,
         long[long.dataset==ds].model.values))]) for ds in DSHORT}
top_l = {ds: list(voc[np.argsort(-eta2_sp(Xf[ldat==ds], lmod[ldat==ds]))]) for ds in DSHORT}
dist_p = {(m,ds): float(fp_ds[ds][m].abs().mean()) for m in MLBL for ds in DSHORT}
dist_l = {(m,ds): float(fpl_ds[ds][m].abs().mean()) for m in MLBL for ds in DSHORT}

def block(sf, FPD, TOP, DIST, title, k, numbers, cellf, yfont):
    lim = np.nanpercentile(np.abs(np.concatenate(
        [FPD[ds].loc[TOP[ds][:k]].values.ravel() for ds in DSHORT])), 98)
    axes = sf.subplots(2, 2)
    im = None
    for i, ds in enumerate(DSHORT):
        ax = axes[i//2][i%2]; feats = TOP[ds][:k]; M = FPD[ds].loc[feats].values
        im = ax.imshow(M, cmap='RdBu_r', aspect='auto',
                       norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
        if numbers:
            for r in range(len(feats)):
                for c in range(len(MLBL)):
                    v = M[r, c]
                    ax.text(c, r, f'{v:+.2f}'.replace('0.', '.'), ha='center', va='center',
                            fontsize=cellf, color='white' if abs(v) > .6*lim else '#111')
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([short(f) for f in feats], fontsize=yfont, fontfamily='monospace')
        # mean|z| row, printed just under the panel. Leading zero stripped so the
        # seven values fit at a legible size; the row label goes on whichever side
        # the tick labels are NOT, or it overprints the numbers.
        yrow = len(feats)-0.5+0.8
        for c, m in enumerate(MLBL):
            ax.text(c, yrow, f'{DIST[(m,ds)]:.3f}'.lstrip('0'), ha='center', va='center',
                    fontsize=cellf+1.0, color='#111')
        if i % 2 == 1:
            ax.text(len(MLBL)-0.5+0.35, yrow, r'$\overline{|z|}$', ha='left', va='center', fontsize=yfont+0.8)
        else:
            ax.text(-0.85, yrow, r'$\overline{|z|}$', ha='right', va='center', fontsize=yfont+0.8)
        ax.set_ylim(len(feats)-0.5+1.45, -0.5)
        ax.set_xticks(range(len(MLBL)))
        ax.set_xticklabels(MLBL if i >= 2 else [], fontsize=yfont+0.8, rotation=40, ha='right')
        ax.set_title(ds, fontsize=yfont+1.6, pad=2)
        if i % 2 == 1: ax.yaxis.tick_right()
        ax.tick_params(length=0, pad=1)
        for s in ax.spines.values(): s.set_visible(False)
    sf.subplots_adjust(wspace=.06, hspace=.22)
    sf.suptitle(title, fontsize=yfont+2.6, y=.985)
    return im

for tag, k, numbers, cellf, yfont, hscale in [('A', 10, False, 3.2, 4.6, 0.105),
                                              ('B',  8, False, 3.2, 5.0, 0.115),
                                              ('C',  8, True,  3.0, 4.6, 0.125)]:
    H = 2*(hscale*(k+2.4)) + 0.55
    fig = plt.figure(figsize=(A.width, H))
    sfL, sfR = fig.subfigures(1, 2, wspace=.22)
    block(sfL, fp_ds, top_p, dist_p, 'UD-P', k, numbers, cellf, yfont)
    im = block(sfR, fpl_ds, top_l, dist_l, 'Lex-P', k, numbers, cellf, yfont)
    if not numbers:
        # axes in subfigures cannot be colorbar parents: use an explicit slot on the
        # parent figure. Horizontal, bottom-centre: the central gutter is taken by
        # the long feature labels of the right-hand panels.
        cax = fig.add_axes([0.40, -0.045, 0.20, 0.018])
        cb = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.set_label('distinctiveness (z)', fontsize=5.0, labelpad=1.5)
        cb.ax.tick_params(labelsize=4.4, length=1.2, pad=1)
        cb.outline.set_linewidth(0.3)
    # bbox_inches='tight' expands past figsize to take in the colourbar and the
    # rotated tick labels, so the saved PDF would still be rescaled by LaTeX.
    # Measure the tight bbox, rescale the canvas, and redraw so the SAVED width is
    # exactly A.width and LaTeX applies no scaling at all.
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    fig.set_size_inches(A.width * A.width / bb.width, H * A.width / bb.width)
    for e in ('pdf','png'):
        fig.savefig(f'{OUT}/fig2_compact_{tag}.{e}', dpi=400, bbox_inches='tight', pad_inches=.015)
    fig.canvas.draw()
    final = fig.get_tightbbox(fig.canvas.get_renderer())
    plt.close()
    print(f'  variant {tag}: saved {final.width:.2f} x {final.height:.2f} in '
          f'(target width {A.width}), k={k}, numbers={numbers}')
print(f'-> {OUT}/')
