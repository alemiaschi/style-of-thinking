"""
scripts/plot_significance_heatmap.py

Two heatmaps (side by side):
  - % features: FDR-significant AND |d| > 0.2
  - % features: FDR-significant AND |d| > 0.5

Rows = models, Columns = 4 datasets + Aggregate.

Sources:
  results/{model}/{dataset}/01_full_trace_features/feature_stats_full_trace.csv
  results/{model}/aggregate/descriptive/feature_stats.csv

Output:
  results/tables/significance_heatmap.png
  results/tables/significance_heatmap.csv

Usage
-----
  python scripts/plot_significance_heatmap.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# model list extended to the seven-model setting
MODELS = [('qwen3-1.7b','Qwen3-1.7B'),('qwen3-4b','Qwen3-4B'),('qwen3-8b','Qwen3-8B'),
          ('qwen3-14b','Qwen3-14B'),('qwen3-32b','Qwen3-32B'),
          ('olmo-3-7b-think','OLMo-3-7B'),('glm-z1-9b-0414','GLM-Z1-9B')]

DATASETS = [
    ('main',               'GPQA'),
    ('musr_murder_mysteries', 'MuSR'),
    ('strategyqa_train',   'Strat.QA'),
    ('bbh_selected',       'BBH'),
]

THRESHOLD = 0.2


def pct_significant(df, sig_col, threshold=None):
    mask = df[sig_col].astype(bool)
    if threshold is not None:
        mask = mask & (df['abs_d'] >= threshold)
    return 100 * mask.sum() / len(df)


def load_dataset(slug, dataset_key):
    path = os.path.join(
        ROOT, 'results', slug, dataset_key,
        '01_full_trace_features', 'feature_stats_full_trace.csv'
    )
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df['_sig'] = df['rejected'].astype(bool)
    return df


def load_aggregate(slug):
    path = os.path.join(
        ROOT, 'results', slug, 'aggregate', 'descriptive', 'feature_stats.csv'
    )
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df['_sig'] = df['fdr_sig'].astype(bool)
    return df


def build_matrix(threshold=None):
    col_labels = [label for _, label in DATASETS] + ['Aggregate']
    rows = []
    model_labels = []

    for slug, display_name in MODELS:
        values = []
        missing = True

        for dataset_key, _ in DATASETS:
            df = load_dataset(slug, dataset_key)
            if df is None:
                values.append(np.nan)
            else:
                missing = False
                values.append(pct_significant(df, '_sig', threshold))

        df_agg = load_aggregate(slug)
        if df_agg is None:
            values.append(np.nan)
        else:
            missing = False
            values.append(pct_significant(df_agg, '_sig', threshold))

        if missing:
            print(f'  SKIP {slug} — no feature_stats files found')
            continue

        rows.append(values)
        model_labels.append(display_name)

    return pd.DataFrame(rows, index=model_labels, columns=col_labels)


def plot_heatmap(ax, matrix, title, vmin, vmax):
    cmap = plt.cm.YlOrRd
    cmap.set_bad(color='#eeeeee')

    im = ax.imshow(matrix.values.astype(float), cmap=cmap,
                   vmin=vmin, vmax=vmax, aspect='auto')

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, fontsize=10)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index, fontsize=10)
    ax.set_title(title, fontsize=11, pad=8)

    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            val = matrix.values[i, j]
            if np.isnan(val):
                ax.text(j, i, '—', ha='center', va='center', fontsize=9, color='#888888')
            else:
                # dark text on light cells, light text on dark cells
                norm_val = (val - vmin) / (vmax - vmin + 1e-9)
                text_color = 'white' if norm_val > 0.6 else 'black'
                ax.text(j, i, f'{val:.0f}%', ha='center', va='center',
                        fontsize=9, color=text_color, fontweight='bold')

    return im


def main():
    out_dir = os.path.join(ROOT, 'results', 'tables')
    os.makedirs(out_dir, exist_ok=True)

    print('Building significance matrices...')
    configs = [
        {
            'matrix':   build_matrix(threshold=THRESHOLD),
            'title':    '% features significant\n(Mann–Whitney U, FDR-corrected, $|d| \\geq 0.2$)',
            'csv_col':  'pct_sig_d02',
            'png':      'significance_heatmap_d02.png',
        },
        {
            'matrix':   build_matrix(threshold=None),
            'title':    '% features significant\n(Mann–Whitney U, FDR-corrected)',
            'csv_col':  'pct_sig',
            'png':      'significance_heatmap.png',
        },
    ]

    # Save combined CSV
    base = configs[0]['matrix'].copy().stack().rename(configs[0]['csv_col']).reset_index()
    base.columns = ['model', 'dataset', configs[0]['csv_col']]
    extra = configs[1]['matrix'].stack().rename(configs[1]['csv_col']).reset_index()
    extra.columns = ['model', 'dataset', configs[1]['csv_col']]
    csv_df = base.merge(extra, on=['model', 'dataset'])
    csv_df.to_csv(os.path.join(out_dir, 'significance_heatmap.csv'), index=False)
    print(f'  CSV  → {out_dir}/significance_heatmap.csv')

    for cfg in configs:
        matrix = cfg['matrix']
        vmin = 0
        vmax = np.nanmax(matrix.values.astype(float))

        fig, ax = plt.subplots(figsize=(max(6, len(matrix.columns) * 1.2),
                                        max(2, len(matrix) * 0.5 + 0.8)))
        im = plot_heatmap(ax, matrix, cfg['title'], vmin, vmax)
        fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        plt.tight_layout()
        png_path = os.path.join(out_dir, cfg['png'])
        plt.savefig(png_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'  PNG  → {png_path}')


if __name__ == '__main__':
    main()
