# Analysis

Scripts reproducing the figures and tables of *The Style of Thinking*. The mapping
from paper elements to scripts is in the [main README](../../README.md#reproducing-the-results).

All scripts are run from the repository root and resolve paths relative to it
(`data/`, `results/`, `feature_names.tsv`, `features_to_remove.tsv`).

## Shared conventions

Every effect-size script applies the same pipeline: per model and benchmark, a
Mann-Whitney *U* test on each feature or n-gram (successful vs unsuccessful traces)
with Benjamini-Hochberg FDR correction, and Cohen's *d* for the magnitude. A feature
is reported for a model when it is significant in at least three of the four
benchmarks (`--min-bench`).

n-gram scripts additionally need a shared vocabulary, defined once over the whole
corpus as the n-grams occurring in at least `--min-df-frac` of all traces, so that
frequencies are comparable across models and benchmarks.

Relative frequencies use the regex token count (`[a-z']+`), not whitespace tokens;
the two differ by about 0.03 in Cohen's *d*.

## Selection rules

The tables cap how many rows each model contributes, since the number of significant
features grows with the number of models:

| Script | Rule |
|---|---|
| `analysis_tab2_effect_sizes.py` | no cap: every feature significant in ≥3 benchmarks |
| `analysis_tab3_ngram_effects.py` | `--top-per-dir`: N strongest per direction, per model |
| `analysis_tab4_decile_features.py` | `--cap`: N largest mean \|d\| per model, per decile |
| `analysis_tab5_ngram_decile.py` | effect sizes only; capped when rendered |

`analysis_tab2_dotplot.py` renders any of these CSVs as a dot plot and mirrors the
same selection, so a figure and its table show exactly the same rows.
