# The Style of Thinking: Linguistic Fingerprints of Reasoning Traces

**Alessio Miaschi**¹, **Cristiano Ciaccio**¹ ², **Felice Dell'Orletta**¹, **Giulia Venturi**¹

¹ Istituto di Linguistica Computazionale "Antonio Zampolli" (CNR-ILC), ItaliaNLP Lab, Pisa
² Department of Computer Science, University of Pisa, Pisa

To appear in **Findings of the Association for Computational Linguistics: EACL 2027**.
Preprint: [arXiv:2612.07718](https://arxiv.org/abs/2612.07718).

[**Paper**](https://arxiv.org/abs/2612.07718) &nbsp;|&nbsp; [**Data**](https://huggingface.co/datasets/alemiaschi/style-of-thinking) &nbsp;|&nbsp; [**Cite**](#citation)

> **Abstract.** Reasoning models generate extended chains of thought before producing a
> final answer, yet little is known about how linguistic characteristics model the style of
> thinking. We introduce a framework to extract the linguistic fingerprints of reasoning
> traces produced by seven thinking LLMs across three model families and four reasoning
> benchmarks, using morpho-syntactic, syntactic, and lexical features. We find that models
> exhibit distinct linguistic styles, whose distinctiveness decreases with model scale and
> is negatively associated with model accuracy. Comparing successful and unsuccessful
> traces reveals linguistic features of reasoning quality shared across models and
> benchmarks, including differences in trace length, discourse markers, and expressions of
> uncertainty. These differences are strongest at the beginning and end of the reasoning
> process, suggesting that the linguistic framing of a problem and the formulation of its
> final answer are particularly informative about reasoning success.

<p align="center">
  <img src="assets/graphical_abstract.png" width="640" alt="Overview of the framework: trace generation, linguistic fingerprint extraction, and analysis">
</p>

This repository contains the code, data pointers, and results needed to reproduce the
analyses in the paper.

## Installation

```bash
git clone https://github.com/alemiaschi/style-of-thinking.git
cd style-of-thinking
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Regenerating the linguistic profiles from raw traces additionally requires Profiling-UD
(Brunato et al., 2020) in the repository root as `ProfilingUD/`. Running the analyses on
the released profiles does not.

## Data

Reasoning traces and linguistic profiles are distributed on HuggingFace Datasets and are
not versioned in this repository. See [`data/README.md`](data/README.md) for the download
instructions and the expected layout.

| Resource | Size | Description |
|---|---|---|
| `traces/` | 904 MB | raw reasoning traces, one JSONL file per model and benchmark |
| `profiled/*_full.csv` | 747 MB | 124 Profiling-UD features per trace |
| `profiled/prompts/` | 3 MB | linguistic profiles of the benchmark questions |

Sentence-level profiles (`_sentences.parquet`, 58.8 GB) are not distributed; they are
regenerated from the traces with `code/profiling/profile_traces.py --level sentences`.

## Models and benchmarks

Seven open-weight reasoning models across three families, all in thinking mode:

| Model | Family | Parameters |
|---|---|--:|
| Qwen3-1.7B | Qwen3 | 1.7B |
| Qwen3-4B | Qwen3 | 4B |
| Qwen3-8B | Qwen3 | 8B |
| Qwen3-14B | Qwen3 | 14B |
| Qwen3-32B | Qwen3 | 32B |
| OLMo-3-7B-Think | OLMo | 7B |
| GLM-Z1-9B-0414 | GLM | 9B |

| Benchmark | Instances | Reasoning type |
|---|--:|---|
| GPQA-Diamond | 448 | graduate-level science, multiple choice |
| MuSR (murder mysteries) | 250 | multi-step soft reasoning over narratives |
| StrategyQA (train split) | 1,603 | implicit multi-hop, yes/no |
| BBH (4 subtasks) | 865 | causal judgement, date understanding, snarks, logical deduction |

All models answer the same 3,166 questions, and question `id`s are aligned across models.

## Reproducing the results

All scripts are run from the repository root and read from `data/`.

| Paper element | Script |
|---|---|
| Per-benchmark UD-P / Lex-P distinctiveness profiles | `analysis_model_analysis.py` |
| Distinctiveness vs. accuracy correlation | `analysis_model_analysis.py` |
| Two-way ANOVA η² (model × benchmark) | `analysis_model_profile.py` |
| Trace-level effect sizes, Profiling-UD | `analysis_tab2_effect_sizes.py` |
| Trace-level effect sizes, n-grams | `analysis_tab3_ngram_effects.py` |
| D1 / D10 effect sizes, Profiling-UD | `analysis_tab4_decile_features.py` |
| D1 / D10 effect sizes, n-grams | `analysis_tab5_ngram_decile.py` |
| Share of significant features per decile | `analysis_fig3_decile_combined.py` |
| Share of significant features per model and benchmark | `plot_significance_heatmap.py` |
| The same for n-grams | `analysis_ngram_significance_heatmap_common.py` |
| Dot-plot rendering of any effect-size table | `analysis_tab2_dotplot.py` |

```bash
python code/analysis/analysis_model_profile.py       # eta^2 variance decomposition
python code/analysis/analysis_model_analysis.py      # fingerprints + correlations
python code/analysis/analysis_tab2_effect_sizes.py   # trace-level, Profiling-UD
python code/analysis/analysis_tab3_ngram_effects.py --min-df-frac 0.05
python code/analysis/analysis_tab4_decile_features.py --cap 6
python code/analysis/analysis_tab5_ngram_decile.py
```

Every analysis script takes `--models` and `--out`, so any subset of models can be
reproduced from the same code.

`analysis_tab2_dotplot.py` turns any of the effect-size CSVs into the dot-plot figures:

```bash
python code/analysis/analysis_tab2_dotplot.py \
    --csv results/tab4/decile_feature_effects.csv --key feature \
    --section decile --cap 6 --width 3.01 --gap 0.3 --dot-max 11 --short-models
```

### Reproducibility check

Every analysis was validated against the results of the earlier five-model version of
this work before the two larger Qwen3 models were added:

| Quantity | Agreement with the earlier results |
|---|---|
| η² variance decomposition (124 features) | max deviation 1.0 × 10⁻¹⁶ |
| Distinctiveness vs. accuracy correlations | exact (ρ = −0.575, −0.572) |
| Accuracy per model and benchmark | max deviation 0.05 (rounding) |
| Trace-level Cohen's *d*, Profiling-UD | 14/14 reference values within 0.01 |
| Trace-level Cohen's *d*, n-grams | 8/8 reference values within 0.01 |
| D1 / D10 Cohen's *d* | 13/14 reference values within 0.01 |
| Share of significant features per model | exact on all 20 cells |

## Running a subset of models

Every analysis script takes `--models` and `--out`, so any subset can be reproduced
independently — useful to check a single family or to rebuild the five-model
configuration of earlier drafts:

```bash
python code/analysis/analysis_model_analysis.py \
    --models qwen3-1.7b qwen3-4b qwen3-8b qwen3-14b qwen3-32b \
    --out results/qwen-ladder
```

## Repository structure

```
.
├── assets/                 graphical abstract
├── code/
│   ├── inference/          trace generation (vLLM) and per-benchmark prompt adapters
│   ├── profiling/          Profiling-UD extraction, at trace and sentence level
│   └── analysis/           analyses reported in the paper
├── data/                   download instructions (data is not versioned here)
├── results/                figures and tables
├── feature_names.tsv       human-readable feature labels
└── features_to_remove.tsv  12 malformed features excluded from all analyses
```

## Citation

If you use this code or data, please cite the paper. Until it appears in the
ACL Anthology, please cite the arXiv version:

```bibtex
@misc{miaschi2026styleofthinking,
  title         = {The Style of Thinking: Linguistic Fingerprints of Reasoning Traces},
  author        = {Miaschi, Alessio and Ciaccio, Cristiano and Dell'Orletta, Felice and Venturi, Giulia},
  year          = {2026},
  eprint        = {2612.07718},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.07718},
  url           = {https://arxiv.org/abs/2612.07718},
  note          = {Accepted at Findings of EACL 2027}
}
```

The same entry is in [`CITATION.bib`](CITATION.bib).

## Profiling-UD

Linguistic profiles are extracted with Profiling-UD:

> Brunato, D., Cimino, A., Dell'Orletta, F., Venturi, G., & Montemagni, S. (2020).
> Profiling-UD: a Tool for Linguistic Profiling of Texts. *Proceedings of LREC 2020*,
> 7145–7151.

## License

Code is released under the [MIT licence](LICENSE); the data under
[CC BY 4.0](data/DATASET_CARD.md), which also records the terms of the four
source benchmarks. The GPQA split is gated, following the access conditions of
the original benchmark.

Released under the MIT License. See [`LICENSE`](LICENSE).
