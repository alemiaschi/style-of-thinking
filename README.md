# The Style of Thinking: Linguistic Fingerprints of Reasoning Traces

<!-- TODO: add affiliations, venue and links once the paper is published. -->

**Alessio Miaschi, Cristiano Ciaccio, Felice Dell'Orletta, Giulia Venturi**

[**Paper**](TODO) &nbsp;|&nbsp; [**Data**](TODO) &nbsp;|&nbsp; [**Cite**](#citation)

> **Abstract.** Reasoning models generate extended chains of thought before producing a
> final answer, yet little is known about how linguistic characteristics model the style of
> thinking. We introduce a framework to extract the linguistic fingerprints of reasoning
> traces produced by five thinking LLMs across three model families and four reasoning
> benchmarks, using morpho-syntactic, syntactic, and lexical features. We find that models
> exhibit distinct linguistic styles, whose distinctiveness decreases with model scale and
> is negatively associated with model accuracy. Comparing successful and unsuccessful
> traces reveals linguistic features of reasoning quality shared across models and
> benchmarks, including differences in trace length, discourse markers, and expressions of
> uncertainty. These differences are strongest at the beginning and end of the reasoning
> process, suggesting that the linguistic framing of a problem and the formulation of its
> final answer are particularly informative about reasoning success.

<p align="center">
  <img src="assets/graphical_abstract.png" width="820" alt="Overview of the framework: trace generation, linguistic fingerprint extraction, and analysis">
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

Regenerating linguistic profiles from raw traces additionally requires
[Profiling-UD](https://profiling-ud.readthedocs.io/) in the repository root (`ProfilingUD/`).
Running the analyses on the released profiles does not.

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

The paper reports five models across three families. This repository additionally includes
**Qwen3-14B** and **Qwen3-32B**, which extend the Qwen3 scale ladder beyond the paper (see
[Beyond the paper](#beyond-the-paper)).

| Model | Family | In paper |
|---|---|:--:|
| Qwen3-1.7B | Qwen3 | ✓ |
| Qwen3-4B | Qwen3 | ✓ |
| Qwen3-8B | Qwen3 | ✓ |
| Qwen3-14B | Qwen3 | |
| Qwen3-32B | Qwen3 | |
| OLMo-3-7B-Think | OLMo | ✓ |
| GLM-Z1-9B-0414 | GLM | ✓ |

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

Every analysis script takes `--models` and `--out`, so the five-model configuration of
the paper and the extended seven-model one are both reproducible from the same code.

`analysis_tab2_dotplot.py` turns any of the effect-size CSVs into the dot-plot figures:

```bash
python code/analysis/analysis_tab2_dotplot.py \
    --csv results/tab4/decile_feature_effects.csv --key feature \
    --section decile --cap 6 --width 3.01 --gap 0.3 --dot-max 11 --short-models
```

### Reproducibility check

Every analysis was validated against the published five-model results before being
extended to seven models:

| Quantity | Agreement with the paper |
|---|---|
| η² variance decomposition (124 features) | max deviation 1.0 × 10⁻¹⁶ |
| Distinctiveness vs. accuracy correlations | exact (ρ = −0.575, −0.572) |
| Accuracy per model and benchmark | max deviation 0.05 (rounding) |
| Trace-level Cohen's *d*, Profiling-UD | 14/14 reference values within 0.01 |
| Trace-level Cohen's *d*, n-grams | 8/8 reference values within 0.01 |
| D1 / D10 Cohen's *d* | 13/14 reference values within 0.01 |
| Share of significant features per model | exact on all 20 cells |

## Beyond the paper

`analysis_model_analysis.py` takes `--models` and `--out`, so it runs with either the five
models of the paper or the extended set:

```bash
# paper configuration (default)
python code/analysis/analysis_model_analysis.py --out results/paper5

# extended Qwen3 scale ladder
python code/analysis/analysis_model_analysis.py \
    --models qwen3-1.7b qwen3-4b qwen3-8b qwen3-14b qwen3-32b olmo-3-7b-think glm-z1-9b-0414 \
    --out results/all7
```

<!-- TODO: two limitations of the extended setting, to resolve before publishing results
     based on the 7-model configuration:
     1. analysis_model_profile.py is still hard-coded to the five paper models; it needs
        the same --models / --out treatment to compute eta^2 over seven.
     2. Decile-level analyses cannot include Qwen3-14B and Qwen3-32B: only trace-level
        profiles were computed for them. Sentence-level profiles must be regenerated with
        profile_traces.py --level sentences (hours of compute, ~10-20 GB per model). -->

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

<!-- TODO: replace with the final reference once the paper is published. -->

```bibtex
@inproceedings{miaschi-etal-TODO-style-of-thinking,
    title  = "The Style of Thinking: Linguistic Fingerprints of Reasoning Traces",
    author = "Miaschi, Alessio and Ciaccio, Cristiano and
              Dell'Orletta, Felice and Venturi, Giulia",
    year   = "TODO"
}
```

## License

<!-- TODO: confirm the license for code and data. -->

Released under the MIT License. See [`LICENSE`](LICENSE).
