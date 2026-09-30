# The Style of Thinking: Linguistic Fingerprints of Reasoning Traces

<!-- TODO: fill in author list, affiliations, venue and links once the paper is published. -->

**Authors:** Alessio Miaschi, *TODO* &nbsp;·&nbsp; *TODO: affiliations*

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
| Figure 2 — per-benchmark UD-P and Lex-P distinctiveness profiles | `code/analysis/analysis_model_analysis.py` |
| §4.1 — distinctiveness vs. accuracy correlation (ρ = −0.575, −0.572) | `code/analysis/analysis_model_analysis.py` |
| §3.3, Appendix C — two-way ANOVA η² (model × benchmark) | `code/analysis/analysis_model_profile.py` |

```bash
python code/analysis/analysis_model_profile.py      # η² variance decomposition
python code/analysis/analysis_model_analysis.py     # fingerprints + correlations
```

The remaining scripts in `code/analysis/` cover the successful-vs-unsuccessful analyses of
§4.2 — trace-level effect sizes (`analysis_00_descriptive.py`, `analysis_01_full_trace.py`),
n-gram effect sizes (`analysis_ngram_correctness.py`), per-decile significance
(`analysis_sentence_edge_significance.py`, `analysis_ngram_decile_significance.py`), the
D1/D10 n-gram table (`analysis_ngram_decile_d1d10_table.py`), and the appendix tables of raw
feature means (`analysis_megatable_means.py`).

<!-- TODO: map each of the above to its exact paper table/figure number, and add the
     scripts producing Table 4 (D1/D10 Profiling-UD features), Tables 12-15 and
     Figures 4-5 (Appendices D and F). -->

### Reproducibility check

The Appendix C η² values were recomputed from the raw profiles: the maximum absolute
deviation from the values used to order Tables 8–11 is **1.0 × 10⁻¹⁶** across all 124
features. The §4.1 correlations reproduce exactly (ρ = −0.575 and −0.572, *p* = 0.008).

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
@inproceedings{miaschi-TODO-style-of-thinking,
    title     = "The Style of Thinking: Linguistic Fingerprints of Reasoning Traces",
    author    = "Miaschi, Alessio and TODO",
    booktitle = "TODO",
    year      = "TODO"
}
```

## License

<!-- TODO: confirm the license for code and data. -->

Released under the MIT License. See [`LICENSE`](LICENSE).
