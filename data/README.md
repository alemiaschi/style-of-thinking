# Data

Reasoning traces and linguistic profiles are distributed on HuggingFace Datasets:
**[TODO: dataset link]**

They are not versioned in this repository because of their size.

| Content | Raw size | Description |
|---|--:|---|
| `traces/` | 904 MB | reasoning traces, 9 models × 4 benchmarks, JSONL |
| `profiled/*_full.csv` | 747 MB | 124 Profiling-UD features per trace |
| `profiled/prompts/` | 3 MB | linguistic profiles of the benchmark questions |

## Download

```bash
huggingface-cli download TODO --repo-type dataset --local-dir data
```

## Expected layout

The analysis scripts expect the following structure under `data/`:

```
data/
├── traces/{model}/{dataset}.jsonl
└── profiled/{model}/{dataset}_full.csv
```

where `{model}` is one of `qwen3-1.7b`, `qwen3-4b`, `qwen3-8b`, `qwen3-14b`, `qwen3-32b`,
`olmo-3-7b-think`, `glm-z1-9b-0414`, and `{dataset}` is one of `gpqa_main`,
`musr_murder_mysteries`, `strategyqa_train`, `bbh_selected`.

## Fields in `traces/*.jsonl`

| Field | Description |
|---|---|
| `id` | question identifier, aligned across all models |
| `thinking_trace` | the generated chain of thought |
| `final_answer_raw` | raw final answer, before option extraction |
| `predicted_answer` / `correct_answer` | extracted prediction and gold option |
| `is_correct` | whether the prediction matches the gold answer |
| `thinking_tokens` | trace length in tokens |

Because `id`s are aligned across models, the same question can be compared across models —
for instance to derive a per-item difficulty estimate from the models' agreement.

## Sentence-level profiles

Sentence-level profiles (`_sentences.parquet`) are required only by the decile-level
analyses of §4.2.2. They total 58.8 GB and are not distributed. Regenerate them with:

```bash
python code/profiling/profile_traces.py --level sentences \
    --inputs data/traces/{model}/*.jsonl
```
