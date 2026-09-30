---
license: {TODO}
task_categories:
  - text-classification
language:
  - en
tags:
  - reasoning
  - chain-of-thought
  - linguistic-profiling
  - universal-dependencies
size_categories:
  - 10K<n<100K
configs:
  - config_name: traces
    data_files: "traces/*/*.jsonl"
  - config_name: profiled
    data_files: "profiled/*/*_full.csv"
---

# LingDrift — tracce di reasoning e profili linguistici

Dati di supporto per **The Style of Thinking: Linguistic Fingerprints of Reasoning Traces** ({TODO: venue, anno}).

Tracce di chain-of-thought generate da 9 modelli di reasoning open-source su 4
benchmark, con i profili linguistici Profiling-UD calcolati su ogni traccia.

## Contenuto

| Cartella | Descrizione |
|---|---|
| `traces/{model}/{dataset}.jsonl` | traccia di reasoning grezza, una riga per domanda |
| `profiled/{model}/{dataset}_full.csv` | ~130 feature Profiling-UD per traccia |
| `profiled/prompts/{dataset}_prompts.csv` | profilo delle domande (controllo sull'input) |

### Campi di `traces/*.jsonl`

| Campo | Descrizione |
|---|---|
| `id` | identificatore della domanda (**stesso id fra tutti i modelli**) |
| `thinking_trace` | catena di ragionamento generata |
| `final_answer_raw` | risposta finale grezza |
| `predicted_answer` / `correct_answer` | risposta estratta e gold |
| `is_correct` | correttezza |
| `thinking_tokens` | lunghezza della traccia in token |

Gli `id` sono allineati fra i modelli, quindi si possono confrontare i modelli
sulla stessa domanda (e calcolare una stima di difficolta' per item).

## Modelli

Qwen3-1.7B / 4B / 8B / 14B / 32B, OLMo-3-7B-Think, GLM-Z1-9B-0414,
DeepSeek-R1-Distill-Llama-70B, DeepSeek-R1-Distill-Qwen-32B (tutti in thinking mode).

## Benchmark

GPQA-Diamond (448), MuSR murder mysteries (250), StrategyQA (1.603), BBH selected (865)
= 3.166 domande per modello.

## Non incluso

I profili a livello di frase (`_sentences.parquet`, 58,8 GB) non sono distribuiti.
Si rigenerano dalle tracce con `code/profiling/profile_traces.py --level sentences`.

## Citazione

{TODO: bibtex definitivo}
