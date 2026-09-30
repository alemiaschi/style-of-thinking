# Dati

I dati non sono versionati su GitHub per motivi di dimensione (vedi tabella).
Sono distribuiti separatamente: **{TODO: link Zenodo / HuggingFace}**.

| Contenuto | Dimensione grezza | Compressa | Dove |
|---|---|---|---|
| `traces/` — tracce di reasoning (9 modelli x 4 benchmark, JSONL) | 904 MB | ~375 MB | {TODO} |
| `profiled/*_full.csv` — profili Profiling-UD a livello di traccia | 747 MB | ~330 MB | {TODO} |
| `profiled/*_sentences.parquet` — profili a livello di frase | 58,8 GB | — | su richiesta / non distribuiti |

## Struttura attesa

Dopo il download, scompattare in modo da ottenere:

```
data/
├── traces/{model}/{dataset}.jsonl
└── profiled/{model}/{dataset}_full.csv
```

con `{model}` fra: qwen3-1.7b, qwen3-4b, qwen3-8b, qwen3-14b, qwen3-32b,
olmo-3-7b-think, glm-z1-9b-0414, deepseek-r1-distill-llama-70b,
deepseek-r1-distill-qwen-32b

e `{dataset}` fra: gpqa_main, musr_murder_mysteries, strategyqa_train, bbh_selected

## Nota sui profili a livello di frase

I file `_sentences.parquet` (58,8 GB complessivi, fino a 13,9 GB per singolo file)
servono solo alle analisi per decile. Non sono distribuiti; si rigenerano dalle
tracce con `code/profiling/profile_traces.py --level sentences`.
