<!-- ==========================================================
     PLACEHOLDER: titolo, autori e abstract vanno presi dal PDF
     del paper (non ancora fornito). Tutto cio' che e' {TODO}
     va compilato quando arriva il paper.
     ========================================================== -->

# {TODO: Titolo del paper}

{TODO: Autori} — {TODO: affiliazioni}

[![Paper]({TODO})]({TODO}) &nbsp; [![Data]({TODO})]({TODO})

> **Abstract.** {TODO: abstract dal paper}

<p align="center">
  <img src="assets/graphical_abstract.png" width="760" alt="Graphical abstract">
</p>

## Citazione

La reference qui sotto e' **provvisoria** (il paper non e' ancora pubblicato).
Vedi [`CITATION.bib`](CITATION.bib).

```bibtex
@inproceedings{miaschi-YYYY-lingdrift,
    title  = "{TODO}",
    author = "Miaschi, Alessio and {TODO}",
    year   = "YYYY"
}
```

## Cosa c'e' in questa repo

| Cartella | Contenuto |
|---|---|
| `code/profiling/` | generazione dei profili Profiling-UD dalle tracce |
| `code/analysis/` | script per riprodurre **le analisi del paper** |
| `data/` | istruzioni per scaricare tracce e profili ([`data/README.md`](data/README.md)) |
| `results/` | figure e tabelle del paper |
| `assets/` | graphical abstract |

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# poi scaricare i dati: vedi data/README.md
```

## Modelli e benchmark

9 modelli di reasoning x 4 benchmark, 3.166 domande, ~28.500 tracce.

| Modello | Famiglia | Parametri |
|---|---|---|
| Qwen3-1.7B | Qwen3 | 1.7B |
| Qwen3-4B | Qwen3 | 4B |
| Qwen3-8B | Qwen3 | 8B |
| Qwen3-14B | Qwen3 | 14B |
| Qwen3-32B | Qwen3 | 32B |
| OLMo-3-7B-Think | OLMo | 7B |
| GLM-Z1-9B-0414 | GLM | 9B |
| DeepSeek-R1-Distill-Llama-70B | DeepSeek-R1 | 70B |
| DeepSeek-R1-Distill-Qwen-32B | DeepSeek-R1 | 32B |

**Benchmark:** GPQA-Diamond (448), MuSR murder mysteries (250), StrategyQA (1.603), BBH selected (865).

## Riproduzione

{TODO: tabella figura/tabella del paper -> script, da compilare quando arriva il PDF}

| Elemento del paper | Script | Output |
|---|---|---|
| Figure 1 | `code/analysis/{TODO}.py` | `results/{TODO}` |
