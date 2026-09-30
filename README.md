# The Style of Thinking: Linguistic Fingerprints of Reasoning Traces

<!-- Il paper e' attualmente in revisione in forma anonima.
     Autori e venue vanno compilati quando l'accettazione e' confermata. -->

**Autori:** Alessio Miaschi, {TODO: co-autori} — {TODO: affiliazioni}
**Venue:** {TODO} · **Paper:** {TODO: link} · **Dati:** {TODO: link HuggingFace}

> **Abstract.** Reasoning models generate extended chains of thought before producing a
> final answer, yet little is known about how linguistic characteristics model the style
> of thinking. We introduce a framework to extract the linguistic fingerprints of
> reasoning traces produced by five thinking LLMs across three model families and four
> reasoning benchmarks, using morpho-syntactic, syntactic, and lexical features. We find
> that models exhibit distinct linguistic styles, whose distinctiveness decreases with
> model scale and is negatively associated with model accuracy. Comparing successful and
> unsuccessful traces reveals linguistic features of reasoning quality shared across
> models and benchmarks, including differences in trace length, discourse markers, and
> expressions of uncertainty. These differences are strongest at the beginning and end of
> the reasoning process, suggesting that the linguistic framing of a problem and the
> formulation of its final answer are particularly informative about reasoning success.

<p align="center">
  <img src="assets/graphical_abstract.png" width="820" alt="Overview of the proposed framework">
</p>

## Citazione

**Reference provvisoria** — il paper non e' ancora pubblicato. Vedi [`CITATION.bib`](CITATION.bib).

```bibtex
@inproceedings{miaschi-YYYY-style-of-thinking,
    title  = "The Style of Thinking: Linguistic Fingerprints of Reasoning Traces",
    author = "Miaschi, Alessio and {TODO}",
    year   = "YYYY"
}
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# scaricare i dati: vedi data/README.md
```

Per rigenerare il profiling dalle tracce serve anche
[Profiling-UD](https://profiling-ud.readthedocs.io/) nella root del repo (`ProfilingUD/`).

## Modelli e benchmark

Il paper usa **5 modelli** su **4 benchmark**. Questa repo include anche **Qwen3-14B** e
**Qwen3-32B**, aggiunti dopo la sottomissione per estendere la scala intra-famiglia
(vedi [Estensione a 7 modelli](#estensione-a-7-modelli)).

| Modello | Famiglia | Nel paper |
|---|---|---|
| Qwen3-1.7B | Qwen3 | si |
| Qwen3-4B | Qwen3 | si |
| Qwen3-8B | Qwen3 | si |
| Qwen3-14B | Qwen3 | no (estensione) |
| Qwen3-32B | Qwen3 | no (estensione) |
| OLMo-3-7B-Think | OLMo | si |
| GLM-Z1-9B-0414 | GLM | si |

| Benchmark | Istanze | Tipo |
|---|---|---|
| GPQA-Diamond | 448 | scelta multipla, livello dottorale |
| MuSR (murder mysteries) | 250 | soft reasoning narrativo |
| StrategyQA (train) | 1.603 | si/no, multi-hop implicito |
| BBH (4 subtask) | 865 | causal judgement, date understanding, snarks, logical deduction |

Totale: **3.166 domande per modello**, con gli stessi `id` fra tutti i modelli.

## Riproduzione delle analisi

Tutti gli script si lanciano dalla root del repo e leggono da `data/`.

| Elemento del paper | Script | Stato |
|---|---|---|
| Fig. 2 — profili di distintivita' UD-P e Lex-P per benchmark | `code/analysis/analysis_model_analysis.py` | confermato |
| §4.1 — correlazione distintivita' / accuratezza (rho = -0.575, -0.572) | `code/analysis/analysis_model_analysis.py` | confermato |
| §3.3, App. C — eta^2 a due vie (modello x benchmark) | `code/analysis/analysis_model_profile.py` | confermato |
| §4.2.1 — Mann-Whitney + Cohen's d, traccia intera (Tab. 2) | `code/analysis/analysis_00_descriptive.py`, `analysis_01_full_trace.py` | da confermare |
| §4.2.1 — n-grammi correct/incorrect (Tab. 3) | `code/analysis/analysis_ngram_correctness.py` | da confermare |
| §4.2.2, Fig. 3 — % feature significative per decile | `code/analysis/analysis_sentence_edge_significance.py` | da confermare |
| §4.2.2, Fig. 3 — % n-grammi significativi per decile | `code/analysis/analysis_ngram_decile_significance.py` | da confermare |
| §4.2.2, Tab. 5 — n-grammi D1/D10 | `code/analysis/analysis_ngram_decile_d1d10_table.py` | da confermare |
| App. E, Tab. 8-11 — valori medi grezzi ordinati per eta^2 | `code/analysis/analysis_megatable_means.py` | da confermare |

Gli elementi marcati *da confermare* sono la ricostruzione piu' probabile: vanno verificati
rilanciando lo script e confrontando l'output con la tabella del paper. **Tab. 4** (feature
UD in D1/D10) e **Tab. 12-15** / **Fig. 4-5** (App. D/F) non sono ancora mappate a uno
script specifico.

### Verifica di riproducibilita'

L'eta^2 di App. C e' stato riprodotto esattamente dai dati grezzi: differenza massima
**1.0e-16** rispetto ai valori usati per ordinare le Tabelle 8-11, su tutte e 124 le feature.

## Estensione a 7 modelli

`analysis_model_analysis.py` accetta `--models` e `--out`, quindi gira sia con i 5 modelli
del paper sia con i 7:

```bash
# configurazione del paper (default)
python code/analysis/analysis_model_analysis.py --out results/paper5

# con Qwen3-14B e Qwen3-32B
python code/analysis/analysis_model_analysis.py \
    --models qwen3-1.7b qwen3-4b qwen3-8b qwen3-14b qwen3-32b olmo-3-7b-think glm-z1-9b-0414 \
    --out results/all7
```

**Due limiti noti dell'estensione:**

1. `analysis_model_profile.py` e' ancora fissato ai 5 modelli del paper e va reso
   configurabile allo stesso modo prima di poter calcolare l'eta^2 su 7 modelli.
2. **Le analisi per decile non possono includere Qwen3-14B e Qwen3-32B**: per quei due
   modelli e' stato calcolato solo il profiling a livello di traccia (`--level full`),
   mancano i profili a livello di frase. Vanno rigenerati con
   `code/profiling/profile_traces.py --level sentences` (ore di calcolo e ~10-20 GB per
   modello) prima di poter estendere §4.2.2.

## Struttura

```
.
├── assets/graphical_abstract.png
├── code/
│   ├── inference/        generazione delle tracce (vLLM) + adapter per benchmark
│   ├── profiling/        Profiling-UD sulle tracce (livello traccia e frase)
│   └── analysis/         analisi del paper
├── data/                 istruzioni per il download (i dati non sono versionati)
├── results/              figure e tabelle
├── feature_names.tsv     nomi leggibili delle feature
└── features_to_remove.tsv  12 feature malformate escluse da tutte le analisi
```
