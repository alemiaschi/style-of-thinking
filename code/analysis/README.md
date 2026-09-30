# Analisi

> **STATO: in attesa del paper.** Questa cartella va popolata con **solo** gli script
> che producono figure e tabelle effettivamente presenti nel paper. Finche' non ho il
> PDF/`.tex` non so quali siano, quindi qui sotto c'e' la mappatura *provvisoria*
> ricostruita dalle discussioni, da confermare.

## Mappatura provvisoria

| Sezione del paper | Script nella repo di lavoro | Stato |
|---|---|---|
| Sec 3.3 / App C / Fig 1 / Tab 8-11 — ranking delle feature per eta^2 | `notebooks/analysis_model_profile.py` | riproduce esattamente i numeri del paper (verificato: differenza max 1e-16) |
| Sec 4.x — fingerprint per modello e benchmark | `notebooks/analysis_model_analysis.py` | gia' reso configurabile (`--models`, `--out`), gira con 5 o 7 modelli |
| Sec 4.2 — feature significative correct vs incorrect (traccia intera) | `notebooks/analysis_00_descriptive.py`, `analysis_01_full_trace.py` | da portare |
| Sec 4.2 — analisi per decile | `notebooks/analysis_00_descriptive.py` (sezione decile), `analysis_03_sentence_drift.py` | da portare — **vedi avvertenza sotto** |

## Due cose da sistemare prima del porting

**1. `analysis_model_profile.py` e' hardcoded a 5 modelli.** Per includere Qwen3-14B e
Qwen3-32B va reso configurabile, come gia' fatto per `analysis_model_analysis.py`.

**2. Le analisi per decile non possono includere 14B e 32B.** Quei due modelli hanno
solo il profiling `--level full`; mancano tutti e 4 i `_sentences.parquet` per ciascuno.
Rigenerarli richiede ore di calcolo e ~10-20 GB a modello, e al momento la macchina di
lavoro ha 3,3 GB liberi. Finche' non si risolve, le analisi per decile restano sui 7
modelli che hanno i dati a livello di frase.
