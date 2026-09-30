# Analisi del paper

Script che riproducono figure e tabelle di *The Style of Thinking*.
La mappatura elemento-del-paper -> script e' nel [README principale](../../README.md#riproduzione-delle-analisi).

Tutti gli script si lanciano **dalla root del repo** e risolvono i percorsi rispetto ad
essa (`data/`, `results/`, `feature_names.tsv`, `features_to_remove.tsv`).

## Due cose da sapere

**`analysis_model_profile.py` e' fissato ai 5 modelli del paper.** Per estendere l'eta^2 a
7 modelli va reso configurabile come `analysis_model_analysis.py` (che ha gia' `--models` e
`--out`).

**Le analisi per decile non coprono Qwen3-14B e Qwen3-32B.** Quei due modelli hanno solo il
profiling a livello di traccia; servono i `_sentences.parquet`, da rigenerare con
`code/profiling/profile_traces.py --level sentences`.
