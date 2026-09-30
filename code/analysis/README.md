# Analysis

Scripts reproducing the figures and tables of *The Style of Thinking*. The mapping from
paper elements to scripts is in the [main README](../../README.md#reproducing-the-results).

All scripts are run from the repository root and resolve paths relative to it (`data/`,
`results/`, `feature_names.tsv`, `features_to_remove.tsv`).

<!-- TODO: analysis_model_profile.py is hard-coded to the five models of the paper. To
     compute eta^2 over the extended seven-model set it needs the same --models / --out
     arguments that analysis_model_analysis.py already has. -->

<!-- TODO: the decile-level scripts require sentence-level profiles, which exist for the
     five paper models but not for Qwen3-14B and Qwen3-32B. -->
