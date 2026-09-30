#!/bin/bash
# Impacchetta i dati per la distribuzione (Zenodo / HuggingFace / GitHub Release).
# Un archivio per modello per restare sotto i limiti dei singoli file.
#
# ATTENZIONE: serve spazio libero pari a ~40% della dimensione dei dati grezzi.
# Uso: bash scripts/package_data.sh /percorso/output
set -euo pipefail
SRC=${SRC:-/home/alessio/LingDrift/data}
OUT=${1:?uso: package_data.sh <dir-output>}
mkdir -p "$OUT"
MODELS="qwen3-1.7b qwen3-4b qwen3-8b qwen3-14b qwen3-32b olmo-3-7b-think glm-z1-9b-0414 deepseek-r1-distill-llama-70b deepseek-r1-distill-qwen-32b"
for m in $MODELS; do
  echo "== $m"
  tar -czf "$OUT/traces_${m}.tar.gz"   -C "$SRC/traces"   "$m" --exclude='*.summary.json'
  tar -czf "$OUT/profiled_${m}.tar.gz" -C "$SRC/profiled" \
      $(cd "$SRC/profiled" && ls "$m"/*_full.csv)
done
( cd "$OUT" && sha256sum *.tar.gz > SHA256SUMS )
du -sh "$OUT"; echo "fatto -> $OUT"
