#!/usr/bin/env bash
set -euo pipefail

EPOCHS="${1:-80}"
SEEDS="${2:-2026,2027,2028,2029,2030}"

cd "$(dirname "$0")/.."
source scripts/python_bin.sh

if [[ ! -f data/processed/daily_features.csv ]]; then
  bash scripts/prepare_data.sh
fi

for horizon in 90 365; do
  for model in lstm transformer cnn_transformer; do
    bash scripts/run_one.sh "${model}" "${horizon}" "${EPOCHS}" "${SEEDS}"
  done
done

"${PYTHON_BIN}" -m src.collect_results
