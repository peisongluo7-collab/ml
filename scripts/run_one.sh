#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-lstm}"
HORIZON="${2:-90}"
EPOCHS="${3:-80}"
SEEDS="${4:-2026,2027,2028,2029,2030}"

cd "$(dirname "$0")/.."
source scripts/python_bin.sh
"${PYTHON_BIN}" -m src.train \
  --model "${MODEL}" \
  --output-len "${HORIZON}" \
  --epochs "${EPOCHS}" \
  --seeds "${SEEDS}" \
  --save-checkpoint
