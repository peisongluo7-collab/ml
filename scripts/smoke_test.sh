#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/python_bin.sh
bash scripts/prepare_data.sh
"${PYTHON_BIN}" -m src.train --model lstm --output-len 90 --epochs 1 --seeds 2026 --batch-size 16 --hidden-dim 32 --num-layers 1 --quiet
