#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/python_bin.sh
"${PYTHON_BIN}" -m src.preprocess \
  --power-path "${POWER_PATH:-data/raw/household_power_consumption.txt}" \
  --weather-path "${WEATHER_PATH:-data/raw/MENSQ_01_previous-1950-2024.csv}" \
  --output-path "${OUTPUT_PATH:-data/processed/daily_features.csv}" \
  --metadata-path "${METADATA_PATH:-data/processed/preprocess_metadata.json}"
