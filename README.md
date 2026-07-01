# Household Power Forecasting

This repository contains code for a multivariate time-series forecasting project on household electricity consumption. The task is to use the past 90 days of daily features to forecast future active power consumption over 90-day and 365-day horizons.

## Project Structure

```text
.
├── data/
│   ├── raw/                 # put original datasets here
│   └── processed/           # generated daily feature files
├── outputs/
│   ├── plots/               # prediction curves
│   └── checkpoints/         # optional model weights
├── reports/                 # report materials
├── scripts/                 # command-line entry points
└── src/                     # preprocessing, datasets, models, training
```

## Data

Place the original files under `data/raw/`:

```text
data/raw/household_power_consumption.txt
data/raw/MENSQ_01_previous-1950-2024.csv
```

The raw data files are not tracked because they are large and can be downloaded from the public dataset sources.

## Environment

Create the environment with Conda:

```bash
conda env create -f environment.yml
conda activate ml-power-forecast
```

## Preprocessing

```bash
bash scripts/prepare_data.sh
```

This generates:

```text
data/processed/daily_features.csv
data/processed/preprocess_metadata.json
```

Main preprocessing rules:

- Sum `Global_active_power`, `Global_reactive_power`, and `Sub_metering_1/2/3` by day.
- Average `Voltage` and `Global_intensity` by day.
- Compute the remaining sub-metering energy:

```text
sub_metering_remainder =
  global_active_power * 1000 / 60
  - sub_metering_1
  - sub_metering_2
  - sub_metering_3
```

- Convert minute-level active power into daily `power_kwh`, which is used as the prediction target.
- Merge monthly weather features and calendar periodic features.

## Training

Run one model:

```bash
bash scripts/run_one.sh lstm 90 80 2026,2027,2028,2029,2030
bash scripts/run_one.sh transformer 365 80 2026,2027,2028,2029,2030
bash scripts/run_one.sh cnn_transformer 365 80 2026,2027,2028,2029,2030
```

Run all experiments:

```bash
bash scripts/run_all.sh 80 2026,2027,2028,2029,2030
```

Quick smoke test:

```bash
bash scripts/smoke_test.sh
```

## Outputs

```text
outputs/summary_<model>_h<horizon>_5runs.json
outputs/metrics_<model>_h<horizon>_5runs.csv
outputs/results_table.csv
outputs/plots/*.png
```

The final comparison table is written to `outputs/results_table.csv`.

## Models

- `lstm`: sequence encoder with a regression head for direct multi-step forecasting.
- `transformer`: Transformer encoder with positional encoding and mean pooling.
- `cnn_transformer`: a convolutional local-feature extractor followed by Transformer encoding and gated recent-state fusion.

## Reproducibility

Default seeds:

```text
2026, 2027, 2028, 2029, 2030
```

Default training settings:

- input length: 90 days
- forecast horizons: 90 and 365 days
- optimizer: AdamW
- learning rate: 0.001
- weight decay: 0.0001
- hidden dimension: 96
- layers: 2
- dropout: 0.1
