from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

POWER_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

WEATHER_COLUMNS = ["RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]


@dataclass
class PreprocessConfig:
    power_path: str
    weather_path: str
    output_path: str
    metadata_path: str
    station: str = "best"
    rr_divisor: float = 10.0


def _to_numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def load_power_daily(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(
        path,
        sep=";",
        na_values="?",
        low_memory=False,
    )
    raw["datetime"] = pd.to_datetime(
        raw["Date"] + " " + raw["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    raw = raw.dropna(subset=["datetime"])
    raw = _to_numeric(raw, POWER_COLUMNS)
    raw = raw.set_index("datetime").sort_index()

    gap = raw["Global_active_power"] * 1000.0 / 60.0
    remainder = gap - raw[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum(axis=1)
    raw["Sub_metering_remainder"] = remainder.clip(lower=0)

    daily_sum_cols = [
        "Global_active_power",
        "Global_reactive_power",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
        "Sub_metering_remainder",
    ]
    daily_mean_cols = ["Voltage", "Global_intensity"]

    daily = raw[daily_sum_cols].resample("D").sum(min_count=1)
    daily_means = raw[daily_mean_cols].resample("D").mean()
    daily_count = raw["Global_active_power"].resample("D").count().rename("valid_minutes")
    daily = daily.join(daily_means).join(daily_count)

    daily["power_kwh"] = daily["Global_active_power"] / 60.0
    daily["reactive_power_kvarh"] = daily["Global_reactive_power"] / 60.0
    for col in ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Sub_metering_remainder"]:
        daily[col + "_kwh"] = daily[col] / 1000.0

    daily = daily.reset_index().rename(columns={"datetime": "date"})
    return daily


def _station_score(group: pd.DataFrame) -> tuple[int, int]:
    complete_months = group[WEATHER_COLUMNS].notna().all(axis=1).sum()
    observed_cells = group[WEATHER_COLUMNS].notna().sum().sum()
    return int(complete_months), int(observed_cells)


def load_weather_daily(
    path: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    station: str = "best",
    rr_divisor: float = 10.0,
) -> tuple[pd.DataFrame, dict]:
    usecols = ["NUM_POSTE", "NOM_USUEL", "LAT", "LON", "ALTI", "AAAAMM"] + WEATHER_COLUMNS
    weather = pd.read_csv(path, sep=";", usecols=usecols, low_memory=False)
    weather["month"] = pd.to_datetime(weather["AAAAMM"].astype(str) + "01", format="%Y%m%d")
    for col in WEATHER_COLUMNS:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    month_start = pd.Timestamp(start).to_period("M").to_timestamp()
    month_end = pd.Timestamp(end).to_period("M").to_timestamp()
    weather = weather[(weather["month"] >= month_start) & (weather["month"] <= month_end)]
    if weather.empty:
        raise ValueError("No weather rows overlap the household power date range.")

    if station == "best":
        ranked = []
        for station_id, group in weather.groupby("NUM_POSTE"):
            complete_months, observed_cells = _station_score(group)
            ranked.append((complete_months, observed_cells, str(station_id)))
        ranked.sort(reverse=True)
        station_id = ranked[0][2]
    else:
        station_id = str(station)

    selected = weather[weather["NUM_POSTE"].astype(str) == station_id].copy()
    if selected.empty:
        raise ValueError(f"Weather station {station_id!r} was not found.")

    selected = selected.sort_values("month").drop_duplicates("month", keep="last")
    selected["RR"] = selected["RR"] / rr_divisor
    selected = selected.set_index("month")
    full_months = pd.date_range(month_start, month_end, freq="MS")
    selected = selected.reindex(full_months)

    for col in WEATHER_COLUMNS:
        selected[col] = selected[col].interpolate(limit_direction="both")
        selected[col] = selected[col].fillna(selected[col].median())
        selected[col] = selected[col].fillna(0.0)

    daily_index = pd.date_range(start, end, freq="D")
    daily = pd.DataFrame({"date": daily_index})
    daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp()
    daily = daily.merge(
        selected[WEATHER_COLUMNS].reset_index().rename(columns={"index": "month"}),
        on="month",
        how="left",
    )
    daily = daily.drop(columns=["month"])
    daily = daily.rename(
        columns={
            "RR": "weather_rr",
            "NBJRR1": "weather_nbjrr1",
            "NBJRR5": "weather_nbjrr5",
            "NBJRR10": "weather_nbjrr10",
            "NBJBROU": "weather_nbjbrou",
        }
    )

    info_row = weather[weather["NUM_POSTE"].astype(str) == station_id].iloc[0]
    metadata = {
        "station": station_id,
        "station_name": str(info_row["NOM_USUEL"]),
        "rr_divisor": rr_divisor,
        "weather_columns": list(daily.columns.drop("date")),
    }
    return daily, metadata


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    date = pd.to_datetime(out["date"])
    dayofweek = date.dt.dayofweek.to_numpy()
    dayofyear = date.dt.dayofyear.to_numpy()
    month = date.dt.month.to_numpy()

    out["dow_sin"] = np.sin(2 * np.pi * dayofweek / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dayofweek / 7.0)
    out["doy_sin"] = np.sin(2 * np.pi * dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * dayofyear / 365.25)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    return out


def build_daily_dataset(config: PreprocessConfig) -> pd.DataFrame:
    power = load_power_daily(config.power_path)
    power = power.sort_values("date")

    numeric_cols = power.columns.drop("date")
    power[numeric_cols] = power[numeric_cols].interpolate(limit_direction="both")
    power[numeric_cols] = power[numeric_cols].fillna(power[numeric_cols].median(numeric_only=True))

    start = pd.to_datetime(power["date"].min())
    end = pd.to_datetime(power["date"].max())
    weather, metadata = load_weather_daily(
        config.weather_path,
        start=start,
        end=end,
        station=config.station,
        rr_divisor=config.rr_divisor,
    )

    daily = power.merge(weather, on="date", how="left")
    daily = add_calendar_features(daily)
    daily = daily.sort_values("date").reset_index(drop=True)

    feature_cols = [
        "power_kwh",
        "reactive_power_kvarh",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1_kwh",
        "Sub_metering_2_kwh",
        "Sub_metering_3_kwh",
        "Sub_metering_remainder_kwh",
        "valid_minutes",
        "weather_rr",
        "weather_nbjrr1",
        "weather_nbjrr5",
        "weather_nbjrr10",
        "weather_nbjbrou",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "month_sin",
        "month_cos",
    ]
    daily = daily[["date"] + feature_cols]
    daily[feature_cols] = daily[feature_cols].interpolate(limit_direction="both")
    daily[feature_cols] = daily[feature_cols].fillna(0.0)

    metadata.update(
        {
            "power_path": str(config.power_path),
            "weather_path": str(config.weather_path),
            "rows": int(len(daily)),
            "date_start": str(daily["date"].min().date()),
            "date_end": str(daily["date"].max().date()),
            "target_column": "power_kwh",
            "feature_columns": feature_cols,
            "config": asdict(config),
        }
    )

    output = Path(config.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output, index=False)

    metadata_path = Path(config.metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return daily


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build daily features for household power forecasting.")
    parser.add_argument("--power-path", default=str(PROJECT_ROOT / "data/raw/household_power_consumption.txt"))
    parser.add_argument("--weather-path", default=str(PROJECT_ROOT / "data/raw/MENSQ_01_previous-1950-2024.csv"))
    parser.add_argument("--output-path", default=str(PROJECT_ROOT / "data/processed/daily_features.csv"))
    parser.add_argument("--metadata-path", default=str(PROJECT_ROOT / "data/processed/preprocess_metadata.json"))
    parser.add_argument("--station", default="best", help="Weather station id, or 'best' for completeness-based choice.")
    parser.add_argument("--rr-divisor", type=float, default=10.0, help="PDF says RR is tenths of mm, so default divides by 10.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PreprocessConfig(
        power_path=args.power_path,
        weather_path=args.weather_path,
        output_path=args.output_path,
        metadata_path=args.metadata_path,
        station=args.station,
        rr_divisor=args.rr_divisor,
    )
    daily = build_daily_dataset(config)
    print(f"Saved {len(daily)} daily rows to {config.output_path}")
    print(f"Date range: {daily['date'].min()} -> {daily['date'].max()}")


if __name__ == "__main__":
    main()
