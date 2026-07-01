from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class SplitData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    date_train: np.ndarray
    date_test: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    target_mean: float
    target_std: float
    feature_columns: list[str]
    target_column: str


class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


def infer_feature_columns(frame: pd.DataFrame, target_column: str, user_columns: Sequence[str] | None) -> list[str]:
    if user_columns:
        return list(user_columns)
    return [col for col in frame.columns if col not in {"date", target_column}]


def make_windows(
    values: np.ndarray,
    target: np.ndarray,
    dates: np.ndarray,
    input_len: int,
    output_len: int,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, end_dates = [], [], []
    total = input_len + output_len
    for start in range(0, len(values) - total + 1, stride):
        mid = start + input_len
        end = mid + output_len
        xs.append(values[start:mid])
        ys.append(target[mid:end])
        end_dates.append(dates[mid:end])
    if not xs:
        raise ValueError(
            f"Not enough rows ({len(values)}) for input_len={input_len} and output_len={output_len}."
        )
    return np.stack(xs), np.stack(ys), np.stack(end_dates)


def temporal_train_test_split(
    frame: pd.DataFrame,
    input_len: int,
    output_len: int,
    target_column: str = "power_kwh",
    feature_columns: Sequence[str] | None = None,
    test_ratio: float = 0.2,
    stride: int = 1,
) -> SplitData:
    frame = frame.sort_values("date").reset_index(drop=True).copy()
    features = infer_feature_columns(frame, target_column, feature_columns)

    x_all, y_all, date_all = make_windows(
        frame[features].to_numpy(dtype=np.float32),
        frame[target_column].to_numpy(dtype=np.float32),
        pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
        input_len=input_len,
        output_len=output_len,
        stride=stride,
    )

    split = int(len(x_all) * (1.0 - test_ratio))
    split = max(1, min(split, len(x_all) - 1))
    x_train, y_train = x_all[:split], y_all[:split]
    x_test, y_test = x_all[split:], y_all[split:]

    feature_mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0)
    feature_std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0)
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)

    target_mean = float(y_train.reshape(-1).mean())
    target_std = float(y_train.reshape(-1).std())
    if target_std < 1e-6:
        target_std = 1.0

    x_train = (x_train - feature_mean) / feature_std
    x_test = (x_test - feature_mean) / feature_std
    y_train = (y_train - target_mean) / target_std
    y_test = (y_test - target_mean) / target_std

    return SplitData(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        date_train=date_all[:split],
        date_test=date_all[split:],
        feature_mean=feature_mean,
        feature_std=feature_std,
        target_mean=target_mean,
        target_std=target_std,
        feature_columns=features,
        target_column=target_column,
    )


def inverse_target(values: np.ndarray, target_mean: float, target_std: float) -> np.ndarray:
    return values * target_std + target_mean
