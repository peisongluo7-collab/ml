from __future__ import annotations

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class LSTMForecast(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_len: int,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(x)
        return self.head(hidden[-1])


class TransformerForecast(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_len: int,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.position(self.input_projection(x))
        encoded = self.encoder(x)
        pooled = encoded.mean(dim=1)
        return self.head(pooled)


class CNNTransformerForecast(nn.Module):
    """Local convolutional encoder plus Transformer for long-range dependencies."""

    def __init__(
        self,
        input_dim: int,
        output_len: int,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.position = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(x)
        local = self.local_conv(projected.transpose(1, 2)).transpose(1, 2)
        encoded = self.encoder(self.position(projected + local))
        pooled = encoded.mean(dim=1)
        recent = encoded[:, -1, :]
        fused = pooled + self.gate(recent) * recent
        return self.head(fused)


def build_model(
    name: str,
    input_dim: int,
    output_len: int,
    hidden_dim: int = 96,
    num_layers: int = 2,
    dropout: float = 0.1,
) -> nn.Module:
    key = name.lower()
    if key == "lstm":
        return LSTMForecast(
            input_dim=input_dim,
            output_len=output_len,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    if key == "transformer":
        return TransformerForecast(
            input_dim=input_dim,
            output_len=output_len,
            d_model=hidden_dim,
            num_layers=num_layers,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
        )
    if key in {"cnn_transformer", "cnn-transformer", "improved"}:
        return CNNTransformerForecast(
            input_dim=input_dim,
            output_len=output_len,
            d_model=hidden_dim,
            num_layers=num_layers,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
        )
    raise ValueError(f"Unknown model: {name}")
