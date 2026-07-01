from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import WindowDataset, inverse_target, temporal_train_test_split
from src.models import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_mean: float,
    target_std: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x).cpu().numpy()
            preds.append(pred)
            trues.append(y.numpy())
    pred_norm = np.concatenate(preds, axis=0)
    true_norm = np.concatenate(trues, axis=0)
    pred = inverse_target(pred_norm, target_mean, target_std)
    true = inverse_target(true_norm, target_mean, target_std)
    mse = float(np.mean((pred - true) ** 2))
    mae = float(np.mean(np.abs(pred - true)))
    return mse, mae, pred, true


def plot_prediction(
    pred: np.ndarray,
    true: np.ndarray,
    dates: np.ndarray,
    output_path: Path,
    title: str,
    sample_index: int = -1,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_index = sample_index if sample_index >= 0 else len(pred) + sample_index
    sample_index = max(0, min(sample_index, len(pred) - 1))
    x = np.arange(true.shape[1])
    labels = dates[sample_index]

    plt.figure(figsize=(13, 5))
    plt.plot(x, true[sample_index], label="Ground Truth", linewidth=2)
    plt.plot(x, pred[sample_index], label="Prediction", linewidth=2)
    plt.title(title)
    plt.xlabel("Forecast day")
    plt.ylabel("Power (kWh)")
    step = max(1, true.shape[1] // 8)
    plt.xticks(x[::step], labels[::step], rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def train_one_run(args: argparse.Namespace, seed: int) -> dict:
    set_seed(seed)
    device = choose_device(args.device)
    frame = pd.read_csv(args.data_path, parse_dates=["date"])
    split = temporal_train_test_split(
        frame,
        input_len=args.input_len,
        output_len=args.output_len,
        target_column=args.target_column,
        test_ratio=args.test_ratio,
        stride=args.stride,
    )

    train_dataset = WindowDataset(split.x_train, split.y_train)
    test_dataset = WindowDataset(split.x_test, split.y_test)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(
        args.model,
        input_dim=split.x_train.shape[-1],
        output_len=args.output_len,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    criterion = nn.MSELoss()

    best = {"mse": float("inf"), "mae": float("inf"), "epoch": 0}
    best_state = None
    patience_count = 0
    history = []
    start_time = time.time()

    epoch_iter = range(1, args.epochs + 1)
    if not args.quiet:
        epoch_iter = tqdm(epoch_iter, desc=f"{args.model}/h{args.output_len}/seed{seed}")

    for epoch in epoch_iter:
        model.train()
        losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        val_mse, val_mae, _, _ = evaluate(model, test_loader, device, split.target_mean, split.target_std)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "test_mse": val_mse,
            "test_mae": val_mae,
        }
        history.append(record)

        if val_mse < best["mse"]:
            best = {"mse": val_mse, "mae": val_mae, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1

        if args.patience > 0 and patience_count >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    mse, mae, pred, true = evaluate(model, test_loader, device, split.target_mean, split.target_std)
    plot_path = Path(args.output_dir) / "plots" / f"{args.model}_h{args.output_len}_seed{seed}.png"
    plot_prediction(
        pred,
        true,
        split.date_test,
        plot_path,
        title=f"{args.model} forecast, horizon={args.output_len}, seed={seed}",
    )

    checkpoint_path = Path(args.output_dir) / "checkpoints" / f"{args.model}_h{args.output_len}_seed{seed}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if args.save_checkpoint:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "feature_columns": split.feature_columns,
                "target_mean": split.target_mean,
                "target_std": split.target_std,
                "feature_mean": split.feature_mean,
                "feature_std": split.feature_std,
            },
            checkpoint_path,
        )

    result = {
        "model": args.model,
        "horizon": args.output_len,
        "input_len": args.input_len,
        "seed": seed,
        "mse": mse,
        "mae": mae,
        "best_epoch": best["epoch"],
        "train_windows": int(len(split.x_train)),
        "test_windows": int(len(split.x_test)),
        "feature_count": int(split.x_train.shape[-1]),
        "plot_path": str(plot_path),
        "checkpoint_path": str(checkpoint_path) if args.save_checkpoint else "",
        "seconds": round(time.time() - start_time, 2),
        "history": history,
    }
    return result


def summarize(results: list[dict]) -> dict:
    mse = np.array([r["mse"] for r in results], dtype=float)
    mae = np.array([r["mae"] for r in results], dtype=float)
    return {
        "model": results[0]["model"],
        "horizon": results[0]["horizon"],
        "runs": len(results),
        "mse_mean": float(mse.mean()),
        "mse_std": float(mse.std(ddof=1)) if len(mse) > 1 else 0.0,
        "mae_mean": float(mae.mean()),
        "mae_std": float(mae.std(ddof=1)) if len(mae) > 1 else 0.0,
        "runs_detail": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train household power forecasting models.")
    parser.add_argument("--data-path", default=str(PROJECT_ROOT / "data/processed/daily_features.csv"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs"))
    parser.add_argument("--model", choices=["lstm", "transformer", "cnn_transformer"], required=True)
    parser.add_argument("--target-column", default="power_kwh")
    parser.add_argument("--input-len", type=int, default=90)
    parser.add_argument("--output-len", type=int, required=True, choices=[90, 365])
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    results = [train_one_run(args, seed) for seed in seeds]
    summary = summarize(results)

    suffix = f"{args.model}_h{args.output_len}_{len(seeds)}runs"
    summary_path = Path(args.output_dir) / f"summary_{suffix}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    flat_path = Path(args.output_dir) / f"metrics_{suffix}.csv"
    pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in results]).to_csv(flat_path, index=False)

    print(json.dumps({k: v for k, v in summary.items() if k != "runs_detail"}, ensure_ascii=False, indent=2))
    print(f"Saved summary to {summary_path}")
    print(f"Saved metrics to {flat_path}")


if __name__ == "__main__":
    main()
