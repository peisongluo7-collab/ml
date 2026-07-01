from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect model summaries into one CSV table.")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs"))
    parser.add_argument("--table-path", default=str(PROJECT_ROOT / "outputs/results_table.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path in sorted(Path(args.output_dir).glob("summary_*runs.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "model": data["model"],
                "horizon": data["horizon"],
                "runs": data["runs"],
                "mse_mean": data["mse_mean"],
                "mse_std": data["mse_std"],
                "mae_mean": data["mae_mean"],
                "mae_std": data["mae_std"],
                "summary_path": str(path),
            }
        )
    if not rows:
        raise SystemExit(f"No summary files found under {args.output_dir}")
    table = pd.DataFrame(rows).sort_values(["horizon", "mse_mean"])
    table.to_csv(args.table_path, index=False)
    print(table.to_string(index=False))
    print(f"Saved {args.table_path}")


if __name__ == "__main__":
    main()
