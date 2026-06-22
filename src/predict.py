from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch

from .model import MultiModalSTFGN
from .train import Standardizer, load_npz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained wheat yield model.")
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/dataset.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/best_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/inference_predictions.csv"))
    parser.add_argument("--year", type=int, default=None, help="Optional crop year to export.")
    return parser.parse_args()


def scaler_from_dict(obj: dict) -> Standardizer:
    return Standardizer(mean=list(obj["mean"]), std=list(obj["std"]))


def main() -> None:
    args = parse_args()
    raw = load_npz(args.data_path)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    scalers = checkpoint["scalers"]
    model_config = checkpoint["model_config"]
    needs_history = bool(model_config.get("use_history", False)) and int(model_config.get("history_dim", 0)) > 0
    if needs_history and "x_history" not in raw:
        raise ValueError("This checkpoint uses history features. Re-run src.preprocess to create x_history.")
    x_ndvi = scaler_from_dict(scalers["ndvi"]).transform(raw["x_ndvi"]).astype(np.float32)
    x_meteo = scaler_from_dict(scalers["meteo"]).transform(raw["x_meteo"]).astype(np.float32)
    if "history" in scalers and "x_history" in raw:
        x_history_raw = raw["x_history"].astype(np.float32)
        x_history = scaler_from_dict(scalers["history"]).transform(x_history_raw).astype(np.float32)
    else:
        x_history_raw = np.zeros((*raw["y"].shape, 0), dtype=np.float32)
        x_history = np.zeros((*raw["y"].shape, 0), dtype=np.float32)
    x_static = scaler_from_dict(scalers["static"]).transform(raw["x_static"]).astype(np.float32)
    target_scaler = scaler_from_dict(scalers["target"])

    model = MultiModalSTFGN(**model_config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with torch.no_grad():
        pred_std = model(
            torch.tensor(x_ndvi, dtype=torch.float32),
            torch.tensor(x_meteo, dtype=torch.float32),
            torch.tensor(x_static, dtype=torch.float32),
            torch.tensor(raw["adj"], dtype=torch.float32),
            torch.tensor(x_history, dtype=torch.float32),
        )
    pred = target_scaler.inverse_target(pred_std.numpy())
    if model_config.get("target_mode") == "residual_from_lag1":
        pred = pred + x_history_raw[..., 0]

    rows = []
    years = raw["years"].astype(int)
    for yi, year in enumerate(years):
        if args.year is not None and int(year) != args.year:
            continue
        for ri, region_name in enumerate(raw["region_names"]):
            rows.append(
                {
                    "year": int(year),
                    "region_id": int(raw["region_ids"][ri]),
                    "region_name": str(region_name),
                    "region_cn": str(raw["region_names_cn"][ri]),
                    "predicted_yield_kg_ha": float(pred[yi, ri]),
                    "observed_yield_kg_ha": float(raw["y"][yi, ri]) if raw["mask"][yi, ri] else np.nan,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
