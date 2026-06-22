from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from torch import nn

from .model import MultiModalSTFGN


@dataclass
class Standardizer:
    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        arr = np.asarray(values, dtype=np.float32)
        flat = arr.reshape(-1, arr.shape[-1])
        mean = np.nanmean(flat, axis=0)
        std = np.nanstd(flat, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(float).tolist(), std=std.astype(float).tolist())

    @classmethod
    def fit_target(cls, values: np.ndarray, mask: np.ndarray) -> "Standardizer":
        arr = np.asarray(values, dtype=np.float32)[mask]
        mean = np.asarray([float(np.nanmean(arr))], dtype=np.float32)
        std = np.asarray([float(np.nanstd(arr))], dtype=np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(float).tolist(), std=std.astype(float).tolist())

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - np.asarray(self.mean, dtype=np.float32)) / np.asarray(self.std, dtype=np.float32)

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        return values * float(self.std[0]) + float(self.mean[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the multimodal ST fusion graph network.")
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/dataset.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--patience", type=int, default=160)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-end-year", type=int, default=2020)
    parser.add_argument("--val-end-year", type=int, default=2022)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = pred[mask] - target[mask]
    return torch.mean(diff * diff)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    true = y_true[mask].astype(float)
    pred = y_pred[mask].astype(float)
    err = pred - true
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs(err / np.clip(true, 1e-6, None))) * 100.0)
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return {"mse": mse, "mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def split_indices(years: np.ndarray, train_end: int, val_end: int) -> dict[str, np.ndarray]:
    return {
        "train": np.where(years <= train_end)[0],
        "val": np.where((years > train_end) & (years <= val_end))[0],
        "test": np.where(years > val_end)[0],
    }


def previous_year_baseline(y: np.ndarray, years: np.ndarray, target_idx: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    pred = np.full_like(y[target_idx], np.nan, dtype=np.float32)
    train_mean = np.nanmean(y[train_idx], axis=0)
    year_to_pos = {int(year): pos for pos, year in enumerate(years)}
    for out_pos, pos in enumerate(target_idx):
        prev_pos = year_to_pos.get(int(years[pos]) - 1)
        if prev_pos is None:
            pred[out_pos] = train_mean
        else:
            pred[out_pos] = np.where(np.isnan(y[prev_pos]), train_mean, y[prev_pos])
    return pred


def history_array(raw: dict[str, np.ndarray]) -> np.ndarray:
    if "x_history" in raw:
        return raw["x_history"].astype(np.float32)
    n_years, n_regions = raw["y"].shape
    return np.zeros((n_years, n_regions, 0), dtype=np.float32)


def target_base_from_history(x_history_raw: np.ndarray, use_history: bool) -> np.ndarray:
    if use_history and x_history_raw.shape[-1] > 0:
        return x_history_raw[..., 0].astype(np.float32)
    return np.zeros(x_history_raw.shape[:2], dtype=np.float32)


def plot_outputs(history: pd.DataFrame, predictions: pd.DataFrame, output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(history["epoch"], history["train_loss"], label="train")
    plt.plot(history["epoch"], history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("MSE on standardized yield")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "loss_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(5, 5))
    colors = {"train": "#4C78A8", "val": "#F58518", "test": "#54A24B"}
    for split, group in predictions.groupby("split"):
        plt.scatter(group["y_true"], group["y_pred"], s=28, alpha=0.8, label=split, c=colors.get(split))
    low = float(min(predictions["y_true"].min(), predictions["y_pred"].min()))
    high = float(max(predictions["y_true"].max(), predictions["y_pred"].max()))
    plt.plot([low, high], [low, high], "k--", linewidth=1)
    plt.xlabel("Observed yield (kg/ha)")
    plt.ylabel("Predicted yield (kg/ha)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "prediction_scatter.png", dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    raw = load_npz(args.data_path)
    years = raw["years"].astype(int)
    splits = split_indices(years, args.train_end_year, args.val_end_year)
    if len(splits["train"]) == 0 or len(splits["val"]) == 0:
        raise ValueError("Train and validation splits must both be non-empty.")

    ndvi_scaler = Standardizer.fit(raw["x_ndvi"][splits["train"]])
    meteo_scaler = Standardizer.fit(raw["x_meteo"][splits["train"]])
    x_history_raw = history_array(raw)
    use_history = x_history_raw.shape[-1] > 0
    history_scaler = Standardizer.fit(x_history_raw[splits["train"]]) if use_history else Standardizer([], [])
    static_scaler = Standardizer.fit(raw["x_static"])
    target_base = target_base_from_history(x_history_raw, use_history)
    target_values = raw["y"] - target_base if use_history else raw["y"]
    y_scaler = Standardizer.fit_target(target_values[splits["train"]], raw["mask"][splits["train"]])

    x_ndvi = ndvi_scaler.transform(raw["x_ndvi"]).astype(np.float32)
    x_meteo = meteo_scaler.transform(raw["x_meteo"]).astype(np.float32)
    x_history = history_scaler.transform(x_history_raw).astype(np.float32) if use_history else x_history_raw
    x_static = static_scaler.transform(raw["x_static"]).astype(np.float32)
    y_std = y_scaler.transform(target_values[..., None]).squeeze(-1).astype(np.float32)
    y_std = np.nan_to_num(y_std, nan=0.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensors = {
        "x_ndvi": torch.tensor(x_ndvi, dtype=torch.float32, device=device),
        "x_meteo": torch.tensor(x_meteo, dtype=torch.float32, device=device),
        "x_history": torch.tensor(x_history, dtype=torch.float32, device=device),
        "x_static": torch.tensor(x_static, dtype=torch.float32, device=device),
        "adj": torch.tensor(raw["adj"], dtype=torch.float32, device=device),
        "y": torch.tensor(y_std, dtype=torch.float32, device=device),
        "mask": torch.tensor(raw["mask"].astype(bool), dtype=torch.bool, device=device),
    }

    model = MultiModalSTFGN(
        ndvi_dim=x_ndvi.shape[-1],
        meteo_dim=x_meteo.shape[-1],
        static_dim=x_static.shape[-1],
        history_dim=x_history.shape[-1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        use_history=use_history,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    history: list[dict[str, float]] = []
    train_idx = torch.tensor(splits["train"], dtype=torch.long, device=device)
    val_idx = torch.tensor(splits["val"], dtype=torch.long, device=device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred = model(
            tensors["x_ndvi"][train_idx],
            tensors["x_meteo"][train_idx],
            tensors["x_static"],
            tensors["adj"],
            tensors["x_history"][train_idx],
        )
        loss = masked_mse(pred, tensors["y"][train_idx], tensors["mask"][train_idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(
                tensors["x_ndvi"][val_idx],
                tensors["x_meteo"][val_idx],
                tensors["x_static"],
                tensors["adj"],
                tensors["x_history"][val_idx],
            )
            val_loss = masked_mse(val_pred, tensors["y"][val_idx], tensors["mask"][val_idx])

        train_loss = float(loss.detach().cpu())
        val_loss_value = float(val_loss.detach().cpu())
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss_value})

        if val_loss_value < best_val:
            best_val = val_loss_value
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_std = model(
            tensors["x_ndvi"],
            tensors["x_meteo"],
            tensors["x_static"],
            tensors["adj"],
            tensors["x_history"],
        )
    pred = y_scaler.inverse_target(pred_std.detach().cpu().numpy()) + target_base

    metrics = {}
    prediction_rows = []
    for split, idx in splits.items():
        if len(idx) == 0:
            continue
        split_mask = raw["mask"][idx]
        metrics[split] = compute_metrics(raw["y"][idx], pred[idx], split_mask)
        for local_pos, year_pos in enumerate(idx):
            for region_pos, region_name in enumerate(raw["region_names"]):
                if not raw["mask"][year_pos, region_pos]:
                    continue
                prediction_rows.append(
                    {
                        "split": split,
                        "year": int(years[year_pos]),
                        "region_id": int(raw["region_ids"][region_pos]),
                        "region_name": str(region_name),
                        "region_cn": str(raw["region_names_cn"][region_pos]),
                        "y_true": float(raw["y"][year_pos, region_pos]),
                        "y_pred": float(pred[year_pos, region_pos]),
                        "abs_error": float(abs(pred[year_pos, region_pos] - raw["y"][year_pos, region_pos])),
                    }
                )

    baseline = {}
    for split in ("val", "test"):
        idx = splits[split]
        if len(idx) == 0:
            continue
        baseline_pred = previous_year_baseline(raw["y"], years, idx, splits["train"])
        baseline[split] = compute_metrics(raw["y"][idx], baseline_pred, raw["mask"][idx])

    metrics["previous_year_baseline"] = baseline
    metrics["best_epoch"] = best_epoch
    metrics["best_val_loss_standardized"] = best_val

    history_df = pd.DataFrame(history)
    predictions_df = pd.DataFrame(prediction_rows)
    history_df.to_csv(args.output_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(args.output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": {
            "ndvi_dim": int(x_ndvi.shape[-1]),
            "meteo_dim": int(x_meteo.shape[-1]),
            "static_dim": int(x_static.shape[-1]),
            "history_dim": int(x_history.shape[-1]),
            "hidden_dim": int(args.hidden_dim),
            "dropout": float(args.dropout),
            "use_history": bool(use_history),
            "target_mode": "residual_from_lag1" if use_history else "direct",
        },
        "scalers": {
            "ndvi": asdict(ndvi_scaler),
            "meteo": asdict(meteo_scaler),
            "history": asdict(history_scaler),
            "static": asdict(static_scaler),
            "target": asdict(y_scaler),
        },
        "feature_names": {
            "ndvi": [str(x) for x in raw["ndvi_features"]],
            "meteo": [str(x) for x in raw["meteo_features"]],
            "history": [str(x) for x in raw.get("history_features", [])],
            "static": [str(x) for x in raw["static_features"]],
        },
        "years": years.tolist(),
        "region_names": [str(x) for x in raw["region_names"]],
        "region_names_cn": [str(x) for x in raw["region_names_cn"]],
        "metrics": metrics,
    }
    torch.save(checkpoint, args.output_dir / "checkpoints" / "best_model.pt")
    plot_outputs(history_df, predictions_df, args.output_dir)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
