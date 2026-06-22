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

from .model import MultiModalYieldNet
from .train import (
    Standardizer,
    compute_metrics,
    load_npz,
    masked_mse,
    previous_year_baseline,
    split_indices,
    target_base_from_history,
)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    category: str
    temporal_encoder: str
    use_graph: bool
    use_ndvi: bool
    use_meteo: bool
    use_static: bool
    use_history: bool = False


PAPER_EXPERIMENTS = [
    ExperimentConfig("gru_meteo_history", "history_fusion", "gru", False, False, True, False, True),
    ExperimentConfig("tcn_meteo_history", "history_fusion", "tcn", False, False, True, False, True),
    ExperimentConfig("tcn_gcn_meteo_static_history", "history_fusion", "tcn", True, False, True, True, True),
]

ABLATION_EXPERIMENTS = [
    ExperimentConfig("tcn_gcn_meteo_static_history", "ablation_full", "tcn", True, False, True, True, True),
    ExperimentConfig("tcn_meteo_history", "ablation", "tcn", False, False, True, False, True),
    ExperimentConfig("gcn_static_history", "ablation", "tcn", True, False, False, True, True),
    ExperimentConfig("tcn_mlp_meteo_static_history", "ablation", "tcn", False, False, True, True, True),
]

HISTORY_EXPERIMENTS = [
    ExperimentConfig("gru_meteo_history", "history_fusion", "gru", False, False, True, False, True),
    ExperimentConfig("tcn_meteo_history", "history_fusion", "tcn", False, False, True, False, True),
    ExperimentConfig("gcn_static_history", "history_fusion", "tcn", True, False, False, True, True),
    ExperimentConfig("tcn_mlp_meteo_static_history", "history_fusion", "tcn", False, False, True, True, True),
    ExperimentConfig("tcn_gcn_meteo_static_history", "history_fusion", "tcn", True, False, True, True, True),
]

PAPER_NAMES = {cfg.name for cfg in PAPER_EXPERIMENTS}
EXPERIMENTS = (
    PAPER_EXPERIMENTS
    + [cfg for cfg in ABLATION_EXPERIMENTS if cfg.name not in PAPER_NAMES]
    + [cfg for cfg in HISTORY_EXPERIMENTS if cfg.name not in PAPER_NAMES]
)

PAPER_ML_BASELINES = [
    {
        "name": "rf_meteo_static_history",
        "category": "machine_learning",
        "use_meteo": True,
        "use_static": True,
        "use_history": True,
    },
    {
        "name": "svr_meteo_static_history",
        "category": "machine_learning",
        "use_meteo": True,
        "use_static": True,
        "use_history": True,
    },
]

HISTORY_ML_BASELINES = [
    {
        "name": "rf_meteo_history",
        "category": "machine_learning",
        "use_meteo": True,
        "use_static": False,
        "use_history": True,
    },
    {
        "name": "rf_meteo_static_history",
        "category": "machine_learning",
        "use_meteo": True,
        "use_static": True,
        "use_history": True,
    },
    {
        "name": "svr_meteo_static_history",
        "category": "machine_learning",
        "use_meteo": True,
        "use_static": True,
        "use_history": True,
    },
]

PAPER_ML_NAMES = {item["name"] for item in PAPER_ML_BASELINES}
ML_BASELINES = PAPER_ML_BASELINES + [item for item in HISTORY_ML_BASELINES if item["name"] not in PAPER_ML_NAMES]

PAPER_TABLE_ORDER = [
    "tcn_gcn_meteo_static_history",
    "tcn_meteo_history",
    "svr_meteo_static_history",
    "rf_meteo_static_history",
    "gru_meteo_history",
]

PAPER_DISPLAY_NAMES = {
    "tcn_gcn_meteo_static_history": "MST-GCN",
    "tcn_meteo_history": "TCN",
    "svr_meteo_static_history": "SVR",
    "rf_meteo_static_history": "RF",
    "gru_meteo_history": "GRU",
}

DISPLAY_NAMES = {
    "rf_meteo": "RF(气象)",
    "rf_meteo_static": "RF(气象+土壤高程)",
    "svr_meteo_static": "SVR(气象+土壤高程)",
    "gru_meteo": "GRU(气象)",
    "gru_meteo_history": "GRU(气象+历史单产)",
    "gru_meteo_static": "GRU(气象+土壤高程)",
    "tcn_meteo": "TCN(气象)",
    "tcn_meteo_history": "TCN(气象+历史单产)",
    "tcn_meteo_static": "TCN(气象+土壤高程)",
    "tcn_gcn_meteo_static": "TCN+GCN(气象+土壤高程)",
    "gcn_static": "GCN(土壤高程)",
    "gcn_static_history": "GCN(土壤高程+历史单产)",
    "tcn_mlp_meteo_static": "TCN+MLP(气象+土壤高程)",
    "rf_meteo_history": "RF(气象+历史单产)",
    "rf_meteo_static_history": "RF(气象+土壤高程+历史单产)",
    "svr_meteo_static_history": "SVR(气象+土壤高程+历史单产)",
    "tcn_mlp_meteo_static_history": "TCN+MLP(气象+土壤高程+历史单产)",
    "tcn_gcn_meteo_static_history": "TCN+GCN(气象+土壤高程+历史单产)",
}

ABLATION_COMPONENT_NOTES = {
    "tcn_gcn_meteo_static": "完整模型",
    "tcn_meteo": "去掉GCN和土壤高程分支",
    "gcn_static": "去掉TCN和气象时序分支",
    "tcn_mlp_meteo_static": "用MLP替代GCN融合静态特征",
    "tcn_gcn_meteo_static_history": "完整模型，加入历史单产残差",
    "tcn_meteo_history": "去掉GCN和土壤高程分支，保留气象和历史单产",
    "gcn_static_history": "去掉TCN和气象时序分支，保留GCN、静态特征和历史单产",
    "tcn_mlp_meteo_static_history": "用MLP替代GCN融合静态特征，保留历史单产",
}

ABLATION_FULL_NAME = ABLATION_EXPERIMENTS[0].name

ABLATION_TABLE_ORDER = [
    "tcn_gcn_meteo_static_history",
    "tcn_meteo_history",
    "gcn_static_history",
    "tcn_mlp_meteo_static_history",
]

ABLATION_DISPLAY_NAMES = {
    "tcn_gcn_meteo_static_history": "MST-GCN",
    "tcn_meteo_history": "TCN",
    "gcn_static_history": "GCN",
    "tcn_mlp_meteo_static_history": "TCN+MLP",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run temporal, spatial, and ablation experiments.")
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/dataset.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-end-year", type=int, default=2020)
    parser.add_argument("--val-end-year", type=int, default=2022)
    parser.add_argument(
        "--suite",
        choices=["paper", "ablation", "all"],
        default="paper",
        help="paper runs the five-model MST-GCN/TCN/SVR/RF/GRU comparison; ablation runs graph/static checks.",
    )
    parser.add_argument(
        "--metric-split",
        "--paper-split",
        dest="metric_split",
        choices=["val", "test"],
        default="test",
        help="Which split to use when writing the paper and ablation comparison tables.",
    )
    parser.add_argument(
        "--static-feature-set",
        choices=["agronomic", "all"],
        default="agronomic",
        help="agronomic excludes latitude/longitude and keeps soil, elevation, irrigation features.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional experiment names to run. Defaults to all configured experiments.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def experiment_pool_for_suite(suite: str) -> list[ExperimentConfig]:
    if suite == "paper":
        return PAPER_EXPERIMENTS
    if suite == "ablation":
        return ABLATION_EXPERIMENTS
    if suite == "all":
        return EXPERIMENTS
    raise ValueError(f"Unsupported experiment suite: {suite}")


def select_static_indices(raw: dict[str, np.ndarray], feature_set: str) -> np.ndarray:
    feature_names = [str(name) for name in raw["static_features"]]
    if feature_set == "all":
        return np.arange(len(feature_names))
    keep = [idx for idx, name in enumerate(feature_names) if name not in {"lat", "lon"}]
    return np.asarray(keep, dtype=int)


def make_scaled_tensors(
    raw: dict[str, np.ndarray],
    splits: dict[str, np.ndarray],
    device: torch.device,
    static_indices: np.ndarray,
) -> tuple[dict, dict]:
    ndvi_scaler = Standardizer.fit(raw["x_ndvi"][splits["train"]])
    meteo_scaler = Standardizer.fit(raw["x_meteo"][splits["train"]])
    x_history_raw = raw.get(
        "x_history",
        np.zeros((*raw["y"].shape, 0), dtype=np.float32),
    ).astype(np.float32)
    use_history = x_history_raw.shape[-1] > 0
    history_scaler = Standardizer.fit(x_history_raw[splits["train"]]) if use_history else Standardizer([], [])
    static_scaler = Standardizer.fit(raw["x_static"][:, static_indices])
    y_scaler = Standardizer.fit_target(raw["y"][splits["train"]], raw["mask"][splits["train"]])

    x_ndvi = ndvi_scaler.transform(raw["x_ndvi"]).astype(np.float32)
    x_meteo = meteo_scaler.transform(raw["x_meteo"]).astype(np.float32)
    x_history = history_scaler.transform(x_history_raw).astype(np.float32) if use_history else x_history_raw
    x_static = static_scaler.transform(raw["x_static"][:, static_indices]).astype(np.float32)
    y_std = y_scaler.transform(raw["y"][..., None]).squeeze(-1).astype(np.float32)
    y_std = np.nan_to_num(y_std, nan=0.0)

    tensors = {
        "x_ndvi": torch.tensor(x_ndvi, dtype=torch.float32, device=device),
        "x_meteo": torch.tensor(x_meteo, dtype=torch.float32, device=device),
        "x_history": torch.tensor(x_history, dtype=torch.float32, device=device),
        "x_static": torch.tensor(x_static, dtype=torch.float32, device=device),
        "adj": torch.tensor(raw["adj"], dtype=torch.float32, device=device),
        "y": torch.tensor(y_std, dtype=torch.float32, device=device),
        "mask": torch.tensor(raw["mask"].astype(bool), dtype=torch.bool, device=device),
    }
    scalers = {
        "ndvi": asdict(ndvi_scaler),
        "meteo": asdict(meteo_scaler),
        "history": asdict(history_scaler),
        "static": asdict(static_scaler),
        "target": asdict(y_scaler),
        "_target_obj": y_scaler,
    }
    return tensors, scalers


def train_one(
    cfg: ExperimentConfig,
    raw: dict[str, np.ndarray],
    tensors: dict[str, torch.Tensor],
    target_scaler: Standardizer,
    splits: dict[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, pd.DataFrame]:
    set_seed(args.seed)
    use_residual_target = cfg.use_history and "x_history" in raw and raw["x_history"].shape[-1] > 0
    target_base = target_base_from_history(raw.get("x_history", np.zeros((*raw["y"].shape, 0))), use_residual_target)
    if use_residual_target:
        target_values = raw["y"] - target_base
        local_target_scaler = Standardizer.fit_target(target_values[splits["train"]], raw["mask"][splits["train"]])
        y_std = local_target_scaler.transform(target_values[..., None]).squeeze(-1).astype(np.float32)
        y_tensor = torch.tensor(np.nan_to_num(y_std, nan=0.0), dtype=torch.float32, device=device)
    else:
        local_target_scaler = target_scaler
        y_tensor = tensors["y"]

    model = MultiModalYieldNet(
        ndvi_dim=int(raw["x_ndvi"].shape[-1]),
        meteo_dim=int(raw["x_meteo"].shape[-1]),
        static_dim=int(tensors["x_static"].shape[-1]),
        history_dim=int(tensors["x_history"].shape[-1]),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        temporal_encoder=cfg.temporal_encoder,
        use_graph=cfg.use_graph,
        use_ndvi=cfg.use_ndvi,
        use_meteo=cfg.use_meteo,
        use_static=cfg.use_static,
        use_history=cfg.use_history,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    train_idx = torch.tensor(splits["train"], dtype=torch.long, device=device)
    val_idx = torch.tensor(splits["val"], dtype=torch.long, device=device)

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = []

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
        loss = masked_mse(pred, y_tensor[train_idx], tensors["mask"][train_idx])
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
            val_loss = masked_mse(val_pred, y_tensor[val_idx], tensors["mask"][val_idx])

        train_loss = float(loss.detach().cpu())
        val_loss_value = float(val_loss.detach().cpu())
        history.append(
            {
                "experiment": cfg.name,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss_value,
            }
        )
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
    pred = local_target_scaler.inverse_target(pred_std.detach().cpu().numpy()) + target_base

    metrics = {
        "experiment": cfg.name,
        "category": cfg.category,
        "temporal_encoder": cfg.temporal_encoder,
        "use_graph": cfg.use_graph,
        "use_ndvi": cfg.use_ndvi,
        "use_meteo": cfg.use_meteo,
        "use_static": cfg.use_static,
        "use_history": cfg.use_history,
        "target_mode": "residual_from_lag1" if use_residual_target else "direct",
        "best_epoch": best_epoch,
        "best_val_loss_standardized": best_val,
    }
    for split, idx in splits.items():
        if len(idx) == 0:
            continue
        split_metrics = compute_metrics(raw["y"][idx], pred[idx], raw["mask"][idx])
        for key, value in split_metrics.items():
            metrics[f"{split}_{key}"] = value

    return metrics, pd.DataFrame(history)


def vector_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mask = np.ones_like(y_true, dtype=bool)
    return compute_metrics(y_true.reshape(1, -1), y_pred.reshape(1, -1), mask.reshape(1, -1))


def make_tabular_samples(
    raw: dict[str, np.ndarray],
    year_idx: np.ndarray,
    use_meteo: bool,
    use_static: bool,
    use_history: bool,
    static_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_rows = []
    y_rows = []
    base_rows = []
    n_regions = raw["x_static"].shape[0]
    for yi in year_idx:
        for ri in range(n_regions):
            if not raw["mask"][yi, ri]:
                continue
            parts = []
            if use_meteo:
                parts.append(raw["x_meteo"][yi, ri].reshape(-1))
            if use_static:
                parts.append(raw["x_static"][ri, static_indices].reshape(-1))
            if use_history:
                if "x_history" not in raw:
                    raise ValueError("x_history is required for history baselines. Run src.preprocess again.")
                parts.append(raw["x_history"][yi, ri].reshape(-1))
            if not parts:
                raise ValueError("At least one tabular input group must be enabled.")
            features = np.concatenate(parts)
            x_rows.append(features)
            y_rows.append(raw["y"][yi, ri])
            if use_history and "x_history" in raw and raw["x_history"].shape[-1] > 0:
                base_rows.append(raw["x_history"][yi, ri, 0])
            else:
                base_rows.append(0.0)
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.float32),
        np.asarray(base_rows, dtype=np.float32),
    )


def train_ml_baseline(
    baseline: dict,
    raw: dict[str, np.ndarray],
    splits: dict[str, np.ndarray],
    seed: int,
    static_indices: np.ndarray,
) -> dict:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    use_meteo = bool(baseline["use_meteo"])
    use_static = bool(baseline["use_static"])
    use_history = bool(baseline.get("use_history", False))
    x_train, y_train, base_train = make_tabular_samples(
        raw, splits["train"], use_meteo, use_static, use_history, static_indices
    )
    y_fit = y_train - base_train if use_history else y_train
    if baseline["name"].startswith("rf_"):
        model = RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
    elif baseline["name"].startswith("svr_"):
        model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10000.0, epsilon=5.0, gamma=0.001))
    else:
        raise ValueError(f"Unsupported ML baseline: {baseline['name']}")

    model.fit(x_train, y_fit)
    row = {
        "experiment": baseline["name"],
        "category": baseline["category"],
        "temporal_encoder": "none",
        "use_graph": False,
        "use_ndvi": False,
        "use_meteo": use_meteo,
        "use_static": use_static,
        "use_history": use_history,
        "best_epoch": 0,
        "best_val_loss_standardized": np.nan,
    }
    for split, idx in splits.items():
        if len(idx) == 0:
            continue
        x_split, y_split, base_split = make_tabular_samples(
            raw, idx, use_meteo, use_static, use_history, static_indices
        )
        pred = model.predict(x_split)
        if use_history:
            pred = pred + base_split
        split_metrics = vector_metrics(y_split, pred)
        for key, value in split_metrics.items():
            row[f"{split}_{key}"] = value
    return row


def baseline_rows(raw: dict[str, np.ndarray], splits: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    years = raw["years"].astype(int)
    for split in ("val", "test"):
        idx = splits[split]
        if len(idx) == 0:
            continue
        pred = previous_year_baseline(raw["y"], years, idx, splits["train"])
        metrics = compute_metrics(raw["y"][idx], pred, raw["mask"][idx])
        rows.append(
            {
                "experiment": f"previous_year_baseline_{split}",
                "category": "statistical_baseline",
                "temporal_encoder": "none",
                "use_graph": False,
                "use_ndvi": False,
                "use_meteo": False,
                "use_static": False,
                "best_epoch": 0,
                f"{split}_mse": metrics["mse"],
                f"{split}_mae": metrics["mae"],
                f"{split}_rmse": metrics["rmse"],
                f"{split}_mape": metrics["mape"],
                f"{split}_r2": metrics["r2"],
            }
        )
    return rows


def metric_value(row: pd.Series | dict, key: str) -> float:
    value = row.get(key, np.nan)
    return float(value) if pd.notna(value) else float("nan")


METRIC_TABLE_COLUMNS = ["MSE", "MAE", "RMSE/(kg·hm^-2)", "MAPE/%", "R^2"]


def metric_table_values(row: pd.Series, split: str) -> dict[str, float]:
    rmse = metric_value(row, f"{split}_rmse")
    mse = metric_value(row, f"{split}_mse")
    if np.isnan(mse) and not np.isnan(rmse):
        mse = rmse**2
    return {
        "MSE": mse,
        "MAE": metric_value(row, f"{split}_mae"),
        "RMSE/(kg·hm^-2)": rmse,
        "MAPE/%": metric_value(row, f"{split}_mape"),
        "R^2": metric_value(row, f"{split}_r2"),
    }


def format_metric_table(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    for col in METRIC_TABLE_COLUMNS:
        out[col] = out[col].map(lambda value: "" if pd.isna(value) else f"{float(value):.2f}")
    return out


def build_ablation_summary(results: pd.DataFrame) -> pd.DataFrame:
    full = results.loc[results["experiment"] == ABLATION_FULL_NAME]
    if full.empty:
        return pd.DataFrame()
    full_row = full.iloc[0]
    full_val_rmse = metric_value(full_row, "val_rmse")
    full_test_rmse = metric_value(full_row, "test_rmse")
    rows = []
    for name in [cfg.name for cfg in ABLATION_EXPERIMENTS if cfg.name != ABLATION_FULL_NAME]:
        row = results.loc[results["experiment"] == name]
        if row.empty:
            continue
        item = row.iloc[0]
        val_rmse = metric_value(item, "val_rmse")
        test_rmse = metric_value(item, "test_rmse")
        rows.append(
            {
                "ablation": name,
                "ablation_note": ABLATION_COMPONENT_NOTES.get(name, ""),
                "val_rmse": val_rmse,
                "test_rmse": test_rmse,
                "delta_val_rmse_vs_full": val_rmse - full_val_rmse,
                "delta_test_rmse_vs_full": test_rmse - full_test_rmse,
                "interpretation": "positive_delta_means_full_model_is_better",
            }
        )
    return pd.DataFrame(rows)


def build_paper_table(results: pd.DataFrame, output_dir: Path, split: str) -> pd.DataFrame:
    metric_cols = [f"{split}_mae", f"{split}_rmse", f"{split}_mape", f"{split}_r2"]
    table = results.dropna(subset=metric_cols).copy()
    table = table[table["experiment"].isin(PAPER_TABLE_ORDER)]
    if table.empty:
        return pd.DataFrame()
    order = {name: idx for idx, name in enumerate(PAPER_TABLE_ORDER)}
    table["paper_order"] = table["experiment"].map(order)
    table = table.sort_values("paper_order")

    rows = []
    for _, item in table.iterrows():
        rows.append(
            {
                "模型": PAPER_DISPLAY_NAMES.get(str(item["experiment"]), str(item["experiment"])),
                **metric_table_values(item, split),
            }
        )
    display = format_metric_table(pd.DataFrame(rows).reset_index(drop=True))
    display.to_csv(output_dir / "paper_model_comparison.csv", index=False, encoding="utf-8-sig")
    write_markdown_table(display, output_dir / "paper_model_comparison.md")
    plot_paper_table(display, output_dir / "paper_model_comparison.png")
    return display


def build_ablation_table(results: pd.DataFrame, output_dir: Path, split: str) -> pd.DataFrame:
    names = ABLATION_TABLE_ORDER
    table = results[results["experiment"].isin(names)].dropna(
        subset=[f"{split}_mae", f"{split}_rmse", f"{split}_mape", f"{split}_r2"]
    ).copy()
    if table.empty:
        return pd.DataFrame()

    rows = []
    for name in names:
        matched = table.loc[table["experiment"] == name]
        if matched.empty:
            continue
        item = matched.iloc[0]
        rows.append(
            {
                "模型": ABLATION_DISPLAY_NAMES.get(name, name),
                **metric_table_values(item, split),
            }
        )
    out = pd.DataFrame(rows)
    out = format_metric_table(out)
    out.to_csv(output_dir / "ablation_model_comparison.csv", index=False, encoding="utf-8-sig")
    write_markdown_table(out, output_dir / "ablation_model_comparison.md")
    plot_table(out, output_dir / "ablation_model_comparison.png", "Table 9  Ablation model comparison")
    return out


def write_markdown_table(table: pd.DataFrame, path: Path) -> None:
    lines = ["| " + " | ".join(table.columns) + " |"]
    lines.append("| " + " | ".join(["---"] * len(table.columns)) + " |")
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in table.columns) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_table(table: pd.DataFrame, path: Path, title: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    fig_height = 1.0 + 0.42 * len(table)
    fig_width = max(7.6, 1.45 * len(table.columns))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=10)
    cell_text = [[str(value) for value in row] for row in table.to_numpy()]
    mpl_table = ax.table(
        cellText=cell_text,
        colLabels=list(table.columns),
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    mpl_table.auto_set_font_size(False)
    mpl_table.set_fontsize(9.5)
    mpl_table.scale(1.0, 1.35)
    for (row, _), cell in mpl_table.get_celld().items():
        cell.set_edgecolor("#222222")
        cell.set_linewidth(0.8 if row in {0, len(table)} else 0.25)
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#F5F6F7")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_paper_table(table: pd.DataFrame, path: Path) -> None:
    plot_table(table, path, "Table 5  Model comparison")


def plot_experiment_results(results: pd.DataFrame, output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ranking = results.dropna(subset=["test_rmse"]).sort_values("test_rmse")
    if ranking.empty:
        return
    plt.figure(figsize=(9, max(4, 0.4 * len(ranking))))
    plt.barh(ranking["experiment"], ranking["test_rmse"], color="#4C78A8")
    plt.gca().invert_yaxis()
    plt.xlabel("Test RMSE (kg/ha)")
    plt.tight_layout()
    plt.savefig(fig_dir / "experiment_test_rmse_ranking.png", dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = load_npz(args.data_path)
    years = raw["years"].astype(int)
    splits = split_indices(years, args.train_end_year, args.val_end_year)
    if len(splits["train"]) == 0 or len(splits["val"]) == 0:
        raise ValueError("Train and validation splits must both be non-empty.")

    selected_ml = PAPER_ML_BASELINES if args.suite == "paper" else (ML_BASELINES if args.suite == "all" else [])
    selected = experiment_pool_for_suite(args.suite)
    if args.only:
        allowed = set(args.only)
        selected = [cfg for cfg in EXPERIMENTS if cfg.name in allowed]
        selected_ml = [item for item in ML_BASELINES if item["name"] in allowed]
        known = {cfg.name for cfg in selected} | {item["name"] for item in selected_ml}
        missing = sorted(allowed - known)
        if missing:
            raise ValueError(f"Unknown experiment names: {missing}")
    selected_categories = {cfg.category for cfg in selected}
    should_write_ablation = args.suite == "ablation" or any(category.startswith("ablation") for category in selected_categories)
    should_write_paper = args.suite in {"paper", "all"} and bool(selected or selected_ml)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    static_indices = select_static_indices(raw, args.static_feature_set)
    tensors, scalers = make_scaled_tensors(raw, splits, device, static_indices)
    target_scaler = scalers["_target_obj"]

    rows = []
    for baseline in selected_ml:
        print(f"Running {baseline['name']}...")
        rows.append(train_ml_baseline(baseline, raw, splits, args.seed, static_indices))

    histories = []
    for cfg in selected:
        print(f"Running {cfg.name}...")
        metrics, history = train_one(cfg, raw, tensors, target_scaler, splits, args, device)
        rows.append(metrics)
        histories.append(history)

    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "experiment_results.csv", index=False, encoding="utf-8-sig")
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(
            args.output_dir / "experiment_history.csv", index=False, encoding="utf-8-sig"
        )

    ranking = results.dropna(subset=["test_rmse"]).sort_values("test_rmse")
    ranking.to_csv(args.output_dir / "test_ranking.csv", index=False, encoding="utf-8-sig")
    ablation = build_ablation_summary(results) if should_write_ablation else pd.DataFrame()
    if should_write_ablation:
        ablation.to_csv(args.output_dir / "ablation_summary.csv", index=False, encoding="utf-8-sig")
    ablation_table = (
        build_ablation_table(results, args.output_dir, args.metric_split) if should_write_ablation else pd.DataFrame()
    )
    paper_table = build_paper_table(results, args.output_dir, args.metric_split) if should_write_paper else pd.DataFrame()

    payload = {
        "split": {
            "train_years": years[splits["train"]].tolist(),
            "val_years": years[splits["val"]].tolist(),
            "test_years": years[splits["test"]].tolist(),
        },
        "experiments": results.to_dict(orient="records"),
        "ablation_summary": ablation.to_dict(orient="records"),
        "ablation_model_comparison": ablation_table.to_dict(orient="records"),
        "paper_model_comparison": paper_table.to_dict(orient="records"),
    }
    (args.output_dir / "experiment_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_experiment_results(results, args.output_dir)
    if args.suite == "ablation" and not ablation_table.empty:
        print(f"\nAblation comparison ({args.metric_split} split)")
        print(ablation_table.to_string(index=False))
    elif args.suite == "all":
        if not paper_table.empty:
            print(f"\nPaper comparison ({args.metric_split} split)")
            print(paper_table.to_string(index=False))
        if not ablation_table.empty:
            print(f"\nAblation comparison ({args.metric_split} split)")
            print(ablation_table.to_string(index=False))
        if paper_table.empty and ablation_table.empty:
            print(ranking[["experiment", "category", "test_rmse", "test_mae", "test_r2"]].to_string(index=False))
    elif not paper_table.empty:
        print(paper_table.to_string(index=False))
    else:
        print(ranking[["experiment", "category", "test_rmse", "test_mae", "test_r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
