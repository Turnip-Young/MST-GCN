from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


CN_TO_EN = {
    "郑州市": "Zhengzhou",
    "开封市": "Kaifeng",
    "洛阳市": "Luoyang",
    "平顶山市": "Pingdingshan",
    "安阳市": "Anyang",
    "鹤壁市": "Hebi",
    "新乡市": "Xinxiang",
    "焦作市": "Jiaozuo",
    "濮阳市": "Puyang",
    "许昌市": "Xuchang",
    "漯河市": "Luohe",
    "三门峡市": "Sanmenxia",
    "南阳市": "Nanyang",
    "商丘市": "Shangqiu",
    "信阳市": "Xinyang",
    "周口市": "Zhoukou",
    "驻马店市": "Zhumadian",
    "济源市": "Jiyuan",
}

EN_TO_CN = {v: k for k, v in CN_TO_EN.items()}
WHEAT_MONTHS = [10, 11, 12, 1, 2, 3, 4, 5, 6]
MONTH_TO_PERIOD = {month: idx for idx, month in enumerate(WHEAT_MONTHS)}
HISTORY_FEATURES = [
    "lag1_yield",
    "lag2_yield",
    "rolling3_yield",
    "delta1_yield",
    "lag1_missing",
    "lag2_missing",
    "rolling3_missing",
]

YEAR_COLS = ["年份", "年度", "year", "Year"]
CITY_COLS = ["地市", "城市", "地区", "region_cn", "city", "City"]
YIELD_COLS = ["小麦单产(kg/ha)", "小麦单产", "单产", "yield_kg_ha", "yield"]
SOWN_AREA_COLS = ["小麦播种面积", "播种面积", "sown_area"]
PRODUCTION_COLS = ["小麦总产量", "总产量", "production"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess multimodal Henan winter wheat data into graph tensors."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("raw_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--k-neighbors", type=int, default=4)
    return parser.parse_args()


def clean_cn_city(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return re.sub(r"\s+", "", text).strip()


def add_crop_calendar(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out[out[date_col].dt.month.isin(WHEAT_MONTHS)].copy()
    month = out[date_col].dt.month
    out["year"] = np.where(month >= 10, out[date_col].dt.year + 1, out[date_col].dt.year)
    out["month"] = month
    out["period"] = month.map(MONTH_TO_PERIOD).astype(int)
    return out


def pick_column(df: pd.DataFrame, exact_names: list[str], contains: tuple[str, ...] = ()) -> object | None:
    columns = list(df.columns)
    by_name = {str(col).strip(): col for col in columns}
    for name in exact_names:
        if name in by_name:
            return by_name[name]
    if contains:
        lowered = tuple(token.lower() for token in contains)
        for col in columns:
            text = str(col).strip().lower()
            if all(token in text for token in lowered):
                return col
    return None


def locate_yield_file(raw_dir: Path) -> Path:
    patterns = ["*单产*.xlsx", "*yield*.xlsx", "*小麦*.xlsx", "*.xlsx"]
    seen: set[Path] = set()
    candidates: list[Path] = []
    for pattern in patterns:
        for path in sorted(raw_dir.glob(pattern)):
            if path.name.startswith("~$") or path in seen:
                continue
            seen.add(path)
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError("Cannot find a yield Excel file in raw_data.")
    return candidates[0]


def normalize_long_yield(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    year_col = pick_column(df, YEAR_COLS)
    city_col = pick_column(df, CITY_COLS)
    yield_col = pick_column(df, YIELD_COLS, contains=("单产",)) or pick_column(df, [], contains=("yield",))
    if year_col is None or city_col is None or yield_col is None:
        raise ValueError("Yield sheet is not in long format.")

    sown_area_col = pick_column(df, SOWN_AREA_COLS, contains=("播种", "面积"))
    production_col = pick_column(df, PRODUCTION_COLS, contains=("总产",))

    out = pd.DataFrame(
        {
            "year": pd.to_numeric(df[year_col], errors="coerce").ffill(),
            "region_cn": df[city_col].map(clean_cn_city),
            "yield_kg_ha": pd.to_numeric(df[yield_col], errors="coerce"),
        }
    )
    out["sown_area"] = (
        pd.to_numeric(df[sown_area_col], errors="coerce") if sown_area_col is not None else np.nan
    )
    out["production"] = (
        pd.to_numeric(df[production_col], errors="coerce") if production_col is not None else np.nan
    )
    out = out.dropna(subset=["year", "region_cn", "yield_kg_ha"]).copy()
    out["year"] = out["year"].astype(int)
    return out


def normalize_wide_yield(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    year_col = pick_column(df, YEAR_COLS)
    if year_col is None:
        raise ValueError("Yield sheet is not in wide format.")

    city_cols = [col for col in df.columns if col != year_col and clean_cn_city(col) in CN_TO_EN]
    if not city_cols:
        raise ValueError("Yield sheet is not in wide format.")

    long_df = df.melt(
        id_vars=[year_col],
        value_vars=city_cols,
        var_name="地市",
        value_name="小麦单产(kg/ha)",
    )
    return normalize_long_yield(long_df)


def read_yield_excel(path: Path) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    errors = []
    for sheet_name in xl.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet_name)
        for normalizer in (normalize_long_yield, normalize_wide_yield):
            try:
                return normalizer(df)
            except ValueError as exc:
                errors.append(f"{sheet_name}: {exc}")
    raise ValueError(f"Cannot parse yield Excel file {path.name}. Tried sheets: {errors}")


def load_yield_panel(raw_dir: Path, region_order: list[str]) -> pd.DataFrame:
    y_path = locate_yield_file(raw_dir)
    df = read_yield_excel(y_path)
    df["region_name"] = df["region_cn"].map(CN_TO_EN)

    missing = sorted(df.loc[df["region_name"].isna(), "region_cn"].unique())
    if missing:
        raise ValueError(f"Unmapped Chinese city names in yield table: {missing}")

    out = df[["year", "region_name", "region_cn", "sown_area", "production", "yield_kg_ha"]].copy()
    out["region_name"] = pd.Categorical(out["region_name"], region_order, ordered=True)
    out = out.sort_values(["year", "region_name"]).reset_index(drop=True)
    out["region_name"] = out["region_name"].astype(str)
    out.attrs["source_file"] = y_path.name
    return out


def load_static(raw_dir: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    static = pd.read_csv(raw_dir / "static_region.csv")
    static = static.sort_values("region_id").reset_index(drop=True)
    region_order = static["region_name"].tolist()
    static["region_cn"] = static["region_name"].map(EN_TO_CN)

    soil_dummies = pd.get_dummies(static["soil_type"], prefix="soil", dtype=float)
    numeric_cols = [
        "lat",
        "lon",
        "elevation_m",
        "soil_quality",
        "phh2o",
        "soc_g_kg",
        "clay_pct",
        "sand_pct",
        "silt_pct",
        "cec_cmol_kg",
        "nitrogen_g_kg",
        "irrigated_ratio",
    ]
    feature_df = pd.concat([static[numeric_cols], soil_dummies], axis=1)
    static_features = feature_df.columns.tolist()

    static_out = pd.concat(
        [static[["region_id", "region_name", "region_cn", "soil_type"]], feature_df],
        axis=1,
    )
    return static_out, region_order, static_features


def fill_by_year_period(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = panel.copy()
    for col in cols:
        out[col] = out.groupby(["year", "period"], observed=False)[col].transform(
            lambda s: s.fillna(s.mean())
        )
        out[col] = out.groupby("period", observed=False)[col].transform(lambda s: s.fillna(s.mean()))
        out[col] = out[col].fillna(out[col].mean())
    return out


def aggregate_ndvi(raw_dir: Path, years: list[int], region_order: list[str]) -> tuple[pd.DataFrame, list[str]]:
    ndvi = pd.read_csv(raw_dir / "Henan_Wheat_NDVI.csv")
    ndvi = ndvi.rename(columns={"ADM2_NAME": "region_name", "mean": "ndvi"})
    ndvi = add_crop_calendar(ndvi)
    ndvi = ndvi[ndvi["year"].isin(years)].copy()

    agg = (
        ndvi.groupby(["year", "region_name", "period"], observed=False)["ndvi"]
        .agg(ndvi_mean="mean", ndvi_max="max", ndvi_min="min", ndvi_std="std", ndvi_obs_count="count")
        .reset_index()
    )
    agg["ndvi_std"] = agg["ndvi_std"].fillna(0.0)

    grid = pd.MultiIndex.from_product(
        [years, region_order, range(len(WHEAT_MONTHS))], names=["year", "region_name", "period"]
    ).to_frame(index=False)
    panel = grid.merge(agg, on=["year", "region_name", "period"], how="left")
    panel["month"] = panel["period"].map({v: k for k, v in MONTH_TO_PERIOD.items()})
    panel["ndvi_was_missing"] = panel["ndvi_mean"].isna().astype(float)
    panel["ndvi_obs_count"] = panel["ndvi_obs_count"].fillna(0.0)

    feature_cols = ["ndvi_mean", "ndvi_max", "ndvi_min", "ndvi_std", "ndvi_obs_count", "ndvi_was_missing"]
    panel = fill_by_year_period(panel, ["ndvi_mean", "ndvi_max", "ndvi_min", "ndvi_std"])
    panel = panel[["year", "region_name", "period", "month", *feature_cols]]
    return panel.sort_values(["year", "region_name", "period"]).reset_index(drop=True), feature_cols


def aggregate_meteo(raw_dir: Path, years: list[int], region_order: list[str]) -> tuple[pd.DataFrame, list[str]]:
    meteo = pd.read_csv(raw_dir / "meteo_daily.csv")
    meteo = add_crop_calendar(meteo)
    meteo = meteo[meteo["year"].isin(years)].copy()
    meteo["gdd5"] = np.clip(meteo["tmean"] - 5.0, a_min=0.0, a_max=None)
    meteo["frost_day"] = (meteo["tmin"] < 0.0).astype(float)
    meteo["heat_day"] = (meteo["tmax"] > 30.0).astype(float)
    meteo["rain_day"] = (meteo["precip"] > 0.1).astype(float)

    mean_cols = [
        "tmean",
        "tmax",
        "tmin",
        "dtr",
        "dewpoint",
        "rh2m",
        "solar_rad",
        "wind2m",
        "soil_moisture_top",
        "soil_moisture_root",
        "vpd_kpa",
    ]
    agg_spec = {f"{col}_mean": (col, "mean") for col in mean_cols}
    agg_spec.update(
        {
            "precip_sum": ("precip", "sum"),
            "pet_sum": ("pet_hargreaves", "sum"),
            "gdd5_sum": ("gdd5", "sum"),
            "frost_days": ("frost_day", "sum"),
            "heat_days": ("heat_day", "sum"),
            "rain_days": ("rain_day", "sum"),
            "meteo_obs_days": ("date", "count"),
        }
    )
    agg = (
        meteo.groupby(["year", "region_name", "period"], observed=False)
        .agg(**agg_spec)
        .reset_index()
    )

    grid = pd.MultiIndex.from_product(
        [years, region_order, range(len(WHEAT_MONTHS))], names=["year", "region_name", "period"]
    ).to_frame(index=False)
    panel = grid.merge(agg, on=["year", "region_name", "period"], how="left")
    panel["month"] = panel["period"].map({v: k for k, v in MONTH_TO_PERIOD.items()})
    panel["meteo_was_missing"] = panel["meteo_obs_days"].isna().astype(float)
    panel["meteo_obs_days"] = panel["meteo_obs_days"].fillna(0.0)

    feature_cols = [col for col in panel.columns if col.endswith("_mean")]
    feature_cols += [
        "precip_sum",
        "pet_sum",
        "gdd5_sum",
        "frost_days",
        "heat_days",
        "rain_days",
        "meteo_obs_days",
        "meteo_was_missing",
    ]
    fill_cols = [col for col in feature_cols if col not in {"meteo_obs_days", "meteo_was_missing"}]
    panel = fill_by_year_period(panel, fill_cols)
    panel = panel[["year", "region_name", "period", "month", *feature_cols]]
    return panel.sort_values(["year", "region_name", "period"]).reset_index(drop=True), feature_cols


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def build_graph(static_out: pd.DataFrame, k_neighbors: int) -> tuple[pd.DataFrame, np.ndarray]:
    coords = static_out[["lat", "lon"]].to_numpy(dtype=float)
    n_regions = len(coords)
    distances = np.zeros((n_regions, n_regions), dtype=np.float32)
    for i in range(n_regions):
        for j in range(n_regions):
            distances[i, j] = haversine_km(coords[i, 0], coords[i, 1], coords[j, 0], coords[j, 1])

    edge_pairs: set[tuple[int, int]] = {(i, i) for i in range(n_regions)}
    for i in range(n_regions):
        nearest = np.argsort(distances[i])[1 : k_neighbors + 1]
        for j in nearest:
            edge_pairs.add((i, int(j)))
            edge_pairs.add((int(j), i))

    neighbor_distances = [distances[i, j] for i, j in edge_pairs if i != j]
    sigma = float(np.median(neighbor_distances)) if neighbor_distances else 1.0
    sigma = max(sigma, 1e-6)

    adjacency = np.zeros((n_regions, n_regions), dtype=np.float32)
    rows = []
    names = static_out["region_name"].tolist()
    ids = static_out["region_id"].tolist()
    for i, j in sorted(edge_pairs):
        distance = float(distances[i, j])
        weight = 1.0 if i == j else math.exp(-((distance / sigma) ** 2))
        adjacency[i, j] = max(adjacency[i, j], weight)
        rows.append(
            {
                "source_idx": i,
                "target_idx": j,
                "source_region_id": ids[i],
                "target_region_id": ids[j],
                "source_region": names[i],
                "target_region": names[j],
                "distance_km": distance,
                "weight": weight,
            }
        )
    return pd.DataFrame(rows), adjacency


def make_history_features(y: np.ndarray) -> np.ndarray:
    n_years, n_regions = y.shape
    global_mean = float(np.nanmean(y))
    region_mean = np.nanmean(y, axis=0)
    region_mean = np.where(np.isnan(region_mean), global_mean, region_mean).astype(np.float32)
    history = np.zeros((n_years, n_regions, len(HISTORY_FEATURES)), dtype=np.float32)

    for yi in range(n_years):
        for ri in range(n_regions):
            fill_value = float(region_mean[ri])
            lag1_raw = y[yi - 1, ri] if yi >= 1 else np.nan
            lag2_raw = y[yi - 2, ri] if yi >= 2 else np.nan
            rolling_raw = np.nanmean(y[max(0, yi - 3) : yi, ri]) if yi > 0 else np.nan

            lag1_missing = float(np.isnan(lag1_raw))
            lag2_missing = float(np.isnan(lag2_raw))
            rolling_missing = float(np.isnan(rolling_raw))

            lag1 = fill_value if np.isnan(lag1_raw) else float(lag1_raw)
            lag2 = fill_value if np.isnan(lag2_raw) else float(lag2_raw)
            rolling3 = fill_value if np.isnan(rolling_raw) else float(rolling_raw)
            delta1 = 0.0 if lag1_missing or lag2_missing else lag1 - lag2

            history[yi, ri] = [
                lag1,
                lag2,
                rolling3,
                delta1,
                lag1_missing,
                lag2_missing,
                rolling_missing,
            ]
    return history


def build_arrays(
    yield_panel: pd.DataFrame,
    temporal_panel: pd.DataFrame,
    static_out: pd.DataFrame,
    ndvi_features: list[str],
    meteo_features: list[str],
    static_features: list[str],
    adjacency: np.ndarray,
    out_dir: Path,
) -> None:
    years = sorted(yield_panel["year"].unique().tolist())
    regions = static_out["region_name"].tolist()
    region_ids = static_out["region_id"].to_numpy()
    n_years, n_regions, n_periods = len(years), len(regions), len(WHEAT_MONTHS)

    x_ndvi = np.zeros((n_years, n_regions, n_periods, len(ndvi_features)), dtype=np.float32)
    x_meteo = np.zeros((n_years, n_regions, n_periods, len(meteo_features)), dtype=np.float32)
    x_static = static_out[static_features].to_numpy(dtype=np.float32)
    y = np.full((n_years, n_regions), np.nan, dtype=np.float32)
    sown_area = np.full((n_years, n_regions), np.nan, dtype=np.float32)
    production = np.full((n_years, n_regions), np.nan, dtype=np.float32)

    temporal_index = temporal_panel.set_index(["year", "region_name", "period"])
    yield_index = yield_panel.set_index(["year", "region_name"])

    for yi, year in enumerate(years):
        for ri, region in enumerate(regions):
            row = yield_index.loc[(year, region)]
            y[yi, ri] = float(row["yield_kg_ha"])
            if not pd.isna(row["sown_area"]):
                sown_area[yi, ri] = float(row["sown_area"])
            if not pd.isna(row["production"]):
                production[yi, ri] = float(row["production"])
            for period in range(n_periods):
                trow = temporal_index.loc[(year, region, period)]
                x_ndvi[yi, ri, period] = trow[ndvi_features].to_numpy(dtype=np.float32)
                x_meteo[yi, ri, period] = trow[meteo_features].to_numpy(dtype=np.float32)

    x_history = make_history_features(y)
    mask = ~np.isnan(y)
    np.savez_compressed(
        out_dir / "dataset.npz",
        years=np.asarray(years, dtype=np.int32),
        region_ids=region_ids,
        region_names=np.asarray(regions),
        region_names_cn=np.asarray([EN_TO_CN.get(name, name) for name in regions]),
        months=np.asarray(WHEAT_MONTHS, dtype=np.int32),
        x_ndvi=x_ndvi,
        x_meteo=x_meteo,
        x_history=x_history,
        x_static=x_static,
        y=y,
        mask=mask,
        sown_area=sown_area,
        production=production,
        adj=adjacency,
        ndvi_features=np.asarray(ndvi_features),
        meteo_features=np.asarray(meteo_features),
        history_features=np.asarray(HISTORY_FEATURES),
        static_features=np.asarray(static_features),
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    static_out, region_order, static_features = load_static(args.raw_dir)
    yield_panel = load_yield_panel(args.raw_dir, region_order)
    years = sorted(yield_panel["year"].unique().tolist())

    ndvi_panel, ndvi_features = aggregate_ndvi(args.raw_dir, years, region_order)
    meteo_panel, meteo_features = aggregate_meteo(args.raw_dir, years, region_order)
    temporal_panel = ndvi_panel.merge(
        meteo_panel, on=["year", "region_name", "period", "month"], how="inner"
    ).sort_values(["year", "region_name", "period"])

    edges, adjacency = build_graph(static_out, args.k_neighbors)
    build_arrays(
        yield_panel,
        temporal_panel,
        static_out,
        ndvi_features,
        meteo_features,
        static_features,
        adjacency,
        args.out_dir,
    )

    yield_panel.to_csv(args.out_dir / "yield_panel.csv", index=False, encoding="utf-8-sig")
    temporal_panel.to_csv(args.out_dir / "temporal_panel.csv", index=False, encoding="utf-8-sig")
    static_out.to_csv(args.out_dir / "region_meta.csv", index=False, encoding="utf-8-sig")
    edges.to_csv(args.out_dir / "graph_edges.csv", index=False, encoding="utf-8-sig")

    summary = {
        "yield_source_file": yield_panel.attrs.get("source_file", ""),
        "years": years,
        "year_range": [int(min(years)), int(max(years))],
        "n_regions": len(region_order),
        "n_periods": len(WHEAT_MONTHS),
        "ndvi_features": ndvi_features,
        "meteo_features": meteo_features,
        "history_features": HISTORY_FEATURES,
        "static_features": static_features,
        "missing_ndvi_rows_after_imputation": int(temporal_panel["ndvi_was_missing"].sum()),
        "missing_meteo_rows_after_imputation": int(temporal_panel["meteo_was_missing"].sum()),
        "graph_edges": int(len(edges)),
    }
    (args.out_dir / "preprocess_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
