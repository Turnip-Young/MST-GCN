from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MONTH_LABELS = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize spatial and spatiotemporal wheat graphs.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--year", default="2024", help="Crop year such as 2024, or 'all' for multi-year mean.")
    parser.add_argument("--label", choices=["en", "cn", "none"], default="en")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--edge-alpha", type=float, default=0.32)
    parser.add_argument("--space-time-edge-alpha", type=float, default=0.11)
    return parser.parse_args()


def parse_year(value: str) -> int | None:
    text = str(value).strip().lower()
    if text in {"all", "mean", "avg", "average"}:
        return None
    return int(text)


def year_slug(year: int | None) -> str:
    return "all_years" if year is None else str(year)


def year_title(year: int | None, years: list[int] | None = None) -> str:
    if year is not None:
        return str(year)
    if years:
        return f"{min(years)}-{max(years)} mean"
    return "multi-year mean"


def setup_matplotlib(label: str):
    import matplotlib.pyplot as plt

    if label == "cn":
        plt.rcParams["font.sans-serif"] = [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "Arial Unicode MS",
            "DejaVu Sans",
        ]
        plt.rcParams["axes.unicode_minus"] = False
    return plt


def load_inputs(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    region = pd.read_csv(processed_dir / "region_meta.csv")
    edges = pd.read_csv(processed_dir / "graph_edges.csv")

    temporal_path = processed_dir / "temporal_panel.csv"
    yield_path = processed_dir / "yield_panel.csv"
    temporal = pd.read_csv(temporal_path) if temporal_path.exists() else None
    yield_panel = pd.read_csv(yield_path) if yield_path.exists() else None
    return region, edges, temporal, yield_panel


def label_column(region: pd.DataFrame, label: str) -> pd.Series:
    if label == "cn" and "region_cn" in region.columns:
        return region["region_cn"]
    return region["region_name"]


def undirected_edges(edges: pd.DataFrame) -> pd.DataFrame:
    out = edges[edges["source_idx"] != edges["target_idx"]].copy()
    out["a"] = out[["source_idx", "target_idx"]].min(axis=1)
    out["b"] = out[["source_idx", "target_idx"]].max(axis=1)
    return out.drop_duplicates(["a", "b"]).drop(columns=["a", "b"]).reset_index(drop=True)


def attach_yield(region: pd.DataFrame, yield_panel: pd.DataFrame | None, year: int | None) -> tuple[pd.DataFrame, str, list[int]]:
    out = region.copy()
    if yield_panel is None:
        out["plot_value"] = np.nan
        return out, "Yield (kg/ha)", []
    years = sorted(yield_panel["year"].dropna().astype(int).unique().tolist())
    if year is None:
        year_yield = (
            yield_panel.groupby("region_name", as_index=False)["yield_kg_ha"]
            .mean()
            .rename(columns={"yield_kg_ha": "yield_kg_ha"})
        )
        colorbar_label = f"Mean yield {min(years)}-{max(years)} (kg/ha)"
    else:
        year_yield = yield_panel[yield_panel["year"] == year][["region_name", "yield_kg_ha"]]
        colorbar_label = f"{year} yield (kg/ha)"
    out = out.merge(year_yield, on="region_name", how="left")
    out["plot_value"] = out["yield_kg_ha"]
    return out, colorbar_label, years


def plot_spatial_graph(
    region: pd.DataFrame,
    edges: pd.DataFrame,
    yield_panel: pd.DataFrame | None,
    year: int | None,
    label: str,
    out_dir: Path,
    dpi: int,
    edge_alpha: float,
) -> Path:
    plt = setup_matplotlib(label)
    plot_region, colorbar_label, years = attach_yield(region, yield_panel, year)
    labels = label_column(plot_region, label)
    edge_df = undirected_edges(edges)
    pos = plot_region.set_index("region_name")[["lon", "lat"]].to_dict("index")

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for _, row in edge_df.iterrows():
        source = pos[row["source_region"]]
        target = pos[row["target_region"]]
        linewidth = 0.45 + 2.0 * float(row["weight"])
        ax.plot(
            [source["lon"], target["lon"]],
            [source["lat"], target["lat"]],
            color="#707782",
            alpha=edge_alpha,
            linewidth=linewidth,
            zorder=1,
        )

    values = plot_region["plot_value"].to_numpy(dtype=float)
    if np.isfinite(values).any():
        nodes = ax.scatter(
            plot_region["lon"],
            plot_region["lat"],
            c=values,
            cmap="YlGn",
            s=110,
            edgecolors="#23313F",
            linewidths=0.8,
            zorder=3,
        )
        cbar = fig.colorbar(nodes, ax=ax, fraction=0.036, pad=0.02)
        cbar.set_label(colorbar_label)
    else:
        ax.scatter(
            plot_region["lon"],
            plot_region["lat"],
            color="#5CA36A",
            s=110,
            edgecolors="#23313F",
            linewidths=0.8,
            zorder=3,
        )

    if label != "none":
        for _, row in plot_region.iterrows():
            text = labels.loc[row.name]
            ax.text(row["lon"] + 0.035, row["lat"] + 0.035, text, fontsize=8.5, color="#1F2933")

    ax.set_title(f"Henan city-level spatial graph ({year_title(year, years)})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    x_pad = max((plot_region["lon"].max() - plot_region["lon"].min()) * 0.08, 0.25)
    y_pad = max((plot_region["lat"].max() - plot_region["lat"].min()) * 0.08, 0.25)
    ax.set_xlim(plot_region["lon"].min() - x_pad, plot_region["lon"].max() + x_pad)
    ax.set_ylim(plot_region["lat"].min() - y_pad, plot_region["lat"].max() + y_pad)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.28)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    out_path = out_dir / f"spatial_graph_{year_slug(year)}.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def build_temporal_values(temporal: pd.DataFrame | None, year: int | None) -> tuple[pd.DataFrame | None, list[int]]:
    if temporal is None or "ndvi_mean" not in temporal.columns:
        return None, []
    cols = ["year", "region_name", "period", "ndvi_mean"]
    years = sorted(temporal["year"].dropna().astype(int).unique().tolist())
    if year is None:
        out = (
            temporal[cols]
            .groupby(["region_name", "period"], as_index=False)["ndvi_mean"]
            .mean()
        )
        return out, years
    return temporal.loc[temporal["year"] == year, cols].copy(), years


def plot_spatiotemporal_graph(
    region: pd.DataFrame,
    edges: pd.DataFrame,
    temporal: pd.DataFrame | None,
    year: int | None,
    label: str,
    out_dir: Path,
    dpi: int,
    edge_alpha: float,
) -> Path:
    plt = setup_matplotlib(label)
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    labels = label_column(region, label)
    edge_df = undirected_edges(edges)
    pos = region.set_index("region_name")[["lon", "lat"]].to_dict("index")
    temporal_values, years = build_temporal_values(temporal, year)

    fig = plt.figure(figsize=(10.5, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    value_lookup = {}
    if temporal_values is not None:
        value_lookup = {
            (row.region_name, int(row.period)): float(row.ndvi_mean)
            for row in temporal_values.itertuples(index=False)
        }
    all_values = np.asarray(list(value_lookup.values()), dtype=float)
    vmin = float(np.nanmin(all_values)) if all_values.size else 0.0
    vmax = float(np.nanmax(all_values)) if all_values.size else 1.0
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("YlGn")

    for period in range(len(MONTH_LABELS)):
        z = period
        for _, row in edge_df.iterrows():
            source = pos[row["source_region"]]
            target = pos[row["target_region"]]
            ax.plot(
                [source["lon"], target["lon"]],
                [source["lat"], target["lat"]],
                [z, z],
                color="#8D99A6",
                alpha=edge_alpha,
                linewidth=0.35 + 1.2 * float(row["weight"]),
                zorder=1,
            )

        values = [value_lookup.get((name, period), np.nan) for name in region["region_name"]]
        finite_values = np.asarray(values, dtype=float)
        if np.isfinite(finite_values).any():
            colors = [cmap(norm(v)) if np.isfinite(v) else "#B8C1CC" for v in finite_values]
        else:
            colors = "#5CA36A"
        ax.scatter(
            region["lon"],
            region["lat"],
            np.full(len(region), z),
            c=colors,
            s=32,
            edgecolors="#27313D",
            linewidths=0.25,
            alpha=0.92,
            zorder=3,
        )

    for _, row in region.iterrows():
        for period in range(len(MONTH_LABELS) - 1):
            ax.plot(
                [row["lon"], row["lon"]],
                [row["lat"], row["lat"]],
                [period, period + 1],
                color="#2F80ED",
                alpha=0.28,
                linewidth=0.9,
                zorder=2,
            )

    if label != "none":
        top_z = len(MONTH_LABELS) - 1
        for _, row in region.iterrows():
            text = labels.loc[row.name]
            ax.text(row["lon"], row["lat"], top_z + 0.25, text, fontsize=7, color="#1F2933")

    ax.set_title(f"Spatiotemporal graph of winter wheat season ({year_title(year, years)})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Growth period")
    ax.set_zticks(range(len(MONTH_LABELS)))
    ax.set_zticklabels(MONTH_LABELS)
    x_pad = max((region["lon"].max() - region["lon"].min()) * 0.06, 0.2)
    y_pad = max((region["lat"].max() - region["lat"].min()) * 0.06, 0.2)
    ax.set_xlim(region["lon"].min() - x_pad, region["lon"].max() + x_pad)
    ax.set_ylim(region["lat"].min() - y_pad, region["lat"].max() + y_pad)
    ax.view_init(elev=24, azim=-58)
    ax.grid(True, alpha=0.25)

    if all_values.size:
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=ax, fraction=0.03, pad=0.08, shrink=0.72)
        cbar.set_label("NDVI mean")

    fig.subplots_adjust(left=0.02, right=0.88, top=0.92, bottom=0.04)
    out_path = out_dir / f"spatiotemporal_graph_{year_slug(year)}.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_adjacency_heatmap(
    region: pd.DataFrame,
    edges: pd.DataFrame,
    label: str,
    out_dir: Path,
    dpi: int,
) -> Path:
    plt = setup_matplotlib(label)
    names = region["region_name"].tolist()
    labels = label_column(region, label).tolist()
    index = {name: idx for idx, name in enumerate(names)}
    adj = np.zeros((len(names), len(names)), dtype=float)
    for _, row in edges.iterrows():
        source = row["source_region"]
        target = row["target_region"]
        if source in index and target in index:
            adj[index[source], index[target]] = float(row["weight"])

    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    image = ax.imshow(adj, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_title("Spatial adjacency weight matrix")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Target city")
    ax.set_ylabel("Source city")

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Adjacency weight")
    fig.tight_layout()

    out_path = out_dir / "adjacency_heatmap.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    region, edges, temporal, yield_panel = load_inputs(args.processed_dir)
    year = parse_year(args.year)

    spatial_path = plot_spatial_graph(
        region=region,
        edges=edges,
        yield_panel=yield_panel,
        year=year,
        label=args.label,
        out_dir=args.out_dir,
        dpi=args.dpi,
        edge_alpha=args.edge_alpha,
    )
    spatiotemporal_path = plot_spatiotemporal_graph(
        region=region,
        edges=edges,
        temporal=temporal,
        year=year,
        label=args.label,
        out_dir=args.out_dir,
        dpi=args.dpi,
        edge_alpha=args.space_time_edge_alpha,
    )
    heatmap_path = plot_adjacency_heatmap(
        region=region,
        edges=edges,
        label=args.label,
        out_dir=args.out_dir,
        dpi=args.dpi,
    )
    print(f"Saved spatial graph to {spatial_path}")
    print(f"Saved spatiotemporal graph to {spatiotemporal_path}")
    print(f"Saved adjacency heatmap to {heatmap_path}")


if __name__ == "__main__":
    main()
