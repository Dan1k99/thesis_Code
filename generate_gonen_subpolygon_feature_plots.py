"""
Script: generate_gonen_subpolygon_feature_plots.py
Description: Generates 8-graph subpolygon comparison plots (raw and relative spatial) 
             and individual subpolygon trajectory plots for additional spectral and GLCM features
             (NDRE, GNDVI, Entropy 5x5, Green Band, Homogeneity 5x5, and ASM 5x5).
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Configuration constants
GPKG_PATH = Path("qgis/gonen_8_poly.gpkg")
PIXEL_CSV_PATH = Path("pixel_temporal_datasets_long_2025/Gonen_2025_pixel_features.csv")
MAIN_OUTPUT_DIR = Path("gonen_subpolygons_ndvi")

# Set academic visualization font sizes
plt.rc("font", size=10)
plt.rc("axes", titlesize=11, labelsize=10)
plt.rc("xtick", labelsize=9)
plt.rc("ytick", labelsize=9)
plt.rc("legend", fontsize=9)

# Grid layout (West on left, East on right)
LAYOUT = [
    ["west_up", "west_center_up", "east_center_up", "east_up"],
    ["west_down", "west_center_down", "east_center_down", "east_down"],
]

COLOR_MAP = {
    "Aleket = 0": "#5a9e70",
    "Aleket = 1": "#d99143",
    "Aleket = 2 or 3": "#b83d42",
}
GROUP_ORDER = ["Aleket = 0", "Aleket = 1", "Aleket = 2 or 3"]

# Feature specification: (column_name, feature_key, display_name)
FEATURES_TO_PLOT: List[Tuple[str, str, str]] = [
    ("ndvi", "ndvi", "NDVI"),
    ("ndre", "ndre", "NDRE"),
    ("gndvi", "gndvi", "GNDVI"),
    ("entropy_5x5", "entropy", "Entropy (5x5)"),
    ("green", "green", "Green Band"),
    ("homogeneity_5x5", "homogenity", "Homogeneity (5x5)"),
    ("asm_5x5", "asm", "ASM (5x5)"),
]


def map_aleket(val: float) -> str | None:
    """Map raw Aleket_cnt into 3 distinct severity categories."""
    if pd.isna(val):
        return None
    val_int = int(val)
    if val_int == 0:
        return "Aleket = 0"
    elif val_int == 1:
        return "Aleket = 1"
    elif val_int in [2, 3]:
        return "Aleket = 2 or 3"
    return None


def calculate_relative_spatial(df: pd.DataFrame, col: str) -> pd.Series:
    """Compute date-specific Z-score spatial deviation for a given feature column."""
    rel_spatial = pd.Series(index=df.index, dtype=float)
    for date_val, group in df.groupby("date"):
        mean_val = group[col].mean()
        std_val = group[col].std()
        if std_val > 0 and not pd.isna(std_val):
            rel_spatial.loc[group.index] = (group[col] - mean_val) / std_val
        else:
            rel_spatial.loc[group.index] = group[col] - mean_val
    return rel_spatial


def generate_8_graph_comparison(
    grouped_df: pd.DataFrame,
    val_col: str,
    title_text: str,
    y_label_text: str,
    out_paths: List[Path],
    n_dict: Dict[Tuple[str, str], int],
) -> None:
    """Generate and save a 2x4 grid comparison plot across 8 subpolygons."""
    global_min = grouped_df[val_col].min()
    global_max = grouped_df[val_col].max()
    y_margin = 0.05 * (global_max - global_min) if global_max != global_min else 0.05
    y_lim_min = global_min - y_margin
    y_lim_max = global_max + y_margin

    fig, axes = plt.subplots(2, 4, figsize=(18, 10), sharex=True, sharey=True)

    for r in range(2):
        for c in range(4):
            poly_name = LAYOUT[r][c]
            ax = axes[r, c]
            poly_df = grouped_df[grouped_df["layer"] == poly_name]

            for group in GROUP_ORDER:
                group_df = poly_df[poly_df["aleket_group"] == group]
                if group_df.empty:
                    continue

                ax.plot(
                    group_df["date_dt"],
                    group_df[val_col],
                    marker="o",
                    color=COLOR_MAP[group],
                    linewidth=2,
                    markersize=4,
                    label=group,
                )

            ax.set_title(poly_name.replace("_", " ").title(), fontsize=12, fontweight="bold")
            ax.set_ylim(y_lim_min, y_lim_max)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d/%m"))

            n_0 = n_dict.get((poly_name, "Aleket = 0"), 0)
            n_1 = n_dict.get((poly_name, "Aleket = 1"), 0)
            n_2_3 = n_dict.get((poly_name, "Aleket = 2 or 3"), 0)
            stats_box = f"n(0)={n_0}\nn(1)={n_1}\nn(2,3)={n_2_3}"
            ax.text(
                0.05,
                0.05,
                stats_box,
                transform=ax.transAxes,
                fontsize=8.5,
                va="bottom",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray", boxstyle="round,pad=0.4"),
            )

    plt.tight_layout()
    plt.subplots_adjust(top=0.90, bottom=0.15, left=0.08, right=0.97, hspace=0.22, wspace=0.12)

    handles, labels = [], []
    for r in range(2):
        for c in range(4):
            h, l = axes[r, c].get_legend_handles_labels()
            if len(h) > len(handles):
                handles, labels = h, l

    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=11)
    fig.text(0.5, 0.08, "Date", ha="center", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.5, y_label_text, va="center", rotation="vertical", fontsize=13, fontweight="bold")
    fig.suptitle(title_text, fontsize=15, fontweight="bold", y=0.96)

    for out_path in out_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
        print(f"  [SUCCESS] Saved 8-graph plot to {out_path}")
    plt.close()


def generate_single_subpolygon_plots(
    grouped_single: pd.DataFrame,
    val_col: str,
    feature_key: str,
    display_name: str,
    out_dirs: List[Path],
    gdf_subpolys: gpd.GeoDataFrame,
    gdf_filtered: gpd.GeoDataFrame,
) -> None:
    """Generate individual subpolygon trajectory plots for a given feature."""
    global_min = grouped_single[val_col].min()
    global_max = grouped_single[val_col].max()
    y_margin = 0.05 * (global_max - global_min) if global_max != global_min else 0.05
    y_lim_min = global_min - y_margin
    y_lim_max = global_max + y_margin

    subpolygons = gdf_subpolys["layer"].unique()
    for poly_name in subpolygons:
        poly_df = grouped_single[grouped_single["layer"] == poly_name]
        unique_pix_count = gdf_filtered[gdf_filtered["layer"] == poly_name]["Pixel_ID"].nunique()

        if len(poly_df) == 0:
            continue

        plt.figure(figsize=(9, 5.5))
        plt.plot(poly_df["date_dt"], poly_df[val_col], marker="o", color="#2e7d32", linewidth=2, label=f"Mean {display_name}")
        plt.title(f"Mean {display_name} Trajectory - Subpolygon: {poly_name}")
        plt.xlabel("Date")
        plt.ylabel(f"Mean {display_name}")
        plt.ylim(y_lim_min, y_lim_max)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.gca().xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d/%m"))
        plt.gcf().autofmt_xdate()

        stats_box = f"Subpolygon Pixel Count (n) = {unique_pix_count}"
        plt.text(
            0.05,
            0.95,
            stats_box,
            transform=plt.gca().transAxes,
            fontsize=10.5,
            va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray", boxstyle="round,pad=0.5"),
        )
        plt.tight_layout()

        out_name = f"{poly_name}_mean_{feature_key}.png"
        for out_dir in out_dirs:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / out_name
            plt.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
            print(f"  [SUCCESS] Saved single plot to {out_path}")
        plt.close()


def main():
    print("Loading subpolygons vector layer...")
    gdf_subpolys = gpd.read_file(GPKG_PATH)

    print("Loading pixel dataset...")
    df_pixels = pd.read_csv(PIXEL_CSV_PATH)
    df_pixels = df_pixels[df_pixels["date"] != "18/05/2025"].copy()

    req_cols = ["lat", "long", "date", "Aleket_cnt", "Pixel_ID"] + [col for col, _, _ in FEATURES_TO_PLOT]
    df_pixels = df_pixels.dropna(subset=["lat", "long"] + [col for col, _, _ in FEATURES_TO_PLOT])
    print(f"Loaded {len(df_pixels)} valid pixel records.")

    gdf_pixels = gpd.GeoDataFrame(
        df_pixels,
        geometry=gpd.points_from_xy(df_pixels["long"], df_pixels["lat"]),
        crs="EPSG:4326",
    )
    gdf_pixels_proj = gdf_pixels.to_crs(gdf_subpolys.crs)
    assert gdf_pixels_proj.crs == gdf_subpolys.crs, f"CRS mismatch: {gdf_pixels_proj.crs} vs {gdf_subpolys.crs}"

    print("Performing spatial join...")
    gdf_joined = gpd.sjoin(gdf_pixels_proj, gdf_subpolys, how="inner", predicate="intersects")
    gdf_joined["date_dt"] = pd.to_datetime(gdf_joined["date"], format="%d/%m/%Y")
    gdf_joined["aleket_group"] = gdf_joined["Aleket_cnt"].apply(map_aleket)

    gdf_filtered = gdf_joined[gdf_joined["aleket_group"].notna()].copy()

    # Precalculate sample size dictionary per (subpolygon, aleket_group)
    n_counts = gdf_filtered.groupby(["layer", "aleket_group"])["Pixel_ID"].nunique().reset_index()
    n_dict = {(row["layer"], row["aleket_group"]): row["Pixel_ID"] for _, row in n_counts.iterrows()}

    MAIN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for col, feat_key, display_name in FEATURES_TO_PLOT:
        print(f"\n=================== Processing Feature: {display_name} ({col}) ===================")
        feat_dir = Path(f"gonen_subpolygons_{feat_key}")
        feat_dir.mkdir(parents=True, exist_ok=True)

        # 1. Raw Feature Plots
        grouped_raw = (
            gdf_filtered.groupby(["layer", "aleket_group", "date_dt", "date"])[col]
            .mean()
            .reset_index()
            .sort_values("date_dt")
        )

        raw_out_paths = [
            feat_dir / f"gonen_subpolygons_{feat_key}_comparison.png",
        ]
        if feat_key == "ndvi":
            raw_out_paths.append(feat_dir / "gonen_subpolygons_comparison.png")

        generate_8_graph_comparison(
            grouped_df=grouped_raw,
            val_col=col,
            title_text=f"Gonen Subpolygons: Mean {display_name} Trajectory by Aleket Severity",
            y_label_text=f"Mean {display_name}",
            out_paths=raw_out_paths,
            n_dict=n_dict,
        )

        # 2. Relative Spatial Feature Plots
        rel_col = f"relative_spatial_{col}"
        gdf_filtered[rel_col] = calculate_relative_spatial(gdf_filtered, col)

        grouped_rel = (
            gdf_filtered.groupby(["layer", "aleket_group", "date_dt", "date"])[rel_col]
            .mean()
            .reset_index()
            .sort_values("date_dt")
        )

        rel_out_paths = [
            feat_dir / f"gonen_subpolygons_relative_spatial_{feat_key}_comparison.png",
        ]
        if feat_key == "ndvi":
            rel_out_paths.append(feat_dir / "gonen_subpolygons_relative_spatial_comparison.png")
        generate_8_graph_comparison(
            grouped_df=grouped_rel,
            val_col=rel_col,
            title_text=f"Gonen Subpolygons: Mean Relative Spatial {display_name} Trajectory by Aleket Severity",
            y_label_text=f"Mean Relative Spatial {display_name}",
            out_paths=rel_out_paths,
            n_dict=n_dict,
        )

        # 3. Single Subpolygon Trajectory Plots
        grouped_single = (
            gdf_filtered.groupby(["layer", "date_dt", "date"])[col]
            .mean()
            .reset_index()
            .sort_values("date_dt")
        )
        generate_single_subpolygon_plots(
            grouped_single=grouped_single,
            val_col=col,
            feature_key=feat_key,
            display_name=display_name,
            out_dirs=[feat_dir],
            gdf_subpolys=gdf_subpolys,
            gdf_filtered=gdf_filtered,
        )

    print("\n[SUCCESS] All feature comparison plots completed successfully!")


if __name__ == "__main__":
    main()
