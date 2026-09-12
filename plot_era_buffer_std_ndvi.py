"""
Generate Average Field NDVI Standard Deviation vs. Distance from Field Border Plots

Calculates NDVI STD across pixel grids per field for distance bins from -10m to 60m,
and averages over all agricultural fields for each era (Historical, 2025, 2026).

Produces 3 high-resolution academic figures (300 DPI) and 1 combined 3-panel overview.
Adheres strictly to academic visualization standards (DPI, color palette, statistical annotations, layout hygiene).
"""

import os
import glob
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import pyproj
import scipy.stats as stats
import matplotlib.pyplot as plt

# Academic Visualization Configuration
plt.rc('font', size=11)
plt.rc('axes', titlesize=13, labelsize=12, titleweight='bold')
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)
plt.rc('legend', fontsize=9.5)

BASE_DIR: Path = Path(__file__).parent.resolve()
DATASETS_DIR: Path = BASE_DIR / "datasets"
CACHE_GPKG_PATH: Path = BASE_DIR / "qgis" / "cached_field_polygons_32636.gpkg"
OUT_DIR: Path = BASE_DIR / "visualizations_border_buffer_std"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRANSFORMER_4326_TO_32636: pyproj.Transformer = pyproj.Transformer.from_crs(
    "EPSG:4326", "EPSG:32636", always_xy=True
)

MAPPING_2025: Dict[str, str] = {
    "Broomrape_Sampling_Gonen_2025-06-30": "Gonen_2025",
    "Gonen_2025": "Gonen_2025",
    "gonen_maagar_220725": "gonen_maagar_220725_poly",
    "Havat_gadash_25": "Havat_gadash_25",
    "Monitor_GDD714_Broomrape_2025-06-05": "Havat_gadash_25",
    "Havat_mataim_7.7.2025": "Havat_mataim_7.7.2025_poly",
    "hazorea_100825": "hazorea_100825_poly",
    "Kfar_sald_shaked_east_240725": "Kfar_sald_shaked_east_240725_poly",
    "manara_160725": "manara_160725_poly",
    "rimonim_100725": "rimonim_100725_poly",
    "Sasa_7_3.8.25": "Sasa_7_3.8.25_poly",
    "Shamir_har_100725": "Shamir_har_100725_poly",
}

# Distance Bins: -10m to 60m in 10m increments
BINS: np.ndarray = np.arange(-15, 66, 10)
BIN_CENTERS: List[int] = [-10, 0, 10, 20, 30, 40, 50, 60]


def get_polygon_geometry(csv_path: Path, gdf_polys: gpd.GeoDataFrame) -> Optional[shapely.Geometry]:
    """Retrieves the polygon geometry for a dataset in EPSG:32636."""
    filename = csv_path.name
    stem = csv_path.stem
    era = csv_path.parts[-3]

    if era == "2026":
        if "TZ_4_5" in filename: key = "2026_id_11"
        elif "TZ_airport_S" in filename: key = "2026_id_13"
        elif "TZ_airport_N" in filename: key = "2026_id_12"
        elif "Eden" in filename: key = "2026_id_1"
        else: key = "UNKNOWN"
    elif era == "2025":
        key = "UNKNOWN"
        for k, v in MAPPING_2025.items():
            if k in stem:
                key = v
                break
    else:  # historical
        if "—" in stem:
            fn = stem.split("—")[-1].replace("_pixel_features", "").strip()
        else:
            fn = stem.replace("_pixel_features", "").strip()
        if fn in gdf_polys.index: key = fn
        elif f"{fn}_poly" in gdf_polys.index: key = f"{fn}_poly"
        else:
            key = next((k for k in gdf_polys.index if k.lower() == fn.lower()), "UNKNOWN")

    if key in gdf_polys.index:
        return gdf_polys.loc[key].geometry
    return None


def calculate_era_field_stds(
    era: str,
    gdf_polys: gpd.GeoDataFrame
) -> Tuple[pd.DataFrame, Dict[str, pd.Series], int]:
    """
    Computes NDVI STD per distance bin for each field in an era,
    returning a DataFrame of field STDs, individual series, and total pixel count.
    """
    p = DATASETS_DIR / era / "pixel_level"
    csv_files = sorted(list(p.glob("*.csv")))

    field_dict: Dict[str, pd.Series] = {}
    total_pixels = 0

    for f in csv_files:
        df = pd.read_csv(f)
        df = df.dropna(subset=['lat', 'long', 'ndvi', 'Days_Before_Sample'])
        if df.empty:
            continue

        # Filter to closest pre-sampling image
        df_before = df[df['Days_Before_Sample'] > 0]
        if df_before.empty:
            df_before = df
        min_days = df_before['Days_Before_Sample'].min()
        df_closest = df_before[df_before['Days_Before_Sample'] == min_days].copy()
        total_pixels += len(df_closest)

        poly_geom = get_polygon_geometry(f, gdf_polys)
        if poly_geom is None:
            continue

        # Transform coords to EPSG:32636
        xs, ys = TRANSFORMER_4326_TO_32636.transform(df_closest['long'].values, df_closest['lat'].values)
        pts = shapely.points(xs, ys)

        # Signed distance: positive inside, negative outside
        dists = shapely.distance(pts, poly_geom.boundary)
        is_inside = shapely.contains(poly_geom, pts)
        signed_dists = np.where(is_inside, dists, -dists)

        df_closest['signed_dist'] = signed_dists
        df_closest['dist_bin'] = pd.cut(df_closest['signed_dist'], bins=BINS, labels=BIN_CENTERS)

        # Compute NDVI standard deviation per bin
        grp = df_closest.groupby('dist_bin', observed=False)['ndvi'].agg(['std', 'count']).reset_index()
        grp.loc[grp['count'] < 2, 'std'] = np.nan

        field_name = f.stem.replace("_pixel_features", "")
        field_dict[field_name] = pd.Series(grp['std'].values, index=grp['dist_bin'])

    df_field_stds = pd.DataFrame(field_dict).T  # rows: fields, cols: bin centers
    return df_field_stds, field_dict, total_pixels


def generate_single_era_plot(
    era: str,
    era_display_title: str,
    df_field_stds: pd.DataFrame,
    total_pixels: int,
    palette_color: str,
    accent_color: str,
    out_path: Path
) -> None:
    """Generates and saves a publication-quality plot for a single era."""
    mean_std = df_field_stds.mean(axis=0)
    sem_std = df_field_stds.sem(axis=0)
    field_count = len(df_field_stds)

    # Statistical correlation between distance from border and avg NDVI STD
    valid_mask = ~np.isnan(mean_std.values)
    x_valid = np.array(BIN_CENTERS)[valid_mask]
    y_valid = mean_std.values[valid_mask]
    r_s, p_val = stats.spearmanr(x_valid, y_valid)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=300)

    # 1. Individual field trajectories (spaghetti background)
    for field_name, row in df_field_stds.iterrows():
        ax.plot(
            BIN_CENTERS,
            row.values,
            color='gray',
            alpha=0.25,
            linewidth=1.2,
            linestyle='-',
            label="Individual Fields" if field_name == df_field_stds.index[0] else ""
        )

    # 2. Shaded confidence band (Mean ± 1 SEM)
    ax.fill_between(
        BIN_CENTERS,
        mean_std.values - sem_std.values,
        mean_std.values + sem_std.values,
        color=palette_color,
        alpha=0.22,
        label="Mean ± 1 SEM"
    )

    # 3. Average STD across fields (Main Line)
    ax.plot(
        BIN_CENTERS,
        mean_std.values,
        marker='o',
        markersize=7,
        linewidth=2.8,
        color=palette_color,
        label=f"Average Field NDVI STD (n={field_count})"
    )

    # Formatting & Aesthetics
    ax.set_title(f"Field-Averaged NDVI Standard Deviation vs. Distance from Border\nEra: {era_display_title}", pad=14)
    ax.set_xlabel("Distance from Field Border (Meters, going inwards)", fontsize=12, labelpad=8)
    ax.set_ylabel("Average Field NDVI STD (σ)", fontsize=12, labelpad=8)
    ax.set_xlim(-15, 65)
    ax.set_xticks(BIN_CENTERS)
    ax.set_xticklabels([f"{x}m" if x != 0 else "0m (Border)" for x in BIN_CENTERS])
    ax.grid(True, linestyle='--', alpha=0.55)
    ax.set_axisbelow(True)

    # Vertical reference line at border (0m)
    ax.axvline(0, color=accent_color, linestyle=':', linewidth=1.5, alpha=0.8, label="Field Boundary (0m)")

    # Statistical Annotation Card
    p_text = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
    stats_text = (
        f"Fields (N) = {field_count}\n"
        f"Analyzed Pixels (n) = {total_pixels:,}\n"
        f"Spearman $r_s$ = {r_s:.3f} ({p_text})\n"
        f"Edge STD (-10m) = {mean_std.iloc[0]:.3f}\n"
        f"Interior STD (60m) = {mean_std.iloc[-1]:.3f}"
    )
    ax.text(
        0.97, 0.96, stats_text,
        transform=ax.transAxes,
        fontsize=9.5,
        va='top',
        ha='right',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#cccccc', alpha=0.92)
    )

    ax.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path.name}")


def generate_combined_3panel_plot(
    era_data: Dict[str, Any],
    out_path: Path
) -> None:
    """Generates a synchronized 3-panel comparative overview across all eras."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300, sharey=True)

    configs = [
        ("historical", "Historical Era (2010–2012)", "#1f77b4", "#d62728"),
        ("2025", "2025 Research Era", "#2ca02c", "#d62728"),
        ("2026", "2026 Active Season", "#ff7f0e", "#d62728")
    ]

    for idx, (era_key, era_title, color, accent) in enumerate(configs):
        ax = axes[idx]
        data = era_data[era_key]
        df_field_stds = data["df"]
        total_pixels = data["pixels"]
        mean_std = df_field_stds.mean(axis=0)
        sem_std = df_field_stds.sem(axis=0)
        field_count = len(df_field_stds)

        # Correlation
        valid_mask = ~np.isnan(mean_std.values)
        r_s, p_val = stats.spearmanr(np.array(BIN_CENTERS)[valid_mask], mean_std.values[valid_mask])
        p_text = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"

        # Spaghetti background
        for _, row in df_field_stds.iterrows():
            ax.plot(BIN_CENTERS, row.values, color='gray', alpha=0.22, linewidth=1.0)

        # SEM band
        ax.fill_between(
            BIN_CENTERS,
            mean_std.values - sem_std.values,
            mean_std.values + sem_std.values,
            color=color,
            alpha=0.20
        )

        # Mean line
        ax.plot(
            BIN_CENTERS,
            mean_std.values,
            marker='o',
            markersize=6.5,
            linewidth=2.5,
            color=color,
            label=f"Mean STD (N={field_count} fields)"
        )

        ax.axvline(0, color=accent, linestyle=':', linewidth=1.3, alpha=0.75)
        ax.set_title(era_title, fontsize=12.5, pad=10)
        ax.set_xlabel("Distance from Border (m)", fontsize=11)
        if idx == 0:
            ax.set_ylabel("Average Field NDVI STD (σ)", fontsize=11)
        ax.set_xlim(-15, 65)
        ax.set_xticks(BIN_CENTERS)
        ax.grid(True, linestyle='--', alpha=0.55)

        # Stats box
        stats_box = f"N = {field_count} fields\nn = {total_pixels:,} px\n$r_s$ = {r_s:.3f} ({p_text})"
        ax.text(
            0.96, 0.95, stats_box,
            transform=ax.transAxes,
            fontsize=9,
            va='top',
            ha='right',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#cccccc', alpha=0.9)
        )
        ax.legend(loc='lower left', fontsize=9, framealpha=0.9)

    fig.suptitle("Spatial Edge Effect: Field-Averaged NDVI Variability (STD) vs. Distance from Field Boundary",
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path.name}")


def main() -> None:
    print("Loading cached field boundary polygons...")
    gdf_polys = gpd.read_file(CACHE_GPKG_PATH).set_index("field_key")
    print(f"Loaded {len(gdf_polys)} field polygons.\n")

    era_data: Dict[str, Any] = {}

    eras_config = [
        ("historical", "Historical (2010–2012)", "#1f77b4", "#d62728", "historical_avg_field_ndvi_std_vs_border_distance.png"),
        ("2025", "2025 Field Campaign", "#2ca02c", "#d62728", "2025_avg_field_ndvi_std_vs_border_distance.png"),
        ("2026", "2026 Field Campaign", "#ff7f0e", "#d62728", "2026_avg_field_ndvi_std_vs_border_distance.png")
    ]

    for era_key, era_title, color, accent, out_filename in eras_config:
        print(f"Processing {era_title}...")
        df_field_stds, field_dict, total_pixels = calculate_era_field_stds(era_key, gdf_polys)
        era_data[era_key] = {
            "df": df_field_stds,
            "field_dict": field_dict,
            "pixels": total_pixels
        }

        # Save individual plot
        out_file = OUT_DIR / out_filename
        generate_single_era_plot(
            era=era_key,
            era_display_title=era_title,
            df_field_stds=df_field_stds,
            total_pixels=total_pixels,
            palette_color=color,
            accent_color=accent,
            out_path=out_file
        )

    # Save combined 3-panel plot
    combined_out_file = OUT_DIR / "all_eras_comparison_ndvi_std_vs_border_distance.png"
    generate_combined_3panel_plot(era_data, combined_out_file)

    print(f"\nAll plots generated successfully in {OUT_DIR.relative_to(BASE_DIR)}/")


if __name__ == "__main__":
    main()
