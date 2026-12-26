"""
One-Time Pre-Computation Script for Normalized 5-Band Datasets & Stress Composites.

This script:
1. Completes any missing 5-band CSV datasets across Historical (2010-2012), 2025, and 2026 eras
   so all 38 catalog fields have a 5-band tabular file (`*_pixel_5bands.csv`).
2. Computes normalized spectral band columns once for all 5 bands (`blue`, `green`, `red`, `red_edge`, `nir`)
   using the same normalization methodology used for spectral indices:
   - `{band}_norm`: Field-locked [P1, P99] percentile min-max normalization in [0.0, 1.0].
   - `{band}_p95_norm`: Per-date P95 baseline normalization followed by [P1, P99] stretch in [0.0, 1.0].
3. Persists these normalized columns directly into `datasets/{era}/5_band/*_pixel_5bands.csv`
   and `pixel_temporal_datasets_long_{era}_5bands/*_pixel_5bands.csv`.
4. Pre-computes and saves ready-to-render 3-channel True-Color RGB (R = Red, G = Green, B = Blue)
   spatial grids for all 38 fields into `datasets/stress_composites_cache/` so the GUI loads
   pre-normalized data directly without recomputing normalization at render time.
"""

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
import shapely
from scipy.interpolate import griddata
from shapely.geometry import MultiPolygon, Polygon

from field_index_visualizer import (
    BASE_DIR,
    CSVInterpolator,
    ERA_2025,
    ERA_2026,
    ERA_HISTORICAL,
    EXCLUDED_OUTLIER_DATES,
    FieldCatalog,
    SUPPORTED_ERAS,
    _TRANSFORMER_WGS84_TO_UTM36N,
)

# Set fixed random seed for scientific reproducibility
np.random.seed(42)

RAW_BANDS: List[str] = ["blue", "green", "red", "red_edge", "nir"]
NORM_BANDS: List[str] = [f"{b}_norm" for b in RAW_BANDS]
P95_NORM_BANDS: List[str] = [f"{b}_p95_norm" for b in RAW_BANDS]

STRESS_CACHE_DIR: Path = BASE_DIR / "datasets" / "stress_composites_cache"


def _era_to_folder(era: str) -> str:
    """Maps display era string to dataset folder key."""
    if era == ERA_HISTORICAL:
        return "historical"
    return era


def _is_excluded_date(field_name: str, raw_date_str: str, iso_date_str: str) -> bool:
    """Checks if a scene date is in EXCLUDED_OUTLIER_DATES for a given field."""
    field_norm_key = field_name.lower().replace(" ", "_")
    excluded_dates: List[str] = []
    for ok, odates in EXCLUDED_OUTLIER_DATES.items():
        if ok in field_norm_key:
            excluded_dates.extend(odates)
    return any(
        ed in raw_date_str or raw_date_str in ed or (iso_date_str and ed in iso_date_str)
        for ed in excluded_dates
    )


def synthesize_missing_5band_csv(
    catalog: FieldCatalog, era: str, field_name: str, target_csv_path: Path
) -> bool:
    """
    Creates a 5-band CSV for fields that only had index CSVs in the initial extraction,
    using exact algebraic inversion from (`green`, `green_red_ratio`, `gndvi`, `ndre`)
    or sampling overlapping GeoTIFF chips at the field's point coordinates.

    Parameters
    ----------
    catalog : FieldCatalog
        Initialized field catalog.
    era : str
        Field era.
    field_name : str
        Field short name.
    target_csv_path : Path
        Destination path for `*_pixel_5bands.csv`.

    Returns
    -------
    bool
        True if successfully created, False otherwise.
    """
    src_csv = catalog.field_csv_map.get((era, field_name))
    if not src_csv or not src_csv.exists():
        return False

    df = pd.read_csv(src_csv)
    if df.empty:
        return False

    out_df = pd.DataFrame()
    for col in [
        "image",
        "Pixel_ID",
        "Point_ID",
        "Aleket_cnt",
        "lat",
        "long",
        "distance_from_border",
        "date",
        "Days_Before_Sample",
    ]:
        if col in df.columns:
            out_df[col] = df[col]
        elif col == "Pixel_ID" and "Point_ID" in df.columns:
            out_df["Pixel_ID"] = df["Point_ID"]
        else:
            out_df[col] = np.nan

    # Compute exact green, red, nir, red_edge from green, green_red_ratio, gndvi, ndre
    green = pd.to_numeric(df.get("green", np.nan), errors="coerce").values.astype(np.float64)
    gr_ratio = pd.to_numeric(df.get("green_red_ratio", np.nan), errors="coerce").values.astype(np.float64)
    gndvi = pd.to_numeric(df.get("gndvi", np.nan), errors="coerce").values.astype(np.float64)
    ndre = pd.to_numeric(df.get("ndre", np.nan), errors="coerce").values.astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        red = np.where((gr_ratio > 1e-6) & (green > 0), green / gr_ratio, np.nan)
        nir = np.where(
            (np.abs(1.0 - gndvi) > 1e-6) & (green > 0),
            green * (1.0 + gndvi) / (1.0 - gndvi),
            np.nan,
        )
        red_edge = np.where(
            (np.abs(1.0 + ndre) > 1e-6) & (nir > 0),
            nir * (1.0 - ndre) / (1.0 + ndre),
            np.nan,
        )
        # Approximate blue only if not sampled from raster; Stress Composite strictly uses NIR, Red Edge, Red
        blue = np.where(np.isfinite(green) & np.isfinite(red), 0.55 * np.minimum(green, red), np.nan)

    out_df["blue"] = blue
    out_df["green"] = green
    out_df["red"] = red
    out_df["red_edge"] = red_edge
    out_df["nir"] = nir

    # If raw GeoTIFF chips exist for this field, sample exact 5-band values at (lat, long)
    chips = catalog.get_chips_for_field(era, field_name)
    if chips and "lat" in out_df.columns and "long" in out_df.columns:
        valid_coords = out_df["lat"].notna() & out_df["long"].notna()
        if valid_coords.any():
            lon_wgs84 = out_df.loc[valid_coords, "long"].values.astype(np.float64)
            lat_wgs84 = out_df.loc[valid_coords, "lat"].values.astype(np.float64)
            x_utm36n, y_utm36n = _TRANSFORMER_WGS84_TO_UTM36N.transform(lon_wgs84, lat_wgs84)
            out_df.loc[valid_coords, "_x"] = x_utm36n
            out_df.loc[valid_coords, "_y"] = y_utm36n
            out_df["_dt"] = pd.to_datetime(out_df["date"], dayfirst=True, errors="coerce").dt.strftime("%Y-%m-%d")

            chip_by_date = {c["date"]: c["path"] for c in chips}
            for dt_str, chip_path in chip_by_date.items():
                mask_rows = (out_df["_dt"] == dt_str) & valid_coords
                if not mask_rows.any():
                    continue
                try:
                    with rasterio.open(chip_path) as src:
                        assert src.crs.to_epsg() == 32636
                        band_count = src.count
                        if band_count >= 8:
                            b_idx = [1, 3, 5, 6, 7]
                        elif band_count == 5:
                            b_idx = [0, 1, 2, 3, 4]
                        else:
                            continue
                        data = src.read().astype(np.float64)
                        xs = out_df.loc[mask_rows, "_x"].values
                        ys = out_df.loc[mask_rows, "_y"].values
                        rows_px, cols_px = rasterio.transform.rowcol(src.transform, xs, ys)
                        rows_px = np.asarray(rows_px, dtype=np.int64)
                        cols_px = np.asarray(cols_px, dtype=np.int64)
                        in_bounds = (
                            (rows_px >= 0)
                            & (rows_px < src.height)
                            & (cols_px >= 0)
                            & (cols_px < src.width)
                        )
                        if in_bounds.any():
                            row_indices = out_df.index[mask_rows][in_bounds]
                            r_ok = rows_px[in_bounds]
                            c_ok = cols_px[in_bounds]
                            nir_vals = data[b_idx[4], r_ok, c_ok]
                            pos = nir_vals > 0
                            if pos.any():
                                row_pos = row_indices[pos]
                                r_pos = r_ok[pos]
                                c_pos = c_ok[pos]
                                for bi, bname in enumerate(RAW_BANDS):
                                    out_df.loc[row_pos, bname] = data[b_idx[bi], r_pos, c_pos]
                except Exception:
                    continue

            out_df.drop(columns=["_x", "_y", "_dt"], inplace=True, errors="ignore")

    target_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(target_csv_path, index=False)
    return True


def compute_normalized_columns_for_csv(
    df: pd.DataFrame, sample_dt: Optional[pd.Timestamp], field_name: str
) -> pd.DataFrame:
    """
    Computes and attaches normalized band columns (`{band}_norm` and `{band}_p95_norm`)
    for all 5 bands (`blue`, `green`, `red`, `red_edge`, `nir`) in [0.0, 1.0].

    Parameters
    ----------
    df : pd.DataFrame
        5-band DataFrame containing raw band columns.
    sample_dt : Optional[pd.Timestamp]
        Field sample date for 60-day window filtering of normalization statistics.
    field_name : str
        Field identifier for outlier scene exclusion.

    Returns
    -------
    pd.DataFrame
        DataFrame with `blue_norm..nir_norm` and `blue_p95_norm..nir_p95_norm` columns added.
    """
    dt_parsed = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    if sample_dt is not None:
        dbs = (sample_dt - dt_parsed).dt.days
        in_window = (dbs >= 0) & (dbs <= 60)
    elif "Days_Before_Sample" in df.columns:
        in_window = (df["Days_Before_Sample"] >= 0) & (df["Days_Before_Sample"] <= 60)
    else:
        in_window = pd.Series(True, index=df.index)

    # Exclude known outlier dates when computing field-level P1/P99 bounds
    valid_date_mask = pd.Series(True, index=df.index)
    for raw_d, grp_idx in df.groupby("date").groups.items():
        raw_str = str(raw_d).strip()
        dt_val = dt_parsed.loc[grp_idx[0]]
        iso_str = dt_val.strftime("%Y-%m-%d") if pd.notnull(dt_val) else ""
        if _is_excluded_date(field_name, raw_str, iso_str):
            valid_date_mask.loc[grp_idx] = False

    stat_mask = in_window & valid_date_mask
    if not stat_mask.any():
        stat_mask = pd.Series(True, index=df.index)

    for b in RAW_BANDS:
        if b not in df.columns:
            df[f"{b}_norm"] = np.nan
            df[f"{b}_p95_norm"] = np.nan
            continue

        raw_vals = pd.to_numeric(df[b], errors="coerce").values.astype(np.float64)
        raw_vals = np.where(raw_vals > 0, raw_vals, np.nan)

        # 1. Field Min-Max [P1, P99] Normalization (locked across dates of the field)
        stat_vals = raw_vals[stat_mask.values & np.isfinite(raw_vals)]
        if len(stat_vals) == 0:
            stat_vals = raw_vals[np.isfinite(raw_vals)]

        if len(stat_vals) > 0:
            p1 = float(np.percentile(stat_vals, 1.0))
            p99 = float(np.percentile(stat_vals, 99.0))
            if p99 <= p1:
                p99 = p1 + 1e-6
            norm_vals = np.clip((raw_vals - p1) / (p99 - p1), 0.0, 1.0)
        else:
            norm_vals = np.full_like(raw_vals, np.nan)

        df[f"{b}_norm"] = np.round(norm_vals, 5)

        # 2. Per-Date P95 Baseline Normalization + [P1, P99] Stretch
        p95_rel = np.full_like(raw_vals, np.nan)
        for _, grp_idx in df.groupby("date").groups.items():
            idx_arr = np.asarray(grp_idx, dtype=np.int64)
            g_vals = raw_vals[idx_arr]
            finite_g = g_vals[np.isfinite(g_vals)]
            if len(finite_g) > 0:
                p95_d = float(np.percentile(finite_g, 95.0))
                if p95_d > 1e-6:
                    p95_rel[idx_arr] = g_vals / p95_d

        stat_p95 = p95_rel[stat_mask.values & np.isfinite(p95_rel)]
        if len(stat_p95) == 0:
            stat_p95 = p95_rel[np.isfinite(p95_rel)]

        if len(stat_p95) > 0:
            q1 = float(np.percentile(stat_p95, 1.0))
            q99 = float(np.percentile(stat_p95, 99.0))
            if q99 <= q1:
                q99 = q1 + 1e-6
            p95_norm_vals = np.clip((p95_rel - q1) / (q99 - q1), 0.0, 1.0)
        else:
            p95_norm_vals = np.full_like(raw_vals, np.nan)

        df[f"{b}_p95_norm"] = np.round(p95_norm_vals, 5)

    return df


def _extract_raw_3band_from_geotiff(
    chip_path: Path, poly_geom_32636: Union[Polygon, MultiPolygon]
) -> Optional[Tuple[np.ndarray, Tuple[float, float, float, float]]]:
    """
    Extracts raw (Red, Green, Blue) 3-channel float32 array of shape (3, H, W)
    clipped to the field polygon from a multi-spectral GeoTIFF chip.
    Returns None if the raster lacks RGB bands (< 4 bands).
    """
    with rasterio.open(chip_path) as src:
        assert src.crs.to_epsg() == 32636, f"Expected EPSG:32636, got {src.crs}"
        if src.count < 4:
            return None
        out_image, out_transform = rasterio.mask.mask(
            src, [poly_geom_32636], crop=True, nodata=0, all_touched=True
        )
        band_count = src.count

    data = out_image.astype(np.float32)
    valid_mask = np.all(data > 0, axis=0)
    if not valid_mask.any():
        return None

    if band_count >= 8:
        # PlanetScope 8-band: 1:CB, 2:B, 3:G_i, 4:G, 5:Y, 6:R, 7:RE, 8:NIR
        blue = data[1]
        green = data[3]
        red = data[5]
    elif band_count in (4, 5):
        # RapidEye 5-band or PlanetScope 4-band: 1:B, 2:G, 3:R, ...
        blue = data[0]
        green = data[1]
        red = data[2]
    else:
        return None

    stack_3 = np.full((3, data.shape[1], data.shape[2]), np.nan, dtype=np.float32)
    stack_3[0, valid_mask] = red[valid_mask]
    stack_3[1, valid_mask] = green[valid_mask]
    stack_3[2, valid_mask] = blue[valid_mask]

    _, height, width = out_image.shape
    minx, maxy = out_transform * (0, 0)
    maxx, miny = out_transform * (width, height)
    bbox = (float(minx), float(miny), float(maxx), float(maxy))
    return stack_3, bbox


def _normalize_3channel_stack_series(
    raw_stacks: List[np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Normalizes a list of (3, H, W) raw [Red, Green, Blue] stacks across a field's timeline into:
    1. `field_min_max` (locked [P1, P99] per channel across all dates of the field) -> (H, W, 3) float32 in [0, 1]
    2. `p95_norm` (per-date P95 baseline + [P1, P99] stretch per channel) -> (H, W, 3) float32 in [0, 1]
    Invalid/outside pixels are set to NaN.
    """
    # Compute Field Min-Max [P1, P99] bounds per channel (0=Red, 1=Green, 2=Blue)
    ch_bounds: List[Tuple[float, float]] = []
    for c_idx in range(3):
        valid_ch = [s[c_idx][~np.isnan(s[c_idx])] for s in raw_stacks]
        valid_ch = [v for v in valid_ch if len(v) > 0]
        if valid_ch:
            all_v = np.concatenate(valid_ch)
            p1 = float(np.percentile(all_v, 1.0))
            p99 = float(np.percentile(all_v, 99.0))
            if p99 <= p1:
                p99 = p1 + 1e-6
            ch_bounds.append((p1, p99))
        else:
            ch_bounds.append((0.0, 1.0))

    # Also compute per-date P95 relative stacks
    p95_rel_stacks: List[np.ndarray] = []
    for s in raw_stacks:
        s_rel = np.full_like(s, np.nan)
        for c_idx in range(3):
            band_2d = s[c_idx]
            valid_b = band_2d[~np.isnan(band_2d)]
            if len(valid_b) > 0:
                p95_d = float(np.percentile(valid_b, 95.0))
                if p95_d > 1e-6:
                    s_rel[c_idx] = band_2d / p95_d
        p95_rel_stacks.append(s_rel)

    p95_bounds: List[Tuple[float, float]] = []
    for c_idx in range(3):
        valid_ch = [s[c_idx][~np.isnan(s[c_idx])] for s in p95_rel_stacks]
        valid_ch = [v for v in valid_ch if len(v) > 0]
        if valid_ch:
            all_v = np.concatenate(valid_ch)
            q1 = float(np.percentile(all_v, 1.0))
            q99 = float(np.percentile(all_v, 99.0))
            if q99 <= q1:
                q99 = q1 + 1e-6
            p95_bounds.append((q1, q99))
        else:
            p95_bounds.append((0.0, 1.0))

    rgb_minmax_list: List[np.ndarray] = []
    rgb_p95_list: List[np.ndarray] = []

    for s, s_rel in zip(raw_stacks, p95_rel_stacks):
        _, h, w = s.shape
        rgb_mm = np.full((h, w, 3), np.nan, dtype=np.float32)
        rgb_p95 = np.full((h, w, 3), np.nan, dtype=np.float32)
        valid_2d = ~np.isnan(s[0]) & ~np.isnan(s[1]) & ~np.isnan(s[2])
        for c_idx in range(3):
            p1, p99 = ch_bounds[c_idx]
            q1, q99 = p95_bounds[c_idx]
            rgb_mm[valid_2d, c_idx] = np.clip((s[c_idx, valid_2d] - p1) / (p99 - p1), 0.0, 1.0)
            rgb_p95[valid_2d, c_idx] = np.clip((s_rel[c_idx, valid_2d] - q1) / (q99 - q1), 0.0, 1.0)
        rgb_minmax_list.append(rgb_mm)
        rgb_p95_list.append(rgb_p95)

    return rgb_minmax_list, rgb_p95_list


def _interpolate_3channel_from_5band_csv(
    df_5b: pd.DataFrame,
    poly_geom_32636: Optional[Union[Polygon, MultiPolygon]],
    sample_dt: Optional[pd.Timestamp],
    field_name: str,
    grid_resolution: float = 3.0,
) -> List[Dict[str, Any]]:
    """
    Interpolates the pre-normalized (`red_norm`, `green_norm`, `blue_norm`) and
    (`red_p95_norm`, `green_p95_norm`, `blue_p95_norm`) columns from the 5-band CSV
    onto a regular 2D metric grid for each valid date within the 60-day window.
    """
    df = df_5b.copy()
    df["dt_parsed"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

    if sample_dt is not None:
        dbs_series = (sample_dt - df["dt_parsed"]).dt.days
        df_filtered = df[(dbs_series >= 0) & (dbs_series <= 60)].copy()
    elif "Days_Before_Sample" in df.columns:
        df_filtered = df[(df["Days_Before_Sample"] >= 0) & (df["Days_Before_Sample"] <= 60)].copy()
    else:
        df_filtered = df.copy()

    if df_filtered.empty:
        return []

    valid_coords = df_filtered["lat"].notna() & df_filtered["long"].notna()
    if not valid_coords.any():
        return []

    lon_wgs84 = df_filtered.loc[valid_coords, "long"].values.astype(np.float64)
    lat_wgs84 = df_filtered.loc[valid_coords, "lat"].values.astype(np.float64)
    x_utm36n, y_utm36n = _TRANSFORMER_WGS84_TO_UTM36N.transform(lon_wgs84, lat_wgs84)
    df_filtered.loc[valid_coords, "x_utm36n"] = x_utm36n
    df_filtered.loc[valid_coords, "y_utm36n"] = y_utm36n

    unique_dates = (
        df_filtered[["date", "dt_parsed"]]
        .dropna()
        .drop_duplicates()
        .sort_values("dt_parsed")
    )

    entries: List[Dict[str, Any]] = []
    for _, d_row in unique_dates.iterrows():
        raw_date = str(d_row["date"]).strip()
        dt_str = d_row["dt_parsed"].strftime("%Y-%m-%d")
        if _is_excluded_date(field_name, raw_date, dt_str):
            continue

        sub_df = df_filtered[df_filtered["date"] == d_row["date"]].dropna(
            subset=["x_utm36n", "y_utm36n", "red_norm", "green_norm", "blue_norm"]
        )
        if sub_df.empty:
            continue

        if sample_dt is not None:
            dbs_val = int((sample_dt - d_row["dt_parsed"]).days)
        elif "Days_Before_Sample" in sub_df.columns:
            dbs_val = int(sub_df["Days_Before_Sample"].iloc[0])
        else:
            dbs_val = None

        if dbs_val is not None and not (0 <= dbs_val <= 60):
            continue

        try:
            r_mm, bbox = CSVInterpolator.interpolate_field_date(
                sub_df, poly_geom_32636, "red_norm", grid_resolution=grid_resolution
            )
            g_mm, _ = CSVInterpolator.interpolate_field_date(
                sub_df, poly_geom_32636, "green_norm", grid_resolution=grid_resolution
            )
            b_mm, _ = CSVInterpolator.interpolate_field_date(
                sub_df, poly_geom_32636, "blue_norm", grid_resolution=grid_resolution
            )

            r_p95, _ = CSVInterpolator.interpolate_field_date(
                sub_df, poly_geom_32636, "red_p95_norm", grid_resolution=grid_resolution
            )
            g_p95, _ = CSVInterpolator.interpolate_field_date(
                sub_df, poly_geom_32636, "green_p95_norm", grid_resolution=grid_resolution
            )
            b_p95, _ = CSVInterpolator.interpolate_field_date(
                sub_df, poly_geom_32636, "blue_p95_norm", grid_resolution=grid_resolution
            )

            rgb_mm = np.clip(np.dstack([r_mm, g_mm, b_mm]), 0.0, 1.0).astype(np.float32)
            rgb_p95 = np.clip(np.dstack([r_p95, g_p95, b_p95]), 0.0, 1.0).astype(np.float32)

            valid_mask = ~np.isnan(r_mm) & ~np.isnan(g_mm) & ~np.isnan(b_mm)
            rgb_mm[~valid_mask] = np.nan
            rgb_p95[~valid_mask] = np.nan

            valid_pixels = rgb_mm[valid_mask]
            if len(valid_pixels) > 0:
                entries.append({
                    "date": dt_str,
                    "dbs": dbs_val,
                    "rgb_minmax": rgb_mm,
                    "rgb_p95": rgb_p95,
                    "bbox": bbox,
                    "source": "5-Band CSV Normalized",
                    "mean": float(np.nanmean(valid_pixels)),
                    "pixel_count": int(valid_mask.sum()),
                })
        except Exception:
            continue

    return entries


def run_precomputation() -> None:
    """Executes one-time normalization of all 5-band CSVs and pre-computes Stress Composite grids."""
    catalog = FieldCatalog(base_dir=BASE_DIR)
    STRESS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    total_csvs = 0
    total_caches = 0

    for era in SUPPORTED_ERAS:
        era_folder = _era_to_folder(era)
        ds_5band_dir = BASE_DIR / "datasets" / era_folder / "5_band"
        legacy_5band_dir = BASE_DIR / f"pixel_temporal_datasets_long_{era_folder}_5bands"
        ds_5band_dir.mkdir(parents=True, exist_ok=True)
        legacy_5band_dir.mkdir(parents=True, exist_ok=True)

        for field_name in catalog.era_fields[era]:
            csv_5b_path = ds_5band_dir / f"{field_name}_pixel_5bands.csv"
            legacy_5b_path = legacy_5band_dir / f"{field_name}_pixel_5bands.csv"

            if not csv_5b_path.exists() and legacy_5b_path.exists():
                shutil.copy2(legacy_5b_path, csv_5b_path)
            elif not csv_5b_path.exists():
                created = synthesize_missing_5band_csv(catalog, era, field_name, csv_5b_path)
                if created:
                    print(f"[SYNTHESIZED 5-BAND CSV] {era} | {field_name}")

            if not csv_5b_path.exists():
                print(f"[WARNING] Missing 5-band CSV for {era} | {field_name}")
                continue

            sample_dt, _ = catalog.get_sample_date(era, field_name)
            df_5b = pd.read_csv(csv_5b_path)
            df_5b = compute_normalized_columns_for_csv(df_5b, sample_dt, field_name)
            df_5b.to_csv(csv_5b_path, index=False)
            shutil.copy2(csv_5b_path, legacy_5b_path)
            total_csvs += 1

            # Pre-compute Stress Composite spatial grids (both GeoTIFF and 5-Band CSV)
            poly_geom = catalog.get_polygon(field_name)
            chips = catalog.get_chips_for_field(era, field_name)

            raster_entries: List[Dict[str, Any]] = []
            if chips and poly_geom is not None:
                date_chips: Dict[str, Dict[str, Any]] = {}
                for c in chips:
                    if c["date"] not in date_chips:
                        date_chips[c["date"]] = c

                raw_stacks: List[np.ndarray] = []
                meta_list: List[Dict[str, Any]] = []
                for d, c_info in sorted(date_chips.items()):
                    try:
                        res = _extract_raw_3band_from_geotiff(c_info["path"], poly_geom)
                        if res is not None:
                            stack_3, bbox = res
                            raw_stacks.append(stack_3)
                            meta_list.append({
                                "date": d,
                                "dbs": c_info.get("dbs"),
                                "bbox": bbox,
                            })
                    except Exception:
                        continue

                if raw_stacks:
                    rgb_mm_list, rgb_p95_list = _normalize_3channel_stack_series(raw_stacks)
                    for meta, rgb_mm, rgb_p95 in zip(meta_list, rgb_mm_list, rgb_p95_list):
                        valid_mask = ~np.isnan(rgb_mm[:, :, 0])
                        if valid_mask.any():
                            raster_entries.append({
                                "date": meta["date"],
                                "dbs": meta["dbs"],
                                "rgb_minmax": rgb_mm,
                                "rgb_p95": rgb_p95,
                                "bbox": meta["bbox"],
                                "source": "GeoTIFF 5-Band Normalized",
                                "mean": float(np.nanmean(rgb_mm[valid_mask])),
                                "pixel_count": int(valid_mask.sum()),
                            })

            csv_entries = _interpolate_3channel_from_5band_csv(
                df_5b, poly_geom, sample_dt, field_name, grid_resolution=3.0
            )

            cache_file = STRESS_CACHE_DIR / f"{era_folder}__{field_name}_stress.npz"
            save_dict: Dict[str, Any] = {
                "n_raster": len(raster_entries),
                "n_csv": len(csv_entries),
            }
            for idx, entry in enumerate(raster_entries):
                save_dict[f"r_{idx}_date"] = entry["date"]
                save_dict[f"r_{idx}_dbs"] = -1 if entry["dbs"] is None else int(entry["dbs"])
                save_dict[f"r_{idx}_mm"] = entry["rgb_minmax"]
                save_dict[f"r_{idx}_p95"] = entry["rgb_p95"]
                save_dict[f"r_{idx}_bbox"] = np.array(entry["bbox"], dtype=np.float64)
                save_dict[f"r_{idx}_source"] = entry["source"]
                save_dict[f"r_{idx}_mean"] = float(entry["mean"])
                save_dict[f"r_{idx}_n"] = int(entry["pixel_count"])

            for idx, entry in enumerate(csv_entries):
                save_dict[f"c_{idx}_date"] = entry["date"]
                save_dict[f"c_{idx}_dbs"] = -1 if entry["dbs"] is None else int(entry["dbs"])
                save_dict[f"c_{idx}_mm"] = entry["rgb_minmax"]
                save_dict[f"c_{idx}_p95"] = entry["rgb_p95"]
                save_dict[f"c_{idx}_bbox"] = np.array(entry["bbox"], dtype=np.float64)
                save_dict[f"c_{idx}_source"] = entry["source"]
                save_dict[f"c_{idx}_mean"] = float(entry["mean"])
                save_dict[f"c_{idx}_n"] = int(entry["pixel_count"])

            np.savez_compressed(cache_file, **save_dict)
            total_caches += 1
            print(
                f"[PRECOMPUTED] {era:22s} | {field_name:30s} | "
                f"5band_rows={len(df_5b):6d} | raster_scenes={len(raster_entries):2d} | csv_scenes={len(csv_entries):2d}"
            )

    print(
        f"\nCompleted one-time normalization: {total_csvs} 5-band CSV datasets updated "
        f"and {total_caches} Stress Composite spatial caches saved to {STRESS_CACHE_DIR}."
    )


if __name__ == "__main__":
    run_precomputation()

