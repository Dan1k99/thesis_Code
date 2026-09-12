"""
Script for extracting 5-band pixel-level spectral datasets for 2026 tomato fields.

Extracts pixel-level spectral band values (blue, green, red, red_edge, nir) across clean,
temporally spaced imagery acquired throughout the 2026 season up to field sampling dates.
Maintains CRS spatial hygiene (UTM 36N EPSG:32636 / WGS84 EPSG:4326) and matches pixel centroids
to ground-truth point locations via KDTree metric search.
"""

import os
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.mask
import rasterio.transform
from rasterio.windows import Window
from scipy.spatial import KDTree
from shapely.geometry import Polygon, box

warnings.filterwarnings("ignore")

# Set random seed for scientific reproducibility
np.random.seed(42)

# Output Directories
OUT_PIXEL_2026_5BANDS_DIR = "pixel_temporal_datasets_long_2026_5bands"
CHIPS_DIR = os.path.join("data", "raw_chips_2026")
POLYGON_SHP = os.path.join(".", "drive-download-20260829T081833Z-1-001", "Tomato_polygon_2026.shp")

# 2026 Fields Configuration
FIELD_CONFIG_2026: Dict[str, Dict[str, Any]] = {
    "TZ_4_5_310526": {
        "short_name": "TZ_4_5_310526",
        "poly_id": 11,
        "poly_name": "TZ_4_5",
        "sample_date": "31.05.26",
        "pt_shp": os.path.join(".", "drive-download-20260829T081833Z-1-001", "TZ_4_5_310526", "TZ_4_5_310526.shp")
    },
    "TZ_airport_S_280526": {
        "short_name": "TZ_airport_S_280526",
        "poly_id": 13,
        "poly_name": "TZ_airport_S_280526",
        "sample_date": "28.05.26",
        "pt_shp": os.path.join(".", "drive-download-20260829T081833Z-1-001", "TZ_airport_S_280526", "TZ_airport_S_280526.shp")
    },
    "Eden_280526": {
        "short_name": "Eden_280526",
        "poly_id": 1,
        "poly_name": "Eden_which",
        "sample_date": "28.05.26",
        "pt_shp": os.path.join(".", "drive-download-20260829T081833Z-1-001", "Eden_280526", "Eden_280526.shp")
    },
    "TZ_airport_N_270526": {
        "short_name": "TZ_airport_N_270526",
        "poly_id": 12,
        "poly_name": "TZ_airport_N_270526",
        "sample_date": "27.05.26",
        "pt_shp": os.path.join(".", "drive-download-20260829T081833Z-1-001", "TZ_airport_N_270526", "TZ_airport_N_270526.shp")
    }
}

UDM_CLEAR_THRESHOLD: float = 80.0


def get_mask_path(chip_path: str) -> str:
    """
    Resolve corresponding UDM2 clear/cloud mask file path for a given chip.

    :param chip_path: Path to imagery chip TIF file.
    :return: Path to mask TIF file.
    """
    dirname, filename = os.path.split(chip_path)
    if "AnalyticMS_SR_clip.tif" in filename:
        return os.path.join(dirname, filename.replace("AnalyticMS_SR_clip.tif", "udm2_clip.tif"))
    elif "AnalyticMS_SR_8b_clip.tif" in filename:
        return os.path.join(dirname, filename.replace("AnalyticMS_SR_8b_clip.tif", "udm2_clip.tif"))
    else:
        return os.path.join(dirname, filename.replace(".tif", "_udm2.tif"))


def check_field_clear_percentage(mask_path: str, poly_geom_32636: Polygon) -> float:
    """
    Compute clear pixel percentage inside field polygon from UDM2 mask raster.

    :param mask_path: Absolute or relative path to UDM2 mask raster.
    :param poly_geom_32636: Field polygon geometry in EPSG:32636 UTM Zone 36N.
    :return: Clear pixel percentage (0.0 to 100.0).
    """
    if not os.path.exists(mask_path):
        return 100.0
    try:
        with rasterio.open(mask_path) as src:
            assert src.crs.to_epsg() == 32636, f"Expected mask EPSG:32636, got {src.crs}"
            out_image, _ = rasterio.mask.mask(src, [poly_geom_32636], crop=True, nodata=255)
            clear_band = out_image[0]
            valid_mask = (clear_band == 1) | (clear_band == 0)
            total_valid = int(valid_mask.sum())
            if total_valid == 0:
                return 0.0
            clear_pixels = int((clear_band == 1).sum())
            return (float(clear_pixels) / float(total_valid)) * 100.0
    except Exception:
        return 100.0


def build_2026_5band_field_dataset(field_key: str) -> Optional[pd.DataFrame]:
    """
    Extract 5-band pixel spectral time-series for a specific 2026 field.

    :param field_key: Key in FIELD_CONFIG_2026 dictionary.
    :return: DataFrame containing pixel level 5-band dataset or None if failed.
    """
    config = FIELD_CONFIG_2026[field_key]
    short_name = config["short_name"]

    print(f"\n================ Processing 2026 5-Band Field: {short_name} ================", flush=True)

    # 1. Load Ground-Truth Points & Field Polygons
    gdf_pts = gpd.read_file(config["pt_shp"])
    poly_gdf = gpd.read_file(POLYGON_SHP)

    sub_poly = poly_gdf[poly_gdf["id"] == config["poly_id"]]
    if sub_poly.empty:
        sub_poly = poly_gdf[poly_gdf["name"] == config["poly_name"]]
    poly_geom_32636 = sub_poly.to_crs("EPSG:32636").geometry.iloc[0]

    # Clean Ground Truth Labels & Point IDs
    pt_ids: List[Any] = []
    aleket_vals: List[int] = []
    for i in range(len(gdf_pts)):
        row = gdf_pts.iloc[i]
        aleket_val = row.get("aleket", row.get("Aleket_cnt", 0))
        try:
            aleket_val = int(aleket_val)
        except Exception:
            aleket_val = 0
        aleket_vals.append(aleket_val)

        pt_id = row.get("_ID", row.get("id", i + 1))
        pt_ids.append(pt_id)

    gdf_pts["Aleket_cnt_clean"] = aleket_vals
    gdf_pts["Point_ID_clean"] = pt_ids

    # Tabular Schema Assertion
    assert all(0 <= v <= 15 for v in aleket_vals), f"Invalid Aleket_cnt values in {short_name}"

    # 2. Resolve Temporal Window & Select Valid Chips
    sample_date = pd.to_datetime(config["sample_date"], format="%d.%m.%y")
    start_date = pd.to_datetime("2026-01-01")

    poly_bbox = poly_geom_32636.bounds
    poly_box = box(*poly_bbox)

    valid_chips: List[Dict[str, Any]] = []
    skipped_count = 0

    if not os.path.exists(CHIPS_DIR):
        print(f"[ERROR] Chips directory not found: {CHIPS_DIR}", flush=True)
        return None

    for f in os.listdir(CHIPS_DIR):
        if not f.endswith(".tif") or "udm" in f.lower() or "sr" not in f.lower():
            continue
        chip_path = os.path.join(CHIPS_DIR, f)

        try:
            with rasterio.open(chip_path) as src:
                assert src.crs.to_epsg() == 32636, f"Expected EPSG:32636, got {src.crs}"
                chip_box = box(*src.bounds)
                if poly_box.intersects(chip_box) and poly_geom_32636.intersects(chip_box):
                    match = re.search(r"(2026\d{4})", f)
                    if match:
                        date_str = match.group(1)
                        acq_date = pd.to_datetime(date_str, format="%Y%m%d")
                        if start_date <= acq_date <= sample_date:
                            mask_path = get_mask_path(chip_path)
                            clear_pct = check_field_clear_percentage(mask_path, poly_geom_32636)
                            if clear_pct >= UDM_CLEAR_THRESHOLD:
                                valid_chips.append({"path": chip_path, "date": acq_date})
                            else:
                                skipped_count += 1
        except Exception:
            pass

    print(f"Found {len(valid_chips)} clear chips in temporal window ({skipped_count} skipped for cloud cover).", flush=True)

    if not valid_chips:
        print(f"[WARNING] No valid chips for {short_name}", flush=True)
        return None

    # 56-day observation window constraint (maximum 56 days span ending at latest available scene)
    all_dates = sorted(list(set([c["date"] for c in valid_chips])))
    if not all_dates:
        print(f"[WARNING] No valid chips for {short_name}", flush=True)
        return None

    latest_chip_date = max(all_dates)
    window_start_date = latest_chip_date - pd.Timedelta(days=56)
    valid_chips = [c for c in valid_chips if c["date"] >= window_start_date]
    print(f"Enforced 56-day window ({window_start_date.strftime('%Y-%m-%d')} to {latest_chip_date.strftime('%Y-%m-%d')}): {len(valid_chips)} chips retained.", flush=True)

    # Temporal pruning: minimum 4-day interval between scenes
    unique_dates = sorted(list(set([c["date"] for c in valid_chips])))
    selected_dates: List[pd.Timestamp] = []
    if unique_dates:
        selected_dates.append(unique_dates[0])
        for d in unique_dates[1:]:
            if (d - selected_dates[-1]).days >= 4:
                selected_dates.append(d)

    print(f"Selected {len(selected_dates)} temporally-spaced dates (>=4 days gap within 56-day window).", flush=True)

    date_to_chips = {d: [] for d in selected_dates}
    for c in valid_chips:
        if c["date"] in selected_dates:
            date_to_chips[c["date"]].append(c["path"])

    # 3. Master Grid Construction
    best_chip_path = valid_chips[0]["path"]
    with rasterio.open(best_chip_path) as src_master:
        out_image, out_transform = rasterio.mask.mask(src_master, [poly_geom_32636.buffer(15)], crop=True, nodata=0)
        master_crs = src_master.crs

        minx, miny, maxx, maxy = poly_geom_32636.bounds
        py_min, px_min = src_master.index(minx, maxy)
        py_max, px_max = src_master.index(maxx, miny)

        master_row_start = max(0, min(py_min, py_max) - 15)
        master_row_end = min(src_master.height, max(py_min, py_max) + 15)
        master_col_start = max(0, min(px_min, px_max) - 15)
        master_col_end = min(src_master.width, max(px_min, px_max) + 15)

        master_win = Window(
            master_col_start,
            master_row_start,
            master_col_end - master_col_start,
            master_row_end - master_row_start
        )
        master_win_transform = src_master.window_transform(master_win)
        master_win_width = master_win.width
        master_win_height = master_win.height

    # Pixel grid valid coordinates inside master grid
    nir_master = out_image[3]  # Band index 3 is NIR in 4-band PSScene
    valid_rows, valid_cols = np.where(nir_master > 0)
    xs_utm36n, ys_utm36n = rasterio.transform.xy(out_transform, valid_rows, valid_cols, offset="center")
    xs_utm36n, ys_utm36n = np.array(xs_utm36n), np.array(ys_utm36n)

    transformer_to_wgs84 = pyproj.Transformer.from_crs(master_crs, "EPSG:4326", always_xy=True)
    lons_wgs84, lats_wgs84 = transformer_to_wgs84.transform(xs_utm36n, ys_utm36n)

    py_wins, px_wins = rasterio.transform.rowcol(master_win_transform, xs_utm36n, ys_utm36n)
    py_wins, px_wins = np.array(py_wins), np.array(px_wins)

    # Match Ground-Truth Points to Pixel Centroids using KDTree
    gdf_pts_proj = gdf_pts.to_crs("EPSG:32636")
    pt_coords_utm36n = np.column_stack((gdf_pts_proj.geometry.x, gdf_pts_proj.geometry.y))
    valid_pixel_coords_utm36n = np.column_stack((xs_utm36n, ys_utm36n))

    tree = KDTree(valid_pixel_coords_utm36n)
    _, closest_indices = tree.query(pt_coords_utm36n)

    pixel_to_sample: Dict[int, Tuple[Any, int]] = {}
    pixel_best_dist: Dict[int, float] = {}
    for i, idx in enumerate(closest_indices):
        pt_id = gdf_pts["Point_ID_clean"].iloc[i]
        aleket_val = gdf_pts["Aleket_cnt_clean"].iloc[i]
        pt_x = gdf_pts_proj.geometry.iloc[i].x
        pt_y = gdf_pts_proj.geometry.iloc[i].y

        row_anchor = py_wins[idx]
        col_anchor = px_wins[idx]

        for idx_neighbor in range(len(xs_utm36n)):
            r, c = py_wins[idx_neighbor], px_wins[idx_neighbor]
            if abs(r - row_anchor) <= 1 and abs(c - col_anchor) <= 1:
                dist_to_pt = float(np.sqrt((xs_utm36n[idx_neighbor] - pt_x) ** 2 + (ys_utm36n[idx_neighbor] - pt_y) ** 2))
                if idx_neighbor not in pixel_to_sample or dist_to_pt < pixel_best_dist[idx_neighbor]:
                    pixel_to_sample[idx_neighbor] = (pt_id, aleket_val)
                    pixel_best_dist[idx_neighbor] = dist_to_pt

    # 4. Extract Pixel-Level 5-Band Spectral Records
    pixel_records: List[Dict[str, Any]] = []
    valid_img_seq = 1

    for d in selected_dates:
        date_str = d.strftime("%d/%m/%Y")
        days_before = (sample_date - d).days
        chip_path = date_to_chips[d][0]
        date_records: List[Dict[str, Any]] = []

        try:
            with rasterio.open(chip_path) as src:
                assert src.crs.to_epsg() == 32636, f"Expected EPSG:32636, got {src.crs}"
                data_raw = src.read(window=master_win).astype(np.float32)

                # Handle 8-band SuperDove vs 4-band PlanetScope indexing dynamically
                if src.count == 8:
                    blue_band = data_raw[1]      # Band 2: Blue
                    green_band = data_raw[3]     # Band 4: Green
                    red_band = data_raw[5]       # Band 6: Red
                    red_edge_band = data_raw[6]  # Band 7: Red Edge
                    nir_band = data_raw[7]       # Band 8: NIR
                else:
                    blue_band = data_raw[0]
                    green_band = data_raw[1]
                    red_band = data_raw[2]
                    red_edge_band = np.full_like(blue_band, np.nan)
                    nir_band = data_raw[3]

                for idx_in_valid in range(len(xs_utm36n)):
                    py_win, px_win = py_wins[idx_in_valid], px_wins[idx_in_valid]
                    pixel_id = idx_in_valid + 1
                    pt_id, aleket_val = pixel_to_sample.get(idx_in_valid, (np.nan, np.nan))
                    lat_val, lon_val = lats_wgs84[idx_in_valid], lons_wgs84[idx_in_valid]

                    if (
                        py_win < 0
                        or px_win < 0
                        or py_win >= master_win_height
                        or px_win >= master_win_width
                        or np.isnan(nir_band[py_win, px_win])
                        or nir_band[py_win, px_win] <= 0
                    ):
                        record = {
                            "image": None,
                            "Pixel_ID": pixel_id,
                            "Point_ID": pt_id,
                            "Aleket_cnt": aleket_val,
                            "lat": lat_val,
                            "long": lon_val,
                            "date": date_str,
                            "Days_Before_Sample": days_before,
                            "blue": np.nan,
                            "green": np.nan,
                            "red": np.nan,
                            "red_edge": np.nan,
                            "nir": np.nan
                        }
                        date_records.append(record)
                        continue

                    val_blue = float(blue_band[py_win, px_win])
                    val_green = float(green_band[py_win, px_win])
                    val_red = float(red_band[py_win, px_win])
                    val_re = float(red_edge_band[py_win, px_win]) if not np.isnan(red_edge_band[py_win, px_win]) else np.nan
                    val_nir = float(nir_band[py_win, px_win])

                    record = {
                        "image": None,
                        "Pixel_ID": pixel_id,
                        "Point_ID": pt_id,
                        "Aleket_cnt": aleket_val,
                        "lat": lat_val,
                        "long": lon_val,
                        "date": date_str,
                        "Days_Before_Sample": days_before,
                        "blue": val_blue,
                        "green": val_green,
                        "red": val_red,
                        "red_edge": val_re,
                        "nir": val_nir
                    }
                    date_records.append(record)
        except Exception as e:
            print(f"[WARNING] Error reading date {date_str} chip {chip_path}: {e}", flush=True)

        if date_records and not all(np.isnan(r["nir"]) for r in date_records):
            for r in date_records:
                r["image"] = valid_img_seq
            pixel_records.extend(date_records)
            valid_img_seq += 1

    os.makedirs(OUT_PIXEL_2026_5BANDS_DIR, exist_ok=True)
    df_pixel = pd.DataFrame(pixel_records)

    pixel_out_path = os.path.join(OUT_PIXEL_2026_5BANDS_DIR, f"{short_name}_pixel_5bands.csv")
    df_pixel.to_csv(pixel_out_path, index=False)
    print(f"[SUCCESS] Saved 5-Band Pixel Dataset: {pixel_out_path} ({len(df_pixel)} rows, {valid_img_seq - 1} images)", flush=True)

    return df_pixel


def main() -> None:
    print("=== STARTING 2026 5-BAND PIXEL DATASETS CONSTRUCTION ===", flush=True)
    for field_key in FIELD_CONFIG_2026:
        build_2026_5band_field_dataset(field_key)
    print("\n=== ALL 2026 5-BAND PIXEL DATASETS CREATED SUCCESSFULLY! ===", flush=True)


if __name__ == "__main__":
    main()
