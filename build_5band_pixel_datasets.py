"""
Script for extracting 5-band pixel-level spectral datasets for 2025 and historical (2010-2012) fields.

Extracts pixel-level spectral band values (blue, green, red, red_edge, nir) across clean,
temporally spaced imagery acquired throughout field seasons up to field sampling dates.
Maintains CRS spatial hygiene (UTM 36N EPSG:32636 / WGS84 EPSG:4326) and matches pixel centroids
to ground-truth point locations via KDTree metric search.
"""

import os
import re
import warnings
import concurrent.futures
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fiona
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
OUT_HISTORICAL_5BANDS_DIR = "datasets/historical/5_band"
OUT_2025_5BANDS_DIR = "datasets/2025/5_band"

CLEAN_TABLES_DIR = "clean_tables"
EXTRACTED_LAYERS_DIR = "extracted_layers"
POLYGON_GPKG_PATH = os.path.join("qgis", "all_layers_with_polygons.gpkg")

UDM_CLEAR_THRESHOLD: float = 80.0

# --- Definition of sample dates for each field ---
SAMPLE_DATES: Dict[str, str] = {
    "Broomrape_Sampling_Gonen_2025-06-30": "30.06.25",
    "Boundary_Fields_Baseline_2011 — Yagur_buki": "21.07.11",
    "Boundary_Fields_Baseline_2011 — Yaen_kavnoa": "25.07.11",
    "Boundary_Fields_Baseline_2011 — Reem_damon_5": "14.07.11",
    "Boundary_Fields_Baseline_2011 — Reem_bialik_west": "14.07.11",
    "Boundary_Fields_Baseline_2011 — Hulata_krad_3_4": "02.08.11",
    "Boundary_Fields_Baseline_2011 — EHI_ablek_south": "30.06.11",
    "Boundary_Fields_Baseline_2011 — HavatGadash_30": "07.08.11",
    "Boundary_Fields_Baseline_2011 — Eden_gimel": "03.06.11",
    "Monitor_GDD562_Broomrape_2025-05-25": "25.05.25",
    "Boundary_Fields_Addition_2010-12 — Yaen_31_2012": "05.07.12",
    "Boundary_Fields_Addition_2010-12 — Sde_Nachum_2012": "21.06.12",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_tukan_d_2012": "06.06.12",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_Kemach_W_2012": "09.06.11",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_kemach_E": "09.06.11",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_hamra_hey_2012": "30.05.12",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_2011_shokef_alef": "02.06.11",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_2011_hamra_vav": "02.06.11",
    "Boundary_Fields_Addition_2010-12 — Mesilot_um_savisa_2011": "03.06.11",
    "Boundary_Fields_Addition_2010-12 — Mesilot_mafrek_E_2011": "22.06.11",
    "Boundary_Fields_Addition_2010-12 — Maale_gilboa_makruz_2011": "10.06.11",
    "Boundary_Fields_Addition_2010-12 — Geva_13_2012": "28.06.12",
    "Boundary_Fields_Addition_2010-12 — Kfar_horash_2011": "01.07.11",
    "Boundary_Fields_Addition_2010-12 — Kfar_blum_rekiak_E_2012": "20.07.12",
    "Boundary_Fields_Addition_2010-12 — Kfar_blum_b_2011": "07.08.11",
    "Boundary_Fields_Addition_2010-12 — Havat_Gadash_2_2012": "26.07.12",
    "Boundary_Fields_Addition_2010-12 — Eden_hei_2012": "15.06.12",
    "Boundary_Fields_Addition_2010-12 — EHI_tet_2012": "02.07.12",
    "Boundary_Fields_Addition_2010-12 — Eden_d_2012": "14.06.12",
    "Monitor_GDD714_Broomrape_2025-06-05": "05.06.25",
    "Boundary_Fields_Addition_2010-12 — Gadasj_haemek_2010": "05.07.10",
    "fields_2010 — Dan_BeitHilel_east": "10.08.10",
    "fields_2010 — Dan_Namme4east_1_points": "25.08.10",
    "fields_2010 — Dan_Namme4east_2_points": "25.08.10",
    "fields_2010 — EHI_emek_d_points": "01.06.10",
    "fields_2010 — EHI_hey_points": "01.06.10",
    "fields_2010 — Geva": "01.06.10",
    "fields_2010 — havateden_hey_points": "09.06.10",
    "fields_2010 — HavatGadash": "28.07.10",
    "fields_2010 — Hulata_west_points": "17.08.10",
    "fields_2010 — Yagur72": "12.07.10",
    "fields_2010 — Yagur90": "14.07.10",
    "fields_2010 — Yifaat_Kishon1_points": "21.07.10",
    "fields_2010 — Yifaat_vav": "18.07.10",
    "fields_2010 — kfarHahoresh_37": "18.07.10",
    "Havat_mataim_7.7.2025": "07.07.25",
    "manara_160725": "16.07.25",
    "rimonim_100725": "10.07.25",
    "Sasa_7_3.8.25": "03.08.25",
    "Kfar_sald_shaked_east_240725": "24.07.25",
    "Shamir_har_100725": "24.07.25",
    "hazorea_100825": "10.08.25",
    "gonen_maagar_220725": "22.07.25"
}

MAPPING_2025: Dict[str, Tuple[str, str]] = {
    "Broomrape_Sampling_Gonen_2025-06-30.csv": ("Gonen_2025", "Gonen_2025"),
    "gonen_maagar_220725.csv": ("gonen_maagar_220725", "gonen_maagar_220725_poly"),
    "Havat_mataim_7.7.2025.csv": ("Havat_mataim_7.7.2025", "Havat_mataim_7.7.2025_poly"),
    "manara_160725.csv": ("manara_160725", "manara_160725_poly"),
    "rimonim_100725.csv": ("rimonim_100725", "rimonim_100725_poly"),
    "Sasa_7_3.8.25.csv": ("Sasa_7_3.8.25", "Sasa_7_3.8.25_poly"),
    "Kfar_sald_shaked_east_240725.csv": ("Kfar_sald_shaked_east_240725", "Kfar_sald_shaked_east_240725_poly"),
    "Shamir_har_100725.csv": ("Shamir_har_100725", "Shamir_har_100725_poly"),
    "hazorea_100825.csv": ("hazorea_100825", "hazorea_100825_poly"),
    "Monitor_GDD562_Broomrape_2025-05-25.csv": ("GDD562_2025", "GDD562_2025"),
    "Monitor_GDD714_Broomrape_2025-06-05.csv": ("GDD714_2025", "GDD714_2025")
}


def get_mask_path_and_type(chip_path: str) -> Tuple[str, bool]:
    """Resolves mask path and mask type (UDM2 vs legacy UDM)."""
    dirname, filename = os.path.split(chip_path)
    if "AnalyticMS_SR_8b_clip.tif" in filename:
        mask_filename = filename.replace("AnalyticMS_SR_8b_clip.tif", "udm2_clip.tif")
        return os.path.join(dirname, mask_filename), True
    elif "Analytic_SR_clip.tif" in filename:
        mask_filename = filename.replace("Analytic_SR_clip.tif", "udm_clip.tif")
        return os.path.join(dirname, mask_filename), False
    else:
        if "_SR_8b_clip.tif" in filename:
            mask_filename = filename.replace("_SR_8b_clip.tif", "_udm2_clip.tif")
            return os.path.join(dirname, mask_filename), True
        elif "_SR_clip.tif" in filename:
            mask_filename = filename.replace("_SR_clip.tif", "_udm_clip.tif")
            return os.path.join(dirname, mask_filename), False
        else:
            mask_filename = filename.replace(".tif", "_udm.tif")
            return os.path.join(dirname, mask_filename), False


def check_field_clear_percentage(mask_path: str, poly_geom_32636: Polygon, is_udm2: bool) -> float:
    """Computes clear percentage inside polygon from mask."""
    if not os.path.exists(mask_path):
        return 100.0
    try:
        with rasterio.open(mask_path) as src:
            assert src.crs.to_epsg() == 32636, f"Expected mask EPSG:32636, got {src.crs}"
            out_image, _ = rasterio.mask.mask(src, [poly_geom_32636], crop=True, nodata=255)
            if is_udm2:
                clear_band = out_image[0]
                valid_mask = (clear_band == 1) | (clear_band == 0)
                total_valid = valid_mask.sum()
                if total_valid == 0:
                    return 0.0
                clear_pixels = (clear_band == 1).sum()
                return float(clear_pixels) / float(total_valid) * 100.0
            else:
                udm_band = out_image[0]
                valid_mask = (udm_band != 255) & (udm_band != 1)
                total_valid = valid_mask.sum()
                if total_valid == 0:
                    return 0.0
                clear_pixels = (udm_band[valid_mask] == 0).sum()
                return float(clear_pixels) / float(total_valid) * 100.0
    except Exception:
        return 100.0


def map_csv_to_field_info(csv_name: str) -> Optional[Tuple[str, str, str]]:
    """Maps CSV filename to (short_name, poly_layer_name, year_group)."""
    if "Monitor_GDD562" in csv_name:
        return None

    if "—" in csv_name:
        parts = csv_name.split("—")
        short_name = parts[-1].strip().replace(".csv", "")
        if short_name in ["Gadasj_haemek_2010", "Kfar_blum_b_2011"]:
            return None
        return short_name, short_name, "historical"
    else:
        if csv_name in MAPPING_2025:
            short_name, poly_layer_name = MAPPING_2025[csv_name]
            return short_name, poly_layer_name, "2025"
        else:
            return None


def process_single_field(csv_name: str, poly_geom_32636: Optional[Polygon] = None) -> Tuple[str, int]:
    """Processes a single 2025 or historical field to extract 5-band pixel dataset."""
    try:
        mapping_info = map_csv_to_field_info(csv_name)
        if not mapping_info:
            return f"[SKIP] {csv_name}: Excluded or skipped by mapping criteria", 0

        short_name, poly_layer_name, year_group = mapping_info

        if year_group == "historical":
            chips_dir = "data/raw_chips"
            out_dir = OUT_HISTORICAL_5BANDS_DIR
        else:
            chips_dir = "data/raw_chips_2025"
            out_dir = OUT_2025_5BANDS_DIR

        os.makedirs(out_dir, exist_ok=True)
        out_csv_path = os.path.join(out_dir, f"{short_name}_pixel_5bands.csv")
        if os.path.exists(out_csv_path):
            return f"[SUCCESS] {csv_name} -> {short_name}_pixel_5bands.csv (already exists)", 0

        csv_path = os.path.join(CLEAN_TABLES_DIR, csv_name)
        pts_gpkg_path = os.path.join(EXTRACTED_LAYERS_DIR, csv_name.replace(".csv", ".gpkg"))

        df_table = pd.read_csv(csv_path)
        assert "Aleket_cnt" in df_table.columns
        assert pd.api.types.is_numeric_dtype(df_table["Aleket_cnt"])
        valid_aleket = df_table["Aleket_cnt"].dropna()
        assert (valid_aleket % 1 == 0).all()
        assert valid_aleket.between(0, 15).all()

        if not os.path.exists(pts_gpkg_path):
            return f"[ERROR] {csv_name}: Point GeoPackage {pts_gpkg_path} missing", 0
        gdf_pts = gpd.read_file(pts_gpkg_path)
        assert len(gdf_pts) == len(df_table)

        pt_ids = []
        for i in range(len(df_table)):
            pt_id = None
            for col_candidate in ["_ID", "id", "ID", "ObjectID", "OBJECTID", "Od", "Id", "Idpocket"]:
                if col_candidate in df_table.columns:
                    pt_id = df_table[col_candidate].iloc[i]
                    break
            if pt_id is None:
                pt_id = i + 1
            pt_ids.append(pt_id)

        gdf_pts["Aleket_cnt_clean"] = df_table["Aleket_cnt"]
        gdf_pts["Point_ID_clean"] = pt_ids

        if poly_geom_32636 is None:
            try:
                gdf_poly = gpd.read_file(POLYGON_GPKG_PATH, layer=poly_layer_name)
            except Exception:
                return f"[SKIP] {csv_name}: Polygon layer {poly_layer_name} not found in GPKG", 0

            if gdf_poly.empty:
                return f"[SKIP] {csv_name}: Polygon layer {poly_layer_name} has no geometries", 0

            gdf_poly_32636 = gdf_poly.to_crs("EPSG:32636")
            poly_geom_32636 = gdf_poly_32636.geometry.iloc[0]

        csv_base = csv_name.replace(".csv", "")
        if csv_base not in SAMPLE_DATES:
            return f"[SKIP] {csv_name}: Sample date missing in SAMPLE_DATES dictionary", 0

        s_date_str = SAMPLE_DATES[csv_base]
        sample_date = pd.to_datetime(s_date_str, format="%d.%m.%y")
        start_date = sample_date - timedelta(days=60)

        poly_bbox = poly_geom_32636.bounds
        poly_box = box(*poly_bbox)

        valid_chips = []
        skipped_count = 0
        for f in os.listdir(chips_dir):
            if not f.endswith(".tif") or "udm" in f.lower() or "sr" not in f.lower():
                continue
            chip_path = os.path.join(chips_dir, f)

            try:
                with rasterio.open(chip_path) as src:
                    assert src.crs.to_epsg() == 32636
                    chip_box = box(*src.bounds)
                    if poly_box.intersects(chip_box) and poly_geom_32636.intersects(chip_box):
                        match = re.search(r"(20\d{2}-?\d{2}-?\d{2})", f)
                        if match:
                            date_str = match.group(1)
                            acq_date = pd.to_datetime(date_str)
                            if start_date <= acq_date <= sample_date:
                                mask_path, is_udm2 = get_mask_path_and_type(chip_path)
                                clear_pct = check_field_clear_percentage(mask_path, poly_geom_32636, is_udm2)
                                if clear_pct >= UDM_CLEAR_THRESHOLD:
                                    valid_chips.append({"path": chip_path, "date": acq_date})
                                else:
                                    skipped_count += 1
            except Exception:
                pass

        if not valid_chips:
            return f"[SKIP] {csv_name}: No overlapping chips found", skipped_count

        unique_dates = sorted(list(set([c["date"] for c in valid_chips])))
        selected_dates = []
        if unique_dates:
            selected_dates.append(unique_dates[0])
            for d in unique_dates[1:]:
                if (d - selected_dates[-1]).days >= 4:
                    selected_dates.append(d)

        if len(selected_dates) < 3:
            return f"[SKIP] {csv_name}: Less than 3 temporally spaced images in 60-day window", skipped_count

        date_to_chips = {d: [] for d in selected_dates}
        for c in valid_chips:
            if c["date"] in selected_dates:
                date_to_chips[c["date"]].append(c["path"])

        # Band Indexing Strategy
        if year_group == "historical":
            # RapidEye 5-band: 0=Blue, 1=Green, 2=Red, 3=RedEdge, 4=NIR
            blue_idx, green_idx, red_idx, red_edge_idx, nir_idx = 0, 1, 2, 3, 4
        else:
            # 2025 PlanetScope 8-band: 1=Blue, 3=Green, 5=Red, 6=RedEdge, 7=NIR
            blue_idx, green_idx, red_idx, red_edge_idx, nir_idx = 1, 3, 5, 6, 7

        best_chip_path = None
        best_pixel_count = -1
        best_out_image = None
        best_out_transform = None
        best_src_master_crs = None

        for d in selected_dates:
            for chip_path in date_to_chips[d]:
                try:
                    with rasterio.open(chip_path) as src:
                        out_image, out_transform = rasterio.mask.mask(src, [poly_geom_32636.buffer(15)], crop=True, nodata=0)
                        nir_band = out_image[nir_idx]
                        valid_count = (nir_band > 0).sum()
                        if valid_count > best_pixel_count:
                            best_pixel_count = valid_count
                            best_chip_path = chip_path
                            best_out_image = out_image
                            best_out_transform = out_transform
                            best_src_master_crs = src.crs
                except Exception:
                    pass

        if best_pixel_count <= 0 or best_chip_path is None:
            return f"[ERROR] {csv_name}: No pixels with NIR > 0 found inside polygon in any overlapping chip", skipped_count

        nir_master = best_out_image[nir_idx]
        valid_rows, valid_cols = np.where(nir_master > 0)

        xs_utm36n, ys_utm36n = rasterio.transform.xy(best_out_transform, valid_rows, valid_cols, offset="center")
        xs_utm36n = np.array(xs_utm36n)
        ys_utm36n = np.array(ys_utm36n)

        transformer_to_wgs84 = pyproj.Transformer.from_crs(best_src_master_crs, "EPSG:4326", always_xy=True)
        lons_wgs84, lats_wgs84 = transformer_to_wgs84.transform(xs_utm36n, ys_utm36n)

        with rasterio.open(best_chip_path) as src_master:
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
            master_win_crs = src_master.crs

        py_wins, px_wins = rasterio.transform.rowcol(master_win_transform, xs_utm36n, ys_utm36n)
        py_wins = np.array(py_wins)
        px_wins = np.array(px_wins)

        gdf_pts_proj = gdf_pts.to_crs("EPSG:32636")
        assert gdf_pts_proj.crs == best_src_master_crs

        pt_coords_utm36n = np.column_stack((gdf_pts_proj.geometry.x, gdf_pts_proj.geometry.y))
        valid_pixel_coords_utm36n = np.column_stack((xs_utm36n, ys_utm36n))

        tree = KDTree(valid_pixel_coords_utm36n)
        _, closest_indices = tree.query(pt_coords_utm36n)

        pixel_to_sample = {}
        pixel_best_dist = {}
        for i, idx in enumerate(closest_indices):
            pt_id = gdf_pts["Point_ID_clean"].iloc[i]
            aleket_val = gdf_pts["Aleket_cnt_clean"].iloc[i]
            pt_x = gdf_pts_proj.geometry.iloc[i].x
            pt_y = gdf_pts_proj.geometry.iloc[i].y

            row_anchor = py_wins[idx]
            col_anchor = px_wins[idx]

            for idx_neighbor in range(len(xs_utm36n)):
                r = py_wins[idx_neighbor]
                c = px_wins[idx_neighbor]
                if abs(r - row_anchor) <= 1 and abs(c - col_anchor) <= 1:
                    dx = xs_utm36n[idx_neighbor] - pt_x
                    dy = ys_utm36n[idx_neighbor] - pt_y
                    dist_to_pt = np.sqrt(dx**2 + dy**2)

                    if idx_neighbor not in pixel_to_sample or dist_to_pt < pixel_best_dist[idx_neighbor]:
                        pixel_to_sample[idx_neighbor] = (pt_id, aleket_val)
                        pixel_best_dist[idx_neighbor] = dist_to_pt

        records = []
        valid_image_seq = 1

        for d in selected_dates:
            date_str = d.strftime("%d/%m/%Y")
            days_before = (sample_date - d).days
            chip_path = date_to_chips[d][0]
            date_records = []

            try:
                with rasterio.open(chip_path) as src:
                    assert src.crs.to_epsg() == 32636

                    t_minx, t_miny, t_maxx, t_maxy = rasterio.transform.array_bounds(
                        master_win_height, master_win_width, master_win_transform
                    )

                    py_min_src, px_min_src = src.index(t_minx, t_maxy)
                    py_max_src, px_max_src = src.index(t_maxx, t_miny)

                    src_row_start = max(0, min(py_min_src, py_max_src) - 5)
                    src_row_end = min(src.height, max(py_min_src, py_max_src) + 5)
                    src_col_start = max(0, min(px_min_src, px_max_src) - 5)
                    src_col_end = min(src.width, max(px_min_src, px_max_src) + 5)

                    if src_row_end <= src_row_start or src_col_end <= src_col_start:
                        raise ValueError(f"Date chip does not overlap master window: {chip_path}")

                    win = Window(src_col_start, src_row_start, src_col_end - src_col_start, src_row_end - src_row_start)
                    win_transform = src.window_transform(win)
                    data_raw = src.read(window=win).astype(np.float32)

                    warped_data = np.zeros((src.count, master_win_height, master_win_width), dtype=np.float32)

                    rasterio.warp.reproject(
                        source=data_raw,
                        destination=warped_data,
                        src_transform=win_transform,
                        src_crs=src.crs,
                        dst_transform=master_win_transform,
                        dst_crs=master_win_crs,
                        resampling=rasterio.warp.Resampling.nearest
                    )

                    blue_band = warped_data[blue_idx]
                    green_band = warped_data[green_idx]
                    red_band = warped_data[red_idx]
                    red_edge_band = warped_data[red_edge_idx]
                    nir_band = warped_data[nir_idx]

                    for idx_in_valid in range(len(xs_utm36n)):
                        py_win = py_wins[idx_in_valid]
                        px_win = px_wins[idx_in_valid]
                        pixel_id = idx_in_valid + 1
                        pt_id, aleket_val = pixel_to_sample.get(idx_in_valid, (np.nan, np.nan))
                        lat_val = lats_wgs84[idx_in_valid]
                        lon_val = lons_wgs84[idx_in_valid]

                        if (py_win < 0 or px_win < 0 or
                            py_win >= master_win_height or px_win >= master_win_width or
                            np.isnan(nir_band[py_win, px_win]) or nir_band[py_win, px_win] <= 0):

                            record = {
                                "image": None, "Pixel_ID": pixel_id, "Point_ID": pt_id, "Aleket_cnt": aleket_val,
                                "lat": lat_val, "long": lon_val, "date": date_str, "Days_Before_Sample": days_before,
                                "blue": np.nan, "green": np.nan, "red": np.nan, "red_edge": np.nan, "nir": np.nan
                            }
                            date_records.append(record)
                            continue

                        val_blue = float(blue_band[py_win, px_win])
                        val_green = float(green_band[py_win, px_win])
                        val_red = float(red_band[py_win, px_win])
                        val_red_edge = float(red_edge_band[py_win, px_win])
                        val_nir = float(nir_band[py_win, px_win])

                        record = {
                            "image": None, "Pixel_ID": pixel_id, "Point_ID": pt_id, "Aleket_cnt": aleket_val,
                            "lat": lat_val, "long": lon_val, "date": date_str, "Days_Before_Sample": days_before,
                            "blue": val_blue, "green": val_green, "red": val_red, "red_edge": val_red_edge, "nir": val_nir
                        }
                        date_records.append(record)

            except Exception:
                pass

            if date_records and not all(np.isnan(r["nir"]) for r in date_records):
                for r in date_records:
                    r["image"] = valid_image_seq
                records.extend(date_records)
                valid_image_seq += 1

        if records:
            df_out = pd.DataFrame(records)
            df_out.to_csv(out_csv_path, index=False)
            return f"[SUCCESS] {csv_name} -> {short_name}_pixel_5bands.csv ({len(df_out)} rows, {valid_image_seq - 1} images)", skipped_count
        else:
            return f"[WARNING] {csv_name}: No records extracted", skipped_count

    except Exception as e:
        return f"[ERROR] {csv_name}: Exception raised: {str(e)}", 0


def run_pipeline() -> None:
    """Runs the 5-band pixel extraction pipeline in parallel for all historical and 2025 fields."""
    csv_files = [f for f in os.listdir(CLEAN_TABLES_DIR) if f.endswith(".csv")]

    print(f"Starting 5-band pixel-level dataset construction for {len(csv_files)} clean tables...")
    print(f"Historical 5-band folder: {OUT_HISTORICAL_5BANDS_DIR}")
    print(f"2025 5-band folder: {OUT_2025_5BANDS_DIR}\n")

    print("Pre-loading polygon layers...")
    layers = fiona.listlayers(POLYGON_GPKG_PATH)
    poly_geoms = {}
    for lyr in layers:
        try:
            gdf_poly = gpd.read_file(POLYGON_GPKG_PATH, layer=lyr)
            if not gdf_poly.empty:
                gdf_poly_32636 = gdf_poly.to_crs("EPSG:32636")
                poly_geoms[lyr] = gdf_poly_32636.geometry.iloc[0]
        except Exception:
            pass
    print(f"Loaded {len(poly_geoms)} polygon layers.\n")

    max_workers = min(os.cpu_count() or 1, 8)
    print(f"Using {max_workers} parallel workers...")

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for csv in csv_files:
            mapping_info = map_csv_to_field_info(csv)
            poly_geom = None
            if mapping_info:
                _, poly_layer_name, _ = mapping_info
                poly_geom = poly_geoms.get(poly_layer_name)

            futures.append(executor.submit(process_single_field, csv, poly_geom))

        future_to_csv = {futures[i]: csv_files[i] for i in range(len(csv_files))}

        for future in concurrent.futures.as_completed(future_to_csv):
            csv = future_to_csv[future]
            try:
                status, skipped_count = future.result()
                print(status)
                results.append((csv, status, skipped_count))
            except Exception as e:
                err_msg = f"[ERROR] {csv}: Process pool exception: {e}"
                print(err_msg)
                results.append((csv, err_msg, 0))

    print("\nPipeline execution complete.")
    success_count = sum(1 for _, r, _ in results if "[SUCCESS]" in r)
    skip_count = sum(1 for _, r, _ in results if "[SKIP]" in r)
    error_count = sum(1 for _, r, _ in results if "[ERROR]" in r)
    print(f"Summary: {success_count} fields successful, {skip_count} fields skipped, {error_count} errors.")


if __name__ == "__main__":
    run_pipeline()
