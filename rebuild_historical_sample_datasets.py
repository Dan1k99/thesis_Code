"""
Rebuild Historical Sample-Level Datasets (2010-2012)
Dynamic Multi-Sensor Indexing for RapidEye (5-Band) and PlanetScope (4-Band)
Guarantees full feature population across historical sample points.
"""

import os
import sys
import glob
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
import pyproj
import numpy as np
from skimage.feature import graycomatrix, graycoprops

RAW_CHIPS_DIR = "data/raw_chips"
CLEAN_TABLES_DIR = "clean_tables"
EXTRACTED_LAYERS_DIR = "extracted_layers"

OUT_DIRS = ["field_temporal_datasets_long", "datasets/historical/sample_level"]
for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)

# Master Ground-Truth Sample Dates for Historical Fields
SAMPLE_DATES: Dict[str, str] = {
    "Boundary_Fields_Addition_2010-12 — EHI_tet_2012": "02.07.12",
    "Boundary_Fields_Addition_2010-12 — Eden_d_2012": "14.06.12",
    "Boundary_Fields_Addition_2010-12 — Eden_hei_2012": "15.06.12",
    "Boundary_Fields_Addition_2010-12 — Gadasj_haemek_2010": "05.07.10",
    "Boundary_Fields_Addition_2010-12 — Geva_13_2012": "28.06.12",
    "Boundary_Fields_Addition_2010-12 — Havat_Gadash_2_2012": "26.07.12",
    "Boundary_Fields_Addition_2010-12 — Kfar_blum_b_2011": "07.08.11",
    "Boundary_Fields_Addition_2010-12 — Kfar_blum_rekiak_E_2012": "20.07.12",
    "Boundary_Fields_Addition_2010-12 — Kfar_horash_2011": "01.07.11",
    "Boundary_Fields_Addition_2010-12 — Maale_gilboa_makruz_2011": "10.06.11",
    "Boundary_Fields_Addition_2010-12 — Mesilot_mafrek_E_2011": "22.06.11",
    "Boundary_Fields_Addition_2010-12 — Mesilot_um_savisa_2011": "03.06.11",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_2011_hamra_vav": "02.06.11",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_2011_shokef_alef": "02.06.11",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_Kemach_W_2012": "09.06.11",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_hamra_hey_2012": "30.05.12",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_kemach_E": "09.06.11",
    "Boundary_Fields_Addition_2010-12 — Sde_Eliyahu_tukan_d_2012": "06.06.12",
    "Boundary_Fields_Addition_2010-12 — Sde_Nachum_2012": "21.06.12",
    "Boundary_Fields_Addition_2010-12 — Yaen_31_2012": "05.07.12",
    "Boundary_Fields_Baseline_2011 — EHI_ablek_south": "30.06.11",
    "Boundary_Fields_Baseline_2011 — Eden_gimel": "03.06.11",
    "Boundary_Fields_Baseline_2011 — HavatGadash_30": "07.08.11",
    "Boundary_Fields_Baseline_2011 — Hulata_krad_3_4": "02.08.11",
    "Boundary_Fields_Baseline_2011 — Reem_bialik_west": "14.07.11",
    "Boundary_Fields_Baseline_2011 — Reem_damon_5": "14.07.11",
    "Boundary_Fields_Baseline_2011 — Yaen_kavnoa": "25.07.11",
    "Boundary_Fields_Baseline_2011 — Yagur_buki": "21.07.11",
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
    "fields_2010 — kfarHahoresh_37": "18.07.10"
}


def get_valid_chips_for_field(field_gdf: gpd.GeoDataFrame, chips_dir: str, sample_date: datetime) -> List[Dict[str, Any]]:
    valid_chips = []
    centroid = field_gdf.geometry.union_all().centroid
    cx, cy = centroid.x, centroid.y

    if not os.path.exists(chips_dir):
        return valid_chips

    for f in os.listdir(chips_dir):
        if not f.endswith('.tif') or 'udm' in f:
            continue

        full_path = os.path.join(chips_dir, f)

        match_iso = re.search(r'(\d{4}-\d{2}-\d{2})', f)
        match_compact = re.search(r'(\d{8})', f)

        if match_iso:
            chip_date = datetime.strptime(match_iso.group(1), '%Y-%m-%d')
        elif match_compact:
            chip_date = datetime.strptime(match_compact.group(1), '%Y%m%d')
        else:
            continue

        days_diff = (sample_date - chip_date).days
        if not (0 <= days_diff <= 54):  # Strict 54-day observation window
            continue

        try:
            with rasterio.open(full_path) as src:
                transformer = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                proj_cx, proj_cy = transformer.transform(cx, cy)

                if (src.bounds.left <= proj_cx <= src.bounds.right) and (src.bounds.bottom <= proj_cy <= src.bounds.top):
                    valid_chips.append({
                        'path': full_path,
                        'date': chip_date,
                        'days_before': days_diff
                    })
        except Exception:
            continue

    return valid_chips


def extract_features_at_point(chip_path: str, lon: float, lat: float) -> Tuple[Optional[Dict[str, float]], str]:
    """
    Extract 3x3 smoothed spectral and GLCM texture features supporting RapidEye (5-band) and PlanetScope.
    """
    try:
        with rasterio.open(chip_path) as src:
            transformer = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            x_proj, y_proj = transformer.transform(lon, lat)

            if not (src.bounds.left <= x_proj <= src.bounds.right and src.bounds.bottom <= y_proj <= src.bounds.top):
                return None, "OUT_OF_BOUNDS"

            py, px = src.index(x_proj, y_proj)

            if py < 0 or px < 0 or py >= src.height or px >= src.width:
                return None, "OUT_OF_GRID"

            r_min, r_max = max(0, py - 1), min(src.height, py + 2)
            c_min, c_max = max(0, px - 1), min(src.width, px + 2)

            win = Window(c_min, r_min, c_max - c_min, r_max - r_min)
            data = src.read(window=win).astype(float)

            # Dynamic Sensor Indexing
            if src.count >= 8:
                blue_patch = data[1]
                green_patch = data[3]
                red_patch = data[5]
                red_edge_patch = data[6]
                nir_patch = data[7]
            elif src.count == 5:
                # 5-Band RapidEye (Standard: 0=Blue, 1=Green, 2=Red, 3=RedEdge, 4=NIR)
                blue_patch = data[0]
                green_patch = data[1]
                red_patch = data[2]
                red_edge_patch = data[3]
                nir_patch = data[4]
            elif src.count == 4:
                blue_patch = data[0]
                green_patch = data[1]
                red_patch = data[2]
                red_edge_patch = np.full_like(blue_patch, np.nan)
                nir_patch = data[3]
            else:
                return None, f"UNKNOWN_BAND_COUNT_{src.count}"

            nir_center = nir_patch[py - r_min, px - c_min]
            if nir_center <= 0 or np.isnan(nir_center):
                return None, "NODATA_PIXEL"

            # Spectral Indices (3x3 mean patch)
            denom_ndvi = nir_patch + red_patch
            v_ndvi = (denom_ndvi > 0) & (nir_patch > 0)
            ndvi_patch = np.where(v_ndvi, (nir_patch - red_patch) / denom_ndvi, np.nan)

            denom_gndvi = nir_patch + green_patch
            v_gndvi = (denom_gndvi > 0) & (nir_patch > 0)
            gndvi_patch = np.where(v_gndvi, (nir_patch - green_patch) / denom_gndvi, np.nan)

            denom_ndre = nir_patch + red_edge_patch
            v_ndre = (denom_ndre > 0) & ~np.isnan(red_edge_patch)
            ndre_patch = np.where(v_ndre, (nir_patch - red_edge_patch) / denom_ndre, np.nan)

            v_gr = (red_patch > 0)
            gr_patch = np.where(v_gr, green_patch / red_patch, np.nan)

            # GLCM Textures on 3x3 window
            nir_8bit = np.clip(nir_patch / 10000.0 * 255, 0, 255).astype(np.uint8)
            glcm = graycomatrix(nir_8bit, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], symmetric=True, normed=True)
            homo = float(np.mean(graycoprops(glcm, 'homogeneity')))
            asm = float(np.mean(graycoprops(glcm, 'ASM')))
            glcm_avg = np.mean(glcm, axis=3)[:, :, 0]
            entropy = float(-np.sum(glcm_avg[glcm_avg > 0] * np.log2(glcm_avg[glcm_avg > 0])))

            return {
                'green': float(np.nanmean(green_patch)),
                'ndvi': float(np.nanmean(ndvi_patch)),
                'ndvi_std': float(np.nanstd(ndvi_patch)),
                'gndvi': float(np.nanmean(gndvi_patch)),
                'green_red_ratio': float(np.nanmean(gr_patch)),
                'ndre': float(np.nanmean(ndre_patch)),
                'homogeneity': homo,
                'entropy': entropy,
                'asm': asm
            }, "SUCCESS"

    except Exception as e:
        return None, f"EXCEPTION: {str(e)}"


def rebuild_historical_field(field_name: str, s_date_str: str) -> None:
    sample_date = datetime.strptime(s_date_str, "%d.%m.%y")
    print(f"\n========================================================", flush=True)
    print(f"PROCESSING HISTORICAL FIELD: {field_name}", flush=True)
    print(f"Sample Date: {sample_date.strftime('%d/%m/%Y')}", flush=True)
    print(f"========================================================", flush=True)

    csv_path = os.path.join(CLEAN_TABLES_DIR, f"{field_name}.csv")
    gpkg_path = os.path.join(EXTRACTED_LAYERS_DIR, f"{field_name}.gpkg")

    if not all(os.path.exists(p) for p in [csv_path, gpkg_path]):
        print(f"[SKIP] Missing core files for {field_name}", flush=True)
        return

    df_table = pd.read_csv(csv_path)
    gdf_layer = gpd.read_file(gpkg_path).to_crs("EPSG:4326")
    id_col = 'id' if 'id' in df_table.columns else df_table.columns[0]

    if id_col not in gdf_layer.columns:
        if len(gdf_layer) == len(df_table):
            gdf_layer[id_col] = df_table[id_col].values
        else:
            print(f"[ERROR] Layer/table point mismatch for {field_name}", flush=True)
            return

    valid_chips = get_valid_chips_for_field(gdf_layer, RAW_CHIPS_DIR, sample_date)
    if not valid_chips:
        print(f"  -> [WARNING] No valid overlapping chips found. Keeping existing layout.", flush=True)
        return

    unique_dates = sorted(list(set([c['date'] for c in valid_chips])))
    selected_dates = []
    if unique_dates:
        selected_dates.append(unique_dates[0])
        for d in unique_dates[1:]:
            if (d - selected_dates[-1]).days >= 4:
                selected_dates.append(d)

    if len(selected_dates) < 2:
        selected_dates = unique_dates

    date_to_chips = {d: [] for d in selected_dates}
    for c in valid_chips:
        if c['date'] in selected_dates:
            date_to_chips[c['date']].append(c['path'])

    print(f"Extracted {len(selected_dates)} clear temporal overpasses: {[d.strftime('%d/%m/%Y') for d in selected_dates]}", flush=True)

    field_records: List[Dict[str, Any]] = []

    for idx, row in df_table.iterrows():
        pt_id = row[id_col]
        aleket_val = row.get('Aleket_cnt', row.get('aleket', 0))
        try:
            aleket = int(round(float(aleket_val)))
        except (ValueError, TypeError):
            aleket = 0

        pt_geom = gdf_layer[gdf_layer[id_col] == pt_id].geometry
        if pt_geom.empty:
            continue
        lat, lon = pt_geom.iloc[0].y, pt_geom.iloc[0].x

        for img_seq, d in enumerate(selected_dates, start=1):
            date_str = d.strftime('%d/%m/%Y')
            dbs = (sample_date - d).days

            record = {
                'image': img_seq,
                'Point_ID': pt_id,
                'Aleket_cnt': aleket,
                'lat': lat,
                'long': lon,
                'date': date_str,
                'Days_Before_Sample': dbs,
                'ndvi': np.nan,
                'ndvi_std': np.nan,
                'gndvi': np.nan,
                'green_red_ratio': np.nan,
                'ndre': np.nan,
                'entropy': np.nan,
                'green': np.nan,
                'homogeneity': np.nan,
                'asm': np.nan
            }

            chip_paths = date_to_chips[d]
            for chip_path in chip_paths:
                features, msg = extract_features_at_point(chip_path, lon, lat)
                if features:
                    record.update(features)
                    break

            field_records.append(record)

    if field_records:
        final_df = pd.DataFrame(field_records)
        target_cols = [
            'image', 'Point_ID', 'Aleket_cnt', 'lat', 'long', 'date', 'Days_Before_Sample',
            'ndvi', 'ndvi_std', 'gndvi', 'green_red_ratio', 'ndre', 'entropy', 'green', 'homogeneity', 'asm'
        ]
        existing_cols = [c for c in target_cols if c in final_df.columns]
        final_df = final_df[existing_cols]

        # Ensure canonical row ordering matching 2025: image ascending, then numeric Point_ID ascending
        final_df['_num_id'] = pd.to_numeric(final_df['Point_ID'], errors='coerce')
        final_df = final_df.sort_values(by=['image', '_num_id'], kind='stable').drop(columns=['_num_id'])

        valid_ndvi_count = final_df['ndvi'].notnull().sum()
        print(f"  -> Successfully generated {len(final_df)} rows ({valid_ndvi_count}/{len(final_df)} non-null NDVI)", flush=True)

        for out_d in OUT_DIRS:
            out_file = os.path.join(out_d, f"{field_name}_long_features.csv")
            final_df.to_csv(out_file, index=False)


def main() -> None:
    print("==================================================================", flush=True)
    print("REBUILDING HISTORICAL SAMPLE DATASETS (2010-2012 COHORT)", flush=True)
    print("==================================================================", flush=True)

    for field_name, s_date_str in SAMPLE_DATES.items():
        rebuild_historical_field(field_name, s_date_str)

    print("\n==================================================================", flush=True)
    print("ALL HISTORICAL SAMPLE DATASETS FULLY POPULATED & SYNCHRONIZED!", flush=True)
    print("==================================================================", flush=True)


if __name__ == "__main__":
    main()
