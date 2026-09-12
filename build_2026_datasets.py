import os
import sys
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import rasterio.mask
import rasterio.transform
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
import pyproj
from shapely.geometry import box
from datetime import datetime, timedelta
import warnings
from scipy.spatial import KDTree
from scipy.ndimage import uniform_filter

warnings.filterwarnings("ignore")
np.random.seed(42)

# Pre-allocate GLCM weights flat for fast GLCM Homogeneity calculation
i_idx, j_idx = np.ogrid[:256, :256]
GLCM_HOMO_WEIGHTS_FLAT: np.ndarray = (1.0 / (1.0 + (i_idx - j_idx) ** 2)).ravel()

# Output Directories
OUT_SAMPLE_2026_DIR = "field_temporal_datasets_long_2026"
OUT_PIXEL_2026_DIR = "pixel_temporal_datasets_long_2026"

CHIPS_DIR = os.path.join("data", "raw_chips_2026")
POLYGON_SHP = os.path.join(".", "drive-download-20260829T081833Z-1-001", "Tomato_polygon_2026.shp")

# 2026 Fields Configuration
FIELD_CONFIG_2026 = {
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

UDM_CLEAR_THRESHOLD = 80.0

def get_mask_path(chip_path: str) -> str:
    dirname, filename = os.path.split(chip_path)
    if "AnalyticMS_SR_clip.tif" in filename:
        return os.path.join(dirname, filename.replace("AnalyticMS_SR_clip.tif", "udm2_clip.tif"))
    elif "AnalyticMS_SR_8b_clip.tif" in filename:
        return os.path.join(dirname, filename.replace("AnalyticMS_SR_8b_clip.tif", "udm2_clip.tif"))
    else:
        return os.path.join(dirname, filename.replace(".tif", "_udm2.tif"))

def check_field_clear_percentage(mask_path: str, poly_geom_32636: any) -> float:
    if not os.path.exists(mask_path):
        return 100.0
    try:
        with rasterio.open(mask_path) as src:
            assert src.crs.to_epsg() == 32636, f"Expected mask EPSG:32636, got {src.crs}"
            out_image, _ = rasterio.mask.mask(src, [poly_geom_32636], crop=True, nodata=255)
            clear_band = out_image[0]
            valid_mask = (clear_band == 1) | (clear_band == 0)
            total_valid = valid_mask.sum()
            if total_valid == 0:
                return 0.0
            clear_pixels = (clear_band == 1).sum()
            return float(clear_pixels) / float(total_valid) * 100.0
    except Exception:
        return 100.0

def compute_local_glcm_features_lumped(W: np.ndarray, compute_asm: bool = False):
    h_A, h_B = W[:, :-1].ravel(), W[:, 1:].ravel()
    v_A, v_B = W[:-1, :].ravel(), W[1:, :].ravel()
    d1_A, d1_B = W[:-1, :-1].ravel(), W[1:, 1:].ravel()
    d2_A, d2_B = W[:-1, 1:].ravel(), W[1:, :-1].ravel()
    
    A = np.concatenate([h_A, v_A, d1_A, d2_A])
    B = np.concatenate([h_B, v_B, d1_B, d2_B])
    
    pairs = A.astype(np.int32) * 256 + B.astype(np.int32)
    sym_pairs = B.astype(np.int32) * 256 + A.astype(np.int32)
    all_pairs = np.concatenate([pairs, sym_pairs])
    
    counts = np.bincount(all_pairs, minlength=256*256)
    p = counts / len(all_pairs)
    
    homo_val = np.sum(p * GLCM_HOMO_WEIGHTS_FLAT)
    p_nz = p[p > 0]
    entropy_val = -np.sum(p_nz * np.log2(p_nz))
    asm_val = np.sum(p ** 2) if compute_asm else None
    
    return homo_val, entropy_val, asm_val

def build_2026_field_datasets(field_key: str):
    config = FIELD_CONFIG_2026[field_key]
    short_name = config["short_name"]
    
    print(f"\n================ Processing 2026 Field: {short_name} ================", flush=True)
    
    # 1. Load Ground-Truth Points & Polygons
    gdf_pts = gpd.read_file(config["pt_shp"])
    poly_gdf = gpd.read_file(POLYGON_SHP)
    
    sub_poly = poly_gdf[poly_gdf["id"] == config["poly_id"]]
    if sub_poly.empty:
        sub_poly = poly_gdf[poly_gdf["name"] == config["poly_name"]]
    poly_geom_32636 = sub_poly.to_crs("EPSG:32636").geometry.iloc[0]
    
    # Clean Aleket_cnt column & Point_IDs
    pt_ids = []
    aleket_vals = []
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
    
    # Assert Aleket_cnt range
    assert all(0 <= v <= 15 for v in aleket_vals), f"Invalid Aleket_cnt values in {short_name}"

    # 2. Resolve Temporal Window & Select Valid Chips
    sample_date = pd.to_datetime(config["sample_date"], format="%d.%m.%y")
    start_date = pd.to_datetime("2026-01-01") # Full 2026 seasonal window up to sample date
    
    poly_bbox = poly_geom_32636.bounds
    poly_box = box(*poly_bbox)
    
    valid_chips = []
    skipped_count = 0
    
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
            
    print(f"Found {len(valid_chips)} clear chips in temporal window ({skipped_count} skipped for clouds).", flush=True)
    
    if not valid_chips:
        print(f"[WARNING] No valid chips for {short_name}", flush=True)
        return

    # Apply 56-day observation window constraint (maximum 56 days span ending at latest scene)
    all_dates = sorted(list(set([c["date"] for c in valid_chips])))
    if not all_dates:
        print(f"[WARNING] No valid chips for {short_name}", flush=True)
        return
        
    latest_chip_date = max(all_dates)
    window_start_date = latest_chip_date - pd.Timedelta(days=56)
    valid_chips = [c for c in valid_chips if c["date"] >= window_start_date]
    print(f"Enforced 56-day window ({window_start_date.strftime('%Y-%m-%d')} to {latest_chip_date.strftime('%Y-%m-%d')}): {len(valid_chips)} chips retained.", flush=True)

    # Apply 4-day minimum temporal pruning
    unique_dates = sorted(list(set([c["date"] for c in valid_chips])))
    selected_dates = []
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

    # Pixel grid valid coordinates
    nir_master = out_image[7] if src_master.count == 8 else out_image[3]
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
    distances, closest_indices = tree.query(pt_coords_utm36n)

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
            r, c = py_wins[idx_neighbor], px_wins[idx_neighbor]
            if abs(r - row_anchor) <= 1 and abs(c - col_anchor) <= 1:
                dist_to_pt = np.sqrt((xs_utm36n[idx_neighbor] - pt_x)**2 + (ys_utm36n[idx_neighbor] - pt_y)**2)
                if idx_neighbor not in pixel_to_sample or dist_to_pt < pixel_best_dist[idx_neighbor]:
                    pixel_to_sample[idx_neighbor] = (pt_id, aleket_val)
                    pixel_best_dist[idx_neighbor] = dist_to_pt

    # ================= 4A. EXTRACTION FOR PIXEL-LEVEL DATASETS =================
    pixel_records = []
    valid_img_seq = 1

    for d in selected_dates:
        date_str = d.strftime("%d/%m/%Y")
        days_before = (sample_date - d).days
        chip_path = date_to_chips[d][0]
        date_records = []

        try:
            with rasterio.open(chip_path) as src:
                assert src.crs.to_epsg() == 32636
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
                    red_edge_band = None
                    nir_band = data_raw[3]

                denom_ndvi = nir_band + red_band
                ndvi_full = np.divide(nir_band - red_band, denom_ndvi, out=np.zeros_like(nir_band), where=denom_ndvi != 0)
                ndvi_full = np.nan_to_num(ndvi_full, nan=0.0)

                denom_gndvi = nir_band + green_band
                gndvi_full = np.divide(nir_band - green_band, denom_gndvi, out=np.zeros_like(nir_band), where=denom_gndvi != 0)
                gndvi_full = np.nan_to_num(gndvi_full, nan=0.0)

                gr_ratio_full = np.divide(green_band, red_band, out=np.zeros_like(green_band), where=red_band != 0)
                gr_ratio_full = np.nan_to_num(gr_ratio_full, nan=0.0)

                if red_edge_band is not None:
                    denom_ndre = nir_band + red_edge_band
                    ndre_full = np.divide(nir_band - red_edge_band, denom_ndre, out=np.zeros_like(nir_band), where=denom_ndre != 0)
                    ndre_full = np.nan_to_num(ndre_full, nan=0.0)
                    mean_ndre_band = uniform_filter(ndre_full, size=3, mode='reflect')
                else:
                    mean_ndre_band = np.full_like(nir_band, np.nan)

                nir_8bit_full = np.clip(nir_band / 10000.0 * 255, 0, 255).astype(np.uint8)

                mean_green_band = uniform_filter(green_band, size=3, mode='reflect')
                mean_ndvi_band = uniform_filter(ndvi_full, size=3, mode='reflect')
                var_ndvi = uniform_filter(ndvi_full**2, size=3, mode='reflect') - mean_ndvi_band**2
                std_ndvi_band = np.sqrt(np.maximum(0.0, var_ndvi))
                mean_gndvi_band = uniform_filter(gndvi_full, size=3, mode='reflect')
                mean_gr_ratio_band = uniform_filter(gr_ratio_full, size=3, mode='reflect')

                for idx_in_valid in range(len(xs_utm36n)):
                    py_win, px_win = py_wins[idx_in_valid], px_wins[idx_in_valid]
                    pixel_id = idx_in_valid + 1
                    pt_id, aleket_val = pixel_to_sample.get(idx_in_valid, (np.nan, np.nan))
                    lat_val, lon_val = lats_wgs84[idx_in_valid], lons_wgs84[idx_in_valid]

                    if (py_win < 7 or px_win < 7 or 
                        py_win >= master_win_height - 7 or px_win >= master_win_width - 7 or
                        np.isnan(nir_band[py_win, px_win]) or nir_band[py_win, px_win] <= 0):
                        
                        record = {
                            "image": None, "Pixel_ID": pixel_id, "Point_ID": pt_id, "Aleket_cnt": aleket_val,
                            "lat": lat_val, "long": lon_val, "date": date_str, "Days_Before_Sample": days_before,
                            "ndvi": np.nan, "ndvi_std": np.nan, "gndvi": np.nan, "green_red_ratio": np.nan,
                            "ndre": np.nan, "green": np.nan,
                            "entropy_5x5": np.nan, "entropy_15x15": np.nan,
                            "homogeneity_5x5": np.nan, "homogeneity_15x15": np.nan,
                            "asm_5x5": np.nan
                        }
                        date_records.append(record)
                        continue

                    mean_green = mean_green_band[py_win, px_win]
                    mean_ndvi = mean_ndvi_band[py_win, px_win]
                    std_ndvi = std_ndvi_band[py_win, px_win]
                    mean_gndvi = mean_gndvi_band[py_win, px_win]
                    mean_gr_ratio = mean_gr_ratio_band[py_win, px_win]
                    mean_ndre = mean_ndre_band[py_win, px_win]

                    nir_win_5x5 = nir_8bit_full[py_win - 2 : py_win + 3, px_win - 2 : px_win + 3]
                    nir_win_15x15 = nir_8bit_full[py_win - 7 : py_win + 8, px_win - 7 : px_win + 8]

                    if np.all(nir_win_5x5 == nir_win_5x5[0, 0]):
                        homo_5x5, entropy_5x5, asm_5x5 = 1.0, 0.0, 1.0
                    else:
                        homo_5x5, entropy_5x5, asm_5x5 = compute_local_glcm_features_lumped(nir_win_5x5, compute_asm=True)

                    if np.all(nir_win_15x15 == nir_win_15x15[0, 0]):
                        homo_15x15, entropy_15x15 = 1.0, 0.0
                    else:
                        homo_15x15, entropy_15x15, _ = compute_local_glcm_features_lumped(nir_win_15x15, compute_asm=False)

                    record = {
                        "image": None, "Pixel_ID": pixel_id, "Point_ID": pt_id, "Aleket_cnt": aleket_val,
                        "lat": lat_val, "long": lon_val, "date": date_str, "Days_Before_Sample": days_before,
                        "ndvi": mean_ndvi, "ndvi_std": std_ndvi, "gndvi": mean_gndvi, "green_red_ratio": mean_gr_ratio,
                        "ndre": mean_ndre, "green": mean_green,
                        "entropy_5x5": entropy_5x5, "entropy_15x15": entropy_15x15,
                        "homogeneity_5x5": homo_5x5, "homogeneity_15x15": homo_15x15,
                        "asm_5x5": asm_5x5
                    }
                    date_records.append(record)
        except Exception:
            pass

        if date_records and not all(np.isnan(r["ndvi"]) for r in date_records):
            for r in date_records:
                r["image"] = valid_img_seq
            pixel_records.extend(date_records)
            valid_img_seq += 1

    # Save Pixel Dataset
    os.makedirs(OUT_PIXEL_2026_DIR, exist_ok=True)
    df_pixel = pd.DataFrame(pixel_records)
    
    # Relative Spatial & Temporal Normalizations
    grouped_spatial = df_pixel.groupby('date')['ndvi']
    spatial_mean = grouped_spatial.transform('mean')
    spatial_std = grouped_spatial.transform('std')
    df_pixel['relative_spatial_ndvi'] = np.where(spatial_std > 0, (df_pixel['ndvi'] - spatial_mean) / spatial_std, 0.0)

    grouped_temporal = df_pixel.groupby('Pixel_ID')['ndvi']
    temporal_min = grouped_temporal.transform('min')
    temporal_max = grouped_temporal.transform('max')
    temporal_diff = temporal_max - temporal_min
    df_pixel['relative_temporal_ndvi'] = np.where(temporal_diff > 0, (df_pixel['ndvi'] - temporal_min) / temporal_diff, 1.0)

    pixel_out_path = os.path.join(OUT_PIXEL_2026_DIR, f"{short_name}_pixel_features.csv")
    df_pixel.to_csv(pixel_out_path, index=False)
    print(f"[SUCCESS] Saved Pixel Dataset: {pixel_out_path} ({len(df_pixel)} rows, {valid_img_seq - 1} images)", flush=True)

    # ================= 4B. EXTRACTION FOR SAMPLE-LEVEL DATASETS =================
    df_sample = df_pixel.dropna(subset=["Point_ID"]).copy()
    df_sample["Point_ID"] = df_sample["Point_ID"].astype(int)
    
    df_sample_grouped = df_sample.groupby(["image", "Point_ID", "date", "Days_Before_Sample"], as_index=False).agg({
        "Aleket_cnt": "first",
        "lat": "first",
        "long": "first",
        "ndvi": "mean",
        "ndvi_std": "mean",
        "gndvi": "mean",
        "green_red_ratio": "mean",
        "ndre": "mean",
        "green": "mean",
        "entropy_5x5": "mean",
        "entropy_15x15": "mean",
        "homogeneity_5x5": "mean",
        "homogeneity_15x15": "mean",
        "asm_5x5": "mean",
        "relative_spatial_ndvi": "mean",
        "relative_temporal_ndvi": "mean"
    })
    
    # Map standard 2025 column names
    df_sample_grouped["entropy"] = df_sample_grouped["entropy_5x5"]
    df_sample_grouped["homogeneity"] = df_sample_grouped["homogeneity_5x5"]
    df_sample_grouped["asm"] = df_sample_grouped["asm_5x5"]

    core_cols = [
        "image", "Point_ID", "Aleket_cnt", "lat", "long", "date", "Days_Before_Sample",
        "ndvi", "ndvi_std", "gndvi", "green_red_ratio", "ndre", "entropy", "green", "homogeneity", "asm",
        "entropy_5x5", "entropy_15x15", "homogeneity_5x5", "homogeneity_15x15", "asm_5x5",
        "relative_spatial_ndvi", "relative_temporal_ndvi"
    ]
    df_sample_grouped = df_sample_grouped[core_cols]
    df_sample_grouped = df_sample_grouped.sort_values(by=["image", "Point_ID"])
    
    os.makedirs(OUT_SAMPLE_2026_DIR, exist_ok=True)
    sample_out_path = os.path.join(OUT_SAMPLE_2026_DIR, f"{short_name}_long_features.csv")
    df_sample_grouped.to_csv(sample_out_path, index=False)
    print(f"[SUCCESS] Saved Sample Dataset: {sample_out_path} ({len(df_sample_grouped)} rows)", flush=True)

def main():
    print("=== STARTING 2026 DATASETS CONSTRUCTION (SAMPLE & PIXEL LEVEL) ===", flush=True)
    for field_key in FIELD_CONFIG_2026:
        build_2026_field_datasets(field_key)
    print("\n=== ALL 2026 DATASETS CREATED SUCCESSFULLY! ===", flush=True)

if __name__ == "__main__":
    main()
