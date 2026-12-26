"""
Sentinel-2 L2A Extraction Pipeline for 2026 Tomato Fields (April-May 56-Day Window)
Strict 100% Schema & Format Parity with 2025 / Historical Datasets

Generates:
  1. Sample-Level:
     ['image', 'Point_ID', 'Aleket_cnt', 'lat', 'long', 'date', 'Days_Before_Sample',
      'ndvi', 'ndvi_std', 'gndvi', 'green_red_ratio', 'ndre', 'entropy', 'green',
      'homogeneity', 'asm'] (16 columns)
  2. Pixel-Level:
     ['image', 'Pixel_ID', 'Point_ID', 'Aleket_cnt', 'lat', 'long', 'date', 'Days_Before_Sample',
      'ndvi', 'ndvi_std', 'gndvi', 'green_red_ratio', 'ndre', 'green', 'entropy_5x5',
      'entropy_15x15', 'homogeneity_5x5', 'homogeneity_15x15', 'asm_5x5',
      'relative_spatial_ndvi', 'relative_temporal_ndvi'] (21 columns)
  3. 5-Band:
     ['image', 'Pixel_ID', 'Point_ID', 'Aleket_cnt', 'lat', 'long', 'date', 'Days_Before_Sample',
      'blue', 'green', 'red', 'red_edge', 'nir'] (13 columns)
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import planetary_computer
import pystac_client
import rasterio
import rasterio.mask
import pyproj
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import KDTree
from scipy.ndimage import uniform_filter
from skimage.feature import graycomatrix, graycoprops
from skimage.transform import resize

# Configuration
POLYGON_SHP = "drive-download-20260829T081833Z-1-001/Tomato_polygon_2026.shp"

FIELD_CONFIG_2026: Dict[str, Dict[str, Any]] = {
    "Eden_which": {
        "poly_id": 1,
        "poly_name": "Eden_which",
        "short_name": "Eden_280526",
        "pt_shp": "drive-download-20260829T081833Z-1-001/Eden_280526/Eden_280526.shp",
        "sample_date": "28.05.26"
    },
    "TZ_4_5": {
        "poly_id": 11,
        "poly_name": "TZ_4_5",
        "short_name": "TZ_4_5_310526",
        "pt_shp": "drive-download-20260829T081833Z-1-001/TZ_4_5_310526/TZ_4_5_310526.shp",
        "sample_date": "31.05.26"
    },
    "TZ_airport_N_270526": {
        "poly_id": 12,
        "poly_name": "TZ_airport_N_270526",
        "short_name": "TZ_airport_N_270526",
        "pt_shp": "drive-download-20260829T081833Z-1-001/TZ_airport_N_270526/TZ_airport_N_270526.shp",
        "sample_date": "27.05.26"
    },
    "TZ_airport_S_280526": {
        "poly_id": 13,
        "poly_name": "TZ_airport_S_280526",
        "short_name": "TZ_airport_S_280526",
        "pt_shp": "drive-download-20260829T081833Z-1-001/TZ_airport_S_280526/TZ_airport_S_280526.shp",
        "sample_date": "28.05.26"
    }
}

OUT_SAMPLE_DIRS = ["field_temporal_datasets_long_2026", "datasets/2026/sample_level"]
OUT_PIXEL_DIRS = ["pixel_temporal_datasets_long_2026", "datasets/2026/pixel_level"]
OUT_5BAND_DIRS = ["pixel_temporal_datasets_long_2026_5bands", "datasets/2026/5_band"]

for d_list in [OUT_SAMPLE_DIRS, OUT_PIXEL_DIRS, OUT_5BAND_DIRS]:
    for d in d_list:
        os.makedirs(d, exist_ok=True)


def compute_glcm_texture_layers(ndvi_grid: np.ndarray, patch_size: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute GLCM entropy, homogeneity, and ASM for a 2D NDVI grid using a rolling patch.
    """
    h, w = ndvi_grid.shape
    entropy_map = np.full((h, w), np.nan, dtype=np.float32)
    homogeneity_map = np.full((h, w), np.nan, dtype=np.float32)
    asm_map = np.full((h, w), np.nan, dtype=np.float32)

    valid_mask = ~np.isnan(ndvi_grid)
    if not np.any(valid_mask):
        return entropy_map, homogeneity_map, asm_map

    quantized = np.zeros((h, w), dtype=np.uint8)
    scaled = np.clip((ndvi_grid + 1.0) * 15.5, 0, 31)
    quantized[valid_mask] = scaled[valid_mask].astype(np.uint8)

    half_p = patch_size // 2
    for r in range(half_p, h - half_p):
        for c in range(half_p, w - half_p):
            if not valid_mask[r, c]:
                continue
            patch = quantized[r - half_p : r + half_p + 1, c - half_p : c + half_p + 1]
            if np.sum(valid_mask[r - half_p : r + half_p + 1, c - half_p : c + half_p + 1]) < (patch_size * patch_size // 2):
                continue
            
            glcm = graycomatrix(patch, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=32, symmetric=True, normed=True)
            
            p_nonzero = glcm[glcm > 0]
            entropy_val = -np.sum(p_nonzero * np.log2(p_nonzero))
            homo_val = graycoprops(glcm, 'homogeneity').mean()
            asm_val = graycoprops(glcm, 'ASM').mean()
            
            entropy_map[r, c] = float(entropy_val)
            homogeneity_map[r, c] = float(homo_val)
            asm_map[r, c] = float(asm_val)

    return entropy_map, homogeneity_map, asm_map


def process_sentinel2_field(field_key: str) -> None:
    config = FIELD_CONFIG_2026[field_key]
    short_name = config["short_name"]
    sample_dt = pd.to_datetime(config["sample_date"], format="%d.%m.%y")
    start_dt = sample_dt - pd.Timedelta(days=56)

    print(f"\n========================================================", flush=True)
    print(f"PROCESSING SENTINEL-2 (EXACT 2025 PARITY): {short_name}", flush=True)
    print(f"Sample Date: {sample_dt.strftime('%d/%m/%Y')} | Window: {start_dt.strftime('%d/%m/%Y')} to {sample_dt.strftime('%d/%m/%Y')}", flush=True)
    print(f"========================================================", flush=True)

    # 1. Load Ground Truth Points & Field Boundary
    gdf_pts = gpd.read_file(config["pt_shp"])
    poly_gdf = gpd.read_file(POLYGON_SHP)

    sub_poly = poly_gdf[poly_gdf["id"] == config["poly_id"]]
    if sub_poly.empty:
        sub_poly = poly_gdf[poly_gdf["name"] == config["poly_name"]]
    poly_geom_32636 = sub_poly.to_crs("EPSG:32636").geometry.iloc[0]
    poly_geom_4326 = sub_poly.to_crs("EPSG:4326").geometry.iloc[0]

    # Clean Ground Truth Labels & Point IDs
    pt_ids: List[Any] = []
    aleket_vals: List[int] = []
    for i in range(len(gdf_pts)):
        row = gdf_pts.iloc[i]
        aleket_val = row.get("aleket", row.get("Aleket_cnt", 0))
        try:
            aleket_clean = int(round(float(aleket_val)))
        except (ValueError, TypeError):
            aleket_clean = 0
        aleket_vals.append(aleket_clean)

        pt_id = row.get("_ID", row.get("id", row.get("ID", i + 1)))
        try:
            pt_id_clean = int(pt_id)
        except (ValueError, TypeError):
            pt_id_clean = i + 1
        pt_ids.append(pt_id_clean)

    gdf_pts["Aleket_cnt_clean"] = aleket_vals
    gdf_pts["Point_ID_clean"] = pt_ids

    # 2. Query Planetary Computer STAC for Sentinel-2 L2A
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        intersects=poly_geom_4326,
        datetime=f"{start_dt.strftime('%Y-%m-%d')}/{sample_dt.strftime('%Y-%m-%d')}",
        query={"eo:cloud_cover": {"lt": 20}}
    )

    items = list(search.items())
    if not items:
        print(f"[ERROR] No Sentinel-2 scenes found for {short_name}", flush=True)
        return

    # Select unique dates, lowest cloud cover
    date_to_item: Dict[str, Any] = {}
    for it in items:
        d_str = it.datetime.strftime("%Y-%m-%d")
        cc = it.properties.get("eo:cloud_cover", 100.0)
        if d_str not in date_to_item or cc < date_to_item[d_str].properties.get("eo:cloud_cover", 100.0):
            date_to_item[d_str] = it

    unique_dates = sorted(list(date_to_item.keys()))
    print(f"Unique clear overpass dates: {len(unique_dates)} ({unique_dates})", flush=True)

    # 3. Establish Master Grid Reference (10m Resolution)
    first_item = date_to_item[unique_dates[0]]
    b4_href = first_item.assets["B04"].href

    with rasterio.open(b4_href) as src_ref:
        master_mask, master_transform = rasterio.mask.mask(src_ref, [poly_geom_32636], crop=True, nodata=0, all_touched=True)
        grid_h, grid_w = master_mask[0].shape
        master_crs = src_ref.crs

    # Valid pixel coordinates & WGS84 lat/long
    cols, rows = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
    xs_utm36n, ys_utm36n = rasterio.transform.xy(master_transform, rows.flatten(), cols.flatten(), offset='center')
    xs_utm36n = np.array(xs_utm36n)
    ys_utm36n = np.array(ys_utm36n)

    transformer_to_wgs84 = pyproj.Transformer.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    lons_wgs84, lats_wgs84 = transformer_to_wgs84.transform(xs_utm36n, ys_utm36n)

    # Mask of pixels inside field polygon
    inside_field_mask = (master_mask[0] > 0).flatten()
    valid_pixel_indices = np.where(inside_field_mask)[0]
    total_valid_pixels = len(valid_pixel_indices)

    # Match Ground-Truth Points to Pixels via KDTree
    gdf_pts_proj = gdf_pts.to_crs("EPSG:32636")
    pt_coords_utm36n = np.column_stack((gdf_pts_proj.geometry.x, gdf_pts_proj.geometry.y))
    pixel_coords_utm36n = np.column_stack((xs_utm36n[valid_pixel_indices], ys_utm36n[valid_pixel_indices]))

    tree = KDTree(pixel_coords_utm36n)
    _, closest_pixel_rel_indices = tree.query(pt_coords_utm36n)

    # Map pixel index -> (Point_ID, Aleket_cnt)
    pixel_to_sample: Dict[int, Tuple[Any, float]] = {}
    for i, rel_idx in enumerate(closest_pixel_rel_indices):
        orig_idx = valid_pixel_indices[rel_idx]
        pt_id = gdf_pts["Point_ID_clean"].iloc[i]
        aleket_val = float(gdf_pts["Aleket_cnt_clean"].iloc[i])
        pixel_to_sample[orig_idx] = (pt_id, aleket_val)

    # Pre-calculate row/col for sample points for 3x3 window extraction
    pt_rows = []
    pt_cols = []
    for geom in gdf_pts_proj.geometry:
        r, c = rasterio.transform.rowcol(master_transform, geom.x, geom.y)
        pt_rows.append(r)
        pt_cols.append(c)

    # 4. Extract Time Series
    sample_records: List[Dict[str, Any]] = []
    pixel_records: List[Dict[str, Any]] = []
    band5_records: List[Dict[str, Any]] = []

    for img_idx, d_str in enumerate(unique_dates, 1):
        item = date_to_item[d_str]
        acq_dt = pd.to_datetime(d_str)
        dbs = (sample_dt - acq_dt).days
        formatted_date = acq_dt.strftime("%d/%m/%Y")
        print(f"  --> Pass {img_idx}/{len(unique_dates)}: {formatted_date} (DBS: {dbs} days)", flush=True)

        b2_url = item.assets["B02"].href  # Blue
        b3_url = item.assets["B03"].href  # Green
        b4_url = item.assets["B04"].href  # Red
        b5_url = item.assets["B05"].href  # Red Edge
        b8_url = item.assets["B08"].href  # NIR
        scl_url = item.assets["SCL"].href # SCL

        try:
            with rasterio.open(b2_url) as src_b2, \
                 rasterio.open(b3_url) as src_b3, \
                 rasterio.open(b4_url) as src_b4, \
                 rasterio.open(b8_url) as src_b8:

                b2_crop, _ = rasterio.mask.mask(src_b2, [poly_geom_32636], crop=True, nodata=0, all_touched=True)
                b3_crop, _ = rasterio.mask.mask(src_b3, [poly_geom_32636], crop=True, nodata=0, all_touched=True)
                b4_crop, _ = rasterio.mask.mask(src_b4, [poly_geom_32636], crop=True, nodata=0, all_touched=True)
                b8_crop, _ = rasterio.mask.mask(src_b8, [poly_geom_32636], crop=True, nodata=0, all_touched=True)

            with rasterio.open(b5_url) as src_b5:
                b5_crop, _ = rasterio.mask.mask(src_b5, [poly_geom_32636], crop=True, nodata=0, all_touched=True)

            with rasterio.open(scl_url) as src_scl:
                scl_crop, _ = rasterio.mask.mask(src_scl, [poly_geom_32636], crop=True, nodata=0, all_touched=True)

            b2 = resize(b2_crop[0].astype(np.float32), (grid_h, grid_w), order=1, preserve_range=True)
            b3 = resize(b3_crop[0].astype(np.float32), (grid_h, grid_w), order=1, preserve_range=True)
            b4 = resize(b4_crop[0].astype(np.float32), (grid_h, grid_w), order=1, preserve_range=True)
            b8 = resize(b8_crop[0].astype(np.float32), (grid_h, grid_w), order=1, preserve_range=True)
            b5 = resize(b5_crop[0].astype(np.float32), (grid_h, grid_w), order=1, preserve_range=True)
            scl = resize(scl_crop[0].astype(np.float32), (grid_h, grid_w), order=0, preserve_range=True).astype(int)

            cloud_mask = np.isin(scl, [3, 8, 9, 10])
            valid_pixels = (b8 > 0) & (b4 > 0) & ~cloud_mask

            # Vegetation Indices
            ndvi = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
            gndvi = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
            ndre = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
            green_red_ratio = np.full((grid_h, grid_w), np.nan, dtype=np.float32)

            denom_ndvi = b8 + b4
            v_ndvi = valid_pixels & (denom_ndvi > 0)
            ndvi[v_ndvi] = (b8[v_ndvi] - b4[v_ndvi]) / denom_ndvi[v_ndvi]

            denom_gndvi = b8 + b3
            v_gndvi = valid_pixels & (denom_gndvi > 0)
            gndvi[v_gndvi] = (b8[v_gndvi] - b3[v_gndvi]) / denom_gndvi[v_gndvi]

            denom_ndre = b8 + b5
            v_ndre = valid_pixels & (denom_ndre > 0)
            ndre[v_ndre] = (b8[v_ndre] - b5[v_ndre]) / denom_ndre[v_ndre]

            v_gr = valid_pixels & (b4 > 0)
            green_red_ratio[v_gr] = b3[v_gr] / b4[v_gr]

            # NaN-aware local 3x3 standard deviation of NDVI: sqrt(E[X^2] - E[X]^2)
            valid_ndvi_mask = (~np.isnan(ndvi)).astype(np.float64)
            ndvi_zero = np.nan_to_num(ndvi, nan=0.0).astype(np.float64)
            count_3x3 = uniform_filter(valid_ndvi_mask, size=3, mode="constant", cval=0.0) * 9.0
            sum_3x3 = uniform_filter(ndvi_zero, size=3, mode="constant", cval=0.0) * 9.0
            sum_sq_3x3 = uniform_filter(ndvi_zero ** 2, size=3, mode="constant", cval=0.0) * 9.0
            ndvi_std = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
            valid_std = (count_3x3 > 0.5) & (~np.isnan(ndvi))
            mean_3x3 = sum_3x3[valid_std] / count_3x3[valid_std]
            var_3x3 = (sum_sq_3x3[valid_std] / count_3x3[valid_std]) - (mean_3x3 ** 2)
            ndvi_std[valid_std] = np.sqrt(np.maximum(0.0, var_3x3)).astype(np.float32)

            # GLCM Textures
            entropy_5x5, homo_5x5, asm_5x5 = compute_glcm_texture_layers(ndvi, patch_size=5)
            entropy_15x15, homo_15x15, _ = compute_glcm_texture_layers(ndvi, patch_size=15)

            field_mean = np.nanmean(ndvi)
            field_std = np.nanstd(ndvi)
            rel_spatial_ndvi = (ndvi - field_mean) / (field_std if field_std > 0 else 1.0)

            # 1. Populate Pixel-Level Records (Exact 2025 Schema: 21 columns)
            for idx_p, orig_idx in enumerate(valid_pixel_indices, 1):
                r = orig_idx // grid_w
                c = orig_idx % grid_w
                pt_id, aleket_val = pixel_to_sample.get(orig_idx, (np.nan, np.nan))
                lat_val = float(lats_wgs84[orig_idx])
                lon_val = float(lons_wgs84[orig_idx])

                pixel_records.append({
                    "image": img_idx,
                    "Pixel_ID": idx_p,
                    "Point_ID": pt_id,
                    "Aleket_cnt": aleket_val,
                    "lat": lat_val,
                    "long": lon_val,
                    "date": formatted_date,
                    "Days_Before_Sample": dbs,
                    "ndvi": float(ndvi[r, c]),
                    "ndvi_std": float(ndvi_std[r, c]),
                    "gndvi": float(gndvi[r, c]),
                    "green_red_ratio": float(green_red_ratio[r, c]),
                    "ndre": float(ndre[r, c]),
                    "green": float(b3[r, c]),
                    "entropy_5x5": float(entropy_5x5[r, c]),
                    "entropy_15x15": float(entropy_15x15[r, c]),
                    "homogeneity_5x5": float(homo_5x5[r, c]),
                    "homogeneity_15x15": float(homo_15x15[r, c]),
                    "asm_5x5": float(asm_5x5[r, c]),
                    "relative_spatial_ndvi": float(rel_spatial_ndvi[r, c]),
                    "relative_temporal_ndvi": 0.0 # Computed in post-pass
                })

                # 2. Populate 5-Band Records (Exact 2025 Schema: 13 columns)
                band5_records.append({
                    "image": img_idx,
                    "Pixel_ID": idx_p,
                    "Point_ID": pt_id,
                    "Aleket_cnt": aleket_val,
                    "lat": lat_val,
                    "long": lon_val,
                    "date": formatted_date,
                    "Days_Before_Sample": dbs,
                    "blue": float(b2[r, c]),
                    "green": float(b3[r, c]),
                    "red": float(b4[r, c]),
                    "red_edge": float(b5[r, c]),
                    "nir": float(b8[r, c])
                })

            # 3. Populate Sample-Level Records (Exact 2025 Schema: 16 columns)
            for pt_i, row_pt in gdf_pts.iterrows():
                r = pt_rows[pt_i]
                c = pt_cols[pt_i]
                pt_id = row_pt["Point_ID_clean"]
                aleket = row_pt["Aleket_cnt_clean"]
                pt_wgs = gdf_pts.to_crs("EPSG:4326").geometry.iloc[pt_i]

                if not (0 <= r < grid_h and 0 <= c < grid_w):
                    sample_records.append({
                        "image": img_idx, "Point_ID": pt_id, "Aleket_cnt": aleket,
                        "lat": pt_wgs.y, "long": pt_wgs.x, "date": formatted_date,
                        "Days_Before_Sample": dbs, "ndvi": np.nan, "ndvi_std": np.nan,
                        "gndvi": np.nan, "green_red_ratio": np.nan, "ndre": np.nan,
                        "entropy": np.nan, "green": np.nan, "homogeneity": np.nan, "asm": np.nan
                    })
                    continue

                r_min, r_max = max(0, r - 1), min(grid_h, r + 2)
                c_min, c_max = max(0, c - 1), min(grid_w, c + 2)

                patch_ndvi = ndvi[r_min:r_max, c_min:c_max]
                patch_gndvi = gndvi[r_min:r_max, c_min:c_max]
                patch_ndre = ndre[r_min:r_max, c_min:c_max]
                patch_gr = green_red_ratio[r_min:r_max, c_min:c_max]
                patch_green = b3[r_min:r_max, c_min:c_max]
                patch_ent = entropy_5x5[r_min:r_max, c_min:c_max]
                patch_homo = homo_5x5[r_min:r_max, c_min:c_max]
                patch_asm = asm_5x5[r_min:r_max, c_min:c_max]

                sample_records.append({
                    "image": img_idx,
                    "Point_ID": pt_id,
                    "Aleket_cnt": aleket,
                    "lat": pt_wgs.y,
                    "long": pt_wgs.x,
                    "date": formatted_date,
                    "Days_Before_Sample": dbs,
                    "ndvi": float(np.nanmean(patch_ndvi)),
                    "ndvi_std": float(np.nanstd(patch_ndvi)),
                    "gndvi": float(np.nanmean(patch_gndvi)),
                    "green_red_ratio": float(np.nanmean(patch_gr)),
                    "ndre": float(np.nanmean(patch_ndre)),
                    "entropy": float(np.nanmean(patch_ent)),
                    "green": float(np.nanmean(patch_green)),
                    "homogeneity": float(np.nanmean(patch_homo)),
                    "asm": float(np.nanmean(patch_asm))
                })

        except Exception as e:
            print(f"[ERROR] Failed pass {d_str}: {e}", flush=True)

    df_sample = pd.DataFrame(sample_records)
    df_pixel = pd.DataFrame(pixel_records)
    df_5band = pd.DataFrame(band5_records)

    # Compute relative temporal NDVI for pixel level (per-pixel temporal Min-Max over [0, 1],
    # matching build_pixel_datasets.py, build_2026_datasets.py, and build_multiseason_datasets.py)
    if not df_pixel.empty:
        grouped_temporal = df_pixel.groupby("Pixel_ID")["ndvi"]
        temporal_min = grouped_temporal.transform("min")
        temporal_max = grouped_temporal.transform("max")
        temporal_diff = temporal_max - temporal_min
        df_pixel["relative_temporal_ndvi"] = np.where(
            temporal_diff > 0,
            (df_pixel["ndvi"] - temporal_min) / temporal_diff,
            np.where(temporal_diff == 0, 1.0, np.nan),
        )

    # Enforce Exact Column Orders
    sample_cols = ['image', 'Point_ID', 'Aleket_cnt', 'lat', 'long', 'date', 'Days_Before_Sample', 'ndvi', 'ndvi_std', 'gndvi', 'green_red_ratio', 'ndre', 'entropy', 'green', 'homogeneity', 'asm']
    pixel_cols = ['image', 'Pixel_ID', 'Point_ID', 'Aleket_cnt', 'lat', 'long', 'date', 'Days_Before_Sample', 'ndvi', 'ndvi_std', 'gndvi', 'green_red_ratio', 'ndre', 'green', 'entropy_5x5', 'entropy_15x15', 'homogeneity_5x5', 'homogeneity_15x15', 'asm_5x5', 'relative_spatial_ndvi', 'relative_temporal_ndvi']
    band5_cols = ['image', 'Pixel_ID', 'Point_ID', 'Aleket_cnt', 'lat', 'long', 'date', 'Days_Before_Sample', 'blue', 'green', 'red', 'red_edge', 'nir']

    df_sample = df_sample[sample_cols]
    df_pixel = df_pixel[pixel_cols]
    df_5band = df_5band[band5_cols]

    # Save to disk across all output locations
    for s_dir in OUT_SAMPLE_DIRS:
        df_sample.to_csv(os.path.join(s_dir, f"{short_name}_long_features.csv"), index=False)
    for p_dir in OUT_PIXEL_DIRS:
        df_pixel.to_csv(os.path.join(p_dir, f"{short_name}_pixel_features.csv"), index=False)
    for b_dir in OUT_5BAND_DIRS:
        df_5band.to_csv(os.path.join(b_dir, f"{short_name}_pixel_5bands.csv"), index=False)

    print(f"\n[SUCCESS] Field {short_name} Saved with Exact 2025 Parity:", flush=True)
    print(f"  -> Sample CSV ({len(df_sample.columns)} cols): {len(df_sample)} rows, {df_sample['image'].nunique()} images", flush=True)
    print(f"  -> Pixel CSV  ({len(df_pixel.columns)} cols): {len(df_pixel)} rows, {df_pixel['image'].nunique()} images", flush=True)
    print(f"  -> 5-Band CSV ({len(df_5band.columns)} cols): {len(df_5band)} rows, {df_5band['image'].nunique()} images", flush=True)


def main() -> None:
    print("==================================================================", flush=True)
    print("STARTING SENTINEL-2 EXTRACTION WITH EXACT 2025/HISTORICAL PARITY", flush=True)
    print("==================================================================", flush=True)

    for field_key in FIELD_CONFIG_2026.keys():
        process_sentinel2_field(field_key)

    print("\n==================================================================", flush=True)
    print("ALL 2026 SENTINEL-2 DATASETS EXTRACTED WITH EXACT PARITY!", flush=True)
    print("==================================================================", flush=True)


if __name__ == "__main__":
    main()
