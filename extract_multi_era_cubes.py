"""
Script to extract and harmonize 3.0m multi-temporal raster cubes across all eras
(Historical 2010-2012 RapidEye warped from 5m to 3m, 2025 PlanetScope 3m, 2026 PlanetScope/Sentinel-2).
Maps ground-truth severity counts into a unified 3-tier target contract:
  Class 0: Healthy (0 shoots)
  Class 1: Low (1 shoot)
  Class 2: Severe (2+ shoots)
  Sentinel: -100 (Unannotated field volume)
"""

import os
import glob
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
import torch
import torch.nn.functional as F
import fiona

OUT_DIR = Path("datasets/spatiotemporal_cubes_multi_era")
OUT_DIR.mkdir(parents=True, exist_ok=True)
POLY_GPKG = Path("qgis/all_layers_with_polygons.gpkg")
CACHED_GPKG = Path("qgis/cached_field_polygons_32636.gpkg")
CLEAN_TABLES = Path("clean_tables")

# 1. First, harmonize and import 2025 cubes from 4 tiers to 3 tiers
print("--- [1/2] Harmonizing 2025 PlanetScope Cubes (4 Tiers -> 3 Tiers) ---")
cubes_2025 = sorted(Path("datasets/spatiotemporal_cubes_2025").glob("*_cube.npz"))
for c_path in cubes_2025:
    fid = c_path.stem.replace("_cube", "")
    out_file = OUT_DIR / f"{fid}_cube.npz"
    if out_file.exists():
        print(f"  [EXISTS] {fid} already present in multi-era dataset.")
        continue
    with np.load(c_path) as data:
        bands = data['bands'].astype(np.float32)       # (T, 5, H, W)
        dbs_array = data['dbs_array'].astype(np.float32) # (T,)
        y_mask = data['y_mask'].astype(np.int64)        # (H, W)
        dates = data['dates']
    
    # Map 4 tiers to 3 tiers: 0 -> 0, 1 -> 1, 2 or 3 -> 2
    y_mask_3tier = np.full_like(y_mask, -100)
    valid_idx = (y_mask != -100)
    y_mask_3tier[valid_idx] = np.minimum(y_mask[valid_idx], 2)
    
    np.savez_compressed(
        out_file,
        bands=bands,
        dbs_array=dbs_array,
        y_mask=y_mask_3tier,
        dates=dates,
        field_id=fid,
        era="2025"
    )
    c0 = (y_mask_3tier == 0).sum()
    c1 = (y_mask_3tier == 1).sum()
    c2 = (y_mask_3tier == 2).sum()
    print(f"  [SAVED] 2025 Field {fid:28s} | Shape: {bands.shape} | Labeled: {c0+c1+c2} (C0:{c0}, C1:{c1}, C2:{c2})")

# 2. Extract and resample Historical (2010-2012) fields from 5.0m to 3.0m
print("\n--- [2/2] Extracting & Resampling Historical Fields (5.0m RapidEye -> 3.0m UTM 36N) ---")
from build_5band_pixel_datasets import SAMPLE_DATES

gpkg_layers = set(fiona.listlayers(POLY_GPKG))
hist_chips = sorted(glob.glob("data/raw_chips/*_Analytic_SR_clip.tif"))

chip_catalog = []
for c in hist_chips:
    fname = os.path.basename(c)
    date_str = fname.split("_")[1]
    acq_date = pd.to_datetime(date_str, format="%Y-%m-%d")
    with rasterio.open(c) as src:
        chip_catalog.append((c, acq_date, src.bounds, src.crs))

for field_key, date_str in SAMPLE_DATES.items():
    clean_name = field_key.split(" — ")[-1].split(" - ")[-1].strip()
    out_file = OUT_DIR / f"{clean_name}_cube.npz"
    if out_file.exists():
        continue
    
    # Locate polygon layer
    poly_layer = None
    if clean_name in gpkg_layers:
        poly_layer = clean_name
    elif field_key in gpkg_layers:
        poly_layer = field_key
    else:
        candidates = [l for l in gpkg_layers if l.endswith(clean_name)]
        if candidates:
            poly_layer = candidates[0]
            
    if not poly_layer:
        continue
        
    try:
        with fiona.open(POLY_GPKG, layer=poly_layer) as src:
            if "Polygon" not in src.schema['geometry']:
                continue
        gdf_poly = gpd.read_file(POLY_GPKG, layer=poly_layer).to_crs("EPSG:32636")
        poly_geom = gdf_poly.geometry.iloc[0]
    except Exception:
        continue
        
    sample_date = pd.to_datetime(date_str, format="%d.%m.%y")
    start_date = sample_date - timedelta(days=56)
    p_box = poly_geom.bounds
    
    # Filter chips
    matched_chips = []
    for c_path, acq_d, b, crs in chip_catalog:
        if start_date <= acq_d <= sample_date:
            if not (b.right < p_box[0] or b.left > p_box[2] or b.top < p_box[1] or b.bottom > p_box[3]):
                matched_chips.append((acq_d, c_path))
                
    if not matched_chips:
        continue
        
    matched_chips = sorted(matched_chips, key=lambda x: x[0])
    # Enforce minimum 2-day separation to avoid duplicate same-day overpasses
    sel_chips = []
    for d, c in matched_chips:
        if not sel_chips or (d - sel_chips[-1][0]).days >= 2:
            sel_chips.append((d, c))
            
    if len(sel_chips) < 2:
        continue
        
    # Read reference crop to determine native 5m and warped 3m dimensions
    try:
        with rasterio.open(sel_chips[0][1]) as src:
            win_ref, ref_transform = mask(src, [poly_geom], crop=True, nodata=0)
    except Exception:
        continue
        
    C, H_5m, W_5m = win_ref.shape
    if H_5m < 5 or W_5m < 5:
        continue
        
    H_3m = int(round(H_5m * 5.0 / 3.0))
    W_3m = int(round(W_5m * 5.0 / 3.0))
    
    T = len(sel_chips)
    bands_3m = np.zeros((T, 5, H_3m, W_3m), dtype=np.float32)
    dbs_list = []
    dates_list = []
    
    for t_idx, (d, chip_path) in enumerate(sel_chips):
        dbs = (sample_date - d).days
        dbs_list.append(float(dbs))
        dates_list.append(d.strftime("%Y-%m-%d"))
        
        with rasterio.open(chip_path) as src:
            win_img, _ = mask(src, [poly_geom], crop=True, nodata=0)
            
        # Ensure dimensions match
        h_use, w_use = min(H_5m, win_img.shape[1]), min(W_5m, win_img.shape[2])
        canvas_5m = np.zeros((5, H_5m, W_5m), dtype=np.float32)
        canvas_5m[:, :h_use, :w_use] = win_img[:5, :h_use, :w_use]
        
        # Bilinear interpolation from 5.0m to 3.0m
        t_5m = torch.from_numpy(canvas_5m).unsqueeze(0)
        t_3m = F.interpolate(t_5m, size=(H_3m, W_3m), mode='bilinear', align_corners=False).squeeze(0)
        bands_3m[t_idx] = t_3m.numpy()
        
    # Build Ground Truth sparse mask for 3.0m grid
    # Find matching clean CSV or extracted point GPKG
    csv_candidates = list(CLEAN_TABLES.glob(f"*{clean_name}*.csv"))
    if not csv_candidates:
        continue
    df_clean = pd.read_csv(csv_candidates[0])
    if "Aleket_cnt" not in df_clean.columns:
        continue
        
    # Check if point GPKG exists
    pts_gpkg = Path("extracted_layers") / csv_candidates[0].name.replace(".csv", ".gpkg")
    if not pts_gpkg.exists():
        continue
    gdf_pts = gpd.read_file(pts_gpkg).to_crs("EPSG:32636")
    if len(gdf_pts) != len(df_clean):
        continue
        
    gdf_pts['Aleket_cnt'] = df_clean['Aleket_cnt'].values
    
    y_mask = np.full((H_3m, W_3m), -100, dtype=np.int64)
    # The affine transform for 3m resolution:
    # Top-left corner is ref_transform[2], ref_transform[5]
    x_origin = ref_transform[2]
    y_origin = ref_transform[5]
    
    for _, pt in gdf_pts.iterrows():
        cnt = pt['Aleket_cnt']
        if pd.isna(cnt):
            continue
        c_label = min(int(cnt), 2) # Map to {0, 1, 2}
        
        # Calculate pixel row and col on 3.0m grid
        col_idx = int(round((pt.geometry.x - x_origin) / 3.0))
        row_idx = int(round((y_origin - pt.geometry.y) / 3.0))
        
        # Fill 3x3 window around survey coordinate
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                rr, cc = row_idx + dr, col_idx + dc
                if 0 <= rr < H_3m and 0 <= cc < W_3m:
                    y_mask[rr, cc] = c_label
                    
    labeled_count = (y_mask != -100).sum()
    if labeled_count == 0:
        continue
        
    np.savez_compressed(
        out_file,
        bands=bands_3m,
        dbs_array=np.array(dbs_list, dtype=np.float32),
        y_mask=y_mask,
        dates=np.array(dates_list),
        field_id=clean_name,
        era="historical"
    )
    c0 = (y_mask == 0).sum()
    c1 = (y_mask == 1).sum()
    c2 = (y_mask == 2).sum()
    print(f"  [SAVED] Historical Field {clean_name:24s} | T={T:2d} | 3m Grid: ({H_3m}, {W_3m}) | Labeled: {labeled_count:5d} (C0:{c0:4d}, C1:{c1:4d}, C2:{c2:4d})")

print(f"\n[COMPLETE] Multi-era spatiotemporal cubes ready in: {OUT_DIR}")
