import os
import sys
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Any

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import pandas as pd
import numpy as np
from scipy.stats import linregress
from scipy.spatial import cKDTree
import pyproj

eras = {
    'Historical (2010-2012)': 'datasets/historical/sample_level/*.csv',
    '2025 Fields': 'datasets/2025/sample_level/*.csv',
    '2026 Fields': 'datasets/2026/sample_level/*.csv'
}

all_dfs = []
for era_name, pattern in eras.items():
    files = glob.glob(pattern)
    for f in sorted(files):
        df_field = pd.read_csv(f)
        field_id = os.path.basename(f).replace('_long_features.csv', '')
        df_field['Field_ID'] = field_id
        df_field['Era'] = era_name
        all_dfs.append(df_field)

df_long = pd.concat(all_dfs, ignore_index=True)
df_long = df_long[df_long['Aleket_cnt'].isin([0, 1, 2, 3])].copy()
df_long['Aleket_cnt'] = df_long['Aleket_cnt'].astype(int)
df_long['Aleket_grouped'] = df_long['Aleket_cnt'].apply(lambda x: 2 if x >= 2 else x)

# 1. Filter >= 4 images
field_img_counts = df_long.groupby('Field_ID')['image'].nunique()
valid_fields = field_img_counts[field_img_counts >= 4].index.tolist()
df_long = df_long[df_long['Field_ID'].isin(valid_fields)].copy()

# 2. 20m Border Filter
df_long = df_long[df_long['distance_from_border'] > 20.0].copy()

# 3. P95 Normalization including entropy_norm
def apply_within_field_p95_normalization(df_input: pd.DataFrame) -> pd.DataFrame:
    df_out = df_input.copy()
    spectral_indices = ['ndvi', 'gndvi', 'ndre', 'green_red_ratio', 'entropy']
    
    for (field_id, date_val), group in df_out.groupby(['Field_ID', 'date']):
        group_idx = group.index
        for col in spectral_indices:
            vals = group[col].values
            valid_vals = vals[np.isfinite(vals)]
            
            if len(valid_vals) > 0:
                p95 = np.percentile(valid_vals, 95)
                if p95 > 1e-6:
                    df_out.loc[group_idx, f'{col}_norm'] = vals / p95
                else:
                    df_out.loc[group_idx, f'{col}_norm'] = vals
            else:
                df_out.loc[group_idx, f'{col}_norm'] = np.nan
                
    return df_out

df_long_norm = apply_within_field_p95_normalization(df_long)
print("P95 normalization complete including entropy_norm.")

# 4. Compute K_gndvi and K_ndre via Inverse-Distance Weighted 5 Nearest Neighbors in UTM 36N
transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True)

def compute_knn_spatial_features(df_input: pd.DataFrame, k_neighbors: int = 5) -> pd.DataFrame:
    df_out = df_input.copy()
    df_out['K_gndvi'] = np.nan
    df_out['K_ndre'] = np.nan
    
    for (field_id, date_val), group in df_out.groupby(['Field_ID', 'date']):
        group_idx = group.index.values
        n_pts = len(group)
        
        if n_pts <= 1:
            df_out.loc[group_idx, 'K_gndvi'] = group['gndvi_norm'].values
            df_out.loc[group_idx, 'K_ndre'] = group['ndre_norm'].values
            continue
            
        lons = group['long'].values
        lats = group['lat'].values
        xs, ys = transformer.transform(lons, lats)
        coords_utm = np.column_stack([xs, ys])
        
        tree = cKDTree(coords_utm)
        # Query k_neighbors + 1 (first is self)
        k_query = min(k_neighbors + 1, n_pts)
        dists, indices = tree.query(coords_utm, k=k_query)
        
        gndvi_vals = group['gndvi_norm'].values
        ndre_vals = group['ndre_norm'].values
        
        k_gndvi_arr = np.zeros(n_pts, dtype=float)
        k_ndre_arr = np.zeros(n_pts, dtype=float)
        
        for i in range(n_pts):
            # Neighbor indices excluding self (column 0 is self)
            nbr_indices = indices[i, 1:]
            nbr_dists = dists[i, 1:]
            
            # Avoid division by zero with epsilon
            weights = 1.0 / (nbr_dists + 1e-4)
            w_sum = np.sum(weights)
            
            if w_sum > 0:
                k_gndvi_arr[i] = np.sum(weights * gndvi_vals[nbr_indices]) / w_sum
                k_ndre_arr[i] = np.sum(weights * ndre_vals[nbr_indices]) / w_sum
            else:
                k_gndvi_arr[i] = gndvi_vals[i]
                k_ndre_arr[i] = ndre_vals[i]
                
        df_out.loc[group_idx, 'K_gndvi'] = k_gndvi_arr
        df_out.loc[group_idx, 'K_ndre'] = k_ndre_arr
        
    return df_out

df_long_norm = compute_knn_spatial_features(df_long_norm, k_neighbors=5)
print("Computed K_gndvi and K_ndre spatial KNN features.")
print(df_long_norm[['Field_ID', 'Point_ID', 'date', 'gndvi_norm', 'K_gndvi', 'ndre_norm', 'K_ndre', 'entropy_norm']].head(10))
