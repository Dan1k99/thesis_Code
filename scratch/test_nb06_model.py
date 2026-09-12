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
import xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report, confusion_matrix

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

# 4. KNN Spatial Features (K_gndvi, K_ndre) in UTM 36N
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
        k_query = min(k_neighbors + 1, n_pts)
        dists, indices = tree.query(coords_utm, k=k_query)
        
        gndvi_vals = group['gndvi_norm'].values
        ndre_vals = group['ndre_norm'].values
        
        k_gndvi_arr = np.zeros(n_pts, dtype=float)
        k_ndre_arr = np.zeros(n_pts, dtype=float)
        
        for i in range(n_pts):
            nbr_indices = indices[i, 1:]
            nbr_dists = dists[i, 1:]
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

# 5. Extract 31-Feature Set
def extract_dense_features(point_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    pt_sorted = point_df.sort_values(by='Days_Before_Sample', ascending=False)
    
    raw_dbs = pt_sorted['Days_Before_Sample'].values.astype(float)
    raw_t_forward = -1.0 * raw_dbs
    
    stats_dict = {}
    
    for col in feature_cols:
        raw_vals = pt_sorted[col].values.astype(float)
        valid_mask = np.isfinite(raw_vals) & np.isfinite(raw_t_forward)
        n_valid = np.sum(valid_mask)
        
        stats_dict[col] = float(raw_vals[valid_mask][-1]) if n_valid > 0 else np.nan
        
        if n_valid >= 2:
            t_valid = raw_t_forward[valid_mask]
            v_valid = raw_vals[valid_mask]
            slope, _, _, _, _ = linregress(t_valid, v_valid)
            stats_dict[f'{col}_slope'] = float(slope)
            stats_dict[f'{col}_delta'] = float(v_valid[-1] - v_valid[0])
        elif n_valid == 1:
            stats_dict[f'{col}_slope'] = 0.0
            stats_dict[f'{col}_delta'] = 0.0
        else:
            stats_dict[f'{col}_slope'] = np.nan
            stats_dict[f'{col}_delta'] = np.nan
            
    return stats_dict

BASE_FEATURES_06 = [
    'ndvi_norm', 'gndvi_norm', 'ndre_norm', 'green_red_ratio_norm',
    'ndvi_std', 'entropy_norm', 'homogeneity', 'asm',
    'K_gndvi', 'K_ndre'
]

print("Extracting 31 features (10 Base + 10 Slopes + 10 Deltas + 1 Border Distance)...")
wide_records_06 = []

for (field_id, pt_id), pt_group in df_long_norm.groupby(['Field_ID', 'Point_ID']):
    era = pt_group['Era'].iloc[0]
    lat = pt_group['lat'].iloc[0]
    lon = pt_group['long'].iloc[0]
    dist_border = pt_group['distance_from_border'].iloc[0]
    aleket_cnt = pt_group['Aleket_cnt'].iloc[0]
    aleket_grp = pt_group['Aleket_grouped'].iloc[0]
    
    row_data = {
        'Sample_ID': f"{field_id}_{pt_id}",
        'Field_ID': field_id,
        'Point_ID': pt_id,
        'Era': era,
        'lat': lat,
        'long': lon,
        'distance_from_border': float(dist_border),
        'Aleket_cnt': aleket_cnt,
        'Aleket_grouped': aleket_grp
    }
    
    feat_stats = extract_dense_features(pt_group, BASE_FEATURES_06)
    row_data.update(feat_stats)
    wide_records_06.append(row_data)

df_wide_06 = pd.DataFrame(wide_records_06)
print(f"Matrix Assembly: {df_wide_06.shape[0]:,} points x {df_wide_06.shape[1]} columns.")

TRAJ_FEATURE_NAMES_06 = [
    c for c in df_wide_06.columns 
    if any(c.endswith(sfx) for sfx in ['_norm', '_std', '_homogeneity', '_asm', 'K_gndvi', 'K_ndre', '_slope', '_delta'])
] + ['distance_from_border']

TRAJ_FEATURE_NAMES_06 = sorted(list(set(TRAJ_FEATURE_NAMES_06)))
print(f"Feature Space ({len(TRAJ_FEATURE_NAMES_06)} features): {TRAJ_FEATURE_NAMES_06}")

# 6. 24-Fold LOFO Cross-Validation
logo = LeaveOneGroupOut()
groups = df_wide_06['Field_ID'].values
X = df_wide_06[TRAJ_FEATURE_NAMES_06].values
y_4c = df_wide_06['Aleket_cnt'].values
y_3c = df_wide_06['Aleket_grouped'].values

oof_probs_4c = np.zeros((len(df_wide_06), 4))
oof_preds_4c = np.zeros(len(df_wide_06), dtype=int)

oof_probs_3c = np.zeros((len(df_wide_06), 3))
oof_preds_3c = np.zeros(len(df_wide_06), dtype=int)

lofo_train_losses = []
lofo_test_losses = []
lofo_train_accs = []
lofo_test_accs = []

print(f"Running 24-Fold Spatial LOFO across {len(np.unique(groups))} fields...")

for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y_4c, groups=groups), start=1):
    X_train, y_train_4c = X[train_idx], y_4c[train_idx]
    X_test, y_test_4c = X[test_idx], y_4c[test_idx]
    
    y_train_3c = y_3c[train_idx]
    y_test_3c = y_3c[test_idx]
    
    clf_4c = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=4,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=5,
        random_state=42,
        eval_metric='mlogloss',
        n_jobs=-1
    )
    clf_4c.fit(X_train, y_train_4c)
    probs_4c = clf_4c.predict_proba(X_test)
    oof_probs_4c[test_idx] = probs_4c
    oof_preds_4c[test_idx] = np.argmax(probs_4c, axis=1)
    
    clf_3c = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=5,
        random_state=42,
        eval_metric=['mlogloss', 'merror'],
        n_jobs=-1
    )
    clf_3c.fit(
        X_train, y_train_3c,
        eval_set=[(X_train, y_train_3c), (X_test, y_test_3c)],
        verbose=False
    )
    probs_3c = clf_3c.predict_proba(X_test)
    oof_probs_3c[test_idx] = probs_3c
    oof_preds_3c[test_idx] = np.argmax(probs_3c, axis=1)
    
    evals = clf_3c.evals_result()
    lofo_train_losses.append(evals['validation_0']['mlogloss'])
    lofo_test_losses.append(evals['validation_1']['mlogloss'])
    lofo_train_accs.append([1.0 - err for err in evals['validation_0']['merror']])
    lofo_test_accs.append([1.0 - err for err in evals['validation_1']['merror']])

mean_train_loss = np.mean(lofo_train_losses, axis=0)
mean_test_loss = np.mean(lofo_test_losses, axis=0)
mean_train_acc = np.mean(lofo_train_accs, axis=0) * 100
mean_test_acc = np.mean(lofo_test_accs, axis=0) * 100

acc_4c = accuracy_score(y_4c, oof_preds_4c)
f1_macro_4c = f1_score(y_4c, oof_preds_4c, average='macro')
qwk_4c = cohen_kappa_score(y_4c, oof_preds_4c, weights='quadratic')

acc_3c = accuracy_score(y_3c, oof_preds_3c)
f1_macro_3c = f1_score(y_3c, oof_preds_3c, average='macro')
qwk_3c = cohen_kappa_score(y_3c, oof_preds_3c, weights='quadratic')

print("=" * 80)
print("NOTEBOOK 06 (KNN SPATIAL K_gndvi, K_ndre + entropy_norm) METRICS:")
print("=" * 80)
print(f"4-Class Model : Acc = {acc_4c*100:5.2f}% | Macro F1 = {f1_macro_4c:.4f} | QWK = {qwk_4c:.4f}")
print(f"3-Class Model : Acc = {acc_3c*100:5.2f}% | Macro F1 = {f1_macro_3c:.4f} | QWK = {qwk_3c:.4f}")
print(f"Min OOF Loss  : {min(mean_test_loss):.4f} at Round {list(mean_test_loss).index(min(mean_test_loss)) + 1}")
print(f"Final OOF Loss: {mean_test_loss[-1]:.4f} at Round 100")
print(f"Peak OOF Acc  : {max(mean_test_acc):.2f}% at Round {list(mean_test_acc).index(max(mean_test_acc)) + 1}")
print("=" * 80)
