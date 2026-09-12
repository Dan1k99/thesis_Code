import os
import sys
import glob
from typing import Dict, List

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import pandas as pd
import numpy as np
from scipy.stats import linregress
import xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report

# 1. Ingest datasets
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

# Standardize Aleket ground-truth labels (0 to 3)
df_long = df_long[df_long['Aleket_cnt'].isin([0, 1, 2, 3])].copy()
df_long['Aleket_cnt'] = df_long['Aleket_cnt'].astype(int)
df_long['Aleket_grouped'] = df_long['Aleket_cnt'].apply(lambda x: 2 if x >= 2 else x)

print("Before any filtering:")
print(f"Total rows: {len(df_long):,}, Total Fields: {df_long['Field_ID'].nunique()}, Total Points: {df_long.groupby(['Field_ID', 'Point_ID']).ngroups:,}")

# Filter fields with less than 4 temporal images
field_img_counts = df_long.groupby('Field_ID')['image'].nunique()
valid_fields = field_img_counts[field_img_counts >= 4].index.tolist()
df_long = df_long[df_long['Field_ID'].isin(valid_fields)].copy()

print(f"\nAfter filtering fields with < 4 images:")
print(f"Remaining fields: {len(valid_fields)} (dropped {len(field_img_counts) - len(valid_fields)} fields)")
print(f"Total rows: {len(df_long):,}, Total Points: {df_long.groupby(['Field_ID', 'Point_ID']).ngroups:,}")

# Enforce 20-Meter Border Buffer Filter
df_long = df_long[df_long['distance_from_border'] > 20.0].copy()
print(f"\nAfter 20m border buffer filter:")
print(f"Total rows: {len(df_long):,}, Total Points: {df_long.groupby(['Field_ID', 'Point_ID']).ngroups:,}")

# Within-field P95 normalization
def apply_within_field_p95_normalization(df_input: pd.DataFrame) -> pd.DataFrame:
    df_out = df_input.copy()
    spectral_indices = ['ndvi', 'gndvi', 'ndre', 'green_red_ratio']
    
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

BASE_FEATURES = [
    'ndvi_norm', 'gndvi_norm', 'ndre_norm', 'green_red_ratio_norm',
    'ndvi_std', 'entropy', 'homogeneity', 'asm'
]

def extract_raw_trajectory_features(point_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    pt_sorted = point_df.sort_values(by='Days_Before_Sample', ascending=False)
    raw_dbs = pt_sorted['Days_Before_Sample'].values.astype(float)
    raw_t_forward = -1.0 * raw_dbs
    
    stats_dict = {}
    for col in feature_cols:
        raw_vals = pt_sorted[col].values.astype(float)
        valid_mask = np.isfinite(raw_vals) & np.isfinite(raw_t_forward)
        n_valid = np.sum(valid_mask)
        
        if n_valid >= 2:
            t_valid = raw_t_forward[valid_mask]
            v_valid = raw_vals[valid_mask]
            slope, _, _, _, _ = linregress(t_valid, v_valid)
            stats_dict[col] = float(v_valid[-1])  # Feature itself at sampling date
            stats_dict[f'{col}_slope'] = float(slope)
            stats_dict[f'{col}_delta'] = float(v_valid[-1] - v_valid[0])
        elif n_valid == 1:
            stats_dict[col] = float(raw_vals[valid_mask][0])
            stats_dict[f'{col}_slope'] = 0.0
            stats_dict[f'{col}_delta'] = 0.0
        else:
            stats_dict[col] = np.nan
            stats_dict[f'{col}_slope'] = np.nan
            stats_dict[f'{col}_delta'] = np.nan
            
    return stats_dict

wide_records_04 = []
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
    
    traj_stats = extract_raw_trajectory_features(pt_group, BASE_FEATURES)
    row_data.update(traj_stats)
    wide_records_04.append(row_data)

df_wide_04 = pd.DataFrame(wide_records_04)
print(f"\nWide dataset shape: {df_wide_04.shape}")

# Feature list: base features itself + slopes + deltas + distance_from_border
TRAJ_FEATURE_NAMES_04 = BASE_FEATURES + [
    c for c in df_wide_04.columns 
    if any(c.endswith(sfx) for sfx in ['_slope', '_delta'])
] + ['distance_from_border']

print(f"\nTotal Predictors ({len(TRAJ_FEATURE_NAMES_04)}):")
for i, f in enumerate(TRAJ_FEATURE_NAMES_04, 1):
    print(f"  {i:2d}. {f}")

# Cross validation test
logo = LeaveOneGroupOut()
groups = df_wide_04['Field_ID'].values
X = df_wide_04[TRAJ_FEATURE_NAMES_04].values
y_4c = df_wide_04['Aleket_cnt'].values
y_3c = df_wide_04['Aleket_grouped'].values

oof_preds_4c = np.zeros(len(df_wide_04), dtype=int)
oof_preds_3c = np.zeros(len(df_wide_04), dtype=int)

for train_idx, test_idx in logo.split(X, y_4c, groups=groups):
    X_train, y_train_4c = X[train_idx], y_4c[train_idx]
    X_test, y_test_4c = X[test_idx], y_4c[test_idx]
    y_train_3c, y_test_3c = y_3c[train_idx], y_3c[test_idx]
    
    clf_4c = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=4,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss',
        n_jobs=-1
    )
    clf_4c.fit(X_train, y_train_4c)
    oof_preds_4c[test_idx] = clf_4c.predict(X_test)
    
    clf_3c = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss',
        n_jobs=-1
    )
    clf_3c.fit(X_train, y_train_3c)
    oof_preds_3c[test_idx] = clf_3c.predict(X_test)

print("\nResults:")
print(f"4-Class Acc: {accuracy_score(y_4c, oof_preds_4c)*100:.2f}%, QWK: {cohen_kappa_score(y_4c, oof_preds_4c, weights='quadratic'):.4f}, Macro F1: {f1_score(y_4c, oof_preds_4c, average='macro'):.4f}")
print(f"3-Class Acc: {accuracy_score(y_3c, oof_preds_3c)*100:.2f}%, QWK: {cohen_kappa_score(y_3c, oof_preds_3c, weights='quadratic'):.4f}, Macro F1: {f1_score(y_3c, oof_preds_3c, average='macro'):.4f}")
