import os
import sys
import io
import base64
import json
from pathlib import Path
import contextlib

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
nb.metadata = {
    "language_info": {
        "name": "python"
    }
}

# ----------------- CELL 0: Overview Markdown -----------------
cell_0_md = """# Notebook 06: Spatial Context (KNN $K\\_{gndvi}$, $K\\_{ndre}$) & Normalized Entropy Regularized LOFO Pipeline

This notebook implements the **Notebook 06 Machine Learning Pipeline** for multi-class broomrape (*Orobanche cumana*) severity classification across all three sampling eras (**Historical 2010–2012**, **2025**, and **2026**).

---

### 📝 Summary of Methodological Progression & Pipeline Features:

| Component | Regularized Baseline (Notebook 05) | **Notebook 06 Spatial Context Pipeline** |
| :--- | :--- | :--- |
| **Spatial Contagion Predictors** | Not included | **$K\\_{gndvi}$ & $K\\_{ndre}$ (5-NN Inverse Distance)**: Integrates surrounding canopy stress from the 5 nearest neighboring sample points within each field (projected in local metric UTM Zone 36N) to model spatial parasite patch contagion |
| **Canopy Texture Normalization** | Raw `entropy` | **Within-field $P_{95}$ Normalized Entropy (`entropy_norm`)**: Standardizes textural randomness across varying sensor resolutions and acquisition dates |
| **Temporal Density Filtering** | Filtered fields with < 4 images (25 dense fields) | **Filtered Fields with < 4 Images**: Retains only fields with dense multi-temporal acquisitions ($\ge 4$ images), removing 13 sparse historical fields |
| **Border Buffer Cleaning** | 20-Meter Border Filter (`distance_from_border > 20.0`) | **20-Meter Border Filter Enforced**: Eliminates border pixels to isolate core interior canopy signals (24 fields retain core interior points) |
| **Data Ingestion Size** | 34,682 rows across 4,969 core interior points in 24 fields | **34,682 observations** across **4,969 core interior ground points** in **24 independent multi-temporal fields** |
| **Feature Space (31 Predictors)** | 25 Total Features (8 base + 8 slopes + 8 deltas + 1 border dist) | **Comprehensive 31-Feature Set**:<br>• **10 Base Features at sampling date**: `ndvi_norm`, `gndvi_norm`, `ndre_norm`, `green_red_ratio_norm`, `ndvi_std`, `entropy_norm`, `homogeneity`, `asm`, `K_gndvi`, `K_ndre`<br>• **10 Temporal Slopes** ($d/dt$)<br>• **10 Net Temporal Shifts** ($\Delta$)<br>• **1 Spatial Distance**: `distance_from_border` |
| **Regularization & Hyperparameters** | Regularized shallow trees (`lr=0.03, max_depth=3, lambda=2.0, min_child=5`) | **Regularized Convergence Hyperparameters** (`learning_rate=0.03`, `max_depth=3`, `reg_lambda=2.0`, `min_child_weight=5`) |
| **Spatial Learning Curves** | 24-fold mean spatial LOFO curves | **24-Fold Mean Out-Of-Fold Learning Curves**: Tracking multi-class log-loss and accuracy over 100 boosting iterations across all 24 spatial LOFO validation folds |
| **Figure Rendering** | Inline publication-quality figures (`dpi=300`) | **Inline Notebook Figures** rendered directly within the canvas via `plt.show()` |

---
"""

# ----------------- CELL 1: Step 1 Markdown -----------------
cell_1_md = """## Step 1: Environment Setup, Data Ingestion, Temporal Filtering & 20m Border Filtering

We load computing libraries, ingest multi-era datasets, filter out fields with fewer than 4 temporal acquisitions (`< 4` images), and enforce a strict **20-meter border buffer filter** (`distance_from_border > 20.0`)."""

# ----------------- CELL 2: Step 1 Code -----------------
cell_2_code = """import os
import sys
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Ensure access to virtual environment packages
sys.path.insert(0, r'c:\\users\\dani9\\pycharmprojects\\thesis\\.venv\\lib\\site-packages')

import pandas as pd
import numpy as np
from scipy.stats import linregress
from scipy.spatial import cKDTree
import pyproj
import xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, f1_score, cohen_kappa_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Publication-grade visual parameters
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rc('font', size=11, family='sans-serif')
plt.rc('axes', titlesize=12, labelsize=11)
plt.rc('figure', titlesize=13)

# Output directory for tables
CLEAN_TABLES_DIR = "clean_tables"
os.makedirs(CLEAN_TABLES_DIR, exist_ok=True)

# Ingest all multi-era long-format sample datasets
eras = {
    'Historical (2010-2012)': 'datasets/historical/sample_level/*.csv',
    '2025 Fields': 'datasets/2025/sample_level/*.csv',
    '2026 Fields': 'datasets/2026/sample_level/*.csv'
}

all_dfs = []
for era_name, pattern in eras.items():
    files = glob.glob(pattern)
    print(f"Loading {len(files)} fields from {era_name}...")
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

fields_init = df_long['Field_ID'].nunique()
pts_init = df_long.groupby(['Field_ID', 'Point_ID']).ngroups
rows_init = len(df_long)

# 1. Filter out fields with fewer than 4 temporal images
field_img_counts = df_long.groupby('Field_ID')['image'].nunique()
valid_fields = field_img_counts[field_img_counts >= 4].index.tolist()
df_long = df_long[df_long['Field_ID'].isin(valid_fields)].copy()

fields_after_dense = df_long['Field_ID'].nunique()
pts_after_dense = df_long.groupby(['Field_ID', 'Point_ID']).ngroups
rows_after_dense = len(df_long)

# 2. Enforce 20-Meter Border Buffer Filter
df_long = df_long[df_long['distance_from_border'] > 20.0].copy()

fields_final = df_long['Field_ID'].nunique()
pts_final = df_long.groupby(['Field_ID', 'Point_ID']).ngroups
rows_final = len(df_long)

print("=" * 80)
print("TEMPORAL DENSITY & 20-METER BORDER FILTERING STATISTICS:")
print("=" * 80)
print(f"  Initial Ingested : {rows_init:,} rows | {pts_init:,} points across {fields_init} fields")
print(f"  >=4 Images Filter: {rows_after_dense:,} rows | {pts_after_dense:,} points across {fields_after_dense} fields (removed {fields_init - fields_after_dense} sparse fields)")
print(f"  20m Border Filter: {rows_final:,} rows | {pts_final:,} core interior points across {fields_final} fields (removed {pts_after_dense - pts_final:,} edge points)")
print("=" * 80)
print(df_long[['Field_ID', 'Era', 'image', 'Point_ID', 'distance_from_border', 'Aleket_cnt', 'Days_Before_Sample', 'ndvi', 'gndvi', 'ndre', 'entropy']].head(5))
"""

# ----------------- CELL 3: Step 2 Markdown -----------------
cell_3_md = """## Step 2: Within-Field Canopy Baseline Normalization ($P_{95}$) with `entropy_norm`

We normalize spectral indices (`ndvi`, `gndvi`, `ndre`, `green_red_ratio`) as well as textural disorder (`entropy`) relative to the **95th percentile canopy baseline** of each field-overpass."""

# ----------------- CELL 4: Step 2 Code -----------------
cell_4_code = """def apply_within_field_p95_normalization(df_input: pd.DataFrame) -> pd.DataFrame:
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
print("Canopy Baseline (P95) Normalization Complete (including entropy_norm).")
print(df_long_norm[['Field_ID', 'image', 'distance_from_border', 'ndvi_norm', 'gndvi_norm', 'ndre_norm', 'entropy_norm']].head(5))
"""

# ----------------- CELL 5: Step 3 Markdown -----------------
cell_5_md = """## Step 3: Spatial Contagion Context ($K\\_{gndvi}$, $K\\_{ndre}$) & Trajectory Feature Extraction (31 Predictors)

To capture spatial infestation pressure, for each field-overpass we project coordinates to metric UTM Zone 36N (`EPSG:32636`), query the 5 nearest neighboring ground points ($k=5$) via `cKDTree`, and compute **inverse-distance weighted neighborhood averages** ($K\\_{gndvi}$, $K\\_{ndre}$). We then extract base values, temporal linear slopes ($d/dt$), and net deltas ($\Delta$) across all 10 base features plus `distance_from_border` (31 total predictors)."""

# ----------------- CELL 6: Step 3 Code -----------------
cell_6_code = """# Initialize UTM Zone 36N metric coordinate transformer (Rule: geospatial_hygiene.md)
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
            
            # Inverse distance weighting with small epsilon to prevent zero division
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

print("Computing 5-NN Inverse-Distance Weighted Spatial Features (K_gndvi, K_ndre) in UTM 36N...")
df_long_norm = compute_knn_spatial_features(df_long_norm, k_neighbors=5)
print("Spatial KNN Feature Generation Complete.")

def extract_spatial_context_features(point_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    pt_sorted = point_df.sort_values(by='Days_Before_Sample', ascending=False)
    
    raw_dbs = pt_sorted['Days_Before_Sample'].values.astype(float)
    raw_t_forward = -1.0 * raw_dbs
    
    stats_dict = {}
    
    for col in feature_cols:
        raw_vals = pt_sorted[col].values.astype(float)
        valid_mask = np.isfinite(raw_vals) & np.isfinite(raw_t_forward)
        n_valid = np.sum(valid_mask)
        
        # 1. Base Feature Value at sampling date (closest to harvest)
        stats_dict[col] = float(raw_vals[valid_mask][-1]) if n_valid > 0 else np.nan
        
        if n_valid >= 2:
            t_valid = raw_t_forward[valid_mask]
            v_valid = raw_vals[valid_mask]
            
            # 2. Trajectory Slope (d/dt)
            slope, _, _, _, _ = linregress(t_valid, v_valid)
            stats_dict[f'{col}_slope'] = float(slope)
            
            # 3. Net Delta (Net change)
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

print("Extracting 31-feature set (10 Base Values + 10 Slopes + 10 Deltas + 1 Border Distance) per core point...")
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
    
    feat_stats = extract_spatial_context_features(pt_group, BASE_FEATURES_06)
    row_data.update(feat_stats)
    wide_records_06.append(row_data)

df_wide_06 = pd.DataFrame(wide_records_06)
print(f"Assembly Complete: {df_wide_06.shape[0]:,} core ground points x {df_wide_06.shape[1]} columns.")
"""

# ----------------- CELL 7: Step 4 Markdown -----------------
cell_7_md = """## Step 4: Wide Modeling Matrix Assembly & Export

We validate the 31 predictor columns and export the modeling matrix to `clean_tables/multi_era_trajectory_features_spatial_context_wide.csv`."""

# ----------------- CELL 8: Step 4 Code -----------------
cell_8_code = """TRAJ_FEATURE_NAMES_06 = [
    c for c in df_wide_06.columns 
    if c not in ['Sample_ID', 'Field_ID', 'Point_ID', 'Era', 'lat', 'long', 'Aleket_cnt', 'Aleket_grouped']
]

# Deduplicate and sort
TRAJ_FEATURE_NAMES_06 = sorted(list(set(TRAJ_FEATURE_NAMES_06)))

print("=" * 80)
print(f"NOTEBOOK 06 SPATIAL CONTEXT FEATURE SPACE ({len(TRAJ_FEATURE_NAMES_06)} Total Predictors):")
print("=" * 80)
for i, f_name in enumerate(TRAJ_FEATURE_NAMES_06, 1):
    print(f"  {i:2d}. {f_name}")

print("\\nSample Point Distribution by Era (Core Interior Points in Dense Fields):")
print(df_wide_06['Era'].value_counts())

# Save modeling matrix
out_wide_06_path = os.path.join(CLEAN_TABLES_DIR, "multi_era_trajectory_features_spatial_context_wide.csv")
df_wide_06.to_csv(out_wide_06_path, index=False)
print(f"\\nSaved modeling matrix to: {out_wide_06_path}")
"""

# ----------------- CELL 9: Step 5 Markdown -----------------
cell_9_md = """## Step 5: 24-Fold Spatial LOFO Cross-Validation (Regularized with Spatial Features)

We execute **24-Fold Spatial Leave-One-Field-Out (LOFO)** cross-validation on 31 predictors with regularized hyperparameters (`learning_rate=0.03`, `max_depth=3`, `reg_lambda=2.0`, `min_child_weight=5`)."""

# ----------------- CELL 10: Step 5 Code -----------------
cell_10_code = """logo = LeaveOneGroupOut()
groups = df_wide_06['Field_ID'].values
X = df_wide_06[TRAJ_FEATURE_NAMES_06].values
y_4c = df_wide_06['Aleket_cnt'].values
y_3c = df_wide_06['Aleket_grouped'].values

oof_probs_4c = np.zeros((len(df_wide_06), 4))
oof_preds_4c = np.zeros(len(df_wide_06), dtype=int)

oof_probs_3c = np.zeros((len(df_wide_06), 3))
oof_preds_3c = np.zeros(len(df_wide_06), dtype=int)

feature_importances_4c = []
feature_importances_3c = []

lofo_train_losses = []
lofo_test_losses = []
lofo_train_accs = []
lofo_test_accs = []

print(f"Initiating 24-Fold Spatial LOFO loop across {len(np.unique(groups))} fields...")

for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y_4c, groups=groups), start=1):
    X_train, y_train_4c = X[train_idx], y_4c[train_idx]
    X_test, y_test_4c = X[test_idx], y_4c[test_idx]
    
    y_train_3c = y_3c[train_idx]
    y_test_3c = y_3c[test_idx]
    
    # 1. 4-Class Model (Regularized)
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
    feature_importances_4c.append(clf_4c.feature_importances_)
    
    # 2. 3-Class Grouped Model (Regularized with learning curve tracking)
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
    feature_importances_3c.append(clf_3c.feature_importances_)
    
    evals = clf_3c.evals_result()
    lofo_train_losses.append(evals['validation_0']['mlogloss'])
    lofo_test_losses.append(evals['validation_1']['mlogloss'])
    lofo_train_accs.append([1.0 - err for err in evals['validation_0']['merror']])
    lofo_test_accs.append([1.0 - err for err in evals['validation_1']['merror']])

print("Spatial LOFO Cross-Validation Complete for all 24 folds.")

# Assemble Out-Of-Fold predictions
df_oof_06 = df_wide_06[['Sample_ID', 'Field_ID', 'Point_ID', 'Era', 'lat', 'long', 'distance_from_border', 'Aleket_cnt', 'Aleket_grouped']].copy()
for c in range(4):
    df_oof_06[f'prob_class_{c}'] = oof_probs_4c[:, c]
df_oof_06['pred_class_4c'] = oof_preds_4c

for c in range(3):
    df_oof_06[f'prob_grouped_{c}'] = oof_probs_3c[:, c]
df_oof_06['pred_class_3c'] = oof_preds_3c

oof_06_path = os.path.join(CLEAN_TABLES_DIR, "xgboost_lofo_oof_predictions_06.csv")
df_oof_06.to_csv(oof_06_path, index=False)
print(f"Saved Out-Of-Fold Predictions to: {oof_06_path}")
"""

# ----------------- CELL 11: Step 6 Markdown -----------------
cell_11_md = """## Step 6: Multi-Class Evaluation & Stratified Analysis

We calculate global classification metrics (Accuracy, Macro F1, Weighted F1, Quadratic Weighted Kappa) and classification reports for the 31-feature spatial context model."""

# ----------------- CELL 12: Step 6 Code -----------------
cell_12_code = """acc_4c = accuracy_score(y_4c, oof_preds_4c)
f1_macro_4c = f1_score(y_4c, oof_preds_4c, average='macro')
f1_weighted_4c = f1_score(y_4c, oof_preds_4c, average='weighted')
qwk_4c = cohen_kappa_score(y_4c, oof_preds_4c, weights='quadratic')

acc_3c = accuracy_score(y_3c, oof_preds_3c)
f1_macro_3c = f1_score(y_3c, oof_preds_3c, average='macro')
f1_weighted_3c = f1_score(y_3c, oof_preds_3c, average='weighted')
qwk_3c = cohen_kappa_score(y_3c, oof_preds_3c, weights='quadratic')

print("=" * 80)
print("NOTEBOOK 06 SPATIAL CONTEXT OUT-OF-FOLD METRICS (24 Dense Fields + 20m Border Filtered):")
print("=" * 80)
print(f"4-Class Severity Model : Acc = {acc_4c*100:5.2f}% | Macro F1 = {f1_macro_4c:.4f} | Weighted F1 = {f1_weighted_4c:.4f} | QWK = {qwk_4c:.4f}")
print(f"3-Class Grouped Model  : Acc = {acc_3c*100:5.2f}% | Macro F1 = {f1_macro_3c:.4f} | Weighted F1 = {f1_weighted_3c:.4f} | QWK = {qwk_3c:.4f}")
print("=" * 80)

print("\\n--- 4-Class Classification Report ---")
print(classification_report(y_4c, oof_preds_4c, target_names=['0 (Healthy)', '1 (Low)', '2 (Moderate)', '3 (Severe)']))

print("\\n--- 3-Class Classification Report ---")
print(classification_report(y_3c, oof_preds_3c, target_names=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)']))
"""

# ----------------- CELL 13: Step 7 Markdown -----------------
cell_13_md = """## Step 7: Inline Dual Confusion Matrices

We display publication-grade 4-class and 3-class confusion matrices directly inline in the notebook canvas using `plt.show()`."""

# ----------------- CELL 14: Step 7 Code -----------------
cell_14_code = """fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

cm_4c = confusion_matrix(y_4c, oof_preds_4c)
sns.heatmap(cm_4c, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False,
            xticklabels=['0', '1', '2', '3'], yticklabels=['0', '1', '2', '3'])
axes[0].set_title(f'4-Class Spatial Context Confusion Matrix\\n(Acc={acc_4c*100:.1f}%, QWK={qwk_4c:.3f})', weight='bold')
axes[0].set_xlabel('Predicted Severity Count')
axes[0].set_ylabel('True Ground Truth Severity Count')

cm_3c = confusion_matrix(y_3c, oof_preds_3c)
sns.heatmap(cm_3c, annot=True, fmt='d', cmap='Greens', ax=axes[1], cbar=False,
            xticklabels=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)'],
            yticklabels=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)'])
axes[1].set_title(f'3-Class Spatial Context Confusion Matrix\\n(Acc={acc_3c*100:.1f}%, QWK={qwk_3c:.3f})', weight='bold')
axes[1].set_xlabel('Predicted Grouped Category')
axes[1].set_ylabel('True Grouped Category')

plt.tight_layout()
plt.show()
"""

# ----------------- CELL 15: Step 8 Markdown -----------------
cell_15_md = """## Step 8: Training & Spatial Test Learning Curves (Averaged across 24 LOFO Folds)

We calculate and plot multi-class log-loss (`mlogloss`) and classification accuracy (`1 - merror`) across 100 boosting rounds averaged across all **24 spatial Leave-One-Field-Out (LOFO) folds** for the 31-feature model."""

# ----------------- CELL 16: Step 8 Code -----------------
cell_16_code = """mean_train_loss = np.mean(lofo_train_losses, axis=0)
mean_test_loss = np.mean(lofo_test_losses, axis=0)
mean_train_acc = np.mean(lofo_train_accs, axis=0) * 100
mean_test_acc = np.mean(lofo_test_accs, axis=0) * 100

epochs = len(mean_train_loss)
x_axis = range(1, epochs + 1)

# Generate publication-quality figure inline
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# Left Plot: Multiclass Log-Loss (Averaged across all 24 LOFO Folds)
axes[0].plot(x_axis, mean_train_loss, label='Mean Train Log-Loss', color='#1f77b4', linewidth=2)
axes[0].plot(x_axis, mean_test_loss, label='Mean Out-of-Fold (LOFO) Test Log-Loss', color='#d62728', linewidth=2, linestyle='--')
axes[0].set_title('Mean Regularized Log-Loss (31 Spatial Context Features)', weight='bold')
axes[0].set_xlabel('Boosting Iterations (Trees)')
axes[0].set_ylabel('Multiclass Log-Loss')
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend(loc='upper right')
min_test_loss = min(mean_test_loss)
min_iter = list(mean_test_loss).index(min_test_loss) + 1
axes[0].annotate(f'Min OOF Loss: {min_test_loss:.4f} (Round {min_iter})\\nFinal Round 100: {mean_test_loss[-1]:.4f}', 
                 xy=(min_iter, min_test_loss),
                 xytext=(min_iter - 30, min_test_loss + 0.04),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))

# Right Plot: Classification Accuracy (Averaged across all 24 LOFO Folds)
axes[1].plot(x_axis, mean_train_acc, label='Mean Train Accuracy', color='#2ca02c', linewidth=2)
axes[1].plot(x_axis, mean_test_acc, label='Mean Out-of-Fold (LOFO) Test Accuracy', color='#ff7f0e', linewidth=2, linestyle='--')
axes[1].set_title('Mean Regularized Accuracy (%) (31 Spatial Context Features)', weight='bold')
axes[1].set_xlabel('Boosting Iterations (Trees)')
axes[1].set_ylabel('Accuracy (%)')
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(loc='lower right')
max_test_acc = max(mean_test_acc)
max_acc_iter = list(mean_test_acc).index(max_test_acc) + 1
axes[1].annotate(f'Peak OOF Acc: {max_test_acc:.1f}% (Round {max_acc_iter})', 
                 xy=(max_acc_iter, max_test_acc),
                 xytext=(max_acc_iter - 35, max_test_acc - 5),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))

plt.tight_layout()
plt.show()
"""

# ----------------- CELL 17: Step 9 Markdown -----------------
cell_17_md = """## Step 9: Feature Importance Analysis across 24 Spatial LOFO Folds (31 Features)

We compute the mean predictor importances (XGBoost Gain) across all 24 spatial LOFO folds and render horizontal ranking bar charts for all 31 features for both the 3-Class and 4-Class spatial context models."""

# ----------------- CELL 18: Step 9 Code -----------------
cell_18_code = """mean_imp_4c = np.mean(feature_importances_4c, axis=0)
mean_imp_3c = np.mean(feature_importances_3c, axis=0)

df_imp_06 = pd.DataFrame({
    'Feature': TRAJ_FEATURE_NAMES_06,
    'Gain_4Class': mean_imp_4c,
    'Gain_3Class': mean_imp_3c
})

df_imp_4c_sorted = df_imp_06.sort_values(by='Gain_4Class', ascending=True)
df_imp_3c_sorted = df_imp_06.sort_values(by='Gain_3Class', ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(15, 10), dpi=300)

# Left: 4-Class
axes[0].barh(df_imp_4c_sorted['Feature'], df_imp_4c_sorted['Gain_4Class'], color='#3182bd', edgecolor='black')
axes[0].set_title('4-Class Spatial Context Model: Feature Importance (Gain)', weight='bold')
axes[0].set_xlabel('Mean Relative Gain Importance (across 24 Folds)')
axes[0].grid(True, linestyle='--', alpha=0.5)

# Right: 3-Class
axes[1].barh(df_imp_3c_sorted['Feature'], df_imp_3c_sorted['Gain_3Class'], color='#31a354', edgecolor='black')
axes[1].set_title('3-Class Spatial Context Model: Feature Importance (Gain)', weight='bold')
axes[1].set_xlabel('Mean Relative Gain Importance (across 24 Folds)')
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

# Print Top 10 Features for 3-Class Model
print("=" * 80)
print("TOP 10 MOST INFLUENTIAL PREDICTORS (3-Class Spatial Context Model by Mean Gain):")
print("=" * 80)
for rank, (_, row) in enumerate(df_imp_06.sort_values(by='Gain_3Class', ascending=False).head(10).iterrows(), 1):
    print(f"  {rank:2d}. {row['Feature']:<30} | Gain = {row['Gain_3Class']:.4f}")
print("=" * 80)
"""

# ----------------- CELL 19: Step 10 Markdown -----------------
cell_19_md = """## Step 10: Multicollinearity & Spatial Redundancy Diagnostic Analysis

To diagnose why the spatial context features interact with base spectral trajectories, we compute the **pairwise Pearson correlation matrix** across all 31 predictors, generate a focused correlation heatmap comparing individual point indices against their 5-NN neighborhood counterparts ($K\\_{gndvi}$, $K\\_{ndre}$), and quantify feature pairs exhibiting extreme collinearity ($|r| > 0.85$)."""

# ----------------- CELL 20: Step 10 Code -----------------
cell_20_code = """# 1. Compute Full Correlation Matrix
corr_matrix = df_wide_06[TRAJ_FEATURE_NAMES_06].corr()

# 2. Extract specific Point vs. 5-NN Neighborhood pairs
knn_pairs = [
    ('gndvi_norm', 'K_gndvi'),
    ('ndre_norm', 'K_ndre'),
    ('gndvi_norm_delta', 'K_gndvi_delta'),
    ('ndre_norm_delta', 'K_ndre_delta'),
    ('gndvi_norm_slope', 'K_gndvi_slope'),
    ('ndre_norm_slope', 'K_ndre_slope'),
    ('ndvi_norm', 'gndvi_norm'),
    ('ndvi_norm_delta', 'gndvi_norm_delta'),
    ('entropy_norm', 'homogeneity'),
    ('asm', 'homogeneity')
]

print("=" * 80)
print("MULTICOLLINEARITY DIAGNOSTICS: POINT-LEVEL VS. 5-NN SPATIAL NEIGHBORHOOD CORRELATIONS:")
print("=" * 80)
print(f"{'Feature 1 (Point / Feature)':<30} | {'Feature 2 (5-NN / Index)':<30} | {'Pearson r':<10} | {'Collinearity Level'}")
print("-" * 95)
for f1, f2 in knn_pairs:
    if f1 in corr_matrix.columns and f2 in corr_matrix.columns:
        r_val = corr_matrix.loc[f1, f2]
        severity = "EXTREME (r > 0.95)" if abs(r_val) >= 0.95 else ("HIGH (r > 0.85)" if abs(r_val) >= 0.85 else "MODERATE")
        print(f"{f1:<30} | {f2:<30} | {r_val:+8.4f}   | {severity}")
print("=" * 80)

# 3. List all feature pairs with |r| > 0.85
high_corr_pairs = []
for i in range(len(TRAJ_FEATURE_NAMES_06)):
    for j in range(i + 1, len(TRAJ_FEATURE_NAMES_06)):
        f1 = TRAJ_FEATURE_NAMES_06[i]
        f2 = TRAJ_FEATURE_NAMES_06[j]
        r_val = corr_matrix.loc[f1, f2]
        if abs(r_val) >= 0.85:
            high_corr_pairs.append((f1, f2, r_val))

high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
print(f"\\nTotal Predictor Pairs with |r| >= 0.85: {len(high_corr_pairs)}")
for rank, (f1, f2, r_val) in enumerate(high_corr_pairs[:12], 1):
    print(f"  {rank:2d}. {f1:<28} <---> {f2:<28} : r = {r_val:+.4f}")

# 4. Render Publication-Grade Correlation Heatmaps
fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300, gridspec_kw={'width_ratios': [1.2, 1]})

# Left: Focused Sub-Matrix of KNN & Base Spectral Features
focus_cols = [
    'gndvi_norm', 'K_gndvi', 'gndvi_norm_delta', 'K_gndvi_delta', 'gndvi_norm_slope', 'K_gndvi_slope',
    'ndre_norm', 'K_ndre', 'ndre_norm_delta', 'K_ndre_delta', 'ndre_norm_slope', 'K_ndre_slope',
    'ndvi_norm', 'ndvi_norm_delta', 'entropy_norm', 'homogeneity'
]
focus_corr = df_wide_06[focus_cols].corr()

sns.heatmap(focus_corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1.0, vmax=1.0,
            linewidths=0.5, ax=axes[0], cbar_kws={'label': 'Pearson Correlation (r)'})
axes[0].set_title('Focused Collinearity Heatmap: Base vs. 5-NN Spatial Context', weight='bold')
axes[0].tick_params(axis='x', rotation=45)

# Right: Scatter comparison illustrating the extreme collinearity (e.g. gndvi_norm_delta vs K_gndvi_delta)
valid_mask = np.isfinite(df_wide_06['gndvi_norm_delta']) & np.isfinite(df_wide_06['K_gndvi_delta'])
x_data = df_wide_06.loc[valid_mask, 'gndvi_norm_delta'].values
y_data = df_wide_06.loc[valid_mask, 'K_gndvi_delta'].values

axes[1].scatter(x_data, y_data, alpha=0.3, color='#1f77b4', edgecolors='none', s=20)
slope, intercept, r_val, p_val, _ = linregress(x_data, y_data)
x_vals = np.linspace(x_data.min(), x_data.max(), 100)
axes[1].plot(x_vals, slope * x_vals + intercept, color='#d62728', lw=2, linestyle='--', 
             label=f'Linear Fit (r = {r_val:.4f})')
axes[1].set_title('Point vs. 5-NN Neighborhood Delta Correlation', weight='bold')
axes[1].set_xlabel('Point-Level GNDVI Delta (gndvi_norm_delta)')
axes[1].set_ylabel('5-NN Neighborhood GNDVI Delta (K_gndvi_delta)')
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(loc='upper left')

plt.tight_layout()
plt.show()
"""

cells_data = [
    (new_markdown_cell, cell_0_md),
    (new_markdown_cell, cell_1_md),
    (new_code_cell, cell_2_code),
    (new_markdown_cell, cell_3_md),
    (new_code_cell, cell_4_code),
    (new_markdown_cell, cell_5_md),
    (new_code_cell, cell_6_code),
    (new_markdown_cell, cell_7_md),
    (new_code_cell, cell_8_code),
    (new_markdown_cell, cell_9_md),
    (new_code_cell, cell_10_code),
    (new_markdown_cell, cell_11_md),
    (new_code_cell, cell_12_code),
    (new_markdown_cell, cell_13_md),
    (new_code_cell, cell_14_code),
    (new_markdown_cell, cell_15_md),
    (new_code_cell, cell_16_code),
    (new_markdown_cell, cell_17_md),
    (new_code_cell, cell_18_code),
    (new_markdown_cell, cell_19_md),
    (new_code_cell, cell_20_code),
]

for constructor, text in cells_data:
    nb.cells.append(constructor(text))

nb_out_path = "06_ml_model_spatial_context_xgboost.ipynb"

exec_globals = {
    '__name__': '__main__',
    'sys': sys,
    'os': os,
    'Path': Path,
    'np': np,
    'pd': pd,
    'plt': plt,
}

code_cell_idx = 1
print("Executing and building 06_ml_model_spatial_context_xgboost.ipynb...")

for idx, cell in enumerate(nb.cells):
    if cell.cell_type == 'code':
        code = cell.source
        print(f"Executing Code Cell {code_cell_idx} (nb index {idx})...", flush=True)
        
        stdout_buf = io.StringIO()
        cell.outputs = []
        plt.close('all')
        
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(code, exec_globals)
            
            stdout_str = stdout_buf.getvalue()
            if stdout_str:
                cell.outputs.append(nbformat.v4.new_output(
                    output_type='stream',
                    name='stdout',
                    text=stdout_str
                ))
            
            fig_nums = plt.get_fignums()
            for fignum in fig_nums:
                fig = plt.figure(fignum)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format='png', dpi=300, bbox_inches='tight')
                img_buf.seek(0)
                img_b64 = base64.b64encode(img_buf.getvalue()).decode('utf-8')
                cell.outputs.append(nbformat.v4.new_output(
                    output_type='display_data',
                    data={
                        'image/png': img_b64,
                        'text/plain': '<Figure size ...>'
                    }
                ))
                plt.close(fig)
                
            cell.execution_count = code_cell_idx
            code_cell_idx += 1
            print(" -> SUCCESS", flush=True)
        except Exception as e:
            print(f" -> ERROR: {e}", flush=True)
            import traceback
            traceback.print_exc()
            sys.exit(1)

with open(nb_out_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f"Successfully generated and executed {nb_out_path} with all outputs!")
