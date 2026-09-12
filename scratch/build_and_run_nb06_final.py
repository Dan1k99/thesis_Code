import os
import sys
import io
import base64
import json
from pathlib import Path
import contextlib

BASE_DIR = Path(r"c:\Users\dani9\.gemini\antigravity\scratch\thesis_Code")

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
cell_0_md = """# Notebook 06: Machine Learning Pipeline with $T_0$ Final Features & Regularized Spatial LOFO

This notebook implements the **Notebook 06 Machine Learning Pipeline** for multi-class broomrape (*Orobanche cumana*) severity classification across all three sampling eras (**Historical 2010–2012**, **2025**, and **2026**).

---

### 📝 Summary of Methodological Progression & Feature Expansion:

| Component | Regularized Baseline (Notebook 05) | **Notebook 06 ($T_0$ Final Feature Expansion)** |
| :--- | :--- | :--- |
| **Feature Extraction at $T_0$** | Base name without suffix (`ndvi_norm`, `gndvi_norm`, etc.) | **Explicit $T_0$ Endpoint Values (`_final`)**: `ndvi_norm_final`, `gndvi_norm_final`, `ndre_norm_final`, `green_red_ratio_norm_final`, `ndvi_std_final`, `entropy_final`, `homogeneity_final`, `asm_final` |
| **Temporal Trajectory Metrics** | Slopes ($d/dt$) and Deltas ($\Delta$) | **Temporal Slopes (`_slope`) & Net Deltas (`_delta`)** preserved across all 8 canopy predictors |
| **Spatial Border Cleaning** | 20-Meter Border Filter (`distance_from_border > 20.0`) | **20-Meter Border Filter Enforced**: Retains 4,969 core interior ground points across 24 multi-temporal fields |
| **Total Feature Space** | 22–25 Features | **Strict 25-Predictor Matrix** ($8 \times \text{Final} + 8 \times \text{Slope} + 8 \times \text{Delta} + 1 \times \text{Border Dist}$) |
| **Model Regularization** | Shallow trees (`lr=0.03, max_depth=3, lambda=2.0, min_child=5`) | **Conservative Regularization** (`learning_rate=0.03`, `max_depth=3`, `reg_lambda=2.0`, `min_child_weight=5`) |
| **Evaluation Strategy** | 24-Fold Spatial LOFO Cross-Validation | **24-Fold Spatial Leave-One-Field-Out (LOFO)** with full out-of-fold loss and accuracy tracking |

---
"""

# ----------------- CELL 1: Step 1 Markdown -----------------
cell_1_md = """## Step 1: Environment Setup, Data Ingestion, Temporal Filtering & 20m Border Filtering

We load computing libraries, ingest multi-era datasets, filter out fields with fewer than 4 temporal acquisitions (`< 4` images), and enforce a strict **20-meter border buffer filter** (`distance_from_border > 20.0`)."""

# ----------------- CELL 2: Step 1 Code -----------------
cell_2_code = r"""import os
import sys
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Ensure access to virtual environment packages
sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import pandas as pd
import numpy as np
from scipy.stats import linregress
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
print(df_long[['Field_ID', 'Era', 'image', 'Point_ID', 'distance_from_border', 'Aleket_cnt', 'Days_Before_Sample', 'ndvi', 'gndvi', 'ndre']].head(5))
"""

# ----------------- CELL 3: Step 2 Markdown -----------------
cell_3_md = """## Step 2: Within-Field Canopy Baseline Normalization ($P_{95}$)

We normalize spectral indices relative to the **95th percentile canopy baseline** of each field-overpass to standardize baseline vigor across differing illumination and growth stages."""

# ----------------- CELL 4: Step 2 Code -----------------
cell_4_code = """def apply_within_field_p95_normalization(df_input: pd.DataFrame) -> pd.DataFrame:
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
print("Canopy Baseline (P95) Normalization Complete.")
print(df_long_norm[['Field_ID', 'image', 'distance_from_border', 'ndvi', 'ndvi_norm', 'gndvi', 'gndvi_norm', 'ndre', 'ndre_norm']].head(5))
"""

# ----------------- CELL 5: Step 3 Markdown -----------------
cell_5_md = r"""## Step 3: Physical Trajectory & $T_0$ Final Feature Extraction (25 Total Predictors)

For each core interior ground point, we extract:
1. **$T_0$ Final Endpoint Values (`_final`)**: The feature value at the date closest to harvest / sampling date.
2. **Trajectory Slopes (`_slope`)**: Linear regression temporal slope ($d/dt$) moving forward in time.
3. **Net Deltas (`_delta`)**: Total change over time ($V(T_0) - V(T_{\text{start}})$).
4. **Spatial Geometry (`distance_from_border`)**: Physical distance in meters to the field boundary."""

# ----------------- CELL 6: Step 3 Code -----------------
cell_6_code = r"""def extract_dense_features(point_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    # Sort strictly chronological (earliest image at index 0, latest at index -1)
    pt_sorted = point_df.sort_values(by='Days_Before_Sample', ascending=False)
    
    raw_dbs = pt_sorted['Days_Before_Sample'].values.astype(float)
    raw_t_forward = -1.0 * raw_dbs
    
    stats_dict = {}
    
    for col in feature_cols:
        raw_vals = pt_sorted[col].values.astype(float)
        valid_mask = np.isfinite(raw_vals) & np.isfinite(raw_t_forward)
        n_valid = np.sum(valid_mask)
        
        # 1. Final Endpoint Value at T_0 (closest to harvest / sampling date)
        final_val = float(raw_vals[valid_mask][-1]) if n_valid > 0 else np.nan
        stats_dict[f'{col}_final'] = final_val
        stats_dict[col] = final_val  # maintain compatibility
        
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

BASE_FEATURES = [
    'ndvi_norm', 'gndvi_norm', 'ndre_norm', 'green_red_ratio_norm',
    'ndvi_std', 'entropy', 'homogeneity', 'asm'
]

print("Extracting 25-feature set (8 Final Values at T0 + 8 Slopes + 8 Deltas + 1 Border Distance) per core point...")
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
    
    feat_stats = extract_dense_features(pt_group, BASE_FEATURES)
    row_data.update(feat_stats)
    wide_records_06.append(row_data)

df_wide_06 = pd.DataFrame(wide_records_06)
print(f"Assembly Complete: {df_wide_06.shape[0]:,} core ground points x {df_wide_06.shape[1]} columns.")
"""

# ----------------- CELL 7: Step 4 Markdown -----------------
cell_7_md = """## Step 4: Wide Modeling Matrix Assembly & Export (Explicit 25-Predictor Matrix)

We assemble and validate all 25 predictor columns (`_final`, `_slope`, `_delta` + `distance_from_border`) and export the wide dataset."""

# ----------------- CELL 8: Step 4 Code -----------------
cell_8_code = r"""TRAJ_FEATURE_NAMES_06 = [
    c for c in df_wide_06.columns 
    if any(c.endswith(sfx) for sfx in ['_final', '_slope', '_delta'])
] + ['distance_from_border']

# Deduplicate and sort
TRAJ_FEATURE_NAMES_06 = sorted(list(set(TRAJ_FEATURE_NAMES_06)))

print("=" * 80)
print(f"NOTEBOOK 06 FEATURE SPACE ({len(TRAJ_FEATURE_NAMES_06)} Total Predictors):")
print("=" * 80)
for i, f_name in enumerate(TRAJ_FEATURE_NAMES_06, 1):
    print(f"  {i:2d}. {f_name}")

print("\nSample Point Distribution by Era (Core Interior Points in Dense Fields):")
print(df_wide_06['Era'].value_counts())

# Save modeling matrix
out_wide_06_path = os.path.join(CLEAN_TABLES_DIR, "multi_era_trajectory_features_border_filtered_wide_06.csv")
df_wide_06.to_csv(out_wide_06_path, index=False)
print(f"\nSaved modeling matrix to: {out_wide_06_path}")
"""

# ----------------- CELL 9: Step 5 Markdown -----------------
cell_9_md = """## Step 5: 24-Fold Spatial LOFO Cross-Validation (Regularized Hyperparameters)

We execute **24-Fold Spatial Leave-One-Field-Out (LOFO)** cross-validation with regularized hyperparameters (`learning_rate=0.03`, `max_depth=3`, `reg_lambda=2.0`, `min_child_weight=5`) to track generalization and convergence stability."""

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

We calculate global classification metrics (Accuracy, Macro F1, Weighted F1, Quadratic Weighted Kappa) and classification reports for the 24-field spatial LOFO models."""

# ----------------- CELL 12: Step 6 Code -----------------
cell_12_code = r"""acc_4c = accuracy_score(y_4c, oof_preds_4c)
f1_macro_4c = f1_score(y_4c, oof_preds_4c, average='macro')
f1_weighted_4c = f1_score(y_4c, oof_preds_4c, average='weighted')
qwk_4c = cohen_kappa_score(y_4c, oof_preds_4c, weights='quadratic')

acc_3c = accuracy_score(y_3c, oof_preds_3c)
f1_macro_3c = f1_score(y_3c, oof_preds_3c, average='macro')
f1_weighted_3c = f1_score(y_3c, oof_preds_3c, average='weighted')
qwk_3c = cohen_kappa_score(y_3c, oof_preds_3c, weights='quadratic')

print("=" * 80)
print("NOTEBOOK 06 OUT-OF-FOLD METRICS (24 Dense Fields + 20m Border Filtered + T0 Final Features):")
print("=" * 80)
print(f"4-Class Severity Model : Acc = {acc_4c*100:5.2f}% | Macro F1 = {f1_macro_4c:.4f} | Weighted F1 = {f1_weighted_4c:.4f} | QWK = {qwk_4c:.4f}")
print(f"3-Class Grouped Model  : Acc = {acc_3c*100:5.2f}% | Macro F1 = {f1_macro_3c:.4f} | Weighted F1 = {f1_weighted_3c:.4f} | QWK = {qwk_3c:.4f}")
print("=" * 80)

print("\n--- 4-Class Classification Report ---")
print(classification_report(y_4c, oof_preds_4c, target_names=['0 (Healthy)', '1 (Low)', '2 (Moderate)', '3 (Severe)']))

print("\n--- 3-Class Classification Report ---")
print(classification_report(y_3c, oof_preds_3c, target_names=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)']))
"""

# ----------------- CELL 13: Step 7 Markdown -----------------
cell_13_md = """## Step 7: Inline Dual Confusion Matrices

We display publication-grade 4-class and 3-class confusion matrices directly inline in the notebook canvas using `plt.show()`."""

# ----------------- CELL 14: Step 7 Code -----------------
cell_14_code = r"""fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

cm_4c = confusion_matrix(y_4c, oof_preds_4c)
sns.heatmap(cm_4c, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False,
            xticklabels=['0', '1', '2', '3'], yticklabels=['0', '1', '2', '3'])
axes[0].set_title(f'4-Class Confusion Matrix (T0 Final Features)\n(Acc = {acc_4c*100:.2f}%, QWK = {qwk_4c:.3f})', weight='bold')
axes[0].set_xlabel('Predicted Severity Count')
axes[0].set_ylabel('True Ground Truth Severity Count')

cm_3c = confusion_matrix(y_3c, oof_preds_3c)
sns.heatmap(cm_3c, annot=True, fmt='d', cmap='Greens', ax=axes[1], cbar=False,
            xticklabels=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)'],
            yticklabels=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)'])
axes[1].set_title(f'3-Class Confusion Matrix (T0 Final Features)\n(Acc = {acc_3c*100:.2f}%, QWK = {qwk_3c:.3f})', weight='bold')
axes[1].set_xlabel('Predicted Grouped Category')
axes[1].set_ylabel('True Grouped Category')

plt.tight_layout()
plt.show()
"""

# ----------------- CELL 15: Step 8 Markdown -----------------
cell_15_md = """## Step 8: Training & Spatial Test Learning Curves (Averaged across 24 LOFO Folds)

We calculate and plot multi-class log-loss (`mlogloss`) and classification accuracy (`1 - merror`) across 100 boosting rounds averaged across all **24 spatial Leave-One-Field-Out (LOFO) folds** with explicit accuracy markings on the plot."""

# ----------------- CELL 16: Step 8 Code -----------------
cell_16_code = r"""mean_train_loss = np.mean(lofo_train_losses, axis=0)
mean_test_loss = np.mean(lofo_test_losses, axis=0)
mean_train_acc = np.mean(lofo_train_accs, axis=0) * 100
mean_test_acc = np.mean(lofo_test_accs, axis=0) * 100

epochs = len(mean_train_loss)
x_axis = range(1, epochs + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# Left Plot: Multiclass Log-Loss
axes[0].plot(x_axis, mean_train_loss, label='Mean Train Log-Loss', color='#1f77b4', linewidth=2)
axes[0].plot(x_axis, mean_test_loss, label='Mean Out-of-Fold (LOFO) Test Log-Loss', color='#d62728', linewidth=2, linestyle='--')
axes[0].set_title('Mean Regularized Log-Loss (24 LOFO Folds)', weight='bold')
axes[0].set_xlabel('Boosting Iterations (Trees)')
axes[0].set_ylabel('Multiclass Log-Loss')
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend(loc='upper right')
min_test_loss = min(mean_test_loss)
min_iter = list(mean_test_loss).index(min_test_loss) + 1
axes[0].annotate(f'Min OOF Loss: {min_test_loss:.4f} (Round {min_iter})\nFinal Round 100: {mean_test_loss[-1]:.4f}', 
                 xy=(min_iter, min_test_loss),
                 xytext=(min_iter - 30, min_test_loss + 0.04),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))

# Right Plot: Classification Accuracy (%)
axes[1].plot(x_axis, mean_train_acc, label='Mean Train Accuracy (%)', color='#2ca02c', linewidth=2)
axes[1].plot(x_axis, mean_test_acc, label='Mean Out-of-Fold (LOFO) Test Accuracy (%)', color='#ff7f0e', linewidth=2, linestyle='--')
axes[1].set_title(f'Mean Spatial Accuracy: {mean_test_acc[-1]:.2f}% (Final) | Peak: {max(mean_test_acc):.2f}%', weight='bold')
axes[1].set_xlabel('Boosting Iterations (Trees)')
axes[1].set_ylabel('Accuracy (%)')
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(loc='lower right')
max_test_acc = max(mean_test_acc)
max_acc_iter = list(mean_test_acc).index(max_test_acc) + 1
axes[1].annotate(f'Peak OOF Acc: {max_test_acc:.2f}% (Round {max_acc_iter})\nFinal Round 100: {mean_test_acc[-1]:.2f}%', 
                 xy=(max_acc_iter, max_test_acc),
                 xytext=(max_acc_iter - 35, max_test_acc - 6),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))

plt.tight_layout()
plt.show()
"""

# ----------------- CELL 17: Step 9 Markdown -----------------
cell_17_md = """## Step 9: Feature Importance Analysis across 24 Spatial LOFO Folds (25 Total Predictors)

We compute the mean predictor importances (XGBoost Gain) across all 24 spatial LOFO folds and render horizontal ranking bar charts for all 25 features for both the 3-Class and 4-Class models."""

# ----------------- CELL 18: Step 9 Code -----------------
cell_18_code = r"""mean_imp_4c = np.mean(feature_importances_4c, axis=0)
mean_imp_3c = np.mean(feature_importances_3c, axis=0)

df_imp_06 = pd.DataFrame({
    'Feature': TRAJ_FEATURE_NAMES_06,
    'Gain_4Class': mean_imp_4c,
    'Gain_3Class': mean_imp_3c
})

df_imp_4c_sorted = df_imp_06.sort_values(by='Gain_4Class', ascending=True)
df_imp_3c_sorted = df_imp_06.sort_values(by='Gain_3Class', ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(15, 8.5), dpi=300)

# Left: 4-Class
axes[0].barh(df_imp_4c_sorted['Feature'], df_imp_4c_sorted['Gain_4Class'], color='#3182bd', edgecolor='black')
axes[0].set_title('4-Class Model: Feature Importance (Gain)', weight='bold')
axes[0].set_xlabel('Mean Relative Gain (24 Folds)')
axes[0].grid(True, linestyle='--', alpha=0.5)

# Right: 3-Class
axes[1].barh(df_imp_3c_sorted['Feature'], df_imp_3c_sorted['Gain_3Class'], color='#31a354', edgecolor='black')
axes[1].set_title('3-Class Grouped Model: Feature Importance (Gain)', weight='bold')
axes[1].set_xlabel('Mean Relative Gain (24 Folds)')
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
"""

# Assemble all cells
cells_data = [
    ("markdown", cell_0_md),
    ("markdown", cell_1_md),
    ("code", cell_2_code),
    ("markdown", cell_3_md),
    ("code", cell_4_code),
    ("markdown", cell_5_md),
    ("code", cell_6_code),
    ("markdown", cell_7_md),
    ("code", cell_8_code),
    ("markdown", cell_9_md),
    ("code", cell_10_code),
    ("markdown", cell_11_md),
    ("code", cell_12_code),
    ("markdown", cell_13_md),
    ("code", cell_14_code),
    ("markdown", cell_15_md),
    ("code", cell_16_code),
    ("markdown", cell_17_md),
    ("code", cell_18_code),
]

exec_namespace = {}

print("Executing and building 06_ml_model_final_features_xgboost.ipynb...")

for idx, (cell_type, content) in enumerate(cells_data):
    if cell_type == "markdown":
        nb.cells.append(new_markdown_cell(content))
    elif cell_type == "code":
        code_cell = new_code_cell(content)
        code_cell_idx = len([c for c in nb.cells if c.cell_type == 'code']) + 1
        print(f"Executing Code Cell {code_cell_idx} (nb index {idx})...", flush=True)
        
        stdout_capture = io.StringIO()
        plt.close('all')
        
        # Capture stdout
        with contextlib.redirect_stdout(stdout_capture):
            exec(content, exec_namespace)
        
        exec_output_str = stdout_capture.getvalue()
        
        # Add stdout output if present
        if exec_output_str:
            code_cell.outputs.append(nbformat.v4.new_output(
                output_type='stream',
                name='stdout',
                text=exec_output_str
            ))
            
        # Capture generated figures
        fig_nums = plt.get_fignums()
        for fignum in fig_nums:
            fig = plt.figure(fignum)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
            buf.seek(0)
            img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            plt.close(fig)
            
            code_cell.outputs.append(nbformat.v4.new_output(
                output_type='display_data',
                data={
                    "image/png": img_base64,
                    "text/plain": "<Figure size ...>"
                }
            ))
            
        code_cell.execution_count = code_cell_idx
        nb.cells.append(code_cell)
        print(" -> SUCCESS", flush=True)

out_nb_path = BASE_DIR / "06_ml_model_final_features_xgboost.ipynb"
with open(out_nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Successfully generated and executed 06_ml_model_final_features_xgboost.ipynb with all outputs!")
