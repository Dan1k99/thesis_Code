import os, glob
import numpy as np
import pandas as pd
from scipy.stats import linregress
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')

# 1. Ingest Data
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

# p95 Normalization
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

GRID_T_FORWARD = np.array([-56.0, -49.0, -42.0, -35.0, -28.0, -21.0, -14.0, 0.0])

# Feature extraction A: With Grid Interpolation (32 features)
def extract_interpolated(point_df, feature_cols):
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
            v_grid = np.interp(GRID_T_FORWARD, t_valid, v_valid)
            slope, _, _, _, _ = linregress(GRID_T_FORWARD, v_grid)
            stats_dict[f'{col}_slope'] = float(slope)
            stats_dict[f'{col}_delta'] = float(v_grid[-1] - v_grid[0])
            stats_dict[f'{col}_final_val'] = float(v_grid[-1])
            stats_dict[f'{col}_peak_val'] = float(np.max(v_grid))
        elif n_valid == 1:
            val_single = float(raw_vals[valid_mask][0])
            stats_dict[f'{col}_slope'] = 0.0
            stats_dict[f'{col}_delta'] = 0.0
            stats_dict[f'{col}_final_val'] = val_single
            stats_dict[f'{col}_peak_val'] = val_single
        else:
            stats_dict[f'{col}_slope'] = np.nan
            stats_dict[f'{col}_delta'] = np.nan
            stats_dict[f'{col}_final_val'] = np.nan
            stats_dict[f'{col}_peak_val'] = np.nan
    return stats_dict

# Feature extraction B: Raw Trajectory (No Interpolation, 16 features)
def extract_raw(point_df, feature_cols):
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
            stats_dict[f'{col}_slope'] = float(slope)
            stats_dict[f'{col}_delta'] = float(v_valid[-1] - v_valid[0])
        elif n_valid == 1:
            stats_dict[f'{col}_slope'] = 0.0
            stats_dict[f'{col}_delta'] = 0.0
        else:
            stats_dict[f'{col}_slope'] = np.nan
            stats_dict[f'{col}_delta'] = np.nan
    return stats_dict

# Build both datasets
rows_interp, rows_raw = [], []
for (field_id, pt_id), pt_group in df_long_norm.groupby(['Field_ID', 'Point_ID']):
    meta = {
        'Field_ID': field_id, 'Point_ID': pt_id,
        'Aleket_cnt': pt_group['Aleket_cnt'].iloc[0],
        'Aleket_grouped': pt_group['Aleket_grouped'].iloc[0]
    }
    r_int = meta.copy()
    r_int.update(extract_interpolated(pt_group, BASE_FEATURES))
    rows_interp.append(r_int)

    r_raw = meta.copy()
    r_raw.update(extract_raw(pt_group, BASE_FEATURES))
    rows_raw.append(r_raw)

df_interp = pd.DataFrame(rows_interp)
df_raw = pd.DataFrame(rows_raw)

def evaluate_config(df_data, feature_cols, use_weights, name):
    X = df_data[feature_cols].values
    y_4c = df_data['Aleket_cnt'].values
    y_3c = df_data['Aleket_grouped'].values
    groups = df_data['Field_ID'].values

    logo = LeaveOneGroupOut()
    oof_preds_4c = np.zeros(len(df_data), dtype=int)
    oof_preds_3c = np.zeros(len(df_data), dtype=int)

    for train_idx, test_idx in logo.split(X, y_4c, groups=groups):
        X_tr, y_tr_4c, y_tr_3c = X[train_idx], y_4c[train_idx], y_3c[train_idx]
        X_te = X[test_idx]

        w_4c = compute_sample_weight('balanced', y_tr_4c) if use_weights else None
        clf_4c = xgb.XGBClassifier(objective='multi:softprob', num_class=4, n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='mlogloss', n_jobs=-1)
        clf_4c.fit(X_tr, y_tr_4c, sample_weight=w_4c)
        oof_preds_4c[test_idx] = np.argmax(clf_4c.predict_proba(X_te), axis=1)

        w_3c = compute_sample_weight('balanced', y_tr_3c) if use_weights else None
        clf_3c = xgb.XGBClassifier(objective='multi:softprob', num_class=3, n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='mlogloss', n_jobs=-1)
        clf_3c.fit(X_tr, y_tr_3c, sample_weight=w_3c)
        oof_preds_3c[test_idx] = np.argmax(clf_3c.predict_proba(X_te), axis=1)

    acc_4c = accuracy_score(y_4c, oof_preds_4c)
    f1_4c = f1_score(y_4c, oof_preds_4c, average='macro')
    qwk_4c = cohen_kappa_score(y_4c, oof_preds_4c, weights='quadratic')

    acc_3c = accuracy_score(y_3c, oof_preds_3c)
    f1_3c = f1_score(y_3c, oof_preds_3c, average='macro')
    qwk_3c = cohen_kappa_score(y_3c, oof_preds_3c, weights='quadratic')

    print(f"=== {name} ===")
    print(f"4-Class: Accuracy={acc_4c*100:.2f}%, Macro F1={f1_4c:.4f}, QWK={qwk_4c:.4f}")
    print(f"3-Class: Accuracy={acc_3c*100:.2f}%, Macro F1={f1_3c:.4f}, QWK={qwk_3c:.4f}\n")

feat_interp = [c for c in df_interp.columns if c not in ['Field_ID', 'Point_ID', 'Aleket_cnt', 'Aleket_grouped']]
feat_raw = [c for c in df_raw.columns if c not in ['Field_ID', 'Point_ID', 'Aleket_cnt', 'Aleket_grouped']]

evaluate_config(df_interp, feat_interp, use_weights=True, name="1. Notebook 03 (Interpolation ON, Weights ON)")
evaluate_config(df_interp, feat_interp, use_weights=False, name="2. Test A (Interpolation ON, Weights OFF)")
evaluate_config(df_raw, feat_raw, use_weights=True, name="3. Test B (Interpolation OFF, Weights ON)")
evaluate_config(df_raw, feat_raw, use_weights=False, name="4. Notebook 02 Baseline (Interpolation OFF, Weights OFF)")
