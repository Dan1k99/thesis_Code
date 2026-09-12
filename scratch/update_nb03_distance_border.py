import json
import os
import sys
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')

nb_path = Path("03_ml_model_interpolated_xgboost.ipynb")

cells = [
    # Cell 0: Top Markdown Title & Summary
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Notebook 03: Multi-Era Spatial LOFO XGBoost Pipeline\n",
            "\n",
            "This notebook implements the **Notebook 03 Machine Learning Pipeline** for multi-class broomrape (*Orobanche cumana*) severity classification across all three sampling eras (**Historical 2010–2012**, **2025**, and **2026**).\n",
            "\n",
            "---\n",
            "\n",
            "### 📝 Summary of Methodological Progression & Changes from Notebook 02:\n",
            "\n",
            "| Component | Baseline Pipeline (Notebook 02) | **Notebook 03 Machine Learning Pipeline** |\n",
            "| :--- | :--- | :--- |\n",
            "| **Multi-Era Data Integration** | Evaluated on single era or separate era subsets | **Unified Multi-Era Ingestion** consolidating all 38 independent spatial fields (62,279 rows across 11,523 unique ground points) |\n",
            "| **Spatial Border Distance Feature** | Not included | **`distance_from_border` Feature Added**: Integrates spatial proximity to field boundaries (meters) to capture edge-infestation gradients |\n",
            "| **Canopy Baseline Normalization** | Raw / within-field $P_{95}$ normalization | **Within-field $P_{95}$ Canopy Normalization** (`ndvi_norm`, `gndvi_norm`, `ndre_norm`, `green_red_ratio_norm`) to eliminate sensor calibration and background soil artifacts |\n",
            "| **Phenological Feature Space** | 16 Trajectory Predictors (`slope` and `delta`) | **17 Total Predictors**: 16 Physical Trajectory Predictors (`slope` + `delta` for 8 base features) + `distance_from_border` |\n",
            "| **Validation Scheme** | Spatial LOFO CV | **38-Fold Spatial Leave-One-Field-Out (LOFO) Cross-Validation** guaranteeing zero spatial data leakage |\n",
            "| **Model Convergence Analysis** | Out-of-fold metrics only | **Training vs. Spatial Test Learning Curves** tracking Multi-Class Log-Loss (`mlogloss`) and Accuracy (`1 - merror`) over 100 boosting rounds |\n",
            "| **Figure Rendering** | Saved to disk files | **Inline Notebook Figures** rendered directly within the canvas via `plt.show()` (no external folder creation) |\n",
            "\n",
            "---\n"
        ]
    },
    # Cell 1: Markdown Step 1
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 1: Environment Setup & Multi-Era Data Ingestion\n",
            "\n",
            "We load the required Python scientific computing, modeling, and plotting libraries, and ingest all long-format field sample datasets from `datasets/`.\n"
        ]
    },
    # Cell 2: Code Step 1
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import glob\n",
            "from pathlib import Path\n",
            "from typing import Dict, List, Tuple, Any\n",
            "\n",
            "# Ensure access to virtual environment packages\n",
            "sys.path.insert(0, r'c:\\users\\dani9\\pycharmprojects\\thesis\\.venv\\lib\\site-packages')\n",
            "\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "from scipy.stats import linregress\n",
            "import xgboost as xgb\n",
            "from sklearn.model_selection import LeaveOneGroupOut, GroupShuffleSplit\n",
            "from sklearn.metrics import (\n",
            "    accuracy_score, f1_score, cohen_kappa_score,\n",
            "    classification_report, confusion_matrix\n",
            ")\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "# Publication-grade visual parameters\n",
            "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
            "plt.rc('font', size=11, family='sans-serif')\n",
            "plt.rc('axes', titlesize=12, labelsize=11)\n",
            "plt.rc('figure', titlesize=13)\n",
            "\n",
            "# Output directory for tables\n",
            "CLEAN_TABLES_DIR = \"clean_tables\"\n",
            "os.makedirs(CLEAN_TABLES_DIR, exist_ok=True)\n",
            "\n",
            "# Ingest all multi-era long-format sample datasets\n",
            "eras = {\n",
            "    'Historical (2010-2012)': 'datasets/historical/sample_level/*.csv',\n",
            "    '2025 Fields': 'datasets/2025/sample_level/*.csv',\n",
            "    '2026 Fields': 'datasets/2026/sample_level/*.csv'\n",
            "}\n",
            "\n",
            "all_dfs = []\n",
            "for era_name, pattern in eras.items():\n",
            "    files = glob.glob(pattern)\n",
            "    print(f\"Loading {len(files)} fields from {era_name}...\")\n",
            "    for f in sorted(files):\n",
            "        df_field = pd.read_csv(f)\n",
            "        field_id = os.path.basename(f).replace('_long_features.csv', '')\n",
            "        df_field['Field_ID'] = field_id\n",
            "        df_field['Era'] = era_name\n",
            "        all_dfs.append(df_field)\n",
            "\n",
            "df_long = pd.concat(all_dfs, ignore_index=True)\n",
            "\n",
            "# Standardize Aleket ground-truth labels (0 to 3)\n",
            "df_long = df_long[df_long['Aleket_cnt'].isin([0, 1, 2, 3])].copy()\n",
            "df_long['Aleket_cnt'] = df_long['Aleket_cnt'].astype(int)\n",
            "df_long['Aleket_grouped'] = df_long['Aleket_cnt'].apply(lambda x: 2 if x >= 2 else x)\n",
            "\n",
            "print(f\"\\nTotal Ingested Rows: {len(df_long):,} across {df_long['Field_ID'].nunique()} independent fields.\")\n",
            "print(f\"Total Unique Physical Sample Points: {df_long.groupby(['Field_ID', 'Point_ID']).ngroups:,}\")\n",
            "print(df_long[['Field_ID', 'Era', 'image', 'Point_ID', 'distance_from_border', 'Aleket_cnt', 'Days_Before_Sample', 'ndvi', 'gndvi', 'ndre']].head(5))\n"
        ]
    },
    # Cell 3: Markdown Step 2
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 2: Within-Field Canopy Baseline Normalization ($P_{95}$)\n",
            "\n",
            "To prevent the model from learning absolute sensor calibration differences or varying field background soil brightness, we normalize `ndvi`, `gndvi`, `ndre`, and `green_red_ratio` relative to the **95th percentile canopy baseline** of each field-overpass.\n"
        ]
    },
    # Cell 4: Code Step 2
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def apply_within_field_p95_normalization(df_input: pd.DataFrame) -> pd.DataFrame:\n",
            "    \"\"\"\n",
            "    Normalizes spectral index values by the 95th percentile of each field-overpass scene.\n",
            "    \"\"\"\n",
            "    df_out = df_input.copy()\n",
            "    spectral_indices = ['ndvi', 'gndvi', 'ndre', 'green_red_ratio']\n",
            "    \n",
            "    for (field_id, date_val), group in df_out.groupby(['Field_ID', 'date']):\n",
            "        group_idx = group.index\n",
            "        for col in spectral_indices:\n",
            "            vals = group[col].values\n",
            "            valid_vals = vals[np.isfinite(vals)]\n",
            "            \n",
            "            if len(valid_vals) > 0:\n",
            "                p95 = np.percentile(valid_vals, 95)\n",
            "                if p95 > 1e-6:\n",
            "                    df_out.loc[group_idx, f'{col}_norm'] = vals / p95\n",
            "                else:\n",
            "                    df_out.loc[group_idx, f'{col}_norm'] = vals\n",
            "            else:\n",
            "                df_out.loc[group_idx, f'{col}_norm'] = np.nan\n",
            "                \n",
            "    return df_out\n",
            "\n",
            "df_long_norm = apply_within_field_p95_normalization(df_long)\n",
            "print(\"Canopy Baseline (P95) Normalization Complete.\")\n",
            "print(df_long_norm[['Field_ID', 'image', 'distance_from_border', 'ndvi', 'ndvi_norm', 'gndvi', 'gndvi_norm', 'ndre', 'ndre_norm']].head(5))\n"
        ]
    },
    # Cell 5: Markdown Step 3
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 3: Raw Physical Trajectory Feature Extraction & Spatial Border Proximity\n",
            "\n",
            "We extract exact linear temporal slopes (`linregress`) and net deltas on raw physical time coordinates, and integrate the `distance_from_border` spatial feature.\n"
        ]
    },
    # Cell 6: Code Step 3
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def extract_raw_trajectory_features(point_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:\n",
            "    \"\"\"\n",
            "    Calculates exact temporal slope and net delta for each feature on raw observation dates.\n",
            "    \"\"\"\n",
            "    pt_sorted = point_df.sort_values(by='Days_Before_Sample', ascending=False)\n",
            "    \n",
            "    raw_dbs = pt_sorted['Days_Before_Sample'].values.astype(float)\n",
            "    raw_t_forward = -1.0 * raw_dbs\n",
            "    \n",
            "    stats_dict = {}\n",
            "    \n",
            "    for col in feature_cols:\n",
            "        raw_vals = pt_sorted[col].values.astype(float)\n",
            "        \n",
            "        valid_mask = np.isfinite(raw_vals) & np.isfinite(raw_t_forward)\n",
            "        n_valid = np.sum(valid_mask)\n",
            "        \n",
            "        if n_valid >= 2:\n",
            "            t_valid = raw_t_forward[valid_mask]\n",
            "            v_valid = raw_vals[valid_mask]\n",
            "            \n",
            "            # 1. Trajectory Slope\n",
            "            slope, _, _, _, _ = linregress(t_valid, v_valid)\n",
            "            stats_dict[f'{col}_slope'] = float(slope)\n",
            "            \n",
            "            # 2. Net Delta\n",
            "            stats_dict[f'{col}_delta'] = float(v_valid[-1] - v_valid[0])\n",
            "        elif n_valid == 1:\n",
            "            stats_dict[f'{col}_slope'] = 0.0\n",
            "            stats_dict[f'{col}_delta'] = 0.0\n",
            "        else:\n",
            "            stats_dict[f'{col}_slope'] = np.nan\n",
            "            stats_dict[f'{col}_delta'] = np.nan\n",
            "            \n",
            "    return stats_dict\n",
            "\n",
            "BASE_FEATURES = [\n",
            "    'ndvi_norm', 'gndvi_norm', 'ndre_norm', 'green_red_ratio_norm',\n",
            "    'ndvi_std', 'entropy', 'homogeneity', 'asm'\n",
            "]\n",
            "\n",
            "print(\"Extracting physical trajectory features and distance_from_border per sample point...\")\n",
            "wide_records_03 = []\n",
            "\n",
            "for (field_id, pt_id), pt_group in df_long_norm.groupby(['Field_ID', 'Point_ID']):\n",
            "    era = pt_group['Era'].iloc[0]\n",
            "    lat = pt_group['lat'].iloc[0]\n",
            "    lon = pt_group['long'].iloc[0]\n",
            "    dist_border = pt_group['distance_from_border'].iloc[0]\n",
            "    aleket_cnt = pt_group['Aleket_cnt'].iloc[0]\n",
            "    aleket_grp = pt_group['Aleket_grouped'].iloc[0]\n",
            "    \n",
            "    row_data = {\n",
            "        'Sample_ID': f\"{field_id}_{pt_id}\",\n",
            "        'Field_ID': field_id,\n",
            "        'Point_ID': pt_id,\n",
            "        'Era': era,\n",
            "        'lat': lat,\n",
            "        'long': lon,\n",
            "        'distance_from_border': float(dist_border),\n",
            "        'Aleket_cnt': aleket_cnt,\n",
            "        'Aleket_grouped': aleket_grp\n",
            "    }\n",
            "    \n",
            "    traj_stats = extract_raw_trajectory_features(pt_group, BASE_FEATURES)\n",
            "    row_data.update(traj_stats)\n",
            "    wide_records_03.append(row_data)\n",
            "\n",
            "df_wide_03 = pd.DataFrame(wide_records_03)\n",
            "print(f\"Assembly Complete: {df_wide_03.shape[0]:,} ground points x {df_wide_03.shape[1]} columns.\")\n"
        ]
    },
    # Cell 7: Markdown Step 4
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 4: Wide Modeling Matrix Assembly & Export\n",
            "\n",
            "We validate the 17 predictor columns (16 trajectory features + `distance_from_border`) and export the modeling matrix to `clean_tables/multi_era_trajectory_features_interpolated_wide.csv`.\n"
        ]
    },
    # Cell 8: Code Step 4
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "TRAJ_FEATURE_NAMES_03 = [\n",
            "    c for c in df_wide_03.columns \n",
            "    if any(c.endswith(sfx) for sfx in ['_slope', '_delta'])\n",
            "] + ['distance_from_border']\n",
            "\n",
            "print(\"=\" * 75)\n",
            "print(f\"NOTEBOOK 03 FEATURE SPACE ({len(TRAJ_FEATURE_NAMES_03)} Total Predictors):\")\n",
            "print(\"=\" * 75)\n",
            "for i, f_name in enumerate(TRAJ_FEATURE_NAMES_03, 1):\n",
            "    print(f\"  {i:2d}. {f_name}\")\n",
            "\n",
            "print(\"\\nSample Point Distribution by Era:\")\n",
            "print(df_wide_03['Era'].value_counts())\n",
            "\n",
            "# Save modeling matrix\n",
            "out_wide_03_path = os.path.join(CLEAN_TABLES_DIR, \"multi_era_trajectory_features_interpolated_wide.csv\")\n",
            "df_wide_03.to_csv(out_wide_03_path, index=False)\n",
            "print(f\"\\nSaved modeling matrix to: {out_wide_03_path}\")\n"
        ]
    },
    # Cell 9: Markdown Step 5
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 5: Spatial Leave-One-Field-Out (LOFO) Cross-Validation\n",
            "\n",
            "We execute **38-Fold Spatial Leave-One-Field-Out (LOFO)** cross-validation on 17 predictors across all 38 fields.\n"
        ]
    },
    # Cell 10: Code Step 5
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "logo = LeaveOneGroupOut()\n",
            "groups = df_wide_03['Field_ID'].values\n",
            "X = df_wide_03[TRAJ_FEATURE_NAMES_03].values\n",
            "y_4c = df_wide_03['Aleket_cnt'].values\n",
            "y_3c = df_wide_03['Aleket_grouped'].values\n",
            "\n",
            "oof_probs_4c = np.zeros((len(df_wide_03), 4))\n",
            "oof_preds_4c = np.zeros(len(df_wide_03), dtype=int)\n",
            "\n",
            "oof_probs_3c = np.zeros((len(df_wide_03), 3))\n",
            "oof_preds_3c = np.zeros(len(df_wide_03), dtype=int)\n",
            "\n",
            "feature_importances_4c = []\n",
            "\n",
            "print(f\"Initiating 38-Fold Spatial LOFO loop across {len(np.unique(groups))} fields...\")\n",
            "\n",
            "for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y_4c, groups=groups), start=1):\n",
            "    X_train, y_train_4c = X[train_idx], y_4c[train_idx]\n",
            "    X_test, y_test_4c = X[test_idx], y_4c[test_idx]\n",
            "    \n",
            "    y_train_3c = y_3c[train_idx]\n",
            "    y_test_3c = y_3c[test_idx]\n",
            "    \n",
            "    # 1. 4-Class Model\n",
            "    clf_4c = xgb.XGBClassifier(\n",
            "        objective='multi:softprob',\n",
            "        num_class=4,\n",
            "        n_estimators=100,\n",
            "        max_depth=4,\n",
            "        learning_rate=0.05,\n",
            "        subsample=0.8,\n",
            "        colsample_bytree=0.8,\n",
            "        random_state=42,\n",
            "        eval_metric='mlogloss',\n",
            "        n_jobs=-1\n",
            "    )\n",
            "    clf_4c.fit(X_train, y_train_4c)\n",
            "    \n",
            "    probs_4c = clf_4c.predict_proba(X_test)\n",
            "    oof_probs_4c[test_idx] = probs_4c\n",
            "    oof_preds_4c[test_idx] = np.argmax(probs_4c, axis=1)\n",
            "    feature_importances_4c.append(clf_4c.feature_importances_)\n",
            "    \n",
            "    # 2. 3-Class Grouped Model\n",
            "    clf_3c = xgb.XGBClassifier(\n",
            "        objective='multi:softprob',\n",
            "        num_class=3,\n",
            "        n_estimators=100,\n",
            "        max_depth=4,\n",
            "        learning_rate=0.05,\n",
            "        subsample=0.8,\n",
            "        colsample_bytree=0.8,\n",
            "        random_state=42,\n",
            "        eval_metric='mlogloss',\n",
            "        n_jobs=-1\n",
            "    )\n",
            "    clf_3c.fit(X_train, y_train_3c)\n",
            "    \n",
            "    probs_3c = clf_3c.predict_proba(X_test)\n",
            "    oof_probs_3c[test_idx] = probs_3c\n",
            "    oof_preds_3c[test_idx] = np.argmax(probs_3c, axis=1)\n",
            "\n",
            "print(\"Spatial LOFO Cross-Validation Complete for all 38 folds.\")\n",
            "\n",
            "# Assemble Out-Of-Fold predictions\n",
            "df_oof_03 = df_wide_03[['Sample_ID', 'Field_ID', 'Point_ID', 'Era', 'lat', 'long', 'distance_from_border', 'Aleket_cnt', 'Aleket_grouped']].copy()\n",
            "for c in range(4):\n",
            "    df_oof_03[f'prob_class_{c}'] = oof_probs_4c[:, c]\n",
            "df_oof_03['pred_class_4c'] = oof_preds_4c\n",
            "\n",
            "for c in range(3):\n",
            "    df_oof_03[f'prob_grouped_{c}'] = oof_probs_3c[:, c]\n",
            "df_oof_03['pred_class_3c'] = oof_preds_3c\n",
            "\n",
            "oof_03_path = os.path.join(CLEAN_TABLES_DIR, \"xgboost_lofo_oof_predictions_03.csv\")\n",
            "df_oof_03.to_csv(oof_03_path, index=False)\n",
            "print(f\"Saved Out-Of-Fold Predictions to: {oof_03_path}\")\n"
        ]
    },
    # Cell 11: Markdown Step 6
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 6: Multi-Class Evaluation & Stratified Analysis\n",
            "\n",
            "We calculate global classification metrics (Accuracy, Macro F1, Weighted F1, Quadratic Weighted Kappa) and classification reports.\n"
        ]
    },
    # Cell 12: Code Step 6
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "acc_4c = accuracy_score(y_4c, oof_preds_4c)\n",
            "f1_macro_4c = f1_score(y_4c, oof_preds_4c, average='macro')\n",
            "f1_weighted_4c = f1_score(y_4c, oof_preds_4c, average='weighted')\n",
            "qwk_4c = cohen_kappa_score(y_4c, oof_preds_4c, weights='quadratic')\n",
            "\n",
            "acc_3c = accuracy_score(y_3c, oof_preds_3c)\n",
            "f1_macro_3c = f1_score(y_3c, oof_preds_3c, average='macro')\n",
            "f1_weighted_3c = f1_score(y_3c, oof_preds_3c, average='weighted')\n",
            "qwk_3c = cohen_kappa_score(y_3c, oof_preds_3c, weights='quadratic')\n",
            "\n",
            "print(\"=\" * 75)\n",
            "print(\"GLOBAL OUT-OF-FOLD PERFORMANCE METRICS (17 Features with distance_from_border):\")\n",
            "print(\"=\" * 75)\n",
            "print(f\"4-Class Severity Model : Acc = {acc_4c*100:5.2f}% | Macro F1 = {f1_macro_4c:.4f} | Weighted F1 = {f1_weighted_4c:.4f} | QWK = {qwk_4c:.4f}\")\n",
            "print(f\"3-Class Grouped Model  : Acc = {acc_3c*100:5.2f}% | Macro F1 = {f1_macro_3c:.4f} | Weighted F1 = {f1_weighted_3c:.4f} | QWK = {qwk_3c:.4f}\")\n",
            "print(\"=\" * 75)\n",
            "\n",
            "print(\"\\n--- 4-Class Classification Report ---\")\n",
            "print(classification_report(y_4c, oof_preds_4c, target_names=['0 (Healthy)', '1 (Low)', '2 (Moderate)', '3 (Severe)']))\n",
            "\n",
            "print(\"\\n--- 3-Class Classification Report ---\")\n",
            "print(classification_report(y_3c, oof_preds_3c, target_names=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)']))\n"
        ]
    },
    # Cell 13: Markdown Step 7
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 7: Inline Dual Confusion Matrices\n",
            "\n",
            "We display publication-grade 4-class and 3-class confusion matrices directly inline in the notebook canvas using `plt.show()`.\n"
        ]
    },
    # Cell 14: Code Step 7
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)\n",
            "\n",
            "cm_4c = confusion_matrix(y_4c, oof_preds_4c)\n",
            "sns.heatmap(cm_4c, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False,\n",
            "            xticklabels=['0', '1', '2', '3'], yticklabels=['0', '1', '2', '3'])\n",
            "axes[0].set_title(f'4-Class Confusion Matrix\\n(Acc={acc_4c*100:.1f}%, QWK={qwk_4c:.3f})', weight='bold')\n",
            "axes[0].set_xlabel('Predicted Severity Count')\n",
            "axes[0].set_ylabel('True Ground Truth Severity Count')\n",
            "\n",
            "cm_3c = confusion_matrix(y_3c, oof_preds_3c)\n",
            "sns.heatmap(cm_3c, annot=True, fmt='d', cmap='Greens', ax=axes[1], cbar=False,\n",
            "            xticklabels=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)'],\n",
            "            yticklabels=['0 (Healthy)', '1 (Low)', '2+ (Mod/Sev)'])\n",
            "axes[1].set_title(f'3-Class Grouped Confusion Matrix\\n(Acc={acc_3c*100:.1f}%, QWK={qwk_3c:.3f})', weight='bold')\n",
            "axes[1].set_xlabel('Predicted Grouped Category')\n",
            "axes[1].set_ylabel('True Grouped Category')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()\n"
        ]
    },
    # Cell 15: Markdown Step 8
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 8: Training & Spatial Test Learning Curves (Loss & Accuracy Over Iterations)\n",
            "\n",
            "We track multi-class log-loss (`mlogloss`) and classification accuracy (`1 - merror`) across 100 boosting rounds on independent spatial training vs. spatial test holdout fields to monitor convergence and overfitting.\n"
        ]
    },
    # Cell 16: Code Step 8
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Perform spatial 80/20 train/test split by Field_ID\n",
            "gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)\n",
            "train_idx, test_idx = next(gss.split(X, y_3c, groups=groups))\n",
            "\n",
            "X_tr, y_tr = X[train_idx], y_3c[train_idx]\n",
            "X_te, y_te = X[test_idx], y_3c[test_idx]\n",
            "\n",
            "# Train XGBoost tracking log-loss and classification error per round\n",
            "eval_model = xgb.XGBClassifier(\n",
            "    objective='multi:softprob',\n",
            "    num_class=3,\n",
            "    n_estimators=100,\n",
            "    max_depth=4,\n",
            "    learning_rate=0.05,\n",
            "    subsample=0.8,\n",
            "    colsample_bytree=0.8,\n",
            "    random_state=42,\n",
            "    eval_metric=['mlogloss', 'merror'],\n",
            "    n_jobs=-1\n",
            ")\n",
            "\n",
            "eval_model.fit(\n",
            "    X_tr, y_tr,\n",
            "    eval_set=[(X_tr, y_tr), (X_te, y_te)],\n",
            "    verbose=False\n",
            ")\n",
            "\n",
            "results = eval_model.evals_result()\n",
            "epochs = len(results['validation_0']['mlogloss'])\n",
            "x_axis = range(1, epochs + 1)\n",
            "\n",
            "train_loss = results['validation_0']['mlogloss']\n",
            "test_loss = results['validation_1']['mlogloss']\n",
            "\n",
            "train_acc = [1.0 - err for err in results['validation_0']['merror']]\n",
            "test_acc = [1.0 - err for err in results['validation_1']['merror']]\n",
            "\n",
            "# Generate publication-quality figure inline\n",
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)\n",
            "\n",
            "# Left Plot: Multiclass Log-Loss\n",
            "axes[0].plot(x_axis, train_loss, label='Train Log-Loss', color='#1f77b4', linewidth=2)\n",
            "axes[0].plot(x_axis, test_loss, label='Spatial Test Log-Loss', color='#d62728', linewidth=2, linestyle='--')\n",
            "axes[0].set_title('Multi-Class Log-Loss over Boosting Rounds', weight='bold')\n",
            "axes[0].set_xlabel('Boosting Iterations (Trees)')\n",
            "axes[0].set_ylabel('Multiclass Log-Loss')\n",
            "axes[0].grid(True, linestyle='--', alpha=0.5)\n",
            "axes[0].legend(loc='upper right')\n",
            "min_test_loss = min(test_loss)\n",
            "min_iter = test_loss.index(min_test_loss) + 1\n",
            "axes[0].annotate(f'Min Test Loss: {min_test_loss:.4f} (Round {min_iter})', \n",
            "                 xy=(min_iter, min_test_loss),\n",
            "                 xytext=(min_iter + 5, min_test_loss + 0.05),\n",
            "                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))\n",
            "\n",
            "# Right Plot: Classification Accuracy\n",
            "axes[1].plot(x_axis, [a * 100 for a in train_acc], label='Train Accuracy', color='#2ca02c', linewidth=2)\n",
            "axes[1].plot(x_axis, [a * 100 for a in test_acc], label='Spatial Test Accuracy', color='#ff7f0e', linewidth=2, linestyle='--')\n",
            "axes[1].set_title('Classification Accuracy (%) over Boosting Rounds', weight='bold')\n",
            "axes[1].set_xlabel('Boosting Iterations (Trees)')\n",
            "axes[1].set_ylabel('Accuracy (%)')\n",
            "axes[1].grid(True, linestyle='--', alpha=0.5)\n",
            "axes[1].legend(loc='lower right')\n",
            "max_test_acc = max(test_acc) * 100\n",
            "max_acc_iter = test_acc.index(max(test_acc)) + 1\n",
            "axes[1].annotate(f'Peak Test Acc: {max_test_acc:.1f}% (Round {max_acc_iter})', \n",
            "                 xy=(max_acc_iter, max_test_acc),\n",
            "                 xytext=(max_acc_iter - 35, max_test_acc - 5),\n",
            "                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()\n"
        ]
    }
]

nb = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("[SUCCESS] Rebuilt Notebook 03 with distance_from_border feature and 17 predictors!", flush=True)

# Execute cells non-blockingly
exec_globals = {
    '__name__': '__main__',
    'sys': sys,
    'os': os,
    'Path': Path
}

code_cell_idx = 1
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        code = ''.join(cell['source'])
        print(f'Running Cell {idx}...', end=' ', flush=True)
        exec(code, exec_globals)
        cell['execution_count'] = code_cell_idx
        code_cell_idx += 1
        print('DONE', flush=True)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print('[SUCCESS] Notebook 03 updated and executed cleanly!', flush=True)
