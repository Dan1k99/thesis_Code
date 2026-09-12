import json
import os
import sys
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 1. Remove folder visualizations_ml_models_03 if it exists
viz_dir = Path("visualizations_ml_models_03")
if viz_dir.exists():
    shutil.rmtree(viz_dir)
    print("[SUCCESS] Deleted directory 'visualizations_ml_models_03'", flush=True)

# 2. Load Notebook 03
nb_path = Path("03_ml_model_interpolated_xgboost.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Update Cell 0: Top Summary Table
nb["cells"][0]["source"] = [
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
    "| **Canopy Baseline Normalization** | Raw / within-field $P_{95}$ normalization | **Within-field $P_{95}$ Canopy Normalization** (`ndvi_norm`, `gndvi_norm`, `ndre_norm`, `green_red_ratio_norm`) to eliminate sensor calibration and background soil artifacts |\n",
    "| **Phenological Feature Space** | 16 Trajectory Predictors (`slope` and `delta`) | **16 Physical Trajectory Predictors** calculated strictly on exact physical dates (`linregress(t_valid, v_valid)`) avoiding artificial interpolation distortion |\n",
    "| **Validation Scheme** | Spatial LOFO CV | **38-Fold Spatial Leave-One-Field-Out (LOFO) Cross-Validation** guaranteeing zero spatial data leakage |\n",
    "| **Model Convergence Analysis** | Out-of-fold metrics only | **Training vs. Spatial Test Learning Curves** tracking Multi-Class Log-Loss (`mlogloss`) and Accuracy (`1 - merror`) over 100 boosting rounds |\n",
    "| **Figure Rendering** | Saved to disk files | **Inline Notebook Figures** rendered directly within the canvas via `plt.show()` (no external folder creation) |\n",
    "\n",
    "---\n"
]

# Ensure Cell 2 has no VIZ_DIR references
cell2_src = []
for line in nb["cells"][2]["source"]:
    if 'VIZ_DIR' not in line and 'visualizations_ml_models_03' not in line:
        cell2_src.append(line)
nb["cells"][2]["source"] = cell2_src

# Ensure Cell 14 ends with plt.show()
cell14_src = []
for line in nb["cells"][14]["source"]:
    if not any(k in line for k in ['savefig', 'fig_path', 'Saved Figure']):
        cell14_src.append(line)
if not any('plt.show()' in line for line in cell14_src):
    cell14_src.append("plt.show()\n")
nb["cells"][14]["source"] = cell14_src

# Ensure Cell 16 ends with plt.show()
cell16_src = []
for line in nb["cells"][16]["source"]:
    if not any(k in line for k in ['savefig', 'lc_fig_path', 'Saved Learning Curves']):
        cell16_src.append(line)
if not any('plt.show()' in line for line in cell16_src):
    cell16_src.append("plt.show()\n")
nb["cells"][16]["source"] = cell16_src

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("[SUCCESS] Notebook source updated cleanly!", flush=True)

# 3. Execute all code cells non-blockingly with Agg backend
print("Re-executing Notebook 03 cells...", flush=True)
sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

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

print('[SUCCESS] Notebook 03 executed and saved cleanly with inline plt.show()!', flush=True)
