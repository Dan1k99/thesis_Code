import json
import os
import sys
import shutil
from pathlib import Path

# 1. Delete folder visualizations_ml_models_03 if it exists
viz_dir = Path("visualizations_ml_models_03")
if viz_dir.exists():
    shutil.rmtree(viz_dir)
    print("[SUCCESS] Removed directory 'visualizations_ml_models_03'", flush=True)
else:
    print("[INFO] Directory 'visualizations_ml_models_03' does not exist", flush=True)

# 2. Update Notebook 03
nb_path = Path("03_ml_model_interpolated_xgboost.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 0: Top Markdown Summary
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

# Cell 2: Remove VIZ_DIR creation
cell2_code = "".join(nb["cells"][2]["source"])
cell2_code_new = cell2_code.replace('VIZ_DIR = "visualizations_ml_models_03"\n', '')
cell2_code_new = cell2_code_new.replace('os.makedirs(VIZ_DIR, exist_ok=True)\n', '')
nb["cells"][2]["source"] = [line + "\n" for line in cell2_code_new.split("\n")]
if nb["cells"][2]["source"][-1] == "\n":
    nb["cells"][2]["source"].pop()

# Cell 14: Confusion Matrices Plot -> use plt.show()
cell14_code = "".join(nb["cells"][14]["source"])
cell14_code_new = cell14_code.replace("fig_path = os.path.join(VIZ_DIR, 'fig10_option1_confusion_matrices.png')\nplt.savefig(fig_path, dpi=300)\nplt.close()\nprint(f\"Saved Figure to: {fig_path}\")", "plt.show()")
nb["cells"][14]["source"] = [line + "\n" for line in cell14_code_new.split("\n")]
if nb["cells"][14]["source"][-1] == "\n":
    nb["cells"][14]["source"].pop()

# Cell 16: Learning Curves Plot -> use plt.show()
cell16_code = "".join(nb["cells"][16]["source"])
cell16_code_new = cell16_code.replace("lc_fig_path = os.path.join(VIZ_DIR, 'fig11_train_test_learning_curves.png')\nplt.savefig(lc_fig_path, dpi=300)\nplt.close()\nprint(f\"Saved Learning Curves Figure to: {lc_fig_path}\")", "plt.show()")
nb["cells"][16]["source"] = [line + "\n" for line in cell16_code_new.split("\n")]
if nb["cells"][16]["source"][-1] == "\n":
    nb["cells"][16]["source"].pop()

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("[SUCCESS] Notebook 03 updated to use plt.show() and updated top summary!", flush=True)

# 3. Re-execute Notebook 03
print("Re-executing Notebook 03 cells to render inline figures...", flush=True)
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

print('[SUCCESS] All cells executed cleanly with inline figures!', flush=True)
