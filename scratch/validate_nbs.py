import nbformat

for nb_file in ["01_ml_exploratory_data_analysis.ipynb", "03_ml_model_interpolated_xgboost.ipynb"]:
    with open(nb_file, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    print(f"Validated {nb_file}: {len(nb.cells)} cells. All valid JSON/nbformat.")
