import json

with open("04_ml_model_border_filtered_xgboost.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        output_types = [o.get('output_type') for o in cell.get('outputs', [])]
        print(f"Cell {i} outputs count: {len(cell.get('outputs', []))}, types: {output_types}")
