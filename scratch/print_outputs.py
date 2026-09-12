import json

with open("04_ml_model_border_filtered_xgboost.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for i in [2, 8, 10, 12]:
    cell = nb['cells'][i]
    print(f"=== CELL {i} STDOUT ===")
    for o in cell.get('outputs', []):
        if o.get('output_type') == 'stream':
            print(''.join(o.get('text', [])))
