import json
from pathlib import Path

nb_path = Path('04_ml_model_border_filtered_xgboost.ipynb')
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, cell in enumerate(nb['cells']):
    ctype = cell['cell_type']
    source = ''.join(cell['source'])
    first_line = source.strip().split('\n')[0] if source.strip() else 'EMPTY'
    print(f"Cell {i} [{ctype}]: {first_line[:80]}")
