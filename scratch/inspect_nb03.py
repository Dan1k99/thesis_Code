import os
import sys
import json
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

nb_path = "03_ml_model_interpolated_xgboost.ipynb"

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# Let's inspect the cells in nb
for idx, cell in enumerate(nb.cells):
    print(f"Cell {idx} ({cell.cell_type}): {cell.source[:60]}...")
