import json
import os
import sys
from pathlib import Path

# Add Thesis venv packages
sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

nb_path = Path('03_ml_model_interpolated_xgboost.ipynb')
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f'Executing {len(nb["cells"])} notebook cells for Notebook 03 (Option 1)...', flush=True)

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
        try:
            # Capture stdout/outputs if needed
            exec(code, exec_globals)
            cell['execution_count'] = code_cell_idx
            code_cell_idx += 1
            print('DONE', flush=True)
        except Exception as e:
            print(f'ERROR: {e}', flush=True)
            raise e

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print('[SUCCESS] Notebook 03 executed cleanly and saved!', flush=True)
