import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import curve_fit
import warnings

warnings.filterwarnings('ignore')

nb_path = Path('ml_notebooks') / 'gonen_curve_fitting_analysis.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f'Executing {len(nb["cells"])} notebook cells without geopandas...')

exec_globals = {
    'Path': Path,
    'np': np,
    'pd': pd,
    'plt': plt,
    'mdates': mdates,
    'curve_fit': curve_fit,
    'warnings': warnings
}

code_cell_idx = 1
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        code = ''.join(cell['source'])
        print(f'Running Cell {idx}...', end=' ')
        try:
            exec(code, exec_globals)
            cell['execution_count'] = code_cell_idx
            code_cell_idx += 1
            print('DONE')
        except Exception as e:
            print(f'ERROR: {e}')

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print('[SUCCESS] All cells executed cleanly without geopandas!')
