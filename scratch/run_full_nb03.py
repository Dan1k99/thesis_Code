import os
import sys
import io
import base64
import json
from pathlib import Path
import contextlib

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat

nb_path = "03_ml_model_interpolated_xgboost.ipynb"

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

exec_globals = {
    '__name__': '__main__',
    'sys': sys,
    'os': os,
    'Path': Path,
    'np': np,
    'pd': pd,
    'plt': plt,
}

code_cell_idx = 1

for idx, cell in enumerate(nb.cells):
    if cell.cell_type == 'code':
        code = cell.source
        print(f"Executing Code Cell {code_cell_idx} (nb index {idx})...", flush=True)
        
        stdout_buf = io.StringIO()
        cell.outputs = []
        
        # Clear any prior plots
        plt.close('all')
        
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(code, exec_globals)
            
            stdout_str = stdout_buf.getvalue()
            if stdout_str:
                cell.outputs.append(nbformat.v4.new_output(
                    output_type='stream',
                    name='stdout',
                    text=stdout_str
                ))
            
            # Check if any matplotlib figures were created
            fig_nums = plt.get_fignums()
            for fignum in fig_nums:
                fig = plt.figure(fignum)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format='png', dpi=300, bbox_inches='tight')
                img_buf.seek(0)
                img_b64 = base64.b64encode(img_buf.getvalue()).decode('utf-8')
                cell.outputs.append(nbformat.v4.new_output(
                    output_type='display_data',
                    data={
                        'image/png': img_b64,
                        'text/plain': '<Figure size ...>'
                    }
                ))
                plt.close(fig)
                
            cell.execution_count = code_cell_idx
            code_cell_idx += 1
            print(" -> SUCCESS", flush=True)
        except Exception as e:
            print(f" -> ERROR: {e}", flush=True)
            import traceback
            traceback.print_exc()
            sys.exit(1)

with open(nb_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print("03_ml_model_interpolated_xgboost.ipynb executed and saved with all outputs!")
