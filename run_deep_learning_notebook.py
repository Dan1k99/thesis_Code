"""
Script to execute 06_deep_learning_spatiotemporal_convgru.ipynb cell-by-cell,
capturing stdout and matplotlib figures, and saving results back to the notebook JSON.
"""

import sys
import os
import json
import io
import contextlib
import base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run_notebook():
    nb_path = Path("06_deep_learning_spatiotemporal_convgru.ipynb")
    assert nb_path.exists(), f"Notebook {nb_path} does not exist!"
    
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
        
    print(f"[RUNNER] Executing {len(nb['cells'])} cells from {nb_path}...")
    
    exec_globals = {
        '__name__': '__main__',
        'Path': Path,
        'os': os,
        'sys': sys
    }
    
    code_counter = 1
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            code = "".join(cell['source'])
            print(f"\n--- Running Code Cell {code_counter} (Index {idx}) ---")
            
            stdout_capture = io.StringIO()
            cell['outputs'] = []
            
            plt.close('all')
            error_occurred = False
            
            try:
                with contextlib.redirect_stdout(stdout_capture):
                    exec(code, exec_globals)
            except Exception as e:
                error_occurred = True
                print(f"[ERROR in Cell {code_counter}]: {e}")
                import traceback
                traceback.print_exc()
                cell['outputs'].append({
                    "output_type": "error",
                    "ename": type(e).__name__,
                    "evalue": str(e),
                    "traceback": traceback.format_exc().split("\n")
                })
                
            stdout_text = stdout_capture.getvalue()
            if stdout_text:
                print(stdout_text, end="")
                cell['outputs'].append({
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in stdout_text.rstrip().split("\n")]
                })
                
            # Capture any figures created
            fig_nums = plt.get_fignums()
            for fig_num in fig_nums:
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                buf.seek(0)
                img_base64 = base64.b64encode(buf.read()).decode('utf-8')
                cell['outputs'].append({
                    "output_type": "display_data",
                    "data": {
                        "image/png": img_base64,
                        "text/plain": "<Figure size ...>"
                    },
                    "metadata": {}
                })
                plt.close(fig)
                
            cell['execution_count'] = code_counter
            code_counter += 1
            
            if error_occurred:
                print(f"[FAILED] Execution halted due to error in Cell {idx}.")
                break
                
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
        
    print(f"\n[COMPLETE] Successfully executed notebook and saved outputs to {nb_path}!")

if __name__ == "__main__":
    run_notebook()
