import nbformat

with open("01_ml_exploratory_data_analysis.ipynb", 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

for i, cell in enumerate(nb.cells):
    src = cell.source
    if "2026" in src or "SuperDove" in src:
        print(f"--- Cell {i} ({cell.cell_type}) ---")
        for line in src.split('\n'):
            if "2026" in line or "SuperDove" in line or "sensor" in line or "RapidEye" in line:
                print("  ", line)
