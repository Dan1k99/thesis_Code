import nbformat

with open("01_ml_exploratory_data_analysis.ipynb", 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# Update Cell 0
nb.cells[0].source = nb.cells[0].source.replace(
    "3. **2026 Season**: PlanetScope SuperDove 8-band constellation imagery (~3m resolution, high-frequency revisits).",
    "3. **2026 Season**: PlanetScope constellation imagery (~3m resolution, high-frequency revisits)."
)

# Update Cell 3
nb.cells[3].source = nb.cells[3].source.replace(
    "'2026 Fields': {\n        'path': DATASETS_DIR / \"2026\" / \"sample_level\",\n        'color': '#f46d43',\n        'sensor': 'SuperDove (8-band)'\n    }",
    "'2026 Fields': {\n        'path': DATASETS_DIR / \"2026\" / \"sample_level\",\n        'color': '#f46d43',\n        'sensor': 'PlanetScope (~3m)'\n    }"
)

# Update Cell 4
nb.cells[4].source = nb.cells[4].source.replace(
    "whereas PlanetScope SuperDove constellations in 2025–2026 provide near-daily revisits",
    "whereas PlanetScope constellations in 2025–2026 provide near-daily revisits"
)

with open("01_ml_exploratory_data_analysis.ipynb", 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print("Updated 01_ml_exploratory_data_analysis.ipynb successfully.")
