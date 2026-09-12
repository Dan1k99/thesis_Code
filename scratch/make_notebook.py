import json
from pathlib import Path

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Multi-Temporal Field Index Visualizer GUI\n",
    "\n",
    "Interactive tool for visualizing multi-temporal 2D spatial heatmap changes of spectral indices (**NDVI**, **GNDVI**, **NDRE**, **Green/Red Ratio**) across agricultural fields.\n",
    "\n",
    "### Features:\n",
    "- **Dual Data Engine**: Direct **GeoTIFF satellite rasters** via `rasterio.mask` and automatic fallback to **point/pixel CSV interpolation** using `scipy.interpolate.griddata`.\n",
    "- **Field-by-Field Min-Max Normalization**: Locked across all dates for optimal dynamic contrast across the growing season.\n",
    "- **8-Panel Chronological Grid**: 2 rows x 4 columns with chronological date sampling, unified colorbar, and field boundary vector overlays.\n",
    "- **Publication Standards**: Minimum 300 DPI (`dpi=300`), metric `EPSG:32636` alignment, and descriptive statistical text on canvas."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "%load_ext autoreload\n",
    "%autoreload 2\n",
    "\n",
    "import matplotlib.pyplot as plt\n",
    "from IPython.display import display\n",
    "from field_index_visualizer import (\n",
    "    FieldCatalog,\n",
    "    MultiTemporalVisualizer,\n",
    "    create_visualizer_gui,\n",
    "    ERA_HISTORICAL,\n",
    "    ERA_2025,\n",
    "    ERA_2026,\n",
    "    INDEX_NDVI,\n",
    "    INDEX_GNDVI,\n",
    "    INDEX_NDRE,\n",
    "    INDEX_GREEN_RED,\n",
    ")\n",
    "\n",
    "print(\"Visualizer modules successfully imported!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. In-Notebook Interactive Widget GUI\n",
    "\n",
    "Use the dropdown controls below to explore fields across eras directly inside the notebook. The plot dynamically updates on selection."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "gui = create_visualizer_gui()\n",
    "display(gui)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Launch Standalone Web Application (Browser GUI)\n",
    "\n",
    "You can launch the full-screen web application. It runs on a local URL (`http://127.0.0.1:8080`) and automatically opens in your browser."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from app import launch_web_server\n",
    "\n",
    "# Launch local web server and open in browser\n",
    "# You can also run 'python app.py' in your terminal\n",
    "web_server = launch_web_server(port=8080, open_browser=True)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Programmatic Export (300 DPI Publication Quality)\n",
    "\n",
    "You can also programmatically generate and save figures for academic papers or thesis presentations."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "catalog = FieldCatalog()\n",
    "visualizer = MultiTemporalVisualizer(catalog=catalog)\n",
    "\n",
    "# Example 1: 2025 Field NDVI (GeoTIFF raster extraction)\n",
    "fig_2025 = visualizer.plot_field(\n",
    "    era=ERA_2025,\n",
    "    field_name=\"Gonen_2025\",\n",
    "    index_name=INDEX_NDVI,\n",
    "    normalization_mode=\"field_min_max\",\n",
    "    data_source=\"auto\",\n",
    "    save_path=\"scratch/gonen_2025_ndvi_300dpi.png\",\n",
    ")\n",
    "plt.show()\n",
    "\n",
    "# Example 2: Green/Red Ratio Chlorosis Tracking\n",
    "fig_gr = visualizer.plot_field(\n",
    "    era=ERA_2025,\n",
    "    field_name=\"Gonen_2025\",\n",
    "    index_name=INDEX_GREEN_RED,\n",
    "    normalization_mode=\"field_min_max\",\n",
    "    data_source=\"auto\",\n",
    "    save_path=\"scratch/gonen_2025_gr_ratio_300dpi.png\",\n",
    ")\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

output_path = Path("multi_temporal_field_visualizer.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)
print(f"Notebook written to {output_path.resolve()}")
