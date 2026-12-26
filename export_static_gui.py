"""
Static Web GUI Exporter for Netlify Deployment (`netlify_gui/`).

Exports the Multi-Temporal Field Index Visualizer (`app.py` / `field_index_visualizer.py`)
into a 100% self-contained static web application suitable for Netlify CDN hosting:
  - `netlify_gui/index.html`                  : Interactive HTML5 Canvas dark-mode web app
  - `netlify_gui/data/catalog.json`           : Eras, fields, indices, RdYlGn LUT, scale ranges
  - `netlify_gui/data/meta/<field>.json`      : Per-field UTM 36N polygon, sample date & Aleket 3x3 patches
  - `netlify_gui/data/rasters/<field>__<idx>.json` : Compact lossless raster bundles per field & index

Adheres strictly to Geospatial CRS Hygiene (EPSG:32636), Scientific Reproducibility (seed=42),
and Academic Visualization Standards (RdYlGn colormap, publication 300 DPI PNG export).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
from PIL import Image

from field_index_visualizer import (
    ALEKET_SEVERITY_COLORS,
    BASE_DIR,
    FIXED_SCALE_RANGES,
    INDEX_STRESS_COMPOSITE,
    SUPPORTED_ERAS,
    SUPPORTED_INDICES,
    FieldCatalog,
    MultiTemporalVisualizer,
    RasterLoader,
)

np.random.seed(42)

OUT_DIR: Path = BASE_DIR / "netlify_gui"
DATA_DIR: Path = OUT_DIR / "data"
META_DIR: Path = DATA_DIR / "meta"
RASTERS_DIR: Path = DATA_DIR / "rasters"
UDM_CLEAR_THRESHOLD: float = 80.0

MULTISEASON_FIELD_SHORT_NAMES: Dict[str, str] = {
    "Monitor_GDD714_Broomrape_2025-06-05": "Havat_gadash_25",
    "Broomrape_Sampling_Gonen_2025-06-30": "Gonen_2025",
    "Havat_mataim_7.7.2025": "Havat_mataim_7.7.2025",
    "rimonim_100725": "rimonim_100725",
    "manara_160725": "manara_160725",
    "gonen_maagar_220725": "gonen_maagar_220725",
    "Kfar_sald_shaked_east_240725": "Kfar_sald_shaked_east_240725",
    "Shamir_har_100725": "Shamir_har_100725",
    "Sasa_7_3.8.25": "Sasa_7_3.8.25",
    "hazorea_100825": "hazorea_100825",
    "TZ_airport_N_270526": "TZ_airport_N_270526",
    "TZ_airport_S_280526": "TZ_airport_S_280526",
    "Eden_280526": "Eden_280526",
    "TZ_4_5_310526": "TZ_4_5_310526",
}


def slugify(text: str) -> str:
    """Creates a URL-safe, filesystem-safe identifier slug."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


def build_rdylgn_lut() -> List[List[int]]:
    """Extracts the exact 256-entry RGB lookup table from Matplotlib's RdYlGn colormap."""
    cmap = matplotlib.colormaps["RdYlGn"]
    vals = np.linspace(0.0, 1.0, 256)
    rgba = (cmap(vals)[:, :3] * 255.0).round().astype(np.uint8)
    return rgba.tolist()


def encode_scalar_grid_uint16(grid: np.ndarray, raw_min: float, raw_max: float) -> str:
    """
    Quantizes a 2D float raster into uint16 little-endian base64 bytes.
    0 represents NaN (transparent); 1..65535 maps linearly to [raw_min, raw_max].

    Parameters
    ----------
    grid : np.ndarray
        2D float array of shape (H, W).
    raw_min : float
        Minimum finite value across the field-index series.
    raw_max : float
        Maximum finite value across the field-index series.

    Returns
    -------
    str
        Base64-encoded little-endian uint16 byte buffer.
    """
    h, w = grid.shape
    out = np.zeros((h, w), dtype="<u2")
    valid = np.isfinite(grid)
    if np.any(valid):
        span = max(raw_max - raw_min, 1e-9)
        scaled = np.clip((grid[valid] - raw_min) / span, 0.0, 1.0)
        out[valid] = np.round(scaled * 65534.0).astype("<u2") + 1
    return base64.b64encode(out.tobytes()).decode("ascii")


def encode_rgb_png_data_uri(rgb_arr: np.ndarray) -> str:
    """
    Encodes a float [0, 1] RGB grid of shape (H, W, 3) with NaNs as a compact
    lossless RGBA PNG data URI (transparent where NaN).

    Parameters
    ----------
    rgb_arr : np.ndarray
        3D float array of shape (H, W, 3) in [0, 1] with NaN outside the polygon.

    Returns
    -------
    str
        Base64 PNG string (without data URI prefix to keep JSON compact).
    """
    h, w, _ = rgb_arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = np.isfinite(rgb_arr[:, :, 0]) & np.isfinite(rgb_arr[:, :, 1]) & np.isfinite(rgb_arr[:, :, 2])
    rgb_clean = np.where(np.isfinite(rgb_arr), np.clip(rgb_arr, 0.0, 1.0), 0.0)
    rgba[:, :, :3] = np.round(rgb_clean * 255.0).astype(np.uint8)
    rgba[:, :, 3] = np.where(valid, 255, 0).astype(np.uint8)

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_polygon_lines(poly_geom: Any) -> List[List[List[float]]]:
    """Extracts UTM Zone 36N polygon exterior coordinates rounded to 0.1 m."""
    lines: List[List[List[float]]] = []
    if poly_geom is None:
        return lines
    geoms = [poly_geom] if poly_geom.geom_type == "Polygon" else list(poly_geom.geoms)
    for geom in geoms:
        xe, ye = geom.exterior.xy
        ring = [[round(float(x), 1), round(float(y), 1)] for x, y in zip(xe, ye)]
        lines.append(ring)
    return lines


def build_static_html() -> str:
    """Generates the standalone HTML/CSS/JS public web application."""
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multi-Temporal Field Index Visualizer</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0b0f19;
            --bg-secondary: #111827;
            --bg-card: #1f2937;
            --bg-card-hover: #283548;
            --border-color: #374151;
            --border-active: #10b981;
            --text-primary: #f9fafb;
            --text-secondary: #9ca3af;
            --text-muted: #6b7280;
            --accent-green: #10b981;
            --accent-green-hover: #059669;
            --accent-yellow: #f59e0b;
            --accent-red: #ef4444;
            --accent-blue: #3b82f6;
            --radius-md: 10px;
            --radius-lg: 14px;
            --shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5), 0 8px 10px -6px rgba(0, 0, 0, 0.4);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
        }

        header {
            background: linear-gradient(180deg, #111827 0%, rgba(17, 24, 39, 0.95) 100%);
            border-bottom: 1px solid var(--border-color);
            padding: 16px 32px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            position: sticky;
            top: 0;
            z-index: 50;
            backdrop-filter: blur(8px);
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .brand-icon {
            width: 38px;
            height: 38px;
            background: linear-gradient(135deg, #10b981 0%, #047857 100%);
            border-radius: var(--radius-md);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            box-shadow: 0 0 15px rgba(16, 185, 129, 0.4);
        }

        .brand-title h1 {
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #f9fafb, #9ca3af);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .brand-title p {
            font-size: 0.8rem;
            color: var(--text-secondary);
        }

        .header-badges {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .badge-live {
            background-color: rgba(16, 185, 129, 0.15);
            color: var(--accent-green);
            border: 1px solid rgba(16, 185, 129, 0.3);
        }

        .badge-live::before {
            content: "";
            width: 7px;
            height: 7px;
            background-color: var(--accent-green);
            border-radius: 50%;
            box-shadow: 0 0 8px var(--accent-green);
            animation: pulse 2s infinite;
        }

        .badge-crs {
            background-color: rgba(59, 130, 246, 0.15);
            color: var(--accent-blue);
            border: 1px solid rgba(59, 130, 246, 0.3);
            font-family: 'JetBrains Mono', monospace;
        }

        @keyframes pulse {
            0% { transform: scale(0.95); opacity: 0.8; }
            50% { transform: scale(1.2); opacity: 1; }
            100% { transform: scale(0.95); opacity: 0.8; }
        }

        main {
            flex: 1;
            padding: 24px 32px;
            display: grid;
            grid-template-columns: 360px 1fr;
            gap: 28px;
            max-width: 1920px;
            margin: 0 auto;
            width: 100%;
        }

        @media (max-width: 1080px) {
            main {
                grid-template-columns: 1fr;
                padding: 16px;
            }
        }

        .controls-card {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 20px;
            box-shadow: var(--shadow);
            height: fit-content;
        }

        .card-header {
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .card-header h2 {
            font-size: 0.98rem;
            font-weight: 600;
            color: var(--text-primary);
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .form-group {
            display: flex;
            flex-direction: column;
            gap: 7px;
        }

        label {
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        select {
            width: 100%;
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 10px 14px;
            font-family: inherit;
            font-size: 0.9rem;
            color: var(--text-primary);
            outline: none;
            transition: all 0.2s ease;
            cursor: pointer;
        }

        select:focus {
            border-color: var(--accent-green);
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
        }

        .index-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px;
        }

        .index-option {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 10px 12px;
            cursor: pointer;
            transition: all 0.2s ease;
            display: flex;
            flex-direction: column;
            gap: 2px;
        }

        .index-option:hover {
            background-color: var(--bg-card-hover);
            border-color: #4b5563;
        }

        .index-option.active {
            background-color: rgba(16, 185, 129, 0.12);
            border-color: var(--accent-green);
            box-shadow: 0 0 0 1px var(--accent-green);
        }

        .index-option .index-code {
            font-size: 0.95rem;
            font-weight: 700;
            color: var(--text-primary);
        }

        .index-option .index-desc {
            font-size: 0.72rem;
            color: var(--text-muted);
        }

        .index-option.full-width {
            grid-column: span 2;
        }

        .season-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 6px;
        }

        .season-pill {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 8px 6px;
            cursor: pointer;
            transition: all 0.18s ease;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 2px;
            color: var(--text-primary);
            font-family: inherit;
        }

        .season-pill:hover {
            background-color: var(--bg-card-hover);
            border-color: #6b7280;
        }

        .season-pill .season-yr {
            font-size: 0.88rem;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
        }

        .season-pill .season-tag {
            font-size: 0.64rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }

        .season-pill .season-crop {
            font-size: 0.68rem;
            font-weight: 600;
            color: #d1d5db;
            max-width: 100%;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            margin-top: 1px;
        }

        .season-pill.active.is-survey .season-crop {
            color: #6ee7b7;
        }

        .season-pill.active.is-prior .season-crop {
            color: #fde68a;
        }

        .crop-sub-note {
            font-size: 0.72rem;
            color: var(--text-secondary);
            margin-top: 2px;
        }

        .season-pill.active.is-survey {
            background-color: rgba(16, 185, 129, 0.16);
            border-color: var(--accent-green);
            box-shadow: 0 0 0 1px var(--accent-green);
        }

        .season-pill.active.is-survey .season-tag {
            color: var(--accent-green);
        }

        .season-pill.active.is-prior {
            background-color: rgba(245, 158, 11, 0.16);
            border-color: var(--accent-yellow);
            box-shadow: 0 0 0 1px var(--accent-yellow);
        }

        .season-pill.active.is-prior .season-yr,
        .season-pill.active.is-prior .season-tag {
            color: #fbbf24;
        }

        .badge-multiseason {
            background-color: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }

        .aleket-ref-note {
            font-size: 0.72rem;
            color: #fbbf24;
            line-height: 1.35;
            margin-top: 4px;
            display: none;
        }

        .aleket-ref-note.visible {
            display: block;
        }

        .season-banner-chip {
            display: none;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 9999px;
            font-size: 0.72rem;
            font-weight: 600;
            background-color: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }

        .season-banner-chip.visible {
            display: inline-flex;
        }

        .btn-aleket {
            width: 100%;
            background-color: var(--bg-card);
            color: var(--text-primary);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 11px 14px;
            font-size: 0.88rem;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: space-between;
            transition: all 0.2s ease;
        }

        .btn-aleket:hover {
            background-color: var(--bg-card-hover);
            border-color: #6b7280;
        }

        .btn-aleket.active {
            background-color: rgba(245, 158, 11, 0.15);
            border-color: var(--accent-yellow);
            box-shadow: 0 0 0 1px var(--accent-yellow);
            color: #fbbf24;
        }

        .aleket-legend {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 6px;
            margin-top: 6px;
        }

        .aleket-pill {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 5px;
            padding: 5px 6px;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 600;
            background-color: rgba(31, 41, 55, 0.8);
            border: 1px solid var(--border-color);
            font-family: 'JetBrains Mono', monospace;
        }

        .swatch {
            width: 10px;
            height: 10px;
            border-radius: 2px;
            display: inline-block;
        }

        .swatch-green { background-color: #22c55e; border: 1px solid #14532d; }
        .swatch-orange { background-color: #f97316; border: 1px solid #7c2d12; }
        .swatch-red { background-color: #ef4444; border: 1px solid #7f1d1d; }

        .btn-render {
            width: 100%;
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: #ffffff;
            border: none;
            border-radius: var(--radius-md);
            padding: 14px 20px;
            font-size: 0.95rem;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            transition: all 0.2s ease;
            box-shadow: 0 4px 15px rgba(16, 185, 129, 0.35);
            margin-top: 4px;
        }

        .btn-render:hover {
            background: linear-gradient(135deg, #059669 0%, #047857 100%);
            box-shadow: 0 6px 20px rgba(16, 185, 129, 0.45);
            transform: translateY(-1px);
        }

        .btn-download {
            width: 100%;
            background-color: var(--bg-card);
            color: var(--text-secondary);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 11px 16px;
            font-size: 0.88rem;
            font-weight: 500;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            transition: all 0.2s ease;
        }

        .btn-download:hover {
            background-color: var(--bg-card-hover);
            color: var(--text-primary);
            border-color: #6b7280;
        }

        .display-area {
            display: flex;
            flex-direction: column;
            gap: 24px;
            min-width: 0;
        }

        .metrics-banner {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            padding: 18px 24px;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 16px;
            box-shadow: var(--shadow);
        }

        .metric-item {
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .metric-item .metric-label {
            font-size: 0.74rem;
            color: var(--text-muted);
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.05em;
        }

        .metric-item .metric-val {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--text-primary);
            font-family: 'JetBrains Mono', monospace;
            word-break: break-word;
        }

        .image-card {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            padding: 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 460px;
            position: relative;
            box-shadow: var(--shadow);
            overflow: hidden;
        }

        .canvas-toolbar {
            width: 100%;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 12px;
        }

        .hover-readout {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            color: var(--text-secondary);
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 5px 12px;
        }

        .btn-zoom {
            background-color: var(--bg-card);
            color: var(--text-secondary);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 5px 12px;
            font-size: 0.78rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .btn-zoom:hover {
            color: var(--text-primary);
            border-color: var(--accent-green);
        }

        #heatmap-canvas {
            max-width: 100%;
            height: auto;
            border-radius: var(--radius-md);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
            cursor: crosshair;
            background: #ffffff;
        }

        .loader-overlay {
            position: absolute;
            inset: 0;
            background: rgba(11, 15, 25, 0.85);
            backdrop-filter: blur(4px);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 16px;
            z-index: 10;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.2s ease;
        }

        .loader-overlay.active {
            opacity: 1;
            pointer-events: all;
        }

        .spinner {
            width: 44px;
            height: 44px;
            border: 4px solid rgba(16, 185, 129, 0.2);
            border-top-color: var(--accent-green);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        .loader-text {
            font-size: 0.92rem;
            color: var(--text-secondary);
            font-weight: 500;
        }

        .table-card {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            padding: 24px;
            box-shadow: var(--shadow);
            display: flex;
            flex-direction: column;
            gap: 14px;
        }

        .table-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 14px;
        }

        .table-title {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .table-title h3 {
            font-size: 1.02rem;
            font-weight: 600;
            color: var(--text-primary);
        }

        .table-subtitle {
            font-size: 0.82rem;
            color: var(--text-secondary);
            line-height: 1.4;
        }

        .table-responsive {
            overflow-x: auto;
        }

        .data-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
            text-align: left;
        }

        .data-table th {
            background-color: var(--bg-card);
            color: var(--text-secondary);
            padding: 12px 16px;
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            border-bottom: 1px solid var(--border-color);
        }

        .data-table td {
            padding: 12px 16px;
            border-bottom: 1px solid rgba(55, 65, 81, 0.4);
            color: var(--text-primary);
        }

        .data-table tbody tr:hover {
            background-color: rgba(31, 41, 55, 0.6);
        }

        .data-table .metric-mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.88rem;
        }

        .badge-panel {
            background-color: rgba(16, 185, 129, 0.2);
            color: var(--accent-green);
            border: 1px solid rgba(16, 185, 129, 0.4);
            font-weight: 700;
            padding: 3px 8px;
            border-radius: 6px;
            font-family: 'JetBrains Mono', monospace;
        }

        .badge-dbs {
            background-color: rgba(55, 65, 81, 0.8);
            color: #d1d5db;
            padding: 3px 8px;
            border-radius: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
        }

        .badge-dbs-zero {
            background-color: rgba(245, 158, 11, 0.2);
            color: var(--accent-yellow);
            border: 1px solid rgba(245, 158, 11, 0.4);
            padding: 3px 8px;
            border-radius: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 0.8rem;
        }

        .badge-source {
            background-color: rgba(107, 114, 128, 0.2);
            color: #9ca3af;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 0.78rem;
        }

        .table-empty {
            text-align: center;
            padding: 28px 16px !important;
            color: var(--text-muted);
            font-style: italic;
        }

        /* Fullscreen Modal */
        .modal-backdrop {
            position: fixed;
            inset: 0;
            background: rgba(5, 8, 15, 0.92);
            z-index: 1000;
            display: none;
            align-items: center;
            justify-content: center;
            padding: 24px;
            cursor: zoom-out;
        }

        .modal-backdrop.open {
            display: flex;
        }

        .modal-backdrop img {
            max-width: 96vw;
            max-height: 94vh;
            border-radius: 10px;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.8);
        }

        footer {
            margin-top: auto;
            border-top: 1px solid var(--border-color);
            padding: 16px 32px;
            text-align: center;
            color: var(--text-muted);
            font-size: 0.8rem;
        }
    </style>
</head>
<body>
    <header>
        <div class="brand">
            <div class="brand-icon">🌱</div>
            <div class="brand-title">
                <h1>Multi-Temporal Field Index Visualizer</h1>
                <p>Interactive Remote Sensing Canopy Analysis • Egyptian Broomrape (Aleket) Research</p>
            </div>
        </div>
        <div class="header-badges">
            <span class="badge badge-live">Public Web GUI</span>
            <span class="badge badge-multiseason">5-Year History (2020–2025)</span>
            <span class="badge badge-crs">CRS: EPSG:32636</span>
        </div>
    </header>

    <main>
        <aside class="controls-card">
            <div class="card-header">
                <h2><span>⚙️</span> Selection Parameters</h2>
            </div>

            <div class="form-group">
                <label for="era-select">Observation Era / Year</label>
                <select id="era-select" onchange="onEraChanged()"></select>
            </div>

            <div class="form-group">
                <label for="field-select">Field ID / Boundary (<span id="field-count">0</span> available)</label>
                <select id="field-select" onchange="onFieldChanged()"></select>
            </div>

            <div class="form-group" id="season-group" style="display: none;">
                <label>Season View (Survey + 5 Prior Years)</label>
                <div class="season-grid" id="season-pills"></div>
            </div>

            <div class="form-group">
                <label>Spectral Index &amp; Composite</label>
                <div class="index-grid">
                    <div class="index-option active" data-index="NDVI" onclick="selectIndex('NDVI')">
                        <span class="index-code">NDVI</span>
                        <span class="index-desc">Canopy Vigor</span>
                    </div>
                    <div class="index-option" data-index="GNDVI" onclick="selectIndex('GNDVI')">
                        <span class="index-code">GNDVI</span>
                        <span class="index-desc">Chlorophyll</span>
                    </div>
                    <div class="index-option" data-index="Green/Red" onclick="selectIndex('Green/Red')">
                        <span class="index-code">Green/Red</span>
                        <span class="index-desc">Chlorosis Shift</span>
                    </div>
                    <div class="index-option" data-index="NDVI_norm" onclick="selectIndex('NDVI_norm')">
                        <span class="index-code">NDVI_norm</span>
                        <span class="index-desc">P95 Baseline Norm</span>
                    </div>
                    <div class="index-option full-width" data-index="Stress_Composite" onclick="selectIndex('Stress_Composite')">
                        <span class="index-code">🌈 Stress Composite — RGB (R=Red, G=Green, B=Blue)</span>
                        <span class="index-desc">Normalized True-Color Red, Green &amp; Blue Bands</span>
                    </div>
                </div>
            </div>

            <div class="form-group">
                <label id="aleket-section-label">Ground-Truth Aleket Overlay</label>
                <button type="button" id="btn-aleket" class="btn-aleket" onclick="toggleAleketPatches()">
                    <span id="aleket-btn-text">🎯 Show Aleket Patches (3&times;3)</span>
                    <span id="aleket-status-badge" style="font-size: 0.75rem; opacity: 0.85;">OFF</span>
                </button>
                <div class="aleket-legend">
                    <div class="aleket-pill" title="Severity 0 (Healthy)">
                        <span class="swatch swatch-green"></span>
                        <span>0: <span id="aleket-cnt-0">0</span></span>
                    </div>
                    <div class="aleket-pill" title="Severity 1 (Mild)">
                        <span class="swatch swatch-orange"></span>
                        <span>1: <span id="aleket-cnt-1">0</span></span>
                    </div>
                    <div class="aleket-pill" title="Severity 2+3 (Moderate/Severe)">
                        <span class="swatch swatch-red"></span>
                        <span>2+3: <span id="aleket-cnt-23">0</span></span>
                    </div>
                </div>
                <div id="aleket-ref-note" class="aleket-ref-note">
                    Unlabeled historical season — patches shown are optional reference locations from the field's labeled survey year.
                </div>
            </div>

            <div class="form-group">
                <label for="norm-select">Color Normalization</label>
                <select id="norm-select" onchange="redrawCurrent()">
                    <option value="field_min_max" selected>Field Min-Max (Locked Across Dates)</option>
                    <option value="fixed_scientific">Fixed Scientific Scale</option>
                </select>
            </div>

            <button class="btn-render" onclick="loadAndRender()">
                <span>⚡</span> Render All Spatial Heatmaps
            </button>
            <button class="btn-download" onclick="downloadPlot()">
                <span>📥</span> Download 300 DPI Publication Figure
            </button>
        </aside>

        <section class="display-area">
            <div class="metrics-banner">
                <div class="metric-item">
                    <span class="metric-label">Active Field</span>
                    <span class="metric-val" id="metric-field">-</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label" id="metric-crop-label">Crop / Plant</span>
                    <span class="metric-val" id="metric-crop" style="color: #10b981;">-</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label" id="metric-sample-label">Ground-Truth Sample Date</span>
                    <span class="metric-val" id="metric-sample-date" style="color: #f59e0b;">-</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label" id="metric-window-label">60-Day Window (0 &le; DBS &le; 60)</span>
                    <span class="metric-val" id="metric-window" style="color: #3b82f6;">-</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Selected Index</span>
                    <span class="metric-val" id="metric-index">NDVI</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Grid &amp; Colormap</span>
                    <span class="metric-val" id="metric-grid" style="color: #10b981;">RdYlGn Grid</span>
                </div>
            </div>

            <div class="image-card">
                <div class="canvas-toolbar">
                    <div class="hover-readout" id="hover-readout">Hover over any panel to inspect pixel value &amp; UTM 36N coordinates</div>
                    <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                        <span id="season-banner-chip" class="season-banner-chip"></span>
                        <button class="btn-zoom" onclick="openFullscreen()">🔍 Fullscreen View</button>
                    </div>
                </div>
                <div class="loader-overlay" id="loader">
                    <div class="spinner"></div>
                    <div class="loader-text">Loading multi-temporal spatial grids...</div>
                </div>
                <canvas id="heatmap-canvas"></canvas>
            </div>

            <div class="table-card">
                <div class="table-header">
                    <div class="table-title">
                        <span class="brand-icon" style="width: 28px; height: 28px; font-size: 14px;">📋</span>
                        <h3>All Multi-Temporal Observation Records</h3>
                    </div>
                    <span class="badge badge-live" style="font-size: 0.72rem;">Strict Temporal Filter: 0 &le; DBS &le; 60 days</span>
                </div>
                <p class="table-subtitle" id="table-subtitle">Loading temporal observation timeline...</p>
                <div class="table-responsive">
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th>Subplot Panel</th>
                                <th>Acquisition Date</th>
                                <th>Days Before Sample (DBS)</th>
                                <th>Canopy Mean (&mu;)</th>
                                <th>Valid Pixels (n)</th>
                                <th>Data Engine</th>
                            </tr>
                        </thead>
                        <tbody id="observation-tbody">
                            <tr>
                                <td colspan="6" class="table-empty">Loading observation records...</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </section>
    </main>

    <div class="modal-backdrop" id="fullscreen-modal" onclick="closeFullscreen()">
        <img id="fullscreen-img" src="" alt="Fullscreen Spatial Heatmap">
    </div>

    <footer>
        Multi-Temporal Field Index Visualizer • Geospatial Remote Sensing Pipeline • UTM Zone 36N (EPSG:32636)
    </footer>

    <script>
        let catalogData = null;
        let selectedIndex = "NDVI";
        let selectedSeasonYear = null; // null = primary labeled survey season; integer = prior historical season
        let showAleket = false;
        let currentMeta = null;
        let currentBundle = null;
        let currentLayout = null;
        let decodedCache = new Map();
        let metaCache = new Map();
        let rasterCache = new Map();

        const ALEKET_STYLES = [
            { fill: "rgba(34, 197, 94, 0.68)", edge: "#14532d", solid: "#22c55e", label: "Severity 0: Green" },
            { fill: "rgba(249, 115, 22, 0.68)", edge: "#7c2d12", solid: "#f97316", label: "Severity 1: Orange" },
            { fill: "rgba(239, 68, 68, 0.68)", edge: "#7f1d1d", solid: "#ef4444", label: "Severity 2+3: Red" }
        ];

        function slugify(str) {
            return str.replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "");
        }

        function decodeBase64Uint16(b64) {
            const binStr = atob(b64);
            const len = binStr.length;
            const bytes = new Uint8Array(len);
            for (let i = 0; i < len; i++) {
                bytes[i] = binStr.charCodeAt(i);
            }
            return new Uint16Array(bytes.buffer);
        }

        function loadImageFromBase64Png(b64) {
            return new Promise((resolve, reject) => {
                const img = new Image();
                img.onload = () => resolve(img);
                img.onerror = reject;
                img.src = "data:image/png;base64," + b64;
            });
        }

        async function initApp() {
            try {
                const res = await fetch("data/catalog.json");
                catalogData = await res.json();

                const eraSelect = document.getElementById("era-select");
                eraSelect.innerHTML = "";
                catalogData.eras.forEach(era => {
                    const opt = document.createElement("option");
                    opt.value = era;
                    opt.textContent = era;
                    if (era === "2025") opt.selected = true;
                    eraSelect.appendChild(opt);
                });

                onEraChanged();
            } catch (err) {
                console.error("Failed to load catalog:", err);
                document.getElementById("table-subtitle").textContent = "Error loading catalog.json.";
            }
        }

        function onEraChanged() {
            const era = document.getElementById("era-select").value;
            const fields = catalogData.fields_by_era[era] || [];
            const fieldSelect = document.getElementById("field-select");
            document.getElementById("field-count").textContent = fields.length;

            fieldSelect.innerHTML = "";
            fields.forEach(f => {
                const opt = document.createElement("option");
                opt.value = f;
                opt.textContent = f;
                fieldSelect.appendChild(opt);
            });

            if (fields.length > 0) fieldSelect.value = fields[0];
            onFieldChanged();
        }

        function renderSeasonPills(era, field) {
            const group = document.getElementById("season-group");
            const container = document.getElementById("season-pills");
            const mapKey = `${slugify(era)}__${slugify(field)}`;
            const priorYears = (catalogData.multiseason_by_field && catalogData.multiseason_by_field[mapKey]) || [];
            const cropMap = (catalogData.crop_by_field_season && catalogData.crop_by_field_season[mapKey]) || {};

            if (!priorYears.length) {
                group.style.display = "none";
                container.innerHTML = "";
                selectedSeasonYear = null;
                return;
            }

            const surveyYear = parseInt(era, 10);
            group.style.display = "flex";
            container.innerHTML = "";

            // Primary labeled survey season pill
            const surveyBtn = document.createElement("button");
            surveyBtn.type = "button";
            surveyBtn.className = "season-pill is-survey" + (selectedSeasonYear === null ? " active" : "");
            surveyBtn.title = `${era} Survey Season: Tomato (Confirmed Ground-Truth)`;
            surveyBtn.innerHTML = `<span class="season-yr">${era} ★</span><span class="season-tag">Survey</span><span class="season-crop">Tomato</span>`;
            surveyBtn.onclick = () => selectSeasonYear(null);
            container.appendChild(surveyBtn);

            // 5 consecutive prior unlabeled seasons (t-1 .. t-5)
            priorYears.forEach(yr => {
                const lag = !isNaN(surveyYear) ? `t-${surveyYear - yr}` : "Prior";
                const cInfo = cropMap[String(yr)] || null;
                const shortCrop = cInfo ? cInfo.short : "Unknown";
                const fullTooltip = cInfo
                    ? `${yr} (${lag}): ${cInfo.en}${cInfo.he ? " (" + cInfo.he + ")" : ""}${cInfo.conf !== null && cInfo.conf !== undefined ? " • " + cInfo.conf + "% MOAG AI" : ""}`
                    : `${yr} (${lag}): Prior Season`;
                const btn = document.createElement("button");
                btn.type = "button";
                btn.className = "season-pill is-prior" + (selectedSeasonYear === yr ? " active" : "");
                btn.title = fullTooltip;
                btn.innerHTML = `<span class="season-yr">${yr}</span><span class="season-tag">${lag}</span><span class="season-crop">${shortCrop}</span>`;
                btn.onclick = () => selectSeasonYear(yr);
                container.appendChild(btn);
            });
        }

        function selectSeasonYear(yr) {
            selectedSeasonYear = yr;
            const era = document.getElementById("era-select").value;
            const field = document.getElementById("field-select").value;
            renderSeasonPills(era, field);
            loadAndRender();
        }

        function onFieldChanged() {
            const era = document.getElementById("era-select").value;
            const field = document.getElementById("field-select").value;
            selectedSeasonYear = null;
            renderSeasonPills(era, field);
            document.getElementById("metric-field").textContent = field || "None";
            document.getElementById("metric-index").textContent = selectedIndex;
            loadAndRender();
        }

        function selectIndex(idx) {
            selectedIndex = idx;
            document.querySelectorAll(".index-option").forEach(el => {
                el.classList.toggle("active", el.getAttribute("data-index") === idx);
            });
            document.getElementById("metric-index").textContent = selectedIndex;
            loadAndRender();
        }

        function toggleAleketPatches() {
            showAleket = !showAleket;
            const btn = document.getElementById("btn-aleket");
            const badge = document.getElementById("aleket-status-badge");
            btn.classList.toggle("active", showAleket);
            badge.textContent = showAleket ? "ON" : "OFF";
            redrawCurrent();
        }

        function resolveFieldSlug(era, field, seasonYear) {
            if (seasonYear !== null && seasonYear !== undefined) {
                return `multiseason_${seasonYear}__${slugify(field)}`;
            }
            return `${slugify(era)}__${slugify(field)}`;
        }

        async function fetchFieldMeta(era, field, seasonYear) {
            const key = resolveFieldSlug(era, field, seasonYear);
            if (metaCache.has(key)) return metaCache.get(key);
            const res = await fetch(`data/meta/${key}.json`);
            if (!res.ok) throw new Error(`Missing metadata for ${field} (${seasonYear || era})`);
            const data = await res.json();
            metaCache.set(key, data);
            return data;
        }

        async function fetchRasterBundle(era, field, indexName, seasonYear) {
            const fieldKey = resolveFieldSlug(era, field, seasonYear);
            const key = `${fieldKey}__${slugify(indexName)}`;
            if (rasterCache.has(key)) return rasterCache.get(key);
            const res = await fetch(`data/rasters/${key}.json`);
            if (!res.ok) throw new Error(`Missing raster bundle for ${field} (${seasonYear || era}, ${indexName})`);
            const data = await res.json();

            // Pre-decode grids once and cache
            if (data.is_stress) {
                for (const sc of data.scenes) {
                    if (sc.png_minmax) sc._imgMinMax = await loadImageFromBase64Png(sc.png_minmax);
                    if (sc.png_p95) sc._imgP95 = await loadImageFromBase64Png(sc.png_p95);
                }
            } else {
                for (const sc of data.scenes) {
                    sc._u16 = decodeBase64Uint16(sc.b64);
                }
            }

            rasterCache.set(key, data);
            return data;
        }

        async function loadAndRender() {
            const era = document.getElementById("era-select").value;
            const field = document.getElementById("field-select").value;
            if (!field) return;

            const loader = document.getElementById("loader");
            loader.classList.add("active");

            try {
                const [meta, bundle] = await Promise.all([
                    fetchFieldMeta(era, field, selectedSeasonYear),
                    fetchRasterBundle(era, field, selectedIndex, selectedSeasonYear)
                ]);
                currentMeta = meta;
                currentBundle = bundle;

                updateMetricsAndTable(meta, bundle);
                redrawCurrent();
            } catch (err) {
                console.error(err);
                document.getElementById("table-subtitle").textContent = "Failed to load field data: " + err.message;
            } finally {
                loader.classList.remove("active");
            }
        }

        function updateMetricsAndTable(meta, bundle) {
            const isHist = Boolean(meta.is_historical_season);
            const crop = meta.crop_info || null;

            document.getElementById("metric-field").textContent = isHist
                ? `${meta.field} (${meta.season_year})`
                : meta.field;

            const cropLabelEl = document.getElementById("metric-crop-label");
            const cropValEl = document.getElementById("metric-crop");
            if (crop && crop.is_ground_truth) {
                cropLabelEl.textContent = "Crop (Ground-Truth Survey)";
                cropValEl.textContent = `🍅 ${crop.crop_en}${crop.crop_he ? " (" + crop.crop_he + ")" : ""}`;
                cropValEl.style.color = "#10b981";
                cropValEl.title = "Confirmed Tomato from field ground-truth survey";
            } else if (crop && crop.crop_en) {
                const confTxt = (crop.conf_pct !== null && crop.conf_pct !== undefined) ? ` • ${crop.conf_pct}%` : "";
                const hostTag = crop.is_broomrape_host ? " [Host]" : "";
                cropLabelEl.textContent = `Crop (MOAG AI${hostTag})`;
                cropValEl.textContent = `🌱 ${crop.crop_en}${confTxt}`;
                cropValEl.style.color = crop.is_broomrape_host ? "#fbbf24" : "#60a5fa";
                const extra = [
                    crop.crop_he ? `Hebrew: ${crop.crop_he}` : "",
                    crop.cycle_dates ? `Cycle: ${crop.cycle_dates}` : "",
                    crop.secondary_crop ? `Other cycle: ${crop.secondary_crop}` : "",
                    crop.split_parcels ? `Secondary parcel: ${crop.split_parcels}` : "",
                ].filter(Boolean).join(" | ");
                cropValEl.title = extra || "Israel Ministry of Agriculture (MOAG) remote-sensing crop classification";
            } else {
                cropLabelEl.textContent = "Crop / Plant";
                cropValEl.textContent = isHist ? "Unknown" : "🍅 Tomato";
                cropValEl.style.color = isHist ? "#9ca3af" : "#10b981";
                cropValEl.title = "";
            }

            document.getElementById("metric-sample-label").textContent = isHist
                ? `Seasonal Anchor (${meta.lag_label || "Prior"} • No Labels)`
                : "Ground-Truth Sample Date";
            document.getElementById("metric-sample-date").textContent = meta.sample_date || "Unspecified";
            document.getElementById("metric-window-label").textContent = isHist
                ? `56-Day Prior Window (0 ≤ DBS ≤ 56)`
                : `60-Day Window (0 ≤ DBS ≤ 60)`;
            document.getElementById("metric-window").textContent =
                (meta.window_start && meta.sample_date && meta.sample_date !== "Unspecified")
                    ? `${meta.window_start} → ${meta.sample_date}`
                    : "Unspecified";

            const cmapLabel = bundle.is_stress ? "True-Color RGB (R:Red, G:Green, B:Blue)" : "RdYlGn";
            document.getElementById("metric-grid").textContent = `${cmapLabel} (${bundle.scenes.length} Scenes)`;

            const chip = document.getElementById("season-banner-chip");
            const aleketSecLabel = document.getElementById("aleket-section-label");
            const aleketBtnText = document.getElementById("aleket-btn-text");
            const aleketRefNote = document.getElementById("aleket-ref-note");

            if (isHist) {
                const cropChipPart = (crop && crop.crop_en)
                    ? ` • Crop: ${crop.crop_en}${crop.conf_pct != null ? " (" + crop.conf_pct + "% MOAG)" : ""}`
                    : "";
                chip.textContent = `⏳ Prior Season ${meta.season_year} (${meta.lag_label})${cropChipPart} • Unlabeled`;
                chip.classList.add("visible");
                aleketSecLabel.textContent = `Reference ${meta.survey_era} Aleket Overlay`;
                aleketBtnText.textContent = `🎯 Overlay ${meta.survey_era} Patches (Ref)`;
                aleketRefNote.textContent = `No ground-truth labels in ${meta.season_year} — patches are optional reference locations from the ${meta.survey_era} survey.`;
                aleketRefNote.classList.add("visible");
            } else {
                chip.classList.remove("visible");
                aleketSecLabel.textContent = "Ground-Truth Aleket Overlay";
                aleketBtnText.textContent = "🎯 Show Aleket Patches (3×3)";
                aleketRefNote.classList.remove("visible");
            }

            if (meta.aleket_summary) {
                document.getElementById("aleket-cnt-0").textContent = meta.aleket_summary.sev_0 || 0;
                document.getElementById("aleket-cnt-1").textContent = meta.aleket_summary.sev_1 || 0;
                document.getElementById("aleket-cnt-23").textContent = meta.aleket_summary.sev_2_3 || 0;
            }

            const subtitle = document.getElementById("table-subtitle");
            const noteSuffix = bundle.note ? ` • ${bundle.note}` : "";
            if (isHist) {
                const cropDesc = (crop && crop.crop_en)
                    ? ` MOAG crop classification: ${crop.crop_en}${crop.crop_he ? " (" + crop.crop_he + ")" : ""}${crop.conf_pct != null ? " (" + crop.conf_pct + "% conf)" : ""}${crop.secondary_crop ? "; other season cycle: " + crop.secondary_crop : ""}.`
                    : "";
                subtitle.textContent = `Showing ${bundle.scenes.length} unlabeled PlanetScope scenes for ${meta.field} in prior season ${meta.season_year} (${meta.lag_label}) within the 56-day window anchored to ${meta.sample_date}.${cropDesc}${noteSuffix}`;
            } else {
                subtitle.textContent = `Showing all ${bundle.scenes.length} observation scenes for ${meta.field} (Confirmed Crop: Tomato) strictly within the 60-day sampling window leading up to sample date (${meta.sample_date}). All scenes displayed in spatial heatmap grid.${noteSuffix}`;
            }

            const tbody = document.getElementById("observation-tbody");
            tbody.innerHTML = "";
            if (!bundle.scenes || bundle.scenes.length === 0) {
                tbody.innerHTML = `<tr><td colspan="6" class="table-empty">No observations found within the 60-day sampling window (0 &le; DBS &le; 60) for ${meta.field}.</td></tr>`;
                return;
            }

            bundle.scenes.forEach((sc, i) => {
                const tr = document.createElement("tr");
                const dbsHtml = sc.dbs === 0
                    ? `<span class="badge-dbs-zero">0d (Sample Date)</span>`
                    : (sc.dbs !== null && sc.dbs !== undefined)
                        ? `<span class="badge-dbs">${sc.dbs}d before</span>`
                        : `<span style="color: var(--text-muted);">-</span>`;

                tr.innerHTML = `
                    <td><span class="badge-panel">T${i + 1}</span></td>
                    <td class="metric-mono">${sc.date}</td>
                    <td>${dbsHtml}</td>
                    <td class="metric-mono">${sc.mean !== null && sc.mean !== undefined ? sc.mean.toFixed(3) : "-"}</td>
                    <td class="metric-mono">${sc.pixel_count ? sc.pixel_count.toLocaleString() : "0"}</td>
                    <td><span class="badge-source">${sc.source || "GeoTIFF"}</span></td>
                `;
                tbody.appendChild(tr);
            });
        }

        function getActiveScale(bundle, normMode) {
            if (bundle.is_stress) return [0.0, 1.0];
            if (normMode === "field_min_max") {
                return [bundle.vmin_p1, bundle.vmax_p99];
            }
            const fixed = catalogData.fixed_scale_ranges[bundle.index] || [0.0, 1.0];
            return [fixed[0], fixed[1]];
        }

        function createScalarCanvas(scene, rawMin, rawMax, vmin, vmax) {
            const off = document.createElement("canvas");
            off.width = scene.w;
            off.height = scene.h;
            const octx = off.getContext("2d");
            const imgData = octx.createImageData(scene.w, scene.h);
            const data = imgData.data;
            const u16 = scene._u16;
            const lut = catalogData.rdylgn_lut;
            const rawSpan = Math.max(rawMax - rawMin, 1e-9);
            const vSpan = Math.max(vmax - vmin, 1e-9);

            for (let p = 0; p < u16.length; p++) {
                const q = u16[p];
                const idx4 = p * 4;
                if (q === 0) {
                    data[idx4 + 3] = 0;
                } else {
                    const val = rawMin + ((q - 1) / 65534.0) * rawSpan;
                    let t = (val - vmin) / vSpan;
                    if (t < 0) t = 0;
                    if (t > 1) t = 1;
                    const ci = Math.round(t * 255);
                    const rgb = lut[ci];
                    data[idx4] = rgb[0];
                    data[idx4 + 1] = rgb[1];
                    data[idx4 + 2] = rgb[2];
                    data[idx4 + 3] = 255;
                }
            }
            octx.putImageData(imgData, 0, 0);
            return off;
        }

        function computeNiceTicks(minVal, maxVal, targetCount) {
            const span = maxVal - minVal;
            if (span <= 0) return [minVal];
            const rawStep = span / Math.max(1, targetCount);
            const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
            const norm = rawStep / mag;
            let step;
            if (norm <= 1.5) step = 1 * mag;
            else if (norm <= 3.5) step = 2 * mag;
            else if (norm <= 7.5) step = 5 * mag;
            else step = 10 * mag;

            const start = Math.ceil(minVal / step) * step;
            const ticks = [];
            for (let v = start; v <= maxVal + step * 1e-6; v += step) {
                ticks.push(v);
            }
            return ticks;
        }

        function renderFigureToCanvas(canvas, meta, bundle, normMode, showAleketFlag, scaleFactor = 1.0) {
            const scenes = bundle.scenes || [];
            const total = scenes.length;
            const ctx = canvas.getContext("2d");

            if (total === 0) {
                canvas.width = 960;
                canvas.height = 320;
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(0, 0, canvas.width, canvas.height);
                ctx.fillStyle = "#374151";
                ctx.font = "600 18px Inter, sans-serif";
                ctx.textAlign = "center";
                ctx.fillText(`No observations within 0 ≤ DBS ≤ 60 days for ${meta.field}`, canvas.width / 2, canvas.height / 2);
                currentLayout = null;
                return;
            }

            const ncols = Math.min(4, total);
            const nrows = Math.ceil(total / ncols);

            // Compute uniform bounding box across all scenes
            let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
            scenes.forEach(sc => {
                if (sc.bbox[0] < minx) minx = sc.bbox[0];
                if (sc.bbox[1] < miny) miny = sc.bbox[1];
                if (sc.bbox[2] > maxx) maxx = sc.bbox[2];
                if (sc.bbox[3] > maxy) maxy = sc.bbox[3];
            });
            const dataW = Math.max(maxx - minx, 1.0);
            const dataH = Math.max(maxy - miny, 1.0);
            const aspect = dataW / dataH;

            const hasAleketLegend = showAleketFlag && meta.aleket_patches && meta.aleket_patches.length > 0;
            const padLeft = 86;
            const padRight = bundle.is_stress ? 205 : 115;
            const padTop = hasAleketLegend ? 132 : 84;
            const padBottom = 64;
            const gapX = 28;
            const gapY = 44;

            const basePanelW = 285;
            const panelW = basePanelW;
            const panelH = Math.max(175, Math.min(340, Math.round(panelW / Math.max(0.45, Math.min(2.2, aspect)))));

            const logicalW = padLeft + ncols * panelW + (ncols - 1) * gapX + padRight;
            const logicalH = padTop + nrows * panelH + (nrows - 1) * gapY + padBottom;

            canvas.width = Math.round(logicalW * scaleFactor);
            canvas.height = Math.round(logicalH * scaleFactor);
            ctx.save();
            ctx.scale(scaleFactor, scaleFactor);

            // Clean academic white figure background
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(0, 0, logicalW, logicalH);

            const [vmin, vmax] = getActiveScale(bundle, normMode);
            const srcLabel = scenes[0].source || "GeoTIFF";
            const indexDisplay = bundle.is_stress
                ? "Stress Composite — True-Color RGB (R=Red, G=Green, B=Blue)"
                : bundle.index;
            const scaleLabel = bundle.is_stress
                ? (normMode === "field_min_max"
                    ? "Per-Band Field Min-Max [P1, P99] → [0, 1] (RGB)"
                    : "Per-Date P95 + [P1, P99] → [0, 1] (RGB)")
                : (normMode === "field_min_max"
                    ? `Field Min-Max [${vmin.toFixed(2)}, ${vmax.toFixed(2)}] (RdYlGn)`
                    : `Fixed Bounds [${vmin.toFixed(2)}, ${vmax.toFixed(2)}] (RdYlGn)`);

            const isHist = Boolean(meta.is_historical_season);
            const periodInfo = (meta.sample_date && meta.sample_date !== "Unspecified")
                ? (isHist
                    ? `Unlabeled Prior Season ${meta.season_year} (${meta.lag_label}) | Anchor: ${meta.sample_date} | 56-Day Window: ${meta.window_start} → ${meta.sample_date}`
                    : `Sample Date: ${meta.sample_date} | 60-Day Window: ${meta.window_start} → ${meta.sample_date}`)
                : "Sample Date: Unspecified";

            // Suptitle
            const titleCenterX = (logicalW - padRight + padLeft) / 2;
            const cropMeta = meta.crop_info || null;
            const cropTitlePart = cropMeta && cropMeta.crop_en
                ? (cropMeta.is_ground_truth
                    ? ` | Crop: ${cropMeta.crop_en} (Confirmed)`
                    : ` | Crop: ${cropMeta.crop_en}${cropMeta.conf_pct != null ? " (" + cropMeta.conf_pct + "% MOAG)" : ""}`)
                : "";
            ctx.fillStyle = "#111827";
            ctx.textAlign = "center";
            ctx.font = "700 15px Inter, sans-serif";
            const seasonTitleTag = isHist ? `Prior Season ${meta.season_year} (${meta.lag_label})` : `Era: ${meta.era}`;
            ctx.fillText(`Field: ${meta.field}${cropTitlePart} | Index: ${indexDisplay} | ${seasonTitleTag}`, titleCenterX, 24);
            ctx.font = "600 12.5px Inter, sans-serif";
            ctx.fillStyle = isHist ? "#b45309" : "#374151";
            ctx.fillText(periodInfo, titleCenterX, 43);
            ctx.font = "500 12px Inter, sans-serif";
            ctx.fillStyle = "#4b5563";
            ctx.fillText(`Source: ${srcLabel} | Scale: ${scaleLabel} | Total Scenes: ${total}`, titleCenterX, 61);

            // Aleket Legend Bar
            if (hasAleketLegend) {
                const counts = [
                    meta.aleket_summary?.sev_0 || 0,
                    meta.aleket_summary?.sev_1 || 0,
                    meta.aleket_summary?.sev_2_3 || 0
                ];
                const boxW = Math.min(logicalW - 80, 620);
                const boxH = 44;
                const boxX = titleCenterX - boxW / 2;
                const boxY = 72;

                ctx.fillStyle = "#f9fafb";
                ctx.strokeStyle = "#9ca3af";
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.roundRect(boxX, boxY, boxW, boxH, 6);
                ctx.fill();
                ctx.stroke();

                ctx.fillStyle = "#111827";
                ctx.font = "600 11px Inter, sans-serif";
                ctx.textAlign = "center";
                const legendTitle = isHist
                    ? `Reference ${meta.survey_era} Survey Aleket Patches (No Labels in ${meta.season_year}, n=${meta.aleket_patches.length})`
                    : `Ground-Truth Aleket 3×3 Patches (Total n=${meta.aleket_patches.length})`;
                ctx.fillText(legendTitle, titleCenterX, boxY + 15);

                const itemW = boxW / 3;
                ALEKET_STYLES.forEach((st, idx) => {
                    const ix = boxX + idx * itemW + 18;
                    const iy = boxY + 25;
                    ctx.fillStyle = st.solid;
                    ctx.strokeStyle = st.edge;
                    ctx.lineWidth = 1.2;
                    ctx.fillRect(ix, iy, 12, 12);
                    ctx.strokeRect(ix, iy, 12, 12);

                    ctx.fillStyle = "#1f2937";
                    ctx.font = "500 11px Inter, sans-serif";
                    ctx.textAlign = "left";
                    ctx.fillText(`${st.label} (n=${counts[idx]})`, ix + 18, iy + 10);
                });
            }

            // Compute exact UTM -> pixel transform inside each subplot (aspect="equal")
            const padFrac = 0.04;
            const plotMinX = minx - dataW * padFrac;
            const plotMaxX = maxx + dataW * padFrac;
            const plotMinY = miny - dataH * padFrac;
            const plotMaxY = maxy + dataH * padFrac;
            const plotW = plotMaxX - plotMinX;
            const plotH = plotMaxY - plotMinY;

            const scalePx = Math.min(panelW / plotW, panelH / plotH);
            const drawnW = plotW * scalePx;
            const drawnH = plotH * scalePx;
            const offsetXInPanel = (panelW - drawnW) / 2;
            const offsetYInPanel = (panelH - drawnH) / 2;

            // Compute shared nice UTM ticks
            const xTicks = computeNiceTicks(plotMinX, plotMaxX, aspect < 0.7 ? 2 : 3);
            const yTicks = computeNiceTicks(plotMinY, plotMaxY, 4);

            const panelRects = [];

            for (let i = 0; i < total; i++) {
                const r = Math.floor(i / ncols);
                const c = i % ncols;
                const px0 = padLeft + c * (panelW + gapX);
                const py0 = padTop + r * (panelH + gapY);
                const sc = scenes[i];

                const mapX = (ux) => px0 + offsetXInPanel + (ux - plotMinX) * scalePx;
                const mapY = (uy) => py0 + offsetYInPanel + (plotMaxY - uy) * scalePx;

                panelRects.push({
                    idx: i, scene: sc, px0, py0, panelW, panelH,
                    plotMinX, plotMaxX, plotMinY, plotMaxY,
                    offsetXInPanel, offsetYInPanel, scalePx
                });

                // Panel background & border
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(px0, py0, panelW, panelH);

                // Dotted gridlines
                ctx.save();
                ctx.strokeStyle = "rgba(156, 163, 175, 0.45)";
                ctx.lineWidth = 0.8;
                ctx.setLineDash([2, 3]);
                xTicks.forEach(xt => {
                    const gx = mapX(xt);
                    if (gx >= px0 && gx <= px0 + panelW) {
                        ctx.beginPath();
                        ctx.moveTo(gx, py0);
                        ctx.lineTo(gx, py0 + panelH);
                        ctx.stroke();
                    }
                });
                yTicks.forEach(yt => {
                    const gy = mapY(yt);
                    if (gy >= py0 && gy <= py0 + panelH) {
                        ctx.beginPath();
                        ctx.moveTo(px0, gy);
                        ctx.lineTo(px0 + panelW, gy);
                        ctx.stroke();
                    }
                });
                ctx.restore();

                // Draw raster clipped to subplot box
                ctx.save();
                ctx.beginPath();
                ctx.rect(px0, py0, panelW, panelH);
                ctx.clip();
                ctx.imageSmoothingEnabled = false;

                const rx0 = mapX(sc.bbox[0]);
                const rx1 = mapX(sc.bbox[2]);
                const ry0 = mapY(sc.bbox[3]);
                const ry1 = mapY(sc.bbox[1]);

                if (bundle.is_stress) {
                    const img = normMode === "field_min_max" ? (sc._imgMinMax || sc._imgP95) : (sc._imgP95 || sc._imgMinMax);
                    if (img) ctx.drawImage(img, rx0, ry0, rx1 - rx0, ry1 - ry0);
                } else {
                    const off = createScalarCanvas(sc, bundle.raw_min, bundle.raw_max, vmin, vmax);
                    ctx.drawImage(off, rx0, ry0, rx1 - rx0, ry1 - ry0);
                }

                // Field boundary polygon outline
                if (meta.poly_lines && meta.poly_lines.length > 0) {
                    ctx.strokeStyle = "rgba(0, 0, 0, 0.85)";
                    ctx.lineWidth = 1.3;
                    meta.poly_lines.forEach(ring => {
                        if (ring.length < 2) return;
                        ctx.beginPath();
                        ctx.moveTo(mapX(ring[0][0]), mapY(ring[0][1]));
                        for (let k = 1; k < ring.length; k++) {
                            ctx.lineTo(mapX(ring[k][0]), mapY(ring[k][1]));
                        }
                        ctx.stroke();
                    });
                }

                // Aleket 3x3 patches overlay
                if (showAleketFlag && meta.aleket_patches && meta.aleket_patches.length > 0) {
                    meta.aleket_patches.forEach(p => {
                        const [ax0, ay0, aw, ah, sev] = p;
                        const st = ALEKET_STYLES[sev] || ALEKET_STYLES[0];
                        const sx0 = mapX(ax0);
                        const sx1 = mapX(ax0 + aw);
                        const sy0 = mapY(ay0 + ah);
                        const sy1 = mapY(ay0);
                        ctx.fillStyle = st.fill;
                        ctx.strokeStyle = st.edge;
                        ctx.lineWidth = 1.1;
                        ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
                        ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
                    });
                }

                // Mean & pixel count annotation box (bottom-left)
                const statsTxt = `μ=${(sc.mean ?? 0).toFixed(2)} | n=${(sc.pixel_count || 0).toLocaleString()}`;
                ctx.font = "600 10.5px JetBrains Mono, monospace";
                const tw = ctx.measureText(statsTxt).width;
                ctx.fillStyle = "rgba(255, 255, 255, 0.86)";
                ctx.strokeStyle = "#9ca3af";
                ctx.lineWidth = 0.8;
                ctx.beginPath();
                ctx.roundRect(px0 + 7, py0 + panelH - 24, tw + 12, 18, 4);
                ctx.fill();
                ctx.stroke();
                ctx.fillStyle = "#111827";
                ctx.textAlign = "left";
                ctx.fillText(statsTxt, px0 + 13, py0 + panelH - 11.5);

                ctx.restore();

                // Subplot border
                ctx.strokeStyle = "#374151";
                ctx.lineWidth = 1.0;
                ctx.strokeRect(px0, py0, panelW, panelH);

                // Subplot title
                const dbsTxt = (sc.dbs !== null && sc.dbs !== undefined) ? ` (DBS: ${sc.dbs}d)` : "";
                ctx.fillStyle = "#111827";
                ctx.font = "700 11.5px Inter, sans-serif";
                ctx.textAlign = "center";
                ctx.fillText(`T${i + 1}: ${sc.date}${dbsTxt}`, px0 + panelW / 2, py0 - 8);

                // Left outer Y axis ticks & label
                if (c === 0) {
                    ctx.fillStyle = "#374151";
                    ctx.font = "500 9.5px JetBrains Mono, monospace";
                    ctx.textAlign = "right";
                    yTicks.forEach(yt => {
                        const gy = mapY(yt);
                        if (gy >= py0 + 6 && gy <= py0 + panelH - 6) {
                            ctx.beginPath();
                            ctx.moveTo(px0 - 4, gy);
                            ctx.lineTo(px0, gy);
                            ctx.stroke();
                            ctx.fillText(Math.round(yt).toString(), px0 - 7, gy + 3);
                        }
                    });
                    ctx.save();
                    ctx.translate(18, py0 + panelH / 2);
                    ctx.rotate(-Math.PI / 2);
                    ctx.fillStyle = "#111827";
                    ctx.font = "600 11px Inter, sans-serif";
                    ctx.textAlign = "center";
                    ctx.fillText("UTM Y (m, Zone 36N)", 0, 0);
                    ctx.restore();
                }

                // Bottom outer X axis ticks & label (last occupied cell in this column)
                const isBottomInCol = (i + ncols >= total);
                if (isBottomInCol) {
                    ctx.fillStyle = "#374151";
                    ctx.font = "500 9.5px JetBrains Mono, monospace";
                    ctx.textAlign = "center";
                    xTicks.forEach(xt => {
                        const gx = mapX(xt);
                        if (gx >= px0 + 16 && gx <= px0 + panelW - 16) {
                            ctx.beginPath();
                            ctx.moveTo(gx, py0 + panelH);
                            ctx.lineTo(gx, py0 + panelH + 4);
                            ctx.stroke();
                            ctx.fillText(Math.round(xt).toString(), gx, py0 + panelH + 15);
                        }
                    });
                    ctx.fillStyle = "#111827";
                    ctx.font = "600 11px Inter, sans-serif";
                    ctx.fillText("UTM X (m, Zone 36N)", px0 + panelW / 2, py0 + panelH + 34);
                }
            }

            // Right-side Colorbar or Stress Composite Key
            const rightX = padLeft + ncols * panelW + (ncols - 1) * gapX + 26;
            const gridTotalH = nrows * panelH + (nrows - 1) * gapY;

            if (bundle.is_stress) {
                const keyW = 166;
                const keyH = 152;
                const keyY = padTop + Math.max(0, (gridTotalH - keyH) / 2);
                ctx.fillStyle = "#f9fafb";
                ctx.strokeStyle = "#9ca3af";
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.roundRect(rightX - 6, keyY, keyW, keyH, 6);
                ctx.fill();
                ctx.stroke();

                ctx.fillStyle = "#111827";
                ctx.font = "700 11px Inter, sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("True-Color RGB", rightX - 6 + keyW / 2, keyY + 18);
                ctx.font = "500 10px Inter, sans-serif";
                ctx.fillText("(Normalized [0, 1])", rightX - 6 + keyW / 2, keyY + 32);

                const items = [
                    ["#ef4444", "#7f1d1d", "R: Red Band (Norm)"],
                    ["#22c55e", "#14532d", "G: Green Band (Norm)"],
                    ["#3b82f6", "#1e3a8a", "B: Blue Band (Norm)"],
                    ["#16a34a", "#14532d", "Green: Healthy Canopy"],
                    ["#b45309", "#78350f", "Brown/Tan: Soil / Stress"]
                ];
                items.forEach((it, idx) => {
                    const iy = keyY + 46 + idx * 20;
                    ctx.fillStyle = it[0];
                    ctx.strokeStyle = it[1];
                    ctx.lineWidth = 1;
                    ctx.fillRect(rightX + 4, iy, 12, 11);
                    ctx.strokeRect(rightX + 4, iy, 12, 11);
                    ctx.fillStyle = "#1f2937";
                    ctx.font = "500 10.5px Inter, sans-serif";
                    ctx.textAlign = "left";
                    ctx.fillText(it[2], rightX + 22, iy + 9.5);
                });
            } else {
                const cbW = 18;
                const cbH = Math.min(gridTotalH * 0.8, 420);
                const cbY = padTop + (gridTotalH - cbH) / 2;
                const lut = catalogData.rdylgn_lut;

                for (let y = 0; y < cbH; y++) {
                    const frac = 1.0 - y / Math.max(1, cbH - 1);
                    const rgb = lut[Math.round(frac * 255)];
                    ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
                    ctx.fillRect(rightX, cbY + y, cbW, 1.5);
                }
                ctx.strokeStyle = "#374151";
                ctx.lineWidth = 1;
                ctx.strokeRect(rightX, cbY, cbW, cbH);

                const cbTicks = 6;
                ctx.fillStyle = "#1f2937";
                ctx.font = "500 10px JetBrains Mono, monospace";
                ctx.textAlign = "left";
                for (let t = 0; t <= cbTicks; t++) {
                    const frac = t / cbTicks;
                    const ty = cbY + (1 - frac) * cbH;
                    const tv = vmin + frac * (vmax - vmin);
                    ctx.beginPath();
                    ctx.moveTo(rightX + cbW, ty);
                    ctx.lineTo(rightX + cbW + 4, ty);
                    ctx.stroke();
                    ctx.fillText(tv.toFixed(2), rightX + cbW + 7, ty + 3.5);
                }

                ctx.save();
                ctx.translate(rightX + cbW + 58, cbY + cbH / 2);
                ctx.rotate(-Math.PI / 2);
                ctx.fillStyle = "#111827";
                ctx.font = "700 12px Inter, sans-serif";
                ctx.textAlign = "center";
                ctx.fillText(`${bundle.index} Value`, 0, 0);
                ctx.restore();
            }

            ctx.restore();

            if (scaleFactor === 1.0 || canvas.id === "heatmap-canvas") {
                currentLayout = { logicalW, logicalH, panelRects, bundle };
            }
        }

        function redrawCurrent() {
            if (!currentMeta || !currentBundle) return;
            const normMode = document.getElementById("norm-select").value;
            const canvas = document.getElementById("heatmap-canvas");
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            renderFigureToCanvas(canvas, currentMeta, currentBundle, normMode, showAleket, dpr);
        }

        function downloadPlot() {
            if (!currentMeta || !currentBundle) return;
            const normMode = document.getElementById("norm-select").value;
            const off = document.createElement("canvas");
            renderFigureToCanvas(off, currentMeta, currentBundle, normMode, showAleket, 2.5);
            const aleketTag = showAleket ? "_aleket" : "";
            const eraTag = currentMeta.is_historical_season
                ? `season${currentMeta.season_year}_${currentMeta.lag_label}`
                : currentMeta.era.split(" ")[0];
            const filename = `${currentMeta.field}_${currentBundle.index}_${eraTag}${aleketTag}_300dpi.png`;
            const link = document.createElement("a");
            link.download = filename;
            link.href = off.toDataURL("image/png");
            link.click();
        }

        function openFullscreen() {
            const canvas = document.getElementById("heatmap-canvas");
            if (!canvas || canvas.width === 0) return;
            document.getElementById("fullscreen-img").src = canvas.toDataURL("image/png");
            document.getElementById("fullscreen-modal").classList.add("open");
        }

        function closeFullscreen() {
            document.getElementById("fullscreen-modal").classList.remove("open");
        }

        window.addEventListener("keydown", (e) => {
            if (e.key === "Escape") closeFullscreen();
        });

        // Interactive pixel hover inspector
        document.getElementById("heatmap-canvas").addEventListener("mousemove", (e) => {
            if (!currentLayout || !currentLayout.panelRects) return;
            const canvas = e.currentTarget;
            const rect = canvas.getBoundingClientRect();
            const lx = ((e.clientX - rect.left) / rect.width) * currentLayout.logicalW;
            const ly = ((e.clientY - rect.top) / rect.height) * currentLayout.logicalH;

            const readout = document.getElementById("hover-readout");
            for (const p of currentLayout.panelRects) {
                if (lx >= p.px0 && lx <= p.px0 + p.panelW && ly >= p.py0 && ly <= p.py0 + p.panelH) {
                    const ux = p.plotMinX + (lx - p.px0 - p.offsetXInPanel) / p.scalePx;
                    const uy = p.plotMaxY - (ly - p.py0 - p.offsetYInPanel) / p.scalePx;
                    const sc = p.scene;
                    const [bx0, by0, bx1, by1] = sc.bbox;
                    if (ux >= bx0 && ux <= bx1 && uy >= by0 && uy <= by1) {
                        const col = Math.floor(((ux - bx0) / (bx1 - bx0)) * sc.w);
                        const row = Math.floor(((by1 - uy) / (by1 - by0)) * sc.h);
                        if (row >= 0 && row < sc.h && col >= 0 && col < sc.w) {
                            if (currentLayout.bundle.is_stress) {
                                readout.textContent = `T${p.idx + 1} (${sc.date}) | UTM X: ${ux.toFixed(1)}m, Y: ${uy.toFixed(1)}m | True-Color RGB (R=Red, G=Green, B=Blue)`;
                                return;
                            }
                            const q = sc._u16[row * sc.w + col];
                            if (q > 0) {
                                const rawSpan = Math.max(currentLayout.bundle.raw_max - currentLayout.bundle.raw_min, 1e-9);
                                const val = currentLayout.bundle.raw_min + ((q - 1) / 65534.0) * rawSpan;
                                readout.textContent = `T${p.idx + 1} (${sc.date}) | UTM X: ${ux.toFixed(1)}m, Y: ${uy.toFixed(1)}m | ${currentLayout.bundle.index} = ${val.toFixed(4)}`;
                                return;
                            }
                        }
                    }
                    readout.textContent = `T${p.idx + 1} (${sc.date}) | UTM X: ${ux.toFixed(1)}m, Y: ${uy.toFixed(1)}m | Outside field mask`;
                    return;
                }
            }
            readout.textContent = "Hover over any panel to inspect pixel value & UTM 36N coordinates";
        });

        window.addEventListener("DOMContentLoaded", initApp);
    </script>
</body>
</html>
"""


def _resolve_multiseason_chip_and_udm2(
    raw_year_dir: Path,
    item_id: str,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolves SR GeoTIFF and UDM2 mask paths for a multi-season `item_id`."""
    cand_8b = raw_year_dir / f"{item_id}_3B_AnalyticMS_SR_8b_clip.tif"
    cand_4b = raw_year_dir / f"{item_id}_3B_AnalyticMS_SR_clip.tif"
    udm2 = raw_year_dir / f"{item_id}_3B_udm2_clip.tif"
    sr = cand_8b if cand_8b.exists() else (cand_4b if cand_4b.exists() else None)
    return sr, (udm2 if udm2.exists() else None)


def _check_udm2_clear_pct(udm2_path: Optional[Path], poly_geom_32636: Any) -> float:
    """Computes UDM2 clear percentage strictly inside `poly_geom_32636`."""
    if udm2_path is None or not udm2_path.exists():
        return 100.0
    try:
        with rasterio.open(udm2_path) as src:
            assert src.crs is not None and src.crs.to_epsg() == 32636
            out_img, _ = rasterio.mask.mask(src, [poly_geom_32636], crop=True, nodata=255)
            clear_band = out_img[0]
            valid = (clear_band == 1) | (clear_band == 0)
            total = int(valid.sum())
            if total == 0:
                return 0.0
            return float((clear_band == 1).sum()) / float(total) * 100.0
    except Exception:
        return 0.0


def _load_masked_multiseason_scene(
    sr_path: Path,
    udm2_path: Optional[Path],
    poly_geom_32636: Any,
) -> Tuple[np.ndarray, int, Tuple[float, float, float, float]]:
    """Loads SR chip masked to `poly_geom_32636` with UDM2 cloud pixels zeroed out."""
    with rasterio.open(sr_path) as src:
        assert src.crs is not None and src.crs.to_epsg() == 32636, (
            f"Expected EPSG:32636, got {src.crs}"
        )
        out_img, out_tr = rasterio.mask.mask(
            src, [poly_geom_32636], crop=True, nodata=0, all_touched=True
        )
        band_count = src.count

    if udm2_path is not None and udm2_path.exists():
        try:
            with rasterio.open(udm2_path) as msrc:
                assert msrc.crs is not None and msrc.crs.to_epsg() == 32636
                mask_img, _ = rasterio.mask.mask(
                    msrc, [poly_geom_32636], crop=True, nodata=255, all_touched=True
                )
                if mask_img.shape[1:] == out_img.shape[1:]:
                    not_clear = mask_img[0] != 1
                    out_img[:, not_clear] = 0
        except Exception:
            pass

    _, height, width = out_img.shape
    minx, maxy = out_tr * (0, 0)
    maxx, miny = out_tr * (width, height)
    bbox = (float(minx), float(miny), float(maxx), float(maxy))
    return out_img, band_count, bbox


BROOMRAPE_HOST_KEYWORDS: Tuple[str, ...] = (
    "tomato",
    "potato",
    "carrot",
    "watermelon",
    "melon",
    "sunflower",
    "chickpea",
    "pea",
    "peanut",
    "eggplant",
    "pepper",
)


def _short_crop_pill_label(crop_en: str) -> str:
    """Shortens long MOAG crop names cleanly for compact season pills."""
    c = (crop_en or "").strip()
    low = c.lower()
    if "wheat" in low or "barley" in low or "oat" in low:
        return "Wheat/Barley"
    if "watermelon" in low or "melon" in low:
        return "Melon/Waterm."
    if "clover" in low or "vetch" in low:
        return "Clover/Vetch"
    if "other annual" in low:
        return "Other Annual"
    if "no crop" in low:
        return "No Crop"
    return c if c else "Unknown"


def load_moag_crop_lookup() -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Loads extracted MOAG crop history CSV keyed by `(short_field_name, season_year)`."""
    csv_path = BASE_DIR / "datasets" / "multiseason" / "moag_crop_history_all_seasons.csv"
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for _, row in df.iterrows():
        fname = str(row["field_name"]).strip()
        yr = int(row["season_year"])
        crop_en = str(row.get("window_crop_en") or "").strip()
        crop_he = str(row.get("window_crop_he") or "").strip() if pd.notna(row.get("window_crop_he")) else ""
        conf_raw = row.get("window_crop_conf")
        conf_pct = int(round(float(conf_raw) * 100.0)) if pd.notna(conf_raw) else None
        cycle_dates = str(row.get("cycle1_dates") or "").strip() if pd.notna(row.get("cycle1_dates")) else ""

        # Secondary cycle info if double-cropped
        c2_en = str(row.get("cycle2_crop_en") or "").strip() if pd.notna(row.get("cycle2_crop_en")) else ""
        c2_dates = str(row.get("cycle2_dates") or "").strip() if pd.notna(row.get("cycle2_dates")) else ""
        c1_en = str(row.get("cycle1_crop_en") or "").strip() if pd.notna(row.get("cycle1_crop_en")) else ""
        win_cycle = str(row.get("window_cycle_used") or "")
        if c2_en and "Cycle2" in win_cycle:
            other_crop = f"{c1_en} ({cycle_dates})" if c1_en else ""
            active_dates = c2_dates or cycle_dates
        elif c2_en:
            other_crop = f"{c2_en} ({c2_dates})" if c2_dates else c2_en
            active_dates = cycle_dates
        else:
            other_crop = ""
            active_dates = cycle_dates

        splits = (
            str(row.get("split_parcels_summary") or "").strip()
            if pd.notna(row.get("split_parcels_summary"))
            else ""
        )
        is_host = any(k in crop_en.lower() for k in BROOMRAPE_HOST_KEYWORDS)

        lookup[(fname, yr)] = {
            "crop_en": crop_en,
            "crop_he": crop_he,
            "short": _short_crop_pill_label(crop_en),
            "conf_pct": conf_pct,
            "is_ground_truth": False,
            "crop_source": "MOAG Remote Sensing",
            "cycle_dates": active_dates,
            "secondary_crop": other_crop,
            "split_parcels": splits,
            "is_broomrape_host": is_host,
        }
    return lookup


def export_multiseason_fields(
    catalog: FieldCatalog,
    moag_lookup: Dict[Tuple[str, int], Dict[str, Any]],
    rebuild_all: bool = False,
) -> Tuple[Dict[str, List[int]], Dict[str, Dict[str, Dict[str, Any]]], int, int]:
    """Exports all 70 unlabeled historical field-seasons (`2020–2025`) to `netlify_gui/data/`.

    Returns:
        Tuple of `(multiseason_by_field_map, crop_by_field_season_map, exported_field_seasons, exported_raster_bundles)`.
    """
    manifest_path = BASE_DIR / "planned_orders_multiseason" / "planned_scene_manifest.csv"
    raw_base = BASE_DIR / "data" / "raw_chips_multiseason"
    if not manifest_path.exists() or not raw_base.exists():
        print("[INFO] No multiseason manifest/chips found; skipping multi-season export.")
        return {}, {}, 0, 0

    manifest_df = pd.read_csv(manifest_path)
    manifest_df["local_date"] = pd.to_datetime(
        manifest_df["acquired_israel"].str.slice(0, 10)
    ).dt.strftime("%Y-%m-%d")

    sev_to_int = {"0": 0, "1": 1, "2+3": 2}
    multiseason_by_field: Dict[str, List[int]] = {}
    crop_by_field_season: Dict[str, Dict[str, Dict[str, Any]]] = {}
    exported_seasons = 0
    exported_rasters = 0

    grouped = list(manifest_df.groupby(["era", "field_name", "season_year"], sort=True))
    print(f"\nExporting/updating {len(grouped)} multi-season historical field-seasons (2020–2025)...")

    for idx_g, ((survey_era_int, raw_field_name, season_year_int), grp) in enumerate(grouped, 1):
        survey_era = str(int(survey_era_int))
        season_year = int(season_year_int)
        short_name = MULTISEASON_FIELD_SHORT_NAMES.get(str(raw_field_name), str(raw_field_name))
        poly_geom = catalog.get_polygon(short_name)
        if poly_geom is None:
            print(f"  [WARN] Polygon missing for {short_name}; skipping {season_year}")
            continue

        window_str = str(grp["window_israel"].iloc[0])
        win_start, win_end = window_str.split("..")
        lag_label = f"t-{int(survey_era) - season_year}"
        field_slug = f"multiseason_{season_year}__{slugify(short_name)}"
        map_key = f"{slugify(survey_era)}__{slugify(short_name)}"
        crop_info = moag_lookup.get((short_name, season_year))

        # Record compact crop info for catalog.json season pills
        if crop_info:
            crop_by_field_season.setdefault(map_key, {})[str(season_year)] = {
                "en": crop_info["crop_en"],
                "he": crop_info["crop_he"],
                "short": crop_info["short"],
                "conf": crop_info["conf_pct"],
                "host": crop_info["is_broomrape_host"],
            }

        # Reference Aleket patches from the field's labeled survey season (optional overlay)
        aleket_patches = catalog.get_aleket_patches(survey_era, short_name)
        sev_counts = {"0": 0, "1": 0, "2+3": 0}
        compact_patches: List[List[Any]] = []
        for p in aleket_patches:
            sg = p["severity_group"]
            sev_counts[sg] = sev_counts.get(sg, 0) + 1
            compact_patches.append([
                round(float(p["minx"]), 1),
                round(float(p["miny"]), 1),
                round(float(p["width"]), 1),
                round(float(p["height"]), 1),
                sev_to_int.get(sg, 0),
            ])

        # Always refresh historical metadata JSON (fast!) so crop_info stays up to date
        meta_payload = {
            "era": survey_era,
            "survey_era": survey_era,
            "field": short_name,
            "season_year": season_year,
            "lag_label": lag_label,
            "is_historical_season": True,
            "has_ground_truth": False,
            "crop_info": crop_info,
            "sample_date": win_end,
            "window_start": win_start,
            "window_days": 56,
            "poly_lines": extract_polygon_lines(poly_geom),
            "aleket_patches": compact_patches,
            "aleket_summary": {
                "total": len(aleket_patches),
                "sev_0": sev_counts["0"],
                "sev_1": sev_counts["1"],
                "sev_2_3": sev_counts["2+3"],
            },
        }
        (META_DIR / f"{field_slug}.json").write_text(
            json.dumps(meta_payload, separators=(",", ":")), encoding="utf-8"
        )

        # Skip heavy raster re-extraction if all 5 raster JSON bundles already exist on disk
        all_ms_rasters_exist = all(
            (RASTERS_DIR / f"{field_slug}__{slugify(idx)}.json").exists()
            for idx in SUPPORTED_INDICES
        )
        if not rebuild_all and all_ms_rasters_exist:
            multiseason_by_field.setdefault(map_key, []).append(season_year)
            exported_seasons += 1
            exported_rasters += len(SUPPORTED_INDICES)
            continue

        # Load valid UDM2-clear scenes chronologically (one per calendar date, preferring 8-band)
        raw_year_dir = raw_base / str(season_year)
        grp_sorted = grp.sort_values(
            ["local_date", "bands_5_count", "cloud_cover", "item_id"],
            ascending=[True, False, True, True],
        )
        seen_dates = set()
        loaded_scenes: List[Dict[str, Any]] = []
        for _, sc in grp_sorted.iterrows():
            ldate = str(sc["local_date"])
            if ldate in seen_dates:
                continue
            sr_path, udm2_path = _resolve_multiseason_chip_and_udm2(raw_year_dir, str(sc["item_id"]))
            if sr_path is None:
                continue
            if _check_udm2_clear_pct(udm2_path, poly_geom) < UDM_CLEAR_THRESHOLD:
                continue
            out_img, band_count, bbox = _load_masked_multiseason_scene(
                sr_path, udm2_path, poly_geom
            )
            nir_idx = 7 if band_count >= 8 else 3
            if int((out_img[nir_idx] > 0).sum()) == 0:
                continue
            seen_dates.add(ldate)
            loaded_scenes.append({
                "date": ldate,
                "dbs": int(sc["days_before_anchor"]),
                "band_count": band_count,
                "out_img": out_img,
                "bbox": bbox,
                "source": "PlanetScope 8b SR" if band_count >= 8 else "PlanetScope 4b SR (No RE)",
            })

        if not loaded_scenes:
            print(f"  [SKIP] {short_name} ({season_year}): 0 clear scenes")
            continue

        # Export all 5 indices matching existing raster bundle format
        for index_name in SUPPORTED_INDICES:
            idx_slug = slugify(index_name)
            is_stress = index_name == INDEX_STRESS_COMPOSITE

            if is_stress:
                # Field-locked [P1, P99] and per-date P95 True-Color RGB (R=Red, G=Green, B=Blue)
                raw_3b_list: List[Tuple[Dict[str, Any], np.ndarray]] = []
                for s in loaded_scenes:
                    bc = int(s["band_count"])
                    if bc < 4:
                        continue
                    d_arr = s["out_img"].astype(np.float32)
                    valid = np.all(d_arr > 0, axis=0)
                    rgb_raw = np.full((3, d_arr.shape[1], d_arr.shape[2]), np.nan, dtype=np.float32)
                    if bc >= 8:
                        # PlanetScope 8-band: R=Red (idx 5), G=Green (idx 3), B=Blue (idx 1)
                        rgb_raw[0, valid] = d_arr[5, valid]
                        rgb_raw[1, valid] = d_arr[3, valid]
                        rgb_raw[2, valid] = d_arr[1, valid]
                    else:
                        # PlanetScope 4-band / RapidEye 5-band: R=Red (idx 2), G=Green (idx 1), B=Blue (idx 0)
                        rgb_raw[0, valid] = d_arr[2, valid]
                        rgb_raw[1, valid] = d_arr[1, valid]
                        rgb_raw[2, valid] = d_arr[0, valid]
                    if np.any(valid):
                        raw_3b_list.append((s, rgb_raw))

                # Global [P1, P99] across season dates per channel
                mm_bounds: List[Tuple[float, float]] = []
                p95_bounds: List[Tuple[float, float]] = []
                p95_scaled_list: List[np.ndarray] = []

                if raw_3b_list:
                    for ch in range(3):
                        ch_vals = np.concatenate([
                            arr[ch][np.isfinite(arr[ch])] for _, arr in raw_3b_list
                        ])
                        p1 = float(np.percentile(ch_vals, 1.0)) if len(ch_vals) else 0.0
                        p99 = float(np.percentile(ch_vals, 99.0)) if len(ch_vals) else 1.0
                        if p99 <= p1:
                            p99 = p1 + 1e-6
                        mm_bounds.append((p1, p99))

                    for _, arr in raw_3b_list:
                        rel = np.full_like(arr, np.nan)
                        for ch in range(3):
                            fin = arr[ch][np.isfinite(arr[ch])]
                            if len(fin) > 0:
                                p95_d = float(np.percentile(fin, 95.0))
                                if p95_d > 1e-6:
                                    rel[ch] = arr[ch] / p95_d
                        p95_scaled_list.append(rel)

                    for ch in range(3):
                        ch_rel = np.concatenate([
                            rel[ch][np.isfinite(rel[ch])] for rel in p95_scaled_list
                        ])
                        q1 = float(np.percentile(ch_rel, 1.0)) if len(ch_rel) else 0.0
                        q99 = float(np.percentile(ch_rel, 99.0)) if len(ch_rel) else 1.0
                        if q99 <= q1:
                            q99 = q1 + 1e-6
                        p95_bounds.append((q1, q99))

                scenes_out: List[Dict[str, Any]] = []
                for (s, arr), rel in zip(raw_3b_list, p95_scaled_list):
                    h, w = arr.shape[1], arr.shape[2]
                    rgb_mm = np.full((h, w, 3), np.nan, dtype=np.float32)
                    rgb_p95 = np.full((h, w, 3), np.nan, dtype=np.float32)
                    for ch in range(3):
                        p1, p99 = mm_bounds[ch]
                        q1, q99 = p95_bounds[ch]
                        rgb_mm[:, :, ch] = np.clip((arr[ch] - p1) / (p99 - p1), 0.0, 1.0)
                        rgb_p95[:, :, ch] = np.clip((rel[ch] - q1) / (q99 - q1), 0.0, 1.0)
                    valid_px = int(np.isfinite(rgb_mm[:, :, 0]).sum())
                    mean_v = float(np.nanmean(rgb_mm)) if valid_px > 0 else None
                    scenes_out.append({
                        "date": s["date"],
                        "dbs": s["dbs"],
                        "mean": round(mean_v, 4) if mean_v is not None else None,
                        "pixel_count": valid_px,
                        "source": s["source"],
                        "bbox": [round(float(v), 2) for v in s["bbox"]],
                        "h": int(h),
                        "w": int(w),
                        "png_minmax": encode_rgb_png_data_uri(rgb_mm),
                        "png_p95": encode_rgb_png_data_uri(rgb_p95),
                    })

                note = ""
                bundle_payload: Dict[str, Any] = {
                    "era": survey_era,
                    "field": short_name,
                    "season_year": season_year,
                    "index": index_name,
                    "is_stress": True,
                    "note": note,
                    "scenes": scenes_out,
                }
            else:
                computed: List[Tuple[Dict[str, Any], np.ndarray]] = []
                for s in loaded_scenes:
                    grid = RasterLoader.calculate_index(
                        s["out_img"], s["band_count"], index_name
                    )
                    if np.isfinite(grid).any():
                        computed.append((s, grid))

                valid_arrays = [g[np.isfinite(g)] for _, g in computed]
                if valid_arrays:
                    all_vals = np.concatenate(valid_arrays)
                    vmin_p1 = float(np.percentile(all_vals, 1.0))
                    vmax_p99 = float(np.percentile(all_vals, 99.0))
                    if vmax_p99 <= vmin_p1:
                        vmax_p99 = vmin_p1 + 0.1
                    raw_min = float(np.min(all_vals))
                    raw_max = float(np.max(all_vals))
                    if raw_max <= raw_min:
                        raw_max = raw_min + 1e-4
                else:
                    vmin_p1, vmax_p99, raw_min, raw_max = 0.0, 1.0, 0.0, 1.0

                scenes_out = []
                for s, grid in computed:
                    h, w = grid.shape[:2]
                    fin = grid[np.isfinite(grid)]
                    scenes_out.append({
                        "date": s["date"],
                        "dbs": s["dbs"],
                        "mean": round(float(np.mean(fin)), 4) if len(fin) else None,
                        "pixel_count": int(len(fin)),
                        "source": s["source"],
                        "bbox": [round(float(v), 2) for v in s["bbox"]],
                        "h": int(h),
                        "w": int(w),
                        "b64": encode_scalar_grid_uint16(grid, raw_min, raw_max),
                    })

                bundle_payload = {
                    "era": survey_era,
                    "field": short_name,
                    "season_year": season_year,
                    "index": index_name,
                    "is_stress": False,
                    "vmin_p1": round(vmin_p1, 5),
                    "vmax_p99": round(vmax_p99, 5),
                    "raw_min": round(raw_min, 6),
                    "raw_max": round(raw_max, 6),
                    "scenes": scenes_out,
                }

            (RASTERS_DIR / f"{field_slug}__{idx_slug}.json").write_text(
                json.dumps(bundle_payload, separators=(",", ":")), encoding="utf-8"
            )
            exported_rasters += 1

        map_key = f"{slugify(survey_era)}__{slugify(short_name)}"
        multiseason_by_field.setdefault(map_key, []).append(season_year)
        exported_seasons += 1
        if idx_g % 10 == 0 or idx_g == len(grouped):
            print(f"  [{idx_g:02d}/{len(grouped)}] Exported {short_name} ({season_year}, {len(loaded_scenes)} scenes)")

    for k in multiseason_by_field:
        multiseason_by_field[k] = sorted(set(multiseason_by_field[k]), reverse=True)

    return multiseason_by_field, crop_by_field_season, exported_seasons, exported_rasters


def export_static_site(rebuild_all: bool = False) -> None:
    """Exports all 38 labeled fields + 70 multi-season historical field-seasons into `netlify_gui/`.

    Preserves `netlify_gui/.netlify/` link state so Netlify CLI/MCP deploys remain linked.
    """
    t0 = time.time()
    # NEVER delete OUT_DIR / ".netlify" so siteId link stays intact!
    if rebuild_all and DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    META_DIR.mkdir(parents=True, exist_ok=True)
    RASTERS_DIR.mkdir(parents=True, exist_ok=True)

    catalog = FieldCatalog(base_dir=BASE_DIR)
    visualizer = MultiTemporalVisualizer(catalog=catalog)
    moag_lookup = load_moag_crop_lookup()

    # 1. Write standalone index.html & netlify.toml inside netlify_gui/
    (OUT_DIR / "index.html").write_text(build_static_html(), encoding="utf-8")
    (OUT_DIR / "netlify.toml").write_text(
        '"$schema" = "https://open-api.netlify.com/netlify.schema.json"\n\n'
        '[build]\n'
        '  publish = "."\n\n'
        '[[headers]]\n'
        '  for = "/data/*"\n'
        '  [headers.values]\n'
        '    Cache-Control = "public, max-age=86400"\n\n'
        '[[headers]]\n'
        '  for = "/index.html"\n'
        '  [headers.values]\n'
        '    Cache-Control = "public, max-age=0, must-revalidate"\n',
        encoding="utf-8",
    )

    sev_to_int = {"0": 0, "1": 1, "2+3": 2}
    total_fields = sum(len(v) for v in catalog.era_fields.values())
    done_fields = 0
    total_raster_files = 0

    for era in SUPPORTED_ERAS:
        fields = catalog.era_fields.get(era, [])
        for field_name in fields:
            done_fields += 1
            field_slug = f"{slugify(era)}__{slugify(field_name)}"
            meta_file = META_DIR / f"{field_slug}.json"
            confirmed_crop_info = {
                "crop_en": "Tomato",
                "crop_he": "עגבניה",
                "short": "Tomato",
                "conf_pct": 100,
                "is_ground_truth": True,
                "crop_source": "Ground-Truth Survey",
                "is_broomrape_host": True,
            }
            all_rasters_exist = all(
                (RASTERS_DIR / f"{field_slug}__{slugify(idx)}.json").exists()
                for idx in SUPPORTED_INDICES
            )
            if not rebuild_all and meta_file.exists() and all_rasters_exist:
                # Refresh crop_info inside existing labeled meta JSON without rebuilding rasters
                existing_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                existing_meta["crop_info"] = confirmed_crop_info
                meta_file.write_text(
                    json.dumps(existing_meta, separators=(",", ":")), encoding="utf-8"
                )
                total_raster_files += len(SUPPORTED_INDICES)
                continue

            print(f"[{done_fields:02d}/{total_fields}] Exporting {era} / {field_name} ...")

            # Export per-field metadata (polygon, sample date, Aleket 3x3 patches)
            sample_dt, window_start = catalog.get_sample_date(era, field_name)
            poly_geom = catalog.get_polygon(field_name)
            aleket_patches = catalog.get_aleket_patches(era, field_name)

            sev_counts = {"0": 0, "1": 0, "2+3": 0}
            compact_patches: List[List[Any]] = []
            for p in aleket_patches:
                sg = p["severity_group"]
                sev_counts[sg] = sev_counts.get(sg, 0) + 1
                compact_patches.append([
                    round(float(p["minx"]), 1),
                    round(float(p["miny"]), 1),
                    round(float(p["width"]), 1),
                    round(float(p["height"]), 1),
                    sev_to_int.get(sg, 0),
                ])

            meta_payload = {
                "era": era,
                "field": field_name,
                "crop_info": confirmed_crop_info,
                "sample_date": sample_dt.strftime("%Y-%m-%d") if sample_dt is not None else "Unspecified",
                "window_start": window_start.strftime("%Y-%m-%d") if window_start is not None else "Unspecified",
                "window_days": 60,
                "poly_lines": extract_polygon_lines(poly_geom),
                "aleket_patches": compact_patches,
                "aleket_summary": {
                    "total": len(aleket_patches),
                    "sev_0": sev_counts["0"],
                    "sev_1": sev_counts["1"],
                    "sev_2_3": sev_counts["2+3"],
                },
            }
            meta_file.write_text(
                json.dumps(meta_payload, separators=(",", ":")), encoding="utf-8"
            )

            # Export all 5 indices
            for index_name in SUPPORTED_INDICES:
                idx_slug = slugify(index_name)
                is_stress = index_name == INDEX_STRESS_COMPOSITE
                series = visualizer.get_field_temporal_series(
                    era, field_name, index_name, prefer_raster=True
                )

                scenes_out: List[Dict[str, Any]] = []
                if is_stress:
                    for entry in series:
                        rgb_mm = entry.get("rgb_minmax", entry.get("raster"))
                        rgb_p95 = entry.get("rgb_p95", entry.get("raster"))
                        if rgb_mm is None:
                            continue
                        h, w = rgb_mm.shape[:2]
                        scenes_out.append({
                            "date": entry["date"],
                            "dbs": entry.get("dbs"),
                            "mean": round(float(entry["mean"]), 4) if entry.get("mean") is not None else None,
                            "pixel_count": int(entry.get("pixel_count") or 0),
                            "source": entry.get("source", "GeoTIFF"),
                            "bbox": [round(float(v), 2) for v in entry["bbox"]],
                            "h": int(h),
                            "w": int(w),
                            "png_minmax": encode_rgb_png_data_uri(rgb_mm),
                            "png_p95": encode_rgb_png_data_uri(rgb_p95) if rgb_p95 is not None else None,
                        })
                    bundle_payload = {
                        "era": era,
                        "field": field_name,
                        "index": index_name,
                        "is_stress": True,
                        "scenes": scenes_out,
                    }
                else:
                    valid_arrays = [
                        e["raster"][np.isfinite(e["raster"])]
                        for e in series
                        if e.get("raster") is not None
                    ]
                    valid_arrays = [v for v in valid_arrays if len(v) > 0]
                    if valid_arrays:
                        all_vals = np.concatenate(valid_arrays)
                        vmin_p1 = float(np.percentile(all_vals, 1.0))
                        vmax_p99 = float(np.percentile(all_vals, 99.0))
                        if vmax_p99 <= vmin_p1:
                            vmax_p99 = vmin_p1 + 0.1
                        raw_min = float(np.min(all_vals))
                        raw_max = float(np.max(all_vals))
                        if raw_max <= raw_min:
                            raw_max = raw_min + 1e-4
                    else:
                        vmin_p1, vmax_p99, raw_min, raw_max = 0.0, 1.0, 0.0, 1.0

                    for entry in series:
                        grid = entry.get("raster")
                        if grid is None:
                            continue
                        h, w = grid.shape[:2]
                        scenes_out.append({
                            "date": entry["date"],
                            "dbs": entry.get("dbs"),
                            "mean": round(float(entry["mean"]), 4) if entry.get("mean") is not None else None,
                            "pixel_count": int(entry.get("pixel_count") or 0),
                            "source": entry.get("source", "GeoTIFF"),
                            "bbox": [round(float(v), 2) for v in entry["bbox"]],
                            "h": int(h),
                            "w": int(w),
                            "b64": encode_scalar_grid_uint16(grid, raw_min, raw_max),
                        })

                    bundle_payload = {
                        "era": era,
                        "field": field_name,
                        "index": index_name,
                        "is_stress": False,
                        "vmin_p1": round(vmin_p1, 5),
                        "vmax_p99": round(vmax_p99, 5),
                        "raw_min": round(raw_min, 6),
                        "raw_max": round(raw_max, 6),
                        "scenes": scenes_out,
                    }

                (RASTERS_DIR / f"{field_slug}__{idx_slug}.json").write_text(
                    json.dumps(bundle_payload, separators=(",", ":")), encoding="utf-8"
                )
                total_raster_files += 1

    # 2. Export all 70 multi-season historical field-seasons (2020–2025)
    multiseason_map, crop_by_field_season, ms_seasons, ms_rasters = export_multiseason_fields(
        catalog, moag_lookup=moag_lookup, rebuild_all=rebuild_all
    )
    total_raster_files += ms_rasters

    # 3. Write updated catalog.json (with multiseason_by_field, crop_by_field_season & RdYlGn LUT)
    catalog_payload = {
        "eras": SUPPORTED_ERAS,
        "fields_by_era": catalog.era_fields,
        "multiseason_by_field": multiseason_map,
        "crop_by_field_season": crop_by_field_season,
        "indices": SUPPORTED_INDICES,
        "fixed_scale_ranges": {k: list(v) for k, v in FIXED_SCALE_RANGES.items()},
        "rdylgn_lut": build_rdylgn_lut(),
    }
    (DATA_DIR / "catalog.json").write_text(
        json.dumps(catalog_payload, separators=(",", ":")), encoding="utf-8"
    )

    total_bytes = sum(f.stat().st_size for f in OUT_DIR.rglob("*") if f.is_file())
    elapsed = time.time() - t0
    print("=" * 72)
    print(f"Static GUI Export Complete in {elapsed:.1f}s")
    print(f"Output Directory    : {OUT_DIR.resolve()}")
    print(f"Labeled Fields      : {done_fields} | Prior Seasons Exported: {ms_seasons}")
    print(f"Total Raster Bundles: {total_raster_files}")
    print(f"Total Site Size     : {total_bytes / (1024**2):.2f} MB")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export static public Netlify GUI.")
    parser.add_argument(
        "--rebuild-all",
        action="store_true",
        help="Re-export all 38 existing labeled fields in addition to the 70 prior seasons.",
    )
    args = parser.parse_args()
    export_static_site(rebuild_all=args.rebuild_all)
