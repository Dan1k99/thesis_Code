"""
Web Application Server for Multi-Temporal Field Index Visualizer.

Provides a standalone, modern web interface with a local HTTP server on http://127.0.0.1:8080.
Allows interactive selection of agricultural fields across eras, spectral indices,
and normalization modes, rendering high-resolution 8-panel spatial heatmaps directly in the browser
strictly within the 60-day sampling window (0 <= DBS <= 60), accompanied by ground-truth sample dates
and observation records tables.
"""

import argparse
import io
import json
import os
import socket
import sys
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure local module import
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from field_index_visualizer import (
    FieldCatalog,
    MultiTemporalVisualizer,
    ERA_HISTORICAL,
    ERA_2025,
    ERA_2026,
    INDEX_NDVI,
    INDEX_GNDVI,
    INDEX_GREEN_RED,
    INDEX_NDVI_NORM,
    INDEX_STRESS_COMPOSITE,
    SUPPORTED_ERAS,
    SUPPORTED_INDICES,
    FIXED_SCALE_RANGES,
    FIELD_SAMPLE_DATES,
)

# Global visualizer instance, render lock, and PNG cache
CATALOG = FieldCatalog(base_dir=BASE_DIR)
VISUALIZER = MultiTemporalVisualizer(catalog=CATALOG)
_RENDER_LOCK = threading.Lock()
_RENDER_PNG_CACHE: Dict[Tuple[str, str, str, str, str, bool, int], bytes] = {}

HTML_PAGE = """<!DOCTYPE html>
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

        /* Top Navigation Header */
        header {
            background: linear-gradient(180deg, #111827 0%, rgba(17, 24, 39, 0.95) 100%);
            border-bottom: 1px solid var(--border-color);
            padding: 16px 32px;
            display: flex;
            align-items: center;
            justify-content: space-between;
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

        /* Main Container */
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
            }
        }

        /* Left Control Panel Sidebar */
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

        select, input[type="text"] {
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

        select:focus, input[type="text"]:focus {
            border-color: var(--accent-green);
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
        }

        /* Index Selection Buttons */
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

        /* Aleket Severity Toggle & Legend */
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

        /* Action Buttons */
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
            margin-top: 8px;
        }

        .btn-render:hover {
            background: linear-gradient(135deg, #059669 0%, #047857 100%);
            box-shadow: 0 6px 20px rgba(16, 185, 129, 0.45);
            transform: translateY(-1px);
        }

        .btn-render:active {
            transform: translateY(0);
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

        /* Right Content Canvas Area */
        .display-area {
            display: flex;
            flex-direction: column;
            gap: 24px;
        }

        /* Top Metrics Banner */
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
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-primary);
            font-family: 'JetBrains Mono', monospace;
        }

        /* Canvas Frame */
        .image-card {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            padding: 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 520px;
            position: relative;
            box-shadow: var(--shadow);
            overflow: hidden;
        }

        .image-card img {
            max-width: 100%;
            height: auto;
            border-radius: var(--radius-md);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
            transition: opacity 0.3s ease;
            cursor: zoom-in;
        }

        /* Loading Spinner */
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
            transition: opacity 0.25s ease;
        }

        .loader-overlay.active {
            opacity: 1;
            pointer-events: all;
        }

        .spinner {
            width: 48px;
            height: 48px;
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

        /* Table Card */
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

        /* Footer */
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
                <p>Interactive Remote Sensing Canopy Analysis</p>
            </div>
        </div>
        <div class="header-badges">
            <span class="badge badge-live">Local Web GUI Active</span>
            <span class="badge badge-crs">CRS: EPSG:32636</span>
        </div>
    </header>

    <main>
        <!-- Left Controls Sidebar -->
        <aside class="controls-card">
            <div class="card-header">
                <h2><span>⚙️</span> Selection Parameters</h2>
            </div>

            <!-- Era Dropdown -->
            <div class="form-group">
                <label for="era-select">Observation Era / Year</label>
                <select id="era-select" onchange="onEraChanged()"></select>
            </div>

            <!-- Field ID Dropdown -->
            <div class="form-group">
                <label for="field-select">Field ID / Boundary (<span id="field-count">0</span> available)</label>
                <select id="field-select" onchange="onFieldChanged()"></select>
            </div>

            <!-- Spectral Index & Stress Composite -->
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

            <!-- Aleket Severity Patches Overlay Button -->
            <div class="form-group">
                <label>Ground-Truth Aleket Overlay</label>
                <button type="button" id="btn-aleket" class="btn-aleket" onclick="toggleAleketPatches()">
                    <span>🎯 Show Aleket Patches (3&times;3)</span>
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
            </div>

            <!-- Normalization Mode -->
            <div class="form-group">
                <label for="norm-select">Color Normalization</label>
                <select id="norm-select" onchange="renderPlot()">
                    <option value="field_min_max" selected>Field Min-Max (Locked Across Dates)</option>
                    <option value="fixed_scientific">Fixed Scientific Scale</option>
                </select>
            </div>

            <!-- Data Source Mode -->
            <div class="form-group">
                <label for="source-select">Data Engine</label>
                <select id="source-select" onchange="renderPlot()">
                    <option value="auto" selected>Auto (GeoTIFF with CSV Fallback)</option>
                    <option value="raster_only">Direct GeoTIFF Rasters Only</option>
                    <option value="csv_only">Point/Pixel CSV Interpolation Only</option>
                </select>
            </div>

            <!-- Action Buttons -->
            <button class="btn-render" onclick="renderPlot()">
                <span>⚡</span> Render All Spatial Heatmaps
            </button>
            <button class="btn-download" onclick="downloadPlot()">
                <span>📥</span> Download 300 DPI Publication Figure
            </button>
        </aside>

        <!-- Right Content Area -->
        <section class="display-area">
            <!-- Metrics Banner -->
            <div class="metrics-banner">
                <div class="metric-item">
                    <span class="metric-label">Active Field</span>
                    <span class="metric-val" id="metric-field">-</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Ground-Truth Sample Date</span>
                    <span class="metric-val" id="metric-sample-date" style="color: #f59e0b;">-</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">60-Day Window (0 &le; DBS &le; 60)</span>
                    <span class="metric-val" id="metric-window" style="color: #3b82f6;">-</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Selected Index</span>
                    <span class="metric-val" id="metric-index">NDVI</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Grid & Colormap</span>
                    <span class="metric-val" id="metric-grid" style="color: #10b981;">RdYlGn Grid</span>
                </div>
            </div>

            <!-- Heatmap Display Card -->
            <div class="image-card">
                <div class="loader-overlay" id="loader">
                    <div class="spinner"></div>
                    <div class="loader-text">Extracting multi-temporal rasters & computing indices...</div>
                </div>
                <img id="heatmap-img" src="" alt="Multi-Temporal Spatial Heatmap" style="display: none;" onclick="openFullscreen()">
            </div>

            <!-- Observation Data Table Card -->
            <div class="table-card">
                <div class="table-header">
                    <div class="table-title">
                        <span class="brand-icon" style="width: 28px; height: 28px; font-size: 14px;">📋</span>
                        <h3>All Multi-Temporal Observation Records</h3>
                    </div>
                    <span class="badge badge-live" style="font-size: 0.72rem;">Strict Temporal Filter: 0 &le; DBS &le; 60 days</span>
                </div>
                <p class="table-subtitle" id="table-subtitle">
                    Loading temporal observation timeline...
                </p>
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

    <footer>
        Multi-Temporal Field Index Visualizer • Geospatial Remote Sensing Pipeline • UTM Zone 36N (EPSG:32636)
    </footer>

    <script>
        let catalogData = null;
        let selectedIndex = "NDVI";
        let showAleket = false;

        // Fetch catalog configuration on page load
        async function initApp() {
            try {
                const res = await fetch("/api/catalog");
                catalogData = await res.json();

                // Populate Era dropdown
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
                alert("Could not connect to the backend server. Please check your terminal.");
            }
        }

        function onEraChanged() {
            const era = document.getElementById("era-select").value;
            const fields = catalogData.fields_by_era[era] || [];
            const fieldSelect = document.getElementById("field-select");
            const fieldCount = document.getElementById("field-count");

            fieldSelect.innerHTML = "";
            fieldCount.textContent = fields.length;

            fields.forEach(f => {
                const opt = document.createElement("option");
                opt.value = f;
                opt.textContent = f;
                fieldSelect.appendChild(opt);
            });

            if (fields.length > 0) {
                fieldSelect.value = fields[0];
            }

            onFieldChanged();
        }

        function onFieldChanged() {
            const field = document.getElementById("field-select").value;
            document.getElementById("metric-field").textContent = field || "None";
            document.getElementById("metric-index").textContent = selectedIndex;
            renderPlot();
        }

        function selectIndex(idx) {
            selectedIndex = idx;
            document.querySelectorAll(".index-option").forEach(el => {
                if (el.getAttribute("data-index") === idx) {
                    el.classList.add("active");
                } else {
                    el.classList.remove("active");
                }
            });
            document.getElementById("metric-index").textContent = selectedIndex;
            renderPlot();
        }

        function toggleAleketPatches() {
            showAleket = !showAleket;
            const btn = document.getElementById("btn-aleket");
            const badge = document.getElementById("aleket-status-badge");
            if (showAleket) {
                btn.classList.add("active");
                badge.textContent = "ON";
            } else {
                btn.classList.remove("active");
                badge.textContent = "OFF";
            }
            renderPlot();
        }

        function getQueryParams(dpi = 150) {
            const era = document.getElementById("era-select").value;
            const field = document.getElementById("field-select").value;
            const norm = document.getElementById("norm-select").value;
            const source = document.getElementById("source-select").value;

            return new URLSearchParams({
                era: era,
                field: field,
                index: selectedIndex,
                norm: norm,
                source: source,
                aleket: showAleket ? "1" : "0",
                dpi: dpi,
            });
        }

        async function loadFieldData() {
            const era = document.getElementById("era-select").value;
            const field = document.getElementById("field-select").value;
            const source = document.getElementById("source-select").value;
            if (!field) return;

            try {
                const params = new URLSearchParams({
                    era: era,
                    field: field,
                    index: selectedIndex,
                    source: source,
                });
                const res = await fetch("/api/field_data?" + params.toString());
                const data = await res.json();

                // Update sample date and window in top metrics banner
                document.getElementById("metric-sample-date").textContent = data.sample_date || "Unknown";
                document.getElementById("metric-window").textContent = (data.window_start && data.sample_date) 
                    ? `${data.window_start} → ${data.sample_date}` 
                    : "Unknown";
                const cmapLabel = selectedIndex === "Stress_Composite" ? "True-Color RGB (R:Red, G:Green, B:Blue)" : "RdYlGn";
                document.getElementById("metric-grid").textContent = `${cmapLabel} (${data.total_available} Scenes)`;

                // Update Aleket patch counts in sidebar legend
                if (data.aleket_summary) {
                    document.getElementById("aleket-cnt-0").textContent = data.aleket_summary.sev_0 || 0;
                    document.getElementById("aleket-cnt-1").textContent = data.aleket_summary.sev_1 || 0;
                    document.getElementById("aleket-cnt-23").textContent = data.aleket_summary.sev_2_3 || 0;
                }

                const subtitle = document.getElementById("table-subtitle");
                subtitle.textContent = `Showing all ${data.total_available} observation scenes for ${data.field} strictly within the 60-day sampling window leading up to sample date (${data.sample_date}). All scenes displayed in spatial heatmap grid.`;

                const tbody = document.getElementById("observation-tbody");
                tbody.innerHTML = "";

                if (!data.observations || data.observations.length === 0) {
                    tbody.innerHTML = `<tr><td colspan="6" class="table-empty">No observations found within the 60-day sampling window (0 &le; DBS &le; 60) for ${data.field}.</td></tr>`;
                    return;
                }

                data.observations.forEach(obs => {
                    const tr = document.createElement("tr");

                    // Panel column
                    const tdPanel = document.createElement("td");
                    if (obs.is_displayed) {
                        tdPanel.innerHTML = `<span class="badge-panel">${obs.panel}</span>`;
                    } else {
                        tdPanel.innerHTML = `<span style="color: var(--text-muted); font-size: 0.8rem;">-</span>`;
                    }
                    tr.appendChild(tdPanel);

                    // Date column
                    const tdDate = document.createElement("td");
                    tdDate.className = "metric-mono";
                    tdDate.textContent = obs.date;
                    tr.appendChild(tdDate);

                    // DBS column
                    const tdDbs = document.createElement("td");
                    if (obs.dbs === 0) {
                        tdDbs.innerHTML = `<span class="badge-dbs-zero">0d (Sample Date)</span>`;
                    } else if (obs.dbs !== null && obs.dbs !== undefined) {
                        tdDbs.innerHTML = `<span class="badge-dbs">${obs.dbs}d before</span>`;
                    } else {
                        tdDbs.innerHTML = `<span style="color: var(--text-muted);">-</span>`;
                    }
                    tr.appendChild(tdDbs);

                    // Mean column
                    const tdMean = document.createElement("td");
                    tdMean.className = "metric-mono";
                    tdMean.textContent = obs.mean !== null ? obs.mean.toFixed(3) : "-";
                    tr.appendChild(tdMean);

                    // Pixel count column
                    const tdPixels = document.createElement("td");
                    tdPixels.className = "metric-mono";
                    tdPixels.textContent = obs.pixel_count ? obs.pixel_count.toLocaleString() : "0";
                    tr.appendChild(tdPixels);

                    // Data Engine column
                    const tdSource = document.createElement("td");
                    tdSource.innerHTML = `<span class="badge-source">${obs.source}</span>`;
                    tr.appendChild(tdSource);

                    tbody.appendChild(tr);
                });
            } catch (err) {
                console.error("Failed to load field observation data:", err);
            }
        }

        async function renderPlot() {
            const field = document.getElementById("field-select").value;
            if (!field) return;

            const loader = document.getElementById("loader");
            const img = document.getElementById("heatmap-img");

            loader.classList.add("active");

            // Refresh table data concurrently
            loadFieldData();

            const params = getQueryParams(150);
            const url = "/api/render?" + params.toString();

            // Pre-load image to avoid flicker
            const tempImg = new Image();
            tempImg.onload = () => {
                img.src = url;
                img.style.display = "block";
                loader.classList.remove("active");
            };
            tempImg.onerror = () => {
                loader.classList.remove("active");
                alert("Error rendering field raster heatmap. Please verify field data.");
            };
            tempImg.src = url;
        }

        function downloadPlot() {
            const params = getQueryParams(300);
            window.open("/api/download?" + params.toString(), "_blank");
        }

        function openFullscreen() {
            const img = document.getElementById("heatmap-img");
            if (img && img.src) {
                window.open(img.src, "_blank");
            }
        }

        // Initialize on DOM load
        window.addEventListener("DOMContentLoaded", initApp);
    </script>
</body>
</html>
"""


class VisualizerHTTPHandler(BaseHTTPRequestHandler):
    """Multi-threaded HTTP request handler for the visualizer web interface."""

    def log_message(self, format: str, *args: Any) -> None:
        """Quiet HTTP logging for clean terminal presentation."""
        pass

    def do_GET(self) -> None:
        """Handles incoming GET requests."""
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query_params = urllib.parse.parse_qs(parsed.query)

        # 1. Root / UI page
        if path in ["/", "/index.html"]:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        # 2. Catalog API
        if path == "/api/catalog":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            data = {
                "eras": SUPPORTED_ERAS,
                "fields_by_era": CATALOG.era_fields,
                "indices": SUPPORTED_INDICES,
                "fixed_scale_ranges": FIXED_SCALE_RANGES,
            }
            self.wfile.write(json.dumps(data).encode("utf-8"))
            return

        # 3. Field Observation Data API (Strictly within 60-day window)
        if path == "/api/field_data":
            era = query_params.get("era", [ERA_2025])[0]
            field = query_params.get("field", ["Gonen_2025"])[0]
            index_name = query_params.get("index", [INDEX_NDVI])[0]
            source_mode = query_params.get("source", ["auto"])[0]

            prefer_raster = source_mode in ["auto", "raster_only"]
            if source_mode == "csv_only":
                prefer_raster = False

            try:
                sample_dt, window_start = CATALOG.get_sample_date(era, field)
                temporal_series = VISUALIZER.get_field_temporal_series(
                    era, field, index_name, prefer_raster=prefer_raster
                )
                aleket_patches = CATALOG.get_aleket_patches(era, field)
                sev_counts = {"0": 0, "1": 0, "2+3": 0}
                for p in aleket_patches:
                    sev_counts[p["severity_group"]] = sev_counts.get(p["severity_group"], 0) + 1

                total_available = len(temporal_series)
                observations = []
                for i, entry in enumerate(temporal_series):
                    panel_label = f"T{i + 1}"
                    observations.append({
                        "panel": panel_label,
                        "is_displayed": True,
                        "date": entry["date"],
                        "dbs": entry.get("dbs"),
                        "mean": round(float(entry["mean"]), 3) if entry.get("mean") is not None else None,
                        "pixel_count": int(entry["pixel_count"]) if entry.get("pixel_count") is not None else 0,
                        "source": entry.get("source", "GeoTIFF"),
                    })

                resp = {
                    "era": era,
                    "field": field,
                    "index": index_name,
                    "sample_date": sample_dt.strftime("%Y-%m-%d") if sample_dt is not None else "Unspecified",
                    "window_start": window_start.strftime("%Y-%m-%d") if window_start is not None else "Unspecified",
                    "window_days": 60,
                    "total_available": total_available,
                    "observations": observations,
                    "aleket_summary": {
                        "total": len(aleket_patches),
                        "sev_0": sev_counts["0"],
                        "sev_1": sev_counts["1"],
                        "sev_2_3": sev_counts["2+3"],
                    },
                }

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return
            except Exception as exc:
                self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                err_payload = json.dumps({"error": str(exc)}).encode("utf-8")
                self.wfile.write(err_payload)
                return

        # 4. Render Heatmap API (with thread-safe Matplotlib rendering and in-memory PNG cache)
        if path in ["/api/render", "/api/download"]:
            era = query_params.get("era", [ERA_2025])[0]
            field = query_params.get("field", ["Gonen_2025"])[0]
            index_name = query_params.get("index", [INDEX_NDVI])[0]
            norm_mode = query_params.get("norm", ["field_min_max"])[0]
            source_mode = query_params.get("source", ["auto"])[0]
            show_aleket = query_params.get("aleket", ["0"])[0] in ("1", "true", "True")
            dpi_val = int(query_params.get("dpi", [150])[0])

            cache_key = (era, field, index_name, norm_mode, source_mode, show_aleket, dpi_val)

            try:
                if cache_key in _RENDER_PNG_CACHE:
                    png_bytes = _RENDER_PNG_CACHE[cache_key]
                else:
                    with _RENDER_LOCK:
                        if cache_key in _RENDER_PNG_CACHE:
                            png_bytes = _RENDER_PNG_CACHE[cache_key]
                        else:
                            fig = VISUALIZER.plot_field(
                                era=era,
                                field_name=field,
                                index_name=index_name,
                                normalization_mode=norm_mode,
                                data_source=source_mode,
                                show_aleket=show_aleket,
                            )

                            buf = io.BytesIO()
                            if path == "/api/download":
                                fig.savefig(buf, format="png", dpi=dpi_val, bbox_inches="tight")
                            else:
                                fig.savefig(buf, format="png", dpi=min(dpi_val, 120))
                            plt.close(fig)
                            buf.seek(0)
                            png_bytes = buf.getvalue()

                            if len(_RENDER_PNG_CACHE) >= 64:
                                _RENDER_PNG_CACHE.clear()
                            _RENDER_PNG_CACHE[cache_key] = png_bytes

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))

                if path == "/api/download":
                    aleket_tag = "_aleket" if show_aleket else ""
                    filename = f"{field}_{index_name}_{era.split()[0]}{aleket_tag}_300dpi.png"
                    self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                else:
                    self.send_header("Cache-Control", "private, max-age=300")

                self.end_headers()
                self.wfile.write(png_bytes)
                return
            except Exception as exc:
                self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                err_payload = json.dumps({"error": str(exc)}).encode("utf-8")
                self.wfile.write(err_payload)
                return

        # Not found
        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()


def find_available_port(start_port: int = 8080, max_attempts: int = 20) -> int:
    """Finds an available local port starting from start_port."""
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start_port


def launch_web_server(port: int = 8080, open_browser: bool = True) -> ThreadingHTTPServer:
    """
    Starts the local HTTP web server and prints the local URL.

    Parameters
    ----------
    port : int
        Desired port number (default: 8080).
    open_browser : bool
        Whether to open the default web browser automatically.

    Returns
    -------
    ThreadingHTTPServer
        Running server instance.
    """
    actual_port = find_available_port(port)
    server_address = ("127.0.0.1", actual_port)
    httpd = ThreadingHTTPServer(server_address, VisualizerHTTPHandler)
    url = f"http://127.0.0.1:{actual_port}"

    # Ensure UTF-8 output on Windows if supported
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    border = "=" * 80
    print("\n" + border)
    print("  Multi-Temporal Field Index Visualizer Web Application")
    print(f"  Local Web Server URL: {url}")
    print("  Serving interactive 8-panel spatial heatmaps across all eras")
    print("  Strict temporal filter enforced: 0 <= DBS <= 60 days from sample date")
    print("  Press Ctrl+C in this terminal to stop the server")
    print(border + "\n")

    if open_browser:
        webbrowser.open(url)

    return httpd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Temporal Field Index Visualizer Web Server")
    parser.add_argument("--port", type=int, default=8080, help="Local port to bind server to")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    server = launch_web_server(port=args.port, open_browser=not args.no_browser)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web server. Goodbye!")
        server.server_close()
