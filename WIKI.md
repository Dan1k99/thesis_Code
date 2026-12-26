# Project Architecture & Knowledge Base (`WIKI.md`)

> [!IMPORTANT]
> **Agent Directive**: Consult this `WIKI.md` **before** reading, modifying, or running code in this repository, and **update** it whenever the project architecture, dataset locations, or core scripts change.

---

## 1. Scientific & Project Overview

This repository implements an end-to-end geospatial and machine learning/deep learning research pipeline for early detection and severity assessment of **Egyptian Broomrape (*Phelipanche aegyptiaca* / *Orobanche* spp., Hebrew: *Aleket*)** infestation in processing tomato fields using multi-temporal, multi-constellation satellite imagery across three distinct eras:

1. **Historical Era (`2010–2012`)**: RapidEye MSI (`5.0 m` native spatial resolution; 5 spectral bands: Blue, Green, Red, Red Edge, NIR), covering 17 commercial agricultural fields with sparse revisit cadence ($T \in [2, 5]$ scenes within the 56–60 day pre-sampling window).
2. **2025 Surveillance Era (`2025`)**: PlanetScope SuperDove (`3.0 m` native spatial resolution; 8-band/4-band surface reflectance `analytic_8b_sr_udm2` / `analytic_sr_udm2`), covering 10 commercial fields with dense revisit cadence ($T \in [10, 12]$ scenes).
3. **2026 Early-Season Era (`2026`)**: PlanetScope (`3.0 m`) & Sentinel-2 (`10.0 m`), covering 4 early-season fields ($T \in [5, 8]$ scenes).

### Target Variable (`Aleket_cnt` / Infestation Severity)
Ground-truth field surveys record broomrape shoot counts or categorical severity at GPS sample locations:
- **4-Tier Categorization** (standard in EDA & 2025 analysis): `0` (Healthy), `1` (Low), `2` (Medium), `3` (Severe).
- **3-Tier Unified Contract** (used in multi-era XGBoost & Deep Learning models):
  - `Class 0`: Healthy (`0` shoots)
  - `Class 1`: Low (`1` shoot)
  - `Class 2`: Severe (`2+` shoots)
  - `Sentinel -100`: Unannotated/unlabeled field pixels (masked out during supervised loss evaluation).

---

## 2. Main Datasets & Where Everything Is Placed

### A. Unified Master Dataset Directory: [datasets/](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/datasets)
The **canonical, outlier-purged** tabular and tensor datasets are consolidated under `datasets/`, organized by **Era** (`historical`, `2025`, `2026`) and **Granularity Tier**:

```text
datasets/
├── historical/
│   ├── sample_level/      # Tier 1: Ground-truth sample point temporal trajectories (*_long_features.csv)
│   ├── pixel_level/       # Tier 2: All field pixels with VIs, spatial/temporal relative anomalies & GLCM (*_pixel_features.csv)
│   └── 5_band/            # Tier 3: Raw & normalized 5-band (Blue, Green, Red, RedEdge, NIR) pixel series (*_pixel_5bands.csv)
├── 2025/
│   ├── sample_level/      # Tier 1 sample-point trajectories for 2025 fields
│   ├── pixel_level/       # Tier 2 pixel-level VI & texture trajectories for 2025 fields
│   └── 5_band/            # Tier 3 5-band reflectance & normalized pixel series for 2025 fields
├── 2026/
│   ├── sample_level/      # Tier 1 sample-point trajectories for 2026 fields
│   ├── pixel_level/       # Tier 2 pixel-level VI & texture trajectories for 2026 fields
│   └── 5_band/            # Tier 3 5-band reflectance & normalized pixel series for 2026 fields
├── multiseason/           # Unlabeled 5-prior-season historical archive for the 14 active 2025–2026 fields (70 field-seasons; Aleket_cnt=NaN, Point_ID=NaN)
│   └── {2020..2025}/
│       ├── pixel_level/   # Tier 2 (22 cols, identical schema to 2025/2026; 1-to-1 co-registered 3.0m Pixel_ID across all 5 seasons)
│       └── 5_band/        # Tier 3 (24 cols, raw + [P1,P99] & P95 normalized bands; RedEdge strictly NaN on 4-band 2020 dates)
├── spatiotemporal_cubes_2025/       # 4D tensor cubes (.npz) for 2025 fields: shape (T, 5, H, W) at 3.0m UTM 36N
├── spatiotemporal_cubes_multi_era/  # Harmonized 3.0m UTM 36N 4D tensor cubes (.npz) across eras with 3-tier y_mask
└── stress_composites_cache/         # Pre-computed 3-channel True-Color RGB (R=Red, G=Green, B=Blue) grids for the Web GUI
```

> [!NOTE]
> **Portable ZIP Archives (for Google Colab / Cloud GPU Training)**:
> - [datasets.zip](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/datasets.zip) / [datasets_multi_era.zip](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/datasets_multi_era.zip): Full consolidated multi-era datasets.
> - [datasets_tier2_pixel_level.zip](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/datasets_tier2_pixel_level.zip): Full unfiltered Tier 2 (`pixel_level`) archive (`distance_from_border >= 0m`).
> - [dataset_tier2_20m_buffer.zip](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/dataset_tier2_20m_buffer.zip) & [dataset_tier2_20m_buffer/](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/dataset_tier2_20m_buffer) (built via [build_tier2_20m_buffer_dataset.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_tier2_20m_buffer_dataset.py)): 20-meter inward border-filtered Tier 2 (`pixel_level`) dataset (`distance_from_border > 20.0m` for all labeled pixels, retaining full field polygon coordinates for UTM 36N footprint visualization) used by [deep_learning_notebooks/colab_deep_tier2_vi.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/colab_deep_tier2_vi.ipynb).
> - [datasets_5band.zip](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/datasets_5band.zip): Tier 3 (`5_band`) archive.
> - [spatiotemporal_cubes_multi_era.zip](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/spatiotemporal_cubes_multi_era.zip): Pre-extracted `.npz` 4D tensor cubes for ConvGRU models.

### B. Legacy / Upstream Working Directories (Synchronized with `datasets/`)
These flat directories are populated directly by the feature-extraction scripts and then consolidated into `datasets/` via [organize_datasets.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/organize_datasets.py):
- **Sample-Level (Tier 1)**: `field_temporal_datasets_long/`, `field_temporal_datasets_long_2025/`, `field_temporal_datasets_long_2026/`
- **Pixel-Level VIs (Tier 2)**: `pixel_temporal_datasets_long/`, `pixel_temporal_datasets_long_2025/`, `pixel_temporal_datasets_long_2026/`
- **Pixel-Level 5-Band (Tier 3)**: `pixel_temporal_datasets_long_historical_5bands/`, `pixel_temporal_datasets_long_2025_5bands/`, `pixel_temporal_datasets_long_2026_5bands/`

### C. Raw Satellite Rasters & Metadata: [data/](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/data)
- `data/raw_chips/`: Historical (2010–2012) RapidEye surface reflectance GeoTIFFs (`*_Analytic_SR_clip.tif`) and UDM masks.
- `data/raw_chips_2025/`: 2025 PlanetScope SuperDove GeoTIFFs (`*_3B_AnalyticMS_SR_8b_clip.tif`) and `*_udm2_clip.tif`.
- `data/raw_chips_2026/`: 2026 PlanetScope / Sentinel-2 GeoTIFFs and UDM2 masks.
- `data/raw_chips_multiseason/{2020..2025}/`: 5-season historical PlanetScope archive (257 SR + 257 UDM2 GeoTIFFs, 348.6 MB) clipped to the 14 active 2025–2026 field polygons (+15 m metric buffer) over each field's 56-day pre-sampling window (`2021–2025`: 100% 8-band `analytic_8b_sr_udm2`; `2020`: 7× 8-band + 36× 4-band `analytic_sr_udm2`). Order payloads, ledger, and rasterio verification live in `planned_orders_multiseason/`.
- `gadashAndGonenChips/`: Supplemental high-density chips for Havat Gadash and Gonen fields.
- [data/chip_to_field_mapping.csv](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/data/chip_to_field_mapping.csv): Master lookup table mapping every raw GeoTIFF chip to its corresponding agricultural field and acquisition date.

### D. Geospatial Vectors (QGIS / GeoPackages) & Ground-Truth Tables
- [qgis/all_layers.gpkg](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/qgis/all_layers.gpkg): Original multi-layer GeoPackage containing ground-truth survey points.
- [qgis/all_layers_with_polygons.gpkg](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/qgis/all_layers_with_polygons.gpkg): Master vector GeoPackage containing exact field boundary polygons and survey layers.
- [qgis/cached_field_polygons_32636.gpkg](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/qgis/cached_field_polygons_32636.gpkg): Pre-projected metric field polygons in **UTM Zone 36N (`EPSG:32636`)**.
- [qgis/gonen_8_poly.gpkg](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/qgis/gonen_8_poly.gpkg): The 8 agronomic management sub-polygons for the Gonen 2025 field (`west_up`, `west_center_up`, `east_center_up`, `east_up`, `west_down`, `west_center_down`, `east_center_down`, `east_down`).
- `extracted_layers/`: Individual `.gpkg` vector files per field extracted from `qgis/all_layers.gpkg`.
- `extracted_tables/`: Raw unmodified CSV attribute tables extracted from the `.gpkg` layers.
- `clean_tables/`: Standardized ground-truth CSV tables with validated `Aleket_cnt` target severity scores and [clean_tables/flagged_outliers.csv](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/clean_tables/flagged_outliers.csv).
- `outlier_images/`: Confirmed corrupted/cloud-contaminated or incomplete satellite scenes and [outlier_images/outliers_manifest.csv](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/outlier_images/outliers_manifest.csv), managed by [purge_outliers_and_sync.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/purge_outliers_and_sync.py).

---

## 3. Core Architecture & Pipeline Flow

```mermaid
flowchart TD
    A["qgis/*.gpkg (Survey Points & Field Polygons)"] --> B["extracted_layers/ & clean_tables/"]
    P["Planet & Sentinel-2 APIs"] --> C["data/raw_chips* (Surface Reflectance GeoTIFFs)"]
    B --> D["Feature & Pixel Extraction Scripts (build_*_datasets.py)"]
    C --> D
    D --> E["Purge Confirmed Scene Outliers (purge_outliers_and_sync.py)"]
    E --> F["Consolidate Master Hierarchy (organize_datasets.py -> datasets/)"]
    F --> G["Precompute Normalized Bands & Cubes (precompute_normalized_5bands.py / extract_multi_era_cubes.py)"]
    G --> H["Interactive Web GUI (app.py & field_index_visualizer.py)"]
    G --> I["XGBoost Pipelines (01..05_ml_*.ipynb)"]
    G --> J["Time-Aware Deep Learning & ConvGRU (01..02_deep_*.ipynb, colab_deep_tier2_vi.ipynb)"]
```

### Key Python Scripts by Responsibility

#### 1. Data Ingestion, Feature Engineering & Dataset Construction
- [download_2026_planet_data.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/download_2026_planet_data.py): Queries and downloads PlanetScope scenes (requires explicit USER approval before placing orders).
- [dry_run_2025_multiseason_planet.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/dry_run_2025_multiseason_planet.py), [plan_multiseason_planet_orders.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/plan_multiseason_planet_orders.py), [execute_multiseason_planet_orders.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/execute_multiseason_planet_orders.py): Read-only Quick-Search coverage auditor, swath-sharing Orders API v2 planner, and idempotent/resumable downloader + rasterio verifier for the 5-season historical archive (`2020–2025`) over all 14 active 2025–2026 fields.
- [build_pixel_datasets.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_pixel_datasets.py): Vectorized extraction of pixel-level Vegetation Indices (`ndvi`, `gndvi`, `ndre`, `green_red_ratio`, `relative_spatial_ndvi`, `relative_temporal_ndvi`), 3x3 local standard deviation (`ndvi_std`), and 5x5 GLCM texture metrics (`entropy`, `homogeneity`, `asm`).
- [build_5band_pixel_datasets.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_5band_pixel_datasets.py): Extracts 5-band reflectance trajectories (`blue`, `green`, `red`, `red_edge`, `nir`) for Historical and 2025 fields.
- [build_2026_datasets.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_2026_datasets.py), [build_2026_5band_pixel_datasets.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_2026_5band_pixel_datasets.py), [build_2026_sentinel2_datasets.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_2026_sentinel2_datasets.py): Pipeline builders for the 2026 field cohort.
- [build_multiseason_datasets.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_multiseason_datasets.py): Unified parallel builder generating unlabeled Tier 2 (`pixel_level`) and Tier 3 (`5_band` + normalized) datasets across all 70 historical field-seasons (`datasets/multiseason/{2020..2025}/`) with co-registered `3.0 m` `EPSG:32636` grids and strict `NaN` RedEdge handling on 4-band 2020 scenes.
- [extract_moag_crop_history.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/extract_moag_crop_history.py): Queries Israel Ministry of Agriculture (MOAG) public ArcGIS REST FeatureServers (`2020–2026`) via exact `EPSG:32636` polygon overlap for all 14 active fields (`13/13` commercial labeled seasons validated as Tomato) and writes `datasets/multiseason/moag_crop_history_all_seasons.csv` & `moag_crop_validation_labeled_seasons.csv`.
- [add_distance_from_border.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/add_distance_from_border.py): Projects geometries to UTM Zone 36N (`EPSG:32636`) and computes exact metric `distance_from_border_m` for every pixel/sample.
- [detect_temporal_outliers.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/detect_temporal_outliers.py), [export_outlier_images.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/export_outlier_images.py), [purge_outliers_and_sync.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/purge_outliers_and_sync.py): Detects unphysical V-dip NDVI drops or partial captures, exports diagnostic thumbnails, and purges confirmed outlier dates across all CSV datasets and manifests.
- [organize_datasets.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/organize_datasets.py): Validates and synchronizes all flat CSV folders into the structured `datasets/{era}/{tier}/` directory tree.
- [precompute_normalized_5bands.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/precompute_normalized_5bands.py): Computes field-locked `[P1, P99]` (`{band}_norm`) and per-date P95 baseline (`{band}_p95_norm`) normalized bands across all 38 catalog fields and populates `datasets/stress_composites_cache/`.
- [extract_multi_era_cubes.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/extract_multi_era_cubes.py): Warps/harmonizes multi-era rasters to a uniform `3.0 m` UTM Zone 36N grid and exports 4D `.npz` cubes to `datasets/spatiotemporal_cubes_multi_era/`.

#### 2. Interactive Web Visualizer GUI (Local & Public Netlify Deployment)
- [field_index_visualizer.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/field_index_visualizer.py): Core rendering engine (`FieldCatalog`, `MultiTemporalVisualizer`, `CSVInterpolator`) for 8-panel chronological spatial heatmaps and Stress Composites within the 60-day pre-sampling window ($0 \le \text{DBS} \le 60$).
- [app.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/app.py): Local multithreaded web server (`http://127.0.0.1:8080`) providing interactive selection of era, field, spectral index, and normalization mode.
- [export_static_gui.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/export_static_gui.py) & `netlify_gui/`: Static HTML5 Canvas exporter and deployed public Netlify web GUI (`https://broomrape-field-visualizer.netlify.app`) covering all 38 labeled fields + 70 unlabeled historical prior seasons (`2020–2025`, 540 raster bundles) with 1-click Season View switching and optional survey Aleket reference overlays.
- [export_static_gui.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/export_static_gui.py): Exports all 38 fields and 5 spectral indices (`NDVI`, `GNDVI`, `Green/Red`, `NDVI_norm`, `Stress_Composite`) into a standalone static HTML5 Canvas web app under [netlify_gui/](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/netlify_gui) (configured via [netlify.toml](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/netlify.toml)).
- **Public Netlify Site**: Live at `https://broomrape-field-visualizer.netlify.app` (Netlify Site ID: `25d4e574-8ac9-4de5-863c-acc634cea604`, team `dani-mirkin-mf7qez4`).
- [launch_web_gui.bat](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/launch_web_gui.bat) & [run_gui.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/run_gui.py): Entry points for launching the local visualizer.
- [test_visualizer.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/test_visualizer.py) & [test_web_server.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/test_web_server.py): Automated test suites for the catalog, normalization, and HTTP endpoints.

#### 3. Statistical Analysis, Spaghetti Plots & Gonen Curve Fitting
- [ml_notebooks/pipeline.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/pipeline.ipynb): Foundational end-to-end exploratory notebook (detailed cell-by-cell in [project_summary.txt](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/project_summary.txt)).
- [ml_notebooks/01_pixel_level.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/01_pixel_level.ipynb) (built via [build_pixel_notebook.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_pixel_notebook.py)): Pixel-level exploratory analysis and spatial distribution study.
- [ml_notebooks/gonen_curve_fitting_analysis.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/gonen_curve_fitting_analysis.ipynb) (built via [build_gonen_notebook.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_gonen_notebook.py), [fit_gonen_trajectories.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/fit_gonen_trajectories.py), [generate_gonen_macro_plots.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/generate_gonen_macro_plots.py)) & [gonen_curve_fitting_report.pdf](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/gonen_curve_fitting_report.pdf): Parametric trajectory curve-fitting and sub-polygon analysis for Gonen 2025.
- Border Buffer & Global Trend Scripts: [plot_buffer_std_2025.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/plot_buffer_std_2025.py), [plot_buffer_std_historical.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/plot_buffer_std_historical.py), [plot_era_buffer_std_ndvi.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/plot_era_buffer_std_ndvi.py), [plot_pixel_buffer_std.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/plot_pixel_buffer_std.py), [run_global_spatiotemporal_analysis.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/run_global_spatiotemporal_analysis.py) (fits a Generalized Additive Mixed Model `y ~ C(Era) + Group * cr(DBS, df=4) + (1 | Field)` across all 31 fields in `historical` + `2025` + `2026`, generating 13 individual 300 DPI spaghetti + GAMM smooth (95% CI) plots and [gamm_summary_all_indices.csv](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/visualizations_global_trends/gamm_summary_all_indices.csv) in [visualizations_global_trends/](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/visualizations_global_trends)).

#### 4. Notebooks Directory Organization (`ml_notebooks/` & `deep_learning_notebooks/`)
- **ML, EDA & Pipeline Notebooks ([ml_notebooks/](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks))**:
  - [ml_notebooks/01_ml_exploratory_data_analysis.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/01_ml_exploratory_data_analysis.ipynb): Multi-era feature distributions, collinearity, and target balance.
  - [ml_notebooks/02_ml_model_xgboost_pipeline_revised.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/02_ml_model_xgboost_pipeline_revised.ipynb): Baseline Leave-One-Field-Out (LOFO) XGBoost pipeline.
  - [ml_notebooks/03_ml_model_interpolated_xgboost.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/03_ml_model_interpolated_xgboost.ipynb): Temporally interpolated feature grid XGBoost experiments.
  - [ml_notebooks/04_ml_model_border_filtered_xgboost.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/04_ml_model_border_filtered_xgboost.ipynb): Edge-effect filtered XGBoost modeling (excluding inward border buffers).
  - [ml_notebooks/05_ml_model_binary_filtered_xgboost.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/05_ml_model_binary_filtered_xgboost.ipynb): Binary infestation detection (`Healthy` vs. `Infested`) with border filtering.
  - [ml_notebooks/01_pixel_level.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/01_pixel_level.ipynb), [ml_notebooks/gonen_curve_fitting_analysis.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/gonen_curve_fitting_analysis.ipynb), [ml_notebooks/pipeline.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/ml_notebooks/pipeline.ipynb): Core exploratory, pixel-level, and Gonen curve-fitting notebooks.
- **Deep Learning Notebooks ([deep_learning_notebooks/](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks))**:
  - [deep_learning_notebooks/01_deep_learning_spatiotemporal_convgru.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/01_deep_learning_spatiotemporal_convgru.ipynb) (generated by [build_deep_learning_notebook.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_deep_learning_notebook.py)): 2025 PlanetScope 4D cube ConvGRU architecture.
  - [deep_learning_notebooks/02_deep_learning_multi_era_convgru.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/02_deep_learning_multi_era_convgru.ipynb) (generated by [build_multi_era_deep_learning_notebook.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_multi_era_deep_learning_notebook.py) / [build_colab_deep_notebook.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_colab_deep_notebook.py)): Multi-era 5-band continuous-time decay ConvGRU across 2010–2026.
  - [deep_learning_notebooks/colab_deep_tier2_vi.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/colab_deep_tier2_vi.ipynb) (generated by [build_colab_tier2_vi_notebook.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_colab_tier2_vi_notebook.py)): Colab-ready Tier 2 (`pixel_level`) Vegetation Index `TimeAwareBroomrapeNet` across 31 fields with mixed-field LOFO batching and true UTM Zone 36N field-footprint visualizations (outputs saved to `visualizations_tier2_vi/`).
  - [deep_learning_notebooks/colab_deep_patches.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/colab_deep_patches.ipynb) (generated by [build_colab_patches_notebook.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_colab_patches_notebook.py)): Colab-ready Tier 2 (`pixel_level`) 2-Class `7×7` Patch 2D CNN + Continuous-Time Decay GRU (`TimeAwarePatchCNNGRU`, 8 spatial channels: 7 VIs + `valid_mask`) with field-relative normalization, within-field pairwise ranking loss, and 24-Train / 7-Locked-Test evaluation (outputs saved to `visualizations_tier2_patches/`).
  - [deep_learning_notebooks/colab_deep_patches_5band.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/colab_deep_patches_5band.ipynb) (generated by [build_colab_patches_5band_notebook.py](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/build_colab_patches_5band_notebook.py)): Colab-ready Tier 3 (`5_band`) 2-Class `7×7` Patch 2D CNN + Continuous-Time Decay GRU (`TimeAwarePatchCNNGRU`, 6 spatial channels: `blue`, `green`, `red`, `red_edge`, `nir` + `valid_mask`) mirroring `colab_deep_patches.ipynb` identically for direct Tier 2 vs. Tier 3 comparison (outputs saved to `visualizations_tier3_5band_patches/`).
  - [deep_learning_notebooks/colab_deep_patches_5band_with_augmentations.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/colab_deep_patches_5band_with_augmentations.ipynb): Tier 3 (`5_band`) `7×7` Patch 2D CNN + GRU baseline with 8× dihedral, spectral gain, illumination, Gaussian noise, and temporal thinning augmentations.
  - [deep_learning_notebooks/colab_deep_patches_5band_augm_hat.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/colab_deep_patches_5band_augm_hat.ipynb): Controlled ablation extending `colab_deep_patches_5band_with_augmentations.ipynb` from 6 to **14 spatial channels** (5 spectral bands + 8 full-field multi-scale morphological profiles: NDVI Black-Hat `r=1,2,3`, NDRE Black-Hat `r=1,2,3`, Red White-Hat `r=1,2` + `valid_mask`) with identical `mid_channels=24` architecture (`29,178` params), `LOFO_EPOCHS=7`, `LOFO_BATCH_SIZE=32`, and 7 locked test fields (outputs saved to `visualizations_tier3_5band_patches_hat/` & `clean_tables_dl_5band_patches_hat/`).
  - [deep_learning_notebooks/colab_deep_patches_5band_ltae.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/colab_deep_patches_5band_ltae.ipynb): Colab-ready Tier 3 (`5_band`) 2-Class `7×7` Patch 2D CNN + L-TAE2d (`PatchCNNLTAE2d`, 6 spatial channels: 5 reflectance bands + `valid_mask`) with continuous phenological positional encoding, multi-head temporal attention, pairwise ranking loss, and Step 7 temporal attention profiles (outputs saved to `visualizations_tier3_5band_patches_ltae/`).
  - [deep_learning_notebooks/colab_deep_patches_tier2_ltae.ipynb](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/deep_learning_notebooks/colab_deep_patches_tier2_ltae.ipynb): Colab-ready Tier 2 (`pixel_level`) 2-Class `7×7` Patch 2D CNN + L-TAE2d (`PatchCNNLTAE2d`, 9 spatial channels: 5 basic spectral indices/bands `ndvi`, `gndvi`, `ndre`, `green_red_ratio`, `green` + 3 `5×5` GLCM texture features `entropy_5x5`, `homogeneity_5x5`, `asm_5x5` + `valid_mask`; excludes derived anomalies and sparse `15×15` GLCM to preserve 2026 10 m Sentinel-2 fields) mirroring `colab_deep_patches_5band_ltae.ipynb` identically for direct Tier 2 vs. Tier 3 L-TAE2d comparison (loads `datasets_tier2_pixel_level.zip` / `dataset_tier2_20m_buffer.zip`, outputs saved to `visualizations_tier2_patches_ltae/`).

---

## 4. Mandatory Rules & Agent Governance

All rules live in [.agents/rules/](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/.agents/rules) and apply to every action in this repository:
1. **Geospatial & CRS Hygiene** ([geospatial_hygiene.md](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/.agents/rules/geospatial_hygiene.md)):
   - Never run distance, buffer, area, or spatial join calculations in `EPSG:4326`. Always project to metric **UTM Zone 36N (`EPSG:32636`)** or Israel TM (`EPSG:2039`).
   - Programmatically `assert` CRS equality before `rasterio.mask` or `src.index(x, y)`.
2. **Scientific Integrity & API Governance** ([thesis_scientific_integrity.md](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/.agents/rules/thesis_scientific_integrity.md), [scientific_reproducibility.md](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/.agents/rules/scientific_reproducibility.md)):
   - **Never substitute proxy bands** (e.g., never use Red in place of Red Edge for NDRE; if a sensor lacks a required band, return `NaN`).
   - **API Quota Safeguard**: Never submit Planet Orders API requests without inspecting the payload and getting explicit USER confirmation first.
   - Always use deterministic seeds (`np.random.seed(42)`, `random_state=42`) and portable `pathlib.Path` paths.
3. **Data Science & Visualization Standards** ([datascience.md](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/.agents/rules/datascience.md), [academic_viz_standards.md](file:///c:/Users/dani9/.gemini/antigravity/scratch/thesis_Code/.agents/rules/academic_viz_standards.md)):
   - Vectorize operations with NumPy/Pandas, include Python type hints and docstrings, and open rasters via `with rasterio.open(...)` context managers.
   - Save figures at `dpi=300` with colorblind-friendly palettes, `plt.tight_layout()`, and on-canvas statistical annotations ($r_s$, Mann-Whitney $U$ $p$-values, and sample sizes $n$).
