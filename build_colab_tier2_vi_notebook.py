"""
Generator script to build the Google Colab-ready Jupyter Notebook:
`colab_deep_tier2_vi.ipynb`

This script builds the Tier 2 (`pixel_level`) Multi-Era Time-Aware Deep Learning
Architecture notebook using Vegetation Index features across all 31 fields
(17 Historical, 10 in 2025, 4 in 2026).

Key Upgrades:
1. Google Colab Setup & Auto-Mount Cell (checks the user's primary Drive path
   `/content/drive/MyDrive/Colab Notebooks/thesis_project` first, plus fallback paths).
2. Exact UTM Zone 36N (`EPSG:32636`) Spatial Footprint Ingestion:
   - Preserves the full field polygon footprint (all pixels, including unlabeled pixels)
     AND exact `(row, col)` indices for the evaluated labeled 3x3 window pixels.
3. Anti-Overfitting Mixed-Field LOFO Training Pipeline:
   - Mixed-field padded/masked mini-batches (`seq_lens`) so every batch mixes all 30
     training fields instead of consecutive single-field updates.
   - Field-balanced epoch sampling (`MAX_PX_PER_FIELD_EPOCH`) to prevent large
     Historical fields from dominating 2025 and 2026 gradients.
   - Regularization (`dropout=0.35`, `weight_decay=2e-2`, training-only VI Gaussian
     jitter, and chronological temporal-thinning augmentation on long sequences).
   - True Pooled Out-of-Fold Macro F1 & Pixel-Weighted Held-Out Val Loss per epoch
     (eliminating the single-field missing-class Macro F1 ceiling artifact).
4. Geospatially Accurate Field-Shape Spatial Prediction Maps (`visualize_random_field_predictions`):
   - Renders each field's true irregular metric polygon shape in UTM Zone 36N.
   - Displays unlabeled non-participating pixels in neutral light gray and colors ONLY
     the evaluated labeled 3x3 windows (Green / Amber / Dark Red).
"""

from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell


def create_colab_tier2_vi_notebook() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata = {
        "colab": {
            "name": "colab_deep_tier2_vi.ipynb",
            "provenance": [],
            "gpuType": "T4",
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0",
        },
        "accelerator": "GPU",
    }

    cells = []

    # =========================================================================
    # CELL 0: Title & Colab Quickstart Instructions (Markdown)
    # =========================================================================
    cells.append(new_markdown_cell(
r"""# Multi-Era Time-Aware Deep Learning Architecture for Broomrape (*Phelipanche aegyptiaca*) Infestation Detection — Tier 2 Vegetation Indices (`pixel_level`)
## Continuous-Time Memory Decay GRU (`TimeAwareBroomrapeNet`) Across 16 Years of Multi-Constellation Satellite Imagery (2010–2026)

---

### Google Colab Quickstart Guide
1. **Enable GPU Hardware Acceleration**:
   - In Google Colab, navigate to **Runtime $\rightarrow$ Change runtime type $\rightarrow$ Hardware accelerator $\rightarrow$ T4 GPU** (or L4/A100/RTX).
2. **Dataset Location on Google Drive**:
   - Place **`dataset_tier2_20m_buffer.zip`** (or `datasets_tier2_pixel_level.zip` / `datasets.zip`) in:
     - `MyDrive/Colab Notebooks/thesis_project/dataset_tier2_20m_buffer.zip` (checked first), **OR**
     - `MyDrive/thesis_Code/dataset_tier2_20m_buffer.zip` / `MyDrive/dataset_tier2_20m_buffer.zip`.
   - Cell 1 automatically mounts Google Drive, extracts the archive to local Colab SSD (`/content/datasets`) for maximum I/O throughput, and syncs all 300 DPI figures back to Google Drive (`visualizations_tier2_vi/`).

---

### Executive Overview & Architectural Innovations
Processing tomatoes (*Solanum lycopersicum*) face severe yield losses from the root holoparasitic weed **Egyptian broomrape (*Phelipanche aegyptiaca*, Hebrew: *Aleket*)**. **Tier 2 (`pixel_level`)** evaluates whether domain-engineered **Vegetation Indices (VIs)** and spatio-temporal vigor anomalies can drive accurate infestation detection across **31 commercial agricultural fields** spanning three satellite eras:

1. **Historical Era (`2010–2012`, RapidEye MSI 5 m, 17 Fields)**: Sparse revisit cadence ($T \in [2, 5]$ overpasses per season).
2. **2025 Surveillance Era (`2025`, PlanetScope SuperDove 3 m, 10 Fields)**: High-cadence operational monitoring ($T \in [10, 12]$ overpasses per season).
3. **2026 Early-Season Era (`2026`, Sentinel-2 10 m, 4 Fields)**: Early-season pre-emergence monitoring ($T \in [5, 8]$ overpasses).

To unify these heterogeneous trajectories without interpolation artifacts, field-level memorization, or spatial data leakage, this notebook implements:
- **7 Vegetation Index Channels + Chronological Elapsed Time ($\tau_t$)**: `ndvi`, `ndvi_std`, `gndvi`, `green_red_ratio`, `ndre`, `relative_spatial_ndvi`, `relative_temporal_ndvi`, and $\tau_t \in [0, 1]$ (`in_channels = 8`).
- **Continuous-Time Memory Decay Gate ($\exp(-\lambda \cdot \Delta t_t)$)** with exact variable-length sequence readout (`seq_lens`), enabling **mixed-field padded mini-batches** with zero padding distortion.
- **Field-Balanced Mixed-Field Training & Regularization**: Eliminates single-field sequential gradient thrashing, balances pixel contributions across eras, and applies training-only temporal thinning + Gaussian VI jitter to discourage sequence-length / era shortcut learning.
- **Geospatially Accurate UTM Zone 36N (`EPSG:32636`) Field-Shape Visualization**: Renders each field's true irregular metric footprint, displaying unlabeled pixels in neutral gray (excluded from prediction) and coloring **only** the evaluated labeled $3 \times 3$ survey windows."""
    ))

    # =========================================================================
    # CELL 1: Colab Environment Setup & Google Drive Mount (Code)
    # =========================================================================
    cells.append(new_code_cell(
r"""import os
import sys
import shutil
import zipfile
from pathlib import Path

# Detect Google Colab environment
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    from google.colab import drive
    print("[Colab] Mounting Google Drive...")
    drive.mount("/content/drive", force_remount=False)

    drive_candidates = [
        Path("/content/drive/MyDrive/Colab Notebooks/thesis_project"),
        Path("/content/drive/MyDrive/thesis_Code"),
        Path("/content/drive/MyDrive/Thesis"),
        Path("/content/drive/MyDrive"),
    ]
    DRIVE_ROOT = next((p for p in drive_candidates if p.exists()), Path("/content/drive/MyDrive"))
    LOCAL_DATA_ROOT = Path("/content/datasets")

    # Search for Tier 2 20m buffer zip archive first, then Tier 2 full zip, then datasets.zip
    zip_candidates = [
        DRIVE_ROOT / "dataset_tier2_20m_buffer.zip",
        Path("/content/drive/MyDrive/Colab Notebooks/thesis_project/dataset_tier2_20m_buffer.zip"),
        Path("/content/drive/MyDrive/thesis_Code/dataset_tier2_20m_buffer.zip"),
        Path("/content/drive/MyDrive/dataset_tier2_20m_buffer.zip"),
        Path("/content/dataset_tier2_20m_buffer.zip"),
        DRIVE_ROOT / "datasets_tier2_pixel_level.zip",
        Path("/content/drive/MyDrive/Colab Notebooks/thesis_project/datasets_tier2_pixel_level.zip"),
        Path("/content/drive/MyDrive/thesis_Code/datasets_tier2_pixel_level.zip"),
        Path("/content/drive/MyDrive/datasets_tier2_pixel_level.zip"),
        Path("/content/datasets_tier2_pixel_level.zip"),
        DRIVE_ROOT / "datasets.zip",
        Path("/content/drive/MyDrive/datasets.zip"),
        Path("/content/datasets.zip"),
    ]
    zip_found = next((z for z in zip_candidates if z.exists()), None)

    if LOCAL_DATA_ROOT.exists() and any(LOCAL_DATA_ROOT.rglob("*_pixel_features.csv")):
        print(f"[Colab] Tier 2 dataset already extracted at: {LOCAL_DATA_ROOT}")
        DATA_ROOT = LOCAL_DATA_ROOT
    elif zip_found is not None:
        print(f"[Colab] Extracting {zip_found} to fast local SSD (/content/)...")
        with zipfile.ZipFile(zip_found, "r") as zf:
            zf.extractall("/content")
        DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else Path("/content")
        print(f"[Colab] Extraction complete -> {DATA_ROOT}")
    elif (DRIVE_ROOT / "dataset_tier2_20m_buffer" / "datasets").exists():
        print(f"[Colab] Copying {DRIVE_ROOT / 'dataset_tier2_20m_buffer' / 'datasets'} to local SSD (/content/datasets)...")
        shutil.copytree(DRIVE_ROOT / "dataset_tier2_20m_buffer" / "datasets", LOCAL_DATA_ROOT, dirs_exist_ok=True)
        DATA_ROOT = LOCAL_DATA_ROOT
    elif (DRIVE_ROOT / "datasets").exists():
        print(f"[Colab] Copying {DRIVE_ROOT / 'datasets'} to local SSD (/content/datasets)...")
        shutil.copytree(DRIVE_ROOT / "datasets", LOCAL_DATA_ROOT, dirs_exist_ok=True)
        DATA_ROOT = LOCAL_DATA_ROOT
    else:
        raise FileNotFoundError(
            "Could not find 'dataset_tier2_20m_buffer.zip', 'datasets_tier2_pixel_level.zip', 'datasets.zip', or 'datasets/' in Google Drive.\n"
            f"Checked primary folder: {DRIVE_ROOT}"
        )

    VIZ_DIR = DRIVE_ROOT / "visualizations_tier2_vi"
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
else:
    print("[Local Environment] Running outside Google Colab.")
    DATA_ROOT = Path("datasets")
    VIZ_DIR = Path("visualizations_tier2_vi")
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

print(f"Active DATA_ROOT : {DATA_ROOT.resolve()}")
print(f"Active VIZ_DIR   : {VIZ_DIR.resolve()}")"""
    ))

    # =========================================================================
    # CELL 2: Imports, Reproducibility, Geospatial CRS Helper & Hardware Check
    # =========================================================================
    cells.append(new_code_cell(
r"""import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import seaborn as sns
from scipy import stats

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report,
)

try:
    from pyproj import Transformer as _PyprojTransformer
    _WGS84_TO_UTM36N = _PyprojTransformer.from_crs("EPSG:4326", "EPSG:32636", always_xy=True)
except ImportError:
    _WGS84_TO_UTM36N = None

warnings.filterwarnings("ignore", category=UserWarning)

# 1. Strict Scientific Reproducibility
RANDOM_SEED: int = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 2. Academic Visualization Standards (300 DPI, clean typography)
plt.rc("font", size=11, family="sans-serif")
plt.rc("axes", titlesize=12, labelsize=11)
plt.rc("xtick", labelsize=10)
plt.rc("ytick", labelsize=10)
plt.rc("legend", fontsize=10)
plt.rc("figure", titlesize=14)


def project_wgs84_to_utm36n(
    lon_wgs84: np.ndarray, lat_wgs84: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    '''
    Projects unprojected WGS84 coordinates (EPSG:4326) to metric UTM Zone 36N
    (EPSG:32636) for accurate spatial raster grid reconstruction.

    Args:
        lon_wgs84: 1D float64 array of longitudes in decimal degrees.
        lat_wgs84: 1D float64 array of latitudes in decimal degrees.

    Returns:
        Tuple of (x_utm36n, y_utm36n) 1D float64 arrays in meters.
    '''
    lon_arr = np.asarray(lon_wgs84, dtype=np.float64)
    lat_arr = np.asarray(lat_wgs84, dtype=np.float64)

    if _WGS84_TO_UTM36N is not None:
        x_utm36n, y_utm36n = _WGS84_TO_UTM36N.transform(lon_arr, lat_arr)
        return np.asarray(x_utm36n, dtype=np.float64), np.asarray(y_utm36n, dtype=np.float64)

    # Exact WGS84 Transverse Mercator projection fallback (Zone 36N, central meridian 33E)
    a = 6378137.0
    e2 = 0.00669437999014
    e_prime2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = np.deg2rad(33.0)

    lat_rad = np.deg2rad(lat_arr)
    lon_rad = np.deg2rad(lon_arr)
    n_val = a / np.sqrt(1.0 - e2 * np.sin(lat_rad) ** 2)
    t_val = np.tan(lat_rad) ** 2
    c_val = e_prime2 * np.cos(lat_rad) ** 2
    a_val = np.cos(lat_rad) * (lon_rad - lon0)

    m_val = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * lat_rad
        - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * np.sin(2.0 * lat_rad)
        + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * np.sin(4.0 * lat_rad)
        - (35.0 * e2**3 / 3072.0) * np.sin(6.0 * lat_rad)
    )
    x_utm36n = 500000.0 + k0 * n_val * (
        a_val
        + (1.0 - t_val + c_val) * a_val**3 / 6.0
        + (5.0 - 18.0 * t_val + t_val**2 + 72.0 * c_val - 58.0 * e_prime2) * a_val**5 / 120.0
    )
    y_utm36n = k0 * (
        m_val
        + n_val * np.tan(lat_rad) * (
            a_val**2 / 2.0
            + (5.0 - t_val + 9.0 * c_val + 4.0 * c_val**2) * a_val**4 / 24.0
            + (61.0 - 58.0 * t_val + t_val**2 + 600.0 * c_val - 330.0 * e_prime2) * a_val**6 / 720.0
        )
    )
    return x_utm36n, y_utm36n


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch Version : {torch.__version__}")
print(f"Compute Device  : {DEVICE}")
print(f"CRS Projection  : {'pyproj EPSG:32636' if _WGS84_TO_UTM36N is not None else 'Exact NumPy UTM 36N fallback'}")
if torch.cuda.is_available():
    print(f"GPU Accelerator : {torch.cuda.get_device_name(0)}")
    print(f"VRAM Available  : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
else:
    print("WARNING: Running on CPU. In Google Colab, enable 'Runtime -> Change runtime type -> T4 GPU'.")"""
    ))

    # =========================================================================
    # CELL 3: Step 1 Markdown (Tier 2 Vegetation Index Data Contract)
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 1: Multi-Era Tier 2 Vegetation Index Data Contract (`pixel_level`), Spatial Footprint Preservation & Zero-Leakage Normalization

### 1.1 Tier 2 Vegetation Index Feature Specification ($C = 8$ Input Channels)
The **Tier 2 (`pixel_level`)** dataset (`datasets/{historical,2025,2026}/pixel_level/*_pixel_features.csv`) stores **all pixels inside each field polygon**, where:
- **Labeled Pixels ($3 \times 3$ survey windows)**: Pixels around surveyed ground-truth points (`Aleket_cnt` is non-null). **Only these labeled pixels participate in model training and prediction.**
- **Unlabeled Pixels (`Aleket_cnt` is `NaN`)**: Background pixels within the field polygon (representing ~40%–92% of each field). They are **excluded from training and prediction**, while their metric UTM Zone 36N (`EPSG:32636`) coordinates are preserved so that spatial verification maps render each field's **true irregular polygon shape** rather than a synthetic square.

At each overpass $t \in \{1, \dots, T_f\}$, each labeled pixel is represented by **7 Vegetation Index features** plus **Chronological Elapsed Time** $\tau_t$ ($C = 8$ channels):

| Channel Index | Feature Name | Mathematical / Physiological Role |
| :--- | :--- | :--- |
| **Channel 0** | `ndvi` | $\frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$ — Canopy green biomass and photosynthetic vigor |
| **Channel 1** | `ndvi_std` | Local $3 \times 3$ spatial standard deviation of NDVI (patchy parasitic stunting) |
| **Channel 2** | `gndvi` | $\frac{\text{NIR} - \text{Green}}{\text{NIR} + \text{Green}}$ — Green NDVI (chlorophyll concentration) |
| **Channel 3** | `green_red_ratio` | $\frac{\text{Green}}{\text{Red}}$ — Visible canopy chlorosis / leaf yellowing indicator |
| **Channel 4** | `ndre` | $\frac{\text{NIR} - \text{RedEdge}}{\text{NIR} + \text{RedEdge}}$ — Red-Edge chlorophyll sensitivity prior to visible wilt |
| **Channel 5** | `relative_spatial_ndvi` | Within-date field-relative NDVI Z-score |
| **Channel 6** | `relative_temporal_ndvi` | Within-pixel seasonal relative NDVI anomaly |
| **Channel 7** | `elapsed_time_norm` ($\tau_t$) | $\tau_t = \text{clip}\left(\frac{56.0 - \text{DBS}_t}{56.0}, 0.0, 1.0\right)$ — Explicit phenological stage clock |

---

### 1.2 Target Label Contract (3-Tier Agronomic Severity)
- **Class `0` (Healthy)**: $\text{Aleket\_cnt} == 0$
- **Class `1` (Low Infestation)**: $\text{Aleket\_cnt} == 1$
- **Class `2` (Moderate/Severe Infestation `2+`)**: $\text{Aleket\_cnt} \ge 2$"""
    ))

    # =========================================================================
    # CELL 4: Step 1 Code — MultiEraTier2VITemporalDataset (With UTM 36N Footprint)
    # =========================================================================
    cells.append(new_code_cell(
r"""class MultiEraTier2VITemporalDataset(Dataset):
    '''
    PyTorch Dataset for Multi-Era Tier 2 (`pixel_level`) Vegetation Index Sequences.

    Reads `datasets/{historical,2025,2026}/pixel_level/*_pixel_features.csv`, validates
    tabular schema, extracts complete labeled pixel time-series sorted chronologically
    (Days_Before_Sample descending), and preserves the full UTM Zone 36N (EPSG:32636)
    field footprint (both unlabeled background pixels and evaluated labeled 3x3 window
    pixels) for geospatially faithful visualization.

    Per-Pixel Tensor Shapes:
        x_seq : torch.FloatTensor of shape [T_f, 8]
                Channels 0..6: ['ndvi', 'ndvi_std', 'gndvi', 'green_red_ratio',
                                'ndre', 'relative_spatial_ndvi', 'relative_temporal_ndvi']
                Channel 7    : Elapsed Phenological Time tau_t in [0.0, 1.0]
        dt_seq: torch.FloatTensor of shape [T_f]
                Normalized inter-observation step gap Delta_t / 56.0
        y     : torch.LongTensor scalar in {0, 1, 2}
    '''

    VI_COLS: List[str] = [
        "ndvi",
        "ndvi_std",
        "gndvi",
        "green_red_ratio",
        "ndre",
        "relative_spatial_ndvi",
        "relative_temporal_ndvi",
    ]
    MAX_SEASON_DAYS: float = 56.0
    ERAS: Tuple[str, ...] = ("historical", "2025", "2026")

    def __init__(
        self,
        data_root: Path = Path("datasets"),
        eras: Optional[List[str]] = None,
        include_fields: Optional[List[str]] = None,
        vi_mean: Optional[np.ndarray] = None,
        vi_std: Optional[np.ndarray] = None,
        preloaded_store: Optional[Dict[str, Dict[str, object]]] = None,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.target_eras = eras if eras is not None else list(self.ERAS)

        if preloaded_store is not None:
            self.field_store = preloaded_store
        else:
            self.field_store = self._ingest_all_fields()

        if include_fields is not None:
            allowed = set(include_fields)
            self.active_fields = [f for f in self.field_store.keys() if f in allowed]
        else:
            self.active_fields = [
                f for f, meta in self.field_store.items()
                if meta["era"] in self.target_eras
            ]

        self.vi_mean: Optional[np.ndarray] = (
            np.asarray(vi_mean, dtype=np.float32) if vi_mean is not None else None
        )
        self.vi_std: Optional[np.ndarray] = (
            np.asarray(vi_std, dtype=np.float32) if vi_std is not None else None
        )

        # Build flat index map: (field_key, local_pixel_idx)
        self.index_map: List[Tuple[str, int]] = []
        for f_key in self.active_fields:
            n_px = self.field_store[f_key]["x_raw"].shape[0]
            for px_i in range(n_px):
                self.index_map.append((f_key, px_i))

    @staticmethod
    def _build_utm36n_footprint(
        df_full: pd.DataFrame, valid_labeled_px_ids: np.ndarray
    ) -> Dict[str, object]:
        '''
        Projects ALL unique pixels of a field (labeled + unlabeled) from WGS84
        (EPSG:4326) to metric UTM Zone 36N (EPSG:32636), infers native metric grid
        spacing (3m / 5m / 10m), and returns integer raster indices for both the
        complete field footprint and the exact evaluated labeled pixels.
        '''
        px_meta = (
            df_full[["Pixel_ID", "lat", "long"]]
            .drop_duplicates(subset=["Pixel_ID"], keep="first")
            .dropna(subset=["lat", "long"])
            .sort_values("Pixel_ID", ascending=True)
        )
        lon_wgs84 = px_meta["long"].to_numpy(dtype=np.float64)
        lat_wgs84 = px_meta["lat"].to_numpy(dtype=np.float64)
        x_utm36n, y_utm36n = project_wgs84_to_utm36n(lon_wgs84, lat_wgs84)

        ux = np.sort(np.unique(np.round(x_utm36n, 2)))
        uy = np.sort(np.unique(np.round(y_utm36n, 2)))
        dx = np.diff(ux)
        dy = np.diff(uy)
        res_x = float(np.median(dx[dx > 0.5])) if np.any(dx > 0.5) else 3.0
        res_y = float(np.median(dy[dy > 0.5])) if np.any(dy > 0.5) else 3.0
        pixel_res_m = float(np.round(min(res_x, res_y)))
        if pixel_res_m < 1.0:
            pixel_res_m = 3.0

        all_cols = np.round((x_utm36n - x_utm36n.min()) / pixel_res_m).astype(np.int32)
        all_rows = np.round((y_utm36n.max() - y_utm36n) / pixel_res_m).astype(np.int32)
        grid_h = int(all_rows.max()) + 1
        grid_w = int(all_cols.max()) + 1

        # Map exact valid labeled Pixel_IDs (in identical order to x_raw & y) to grid (row, col)
        px_id_to_rc = dict(
            zip(px_meta["Pixel_ID"].to_numpy(), zip(all_rows.tolist(), all_cols.tolist()))
        )
        labeled_rows = np.array([px_id_to_rc[pid][0] for pid in valid_labeled_px_ids], dtype=np.int32)
        labeled_cols = np.array([px_id_to_rc[pid][1] for pid in valid_labeled_px_ids], dtype=np.int32)

        return {
            "grid_shape": (grid_h, grid_w),
            "pixel_res_m": pixel_res_m,
            "n_total_field_pixels": int(len(px_meta)),
            "all_rows": all_rows,
            "all_cols": all_cols,
            "labeled_rows": labeled_rows,
            "labeled_cols": labeled_cols,
        }

    def _ingest_all_fields(self) -> Dict[str, Dict[str, object]]:
        '''Scans `datasets/{era}/pixel_level/*_pixel_features.csv` and builds per-field tensors.'''
        store: Dict[str, Dict[str, object]] = {}

        for era in self.ERAS:
            era_dir = self.data_root / era / "pixel_level"
            if not era_dir.exists():
                continue

            for csv_path in sorted(era_dir.glob("*_pixel_features.csv")):
                field_name = csv_path.stem.replace("_pixel_features", "")
                df = pd.read_csv(csv_path, low_memory=False)

                required = {"Pixel_ID", "Aleket_cnt", "Days_Before_Sample", "lat", "long"}.union(self.VI_COLS)
                missing = required - set(df.columns)
                if missing:
                    raise ValueError(f"Schema violation in {csv_path.name}: missing {missing}")

                # Filter ONLY to ground-truth labeled pixels (3x3 survey windows) with valid VIs
                df_lbl = df[df["Aleket_cnt"].notna()].copy()
                df_lbl = df_lbl.dropna(subset=self.VI_COLS + ["Days_Before_Sample", "lat", "long"])
                if df_lbl.empty:
                    continue

                # Tabular Schema Assertion: Aleket_cnt integer in [0, 15]
                aleket_vals = df_lbl["Aleket_cnt"].astype(float)
                assert (aleket_vals >= 0).all() and (aleket_vals <= 15).all(), (
                    f"Out-of-bounds Aleket_cnt in {csv_path.name}"
                )

                # Deduplicate same (Pixel_ID, Days_Before_Sample) if overlapping tiles exist
                df_lbl = (
                    df_lbl.sort_values(["Pixel_ID", "Days_Before_Sample"], ascending=[True, False])
                    .drop_duplicates(subset=["Pixel_ID", "Days_Before_Sample"], keep="first")
                )

                # Retain complete labeled pixel trajectories matching the modal sequence length T_f
                px_counts = df_lbl.groupby("Pixel_ID").size()
                modal_t = int(px_counts.mode().iloc[0])
                valid_px_ids = np.sort(px_counts[px_counts == modal_t].index.to_numpy())
                df_clean = df_lbl[df_lbl["Pixel_ID"].isin(valid_px_ids)].copy()

                # Sort strictly by Pixel_ID asc, Days_Before_Sample desc (earliest -> pre-harvest)
                df_clean = df_clean.sort_values(
                    ["Pixel_ID", "Days_Before_Sample"], ascending=[True, False]
                )

                n_pixels = len(valid_px_ids)
                if n_pixels == 0:
                    continue

                # Extract 7 Vegetation Index channels -> [N_f, T_f, 7]
                vi_arr = (
                    df_clean[self.VI_COLS]
                    .to_numpy(dtype=np.float32)
                    .reshape(n_pixels, modal_t, len(self.VI_COLS))
                )

                # Extract Days_Before_Sample -> [N_f, T_f]
                dbs_arr = (
                    df_clean["Days_Before_Sample"]
                    .to_numpy(dtype=np.float32)
                    .reshape(n_pixels, modal_t)
                )

                # Channel 7: Chronological Elapsed Time tau_t in [0.0, 1.0]
                tau_arr = np.clip(
                    (self.MAX_SEASON_DAYS - dbs_arr) / self.MAX_SEASON_DAYS, 0.0, 1.0
                )[..., np.newaxis]

                # Concatenate 7 VIs + 1 tau_t -> [N_f, T_f, 8]
                x_raw = np.concatenate([vi_arr, tau_arr], axis=-1).astype(np.float32)

                # Compute inter-step gap dt_seq in [0.0, 1.0] -> [N_f, T_f]
                dt_raw = np.zeros((n_pixels, modal_t), dtype=np.float32)
                if modal_t > 1:
                    delta_days = np.maximum(0.0, dbs_arr[:, :-1] - dbs_arr[:, 1:])
                    dt_raw[:, 1:] = np.clip(delta_days / self.MAX_SEASON_DAYS, 0.0, 1.0)

                # Map Aleket_cnt to 3-tier agronomic severity {0, 1, 2}
                raw_y = (
                    df_clean.groupby("Pixel_ID", sort=True)["Aleket_cnt"]
                    .first()
                    .to_numpy(dtype=np.int64)
                )
                y_mapped = np.where(raw_y >= 2, 2, np.where(raw_y == 1, 1, 0)).astype(np.int64)

                # Reconstruct exact UTM Zone 36N spatial footprint (all pixels + labeled mask)
                spatial_meta = self._build_utm36n_footprint(df, valid_px_ids)

                store[field_name] = {
                    "era": era,
                    "field_name": field_name,
                    "seq_len": modal_t,
                    "n_pixels": n_pixels,
                    "pixel_ids": valid_px_ids,
                    "x_raw": x_raw,
                    "dt_raw": dt_raw,
                    "dbs_raw": dbs_arr,
                    "y": y_mapped,
                    "dbs_schedule": dbs_arr[0].tolist(),
                    **spatial_meta,
                }

        return store

    def compute_training_stats(self, train_fields: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Computes channel-wise mean and std across the 7 Vegetation Index channels
        strictly from the specified training fields (zero test-fold leakage).
        '''
        fields_to_use = train_fields if train_fields is not None else self.active_fields
        vi_stack = np.concatenate(
            [self.field_store[f]["x_raw"][:, :, :7].reshape(-1, 7) for f in fields_to_use],
            axis=0,
        )
        mean_7 = vi_stack.mean(axis=0).astype(np.float32)
        std_7 = np.maximum(vi_stack.std(axis=0), 1e-6).astype(np.float32)
        return mean_7, std_7

    def set_normalization(self, vi_mean: np.ndarray, vi_std: np.ndarray) -> None:
        '''Applies precomputed training fold mean and std to this dataset view.'''
        self.vi_mean = np.asarray(vi_mean, dtype=np.float32)
        self.vi_std = np.maximum(np.asarray(vi_std, dtype=np.float32), 1e-6)

    def subset_by_fields(
        self,
        field_names: List[str],
        vi_mean: Optional[np.ndarray] = None,
        vi_std: Optional[np.ndarray] = None,
    ) -> "MultiEraTier2VITemporalDataset":
        '''Creates a lightweight Dataset view restricted to `field_names` without re-reading disk.'''
        return MultiEraTier2VITemporalDataset(
            data_root=self.data_root,
            include_fields=field_names,
            vi_mean=vi_mean if vi_mean is not None else self.vi_mean,
            vi_std=vi_std if vi_std is not None else self.vi_std,
            preloaded_store=self.field_store,
        )

    def get_all_labels(self) -> np.ndarray:
        '''Returns concatenated 1D array of all labels `y` in the active fields.'''
        return np.concatenate([self.field_store[f]["y"] for f in self.active_fields], axis=0)

    def get_summary_dataframe(self) -> pd.DataFrame:
        '''Returns a field-level summary DataFrame of sequence lengths, footprint coverage, and class counts.'''
        rows = []
        for f_key in self.active_fields:
            meta = self.field_store[f_key]
            y_arr = meta["y"]
            n_tot = meta["n_total_field_pixels"]
            n_lbl = meta["n_pixels"]
            rows.append({
                "Era": meta["era"],
                "Field": f_key,
                "Res_m": meta["pixel_res_m"],
                "Grid_HxW": f"{meta['grid_shape'][0]}x{meta['grid_shape'][1]}",
                "Seq_Len_T": meta["seq_len"],
                "Field_Total_Px": n_tot,
                "Labeled_Px": n_lbl,
                "Labeled_%": round(100.0 * n_lbl / max(1, n_tot), 1),
                "Class_0_Healthy": int((y_arr == 0).sum()),
                "Class_1_Low": int((y_arr == 1).sum()),
                "Class_2_Severe": int((y_arr == 2).sum()),
                "Present_Classes": int((y_arr == 0).any()) + int((y_arr == 1).any()) + int((y_arr == 2).any()),
            })
        return pd.DataFrame(rows)

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_key, px_i = self.index_map[idx]
        meta = self.field_store[f_key]

        x_seq = meta["x_raw"][px_i].copy()  # [T_f, 8]
        if self.vi_mean is not None and self.vi_std is not None:
            x_seq[:, :7] = (x_seq[:, :7] - self.vi_mean) / self.vi_std

        dt_seq = meta["dt_raw"][px_i]       # [T_f]
        y_val = meta["y"][px_i]             # scalar int64

        return (
            torch.from_numpy(x_seq),
            torch.from_numpy(dt_seq),
            torch.tensor(y_val, dtype=torch.long),
        )"""
    ))

    # =========================================================================
    # CELL 5: Step 1 Verification — Ingest All 31 Tier 2 Fields + Era Diagnostics
    # =========================================================================
    cells.append(new_code_cell(
r"""# Instantiate the Master Multi-Era Tier 2 Vegetation Index Dataset across all 3 eras
master_dataset = MultiEraTier2VITemporalDataset(data_root=DATA_ROOT)
df_summary = master_dataset.get_summary_dataframe()

print("=" * 98)
print(
    f"MULTI-ERA TIER 2 INGESTION COMPLETE: {len(df_summary)} FIELDS | "
    f"{len(master_dataset):,} LABELED PIXELS / {df_summary['Field_Total_Px'].sum():,} TOTAL FIELD PIXELS "
    f"({100.0 * len(master_dataset) / df_summary['Field_Total_Px'].sum():.1f}% Labeled)"
)
print("=" * 98)
display(
    df_summary.groupby("Era")
    .agg(
        Fields=("Field", "count"),
        Min_T=("Seq_Len_T", "min"),
        Max_T=("Seq_Len_T", "max"),
        Field_Total_Px=("Field_Total_Px", "sum"),
        Labeled_Px=("Labeled_Px", "sum"),
        Class_0_Healthy=("Class_0_Healthy", "sum"),
        Class_1_Low=("Class_1_Low", "sum"),
        Class_2_Severe=("Class_2_Severe", "sum"),
    )
    .reindex(["historical", "2025", "2026"])
)

n_partial_cls = int((df_summary["Present_Classes"] < 3).sum())
print(f"\nNote: {n_partial_cls}/{len(df_summary)} fields contain only 1 or 2 ground-truth classes.")
print("  -> Because single-field Macro F1 is artificially capped on 1- and 2-class fields,")
print("     Step 5 tracks POOLED Out-of-Fold Macro F1 across all held-out pixels per epoch.")

print("\n--- Per-Field Spatial Footprint, Sequence Length & Class Profile (All 31 Fields) ---")
display(df_summary)

# Diagnostic check: inspect per-era feature means to surface cross-era domain shifts
print("\n--- Per-Era Vegetation Index Means (Domain Shift & Data Integrity Audit) ---")
era_means = {}
for era in ("historical", "2025", "2026"):
    era_fields = [f for f in master_dataset.active_fields if master_dataset.field_store[f]["era"] == era]
    if era_fields:
        m_era, _ = master_dataset.compute_training_stats(era_fields)
        era_means[era] = m_era
df_era_means = pd.DataFrame(era_means, index=MultiEraTier2VITemporalDataset.VI_COLS).round(4)
display(df_era_means)

if "2026" in df_era_means.columns and df_era_means.loc["ndvi_std", "2026"] > 0.20:
    print(
        "[DATA INTEGRITY WARNING] 2026 'ndvi_std' mean "
        f"({df_era_means.loc['ndvi_std', '2026']:.4f}) is ~20x higher than Historical "
        f"({df_era_means.loc['ndvi_std', 'historical']:.4f}) and 2025 "
        f"({df_era_means.loc['ndvi_std', '2025']:.4f}).\n"
        "  -> Inspect `build_2026_sentinel2_datasets.py` line 309 (`uniform_filter` computes a 3x3 mean rather than std)."
    )

# Verify global normalization stats & sample tensor shapes
sample_mean, sample_std = master_dataset.compute_training_stats()
master_dataset.set_normalization(sample_mean, sample_std)
x_sample, dt_sample, y_sample = master_dataset[0]
print(f"\nSample Pixel Tensor Shapes -> x_seq: {tuple(x_sample.shape)}, dt_seq: {tuple(dt_sample.shape)}, y: {y_sample.item()}")"""
    ))

    # =========================================================================
    # CELL 6: Step 2 Markdown — Continuous-Time Decay GRU Architecture
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 2: Time-Aware Recurrent Architecture (`TimeAwareBroomrapeNet` with Variable-Length Masked Readout)

### 2.1 Continuous-Time Hidden State Memory Decay (`TimeAwareGRUCell`)
In multi-era agricultural remote sensing, the elapsed gap $\Delta t_t = \text{DBS}_{t-1} - \text{DBS}_t$ varies from **2 days** (PlanetScope SuperDove in 2025) to **28 days** (RapidEye in 2010–2012). Before integrating the new Vegetation Index embedding $e_t \in \mathbb{R}^{D}$ at overpass $t$, we apply a **learnable exponential memory decay gate** $\gamma_t \in (0, 1]^H$ to $h_{t-1}$:

$$\gamma_t = \exp\Big(-\max(0, W_\gamma \Delta t_t + b_\gamma)\Big), \qquad \tilde{h}_{t-1} = h_{t-1} \odot \gamma_t$$

### 2.2 Variable-Length Masked Readout (`seq_lens`) for Mixed-Field Batching
To enable **true mixed-field mini-batches** (where every batch mixes pixels across all 30 training fields and all 3 eras simultaneously, eliminating single-field sequential gradient thrashing), `TimeAwareBroomrapeNet.forward(x_seq, dt_seq, seq_lens)` rolls out the GRU over the padded batch length $T_{\max} \le 12$ and **gathers each pixel's hidden state at its exact final valid overpass** $h_{T_i - 1}$ (`h_steps[arange(B), seq_lens - 1]`). Padded positions never influence the classification logits."""
    ))

    # =========================================================================
    # CELL 7: Step 2 Code — TimeAwareGRUCell & TimeAwareBroomrapeNet
    # =========================================================================
    cells.append(new_code_cell(
r"""class TimeAwareGRUCell(nn.Module):
    '''
    Continuous-Time Gated Recurrent Unit Cell with Exponential Memory Decay
    and Recurrent Layer Normalization.

    Dimensions:
        x_t    : [B, D]   (Encoded vegetation index + time representation at step t)
        h_prev : [B, H]   (Previous recurrent hidden state at step t-1)
        dt_t   : [B, 1]   (Normalized inter-observation time gap Delta_t / 56.0)
        h_next : [B, H]   (Updated recurrent hidden state at step t)
    '''

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Learnable continuous-time decay parameters: gamma_t = exp(-relu(w * dt + b))
        self.decay_weight = nn.Linear(1, hidden_dim)
        nn.init.uniform_(self.decay_weight.weight, 0.01, 0.5)
        nn.init.zeros_(self.decay_weight.bias)

        # GRU gates (Reset gate r_t, Update gate z_t, Candidate state n_t)
        self.x2h = nn.Linear(input_dim, 3 * hidden_dim, bias=False)
        self.h2h = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)

        self.ln_x = nn.LayerNorm(3 * hidden_dim)
        self.ln_h = nn.LayerNorm(3 * hidden_dim)
        self.ln_out = nn.LayerNorm(hidden_dim)

    def forward(
        self, x_t: torch.Tensor, h_prev: torch.Tensor, dt_t: torch.Tensor
    ) -> torch.Tensor:
        decay_rate = F.relu(self.decay_weight(dt_t))          # [B, H] >= 0
        gamma_t = torch.exp(-decay_rate)                      # [B, H] in (0, 1]
        h_decayed = h_prev * gamma_t                          # [B, H]

        gx = self.ln_x(self.x2h(x_t))                         # [B, 3H]
        gh = self.ln_h(self.h2h(h_decayed))                   # [B, 3H]

        gx_r, gx_z, gx_n = gx.chunk(3, dim=-1)
        gh_r, gh_z, gh_n = gh.chunk(3, dim=-1)

        reset_gate = torch.sigmoid(gx_r + gh_r)               # [B, H]
        update_gate = torch.sigmoid(gx_z + gh_z)              # [B, H]
        candidate = torch.tanh(gx_n + reset_gate * gh_n)      # [B, H]

        h_next = (1.0 - update_gate) * h_decayed + update_gate * candidate
        return self.ln_out(h_next)


class TimeAwareBroomrapeNet(nn.Module):
    '''
    End-to-End Continuous-Time Recurrent Network for Multi-Era Broomrape Detection
    using Tier 2 Vegetation Indices (`in_channels = 8`) with exact variable-length
    sequence readout (`seq_lens`) and training-only Gaussian feature regularization.

    Input Tensor Shapes:
        x_seq    : [B, T_max, 8] (7 Z-scored Vegetation Indices + 1 Elapsed Time tau_t)
        dt_seq   : [B, T_max]    (Normalized inter-step elapsed time Delta_t / 56.0)
        seq_lens : Optional [B] LongTensor of valid sequence lengths in [1, T_max]
    Output Tensor Shape:
        logits   : [B, 3]        (Unnormalized class logits for Healthy=0, Low=1, Severe=2+)
    '''

    def __init__(
        self,
        in_channels: int = 8,
        encoder_dim: int = 48,
        hidden_dim: int = 48,
        num_classes: int = 3,
        dropout: float = 0.35,
        input_noise_std: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_noise_std = input_noise_std

        self.step_encoder = nn.Sequential(
            nn.Linear(in_channels, encoder_dim),
            nn.LayerNorm(encoder_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(encoder_dim, encoder_dim),
            nn.LayerNorm(encoder_dim),
            nn.GELU(),
        )

        self.gru_cell = TimeAwareGRUCell(input_dim=encoder_dim, hidden_dim=hidden_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        dt_seq: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, max_seq_len, _ = x_seq.shape

        # Training-only mild Gaussian jitter on the 7 VI channels (keeps tau_t exact)
        if self.training and self.input_noise_std > 0.0:
            noise = torch.randn_like(x_seq[:, :, :7]) * self.input_noise_std
            x_in = torch.cat([x_seq[:, :, :7] + noise, x_seq[:, :, 7:]], dim=-1)
        else:
            x_in = x_seq

        encoded_seq = self.step_encoder(x_in)  # [B, T_max, D]

        h_t = torch.zeros(batch_size, self.hidden_dim, device=x_seq.device, dtype=x_seq.dtype)
        h_steps: List[torch.Tensor] = []
        for t in range(max_seq_len):
            x_t = encoded_seq[:, t, :]
            dt_t = dt_seq[:, t].unsqueeze(-1)
            h_t = self.gru_cell(x_t, h_t, dt_t)
            h_steps.append(h_t)

        if seq_lens is None:
            h_final = h_t
        else:
            h_stack = torch.stack(h_steps, dim=1)  # [B, T_max, H]
            last_idx = (seq_lens - 1).clamp(min=0, max=max_seq_len - 1)
            h_final = h_stack[torch.arange(batch_size, device=x_seq.device), last_idx, :]

        return self.classifier(h_final)


# Quick parameter count & variable-length forward-pass verification
_test_model = TimeAwareBroomrapeNet(in_channels=8, encoder_dim=48, hidden_dim=48, dropout=0.35).to(DEVICE)
_n_params = sum(p.numel() for p in _test_model.parameters() if p.requires_grad)
print(f"TimeAwareBroomrapeNet (Tier 2 VI, Regularized) initialized on {DEVICE} | Trainable Parameters: {_n_params:,}")"""
    ))

    # =========================================================================
    # CELL 8: Step 3 Markdown — Imbalance-Robust Loss & Metrics
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 3: Imbalance-Robust Loss Weighting & Honest Evaluation Metrics

To balance minority-class recall without destabilizing held-out Cross-Entropy calibration, we compute **fold-specific smoothed inverse-frequency weights** strictly on the training fold's effective sampled labels:

$$w_c \propto \left(\frac{N_{\text{train}}}{K \cdot \max(1, N_{\text{train}, c})}\right)^{0.5}, \qquad \sum_{c=0}^{2} w_c = 3.0$$

### Why Single-Field Macro F1 Differs from Pooled Out-of-Fold Macro F1
Because **16 of 31 fields contain only 1 or 2 ground-truth severity classes**, standard `f1_score(..., average="macro")` computed on an individual held-out field is **mathematically capped** at $\le 50\%$ (or $\le 33\%$) whenever a single pixel is predicted in an absent class — even if the field achieves 99% accuracy! Therefore:
- For **epoch-by-epoch generalization curves**, we evaluate **Pooled Out-of-Fold Macro F1** and **Pixel-Weighted Held-Out Validation Loss** across all 65,050 held-out pixels at each epoch.
- For **per-field reporting**, we report **Accuracy**, **Weighted F1**, and **Present-Class Macro F1** (averaged strictly over classes that exist in that field's ground truth)."""
    ))

    # =========================================================================
    # CELL 9: Step 3 Code — Class Weighting & Evaluation Helpers
    # =========================================================================
    cells.append(new_code_cell(
r"""def compute_fold_class_weights(
    y_train: np.ndarray, num_classes: int = 3, power: float = 0.50
) -> torch.Tensor:
    '''
    Computes smoothed inverse-frequency class weights strictly from training labels.

    Args:
        y_train: 1D numpy array of integer class labels in {0, 1, 2}.
        num_classes: Number of target severity classes (default: 3).
        power: Dampening exponent (0.50 = square-root inverse frequency for stable calibration).

    Returns:
        torch.FloatTensor of shape [num_classes] on DEVICE summing to `num_classes`.
    '''
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    total = float(len(y_train))
    raw_weights = total / (num_classes * np.maximum(counts, 1.0))
    smoothed_weights = np.power(raw_weights, power)
    norm_weights = smoothed_weights / smoothed_weights.sum() * num_classes
    return torch.tensor(norm_weights, dtype=torch.float32, device=DEVICE)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    '''
    Computes Accuracy, Global 3-Class Macro F1, Present-Class Macro F1 (for fields
    with <3 ground-truth classes), Weighted F1, and per-class F1 scores.
    '''
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    per_cls_f1 = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)

    present_classes = np.unique(y_true)
    present_macro_f1 = float(
        f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0)
    )
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "present_macro_f1": present_macro_f1,
        "weighted_f1": weighted_f1,
        "f1_class_0": float(per_cls_f1[0]),
        "f1_class_1": float(per_cls_f1[1]),
        "f1_class_2": float(per_cls_f1[2]),
    }


global_y = master_dataset.get_all_labels()
global_weights = compute_fold_class_weights(global_y, power=0.50)
for c_idx, c_name in enumerate(["Class 0 (Healthy)", "Class 1 (Low=1)", "Class 2 (Severe=2+)"]):
    cnt = int((global_y == c_idx).sum())
    pct = 100.0 * cnt / len(global_y)
    print(f"{c_name:<22s}: n = {cnt:6,d} ({pct:5.1f}%) | Smoothed Weight w_{c_idx} = {global_weights[c_idx].item():.4f}")"""
    ))

    # =========================================================================
    # CELL 10: Step 4 Markdown — Single-Field Sanity Overfit Test
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 4: Single-Field Sanity Overfit Verification (`Gonen_2025`, 60 Epochs)

Before launching 31-fold Spatial LOFO cross-validation, we run a **Single-Field Sanity Overfit Test** on `Gonen_2025` ($N = 1,886$ labeled $3 \times 3$ window pixels, $T = 10$ PlanetScope overpasses, all 3 classes represented) with minimal regularization (`dropout=0.05`, `input_noise_std=0.0`) to confirm clean gradient flow and representational capacity."""
    ))

    # =========================================================================
    # CELL 11: Step 4 Code — Run Single-Field Sanity Overfit Test (60 Epochs)
    # =========================================================================
    cells.append(new_code_cell(
r"""SANITY_FIELD = "Gonen_2025"
SANITY_EPOCHS = 60
SANITY_BATCH_SIZE = 64

sanity_mean, sanity_std = master_dataset.compute_training_stats([SANITY_FIELD])
sanity_ds = master_dataset.subset_by_fields([SANITY_FIELD], vi_mean=sanity_mean, vi_std=sanity_std)
sanity_loader = DataLoader(sanity_ds, batch_size=SANITY_BATCH_SIZE, shuffle=True)

torch.manual_seed(RANDOM_SEED)
sanity_model = TimeAwareBroomrapeNet(
    in_channels=8, encoder_dim=48, hidden_dim=48, num_classes=3, dropout=0.05, input_noise_std=0.0
).to(DEVICE)

sanity_y = sanity_ds.get_all_labels()
sanity_weights = compute_fold_class_weights(sanity_y, power=0.75)
sanity_criterion = nn.CrossEntropyLoss(weight=sanity_weights)
sanity_optimizer = torch.optim.AdamW(sanity_model.parameters(), lr=3e-3, weight_decay=1e-4)
sanity_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(sanity_optimizer, T_max=SANITY_EPOCHS)

sanity_history: List[Dict[str, float]] = []

print(f"Running Single-Field Sanity Overfit on '{SANITY_FIELD}' (n={len(sanity_ds)} labeled px, T=10) for {SANITY_EPOCHS} epochs...")
for epoch in range(1, SANITY_EPOCHS + 1):
    sanity_model.train()
    epoch_loss = 0.0
    all_preds, all_targets = [], []

    for x_b, dt_b, y_b in sanity_loader:
        x_b = x_b.to(DEVICE)
        dt_b = dt_b.to(DEVICE)
        y_b = y_b.to(DEVICE)

        sanity_optimizer.zero_grad()
        logits = sanity_model(x_b, dt_b)
        loss = sanity_criterion(logits, y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(sanity_model.parameters(), max_norm=1.0)
        sanity_optimizer.step()

        epoch_loss += loss.item() * len(y_b)
        all_preds.append(logits.argmax(dim=-1).detach().cpu().numpy())
        all_targets.append(y_b.detach().cpu().numpy())

    sanity_scheduler.step()
    avg_loss = epoch_loss / len(sanity_ds)
    metrics_ep = evaluate_predictions(np.concatenate(all_targets), np.concatenate(all_preds))

    sanity_history.append({
        "epoch": epoch,
        "loss": avg_loss,
        "accuracy": metrics_ep["accuracy"] * 100.0,
        "macro_f1": metrics_ep["macro_f1"] * 100.0,
    })

    if epoch == 1 or epoch % 10 == 0 or epoch == SANITY_EPOCHS:
        print(
            f"  Epoch {epoch:02d}/{SANITY_EPOCHS:02d} | Loss: {avg_loss:.4f} | "
            f"Acc: {metrics_ep['accuracy']*100:.2f}% | Macro F1: {metrics_ep['macro_f1']*100:.2f}%"
        )

df_sanity = pd.DataFrame(sanity_history)"""
    ))

    # =========================================================================
    # CELL 12: Step 4 Visualization — Sanity Overfit Plot (300 DPI)
    # =========================================================================
    cells.append(new_code_cell(
r"""fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)

ax_loss.plot(
    df_sanity["epoch"], df_sanity["loss"],
    color="#1f77b4", linewidth=2.4, label="Weighted Cross-Entropy Loss"
)
ax_loss.set_title(f"Sanity Overfit Loss Convergence ({SANITY_FIELD} — Tier 2 VIs)", weight="bold")
ax_loss.set_xlabel("Training Epoch")
ax_loss.set_ylabel("Weighted Cross-Entropy Loss")
ax_loss.grid(True, linestyle="--", alpha=0.5)
ax_loss.legend(loc="upper right")

r_s_loss, p_loss = stats.spearmanr(df_sanity["epoch"], df_sanity["loss"])
ax_loss.text(
    0.05, 0.15,
    f"Sample Size: n = {len(sanity_ds):,} labeled px (T = 10)\n"
    f"Features: 7 Vegetation Indices + $\\tau_t$\n"
    f"Initial Loss: {df_sanity['loss'].iloc[0]:.3f} -> Final: {df_sanity['loss'].iloc[-1]:.3f}\n"
    f"Spearman $r_s$ = {r_s_loss:.3f} (p = {p_loss:.2e})",
    transform=ax_loss.transAxes, fontsize=9.5,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="gray")
)

ax_metric.plot(
    df_sanity["epoch"], df_sanity["accuracy"],
    color="#2ca02c", linewidth=2.4, label="Training Accuracy (%)"
)
ax_metric.plot(
    df_sanity["epoch"], df_sanity["macro_f1"],
    color="#d62728", linewidth=2.4, linestyle="--", label="Training Macro F1 (%)"
)
ax_metric.set_title(f"Sanity Overfit Classification Capacity ({SANITY_FIELD})", weight="bold")
ax_metric.set_xlabel("Training Epoch")
ax_metric.set_ylabel("Metric Score (%)")
ax_metric.set_ylim(20, 102)
ax_metric.grid(True, linestyle="--", alpha=0.5)
ax_metric.legend(loc="lower right")

ax_metric.text(
    0.05, 0.15,
    f"Peak Accuracy: {df_sanity['accuracy'].max():.2f}%\n"
    f"Peak Macro F1: {df_sanity['macro_f1'].max():.2f}%\n"
    f"Final Epoch Macro F1: {df_sanity['macro_f1'].iloc[-1]:.2f}%",
    transform=ax_metric.transAxes, fontsize=9.5,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="gray")
)

plt.suptitle(
    "Step 4 Verification: Single-Field Sanity Overfit Test (TimeAwareBroomrapeNet — Tier 2 VIs)",
    weight="bold", y=1.01
)
plt.tight_layout()

sanity_fig_path = VIZ_DIR / "multi_era_tier2_vi_sanity_overfit.png"
fig.savefig(sanity_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved 300 DPI Sanity Overfit Figure -> {sanity_fig_path}")"""
    ))

    # =========================================================================
    # CELL 13: Step 5 Markdown — Regularized Mixed-Field Spatial LOFO CV
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 5: Regularized Mixed-Field Spatial Leave-One-Field-Out (LOFO) Cross-Validation Across All 31 Fields

### 5.1 Key Stability & Generalization Upgrades
1. **True Mixed-Field Mini-Batches (`train_one_epoch_mixed_fields`)**: Instead of running 5–20 consecutive gradient updates on a single field (which causes violent last-field bias on 100%-single-class fields), every mini-batch mixes pixels randomly across **all 30 training fields** using exact variable-length readout (`seq_lens`).
2. **Field-Balanced Epoch Sampling (`MAX_PX_PER_FIELD_EPOCH = 600`)**: Caps per-field pixels sampled per epoch (drawing a fresh random subset each epoch) so large 5,000-pixel Historical fields do not drown out 2025 and 2026 fields.
3. **Anti-Shortcut Temporal Thinning Augmentation (Training Only)**: For training fields with $T_f \ge 5$, 35% of sampled pixels randomly drop intermediate overpasses (recomputing exact $\Delta t_t$) so the GRU learns genuine physiological trajectories rather than memorizing era-specific sequence lengths ($T \in [10, 12] \rightarrow$ Healthy vs. $T \in [2, 5] \rightarrow$ Severe).
4. **Strong Regularization**: Leaner capacity (`48` hidden units), `dropout=0.35`, `weight_decay=2e-2`, `label_smoothing=0.05`, and training-only VI Gaussian jitter (`std=0.05`).
5. **Honest Pooled Out-of-Fold Evaluation**: Tracks **Pooled Out-of-Fold Macro F1** and **Pixel-Weighted Held-Out Validation Loss** across all 65,050 unseen pixels at every epoch."""
    ))

    # =========================================================================
    # CELL 14: Step 5 Code — Full 31-Field Mixed-Batch LOFO Training Loop
    # =========================================================================
    cells.append(new_code_cell(
r"""def build_mixed_field_epoch_tensors(
    dataset: MultiEraTier2VITemporalDataset,
    train_fields: List[str],
    max_px_per_field: int = 600,
    temporal_thin_prob: float = 0.35,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''
    Samples a field-balanced, globally shuffled pool of padded variable-length
    sequences across all `train_fields` for one training epoch.

    Returns:
        x_pad   : float32 [M, T_max, 8] (zero-padded after each pixel's seq_len)
        dt_pad  : float32 [M, T_max]
        seq_lens: int64   [M]
        y_all   : int64   [M]
    '''
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    max_t = max(dataset.field_store[f]["seq_len"] for f in train_fields)
    x_chunks: List[np.ndarray] = []
    dt_chunks: List[np.ndarray] = []
    len_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []

    for f_name in train_fields:
        meta = dataset.field_store[f_name]
        n_px = meta["n_pixels"]
        t_f = meta["seq_len"]

        # Field-balanced sampling without replacement (fresh subset every epoch)
        if n_px > max_px_per_field:
            chosen = rng.choice(n_px, size=max_px_per_field, replace=False)
        else:
            chosen = np.arange(n_px)

        m_f = len(chosen)
        x_f = meta["x_raw"][chosen].copy()      # [m_f, t_f, 8]
        dt_f = meta["dt_raw"][chosen].copy()    # [m_f, t_f]
        dbs_f = meta["dbs_raw"][chosen]         # [m_f, t_f]
        y_f = meta["y"][chosen]                 # [m_f]

        # Apply fold-level training Z-score normalization strictly on the 7 VI channels
        if dataset.vi_mean is not None and dataset.vi_std is not None:
            x_f[:, :, :7] = (x_f[:, :, :7] - dataset.vi_mean) / dataset.vi_std

        x_p = np.zeros((m_f, max_t, 8), dtype=np.float32)
        dt_p = np.zeros((m_f, max_t), dtype=np.float32)
        lens_f = np.full(m_f, t_f, dtype=np.int64)

        x_p[:, :t_f, :] = x_f
        dt_p[:, :t_f] = dt_f

        # Training-only temporal thinning augmentation on long sequences (T_f >= 5)
        # Prevents the GRU from memorizing sequence length T as an era/class shortcut.
        if temporal_thin_prob > 0.0 and t_f >= 5:
            aug_mask = rng.random(m_f) < temporal_thin_prob
            aug_indices = np.where(aug_mask)[0]
            if len(aug_indices) > 0:
                n_patterns = min(8, len(aug_indices))
                splits = np.array_split(aug_indices, n_patterns)
                for grp_idx in splits:
                    new_t = int(rng.integers(3, t_f))  # chronological subset in [3, t_f - 1]
                    # Always preserve the final pre-survey overpass (index t_f - 1)
                    prev_steps = np.sort(rng.choice(t_f - 1, size=new_t - 1, replace=False))
                    sub_steps = np.append(prev_steps, t_f - 1)

                    x_sub = x_f[grp_idx][:, sub_steps, :]
                    dbs_sub = dbs_f[grp_idx][:, sub_steps]
                    dt_sub = np.zeros((len(grp_idx), new_t), dtype=np.float32)
                    delta_days = np.maximum(0.0, dbs_sub[:, :-1] - dbs_sub[:, 1:])
                    dt_sub[:, 1:] = np.clip(delta_days / dataset.MAX_SEASON_DAYS, 0.0, 1.0)

                    x_p[grp_idx] = 0.0
                    dt_p[grp_idx] = 0.0
                    x_p[grp_idx, :new_t, :] = x_sub
                    dt_p[grp_idx, :new_t] = dt_sub
                    lens_f[grp_idx] = new_t

        x_chunks.append(x_p)
        dt_chunks.append(dt_p)
        len_chunks.append(lens_f)
        y_chunks.append(y_f)

    x_epoch = np.concatenate(x_chunks, axis=0)
    dt_epoch = np.concatenate(dt_chunks, axis=0)
    lens_epoch = np.concatenate(len_chunks, axis=0)
    y_epoch = np.concatenate(y_chunks, axis=0)

    # Globally shuffle across ALL 30 training fields
    perm = rng.permutation(len(y_epoch))
    return x_epoch[perm], dt_epoch[perm], lens_epoch[perm], y_epoch[perm]


def train_one_epoch_mixed_fields(
    model: nn.Module,
    dataset: MultiEraTier2VITemporalDataset,
    train_fields: List[str],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch_size: int = 256,
    max_px_per_field: int = 600,
    temporal_thin_prob: float = 0.35,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, Dict[str, float]]:
    '''Trains `model` for one epoch using globally shuffled, field-balanced mixed-field batches.'''
    model.train()
    x_ep, dt_ep, lens_ep, y_ep = build_mixed_field_epoch_tensors(
        dataset,
        train_fields,
        max_px_per_field=max_px_per_field,
        temporal_thin_prob=temporal_thin_prob,
        rng=rng,
    )

    n_total = len(y_ep)
    total_loss = 0.0
    all_preds: List[np.ndarray] = []

    for start_i in range(0, n_total, batch_size):
        end_i = min(start_i + batch_size, n_total)
        x_b = torch.from_numpy(x_ep[start_i:end_i]).to(DEVICE)
        dt_b = torch.from_numpy(dt_ep[start_i:end_i]).to(DEVICE)
        len_b = torch.from_numpy(lens_ep[start_i:end_i]).to(DEVICE)
        y_b = torch.from_numpy(y_ep[start_i:end_i]).to(DEVICE)

        optimizer.zero_grad()
        logits = model(x_b, dt_b, seq_lens=len_b)
        loss = criterion(logits, y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = end_i - start_i
        total_loss += loss.item() * bs
        all_preds.append(logits.argmax(dim=-1).detach().cpu().numpy())

    avg_loss = total_loss / max(1, n_total)
    y_pred = np.concatenate(all_preds)
    return avg_loss, evaluate_predictions(y_ep, y_pred)


@torch.no_grad()
def evaluate_fields(
    model: nn.Module,
    dataset: MultiEraTier2VITemporalDataset,
    eval_fields: List[str],
    criterion: nn.Module,
    batch_size: int = 512,
) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, float]]:
    '''Evaluates `model` on `eval_fields` using exact training-fold normalization stats.'''
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds, all_targets = [], []

    for f_name in eval_fields:
        meta = dataset.field_store[f_name]
        x_raw = meta["x_raw"]
        dt_raw = meta["dt_raw"]
        y_arr = meta["y"]
        n_px = len(y_arr)

        x_norm = x_raw.copy()
        if dataset.vi_mean is not None and dataset.vi_std is not None:
            x_norm[:, :, :7] = (x_norm[:, :, :7] - dataset.vi_mean) / dataset.vi_std

        for start_i in range(0, n_px, batch_size):
            x_b = torch.from_numpy(x_norm[start_i : start_i + batch_size]).to(DEVICE)
            dt_b = torch.from_numpy(dt_raw[start_i : start_i + batch_size]).to(DEVICE)
            y_b = torch.from_numpy(y_arr[start_i : start_i + batch_size]).to(DEVICE)

            logits = model(x_b, dt_b)
            loss = criterion(logits, y_b)

            bs = len(y_b)
            total_loss += loss.item() * bs
            total_samples += bs
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_targets.append(y_b.cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    return avg_loss, y_true, y_pred, evaluate_predictions(y_true, y_pred)


# ============================================================================
# Execute Full Regularized Mixed-Field Spatial LOFO Across All 31 Fields
# ============================================================================
ALL_FIELDS: List[str] = list(master_dataset.active_fields)
LOFO_FIELD_CANDIDATES: List[str] = ALL_FIELDS
LOFO_EPOCHS: int = 20
LOFO_BATCH_SIZE: int = 256
MAX_PX_PER_FIELD_EPOCH: int = 600
TEMPORAL_THIN_PROB: float = 0.35

lofo_fold_records: List[Dict[str, object]] = []
lofo_epoch_curves: List[Dict[str, float]] = []
oof_y_true_list: List[np.ndarray] = []
oof_y_pred_list: List[np.ndarray] = []
# Store out-of-fold predictions at EVERY epoch so we can plot true Pooled OOF Macro F1 vs Epoch
oof_preds_by_epoch: Dict[int, List[np.ndarray]] = {ep: [] for ep in range(1, LOFO_EPOCHS + 1)}

print("=" * 102)
print(
    f"STARTING MIXED-FIELD REGULARIZED SPATIAL LOFO (TIER 2 VIs): "
    f"{len(LOFO_FIELD_CANDIDATES)} FOLDS x {LOFO_EPOCHS} EPOCHS | cap={MAX_PX_PER_FIELD_EPOCH} px/field/epoch"
)
print("=" * 102)

for fold_idx, held_out_field in enumerate(LOFO_FIELD_CANDIDATES, start=1):
    train_fields = [f for f in ALL_FIELDS if f != held_out_field]
    held_out_meta = master_dataset.field_store[held_out_field]
    held_out_era = held_out_meta["era"]

    # 1. Zero-Leakage Fold Normalization Stats (strictly from the 30 training fields)
    fold_mean, fold_std = master_dataset.compute_training_stats(train_fields)
    master_dataset.set_normalization(fold_mean, fold_std)

    # 2. Fold-Level Smoothed Inverse Class Weights (matching field-balanced sampling)
    rng_weights = np.random.default_rng(RANDOM_SEED + fold_idx)
    y_train_balanced = np.concatenate([
        master_dataset.field_store[f]["y"][
            rng_weights.choice(
                master_dataset.field_store[f]["n_pixels"],
                size=min(master_dataset.field_store[f]["n_pixels"], MAX_PX_PER_FIELD_EPOCH),
                replace=False,
            )
        ]
        for f in train_fields
    ])
    fold_weights = compute_fold_class_weights(y_train_balanced, power=0.50)
    criterion = nn.CrossEntropyLoss(weight=fold_weights, label_smoothing=0.05)

    # 3. Initialize Regularized Model, AdamW (strong weight decay) & Cosine LR Schedule
    torch.manual_seed(RANDOM_SEED + fold_idx)
    rng = np.random.default_rng(RANDOM_SEED + fold_idx)
    model = TimeAwareBroomrapeNet(
        in_channels=8,
        encoder_dim=48,
        hidden_dim=48,
        num_classes=3,
        dropout=0.35,
        input_noise_std=0.05,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=LOFO_EPOCHS, eta_min=5e-5)

    for ep in range(1, LOFO_EPOCHS + 1):
        tr_loss, tr_metrics = train_one_epoch_mixed_fields(
            model,
            master_dataset,
            train_fields,
            criterion,
            optimizer,
            batch_size=LOFO_BATCH_SIZE,
            max_px_per_field=MAX_PX_PER_FIELD_EPOCH,
            temporal_thin_prob=TEMPORAL_THIN_PROB,
            rng=rng,
        )
        val_loss, y_val_true, y_val_pred, val_metrics = evaluate_fields(
            model, master_dataset, [held_out_field], criterion
        )
        scheduler.step()

        oof_preds_by_epoch[ep].append(y_val_pred.astype(np.int8))
        lofo_epoch_curves.append({
            "fold": fold_idx,
            "held_out_field": held_out_field,
            "era": held_out_era,
            "n_pixels": len(y_val_true),
            "epoch": ep,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "train_macro_f1": tr_metrics["macro_f1"] * 100.0,
            "val_present_macro_f1": val_metrics["present_macro_f1"] * 100.0,
            "val_weighted_f1": val_metrics["weighted_f1"] * 100.0,
            "train_acc": tr_metrics["accuracy"] * 100.0,
            "val_acc": val_metrics["accuracy"] * 100.0,
        })

    oof_y_true_list.append(y_val_true)
    oof_y_pred_list.append(y_val_pred)

    lofo_fold_records.append({
        "Fold": fold_idx,
        "Era": held_out_era,
        "Held_Out_Field": held_out_field,
        "Seq_Len_T": held_out_meta["seq_len"],
        "Labeled_Test_Px": len(y_val_true),
        "Val_Loss": val_loss,
        "Accuracy_%": val_metrics["accuracy"] * 100.0,
        "Present_Macro_F1_%": val_metrics["present_macro_f1"] * 100.0,
        "Weighted_F1_%": val_metrics["weighted_f1"] * 100.0,
    })

    print(
        f"[Fold {fold_idx:02d}/{len(LOFO_FIELD_CANDIDATES):02d}] Held-Out: {held_out_field:<28s} "
        f"({held_out_era:<10s}, T={held_out_meta['seq_len']:2d}, n={len(y_val_true):4d}) | "
        f"ValLoss: {val_loss:.3f} | Acc: {val_metrics['accuracy']*100:5.2f}% | "
        f"Present-Cls F1: {val_metrics['present_macro_f1']*100:5.2f}% | Wt F1: {val_metrics['weighted_f1']*100:5.2f}%"
    )

df_lofo_folds = pd.DataFrame(lofo_fold_records)
df_lofo_curves = pd.DataFrame(lofo_epoch_curves)
oof_y_true = np.concatenate(oof_y_true_list)
oof_y_pred = np.concatenate(oof_y_pred_list)

# Compute Pooled Out-of-Fold Metrics per Era
era_oof_rows = []
flat_offset = 0
era_buckets: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {
    e: ([], []) for e in ("historical", "2025", "2026")
}
for f_name in LOFO_FIELD_CANDIDATES:
    meta = master_dataset.field_store[f_name]
    n_px = meta["n_pixels"]
    era_buckets[meta["era"]][0].append(oof_y_true[flat_offset : flat_offset + n_px])
    era_buckets[meta["era"]][1].append(oof_y_pred[flat_offset : flat_offset + n_px])
    flat_offset += n_px

for era in ("historical", "2025", "2026"):
    yt_e = np.concatenate(era_buckets[era][0])
    yp_e = np.concatenate(era_buckets[era][1])
    m_e = evaluate_predictions(yt_e, yp_e)
    era_oof_rows.append({
        "Era": era,
        "Pooled_Labeled_Px": len(yt_e),
        "Pooled_Accuracy_%": round(m_e["accuracy"] * 100.0, 2),
        "Pooled_Macro_F1_%": round(m_e["macro_f1"] * 100.0, 2),
        "Pooled_Weighted_F1_%": round(m_e["weighted_f1"] * 100.0, 2),
    })

global_oof_metrics = evaluate_predictions(oof_y_true, oof_y_pred)
era_oof_rows.append({
    "Era": "ALL_POOLED",
    "Pooled_Labeled_Px": len(oof_y_true),
    "Pooled_Accuracy_%": round(global_oof_metrics["accuracy"] * 100.0, 2),
    "Pooled_Macro_F1_%": round(global_oof_metrics["macro_f1"] * 100.0, 2),
    "Pooled_Weighted_F1_%": round(global_oof_metrics["weighted_f1"] * 100.0, 2),
})

print("\n=== POOLED OUT-OF-FOLD SUMMARY BY ERA (TIER 2 VEGETATION INDICES) ===")
display(pd.DataFrame(era_oof_rows))"""
    ))

    # =========================================================================
    # CELL 15: Step 5 Visualization 1 — Training & Pooled OOF Curves (300 DPI)
    # =========================================================================
    cells.append(new_code_cell(
r"""# Compute true Pooled Out-of-Fold Macro F1 & Pixel-Weighted Held-Out Val Loss per epoch
pooled_epoch_rows = []
for ep in range(1, LOFO_EPOCHS + 1):
    ep_df = df_lofo_curves[df_lofo_curves["epoch"] == ep]
    y_pred_ep = np.concatenate(oof_preds_by_epoch[ep])
    pooled_m = evaluate_predictions(oof_y_true, y_pred_ep)

    px_weights = ep_df["n_pixels"].to_numpy(dtype=np.float64)
    val_loss_px_weighted = float(np.average(ep_df["val_loss"].to_numpy(), weights=px_weights))

    pooled_epoch_rows.append({
        "epoch": ep,
        "tr_loss_mean": float(ep_df["train_loss"].mean()),
        "tr_loss_se": float(ep_df["train_loss"].std() / np.sqrt(len(ep_df))),
        "val_loss_pooled": val_loss_px_weighted,
        "val_loss_field_mean": float(ep_df["val_loss"].mean()),
        "val_loss_se": float(ep_df["val_loss"].std() / np.sqrt(len(ep_df))),
        "tr_f1_mean": float(ep_df["train_macro_f1"].mean()),
        "tr_f1_se": float(ep_df["train_macro_f1"].std() / np.sqrt(len(ep_df))),
        "val_oof_macro_f1": pooled_m["macro_f1"] * 100.0,
        "val_oof_weighted_f1": pooled_m["weighted_f1"] * 100.0,
        "val_field_weighted_f1": float(ep_df["val_weighted_f1"].mean()),
    })

agg_curves = pd.DataFrame(pooled_epoch_rows)
epochs_arr = agg_curves["epoch"].to_numpy()
n_folds = len(LOFO_FIELD_CANDIDATES)

fig, (ax_l, ax_f1) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)

# Left Panel: Training Loss vs Pixel-Weighted Held-Out Validation Loss
ax_l.plot(
    epochs_arr, agg_curves["tr_loss_mean"],
    color="#1f77b4", linewidth=2.4, label="Training Loss (Mean across Folds)"
)
ax_l.fill_between(
    epochs_arr,
    agg_curves["tr_loss_mean"] - agg_curves["tr_loss_se"],
    agg_curves["tr_loss_mean"] + agg_curves["tr_loss_se"],
    color="#1f77b4", alpha=0.20,
)
ax_l.plot(
    epochs_arr, agg_curves["val_loss_pooled"],
    color="#ff7f0e", linewidth=2.4, linestyle="--", label="Held-Out Val Loss (Pooled Pixel-Weighted)"
)
ax_l.fill_between(
    epochs_arr,
    agg_curves["val_loss_pooled"] - agg_curves["val_loss_se"],
    agg_curves["val_loss_pooled"] + agg_curves["val_loss_se"],
    color="#ff7f0e", alpha=0.18,
)
ax_l.set_title("Spatial LOFO Cross-Entropy Loss Trajectory (Mixed-Field Batches)", weight="bold")
ax_l.set_xlabel("Training Epoch")
ax_l.set_ylabel("Weighted Cross-Entropy Loss")
ax_l.grid(True, linestyle="--", alpha=0.5)
ax_l.legend(loc="upper right")

rs_tr, p_tr = stats.spearmanr(epochs_arr, agg_curves["tr_loss_mean"])
rs_val, p_val = stats.spearmanr(epochs_arr, agg_curves["val_loss_pooled"])
ax_l.text(
    0.04, 0.08,
    f"Spatial LOFO Folds: k = {n_folds} fields | n = {len(oof_y_true):,} labeled px\n"
    f"Train Loss: {agg_curves['tr_loss_mean'].iloc[0]:.3f} -> {agg_curves['tr_loss_mean'].iloc[-1]:.3f} "
    f"($r_s$ = {rs_tr:.3f}, p = {p_tr:.2e})\n"
    f"Val Loss  : {agg_curves['val_loss_pooled'].iloc[0]:.3f} -> {agg_curves['val_loss_pooled'].iloc[-1]:.3f} "
    f"($r_s$ = {rs_val:.3f}, p = {p_val:.2e})",
    transform=ax_l.transAxes, fontsize=9.0,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="gray"),
)

# Right Panel: Training Macro F1 vs True Pooled Out-of-Fold Macro F1
ax_f1.plot(
    epochs_arr, agg_curves["tr_f1_mean"],
    color="#2ca02c", linewidth=2.4, label="Training Macro F1 (%)"
)
ax_f1.fill_between(
    epochs_arr,
    agg_curves["tr_f1_mean"] - agg_curves["tr_f1_se"],
    agg_curves["tr_f1_mean"] + agg_curves["tr_f1_se"],
    color="#2ca02c", alpha=0.20,
)
ax_f1.plot(
    epochs_arr, agg_curves["val_oof_macro_f1"],
    color="#d62728", linewidth=2.5, linestyle="--", label="Held-Out Pooled OOF Macro F1 (%)"
)
ax_f1.plot(
    epochs_arr, agg_curves["val_field_weighted_f1"],
    color="#9467bd", linewidth=1.8, linestyle=":", label="Held-Out Mean Per-Field Weighted F1 (%)"
)
ax_f1.set_title("Spatial LOFO Generalization Curve (Pooled OOF Macro F1)", weight="bold")
ax_f1.set_xlabel("Training Epoch")
ax_f1.set_ylabel("F1 Score (%)")
ax_f1.grid(True, linestyle="--", alpha=0.5)
ax_f1.legend(loc="lower right")

rs_f1, p_f1 = stats.spearmanr(epochs_arr, agg_curves["val_oof_macro_f1"])
ax_f1.text(
    0.04, 0.08,
    f"Final Pooled OOF Accuracy   : {global_oof_metrics['accuracy']*100:.2f}%\n"
    f"Final Pooled OOF Macro F1   : {global_oof_metrics['macro_f1']*100:.2f}% "
    f"(Peak: {agg_curves['val_oof_macro_f1'].max():.2f}%)\n"
    f"Final Pooled OOF Weighted F1: {global_oof_metrics['weighted_f1']*100:.2f}%\n"
    f"OOF Macro F1 Trend: $r_s$ = {rs_f1:+.3f} (p = {p_f1:.2e})",
    transform=ax_f1.transAxes, fontsize=9.0,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="gray"),
)

plt.suptitle(
    "Step 5 Verification: Regularized Mixed-Field Spatial LOFO Learning Curves (Tier 2 Vegetation Indices)",
    weight="bold", y=1.01
)
plt.tight_layout()

curves_fig_path = VIZ_DIR / "multi_era_tier2_vi_training_curves.png"
fig.savefig(curves_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved 300 DPI LOFO Training Curves Figure -> {curves_fig_path}")"""
    ))

    # =========================================================================
    # CELL 16: Step 5 Visualization 2 — Confusion Matrix & Classification Report
    # =========================================================================
    cells.append(new_code_cell(
r"""class_names = ["0: Healthy\n(Aleket = 0)", "1: Low Infest.\n(Aleket = 1)", "2: Severe Infest.\n(Aleket >= 2)"]
cm_counts = confusion_matrix(oof_y_true, oof_y_pred, labels=[0, 1, 2])
cm_norm = cm_counts.astype(np.float64) / np.maximum(cm_counts.sum(axis=1, keepdims=True), 1) * 100.0

fig, (ax_cnt, ax_pct) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=300)

sns.heatmap(
    cm_counts, annot=True, fmt="d", cmap="viridis",
    xticklabels=class_names, yticklabels=class_names,
    cbar_kws={"label": "Out-of-Fold Labeled Pixel Count"}, ax=ax_cnt, annot_kws={"size": 11, "weight": "bold"}
)
ax_cnt.set_title("Out-of-Fold Confusion Matrix (Labeled Pixel Counts)", weight="bold")
ax_cnt.set_xlabel("Predicted Infestation Severity Class")
ax_cnt.set_ylabel("Ground-Truth Infestation Severity Class")

annot_pct = np.empty_like(cm_norm, dtype=object)
for r in range(3):
    for c in range(3):
        annot_pct[r, c] = f"{cm_norm[r, c]:.1f}%\n(n={cm_counts[r, c]:,})"

sns.heatmap(
    cm_norm, annot=annot_pct, fmt="", cmap="plasma", vmin=0, vmax=100,
    xticklabels=class_names, yticklabels=class_names,
    cbar_kws={"label": "Row-Normalized Recall (%)"}, ax=ax_pct, annot_kws={"size": 10, "weight": "bold"}
)
ax_pct.set_title("Row-Normalized Confusion Matrix (% Recall)", weight="bold")
ax_pct.set_xlabel("Predicted Infestation Severity Class")
ax_pct.set_ylabel("Ground-Truth Infestation Severity Class")

rs_oof, p_oof = stats.spearmanr(oof_y_true, oof_y_pred)
fig.text(
    0.5, -0.04,
    f"Global Out-of-Fold Statistics (n = {len(oof_y_true):,} labeled pixels across {len(LOFO_FIELD_CANDIDATES)} Unseen Fields | Tier 2 VIs): "
    f"Accuracy = {global_oof_metrics['accuracy']*100:.2f}% | "
    f"Macro F1 = {global_oof_metrics['macro_f1']*100:.2f}% | "
    f"Weighted F1 = {global_oof_metrics['weighted_f1']*100:.2f}% | "
    f"Ordinal Spearman $r_s$ = {rs_oof:.3f} (p = {p_oof:.2e})",
    ha="center", va="top", fontsize=10.5, weight="semibold",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="gray")
)

plt.suptitle(
    "Multi-Era TimeAwareBroomrapeNet (Tier 2 VIs): Out-of-Fold Spatial LOFO Confusion Matrix",
    weight="bold", y=1.02
)
plt.tight_layout()

cm_fig_path = VIZ_DIR / "multi_era_tier2_vi_confusion_matrix.png"
fig.savefig(cm_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved 300 DPI Confusion Matrix Figure -> {cm_fig_path}\n")

print("=== DETAILED OUT-OF-FOLD CLASSIFICATION REPORT (TIER 2 VEGETATION INDICES) ===")
print(
    classification_report(
        oof_y_true,
        oof_y_pred,
        target_names=["0_Healthy", "1_Low_Infestation", "2_Severe_2Plus"],
        digits=4,
        zero_division=0,
    )
)"""
    ))

    # =========================================================================
    # CELL 17: Step 6 Markdown — Geospatial Field-Shape Prediction Verification
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 6: Geospatially Accurate Field-Shape Spatial Prediction Verification (UTM Zone 36N)

Unlike naive square reshaping (which packs only labeled pixels into a synthetic $\lceil\sqrt{N}\rceil \times \lceil\sqrt{N}\rceil$ box), `visualize_random_field_predictions` below reconstructs each field's **true metric spatial geometry** in **UTM Zone 36N (`EPSG:32636`)**:
- **Outside Field Boundary**: Transparent / white background.
- **Unlabeled Field Pixels (`Aleket_cnt == NaN`)**: Rendered in **neutral light gray (`#d9dde2`)** to show the exact field polygon shape while explicitly confirming these pixels **do not participate in training or prediction**.
- **Evaluated Labeled $3 \times 3$ Windows**: Colored with the semantic severity scale (**Soft Green** = Healthy `0`, **Warm Amber** = Low `1`, **Dark Red** = Severe `2+`), aligned 1-to-1 with each field's held-out Out-of-Fold predictions."""
    ))

    # =========================================================================
    # CELL 18: Step 6 Code — True Field-Shape Spatial Visualization (300 DPI)
    # =========================================================================
    cells.append(new_code_cell(
r"""def visualize_random_field_predictions(
    dataset: MultiEraTier2VITemporalDataset,
    oof_true: np.ndarray,
    oof_pred: np.ndarray,
    num_fields: int = 3,
    field_names: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> None:
    '''
    Plots true metric UTM Zone 36N (EPSG:32636) spatial maps of Ground Truth vs.
    Out-of-Fold Predictions for selected fields.

    Visual Encoding:
        Outside field polygon : Transparent / white
        Unlabeled field pixel : Light gray (#d9dde2) — excluded from prediction
        Class 0 (Healthy)     : Soft green (#4daf4a) — evaluated labeled 3x3 window
        Class 1 (Low)         : Warm amber (#f0c808) — evaluated labeled 3x3 window
        Class 2 (Severe 2+)   : Dark red   (#c0392b) — evaluated labeled 3x3 window

    Args:
        dataset: Master MultiEraTier2VITemporalDataset containing UTM 36N grid metadata.
        oof_true: Flat 1D array of pooled ground-truth labels across `dataset.active_fields`.
        oof_pred: Flat 1D array of pooled OOF predictions aligned 1-to-1 with `oof_true`.
        num_fields: Number of random fields to display when `field_names` is None.
        field_names: Optional explicit list of field names to visualize.
        seed: Optional integer RNG seed (None selects a fresh random sample each run).
    '''
    rng = np.random.default_rng(seed)

    # Map flat OOF predictions back to each field with exact 1-to-1 pixel alignment
    flat_idx = 0
    field_results: Dict[str, Dict[str, object]] = {}
    for f_name in dataset.active_fields:
        meta = dataset.field_store[f_name]
        n_px = meta["n_pixels"]
        field_results[f_name] = {
            "meta": meta,
            "y_true": oof_true[flat_idx : flat_idx + n_px],
            "y_pred": oof_pred[flat_idx : flat_idx + n_px],
        }
        flat_idx += n_px

    if field_names is not None:
        selected_fields = [f for f in field_names if f in field_results]
        if not selected_fields:
            raise ValueError(f"None of the requested fields {field_names} exist in dataset.active_fields.")
    else:
        selected_fields = rng.choice(
            dataset.active_fields,
            size=min(num_fields, len(dataset.active_fields)),
            replace=False,
        ).tolist()

    # Discrete colormap: -1 = Unlabeled gray, 0 = Green, 1 = Amber, 2 = Dark Red
    palette = ["#d9dde2", "#4daf4a", "#f0c808", "#c0392b"]
    custom_cmap = mcolors.ListedColormap(palette)
    bounds = [-1.5, -0.5, 0.5, 1.5, 2.5]
    norm = mcolors.BoundaryNorm(bounds, custom_cmap.N)
    custom_cmap.set_bad(color="white", alpha=0.0)

    n_rows = len(selected_fields)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(13.5, 4.8 * n_rows), dpi=300,
        gridspec_kw={"wspace": 0.28, "hspace": 0.38}
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, f_name in enumerate(selected_fields):
        res = field_results[f_name]
        meta = res["meta"]
        y_true = res["y_true"]
        y_pred = res["y_pred"]

        grid_h, grid_w = meta["grid_shape"]
        res_m = float(meta["pixel_res_m"])
        all_rows = meta["all_rows"]
        all_cols = meta["all_cols"]
        lbl_rows = meta["labeled_rows"]
        lbl_cols = meta["labeled_cols"]
        n_tot = int(meta["n_total_field_pixels"])
        n_lbl = int(meta["n_pixels"])
        lbl_pct = 100.0 * n_lbl / max(1, n_tot)

        # Initialize outside-field cells as NaN (transparent), then paint full polygon as -1 (unlabeled)
        grid_true = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
        grid_pred = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
        grid_true[all_rows, all_cols] = -1.0
        grid_pred[all_rows, all_cols] = -1.0

        # Overlay ONLY the evaluated labeled 3x3 window pixels (unlabeled stay -1.0 gray)
        grid_true[lbl_rows, lbl_cols] = y_true.astype(np.float32)
        grid_pred[lbl_rows, lbl_cols] = y_pred.astype(np.float32)

        f_metrics = evaluate_predictions(y_true, y_pred)
        if len(np.unique(y_true)) >= 2 and len(np.unique(y_pred)) >= 2:
            rs_f, _ = stats.spearmanr(y_true, y_pred)
            rs_txt = f" | $r_s$={rs_f:.2f}"
        else:
            rs_txt = ""

        extent = [0.0, grid_w * res_m, 0.0, grid_h * res_m]

        # Left panel: Ground Truth on true UTM 36N field footprint
        ax_true = axes[idx, 0]
        ax_true.imshow(
            grid_true, cmap=custom_cmap, norm=norm,
            origin="upper", interpolation="nearest", extent=extent, aspect="equal"
        )
        ax_true.set_title(
            f"{f_name} ({meta['era']}, {res_m:.0f}m)\n"
            f"Ground Truth | Labeled: {n_lbl:,}/{n_tot:,} px ({lbl_pct:.1f}%)",
            fontsize=10, weight="bold", pad=6
        )
        ax_true.set_xlabel("East-West (m, UTM 36N)", fontsize=9.5)
        ax_true.set_ylabel("North-South (m, UTM 36N)", fontsize=9.5)
        ax_true.grid(True, linestyle=":", alpha=0.35)

        # Right panel: OOF Prediction masked strictly to evaluated labeled windows
        ax_pred = axes[idx, 1]
        ax_pred.imshow(
            grid_pred, cmap=custom_cmap, norm=norm,
            origin="upper", interpolation="nearest", extent=extent, aspect="equal"
        )
        ax_pred.set_title(
            f"{f_name} ({meta['era']}, {res_m:.0f}m)\n"
            f"OOF Pred (Labeled Only) | Acc={f_metrics['accuracy']*100:.1f}% | "
            f"WtF1={f_metrics['weighted_f1']*100:.1f}%{rs_txt}",
            fontsize=10, weight="bold", pad=6
        )
        ax_pred.set_xlabel("East-West (m, UTM 36N)", fontsize=9.5)
        ax_pred.set_ylabel("North-South (m, UTM 36N)", fontsize=9.5)
        ax_pred.grid(True, linestyle=":", alpha=0.35)

    legend_handles = [
        Patch(facecolor="#d9dde2", edgecolor="#666666", label="Unlabeled Field Pixel (Excluded from Prediction)"),
        Patch(facecolor="#4daf4a", edgecolor="#333333", label="Class 0: Healthy (Aleket = 0)"),
        Patch(facecolor="#f0c808", edgecolor="#333333", label="Class 1: Low Infestation (Aleket = 1)"),
        Patch(facecolor="#c0392b", edgecolor="#333333", label="Class 2: Severe Infestation (Aleket >= 2)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=2, frameon=True,
        bbox_to_anchor=(0.5, 0.995), fontsize=10
    )
    fig.suptitle(
        "Spatial Verification on True Field Footprints (UTM 36N): Ground Truth vs. Out-of-Fold Prediction",
        weight="bold", y=1.03, fontsize=12.5
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    spatial_fig_path = VIZ_DIR / "multi_era_tier2_vi_spatial_predictions.png"
    fig.savefig(spatial_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved 300 DPI Geospatially Accurate Spatial Prediction Map -> {spatial_fig_path}")


# Display 3 random fields (pass `field_names=["Gonen_2025", "Yagur_buki", ...]` to inspect specific fields)
visualize_random_field_predictions(master_dataset, oof_y_true, oof_y_pred, num_fields=3)"""
    ))

    # =========================================================================
    # CELL 19: Final Summary & Export to Google Drive (Code)
    # =========================================================================
    cells.append(new_code_cell(
r"""# Save per-fold LOFO metrics table & per-epoch pooled curves to CSV in VIZ_DIR
lofo_csv_path = VIZ_DIR / "multi_era_tier2_vi_lofo_fold_metrics.csv"
df_lofo_folds.to_csv(lofo_csv_path, index=False)

curves_csv_path = VIZ_DIR / "multi_era_tier2_vi_lofo_epoch_curves.csv"
agg_curves.to_csv(curves_csv_path, index=False)

print("Generated Artifacts Saved to:", VIZ_DIR.resolve())
for artifact in sorted(VIZ_DIR.glob("multi_era_tier2_vi_*")):
    print(f" - {artifact.name} ({artifact.stat().st_size / 1024:.1f} KB)")"""
    ))

    nb["cells"] = cells
    return nb


if __name__ == "__main__":
    notebook = create_colab_tier2_vi_notebook()
    output_path = Path("deep_learning_notebooks") / "colab_deep_tier2_vi.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(notebook, f)
    print(f"Successfully generated Google Colab Tier 2 VI notebook: {output_path.resolve()}")
