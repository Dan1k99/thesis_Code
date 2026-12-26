"""
Generator script to build the Google Colab-ready Jupyter Notebook:
`colab_deep_patches_5band.ipynb`

Builds the Tier 3 (`5_band`) 2-Class (Healthy vs. Infested) Patch-Based 2D CNN +
Continuous-Time Decay GRU (`TimeAwarePatchCNNGRU`) notebook using 7x7 spatial-temporal
patches across all 31 full-pixel fields (24 Training Fields via LOFO CV -> 24-Model
Ensemble evaluated on 7 Locked Hold-Out Test Fields).

Identical in architecture, training protocol, anti-shortcut controls, 24/7 split,
and 3-panel UTM Zone 36N spatial verification to `colab_deep_patches.ipynb`, using
the 5 raw spectral reflectance bands (`blue`, `green`, `red`, `red_edge`, `nir`)
from `datasets/{historical,2025,2026}/5_band/*_pixel_5bands.csv` + inside-field
`valid_mask` (6 spatial channels total) instead of Tier 2 Vegetation Indices.
"""

from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell


def create_colab_patches_5band_notebook() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata = {
        "colab": {
            "name": "colab_deep_patches_5band.ipynb",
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
r"""# Multi-Era Patch-Based 2D CNN-GRU for Broomrape (*Phelipanche aegyptiaca*) Infestation Detection — Tier 3 Raw 5-Band Reflectance `7×7` Patches (2-Class Binary)
## Center-vs-Surround 2D CNN + Continuous-Time Memory Decay GRU (`TimeAwarePatchCNNGRU`) Across 16 Years of Multi-Constellation Satellite Imagery (2010–2026)

---

### Google Colab Quickstart Guide
1. **Enable GPU Hardware Acceleration**:
   - In Google Colab, navigate to **Runtime $\rightarrow$ Change runtime type $\rightarrow$ Hardware accelerator $\rightarrow$ T4 GPU** (or L4/A100/RTX).
2. **Dataset Location on Google Drive**:
   - Place **`datasets_5band.zip`** (or `datasets.zip`) in:
     - `MyDrive/Colab Notebooks/thesis_project/datasets_5band.zip` (checked first), **OR**
     - `MyDrive/thesis_Code/datasets_5band.zip` / `MyDrive/datasets_5band.zip`.
   - Cell 1 automatically mounts Google Drive, extracts the archive to local Colab SSD (`/content/datasets`) for maximum I/O throughput, and syncs all 300 DPI figures back to Google Drive (`visualizations_tier3_5band_patches/`).

---

### Executive Overview & Tier 3 (`5_band`) Experimental Design
This notebook mirrors `colab_deep_patches.ipynb` identically in model architecture, anti-shortcut controls, 24-Train / 7-Locked-Test split, and evaluation protocol, replacing Tier 2 hand-engineered Vegetation Indices with **Tier 3 raw 5-band surface reflectance** (`blue`, `green`, `red`, `red_edge`, `nir`) to test end-to-end spectral representation learning directly from multi-constellation reflectance:

1. **`7×7` Spatial-Temporal 5-Band Context Patches (`[T_f, 6, 7, 7]`)**: Reconstructs the full UTM Zone 36N (`EPSG:32636`) field raster cube using **all field pixels** (labeled + unlabeled). Unlabeled neighbor pixels serve purely as **spatial context** around each labeled pixel—**only labeled $3 \times 3$ survey windows are predicted and scored**.
2. **Center-vs-Surround 2D CNN + Continuous-Time Decay GRU (`TimeAwarePatchCNNGRU`)**: A lightweight 2D CNN processes each `7×7` patch (**5 spectral bands + inside-field `valid_mask` = 6 channels**) at every overpass, explicitly pooling the **center `3×3` target** and its **contrast against the surrounding `7×7` ring**, then feeding the embedding + elapsed time $\tau_t$ into `TimeAwareGRUCell` with exponential memory decay $\exp(-\lambda \cdot \Delta t_t)$.
3. **Anti-Shortcut Learning Controls**:
   - **Per-Field, Per-Date Relative Normalization (`NORM_MODE = "field_relative"`)**: Robustly standardizes all 5 spectral bands within each field and overpass $t$, removing static radiometric/sensor scaling differences between RapidEye (2010–2012), PlanetScope SuperDove (2025), and Sentinel-2 (2026) without touching any labels.
   - **Within-Field Balanced Sampling + Within-Field Pairwise Ranking Loss**: Forces the network to rank infested pixels higher than healthy pixels **inside the same field**, directly optimizing **Within-Field ROC-AUC** instead of collapsing to one color per field.
   - **8× Dihedral Spatial Augmentation**: Random horizontal/vertical flips and $90^\circ$ rotations of each `7×7` patch during training.
4. **Strict Train / 7-Locked-Test Split & 3-Panel Spatial Verification**: Runs Spatial LOFO CV exclusively on `TRAIN_FIELDS`, evaluates the fold ensemble on the 7 completely unseen `TEST_FIELDS`, and visualizes **Ground Truth | Infestation Probability $P(\text{Infested})$ | Binary Prediction** on true UTM Zone 36N field footprints."""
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

    # Search for Tier 3 (5-band) zip archive first, then full datasets.zip
    zip_candidates = [
        DRIVE_ROOT / "datasets_5band.zip",
        Path("/content/drive/MyDrive/Colab Notebooks/thesis_project/datasets_5band.zip"),
        Path("/content/drive/MyDrive/thesis_Code/datasets_5band.zip"),
        Path("/content/drive/MyDrive/datasets_5band.zip"),
        Path("/content/datasets_5band.zip"),
        DRIVE_ROOT / "datasets.zip",
        Path("/content/drive/MyDrive/datasets.zip"),
        Path("/content/datasets.zip"),
    ]
    zip_found = next((z for z in zip_candidates if z.exists()), None)

    if LOCAL_DATA_ROOT.exists() and any(LOCAL_DATA_ROOT.rglob("*_pixel_5bands.csv")):
        print(f"[Colab] Tier 3 (5-band) dataset already extracted at: {LOCAL_DATA_ROOT}")
        DATA_ROOT = LOCAL_DATA_ROOT
    elif zip_found is not None:
        print(f"[Colab] Extracting {zip_found} to fast local SSD (/content/)...")
        with zipfile.ZipFile(zip_found, "r") as zf:
            zf.extractall("/content")
        DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else Path("/content")
        print(f"[Colab] Extraction complete -> {DATA_ROOT}")
    elif (DRIVE_ROOT / "datasets").exists():
        print(f"[Colab] Copying {DRIVE_ROOT / 'datasets'} to local SSD (/content/datasets)...")
        shutil.copytree(DRIVE_ROOT / "datasets", LOCAL_DATA_ROOT, dirs_exist_ok=True)
        DATA_ROOT = LOCAL_DATA_ROOT
    else:
        raise FileNotFoundError(
            "Could not find 'datasets_5band.zip', 'datasets.zip', or 'datasets/' in Google Drive.\n"
            f"Checked primary folder: {DRIVE_ROOT}"
        )

    VIZ_DIR = DRIVE_ROOT / "visualizations_tier3_5band_patches"
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
else:
    print("[Local Environment] Running outside Google Colab.")
    DATA_ROOT = Path("datasets")
    VIZ_DIR = Path("visualizations_tier3_5band_patches")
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
    roc_auc_score,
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
    # CELL 3: Step 1 Markdown — 7x7 Spatial-Temporal 5-Band Patch Data Contract
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 1: Multi-Era Tier 3 (`5_band`) `7×7` Spatial-Temporal Patch Dataset (`MultiEra5BandPatchDataset`) & Field-Relative Normalization

### 1.1 `7×7` Spatial Context Cube Construction (`PATCH_SIZE = 7`)
For each full-pixel field (`datasets/{historical,2025,2026}/5_band/*_pixel_5bands.csv`), we project **all pixels inside the field polygon** (both labeled $3\times 3$ survey windows and unlabeled background pixels) to metric **UTM Zone 36N (`EPSG:32636`)**, snap them onto their exact native raster grid (`3 m` PlanetScope, `5 m` RapidEye, `10 m` Sentinel-2), and construct a 4D field raster cube `[T_f, 6, H+6, W+6]`:

- **Channels `0..4` (5 Tier 3 Spectral Reflectance Bands)**: `blue`, `green`, `red`, `red_edge`, `nir`.
- **Channel `5` (`valid_mask`)**: Binary mask (`1.0` = valid inside-field pixel with all 5 physical bands finite, `0.0` = outside field boundary or missing overpass value). Zero proxy band substitutions—any pixel missing a physical band is strictly excluded.
- **Phenological Time ($\tau_t$) & Step Gaps ($\Delta t_t$)**: Passed alongside each `7×7` patch sequence into `TimeAwareGRUCell`.
- **Strict Label Masking**: Unlabeled pixels (`Aleket_cnt == NaN`) provide **spatial neighborhood context only** inside `7×7` crops—they **never** enter the loss or prediction evaluation. Sample-only historical point tables without contiguous field pixel grids are skipped so the 31 full-pixel fields match `colab_deep_patches.ipynb` 1-to-1.

### 1.2 Anti-Shortcut Per-Field, Per-Date Normalization (`NORM_MODE`)
- **`NORM_MODE = "field_relative"` (Default, Recommended)**: On each field and overpass $t$, all 5 spectral bands (`blue`, `green`, `red`, `red_edge`, `nir`) are robustly standardized across **all valid pixels in that field on date $t$** ($\tilde{v} = (v - \text{median}_{f,t}) / \max(\text{IQR}_{f,t} / 1.349, 10^{-3})$). This uses **zero labels** (completely zero-leakage on unseen test fields!) while eliminating static RapidEye vs. PlanetScope vs. Sentinel-2 radiometric brightness shortcuts.
- **`NORM_MODE = "global_fold"`**: Standardizes channels `0..4` strictly using the training fold's global mean and standard deviation (available for 1-line ablation).

### 1.3 Binary Target Label Contract (2-Class)
- **Class `0` (Healthy)**: $\text{Aleket\_cnt} == 0$
- **Class `1` (Infested)**: $\text{Aleket\_cnt} > 0$"""
    ))

    # =========================================================================
    # CELL 4: Step 1 Code — MultiEra5BandPatchDataset (7x7 5-Band Patches)
    # =========================================================================
    cells.append(new_code_cell(
r"""PATCH_SIZE: int = 7
PATCH_RADIUS: int = PATCH_SIZE // 2
NORM_MODE: str = "field_relative"  # Options: "field_relative" (anti-shortcut) or "global_fold"
N_BAND_CHANNELS: int = 5
IN_SPATIAL_CHANNELS: int = N_BAND_CHANNELS + 1  # 5 spectral bands + 1 inside-field valid_mask = 6


class MultiEra5BandPatchDataset(Dataset):
    '''
    PyTorch Dataset for Multi-Era Tier 3 (`5_band`) 7x7 Spatial-Temporal Patches.

    Reconstructs each field's complete UTM Zone 36N (EPSG:32636) 4D raster cube
    `cube_pad` of shape [T_f, 6, H + 2*R, W + 2*R] using ALL field pixels (labeled +
    unlabeled), and extracts centered 7x7 neighborhood patches around ONLY the valid
    labeled pixels (3x3 survey windows).

    Per-Sample Tensor Shapes:
        patch_seq : torch.FloatTensor of shape [T_f, 6, 7, 7]
                    Channels 0..4: 5 Tier 3 Spectral Bands (blue, green, red, red_edge, nir)
                    Channel 5    : Binary inside-field spatial validity mask
        tau_seq   : torch.FloatTensor of shape [T_f, 1]
                    Normalized phenological elapsed time tau_t in [0.0, 1.0]
        dt_seq    : torch.FloatTensor of shape [T_f]
                    Normalized inter-observation step gap Delta_t / 56.0
        y         : torch.LongTensor scalar in {0, 1} (0=Healthy, 1=Infested)
    '''

    BAND_COLS: List[str] = [
        "blue",
        "green",
        "red",
        "red_edge",
        "nir",
    ]
    ABS_BAND_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4)
    MAX_SEASON_DAYS: float = 56.0
    ERAS: Tuple[str, ...] = ("historical", "2025", "2026")

    def __init__(
        self,
        data_root: Path = Path("datasets"),
        patch_size: int = PATCH_SIZE,
        norm_mode: str = NORM_MODE,
        eras: Optional[List[str]] = None,
        include_fields: Optional[List[str]] = None,
        band_mean: Optional[np.ndarray] = None,
        band_std: Optional[np.ndarray] = None,
        preloaded_store: Optional[Dict[str, Dict[str, object]]] = None,
    ) -> None:
        super().__init__()
        assert patch_size % 2 == 1 and patch_size >= 3, "patch_size must be an odd integer >= 3"
        assert norm_mode in ("field_relative", "global_fold"), f"Unsupported norm_mode: {norm_mode}"

        self.data_root = Path(data_root)
        self.patch_size = patch_size
        self.patch_radius = patch_size // 2
        self.norm_mode = norm_mode
        self.n_bands = len(self.BAND_COLS)
        self.target_eras = eras if eras is not None else list(self.ERAS)

        # Precompute 2D relative grid offsets for fast vectorized patch extraction
        offs = np.arange(-self.patch_radius, self.patch_radius + 1, dtype=np.int32)
        self._dr, self._dc = np.meshgrid(offs, offs, indexing="ij")  # [P, P]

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

        self.band_mean: Optional[np.ndarray] = (
            np.asarray(band_mean, dtype=np.float32) if band_mean is not None else None
        )
        self.band_std: Optional[np.ndarray] = (
            np.asarray(band_std, dtype=np.float32) if band_std is not None else None
        )

        self.index_map: List[Tuple[str, int]] = []
        for f_key in self.active_fields:
            n_px = self.field_store[f_key]["n_pixels"]
            for px_i in range(n_px):
                self.index_map.append((f_key, px_i))

    def _build_utm36n_footprint_and_cube(
        self,
        df_full: pd.DataFrame,
        valid_labeled_px_ids: np.ndarray,
        dbs_schedule: np.ndarray,
    ) -> Dict[str, object]:
        '''
        Projects ALL unique pixels of a field (labeled + unlabeled) from WGS84
        (EPSG:4326) to metric UTM Zone 36N (EPSG:32636), builds the padded 4D raster
        cube [T_f, 6, H + 2*R, W + 2*R] (5 spectral bands + inside-field valid_mask),
        and returns 1-to-1 grid indices for both the full polygon and labeled pixels.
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

        px_ids_all = px_meta["Pixel_ID"].to_numpy()
        px_id_to_r = dict(zip(px_ids_all, all_rows.tolist()))
        px_id_to_c = dict(zip(px_ids_all, all_cols.tolist()))

        labeled_rows = np.array([px_id_to_r[pid] for pid in valid_labeled_px_ids], dtype=np.int32)
        labeled_cols = np.array([px_id_to_c[pid] for pid in valid_labeled_px_ids], dtype=np.int32)

        # Build 4D raster cube over ALL field pixels (labeled + unlabeled) across dbs_schedule
        t_len = len(dbs_schedule)
        rad = self.patch_radius
        n_ch = self.n_bands
        cube_pad = np.zeros((t_len, n_ch + 1, grid_h + 2 * rad, grid_w + 2 * rad), dtype=np.float32)

        df_valid_all = df_full.dropna(subset=["Pixel_ID", "Days_Before_Sample"]).copy()
        df_valid_all = df_valid_all.drop_duplicates(subset=["Pixel_ID", "Days_Before_Sample"], keep="first")

        for t_idx, dbs_val in enumerate(dbs_schedule):
            sub_t = df_valid_all[np.isclose(df_valid_all["Days_Before_Sample"].to_numpy(dtype=np.float32), dbs_val)]
            if sub_t.empty:
                continue

            pids_t = sub_t["Pixel_ID"].to_numpy()
            in_grid = np.array([pid in px_id_to_r for pid in pids_t], dtype=bool)
            if not np.any(in_grid):
                continue

            sub_t = sub_t.iloc[np.where(in_grid)[0]]
            bands_t = sub_t[self.BAND_COLS].to_numpy(dtype=np.float32)  # [M_t, 5]
            finite_mask = np.isfinite(bands_t).all(axis=1)
            if not np.any(finite_mask):
                continue

            sub_t = sub_t.iloc[np.where(finite_mask)[0]]
            bands_t = bands_t[finite_mask]
            rs_t = np.array([px_id_to_r[pid] for pid in sub_t["Pixel_ID"].to_numpy()], dtype=np.int32) + rad
            cs_t = np.array([px_id_to_c[pid] for pid in sub_t["Pixel_ID"].to_numpy()], dtype=np.int32) + rad

            # Unsupervised per-field, per-date robust standardization across all 5 bands
            # Zero label usage -> completely leak-free on unseen test fields.
            if self.norm_mode == "field_relative":
                bands_proc = bands_t.copy()
                for ch in self.ABS_BAND_INDICES:
                    col_vals = bands_proc[:, ch]
                    med = float(np.median(col_vals))
                    q75, q25 = np.percentile(col_vals, [75.0, 25.0])
                    iqr_std = max(float((q75 - q25) / 1.349), float(np.std(col_vals)), 1e-3)
                    bands_proc[:, ch] = np.clip((col_vals - med) / iqr_std, -6.0, 6.0)
            else:
                bands_proc = bands_t

            for ch in range(n_ch):
                cube_pad[t_idx, ch, rs_t, cs_t] = bands_proc[:, ch]
            cube_pad[t_idx, n_ch, rs_t, cs_t] = 1.0  # Spatial inside-field valid_mask

        return {
            "grid_shape": (grid_h, grid_w),
            "pixel_res_m": pixel_res_m,
            "n_total_field_pixels": int(len(px_meta)),
            "all_rows": all_rows,
            "all_cols": all_cols,
            "labeled_rows": labeled_rows,
            "labeled_cols": labeled_cols,
            "cube_pad": cube_pad,
        }

    def _ingest_all_fields(self) -> Dict[str, Dict[str, object]]:
        '''Scans `datasets/{era}/5_band/*_pixel_5bands.csv` and builds per-field 4D cubes.'''
        store: Dict[str, Dict[str, object]] = {}

        for era in self.ERAS:
            era_dir = self.data_root / era / "5_band"
            if not era_dir.exists():
                continue

            for csv_path in sorted(era_dir.glob("*_pixel_5bands.csv")):
                field_name = csv_path.stem.replace("_pixel_5bands", "")
                df = pd.read_csv(csv_path, low_memory=False)

                required = {"Pixel_ID", "Aleket_cnt", "Days_Before_Sample", "lat", "long"}.union(self.BAND_COLS)
                missing = required - set(df.columns)
                if missing:
                    raise ValueError(f"Schema violation in {csv_path.name}: missing {missing}")

                # Require full contiguous pixel-grid fields (containing unlabeled background pixels)
                # so sparse sample-only historical point files are skipped (exact 31-field match with Tier 2)
                if not df["Aleket_cnt"].isna().any():
                    continue

                # Filter ONLY to ground-truth labeled pixels (3x3 survey windows) with all 5 finite bands
                df_lbl = df[df["Aleket_cnt"].notna()].copy()
                df_lbl = df_lbl.dropna(subset=self.BAND_COLS + ["Days_Before_Sample", "lat", "long"])
                if df_lbl.empty:
                    continue

                # Tabular Schema Assertion: Aleket_cnt in [0, 15]
                aleket_vals = df_lbl["Aleket_cnt"].astype(float)
                assert (aleket_vals >= 0).all() and (aleket_vals <= 15).all(), (
                    f"Out-of-bounds Aleket_cnt in {csv_path.name}"
                )

                df_lbl = (
                    df_lbl.sort_values(["Pixel_ID", "Days_Before_Sample"], ascending=[True, False])
                    .drop_duplicates(subset=["Pixel_ID", "Days_Before_Sample"], keep="first")
                )

                px_counts = df_lbl.groupby("Pixel_ID").size()
                modal_t = int(px_counts.mode().iloc[0])
                valid_px_ids = np.sort(px_counts[px_counts == modal_t].index.to_numpy())
                df_clean = df_lbl[df_lbl["Pixel_ID"].isin(valid_px_ids)].copy()
                df_clean = df_clean.sort_values(
                    ["Pixel_ID", "Days_Before_Sample"], ascending=[True, False]
                )

                n_pixels = len(valid_px_ids)
                if n_pixels == 0:
                    continue

                dbs_arr = (
                    df_clean["Days_Before_Sample"]
                    .to_numpy(dtype=np.float32)
                    .reshape(n_pixels, modal_t)
                )
                dbs_schedule = dbs_arr[0].copy()

                tau_schedule = np.clip(
                    (self.MAX_SEASON_DAYS - dbs_schedule) / self.MAX_SEASON_DAYS, 0.0, 1.0
                ).astype(np.float32)  # [T_f]

                dt_schedule = np.zeros(modal_t, dtype=np.float32)
                if modal_t > 1:
                    delta_days = np.maximum(0.0, dbs_schedule[:-1] - dbs_schedule[1:])
                    dt_schedule[1:] = np.clip(delta_days / self.MAX_SEASON_DAYS, 0.0, 1.0)

                # Binary 2-class target: 0 = Healthy (Aleket == 0), 1 = Infested (Aleket > 0)
                raw_y = (
                    df_clean.groupby("Pixel_ID", sort=True)["Aleket_cnt"]
                    .first()
                    .to_numpy(dtype=np.int64)
                )
                y_mapped = np.where(raw_y > 0, 1, 0).astype(np.int64)

                # Build full UTM Zone 36N 4D raster cube (all pixels) + labeled indices
                spatial_meta = self._build_utm36n_footprint_and_cube(df, valid_px_ids, dbs_schedule)

                # Also extract center-pixel 5-band matrix [N_f, T_f, 5] for fast fold mean/std stats
                rad = self.patch_radius
                c_rows = spatial_meta["labeled_rows"] + rad
                c_cols = spatial_meta["labeled_cols"] + rad
                center_bands = spatial_meta["cube_pad"][:, :self.n_bands, c_rows, c_cols].transpose(2, 0, 1).copy()

                store[field_name] = {
                    "era": era,
                    "field_name": field_name,
                    "seq_len": modal_t,
                    "n_pixels": n_pixels,
                    "pixel_ids": valid_px_ids,
                    "center_bands": center_bands,
                    "dbs_schedule": dbs_schedule,
                    "tau_schedule": tau_schedule,
                    "dt_schedule": dt_schedule,
                    "y": y_mapped,
                    **spatial_meta,
                }

        return store

    def extract_field_patches(
        self,
        field_name: str,
        px_indices: Optional[np.ndarray] = None,
        apply_norm: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        '''
        Vectorized extraction of 7x7 spatial-temporal 5-band patches for `px_indices` in `field_name`.

        Returns:
            patches : float32 [M, T_f, 6, P, P]
            tau_arr : float32 [M, T_f, 1]
            dt_arr  : float32 [M, T_f]
            y_arr   : int64   [M]
        '''
        meta = self.field_store[field_name]
        if px_indices is None:
            px_indices = np.arange(meta["n_pixels"], dtype=np.int64)
        else:
            px_indices = np.asarray(px_indices, dtype=np.int64)

        m_cnt = len(px_indices)
        rad = self.patch_radius
        n_ch = self.n_bands
        r_centers = meta["labeled_rows"][px_indices] + rad  # [M]
        c_centers = meta["labeled_cols"][px_indices] + rad  # [M]

        r_grid = r_centers[:, None, None] + self._dr[None, :, :]  # [M, P, P]
        c_grid = c_centers[:, None, None] + self._dc[None, :, :]  # [M, P, P]

        # cube_pad: [T_f, 6, H+2R, W+2R] -> indexed: [T_f, 6, M, P, P] -> transpose -> [M, T_f, 6, P, P]
        patches = meta["cube_pad"][:, :, r_grid, c_grid].transpose(2, 0, 1, 3, 4).copy()

        if apply_norm and self.band_mean is not None and self.band_std is not None:
            mask = patches[:, :, n_ch : n_ch + 1, :, :]  # [M, T_f, 1, P, P]
            mean_b = self.band_mean.reshape(1, 1, n_ch, 1, 1)
            std_b = self.band_std.reshape(1, 1, n_ch, 1, 1)
            patches[:, :, :n_ch, :, :] = ((patches[:, :, :n_ch, :, :] - mean_b) / std_b) * mask

        tau_arr = np.broadcast_to(meta["tau_schedule"][None, :, None], (m_cnt, meta["seq_len"], 1)).copy()
        dt_arr = np.broadcast_to(meta["dt_schedule"][None, :], (m_cnt, meta["seq_len"])).copy()
        y_arr = meta["y"][px_indices].copy()
        return patches, tau_arr, dt_arr, y_arr

    def compute_training_stats(self, train_fields: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Computes channel-wise mean and std across the 5 Spectral Band channels
        strictly from the specified training fields (zero test-fold leakage).
        '''
        fields_to_use = train_fields if train_fields is not None else self.active_fields
        band_stack = np.concatenate(
            [self.field_store[f]["center_bands"].reshape(-1, self.n_bands) for f in fields_to_use],
            axis=0,
        )
        mean_5 = band_stack.mean(axis=0).astype(np.float32)
        std_5 = np.maximum(band_stack.std(axis=0), 1e-6).astype(np.float32)
        return mean_5, std_5

    def set_normalization(self, band_mean: np.ndarray, band_std: np.ndarray) -> None:
        '''Applies precomputed training fold mean and std to this dataset view.'''
        self.band_mean = np.asarray(band_mean, dtype=np.float32)
        self.band_std = np.maximum(np.asarray(band_std, dtype=np.float32), 1e-6)

    def subset_by_fields(
        self,
        field_names: List[str],
        band_mean: Optional[np.ndarray] = None,
        band_std: Optional[np.ndarray] = None,
    ) -> "MultiEra5BandPatchDataset":
        '''Creates a lightweight Dataset view restricted to `field_names` without re-reading disk.'''
        return MultiEra5BandPatchDataset(
            data_root=self.data_root,
            patch_size=self.patch_size,
            norm_mode=self.norm_mode,
            include_fields=field_names,
            band_mean=band_mean if band_mean is not None else self.band_mean,
            band_std=band_std if band_std is not None else self.band_std,
            preloaded_store=self.field_store,
        )

    def get_all_labels(self) -> np.ndarray:
        '''Returns concatenated 1D array of all binary labels `y` in the active fields.'''
        return np.concatenate([self.field_store[f]["y"] for f in self.active_fields], axis=0)

    def get_summary_dataframe(self) -> pd.DataFrame:
        '''Returns a field-level summary DataFrame of sequence lengths, footprint coverage, and binary counts.'''
        rows = []
        for f_key in self.active_fields:
            meta = self.field_store[f_key]
            y_arr = meta["y"]
            n_tot = meta["n_total_field_pixels"]
            n_lbl = meta["n_pixels"]
            n_c0 = int((y_arr == 0).sum())
            n_c1 = int((y_arr == 1).sum())
            rows.append({
                "Era": meta["era"],
                "Field": f_key,
                "Res_m": meta["pixel_res_m"],
                "Grid_HxW": f"{meta['grid_shape'][0]}x{meta['grid_shape'][1]}",
                "Seq_Len_T": meta["seq_len"],
                "Field_Total_Px": n_tot,
                "Labeled_Px": n_lbl,
                "Labeled_%": round(100.0 * n_lbl / max(1, n_tot), 1),
                "Class_0_Healthy": n_c0,
                "Class_1_Infested": n_c1,
                "Present_Classes": int(n_c0 > 0) + int(n_c1 > 0),
                "Minority_%": round(100.0 * min(n_c0, n_c1) / max(1, n_lbl), 1),
            })
        return pd.DataFrame(rows)

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f_key, px_i = self.index_map[idx]
        patches, tau_arr, dt_arr, y_arr = self.extract_field_patches(
            f_key, np.array([px_i], dtype=np.int64), apply_norm=True
        )
        return (
            torch.from_numpy(patches[0]),
            torch.from_numpy(tau_arr[0]),
            torch.from_numpy(dt_arr[0]),
            torch.tensor(int(y_arr[0]), dtype=torch.long),
        )"""
    ))

    # =========================================================================
    # CELL 5: Step 1 Verification — Ingest All Tier 3 (5-Band) Fields
    # =========================================================================
    cells.append(new_code_cell(
r"""# Instantiate the Master Multi-Era Tier 3 (5-Band) 7x7 Patch Dataset across all 3 eras
master_dataset = MultiEra5BandPatchDataset(data_root=DATA_ROOT, patch_size=PATCH_SIZE, norm_mode=NORM_MODE)
df_summary = master_dataset.get_summary_dataframe()

total_cube_mb = sum(m["cube_pad"].nbytes for m in master_dataset.field_store.values()) / (1024**2)

print("=" * 102)
print(
    f"MULTI-ERA TIER 3 (5-BAND) 7x7 PATCH INGESTION COMPLETE (NORM_MODE='{NORM_MODE}'): "
    f"{len(df_summary)} FIELDS | {len(master_dataset):,} LABELED / {df_summary['Field_Total_Px'].sum():,} TOTAL FIELD PIXELS "
    f"| Cube RAM: {total_cube_mb:.1f} MB"
)
print("=" * 102)
display(
    df_summary.groupby("Era")
    .agg(
        Fields=("Field", "count"),
        Min_T=("Seq_Len_T", "min"),
        Max_T=("Seq_Len_T", "max"),
        Field_Total_Px=("Field_Total_Px", "sum"),
        Labeled_Px=("Labeled_Px", "sum"),
        Class_0_Healthy=("Class_0_Healthy", "sum"),
        Class_1_Infested=("Class_1_Infested", "sum"),
    )
    .reindex(["historical", "2025", "2026"])
)

n_mixed = int((df_summary["Present_Classes"] == 2).sum())
print(f"\nMixed-class fields (both Healthy & Infested present): {n_mixed}/{len(df_summary)}")
print("  -> Within-Field ROC-AUC will be tracked on mixed fields so field-level shortcuts cannot hide.")

print(f"\n--- Per-Field Spatial Footprint, Sequence Length & Binary Class Profile (All {len(df_summary)} Fields) ---")
display(df_summary)

# Diagnostic check: inspect per-era normalized 5-band means across the 3 eras
print(f"\n--- Per-Era Center-Pixel 5-Band Means (After NORM_MODE='{NORM_MODE}') ---")
era_means = {}
for era in ("historical", "2025", "2026"):
    era_fields = [f for f in master_dataset.active_fields if master_dataset.field_store[f]["era"] == era]
    if era_fields:
        m_era, _ = master_dataset.compute_training_stats(era_fields)
        era_means[era] = m_era
df_era_means = pd.DataFrame(era_means, index=MultiEra5BandPatchDataset.BAND_COLS).round(4)
display(df_era_means)

# Verify sample 7x7 5-band patch tensor shapes
sample_mean, sample_std = master_dataset.compute_training_stats()
master_dataset.set_normalization(sample_mean, sample_std)
p_sample, tau_sample, dt_sample, y_sample = master_dataset[0]
print(
    f"\nSample 7x7 5-Band Patch Tensor Shapes -> "
    f"patch_seq: {tuple(p_sample.shape)}, tau_seq: {tuple(tau_sample.shape)}, "
    f"dt_seq: {tuple(dt_sample.shape)}, y: {y_sample.item()}"
)"""
    ))

    # =========================================================================
    # CELL 6: Step 2 Markdown — Patch 2D CNN + TimeAwareGRU Architecture
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 2: Patch-Based 2D CNN + Continuous-Time Decay GRU (`TimeAwarePatchCNNGRU` — 5-Band Input)

### 2.1 Dual Center-vs-Surround 2D CNN Spatial Encoder
At every overpass $t$, each `7×7` neighborhood patch (**6 channels**: 5 spectral reflectance bands `blue`, `green`, `red`, `red_edge`, `nir` + inside-field `valid_mask`) is encoded by the exact same lightweight 2D CNN (`Conv2d(6, 24, 3×3) -> GroupNorm -> GELU -> Conv2d(24, 32, 3×3) -> GroupNorm -> GELU`). To explicitly detect localized broomrape patches standing out from healthy surrounding crop rows, we extract **two complementary spatial pools**:
1. **Center `3×3` Target Representation**: Mean feature vector over the inner `3×3` survey window (`feat[:, :, 2:5, 2:5]`).
2. **Center-Minus-Surround Contrast**: Difference between the center `3×3` and the full valid `7×7` neighborhood (`center_feat - full_feat`).

Concatenating `[center_feat, contrast_feat, tau_t]` projects into a 48-dim embedding $e_t$, which feeds into `TimeAwareGRUCell` with continuous-time exponential memory decay:
$$\gamma_t = \exp\Big(-\max(0, W_\gamma \Delta t_t + b_\gamma)\Big), \qquad \tilde{h}_{t-1} = h_{t-1} \odot \gamma_t$$

### 2.2 Training-Only 8× Dihedral Spatial Augmentation
Because broomrape foci have no preferred compass orientation, during `.train()` each `7×7` patch undergoes random horizontal flips, vertical flips, and $90^\circ$ rotations consistently across all $T$ overpasses, providing **free 8× geometric augmentation** to combat overfitting."""
    ))

    # =========================================================================
    # CELL 7: Step 2 Code — TimeAwareGRUCell & TimeAwarePatchCNNGRU (6 Channels)
    # =========================================================================
    cells.append(new_code_cell(
r"""class TimeAwareGRUCell(nn.Module):
    '''
    Continuous-Time Gated Recurrent Unit Cell with Exponential Memory Decay
    and Recurrent Layer Normalization.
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


class PatchSpatialEncoder2D(nn.Module):
    '''
    Lightweight 2D CNN Encoder for 7x7 Tier 3 5-Band + Valid-Mask Patches.
    Produces a Center-3x3 + Center-vs-Surround Contrast spatial representation.

    Input  : [N, 6, 7, 7] (5 spectral bands + last channel valid_mask)
    Output : [N, 2 * conv_channels]
    '''

    def __init__(
        self,
        in_channels: int = IN_SPATIAL_CHANNELS,
        conv_channels: int = 32,
        spatial_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        mid_channels = 24
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=mid_channels),
            nn.GELU(),
            nn.Dropout2d(spatial_dropout),
            nn.Conv2d(mid_channels, conv_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=conv_channels),
            nn.GELU(),
        )

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        valid_mask = x_spatial[:, -1:, :, :]                       # [N, 1, 7, 7]
        feat = self.conv_block(x_spatial)                          # [N, C, 7, 7]

        # Masked average over inner 3x3 target window (indices 2..4)
        c_mask = valid_mask[:, :, 2:5, 2:5]
        c_denom = c_mask.sum(dim=(-2, -1)).clamp(min=1.0)
        center_pool = (feat[:, :, 2:5, 2:5] * c_mask).sum(dim=(-2, -1)) / c_denom

        # Masked average over full 7x7 neighborhood
        f_denom = valid_mask.sum(dim=(-2, -1)).clamp(min=1.0)
        full_pool = (feat * valid_mask).sum(dim=(-2, -1)) / f_denom

        # Explicit center-vs-surround spatial contrast
        contrast_pool = center_pool - full_pool
        return torch.cat([center_pool, contrast_pool], dim=-1)     # [N, 2C]


class TimeAwarePatchCNNGRU(nn.Module):
    '''
    End-to-End Patch-Based 2D CNN + Continuous-Time Decay GRU for Binary
    Broomrape Detection on 7x7 Tier 3 5-Band Spatial-Temporal Patches.

    Input Tensor Shapes:
        patch_seq : [B, T_max, 6, 7, 7] (5 spectral bands + inside-field valid_mask)
        tau_seq   : [B, T_max, 1]       (Elapsed phenological time tau_t in [0, 1])
        dt_seq    : [B, T_max]          (Normalized inter-step elapsed time Delta_t / 56.0)
        seq_lens  : Optional [B] LongTensor of valid sequence lengths in [1, T_max]
    Output Tensor Shape:
        logits    : [B, 2]              (Unnormalized class logits for Healthy=0, Infested=1)
    '''

    def __init__(
        self,
        in_spatial_channels: int = IN_SPATIAL_CHANNELS,
        conv_channels: int = 32,
        encoder_dim: int = 48,
        hidden_dim: int = 48,
        num_classes: int = 2,
        dropout: float = 0.35,
        input_noise_std: float = 0.05,
        spatial_aug: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_noise_std = input_noise_std
        self.spatial_aug = spatial_aug

        self.spatial_encoder = PatchSpatialEncoder2D(
            in_channels=in_spatial_channels,
            conv_channels=conv_channels,
            spatial_dropout=dropout * 0.45,
        )

        # Combine [center_pool (C), contrast_pool (C), tau_t (1)] -> encoder_dim
        self.step_proj = nn.Sequential(
            nn.Linear(2 * conv_channels + 1, encoder_dim),
            nn.LayerNorm(encoder_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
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

    @staticmethod
    def _apply_dihedral_aug(patches: torch.Tensor) -> torch.Tensor:
        '''Applies random H-flip, V-flip, and 90-deg rotation consistently across time T.'''
        # patches: [B, T, C, H, W]
        if torch.rand(1).item() < 0.5:
            patches = torch.flip(patches, dims=[-1])
        if torch.rand(1).item() < 0.5:
            patches = torch.flip(patches, dims=[-2])
        k_rot = int(torch.randint(0, 4, (1,)).item())
        if k_rot > 0:
            patches = torch.rot90(patches, k=k_rot, dims=[-2, -1])
        return patches

    def forward(
        self,
        patch_seq: torch.Tensor,
        tau_seq: torch.Tensor,
        dt_seq: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, max_seq_len, c_dim, h_dim, w_dim = patch_seq.shape
        x_in = patch_seq

        if self.training:
            if self.spatial_aug:
                x_in = self._apply_dihedral_aug(x_in)
            if self.input_noise_std > 0.0:
                valid_mask = x_in[:, :, -1:, :, :]
                feat_part = x_in[:, :, :-1, :, :]
                noise = torch.randn_like(feat_part) * self.input_noise_std
                x_in = torch.cat([(feat_part + noise) * valid_mask, valid_mask], dim=2)

        # Encode all (B * T_max) 7x7 spatial patches in parallel via 2D CNN
        flat_patches = x_in.reshape(batch_size * max_seq_len, c_dim, h_dim, w_dim)
        spatial_emb = self.spatial_encoder(flat_patches).reshape(batch_size, max_seq_len, -1)

        # Fuse spatial embedding with chronological elapsed time tau_t
        step_emb = self.step_proj(torch.cat([spatial_emb, tau_seq], dim=-1))  # [B, T_max, D]

        h_t = torch.zeros(batch_size, self.hidden_dim, device=patch_seq.device, dtype=patch_seq.dtype)
        h_steps: List[torch.Tensor] = []
        for t in range(max_seq_len):
            h_t = self.gru_cell(step_emb[:, t, :], h_t, dt_seq[:, t].unsqueeze(-1))
            h_steps.append(h_t)

        if seq_lens is None:
            h_final = h_t
        else:
            h_stack = torch.stack(h_steps, dim=1)  # [B, T_max, H]
            last_idx = (seq_lens - 1).clamp(min=0, max=max_seq_len - 1)
            h_final = h_stack[torch.arange(batch_size, device=patch_seq.device), last_idx, :]

        return self.classifier(h_final)


# Quick parameter count & forward-pass verification
_test_model = TimeAwarePatchCNNGRU(
    in_spatial_channels=IN_SPATIAL_CHANNELS,
    conv_channels=32,
    encoder_dim=48,
    hidden_dim=48,
    num_classes=2,
    dropout=0.35,
).to(DEVICE)
_n_params = sum(p.numel() for p in _test_model.parameters() if p.requires_grad)
print(
    f"TimeAwarePatchCNNGRU (Tier 3 5-Band 7x7 Patches, C={IN_SPATIAL_CHANNELS}, 2-Class Binary) "
    f"initialized on {DEVICE} | Trainable Parameters: {_n_params:,}"
)"""
    ))

    # =========================================================================
    # CELL 8: Step 3 Markdown — Within-Field Ranking Loss & Honest Metrics
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 3: Imbalance-Robust Classification + Within-Field Pairwise Ranking Loss & Honest Evaluation Metrics

To stop the network from collapsing to a single prediction per field, we combine weighted binary Cross-Entropy with a **Within-Field Pairwise Ranking Loss** computed strictly on `(Infested, Healthy)` pixel pairs drawn from the **same field $f$** inside each mini-batch:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(\text{logits}, y) + \lambda_{\text{rank}} \cdot \frac{1}{|F_{\text{mixed}}|} \sum_{f \in F_{\text{mixed}}} \text{mean}_{i \in \text{Inf}_f,\; j \in \text{Hlt}_f}\!\Big[\text{softplus}\big(-(s_i - s_j)\big)\Big]$$

where $s = \text{logit}_1 - \text{logit}_0$ is the infestation log-odds. Because any constant field-level offset $b_f$ cancels out in $s_i - s_j$, the model is explicitly rewarded for separating sick patches from healthy pixels **inside the same field**.

Alongside Accuracy, Macro F1, and Weighted F1, we evaluate **Within-Field ROC-AUC** (on mixed fields)—a threshold-free metric where a pure field-level shortcut scores **0.50**."""
    ))

    # =========================================================================
    # CELL 9: Step 3 Code — Class Weights, Within-Field Ranking Loss & Metrics
    # =========================================================================
    cells.append(new_code_cell(
r"""def compute_fold_class_weights(
    y_train: np.ndarray, num_classes: int = 2, power: float = 0.50
) -> torch.Tensor:
    '''Computes smoothed inverse-frequency class weights strictly from training labels.'''
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    total = float(len(y_train))
    raw_weights = total / (num_classes * np.maximum(counts, 1.0))
    smoothed_weights = np.power(raw_weights, power)
    norm_weights = smoothed_weights / smoothed_weights.sum() * num_classes
    return torch.tensor(norm_weights, dtype=torch.float32, device=DEVICE)


def within_field_pairwise_ranking_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    field_ids: torch.Tensor,
) -> torch.Tensor:
    '''
    Computes smooth pairwise AUC ranking loss strictly between positive (Infested=1)
    and negative (Healthy=0) samples belonging to the SAME field inside a mini-batch.
    Cancels out any constant per-field logit bias, preventing whole-field collapse.
    '''
    scores = logits[:, 1] - logits[:, 0]  # Infestation log-odds [B]
    pair_losses: List[torch.Tensor] = []

    for fid in torch.unique(field_ids):
        f_mask = field_ids == fid
        pos_scores = scores[f_mask & (targets == 1)]
        neg_scores = scores[f_mask & (targets == 0)]
        if pos_scores.numel() > 0 and neg_scores.numel() > 0:
            diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)  # [N_pos, N_neg]
            pair_losses.append(F.softplus(-diff).mean())

    if not pair_losses:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    return torch.stack(pair_losses).mean()


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    '''
    Computes Binary Accuracy, Global 2-Class Macro F1, Present-Class Macro F1,
    Weighted F1, per-class F1, and ROC-AUC (NaN when only 1 class is present).
    '''
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    per_cls_f1 = f1_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)

    present_classes = np.unique(y_true)
    present_macro_f1 = float(
        f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0)
    )

    if y_prob is not None and len(present_classes) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    else:
        roc_auc = float("nan")

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "present_macro_f1": present_macro_f1,
        "weighted_f1": weighted_f1,
        "f1_class_0": float(per_cls_f1[0]),
        "f1_class_1": float(per_cls_f1[1]),
        "roc_auc": roc_auc,
    }


global_y = master_dataset.get_all_labels()
global_weights = compute_fold_class_weights(global_y, num_classes=2, power=0.50)
for c_idx, c_name in enumerate(["Class 0 (Healthy)", "Class 1 (Infested)"]):
    cnt = int((global_y == c_idx).sum())
    pct = 100.0 * cnt / len(global_y)
    print(f"{c_name:<22s}: n = {cnt:6,d} ({pct:5.1f}%) | Smoothed Weight w_{c_idx} = {global_weights[c_idx].item():.4f}")"""
    ))

    # =========================================================================
    # CELL 10: Step 4 Markdown — Single-Field Sanity Overfit Test
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 4: Single-Field Sanity Overfit Verification (`Gonen_2025`, 60 Epochs — Tier 3 5-Band)

Before launching Spatial LOFO cross-validation, we run a **Single-Field Sanity Overfit Test** on `Gonen_2025` ($N = 1,886$ labeled `7×7` 5-band patches, both Healthy and Infested classes present) with minimal regularization (`dropout=0.05`, `input_noise_std=0.0`, `spatial_aug=False`) to confirm clean 2D CNN + GRU gradient flow directly on raw 5-band surface reflectance."""
    ))

    # =========================================================================
    # CELL 11: Step 4 Code — Single-Field Sanity Overfit Test (60 Epochs)
    # =========================================================================
    cells.append(new_code_cell(
r"""SANITY_FIELD = "Gonen_2025"
SANITY_EPOCHS = 60
SANITY_BATCH_SIZE = 64

sanity_mean, sanity_std = master_dataset.compute_training_stats([SANITY_FIELD])
sanity_ds = master_dataset.subset_by_fields([SANITY_FIELD], band_mean=sanity_mean, band_std=sanity_std)
sanity_t = master_dataset.field_store[SANITY_FIELD]["seq_len"]

# Pre-extract all Gonen_2025 7x7 5-band patches once for fast sanity training
p_san, tau_san, dt_san, y_san = sanity_ds.extract_field_patches(SANITY_FIELD, apply_norm=True)
sanity_tensor_ds = torch.utils.data.TensorDataset(
    torch.from_numpy(p_san),
    torch.from_numpy(tau_san),
    torch.from_numpy(dt_san),
    torch.from_numpy(y_san),
)
sanity_loader = DataLoader(sanity_tensor_ds, batch_size=SANITY_BATCH_SIZE, shuffle=True)

torch.manual_seed(RANDOM_SEED)
sanity_model = TimeAwarePatchCNNGRU(
    in_spatial_channels=IN_SPATIAL_CHANNELS,
    conv_channels=32,
    encoder_dim=48,
    hidden_dim=48,
    num_classes=2,
    dropout=0.05,
    input_noise_std=0.0,
    spatial_aug=False,
).to(DEVICE)

sanity_weights = compute_fold_class_weights(y_san, num_classes=2, power=0.75)
sanity_criterion = nn.CrossEntropyLoss(weight=sanity_weights)
sanity_optimizer = torch.optim.AdamW(sanity_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
sanity_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(sanity_optimizer, T_max=SANITY_EPOCHS)

sanity_history: List[Dict[str, float]] = []

print(
    f"Running Single-Field Sanity Overfit on '{SANITY_FIELD}' "
    f"(n={len(y_san)} labeled 7x7 5-band patches, T={sanity_t}) for {SANITY_EPOCHS} epochs..."
)
for epoch in range(1, SANITY_EPOCHS + 1):
    sanity_model.train()
    epoch_loss = 0.0
    all_preds, all_probs, all_targets = [], [], []

    for p_b, tau_b, dt_b, y_b in sanity_loader:
        p_b = p_b.to(DEVICE)
        tau_b = tau_b.to(DEVICE)
        dt_b = dt_b.to(DEVICE)
        y_b = y_b.to(DEVICE)

        sanity_optimizer.zero_grad()
        logits = sanity_model(p_b, tau_b, dt_b)
        loss = sanity_criterion(logits, y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(sanity_model.parameters(), max_norm=1.0)
        sanity_optimizer.step()

        probs_b = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        epoch_loss += loss.item() * len(y_b)
        all_preds.append(logits.argmax(dim=-1).detach().cpu().numpy())
        all_probs.append(probs_b)
        all_targets.append(y_b.detach().cpu().numpy())

    sanity_scheduler.step()
    avg_loss = epoch_loss / len(y_san)
    metrics_ep = evaluate_predictions(
        np.concatenate(all_targets), np.concatenate(all_preds), np.concatenate(all_probs)
    )

    sanity_history.append({
        "epoch": epoch,
        "loss": avg_loss,
        "accuracy": metrics_ep["accuracy"] * 100.0,
        "macro_f1": metrics_ep["macro_f1"] * 100.0,
        "roc_auc": metrics_ep["roc_auc"] * 100.0,
    })

    if epoch == 1 or epoch % 10 == 0 or epoch == SANITY_EPOCHS:
        print(
            f"  Epoch {epoch:02d}/{SANITY_EPOCHS:02d} | Loss: {avg_loss:.4f} | "
            f"Acc: {metrics_ep['accuracy']*100:.2f}% | Macro F1: {metrics_ep['macro_f1']*100:.2f}% | "
            f"ROC-AUC: {metrics_ep['roc_auc']:.4f}"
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
ax_loss.set_title(f"Sanity Overfit Loss Convergence ({SANITY_FIELD} — 5-Band 7x7 Patches)", weight="bold")
ax_loss.set_xlabel("Training Epoch")
ax_loss.set_ylabel("Weighted Cross-Entropy Loss")
ax_loss.grid(True, linestyle="--", alpha=0.5)
ax_loss.legend(loc="upper right")

r_s_loss, p_loss = stats.spearmanr(df_sanity["epoch"], df_sanity["loss"])
ax_loss.text(
    0.05, 0.15,
    f"Sample Size: n = {len(y_san):,} labeled 7x7 5-band patches (T = {sanity_t})\n"
    f"Architecture: 2D CNN + TimeAwareGRU (Tier 3 5-Band, 2-Class)\n"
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
ax_metric.plot(
    df_sanity["epoch"], df_sanity["roc_auc"],
    color="#9467bd", linewidth=2.0, linestyle=":", label="Training ROC-AUC (%)"
)
ax_metric.set_title(f"Sanity Overfit Classification Capacity ({SANITY_FIELD} — 5-Band)", weight="bold")
ax_metric.set_xlabel("Training Epoch")
ax_metric.set_ylabel("Metric Score (%)")
ax_metric.set_ylim(40, 102)
ax_metric.grid(True, linestyle="--", alpha=0.5)
ax_metric.legend(loc="lower right")

ax_metric.text(
    0.05, 0.15,
    f"Peak Accuracy: {df_sanity['accuracy'].max():.2f}%\n"
    f"Peak Macro F1: {df_sanity['macro_f1'].max():.2f}%\n"
    f"Peak ROC-AUC : {df_sanity['roc_auc'].max():.2f}%",
    transform=ax_metric.transAxes, fontsize=9.5,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="gray")
)

plt.suptitle(
    "Step 4 Verification: Single-Field Sanity Overfit Test (TimeAwarePatchCNNGRU — Tier 3 5-Band 7x7 Patches)",
    weight="bold", y=1.01
)
plt.tight_layout()

sanity_fig_path = VIZ_DIR / "multi_era_patch_5band_cnngru_sanity_overfit.png"
fig.savefig(sanity_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved 300 DPI Sanity Overfit Figure -> {sanity_fig_path}")"""
    ))

    # =========================================================================
    # CELL 13: Step 5 Markdown — Strict Train / 7-Locked-Test Split & LOFO CV
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 5: Locked 7-Field Test Split & Regularized Spatial LOFO Cross-Validation (Tier 3 5-Band `7×7` Patches)

### 5.1 Strict Train / Locked Test Field Partition (Zero Test Leakage)
Identical to `colab_deep_patches.ipynb` (`RANDOM_SEED = 42`):
- **Locked Test Set (`7` fields)**: 3 Historical + 3 from 2025 + 1 from 2026 — **never touched** during fold normalization, class weighting, or training.
- **Training Pool (`TRAIN_FIELDS`)**: Evaluated via **Spatial Leave-One-Field-Out (LOFO)** CV. All trained fold models are saved and ensembled (probability averaging) to predict the 7 completely unseen `TEST_FIELDS`.

### 5.2 Anti-Shortcut Training Controls
1. **Within-Field Balanced Sampling**: For mixed training fields, draws balanced Healthy and Infested patches **from the same field** in every epoch (capping oversampling at `4×` minority size so tiny minority counts aren't over-duplicated).
2. **Mixed-Field Mini-Batches + Within-Field Pairwise Ranking Loss (`RANK_LOSS_WEIGHT = 0.50`)**: Every batch mixes all fold-training fields and directly optimizes within-field separation between Infested and Healthy patches.
3. **8× Dihedral Flip/Rotate + Temporal Thinning Augmentation**: Prevents orientation and sequence-length memorization."""
    ))

    # =========================================================================
    # CELL 14: Strict Hold-Out Test Field Selection (Identical to Tier 2 Split)
    # =========================================================================
    cells.append(new_code_cell(
r"""# 1. Strict hold-out test field selection (exact same seed & split as colab_deep_patches.ipynb)
HIST_CANDIDATES = [f for f in master_dataset.active_fields if master_dataset.field_store[f]["era"] == "historical"]
ERA25_CANDIDATES = [f for f in master_dataset.active_fields if master_dataset.field_store[f]["era"] == "2025"]
ERA26_CANDIDATES = [f for f in master_dataset.active_fields if master_dataset.field_store[f]["era"] == "2026"]

rng_select = np.random.default_rng(RANDOM_SEED)

# Select exactly 3 Historical, 3 from 2025, and 1 from 2026
TEST_FIELDS: List[str] = (
    rng_select.choice(HIST_CANDIDATES, size=3, replace=False).tolist()
    + rng_select.choice(ERA25_CANDIDATES, size=3, replace=False).tolist()
    + rng_select.choice(ERA26_CANDIDATES, size=1, replace=False).tolist()
)

# Training fields are strictly those not selected as test fields
TRAIN_FIELDS: List[str] = [f for f in master_dataset.active_fields if f not in TEST_FIELDS]

print("=" * 92)
print(f"Selected Locked TEST Fields ({len(TEST_FIELDS)}): {TEST_FIELDS}")
print(f"Active TRAIN Fields         ({len(TRAIN_FIELDS)}): {TRAIN_FIELDS}")
print("=" * 92)

print("\n--- Locked Test Set Class Composition ---")
display(df_summary[df_summary["Field"].isin(TEST_FIELDS)].reset_index(drop=True))"""
    ))

    # =========================================================================
    # CELL 15: Step 5 Code — Mixed-Field 5-Band Patch CNN-GRU LOFO Training
    # =========================================================================
    cells.append(new_code_cell(
r"""def build_mixed_field_patch_epoch_tensors(
    dataset: MultiEra5BandPatchDataset,
    train_fields: List[str],
    max_px_per_field: int = 500,
    temporal_thin_prob: float = 0.35,
    within_field_balance: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''
    Samples a globally shuffled, field-balanced pool of padded 7x7 5-band patch sequences
    across all `train_fields` for one training epoch.

    For mixed fields (containing both Healthy and Infested pixels), applies gentle
    within-field class balancing so field/era shortcuts yield only ~50% accuracy.

    Returns:
        p_pad    : float32 [M, T_max, 6, P, P]
        tau_pad  : float32 [M, T_max, 1]
        dt_pad   : float32 [M, T_max]
        seq_lens : int64   [M]
        y_all    : int64   [M]
        f_ids    : int64   [M]  (integer field identifier for within-field ranking loss)
    '''
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    max_t = max(dataset.field_store[f]["seq_len"] for f in train_fields)
    p_sz = dataset.patch_size
    c_in = dataset.n_bands + 1

    p_chunks: List[np.ndarray] = []
    tau_chunks: List[np.ndarray] = []
    dt_chunks: List[np.ndarray] = []
    len_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []
    fid_chunks: List[np.ndarray] = []

    for f_id, f_name in enumerate(train_fields):
        meta = dataset.field_store[f_name]
        n_px = meta["n_pixels"]
        t_f = meta["seq_len"]
        y_full = meta["y"]

        idx_0 = np.where(y_full == 0)[0]
        idx_1 = np.where(y_full == 1)[0]

        if within_field_balance and len(idx_0) > 0 and len(idx_1) > 0:
            half_cap = max_px_per_field // 2
            n_min = min(len(idx_0), len(idx_1))
            # Cap minority upsampling at 4x to avoid memorizing tiny 9-pixel pockets
            take_0 = min(half_cap, max(len(idx_0), min(half_cap, n_min * 4)))
            take_1 = min(half_cap, max(len(idx_1), min(half_cap, n_min * 4)))
            take_0 = min(take_0, half_cap)
            take_1 = min(take_1, half_cap)
            c0 = rng.choice(idx_0, size=take_0, replace=(take_0 > len(idx_0)))
            c1 = rng.choice(idx_1, size=take_1, replace=(take_1 > len(idx_1)))
            chosen = np.concatenate([c0, c1])
        else:
            if n_px > max_px_per_field:
                chosen = rng.choice(n_px, size=max_px_per_field, replace=False)
            else:
                chosen = np.arange(n_px)

        m_f = len(chosen)
        patches_f, tau_f, dt_f, y_f = dataset.extract_field_patches(f_name, chosen, apply_norm=True)
        dbs_sched = meta["dbs_schedule"]  # [T_f]

        p_p = np.zeros((m_f, max_t, c_in, p_sz, p_sz), dtype=np.float32)
        tau_p = np.zeros((m_f, max_t, 1), dtype=np.float32)
        dt_p = np.zeros((m_f, max_t), dtype=np.float32)
        lens_f = np.full(m_f, t_f, dtype=np.int64)

        p_p[:, :t_f] = patches_f
        tau_p[:, :t_f] = tau_f
        dt_p[:, :t_f] = dt_f

        # Training-only chronological temporal thinning on long sequences (T_f >= 5)
        if temporal_thin_prob > 0.0 and t_f >= 5:
            aug_indices = np.where(rng.random(m_f) < temporal_thin_prob)[0]
            if len(aug_indices) > 0:
                n_patterns = min(8, len(aug_indices))
                for grp_idx in np.array_split(aug_indices, n_patterns):
                    new_t = int(rng.integers(3, t_f))
                    prev_steps = np.sort(rng.choice(t_f - 1, size=new_t - 1, replace=False))
                    sub_steps = np.append(prev_steps, t_f - 1)

                    dbs_sub = dbs_sched[sub_steps]
                    dt_sub = np.zeros(new_t, dtype=np.float32)
                    delta_days = np.maximum(0.0, dbs_sub[:-1] - dbs_sub[1:])
                    dt_sub[1:] = np.clip(delta_days / dataset.MAX_SEASON_DAYS, 0.0, 1.0)

                    p_p[grp_idx] = 0.0
                    tau_p[grp_idx] = 0.0
                    dt_p[grp_idx] = 0.0
                    p_p[grp_idx, :new_t] = patches_f[grp_idx][:, sub_steps]
                    tau_p[grp_idx, :new_t] = tau_f[grp_idx][:, sub_steps]
                    dt_p[grp_idx, :new_t] = dt_sub[None, :]
                    lens_f[grp_idx] = new_t

        p_chunks.append(p_p)
        tau_chunks.append(tau_p)
        dt_chunks.append(dt_p)
        len_chunks.append(lens_f)
        y_chunks.append(y_f)
        fid_chunks.append(np.full(m_f, f_id, dtype=np.int64))

    p_epoch = np.concatenate(p_chunks, axis=0)
    tau_epoch = np.concatenate(tau_chunks, axis=0)
    dt_epoch = np.concatenate(dt_chunks, axis=0)
    lens_epoch = np.concatenate(len_chunks, axis=0)
    y_epoch = np.concatenate(y_chunks, axis=0)
    fid_epoch = np.concatenate(fid_chunks, axis=0)

    perm = rng.permutation(len(y_epoch))
    return (
        p_epoch[perm],
        tau_epoch[perm],
        dt_epoch[perm],
        lens_epoch[perm],
        y_epoch[perm],
        fid_epoch[perm],
    )


def train_one_epoch_patch_mixed(
    model: nn.Module,
    dataset: MultiEra5BandPatchDataset,
    train_fields: List[str],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch_size: int = 256,
    max_px_per_field: int = 500,
    temporal_thin_prob: float = 0.35,
    rank_loss_weight: float = 0.50,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, Dict[str, float]]:
    '''Trains `TimeAwarePatchCNNGRU` for one epoch with CE + Within-Field Pairwise Ranking Loss.'''
    model.train()
    p_ep, tau_ep, dt_ep, lens_ep, y_ep, fid_ep = build_mixed_field_patch_epoch_tensors(
        dataset,
        train_fields,
        max_px_per_field=max_px_per_field,
        temporal_thin_prob=temporal_thin_prob,
        within_field_balance=True,
        rng=rng,
    )

    n_total = len(y_ep)
    total_loss = 0.0
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for start_i in range(0, n_total, batch_size):
        end_i = min(start_i + batch_size, n_total)
        p_b = torch.from_numpy(p_ep[start_i:end_i]).to(DEVICE)
        tau_b = torch.from_numpy(tau_ep[start_i:end_i]).to(DEVICE)
        dt_b = torch.from_numpy(dt_ep[start_i:end_i]).to(DEVICE)
        len_b = torch.from_numpy(lens_ep[start_i:end_i]).to(DEVICE)
        y_b = torch.from_numpy(y_ep[start_i:end_i]).to(DEVICE)
        fid_b = torch.from_numpy(fid_ep[start_i:end_i]).to(DEVICE)

        optimizer.zero_grad()
        logits = model(p_b, tau_b, dt_b, seq_lens=len_b)
        ce_loss = criterion(logits, y_b)
        if rank_loss_weight > 0.0:
            r_loss = within_field_pairwise_ranking_loss(logits, y_b, fid_b)
            loss = ce_loss + rank_loss_weight * r_loss
        else:
            loss = ce_loss

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = end_i - start_i
        total_loss += ce_loss.item() * bs
        probs_b = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        all_preds.append(logits.argmax(dim=-1).detach().cpu().numpy())
        all_probs.append(probs_b)

    avg_loss = total_loss / max(1, n_total)
    return avg_loss, evaluate_predictions(y_ep, np.concatenate(all_preds), np.concatenate(all_probs))


@torch.no_grad()
def evaluate_patch_fields(
    model: nn.Module,
    dataset: MultiEra5BandPatchDataset,
    eval_fields: List[str],
    criterion: nn.Module,
    batch_size: int = 512,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    '''Evaluates `TimeAwarePatchCNNGRU` on `eval_fields`, returning loss, true, pred, prob_infested, metrics.'''
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds, all_probs, all_targets = [], [], []

    for f_name in eval_fields:
        n_px = dataset.field_store[f_name]["n_pixels"]
        for start_i in range(0, n_px, batch_size):
            end_i = min(start_i + batch_size, n_px)
            idx_slice = np.arange(start_i, end_i, dtype=np.int64)
            p_b_np, tau_b_np, dt_b_np, y_b_np = dataset.extract_field_patches(
                f_name, idx_slice, apply_norm=True
            )
            p_b = torch.from_numpy(p_b_np).to(DEVICE)
            tau_b = torch.from_numpy(tau_b_np).to(DEVICE)
            dt_b = torch.from_numpy(dt_b_np).to(DEVICE)
            y_b = torch.from_numpy(y_b_np).to(DEVICE)

            logits = model(p_b, tau_b, dt_b)
            loss = criterion(logits, y_b)
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

            bs = len(y_b_np)
            total_loss += loss.item() * bs
            total_samples += bs
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_probs.append(probs)
            all_targets.append(y_b_np)

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    return avg_loss, y_true, y_pred, y_prob, evaluate_predictions(y_true, y_pred, y_prob)


# ============================================================================
# Execute Spatial LOFO CV Strictly on TRAIN_FIELDS (Tier 3 5-Band 7x7 Patches)
# ============================================================================
LOFO_FIELD_CANDIDATES: List[str] = list(TRAIN_FIELDS)
LOFO_EPOCHS: int = 20
LOFO_BATCH_SIZE: int = 256
MAX_PX_PER_FIELD_EPOCH: int = 500
TEMPORAL_THIN_PROB: float = 0.35
RANK_LOSS_WEIGHT: float = 0.50

lofo_fold_records: List[Dict[str, object]] = []
lofo_epoch_curves: List[Dict[str, float]] = []
oof_y_true_list: List[np.ndarray] = []
oof_y_pred_list: List[np.ndarray] = []
oof_y_prob_list: List[np.ndarray] = []
oof_preds_by_epoch: Dict[int, List[np.ndarray]] = {ep: [] for ep in range(1, LOFO_EPOCHS + 1)}
trained_fold_models: List[Tuple[nn.Module, np.ndarray, np.ndarray]] = []

print("=" * 108)
print(
    f"RUNNING {len(LOFO_FIELD_CANDIDATES)}-FOLD SPATIAL LOFO CV ON TRAIN_FIELDS "
    f"(TIER 3 5-BAND 7x7 PATCH CNN-GRU, 2-CLASS, NORM='{NORM_MODE}'): "
    f"{len(LOFO_FIELD_CANDIDATES)} FOLDS x {LOFO_EPOCHS} EPOCHS | rank_w={RANK_LOSS_WEIGHT}"
)
print("=" * 108)

for fold_idx, held_out_field in enumerate(LOFO_FIELD_CANDIDATES, start=1):
    fold_train_fields = [f for f in LOFO_FIELD_CANDIDATES if f != held_out_field]
    held_out_meta = master_dataset.field_store[held_out_field]
    held_out_era = held_out_meta["era"]

    # 1. Zero-Leakage Fold Normalization Stats (strictly from the fold-training fields)
    fold_mean, fold_std = master_dataset.compute_training_stats(fold_train_fields)
    master_dataset.set_normalization(fold_mean, fold_std)

    # 2. Fold-Level Smoothed Inverse Class Weights
    rng_w = np.random.default_rng(RANDOM_SEED + fold_idx)
    y_train_bal = np.concatenate([
        master_dataset.field_store[f]["y"][
            rng_w.choice(
                master_dataset.field_store[f]["n_pixels"],
                size=min(master_dataset.field_store[f]["n_pixels"], MAX_PX_PER_FIELD_EPOCH),
                replace=False,
            )
        ]
        for f in fold_train_fields
    ])
    fold_weights = compute_fold_class_weights(y_train_bal, num_classes=2, power=0.50)
    criterion = nn.CrossEntropyLoss(weight=fold_weights, label_smoothing=0.05)

    # 3. Initialize Fresh 7x7 Tier 3 5-Band Patch 2D CNN-GRU Model
    torch.manual_seed(RANDOM_SEED + fold_idx)
    rng = np.random.default_rng(RANDOM_SEED + fold_idx)
    model = TimeAwarePatchCNNGRU(
        in_spatial_channels=IN_SPATIAL_CHANNELS,
        conv_channels=32,
        encoder_dim=48,
        hidden_dim=48,
        num_classes=2,
        dropout=0.35,
        input_noise_std=0.05,
        spatial_aug=True,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=LOFO_EPOCHS, eta_min=5e-5)

    for ep in range(1, LOFO_EPOCHS + 1):
        tr_loss, tr_metrics = train_one_epoch_patch_mixed(
            model,
            master_dataset,
            fold_train_fields,
            criterion,
            optimizer,
            batch_size=LOFO_BATCH_SIZE,
            max_px_per_field=MAX_PX_PER_FIELD_EPOCH,
            temporal_thin_prob=TEMPORAL_THIN_PROB,
            rank_loss_weight=RANK_LOSS_WEIGHT,
            rng=rng,
        )
        val_loss, y_val_true, y_val_pred, y_val_prob, val_metrics = evaluate_patch_fields(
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
            "val_roc_auc": val_metrics["roc_auc"],
            "train_acc": tr_metrics["accuracy"] * 100.0,
            "val_acc": val_metrics["accuracy"] * 100.0,
        })

    oof_y_true_list.append(y_val_true)
    oof_y_pred_list.append(y_val_pred)
    oof_y_prob_list.append(y_val_prob)
    trained_fold_models.append((model.cpu(), fold_mean, fold_std))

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
        "Within_Field_AUC": val_metrics["roc_auc"],
    })

    auc_str = f"{val_metrics['roc_auc']:.3f}" if np.isfinite(val_metrics["roc_auc"]) else " N/A "
    print(
        f"[Fold {fold_idx:02d}/{len(LOFO_FIELD_CANDIDATES):02d}] {held_out_field:<28s} "
        f"({held_out_era:<10s}, T={held_out_meta['seq_len']:2d}, n={len(y_val_true):4d}) | "
        f"Loss: {val_loss:.3f} | Acc: {val_metrics['accuracy']*100:5.2f}% | "
        f"PresF1: {val_metrics['present_macro_f1']*100:5.2f}% | WtF1: {val_metrics['weighted_f1']*100:5.2f}% | "
        f"WF-AUC: {auc_str}"
    )

df_lofo_folds = pd.DataFrame(lofo_fold_records)
df_lofo_curves = pd.DataFrame(lofo_epoch_curves)
oof_y_true = np.concatenate(oof_y_true_list)
oof_y_pred = np.concatenate(oof_y_pred_list)
oof_y_prob = np.concatenate(oof_y_prob_list)
global_oof_metrics = evaluate_predictions(oof_y_true, oof_y_pred, oof_y_prob)

mean_wf_auc = float(df_lofo_folds["Within_Field_AUC"].dropna().mean())
print("\n" + "=" * 95)
print(
    f"{len(LOFO_FIELD_CANDIDATES)}-FIELD OOF SUMMARY (TIER 3 5-BAND) | "
    f"Pooled Acc: {global_oof_metrics['accuracy']*100:.2f}% | "
    f"Pooled Macro F1: {global_oof_metrics['macro_f1']*100:.2f}% | "
    f"Pooled ROC-AUC: {global_oof_metrics['roc_auc']:.4f} | "
    f"Mean Within-Field ROC-AUC (Mixed Fields): {mean_wf_auc:.4f}"
)
print("=" * 95)"""
    ))

    # =========================================================================
    # CELL 16: Step 5 Visualization 1 — Learning Curves + Within-Field ROC-AUC
    # =========================================================================
    cells.append(new_code_cell(
r"""pooled_epoch_rows = []
for ep in range(1, LOFO_EPOCHS + 1):
    ep_df = df_lofo_curves[df_lofo_curves["epoch"] == ep]
    y_pred_ep = np.concatenate(oof_preds_by_epoch[ep])
    pooled_m = evaluate_predictions(oof_y_true, y_pred_ep)

    px_weights = ep_df["n_pixels"].to_numpy(dtype=np.float64)
    val_loss_px_weighted = float(np.average(ep_df["val_loss"].to_numpy(), weights=px_weights))
    wf_auc_mean = float(ep_df["val_roc_auc"].dropna().mean())

    pooled_epoch_rows.append({
        "epoch": ep,
        "tr_loss_mean": float(ep_df["train_loss"].mean()),
        "tr_loss_se": float(ep_df["train_loss"].std() / np.sqrt(len(ep_df))),
        "val_loss_pooled": val_loss_px_weighted,
        "val_loss_se": float(ep_df["val_loss"].std() / np.sqrt(len(ep_df))),
        "tr_f1_mean": float(ep_df["train_macro_f1"].mean()),
        "tr_f1_se": float(ep_df["train_macro_f1"].std() / np.sqrt(len(ep_df))),
        "val_oof_macro_f1": pooled_m["macro_f1"] * 100.0,
        "val_field_weighted_f1": float(ep_df["val_weighted_f1"].mean()),
        "val_within_field_auc": wf_auc_mean * 100.0,
    })

agg_curves = pd.DataFrame(pooled_epoch_rows)
epochs_arr = agg_curves["epoch"].to_numpy()
n_folds = len(LOFO_FIELD_CANDIDATES)

fig, (ax_l, ax_f1) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)

# Left Panel: Loss Trajectory
ax_l.plot(
    epochs_arr, agg_curves["tr_loss_mean"],
    color="#1f77b4", linewidth=2.4, label="Training CE Loss (Mean across Folds)"
)
ax_l.fill_between(
    epochs_arr,
    agg_curves["tr_loss_mean"] - agg_curves["tr_loss_se"],
    agg_curves["tr_loss_mean"] + agg_curves["tr_loss_se"],
    color="#1f77b4", alpha=0.20,
)
ax_l.plot(
    epochs_arr, agg_curves["val_loss_pooled"],
    color="#ff7f0e", linewidth=2.4, linestyle="--", label="Held-Out Val CE Loss (Pixel-Weighted)"
)
ax_l.fill_between(
    epochs_arr,
    agg_curves["val_loss_pooled"] - agg_curves["val_loss_se"],
    agg_curves["val_loss_pooled"] + agg_curves["val_loss_se"],
    color="#ff7f0e", alpha=0.18,
)
ax_l.set_title(f"{n_folds}-Fold Spatial LOFO Loss Trajectory (Tier 3 5-Band 7x7 Patch CNN-GRU)", weight="bold")
ax_l.set_xlabel("Training Epoch")
ax_l.set_ylabel("Weighted Cross-Entropy Loss")
ax_l.grid(True, linestyle="--", alpha=0.5)
ax_l.legend(loc="upper right")

rs_tr, p_tr = stats.spearmanr(epochs_arr, agg_curves["tr_loss_mean"])
rs_val, p_val = stats.spearmanr(epochs_arr, agg_curves["val_loss_pooled"])
ax_l.text(
    0.04, 0.08,
    f"LOFO Folds: k = {n_folds} training fields | n = {len(oof_y_true):,} px\n"
    f"Train Loss: {agg_curves['tr_loss_mean'].iloc[0]:.3f} -> {agg_curves['tr_loss_mean'].iloc[-1]:.3f} "
    f"($r_s$ = {rs_tr:.3f}, p = {p_tr:.2e})\n"
    f"Val Loss  : {agg_curves['val_loss_pooled'].iloc[0]:.3f} -> {agg_curves['val_loss_pooled'].iloc[-1]:.3f} "
    f"($r_s$ = {rs_val:.3f}, p = {p_val:.2e})",
    transform=ax_l.transAxes, fontsize=9.0,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="gray"),
)

# Right Panel: Macro F1 + Honest Within-Field ROC-AUC
ax_f1.plot(
    epochs_arr, agg_curves["tr_f1_mean"],
    color="#2ca02c", linewidth=2.4, label="Training Macro F1 (%)"
)
ax_f1.plot(
    epochs_arr, agg_curves["val_oof_macro_f1"],
    color="#d62728", linewidth=2.4, linestyle="--", label="Held-Out Pooled OOF Macro F1 (%)"
)
ax_f1.plot(
    epochs_arr, agg_curves["val_within_field_auc"],
    color="#9467bd", linewidth=2.4, linestyle="-.", label="Mean Within-Field ROC-AUC (%) [Mixed Fields]"
)
ax_f1.axhline(50.0, color="gray", linestyle=":", linewidth=1.2, alpha=0.7, label="Random Within-Field Baseline (50%)")
ax_f1.set_title(f"{n_folds}-Fold Spatial LOFO Generalization & Within-Field Discrimination", weight="bold")
ax_f1.set_xlabel("Training Epoch")
ax_f1.set_ylabel("Score (%)")
ax_f1.grid(True, linestyle="--", alpha=0.5)
ax_f1.legend(loc="lower right", fontsize=8.8)

ax_f1.text(
    0.04, 0.08,
    f"Pooled OOF Accuracy       : {global_oof_metrics['accuracy']*100:.2f}%\n"
    f"Pooled OOF Macro F1       : {global_oof_metrics['macro_f1']*100:.2f}%\n"
    f"Mean Within-Field ROC-AUC : {agg_curves['val_within_field_auc'].iloc[-1]:.2f}% "
    f"(Peak: {agg_curves['val_within_field_auc'].max():.2f}%)",
    transform=ax_f1.transAxes, fontsize=9.0,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="gray"),
)

plt.suptitle(
    f"Step 5 Verification: Tier 3 5-Band 7x7 Patch 2D CNN-GRU Learning Curves (NORM_MODE='{NORM_MODE}', rank_w={RANK_LOSS_WEIGHT})",
    weight="bold", y=1.01
)
plt.tight_layout()

curves_fig_path = VIZ_DIR / "multi_era_patch_5band_cnngru_training_curves.png"
fig.savefig(curves_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved 300 DPI Learning Curves Figure -> {curves_fig_path}")"""
    ))

    # =========================================================================
    # CELL 17: Ensemble Evaluation on the 7 Locked Unseen TEST_FIELDS
    # =========================================================================
    cells.append(new_code_cell(
r"""# Evaluate the CV ensemble on the 7 completely unseen locked TEST_FIELDS
test_y_true_list: List[np.ndarray] = []
test_y_pred_list: List[np.ndarray] = []
test_y_prob_list: List[np.ndarray] = []
test_field_records: List[Dict[str, object]] = []

EVAL_BATCH_SIZE = 512

print("=" * 104)
print(
    f"EVALUATING {len(trained_fold_models)}-MODEL TIER 3 (5-BAND) PATCH CNN-GRU ENSEMBLE "
    f"ON {len(TEST_FIELDS)} LOCKED UNSEEN TEST FIELDS"
)
print("=" * 104)

for t_field in TEST_FIELDS:
    meta = master_dataset.field_store[t_field]
    n_px = meta["n_pixels"]
    y_arr = meta["y"]

    accumulated_probs = np.zeros((n_px, 2), dtype=np.float64)

    for cv_model, f_mean, f_std in trained_fold_models:
        cv_model = cv_model.to(DEVICE)
        cv_model.eval()
        master_dataset.set_normalization(f_mean, f_std)

        field_probs = []
        with torch.no_grad():
            for start_i in range(0, n_px, EVAL_BATCH_SIZE):
                end_i = min(start_i + EVAL_BATCH_SIZE, n_px)
                idx_slice = np.arange(start_i, end_i, dtype=np.int64)
                p_b_np, tau_b_np, dt_b_np, _ = master_dataset.extract_field_patches(
                    t_field, idx_slice, apply_norm=True
                )
                logits = cv_model(
                    torch.from_numpy(p_b_np).to(DEVICE),
                    torch.from_numpy(tau_b_np).to(DEVICE),
                    torch.from_numpy(dt_b_np).to(DEVICE),
                )
                field_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())

        accumulated_probs += np.concatenate(field_probs, axis=0)
        cv_model.cpu()

    avg_probs = accumulated_probs / len(trained_fold_models)
    prob_infested = avg_probs[:, 1].astype(np.float32)
    ensemble_preds = np.argmax(avg_probs, axis=-1).astype(np.int64)

    fm = evaluate_predictions(y_arr, ensemble_preds, prob_infested)
    test_y_true_list.append(y_arr)
    test_y_pred_list.append(ensemble_preds)
    test_y_prob_list.append(prob_infested)

    test_field_records.append({
        "Era": meta["era"],
        "Test_Field": t_field,
        "Seq_Len_T": meta["seq_len"],
        "Labeled_Px": n_px,
        "Healthy_Px": int((y_arr == 0).sum()),
        "Infested_Px": int((y_arr == 1).sum()),
        "Accuracy_%": round(fm["accuracy"] * 100.0, 2),
        "Present_Macro_F1_%": round(fm["present_macro_f1"] * 100.0, 2),
        "Weighted_F1_%": round(fm["weighted_f1"] * 100.0, 2),
        "Within_Field_AUC": round(fm["roc_auc"], 4) if np.isfinite(fm["roc_auc"]) else np.nan,
    })

    auc_s = f"{fm['roc_auc']:.4f}" if np.isfinite(fm["roc_auc"]) else "  N/A "
    print(
        f"  [TEST] {t_field:<28s} ({meta['era']:<10s}, n={n_px:4d}) | "
        f"Acc: {fm['accuracy']*100:5.2f}% | PresF1: {fm['present_macro_f1']*100:5.2f}% | "
        f"WtF1: {fm['weighted_f1']*100:5.2f}% | WF-AUC: {auc_s}"
    )

test_y_true_flat = np.concatenate(test_y_true_list)
test_y_pred_flat = np.concatenate(test_y_pred_list)
test_y_prob_flat = np.concatenate(test_y_prob_list)
df_test_fields = pd.DataFrame(test_field_records)
global_test_metrics = evaluate_predictions(test_y_true_flat, test_y_pred_flat, test_y_prob_flat)

print("\n=== LOCKED TEST SET PER-FIELD SUMMARY (7 UNSEEN FIELDS — TIER 3 5-BAND) ===")
display(df_test_fields)
print(
    f"POOLED LOCKED TEST SET (n={len(test_y_true_flat):,} px) -> "
    f"Acc: {global_test_metrics['accuracy']*100:.2f}% | "
    f"Macro F1: {global_test_metrics['macro_f1']*100:.2f}% | "
    f"Pooled ROC-AUC: {global_test_metrics['roc_auc']:.4f} | "
    f"Mean Within-Field ROC-AUC: {df_test_fields['Within_Field_AUC'].dropna().mean():.4f}"
)
print("\n=== LOCKED TEST SET CLASSIFICATION REPORT (TIER 3 5-BAND) ===")
print(
    classification_report(
        test_y_true_flat,
        test_y_pred_flat,
        target_names=["0_Healthy", "1_Infested"],
        digits=4,
        zero_division=0,
    )
)"""
    ))

    # =========================================================================
    # CELL 18: Confusion Matrix & Classification Report (OOF)
    # =========================================================================
    cells.append(new_code_cell(
r"""class_names = ["0: Healthy\n(Aleket = 0)", "1: Infested\n(Aleket > 0)"]
cm_counts = confusion_matrix(oof_y_true, oof_y_pred, labels=[0, 1])
cm_norm = cm_counts.astype(np.float64) / np.maximum(cm_counts.sum(axis=1, keepdims=True), 1) * 100.0

fig, (ax_cnt, ax_pct) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=300)

sns.heatmap(
    cm_counts, annot=True, fmt="d", cmap="viridis",
    xticklabels=class_names, yticklabels=class_names,
    cbar_kws={"label": "Out-of-Fold Labeled Pixel Count"}, ax=ax_cnt, annot_kws={"size": 11, "weight": "bold"}
)
ax_cnt.set_title(f"{len(LOFO_FIELD_CANDIDATES)}-Field OOF Confusion Matrix (Pixel Counts)", weight="bold")
ax_cnt.set_xlabel("Predicted Infestation Class")
ax_cnt.set_ylabel("Ground-Truth Infestation Class")

annot_pct = np.empty_like(cm_norm, dtype=object)
for r in range(2):
    for c in range(2):
        annot_pct[r, c] = f"{cm_norm[r, c]:.1f}%\n(n={cm_counts[r, c]:,})"

sns.heatmap(
    cm_norm, annot=annot_pct, fmt="", cmap="plasma", vmin=0, vmax=100,
    xticklabels=class_names, yticklabels=class_names,
    cbar_kws={"label": "Row-Normalized Recall (%)"}, ax=ax_pct, annot_kws={"size": 10, "weight": "bold"}
)
ax_pct.set_title(f"{len(LOFO_FIELD_CANDIDATES)}-Field OOF Row-Normalized Recall (%)", weight="bold")
ax_pct.set_xlabel("Predicted Infestation Class")
ax_pct.set_ylabel("Ground-Truth Infestation Class")

rs_oof, p_oof = stats.spearmanr(oof_y_true, oof_y_pred)
fig.text(
    0.5, -0.04,
    f"{len(LOFO_FIELD_CANDIDATES)}-Field OOF Statistics (n = {len(oof_y_true):,} labeled px | Tier 3 5-Band 7x7 Patch CNN-GRU): "
    f"Accuracy = {global_oof_metrics['accuracy']*100:.2f}% | "
    f"Macro F1 = {global_oof_metrics['macro_f1']*100:.2f}% | "
    f"Pooled AUC = {global_oof_metrics['roc_auc']:.3f} | "
    f"Mean WF-AUC = {df_lofo_folds['Within_Field_AUC'].dropna().mean():.3f} | "
    f"Spearman $r_s$ = {rs_oof:.3f} (p = {p_oof:.2e})",
    ha="center", va="top", fontsize=10.0, weight="semibold",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="gray")
)

plt.suptitle(
    "Multi-Era TimeAwarePatchCNNGRU (Tier 3 5-Band 7x7 Patches, 2-Class): Out-of-Fold Spatial LOFO Confusion Matrix",
    weight="bold", y=1.02
)
plt.tight_layout()

cm_fig_path = VIZ_DIR / "multi_era_patch_5band_cnngru_confusion_matrix.png"
fig.savefig(cm_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved 300 DPI Confusion Matrix Figure -> {cm_fig_path}\n")

print(f"=== DETAILED {len(LOFO_FIELD_CANDIDATES)}-FIELD OUT-OF-FOLD CLASSIFICATION REPORT (TIER 3 5-BAND 7x7 PATCH CNN-GRU) ===")
print(
    classification_report(
        oof_y_true,
        oof_y_pred,
        target_names=["0_Healthy", "1_Infested"],
        digits=4,
        zero_division=0,
    )
)"""
    ))

    # =========================================================================
    # CELL 19: Step 6 Markdown — Geospatial 3-Panel Field-Shape Maps
    # =========================================================================
    cells.append(new_markdown_cell(
r"""---
## Step 6: Geospatially Accurate Field-Shape Spatial Prediction Verification (UTM Zone 36N — Tier 3 5-Band)

`visualize_random_field_predictions` reconstructs each field's **true metric spatial geometry** in **UTM Zone 36N (`EPSG:32636`)** with **3 panels per field**:
1. **Ground Truth**: Soft Green = Healthy (`0`), Dark Red = Infested (`1`), Neutral Light Gray = Unlabeled field pixel (excluded from prediction).
2. **Predicted Infestation Probability $P(\text{Infested}) \in [0, 1]$**: Continuous risk heatmap strictly over the evaluated labeled $3 \times 3$ windows, letting you visually confirm whether true infested foci light up even when overall field prevalence is low.
3. **Binary Prediction**: Hard thresholded classification (`0` vs `1`) annotated with Accuracy, Weighted F1, and **Within-Field ROC-AUC**."""
    ))

    # =========================================================================
    # CELL 20: Step 6 Code — True Field-Shape 3-Panel Spatial Visualization
    # =========================================================================
    cells.append(new_code_cell(
r"""def visualize_random_field_predictions(
    dataset: MultiEra5BandPatchDataset,
    oof_true: np.ndarray,
    oof_pred: np.ndarray,
    oof_prob: Optional[np.ndarray] = None,
    num_fields: int = 3,
    field_names: Optional[List[str]] = None,
    source_fields: Optional[List[str]] = None,
    save_name: str = "multi_era_patch_5band_cnngru_spatial_predictions.png",
    seed: Optional[int] = None,
) -> None:
    '''
    Plots true metric UTM Zone 36N (EPSG:32636) spatial maps of Ground Truth,
    Continuous Predicted Infestation Probability (if `oof_prob` is provided),
    and Binary Prediction on each field's exact irregular polygon footprint.

    Visual Encoding:
        Outside field polygon : Transparent / white
        Unlabeled field pixel : Light gray (#d9dde2) — excluded from prediction
        Class 0 (Healthy)     : Soft green (#4daf4a) — evaluated labeled window
        Class 1 (Infested)    : Dark red   (#c0392b) — evaluated labeled window
    '''
    rng = np.random.default_rng(seed)

    # Determine exact ordered list of fields represented by the flat prediction arrays
    if source_fields is not None:
        represented_fields = [f for f in source_fields if f in dataset.field_store]
    elif field_names is not None and sum(dataset.field_store[f]["n_pixels"] for f in field_names if f in dataset.field_store) == len(oof_true):
        represented_fields = [f for f in field_names if f in dataset.field_store]
    elif sum(dataset.field_store[f]["n_pixels"] for f in dataset.active_fields) == len(oof_true):
        represented_fields = list(dataset.active_fields)
    else:
        candidates = []
        if "TRAIN_FIELDS" in globals():
            candidates.append(globals()["TRAIN_FIELDS"])
        if "TEST_FIELDS" in globals():
            candidates.append(globals()["TEST_FIELDS"])
        represented_fields = next(
            (c for c in candidates if sum(dataset.field_store[f]["n_pixels"] for f in c) == len(oof_true)),
            list(dataset.active_fields),
        )

    flat_idx = 0
    field_results: Dict[str, Dict[str, object]] = {}
    for f_name in represented_fields:
        meta = dataset.field_store[f_name]
        n_px = meta["n_pixels"]
        if flat_idx + n_px > len(oof_true):
            break
        field_results[f_name] = {
            "meta": meta,
            "y_true": oof_true[flat_idx : flat_idx + n_px],
            "y_pred": oof_pred[flat_idx : flat_idx + n_px],
            "y_prob": oof_prob[flat_idx : flat_idx + n_px] if oof_prob is not None else None,
        }
        flat_idx += n_px

    if field_names is not None:
        selected_fields = [f for f in field_names if f in field_results]
        if not selected_fields:
            raise ValueError(f"Requested fields {field_names} not found in mapped predictions.")
    else:
        avail = list(field_results.keys())
        selected_fields = rng.choice(avail, size=min(num_fields, len(avail)), replace=False).tolist()

    show_prob = oof_prob is not None
    n_cols = 3 if show_prob else 2
    n_rows = len(selected_fields)

    # Discrete binary colormap: -1 = Unlabeled gray, 0 = Green, 1 = Dark Red
    bin_cmap = mcolors.ListedColormap(["#d9dde2", "#4daf4a", "#c0392b"])
    bin_norm = mcolors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5], bin_cmap.N)
    bin_cmap.set_bad(color="white", alpha=0.0)

    # Continuous probability colormap for labeled pixels (overlaid on gray footprint)
    prob_cmap = plt.get_cmap("RdYlGn_r").copy()
    prob_cmap.set_bad(color="white", alpha=0.0)
    bg_cmap = mcolors.ListedColormap(["#d9dde2"])
    bg_cmap.set_bad(color="white", alpha=0.0)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5.2 * n_cols, 4.7 * n_rows),
        dpi=300,
        gridspec_kw={"wspace": 0.28, "hspace": 0.40},
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    last_prob_im = None
    for idx, f_name in enumerate(selected_fields):
        res = field_results[f_name]
        meta = res["meta"]
        y_true = res["y_true"]
        y_pred = res["y_pred"]
        y_prob = res["y_prob"]

        grid_h, grid_w = meta["grid_shape"]
        res_m = float(meta["pixel_res_m"])
        all_rows, all_cols = meta["all_rows"], meta["all_cols"]
        lbl_rows, lbl_cols = meta["labeled_rows"], meta["labeled_cols"]
        n_tot = int(meta["n_total_field_pixels"])
        n_lbl = int(meta["n_pixels"])
        lbl_pct = 100.0 * n_lbl / max(1, n_tot)
        extent = [0.0, grid_w * res_m, 0.0, grid_h * res_m]

        grid_true = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
        grid_pred = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
        grid_true[all_rows, all_cols] = -1.0
        grid_pred[all_rows, all_cols] = -1.0
        grid_true[lbl_rows, lbl_cols] = y_true.astype(np.float32)
        grid_pred[lbl_rows, lbl_cols] = y_pred.astype(np.float32)

        f_metrics = evaluate_predictions(y_true, y_pred, y_prob)
        auc_txt = f" | AUC={f_metrics['roc_auc']:.2f}" if np.isfinite(f_metrics["roc_auc"]) else ""

        # Col 0: Ground Truth
        ax_true = axes[idx, 0]
        ax_true.imshow(
            grid_true, cmap=bin_cmap, norm=bin_norm,
            origin="upper", interpolation="nearest", extent=extent, aspect="equal"
        )
        ax_true.set_title(
            f"{f_name} ({meta['era']}, {res_m:.0f}m)\n"
            f"Ground Truth | Labeled: {n_lbl:,}/{n_tot:,} ({lbl_pct:.1f}%)",
            fontsize=9.5, weight="bold", pad=6
        )
        ax_true.set_xlabel("East-West (m, UTM 36N)", fontsize=9)
        ax_true.set_ylabel("North-South (m, UTM 36N)", fontsize=9)
        ax_true.grid(True, linestyle=":", alpha=0.35)

        if show_prob:
            # Col 1: Continuous P(Infested) Heatmap over Unlabeled Gray Footprint
            ax_prob = axes[idx, 1]
            grid_bg = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
            grid_bg[all_rows, all_cols] = 0.0
            grid_p = np.full((grid_h, grid_w), np.nan, dtype=np.float32)
            grid_p[lbl_rows, lbl_cols] = y_prob.astype(np.float32)

            ax_prob.imshow(
                grid_bg, cmap=bg_cmap, vmin=0, vmax=1,
                origin="upper", interpolation="nearest", extent=extent, aspect="equal"
            )
            last_prob_im = ax_prob.imshow(
                grid_p, cmap=prob_cmap, vmin=0.0, vmax=1.0,
                origin="upper", interpolation="nearest", extent=extent, aspect="equal"
            )
            ax_prob.set_title(
                f"{f_name} ({meta['era']}, {res_m:.0f}m)\n"
                f"Infestation Risk P(y=1){auc_txt}",
                fontsize=9.5, weight="bold", pad=6
            )
            ax_prob.set_xlabel("East-West (m, UTM 36N)", fontsize=9)
            ax_prob.set_ylabel("North-South (m, UTM 36N)", fontsize=9)
            ax_prob.grid(True, linestyle=":", alpha=0.35)

        # Last Col: Binary Prediction
        ax_pred = axes[idx, -1]
        ax_pred.imshow(
            grid_pred, cmap=bin_cmap, norm=bin_norm,
            origin="upper", interpolation="nearest", extent=extent, aspect="equal"
        )
        ax_pred.set_title(
            f"{f_name} ({meta['era']}, {res_m:.0f}m)\n"
            f"Binary Pred | Acc={f_metrics['accuracy']*100:.1f}% | WtF1={f_metrics['weighted_f1']*100:.1f}%{auc_txt}",
            fontsize=9.5, weight="bold", pad=6
        )
        ax_pred.set_xlabel("East-West (m, UTM 36N)", fontsize=9)
        ax_pred.set_ylabel("North-South (m, UTM 36N)", fontsize=9)
        ax_pred.grid(True, linestyle=":", alpha=0.35)

    legend_handles = [
        Patch(facecolor="#d9dde2", edgecolor="#666666", label="Unlabeled Field Pixel (Context Only, Not Predicted)"),
        Patch(facecolor="#4daf4a", edgecolor="#333333", label="Class 0: Healthy (Aleket = 0)"),
        Patch(facecolor="#c0392b", edgecolor="#333333", label="Class 1: Infested (Aleket > 0)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=3, frameon=True,
        bbox_to_anchor=(0.5, 0.995), fontsize=9.5
    )

    if show_prob and last_prob_im is not None:
        cbar_ax = fig.add_axes([0.93, 0.15, 0.016, 0.70])
        cbar = fig.colorbar(last_prob_im, cax=cbar_ax)
        cbar.set_label("Predicted Infestation Probability P(Aleket > 0)", fontsize=10)

    fig.suptitle(
        "Spatial Verification on True Field Footprints (UTM 36N): Tier 3 5-Band 7x7 Patch 2D CNN-GRU",
        weight="bold", y=1.015, fontsize=13
    )
    plt.tight_layout(rect=[0, 0, 0.91 if show_prob else 1.0, 0.96])

    spatial_fig_path = VIZ_DIR / save_name
    fig.savefig(spatial_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved 300 DPI Spatial Prediction Map -> {spatial_fig_path}")


# Sample Out-of-Fold predictions across the Training Fields
visualize_random_field_predictions(
    dataset=master_dataset,
    oof_true=oof_y_true,
    oof_pred=oof_y_pred,
    oof_prob=oof_y_prob,
    num_fields=4,
    source_fields=TRAIN_FIELDS,
    save_name="multi_era_patch_5band_cnngru_oof_spatial_predictions.png",
)"""
    ))

    # =========================================================================
    # CELL 21: Final Locked Test-Set Spatial Predictions (All 7 TEST_FIELDS)
    # =========================================================================
    cells.append(new_code_cell(
r"""# Visual Verification on ALL 7 Completely Unseen Locked TEST_FIELDS (CV Ensemble)
visualize_random_field_predictions(
    dataset=master_dataset,
    oof_true=test_y_true_flat,
    oof_pred=test_y_pred_flat,
    oof_prob=test_y_prob_flat,
    field_names=TEST_FIELDS,
    source_fields=TEST_FIELDS,
    save_name="multi_era_patch_5band_cnngru_TEST_SET_spatial_predictions.png",
)"""
    ))

    # =========================================================================
    # CELL 22: Final Artifact Export to Google Drive (Code)
    # =========================================================================
    cells.append(new_code_cell(
r"""# Save LOFO fold metrics, epoch curves, and locked test-set metrics to CSV in VIZ_DIR
df_lofo_folds.to_csv(VIZ_DIR / "multi_era_patch_5band_cnngru_lofo_fold_metrics.csv", index=False)
agg_curves.to_csv(VIZ_DIR / "multi_era_patch_5band_cnngru_lofo_epoch_curves.csv", index=False)
df_test_fields.to_csv(VIZ_DIR / "multi_era_patch_5band_cnngru_test_field_metrics.csv", index=False)

print("Generated Artifacts Saved to:", VIZ_DIR.resolve())
for artifact in sorted(VIZ_DIR.glob("multi_era_patch_5band_cnngru_*")):
    print(f" - {artifact.name} ({artifact.stat().st_size / 1024:.1f} KB)")"""
    ))

    nb["cells"] = cells
    return nb


if __name__ == "__main__":
    notebook = create_colab_patches_5band_notebook()
    output_path = Path("deep_learning_notebooks") / "colab_deep_patches_5band.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(notebook, f)
    print(f"Successfully generated Google Colab Tier 3 5-Band 7x7 Patch CNN-GRU notebook: {output_path.resolve()}")
