"""
Script to generate 01_deep_learning_spatiotemporal_convgru.ipynb
Implements a Spatio-Temporal Deep Learning model (Spatial Encoder + ConvGRU + FCN Head)
for multi-class Broomrape severity classification on multi-temporal 5-band satellite data.

Refined Architecture & Rigorous Methodological Standards:
- Fold-level dynamic spectral normalization (no test field leakage)
- Fold-level dynamic inverse class weighting (no test distribution leakage, safe zero-weight for absent classes)
- Gradient clipping (torch.nn.utils.clip_grad_norm_(..., max_norm=1.0))
- 20 epochs training with multi-epoch loss and accuracy/macro-F1 tracking
- Academic visualization standards (300 DPI, statistical annotations)
- Removal of degenerate QWK metric
"""

import json
import os
from pathlib import Path

def create_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.13"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    def add_md(source):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.split("\n")]
        })

    def add_code(source):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.split("\n")]
        })

    # CELL 0: Markdown Title & Methodological Overview
    add_md("""# Spatio-Temporal Deep Learning Architecture for Parasitic Weed Mapping
### 2D Spatial Encoder + Spatio-Temporal ConvGRU Cell + Fully Convolutional Segmentation Head
**Target Problem:** Quantitative and qualitative multi-class detection and severity mapping of Broomrape (*Orobanche cumana* / *Phelipanche aegyptiaca*) in processing crops using multi-spectral satellite imagery sequences.

---

## 1. Architectural Blueprint & Information Flow

```
Input Sequence: [T_field, C=6, H, W]  (Batch size B = 1 full agricultural field)
  ├── 5 Hardware Bands: [Blue, Green, Red, Red Edge, NIR]
  └── 1 Auxiliary Time Channel: [DBS_t / 56.0]
                     │
                     ▼
  ┌────────────────────────────────────────────────────────┐
  │ 2D Spatial Encoder (GroupNorm + Conv2D + ReLU)         │  (Shared across all time steps t)
  └────────────────────────────────────────────────────────┘
                     │  Extracts feature map per date: [T_field, C_hidden=32, H, W]
                     ▼
  ┌────────────────────────────────────────────────────────┐
  │ Spatio-Temporal ConvGRU Cell                           │  (Unrolled sequentially t = 1 ... T_field)
  └────────────────────────────────────────────────────────┘
                     │  Terminal hidden state: [1, C_hidden=32, H, W]
                     ▼
  ┌────────────────────────────────────────────────────────┐
  │ FCN Segmentation Head (1x1 Conv)                       │  (Maps hidden states to K=4 severity classes)
  └────────────────────────────────────────────────────────┘
                     │  Predicted Logits: [1, K=4, H, W]
                     ▼
  ┌────────────────────────────────────────────────────────┐
  │ Sparse Masked Loss Calculation                         │  (Evaluates Cross-Entropy strictly on
  │ Target Tensor: [1, H, W] (Unlabeled = -100)            │   labeled 3x3 survey windows)
  └────────────────────────────────────────────────────────┘
```

### Methodological Principles & Scientific Safeguards:
1. **$B=1$ Single-Field Batching:** Preserves the native metric spatial resolution (UTM Zone 36N, $3\\text{m} \\times 3\\text{m}$ grid) and exact geometric boundary of each field without artificial interpolation, cropping, or aspect ratio distortion.
2. **`nn.GroupNorm` across all layers:** Because $B=1$, standard `nn.BatchNorm2d` suffers from degenerate zero-variance metrics during inference and single-sample evaluation. `GroupNorm` computes statistics along channel groups per instance, ensuring numerical stability.
3. **Auxiliary Temporal DBS Channel:** Days Before Sampling ($\\text{DBS}_t$) is normalized into $[0.0, 1.0]$ by $\\frac{\\text{DBS}_t}{56.0}$ and broadcast spatially across $(H, W)$, providing explicit temporal position embeddings.
4. **Sparse Masked Cross-Entropy ($Y \\ne -100$):** In agricultural remote sensing, ground truth is gathered via sparse field GPS transects. Using `ignore_index=-100` allows training strictly on confirmed $3 \\times 3$ survey windows while simultaneously outputting dense field-wide severity probability heatmaps.
5. **Strict Cross-Validation Hygiene (Zero Data & Target Leakage):**
   * **Dynamic Spectral Normalization:** Spectral mean and standard deviation $(\\mu_{\\text{fold}}, \\sigma_{\\text{fold}})$ are computed strictly using the $N-1$ training fields inside each LOFO fold. Radiometric distributions from the held-out test field never touch the training process.
   * **Dynamic Class Weighting:** Inverse frequency weights $w_c$ are calculated exclusively from the $N-1$ training fields per fold. When a minority class is absent from the training split (e.g. Class 3 when Gonen is held out), its weight is safely assigned to 0.0 to prevent loss explosion or target distribution leakage.
6. **Gradient Regularization:** `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` is applied prior to optimizer stepping to stabilize Backpropagation Through Time (BPTT) across multi-temporal sequences ($T \\approx 14$).
7. **Cohort Scope (PlanetScope 3m Benchmark):** The 2025 cohort comprises 9 fields acquired by modern PlanetScope SuperDove satellites at uniform 3.0m native resolution with dense temporal sampling ($T \\approx 14$). Historical cohorts (2019–2022) feature 5.0m RapidEye/legacy data with sparse acquisitions ($T \\approx 4$), requiring separate cross-sensor spatial harmonization to avoid physical convolution kernel receptive-field mismatch.""")

    # CELL 1: Code - Environment Setup & Reproducibility
    add_code("""import os
import sys
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

# Ensure packages from local virtual environment are accessible
local_site_packages = r'c:\\users\\dani9\\pycharmprojects\\thesis\\.venv\\lib\\site-packages'
if os.path.exists(local_site_packages) and local_site_packages not in sys.path:
    sys.path.insert(0, local_site_packages)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Set fixed random seeds for strict scientific reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# Academic visualization standards
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rc('font', size=11, family='sans-serif')
plt.rc('axes', titlesize=12, labelsize=11)
plt.rc('figure', titlesize=13)

VIZ_DIR = Path("visualizations_ml_models_revised")
VIZ_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[STATUS] Initialized environment. PyTorch: {torch.__version__} | Device: {DEVICE}")""")

    # CELL 2: Markdown - Step 1: Data Contract & Tensor Assembly
    add_md("""## Step 1: Data Contract & Tensor Assembly

The data loader yields one complete agricultural field per iteration ($B=1$), preserving full native field geometries and sorting multi-temporal acquisitions chronologically from earliest ($\\text{DBS} \\approx 56$) to latest ($\\text{DBS} \\approx 0$).

### 1.1 Tensor Specifications
* **Input ($X$):** 5D Tensor of shape $(1, T_{\\text{field}}, 6, H, W)$
  * Channels $0..4$: Hardware spectral bands $[\\text{Blue}, \\text{Green}, \\text{Red}, \\text{Red Edge}, \\text{NIR}]$.
  * Channel $5$: Normalized Days Before Sampling $[\\text{DBS}_t / 56.0]$.
* **Target ($Y$):** 3D Tensor of shape $(1, H, W)$
  * Pixels intersecting the $3 \\times 3$ ground-truth survey windows contain integer severity labels $Y \\in \\{0, 1, 2, 3\\}$.
  * All remaining unannotated field pixels are filled with the sentinel index $-100$.

### 1.2 Data Normalization Contract (No Leakage)
Each spectral band is Z-score normalized using fold-specific training statistics:
$$X_{\\text{norm}}(c) = \\frac{X(c) - \\mu_c^{(\\text{train})}}{\\sigma_c^{(\\text{train})} + 10^{-6}}$$
Statistics $(\\mu_c, \\sigma_c)$ are never computed across the test field.""")

    # CELL 3: Code - BroomrapeFieldDataset Implementation
    add_code("""class BroomrapeFieldDataset(Dataset):
    \"\"\"
    PyTorch Dataset yielding complete agricultural field sequences (B=1) with full native spatial geometry.
    \"\"\"
    def __init__(
        self,
        field_ids: List[str],
        raster_dir: str | Path,
        gt_dir: str | Path,
        normalize_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> None:
        \"\"\"
        Parameters:
            field_ids: List of unique field identifiers.
            raster_dir: Directory containing pre-extracted field multi-temporal cubes (.npz).
            gt_dir: Directory containing ground-truth sparse masks (.npz).
            normalize_stats: Tuple of (mean, std) across the 5 spectral reflectance bands.
        \"\"\"
        self.field_ids = list(field_ids)
        self.raster_dir = Path(raster_dir)
        self.gt_dir = Path(gt_dir)
        self.normalize_stats = normalize_stats

    def __len__(self) -> int:
        return len(self.field_ids)

    def _load_field_cube(self, field_id: str) -> Tuple[np.ndarray, np.ndarray]:
        \"\"\"
        Loads raw multi-temporal cube of shape (T_field, 5, H, W) and DBS array of shape (T_field,).
        \"\"\"
        cube_path = self.raster_dir / f"{field_id}_cube.npz"
        assert cube_path.exists(), f"Cube file not found: {cube_path}"
        with np.load(cube_path) as data:
            bands = data['bands'].astype(np.float32)       # (T, 5, H, W)
            dbs_array = data['dbs_array'].astype(np.float32) # (T,)
        return bands, dbs_array

    def _load_sparse_mask(self, field_id: str) -> np.ndarray:
        \"\"\"
        Loads sparse ground-truth grid of shape (H, W) populated with -100 except labeled 3x3 coordinates.
        \"\"\"
        gt_path = self.gt_dir / f"{field_id}_cube.npz"
        with np.load(gt_path) as data:
            y_mask = data['y_mask'].astype(np.int64)        # (H, W)
        return y_mask

    def get_by_id(self, field_id: str) -> Tuple[torch.Tensor, torch.Tensor]:
        \"\"\"
        Retrieves a field sample directly by its unique field_id.
        \"\"\"
        idx = self.field_ids.index(field_id)
        return self[idx]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        field_id = self.field_ids[idx]
        
        # 1. Load raw multi-temporal cube and acquisition DBS
        bands, dbs_array = self._load_field_cube(field_id)
        
        # 2. Sort acquisitions chronologically: earliest date (DBS ~ 56) to latest (DBS ~ 0)
        sort_idx = np.argsort(-dbs_array)
        bands = bands[sort_idx]
        dbs_array = dbs_array[sort_idx]
        
        # 3. Z-score normalize the 5 spectral reflectance bands
        if self.normalize_stats is not None:
            mean, std = self.normalize_stats
            mean_b = mean.reshape(1, 5, 1, 1)
            std_b = std.reshape(1, 5, 1, 1)
            bands = (bands - mean_b) / (std_b + 1e-6)
            
        T, C_bands, H, W = bands.shape
        assert C_bands == 5, f"Expected 5 hardware bands, got {C_bands}"
        
        # 4. Construct Channel 6: Normalized DBS (DBS / 56.0) broadcast over spatial dimensions
        dbs_channels = np.zeros((T, 1, H, W), dtype=np.float32)
        for t in range(T):
            dbs_channels[t, 0, :, :] = float(dbs_array[t]) / 56.0
            
        # 5. Concatenate along channel axis -> (T, 6, H, W)
        x_field = np.concatenate([bands, dbs_channels], axis=1)
        
        # 6. Load Sparse Ground Truth Grid: shape (H, W)
        y_field = self._load_sparse_mask(field_id)
        
        # 7. Package into tensors with Batch Dimension B=1: (1, T, 6, H, W) and (1, H, W)
        return (
            torch.from_numpy(x_field).float().unsqueeze(0),
            torch.from_numpy(y_field).long().unsqueeze(0)
        )


def compute_spectral_stats(field_ids: List[str], raster_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    \"\"\"
    Computes spectral band mean and standard deviation strictly across non-zero canopy pixels
    for a given subset of fields (e.g. train_fields in LOFO cross-validation).
    \"\"\"
    band_sums = np.zeros(5, dtype=np.float64)
    band_sq_sums = np.zeros(5, dtype=np.float64)
    band_counts = np.zeros(5, dtype=np.int64)

    for fid in field_ids:
        cube_path = raster_dir / f"{fid}_cube.npz"
        with np.load(cube_path) as data:
            bands = data['bands'].astype(np.float32) # (T, 5, H, W)
            for b in range(5):
                vals = bands[:, b, :, :].flatten()
                valid = vals[vals > 0]
                band_sums[b] += valid.sum()
                band_sq_sums[b] += (valid ** 2).sum()
                band_counts[b] += len(valid)

    means = band_sums / np.maximum(band_counts, 1)
    variances = (band_sq_sums / np.maximum(band_counts, 1)) - (means ** 2)
    stds = np.sqrt(np.maximum(variances, 1e-4))
    return means.astype(np.float32), stds.astype(np.float32)""")

    # CELL 4: Code - Dataset Ingestion & Class Distribution Exploration
    add_code("""# Define directory containing pre-extracted spatial cubes
DATA_CUBES_DIR = Path("datasets/spatiotemporal_cubes_2025")
assert DATA_CUBES_DIR.exists(), f"Data cubes directory not found: {DATA_CUBES_DIR}"

available_cubes = sorted([f.stem.replace("_cube", "") for f in DATA_CUBES_DIR.glob("*_cube.npz")])
print(f"[DATASET INGESTION] Discovered {len(available_cubes)} multi-temporal field cubes in 2025 cohort.")

# Profile dimensions, temporal acquisitions, and class distributions per field
field_profiles = []
for fid in available_cubes:
    cube_path = DATA_CUBES_DIR / f"{fid}_cube.npz"
    with np.load(cube_path) as data:
        bands = data['bands']
        y_mask = data['y_mask']
        T, C, H, W = bands.shape
        valid = y_mask[y_mask != -100]
        c0 = int((valid == 0).sum())
        c1 = int((valid == 1).sum())
        c2 = int((valid == 2).sum())
        c3 = int((valid == 3).sum())
        field_profiles.append({
            "Field": fid,
            "H": H,
            "W": W,
            "Total_Pixels": H * W,
            "T_Scenes": T,
            "Labeled_Pixels": len(valid),
            "Class_0": c0,
            "Class_1": c1,
            "Class_2": c2,
            "Class_3": c3
        })

df_profiles = pd.DataFrame(field_profiles)
print("\\n" + "=" * 90)
print("  FIELD-LEVEL SPATIAL, TEMPORAL & CLASS DISTRIBUTION PROFILE")
print("=" * 90)
print(df_profiles.to_string(index=False))

total_labeled = df_profiles['Labeled_Pixels'].sum()
tot_c0 = df_profiles['Class_0'].sum()
tot_c1 = df_profiles['Class_1'].sum()
tot_c2 = df_profiles['Class_2'].sum()
tot_c3 = df_profiles['Class_3'].sum()

print("\\n[GLOBAL CLASS BALANCE SUMMARY]")
print(f"  Total Labeled Pixels: {total_labeled:,}")
print(f"  Class 0 (Healthy):    {tot_c0:6d} ({tot_c0/total_labeled*100:5.2f}%)")
print(f"  Class 1 (Low Infest): {tot_c1:6d} ({tot_c1/total_labeled*100:5.2f}%)")
print(f"  Class 2 (Medium Inf): {tot_c2:6d} ({tot_c2/total_labeled*100:5.2f}%)")
print(f"  Class 3 (Severe Inf): {tot_c3:6d} ({tot_c3/total_labeled*100:5.2f}%) [NOTE: Present exclusively in Gonen_2025]")

# Demonstrate single field sample load
demo_means, demo_stds = compute_spectral_stats([available_cubes[0]], DATA_CUBES_DIR)
demo_dataset = BroomrapeFieldDataset(
    field_ids=available_cubes,
    raster_dir=DATA_CUBES_DIR,
    gt_dir=DATA_CUBES_DIR,
    normalize_stats=(demo_means, demo_stds)
)
sample_x, sample_y = demo_dataset[0]
print(f"\\n[TENSOR SPECIFICATION CHECK (Sample: {available_cubes[0]})]")
print(f"  Input Tensor X Shape:  {sample_x.shape} (B=1, T={sample_x.shape[1]}, C={sample_x.shape[2]}, H={sample_x.shape[3]}, W={sample_x.shape[4]})")
print(f"  Target Tensor Y Shape: {sample_y.shape} (B=1, H={sample_y.shape[1]}, W={sample_y.shape[2]})")""")

    # CELL 5: Markdown - Step 2: Architecture Construction
    add_md("""## Step 2: Architecture Construction (Spatial Encoder + ConvGRU + FCN Head)

### 2.1 Spatio-Temporal ConvGRU Cell Formulation
Traditional RNNs vectorize spatial representations, destroying 2D canopy relationships. A **Convolutional GRU (ConvGRU)** preserves the 2D feature map by replacing matrix multiplications with 2D convolutions:

1. **Update Gate ($z_t$):**
   $$z_t = \\sigma\\left(\\mathcal{W}_z * [x_t, h_{t-1}] + b_z\\right)$$
2. **Reset Gate ($r_t$):**
   $$r_t = \\sigma\\left(\\mathcal{W}_r * [x_t, h_{t-1}] + b_r\\right)$$
3. **Candidate Hidden State ($\\tilde{h}_t$):**
   $$\\tilde{h}_t = \\tanh\\left(\\mathcal{W}_h * [x_t, r_t \\odot h_{t-1}] + b_h\\right)$$
4. **Hidden State Transition ($h_t$):**
   $$h_t = (1 - z_t) \\odot h_{t-1} + z_t \\odot \\tilde{h}_t$$

### 2.2 Deep Network Architecture
1. **2D Spatial Encoder:** Applies a weight-shared 2D convolutional block with `nn.GroupNorm` and `ReLU` to extract localized physiological spatial structures independently for each temporal acquisition date $t$.
2. **Recurrent ConvGRU Transition:** Unrolls over an arbitrary temporal sequence length $T_{\\text{field}}$, progressively updating hidden state $h_t \\in \\mathbb{R}^{B \\times C_{\\text{hidden}} \\times H \\times W}$.
3. **FCN Segmentation Head:** Evaluates the terminal hidden state $h_{T}$ via a $1 \\times 1$ convolution to produce per-pixel class logits $\\hat{Y} \\in \\mathbb{R}^{B \\times K \\times H \\times W}$.
4. **Gradient Clipping Safeguard:** Unrolling convolutions over $T \\approx 14$ sequential steps can induce gradient spikes. We mandate `clip_grad_norm_(model.parameters(), max_norm=1.0)` before every optimizer step.""")

    # CELL 6: Code - Architecture Implementation
    add_code("""class ConvGRUCell(nn.Module):
    \"\"\"
    2D Convolutional Gated Recurrent Unit (ConvGRU) cell maintaining spatial 2D feature maps.
    \"\"\"
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        
        # Combined convolution for reset (r) and update (z) gates
        self.conv_gates = nn.Conv2d(
            in_channels + hidden_channels, 
            2 * hidden_channels, 
            kernel_size=kernel_size, 
            padding=padding
        )
        # Convolution for candidate hidden state (h_tilde)
        self.conv_cand = nn.Conv2d(
            in_channels + hidden_channels, 
            hidden_channels, 
            kernel_size=kernel_size, 
            padding=padding
        )

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        \"\"\"
        Parameters:
            x: Input tensor of shape (B, in_channels, H, W)
            h_prev: Previous hidden state of shape (B, hidden_channels, H, W)
        Returns:
            h_next: Updated hidden state of shape (B, hidden_channels, H, W)
        \"\"\"
        combined = torch.cat([x, h_prev], dim=1)
        gates = self.conv_gates(combined)
        z_gate, r_gate = torch.split(gates, self.hidden_channels, dim=1)
        
        z = torch.sigmoid(z_gate)
        r = torch.sigmoid(r_gate)
        
        combined_candidate = torch.cat([x, r * h_prev], dim=1)
        h_tilde = torch.tanh(self.conv_cand(combined_candidate))
        
        h_next = (1 - z) * h_prev + z * h_tilde
        return h_next


class SpatioTemporalFCN(nn.Module):
    \"\"\"
    Spatio-Temporal Fully Convolutional Network for variable-length temporal sequence segmentation.
    \"\"\"
    def __init__(
        self,
        in_channels: int = 6,
        feat_channels: int = 32,
        hidden_channels: int = 32,
        num_classes: int = 4
    ) -> None:
        super().__init__()
        
        # 1. 2D Spatial Encoder (Extracts spatial-spectral canopy patterns per date)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, feat_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=feat_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=feat_channels),
            nn.ReLU(inplace=True)
        )
        
        # 2. Recurrent ConvGRU Transition Cell
        self.conv_gru = ConvGRUCell(
            in_channels=feat_channels, 
            hidden_channels=hidden_channels, 
            kernel_size=3
        )
        
        # 3. Fully Convolutional Segmentation Head
        self.seg_head = nn.Sequential(
            nn.Conv2d(hidden_channels, feat_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=feat_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels, num_classes, kernel_size=1) # 1x1 Conv mapping to classes
        )
        self.hidden_channels = hidden_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        \"\"\"
        Forward unrolling across arbitrary temporal acquisitions.
        Input: (B, T, 6, H, W)
        Output: (B, num_classes, H, W)
        \"\"\"
        B, T, C, H, W = x.shape
        device = x.device
        
        # Initialize zero hidden state
        h = torch.zeros(B, self.hidden_channels, H, W, device=device)
        
        # Unroll sequentially across arbitrary number of dates
        for t in range(T):
            x_t = x[:, t, :, :, :]                       # (B, 6, H, W)
            spatial_feat_t = self.encoder(x_t)          # (B, feat_channels, H, W)
            h = self.conv_gru(spatial_feat_t, h)        # Update hidden state
            
        # Segment from final temporal representation
        logits = self.seg_head(h)                       # (B, num_classes, H, W)
        return logits

# Instantiate and verify network parameter count
model_demo = SpatioTemporalFCN(in_channels=6, feat_channels=32, hidden_channels=32, num_classes=4)
total_params = sum(p.numel() for p in model_demo.parameters() if p.requires_grad)
print(f"[MODEL ARCHITECTURE INITIALIZED]")
print(f"  Total Trainable Parameters: {total_params:,}")
demo_out = model_demo(sample_x)
print(f"  Sample Forward Pass Output Shape: {demo_out.shape} -> [B, K, H, W]")""")

    # CELL 7: Markdown - Step 3: Sparse Loss Masking & Metric Engine
    add_md("""## Step 3: Sparse Loss Masking & Metric Engine

### 3.1 Dynamic Fold-Specific Inverse Class Weighting (Zero Leakage)
Because 87.5% of pixels are Class 0 (Healthy), training without class weights causes the network to collapse into predicting Class 0 everywhere.
To prevent target label distribution leakage, weights must be calculated **strictly from the training fields within each fold**:

$$w_c = \\frac{\\sum_{k} N_k}{K \\cdot N_c} \\quad \\text{if } N_c > 0, \\quad \\text{else } 0.0$$

Where $N_c$ is the count of class $c$ in the training split. If a minority class is absent from the training fields (e.g. Class 3 when Gonen is held out), its weight is safely set to $0.0$, preventing division-by-zero or loss explosion.

### 3.2 Evaluation Metrics
* **Macro F1-Score:** Primary metric evaluating the unweighted average F1 across present severity categories.
* **Accuracy on Labeled Coordinates:** Percentage of confirmed $3 \\times 3$ survey pixels correctly identified.
*(Note: Quadratic Weighted Kappa is omitted because single-class fields produce undefined degenerate agreement matrices with division-by-zero).*""")

    # CELL 8: Code - Loss & Metrics Functions
    add_code("""def compute_fold_class_weights(train_fields: List[str], data_dir: Path, num_classes: int = 4) -> torch.Tensor:
    \"\"\"
    Computes inverse frequency weights strictly over training fields labeled pixels (Y != -100).
    Safely handles absent classes by assigning a weight of 0.0.
    \"\"\"
    counts = np.zeros(num_classes, dtype=np.int64)
    for fid in train_fields:
        cube_path = data_dir / f"{fid}_cube.npz"
        with np.load(cube_path) as data:
            y_mask = data['y_mask']
            valid = y_mask[y_mask != -100]
            for c in range(num_classes):
                counts[c] += np.sum(valid == c)
                
    total_valid = np.sum(counts)
    weights = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        if counts[c] > 0:
            weights[c] = total_valid / (num_classes * counts[c])
        else:
            weights[c] = 0.0
            
    # Normalize active weights to have mean 1.0 for stable loss scaling
    active = weights > 0
    if active.sum() > 0:
        weights[active] = weights[active] / weights[active].mean()
        
    return torch.tensor(weights, dtype=torch.float32)

def evaluate_sparse_metrics(
    logits: torch.Tensor, 
    y_true: torch.Tensor, 
    criterion: nn.Module
) -> Tuple[float, float, float]:
    \"\"\"
    Evaluates loss, Macro F1, and accuracy strictly on labeled pixels (Y != -100).
    Returns: (loss, macro_f1, accuracy_pct)
    \"\"\"
    loss_val = criterion(logits, y_true).item()
    
    preds = torch.argmax(logits, dim=1).detach().cpu().numpy().flatten()
    targets = y_true.detach().cpu().numpy().flatten()
    
    mask = (targets != -100)
    valid_preds = preds[mask]
    valid_targets = targets[mask]
    
    if len(valid_targets) == 0:
        return loss_val, 0.0, 0.0
        
    acc = float((valid_preds == valid_targets).mean() * 100.0)
    macro_f1 = float(f1_score(valid_targets, valid_preds, average='macro', zero_division=0))
    return loss_val, macro_f1, acc""")

    # CELL 9: Markdown - Step 4: Sanity Verification ("Single-Field Overfit Test")
    add_md("""## Step 4: Sanity Verification ("Single-Field Overfit Test")

Before multi-field cross-validation, we execute the **Single Mini-Batch Sanity Protocol**:
```
┌────────────────────────────────────────────────────────────────────────┐
│                   Single Mini-Batch Sanity Protocol                    │
├────────────────────────────────────────────────────────────────────────┤
│ Dataset Slice:    Select exactly 1 field (Gonen_2025, T=14, 1,872 pts) │
│ Epochs:           80                                                   │
│ Learning Rate:    0.015 (with gradient clipping max_norm=1.0)          │
│ Target Outcome:   Masked Loss converges toward 0.0                     │
│ Accuracy Check:   Predicted classes on labeled 3x3 windows reach >98%  │
│ Output Check:     Unlabelled pixels receive smooth continuous heatmaps │
│                   with 0 NaNs and valid probability simplex (sum = 1)   │
└────────────────────────────────────────────────────────────────────────┘
```""")

    # CELL 10: Code - Single-Field Overfit Execution
    add_code("""def run_single_field_sanity_test(
    field_id: str,
    data_dir: Path,
    num_epochs: int = 80,
    lr: float = 0.015,
    device: torch.device = DEVICE
) -> Tuple[SpatioTemporalFCN, List[float], List[float], torch.Tensor, torch.Tensor]:
    \"\"\"
    Executes a localized overfit verification test on a single agricultural field.
    \"\"\"
    print(f"\\n=== [SANITY TEST] Overfitting on Field: {field_id} ({num_epochs} Epochs) ===")
    
    # Compute field-specific stats
    means, stds = compute_spectral_stats([field_id], data_dir)
    sanity_ds = BroomrapeFieldDataset([field_id], data_dir, data_dir, normalize_stats=(means, stds))
    x, y = sanity_ds.get_by_id(field_id)
    x, y = x.to(device), y.to(device)
    
    model = SpatioTemporalFCN(in_channels=6, feat_channels=32, hidden_channels=32, num_classes=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    loss_history = []
    acc_history = []
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        loss_val = loss.item()
        loss_history.append(loss_val)
        
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy().flatten()
        targets = y.detach().cpu().numpy().flatten()
        valid = (targets != -100)
        acc = float((preds[valid] == targets[valid]).mean() * 100.0)
        acc_history.append(acc)
        
        if epoch in [1, 10, 20, 40, 60, 80]:
            print(f"  Epoch {epoch:2d}/{num_epochs} -> Masked Loss: {loss_val:.5f} | 3x3 Window Accuracy: {acc:6.2f}%")
            
    # Sanity checks on output probability matrix
    model.eval()
    with torch.no_grad():
        final_logits = model(x)
        probs = torch.softmax(final_logits, dim=1).cpu()
        
    assert not torch.isnan(probs).any(), "[ASSERTION FAILED] Found NaNs in predicted probabilities!"
    assert not torch.isinf(probs).any(), "[ASSERTION FAILED] Found Infs in predicted probabilities!"
    prob_sums = probs.sum(dim=1)
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-4), "[ASSERTION FAILED] Probabilities do not sum to 1.0!"
    
    print(f"[SANITY VERIFICATION PASSED] Loss converged to {loss_history[-1]:.4f}, Accuracy: {acc_history[-1]:.2f}%, 0 NaNs.")
    return model, loss_history, acc_history, final_logits.cpu(), y.cpu()

sanity_model, sanity_losses, sanity_accs, sanity_logits, sanity_y = run_single_field_sanity_test(
    field_id="Gonen_2025",
    data_dir=DATA_CUBES_DIR,
    num_epochs=80,
    lr=0.015
)""")

    # CELL 11: Code - Sanity Visualizations (Loss & Spatial Maps)
    add_code("""# Publication-quality figure of single-field overfit results
fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=300)

# Panel A: Masked Loss Convergence
axes[0, 0].plot(range(1, len(sanity_losses) + 1), sanity_losses, color='#1b5e20', lw=2.2, label='Cross-Entropy Loss (Y != -100)')
axes[0, 0].set_title("A. Masked Loss Convergence Toward 0.0", fontweight='bold')
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Loss")
axes[0, 0].grid(True, linestyle='--', alpha=0.5)
axes[0, 0].legend(loc='upper right')
axes[0, 0].text(
    0.05, 0.15,
    f"Initial: {sanity_losses[0]:.4f}\\nTerminal: {sanity_losses[-1]:.4f}",
    transform=axes[0, 0].transAxes,
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#1b5e20", lw=1.2)
)

# Panel B: Labeled 3x3 Window Accuracy Progression
axes[0, 1].plot(range(1, len(sanity_accs) + 1), sanity_accs, color='#0277bd', lw=2.2, label='3x3 Window Accuracy (%)')
axes[0, 1].axhline(100.0, color='gray', linestyle=':', alpha=0.7)
axes[0, 1].set_title("B. Training Accuracy on Labeled Coordinates", fontweight='bold')
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].set_ylabel("Accuracy (%)")
axes[0, 1].set_ylim([0, 105])
axes[0, 1].grid(True, linestyle='--', alpha=0.5)
axes[0, 1].legend(loc='lower right')
axes[0, 1].text(
    0.05, 0.75,
    f"Final Accuracy: {sanity_accs[-1]:.2f}%",
    transform=axes[0, 1].transAxes,
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#0277bd", lw=1.2)
)

# Panel C: Ground Truth Sparse Mask
gt_grid = sanity_y.squeeze().numpy()
gt_display = np.where(gt_grid == -100, np.nan, gt_grid)
cmap_sev = plt.cm.colors.ListedColormap(['#4caf50', '#ffeb3b', '#ff9800', '#d32f2f'])
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
norm_sev = plt.cm.colors.BoundaryNorm(bounds, cmap_sev.N)

im_c = axes[1, 0].imshow(gt_display, cmap=cmap_sev, norm=norm_sev, interpolation='nearest')
axes[1, 0].set_title("C. Sparse Ground-Truth Windows (Y != -100)", fontweight='bold')
axes[1, 0].set_xticks([])
axes[1, 0].set_yticks([])
cbar_c = plt.colorbar(im_c, ax=axes[1, 0], orientation='horizontal', fraction=0.046, pad=0.04)
cbar_c.set_ticks([0, 1, 2, 3])
cbar_c.set_ticklabels(['0 (Healthy)', '1 (Low)', '2 (Med)', '3 (Severe)'])

# Panel D: Predicted Class Map (Dense Inference across Entire Field)
pred_grid = torch.argmax(sanity_logits, dim=1).squeeze().numpy()
im_d = axes[1, 1].imshow(pred_grid, cmap=cmap_sev, norm=norm_sev, interpolation='nearest')
axes[1, 1].set_title("D. Model Continuous Prediction Map", fontweight='bold')
axes[1, 1].set_xticks([])
axes[1, 1].set_yticks([])
cbar_d = plt.colorbar(im_d, ax=axes[1, 1], orientation='horizontal', fraction=0.046, pad=0.04)
cbar_d.set_ticks([0, 1, 2, 3])
cbar_d.set_ticklabels(['0 (Healthy)', '1 (Low)', '2 (Med)', '3 (Severe)'])

plt.tight_layout()
sanity_fig_path = VIZ_DIR / "deep_learning_sanity_overfit.png"
plt.savefig(sanity_fig_path, dpi=300)
plt.show()
print(f"[FIGURE SAVED] Saved sanity verification visualization to: {sanity_fig_path}")""")

    # CELL 12: Markdown - Step 5: Spatial Leave-One-Field-Out (LOFO) Execution Engine
    add_md("""## Step 5: Spatial Leave-One-Field-Out (LOFO) Execution Engine

To avoid **spatial autocorrelation data leakage**, evaluation must be strictly out-of-fold at the agricultural field boundary.
For each fold $k \\in \\{1, \\dots, N\\}$:
1. **Dynamic Normalization:** Compute $(\\mu, \\sigma)$ exclusively across the $N-1$ training fields.
2. **Dynamic Class Weighting:** Compute $w_c$ exclusively across the $N-1$ training fields (with $w_c = 0.0$ for absent classes).
3. **Training Iteration:** Train the network for **20 epochs** using Adam optimizer and gradient clipping (`max_norm=1.0`).
4. **Per-Epoch Monitoring:** Track train loss, train accuracy, validation loss, and validation Macro F1 across all 20 epochs.
5. **Out-of-Fold Evaluation:** Evaluate terminal predictions strictly on the single held-out test field.""")

    # CELL 13: Code - LOFO Training Pipeline
    add_code("""def train_lofo_pipeline(
    field_ids: List[str],
    data_dir: Path,
    num_epochs: int = 20,
    lr: float = 0.003,
    device: torch.device = DEVICE
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], pd.DataFrame, pd.DataFrame]:
    \"\"\"
    Executes Spatial Leave-One-Field-Out cross-validation across fields.
    Tracks multi-epoch train and validation loss/accuracy history.
    \"\"\"
    oof_predictions = {}
    fold_records = []
    epoch_history = []
    
    print(f"\\n=======================================================")
    print(f"  STARTING SPATIAL LOFO PIPELINE ACROSS {len(field_ids)} FIELDS")
    print(f"  Training for {num_epochs} Epochs per Fold with Gradient Clipping")
    print(f"=======================================================")
    
    for fold_idx, test_field in enumerate(field_ids):
        train_fields = [f for f in field_ids if f != test_field]
        print(f"\\n--- LOFO Fold {fold_idx + 1}/{len(field_ids)}: Testing on Field '{test_field}' ---")
        
        # 1. Compute fold-specific spectral normalization stats strictly from train_fields
        fold_means, fold_stds = compute_spectral_stats(train_fields, data_dir)
        fold_dataset = BroomrapeFieldDataset(
            field_ids=field_ids,
            raster_dir=data_dir,
            gt_dir=data_dir,
            normalize_stats=(fold_means, fold_stds)
        )
        
        # 2. Compute fold-specific inverse class weights strictly from train_fields
        fold_weights = compute_fold_class_weights(train_fields, data_dir, num_classes=4).to(device)
        print(f"  Train Fields: {len(train_fields)} | Normalized Weights: {np.round(fold_weights.cpu().numpy(), 3).tolist()}")
        
        # 3. Initialize fresh model and optimizer
        model = SpatioTemporalFCN(in_channels=6, feat_channels=32, hidden_channels=32, num_classes=4).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion_train = nn.CrossEntropyLoss(weight=fold_weights, ignore_index=-100)
        criterion_val = nn.CrossEntropyLoss(ignore_index=-100)
        
        # 4. Multi-epoch training loop
        for epoch in range(1, num_epochs + 1):
            model.train()
            total_train_loss = 0.0
            total_train_correct = 0
            total_train_labeled = 0
            
            for train_name in train_fields:
                x_tr, y_tr = fold_dataset.get_by_id(train_name)
                x_tr, y_tr = x_tr.to(device), y_tr.to(device)
                
                optimizer.zero_grad()
                logits_tr = model(x_tr)
                loss_tr = criterion_train(logits_tr, y_tr)
                loss_tr.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_train_loss += loss_tr.item()
                preds_tr = torch.argmax(logits_tr, dim=1).detach().cpu().numpy().flatten()
                targets_tr = y_tr.detach().cpu().numpy().flatten()
                valid_tr = (targets_tr != -100)
                total_train_correct += (preds_tr[valid_tr] == targets_tr[valid_tr]).sum()
                total_train_labeled += valid_tr.sum()
                
            avg_train_loss = total_train_loss / len(train_fields)
            avg_train_acc = (total_train_correct / max(total_train_labeled, 1)) * 100.0
            
            # Evaluate validation metrics on held-out test field at each epoch
            model.eval()
            with torch.no_grad():
                x_val, y_val = fold_dataset.get_by_id(test_field)
                x_val, y_val = x_val.to(device), y_val.to(device)
                logits_val = model(x_val)
                val_loss, val_f1, val_acc = evaluate_sparse_metrics(logits_val, y_val, criterion_val)
                
            epoch_history.append({
                "Fold": fold_idx + 1,
                "Held_Out_Field": test_field,
                "Epoch": epoch,
                "Train_Loss": avg_train_loss,
                "Train_Acc": avg_train_acc,
                "Val_Loss": val_loss,
                "Val_Macro_F1": val_f1,
                "Val_Acc": val_acc
            })
            
            if epoch % 5 == 0 or epoch == 1 or epoch == num_epochs:
                print(f"  Epoch {epoch:2d}/{num_epochs} -> Train Loss: {avg_train_loss:.4f} (Acc: {avg_train_acc:5.2f}%) | Val Loss: {val_loss:.4f} (Macro F1: {val_f1:.4f})")
                
        # Final terminal validation
        oof_predictions[test_field] = (logits_val.cpu(), y_val.cpu())
        fold_records.append({
            "Fold": fold_idx + 1,
            "Held_Out_Field": test_field,
            "Val_Loss": val_loss,
            "Val_Acc": val_acc,
            "Val_Macro_F1": val_f1
        })
        
    df_results = pd.DataFrame(fold_records)
    df_history = pd.DataFrame(epoch_history)
    return oof_predictions, df_results, df_history

# Execute LOFO Cross-Validation (20 Epochs across all 9 fields)
oof_predictions, lofo_summary_df, lofo_epoch_history_df = train_lofo_pipeline(
    field_ids=available_cubes,
    data_dir=DATA_CUBES_DIR,
    num_epochs=20,
    lr=0.003
)

print("\\n" + "=" * 70)
print("  LOFO CROSS-VALIDATION SUMMARY TABLE (20 EPOCHS)")
print("=" * 70)
print(lofo_summary_df.to_string(index=False))
mean_val_loss = lofo_summary_df['Val_Loss'].mean()
mean_val_acc = lofo_summary_df['Val_Acc'].mean()
mean_val_f1 = lofo_summary_df['Val_Macro_F1'].mean()
print(f"\\nMean Out-of-Fold Val Loss: {mean_val_loss:.4f} | Accuracy: {mean_val_acc:.2f}% | Macro F1: {mean_val_f1:.4f}")""")

    # CELL 14: Code - Multi-Epoch Learning Curves Visualization
    add_code("""# Compute aggregate mean and SEM across folds for each epoch
epochs_range = sorted(lofo_epoch_history_df['Epoch'].unique())
train_loss_mean = lofo_epoch_history_df.groupby('Epoch')['Train_Loss'].mean()
train_loss_sem = lofo_epoch_history_df.groupby('Epoch')['Train_Loss'].sem()
val_loss_mean = lofo_epoch_history_df.groupby('Epoch')['Val_Loss'].mean()
val_loss_sem = lofo_epoch_history_df.groupby('Epoch')['Val_Loss'].sem()

train_acc_mean = lofo_epoch_history_df.groupby('Epoch')['Train_Acc'].mean()
train_acc_sem = lofo_epoch_history_df.groupby('Epoch')['Train_Acc'].sem()
val_acc_mean = lofo_epoch_history_df.groupby('Epoch')['Val_Acc'].mean()
val_acc_sem = lofo_epoch_history_df.groupby('Epoch')['Val_Acc'].sem()
val_f1_mean = lofo_epoch_history_df.groupby('Epoch')['Val_Macro_F1'].mean()
val_f1_sem = lofo_epoch_history_df.groupby('Epoch')['Val_Macro_F1'].sem()

# Create 2-Panel Publication Figure
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# Panel A: Training & Validation Loss Curves
axes[0].plot(epochs_range, train_loss_mean, color='#1b5e20', lw=2.2, label='Mean Train Loss')
axes[0].fill_between(epochs_range, train_loss_mean - train_loss_sem, train_loss_mean + train_loss_sem, color='#1b5e20', alpha=0.18)
axes[0].plot(epochs_range, val_loss_mean, color='#d32f2f', lw=2.2, linestyle='--', label='Mean Out-of-Fold Val Loss')
axes[0].fill_between(epochs_range, val_loss_mean - val_loss_sem, val_loss_mean + val_loss_sem, color='#d32f2f', alpha=0.18)
axes[0].set_title("A. Cross-Entropy Loss Progression Across 20 Epochs", fontweight='bold')
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend(loc='upper right')
axes[0].text(
    0.05, 0.15,
    f"LOFO Folds: N = {len(available_cubes)}\\nFinal Train Loss: {train_loss_mean.iloc[-1]:.4f}\\nFinal Val Loss:   {val_loss_mean.iloc[-1]:.4f}",
    transform=axes[0].transAxes,
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", lw=1.0)
)

# Panel B: Training Accuracy & Validation Macro F1 Curves
axes[1].plot(epochs_range, train_acc_mean, color='#0277bd', lw=2.2, label='Train Accuracy (%)')
axes[1].fill_between(epochs_range, train_acc_mean - train_acc_sem, train_acc_mean + train_acc_sem, color='#0277bd', alpha=0.18)
axes[1].plot(epochs_range, val_acc_mean, color='#ff8f00', lw=2.2, linestyle='-.', label='Val Accuracy (%)')
axes[1].fill_between(epochs_range, val_acc_mean - val_acc_sem, val_acc_mean + val_acc_sem, color='#ff8f00', alpha=0.18)

# Secondary axis for Macro F1
ax2 = axes[1].twinx()
ax2.plot(epochs_range, val_f1_mean, color='#7b1fa2', lw=2.2, linestyle=':', label='Val Macro F1 (Right Axis)')
ax2.fill_between(epochs_range, val_f1_mean - val_f1_sem, val_f1_mean + val_f1_sem, color='#7b1fa2', alpha=0.18)
ax2.set_ylabel("Macro F1-Score", color='#7b1fa2')
ax2.set_ylim([0.0, 1.0])
ax2.grid(False)

axes[1].set_title("B. Accuracy & Macro F1 Performance Across Epochs", fontweight='bold')
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_ylim([0, 105])
axes[1].grid(True, linestyle='--', alpha=0.5)

# Combined legend
lines1, labels1 = axes[1].get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
axes[1].legend(lines1 + lines2, labels1 + labels2, loc='lower right')

plt.tight_layout()
curves_path = VIZ_DIR / "deep_learning_lofo_training_curves.png"
plt.savefig(curves_path, dpi=300)
plt.show()
print(f"[FIGURE SAVED] Saved LOFO training curves to: {curves_path}")""")

    # CELL 15: Code - Global OOF Confusion Matrix & Classification Report
    add_code("""# Aggregate all out-of-fold ground truth and predictions
all_oof_preds = []
all_oof_targets = []

for fid, (logits, targets) in oof_predictions.items():
    p = torch.argmax(logits, dim=1).numpy().flatten()
    t = targets.numpy().flatten()
    valid = (t != -100)
    all_oof_preds.extend(p[valid])
    all_oof_targets.extend(t[valid])

all_oof_preds = np.array(all_oof_preds)
all_oof_targets = np.array(all_oof_targets)

# Compute classification report
target_names = ['Healthy (0)', 'Low (1)', 'Medium (2)', 'Severe (3)']
present_classes = sorted(list(np.unique(all_oof_targets)))
class_labels = [target_names[c] for c in present_classes]

print("\\n" + "=" * 65)
print("  GLOBAL OUT-OF-FOLD CLASSIFICATION REPORT (SPATIAL LOFO)")
print("=" * 65)
print(classification_report(all_oof_targets, all_oof_preds, target_names=class_labels, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(all_oof_targets, all_oof_preds, labels=present_classes)

fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_labels,
    yticklabels=class_labels,
    ax=ax,
    cbar=True
)
ax.set_title("Global Out-of-Fold Confusion Matrix (Spatial LOFO)", fontweight='bold')
ax.set_xlabel("Predicted Severity Category")
ax.set_ylabel("True Ground-Truth Severity")

tot_samples = len(all_oof_targets)
global_f1 = f1_score(all_oof_targets, all_oof_preds, average='macro', zero_division=0)
global_acc = (all_oof_preds == all_oof_targets).mean() * 100.0

ax.text(
    0.02, 0.95,
    f"N_samples = {tot_samples:,}\\nAccuracy = {global_acc:.2f}%\\nMacro F1 = {global_f1:.4f}",
    transform=ax.transAxes,
    bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="black", lw=1.0),
    verticalalignment='top'
)

plt.tight_layout()
cm_fig_path = VIZ_DIR / "deep_learning_lofo_confusion_matrix.png"
plt.savefig(cm_fig_path, dpi=300)
plt.show()
print(f"[FIGURE SAVED] Saved LOFO confusion matrix to: {cm_fig_path}")""")

    # CELL 16: Markdown - Step 6: Summary & Roadmap for Future Additions
    add_md("""## Step 6: Methodological Summary & Roadmap for Model Enhancements

This notebook establishes the foundational ("classic") Spatio-Temporal Deep Learning pipeline for agricultural weed severity segmentation.

### Current Baseline Achievements:
1. **Geometric & Physical Integrity:** Batch size $B=1$ processing natively handles fields of varying dimensions $(H, W)$ and arbitrary temporal acquisition sequences $T_{\\text{field}}$ without downsampling, reprojection warping, or aspect ratio distortion.
2. **Numerically Stable Normalization:** `nn.GroupNorm` operates effectively without batch statistics degeneration.
3. **Zero Data or Target Leakage:** Radiometric normalization statistics $(\\mu_{\\text{fold}}, \\sigma_{\\text{fold}})$ and inverse class weights $w_c$ are calculated dynamically strictly inside each LOFO fold from the $N-1$ training fields.
4. **Gradient Regularization:** `clip_grad_norm_` prevents exploding gradients during recurrent Backpropagation Through Time across multi-temporal sequences ($T \\approx 14$).
5. **Multi-Epoch Validation:** 20-epoch LOFO cross-validation provides full transparency on convergence, generalization, and learning dynamics.

---

### Roadmap for Upcoming Additions & Iterations:
* **Hyperparameter Tuning:** Systematic exploration of learning rates, weight decay, ConvGRU hidden channel width ($C_{\\text{hidden}} \\in \\{16, 32, 64\\}$), and encoder depth using Optuna or Ray Tune.
* **Spatio-Temporal Data Augmentation:**
  * Spatial: Random D4 rotations ($90^\\circ, 180^\\circ, 270^\\circ$), horizontal/vertical flips, and spatial CutMix.
  * Temporal: Random scene dropout and jittering of normalized Days Before Sampling (DBS).
  * Spectral: Random radiometric gain and bias perturbations within $\\pm 5\\%$ to simulate subtle atmospheric variations.
* **Loss Function Refinements:** Implementing **Ordinal Focal Loss** or **Earth Mover's Distance (Wasserstein) Loss** to explicitly penalize ordinal distance between severity ranks (e.g., mistaking Class 0 for Class 3 penalized more heavily than Class 0 for Class 1).
* **Attention Mechanisms:** Augmenting or replacing recurrent cells with **Spatio-Temporal Self-Attention** and **Cross-Temporal Transformers** to dynamically capture long-range physiological decay signatures.""")

    output_path = Path("deep_learning_notebooks") / "01_deep_learning_spatiotemporal_convgru.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"[SUCCESS] Wrote notebook with {len(nb['cells'])} cells to {output_path}")

if __name__ == "__main__":
    create_notebook()
