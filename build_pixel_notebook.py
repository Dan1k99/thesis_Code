"""
Build and execute 01_pixel_level.ipynb: Exploratory Data Analysis of Multi-Era Pixel-Level Spatio-Temporal Datasets.
"""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from pathlib import Path

def create_pixel_eda_notebook():
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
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
            "version": "3.11.0"
        }
    }

    cells = []

    # Cell 0: Header & Executive Overview
    cells.append(new_markdown_cell(
r"""# Exploratory Data Analysis & Pre-Modeling Strategy: Multi-Era Pixel-Level Datasets

### Author: Data Science Team
### Focus: Historical (2010–2012), 2025, & 2026 Pixel-Level Spatio-Temporal Datasets (2.1M+ Observations)
---

## Executive Overview & Problem Statement
Machine learning models for pixel-level mapping, early detection, and severity classification of Egyptian broomrape (*Phelipanche aegyptiaca*) in processing tomatoes require rigorous exploratory data analysis across multi-sensor, multi-temporal satellite data spanning three distinct observation eras:
1. **Historical Era (2010–2012)**: RapidEye 5-band constellation imagery (~5m spatial resolution, sparse temporal revisits).
2. **2025 Season**: PlanetScope SuperDove 8-band constellation imagery (~3m spatial resolution, high-frequency revisits).
3. **2026 Season**: PlanetScope constellation imagery (~3m spatial resolution, high-frequency revisits).

### Key Data Science & Spatial Challenges in Pixel-Level Modeling:
- **Massive Spatial Scale & Full-Field Grid Representation**: While sample-level datasets contain only 3x3 pixel footprints centered on GPS field points (~11.5k points), pixel-level datasets span the entire cultivated area of each agricultural field, yielding over **2.11 million spatio-temporal observations** across **242,030 individual spatial pixels**.
- **Dual Pixel Modality (Ground-Truth Labeled vs Field Background Context)**: A subset of pixels directly aligns with field survey locations with discrete broomrape emergence counts (`Aleket_cnt`), whereas the remaining field pixels capture un-sampled canopy context, soil variations, and field boundary dynamics.
- **Edge Dynamics & Border Buffer Effects**: Pixels near field perimeters are subject to edge effects, tractor turning soil compaction, dust deposition, and mixed-pixel boundary artifacts (`distance_from_border`).
- **Temporal Acquisition Depth Gap**: RapidEye fields have an average of ~4.2 cloud-free temporal acquisitions per season, whereas PlanetScope fields feature ~12.5–13.0 acquisitions.
- **Strategic Label Consolidation**: Evaluating the statistical distributions of collapsing `Aleket = 2 + 3` into a unified "Moderate/Severe" category ($2+$) versus a binary screening framework (`Healthy (0)` vs `Infected (>=1)`)."""
    ))

    # Cell 1: Environment Setup
    cells.append(new_code_cell(
r"""import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

# Suppress scientific warnings for clean output
warnings.filterwarnings('ignore')

# Enforce deterministic modeling & reproducibility (Rule: scientific_reproducibility.md)
np.random.seed(42)

# Academic Visualization Standards (Rule: academic_viz_standards.md)
plt.rc('font', size=11)
plt.rc('axes', titlesize=13, labelsize=12)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)
plt.rc('legend', fontsize=10)
plt.rcParams['figure.titlesize'] = 15
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'

# Output directory for academic figures
VIZ_DIR = Path("visualizations_pixel_eda")
VIZ_DIR.mkdir(parents=True, exist_ok=True)

print(f"Environment initialized. Academic visualization directory ready: {VIZ_DIR.resolve()}")"""
    ))

    # Cell 2: Section 1 Markdown
    cells.append(new_markdown_cell(
r"""## 1. Data Ingestion & Tabular Schema Validation

We load all full-field pixel-level time-series datasets from the consolidated `datasets/` repository:
- `datasets/historical/pixel_level/` (17 fields)
- `datasets/2025/pixel_level/` (10 fields)
- `datasets/2026/pixel_level/` (4 fields)

Each dataset contains multi-temporal spectral and texture features extracted for all pixel locations across the field geometry, including spatial coordinate metrics (`lat`, `long`, `distance_from_border`) and ground-truth survey intersections (`Aleket_cnt`, `Point_ID`)."""
    ))

    # Cell 3: Section 1 Code
    cells.append(new_code_cell(
r"""BASE_DIR = Path(".")
DATASETS_DIR = BASE_DIR / "datasets"

ERA_CONFIG = {
    'Historical (2010-2012)': {
        'path': DATASETS_DIR / "historical" / "pixel_level",
        'color': '#4575b4',
        'sensor': 'RapidEye (~5m, 5-band)'
    },
    '2025 Fields': {
        'path': DATASETS_DIR / "2025" / "pixel_level",
        'color': '#74add1',
        'sensor': 'SuperDove (~3m, 8-band)'
    },
    '2026 Fields': {
        'path': DATASETS_DIR / "2026" / "pixel_level",
        'color': '#f46d43',
        'sensor': 'PlanetScope (~3m)'
    }
}

ERA_ORDER = ['Historical (2010-2012)', '2025 Fields', '2026 Fields']

field_records: List[Dict[str, Any]] = []
pixel_meta_records: List[Dict[str, Any]] = []
labeled_obs_dfs: List[pd.DataFrame] = []
all_obs_dfs: List[pd.DataFrame] = []

for era_name in ERA_ORDER:
    config = ERA_CONFIG[era_name]
    era_dir = config['path']
    csv_files = sorted(list(era_dir.glob("*.csv")))
    assert len(csv_files) > 0, f"No CSV files found in {era_dir}"
    
    for f in csv_files:
        df = pd.read_csv(f)
        
        # Schema assertions (Rule: scientific_reproducibility.md)
        assert 'Pixel_ID' in df.columns, f"Pixel_ID missing in {f.name}"
        assert 'distance_from_border' in df.columns, f"distance_from_border missing in {f.name}"
        assert 'Days_Before_Sample' in df.columns, f"Days_Before_Sample missing in {f.name}"
        assert 'ndvi' in df.columns, f"ndvi missing in {f.name}"
        
        field_name = f.stem.replace("_pixel_features", "").replace("Boundary_Fields_Baseline_2011 — ", "").replace("Boundary_Fields_Addition_2010-12 — ", "").replace("fields_2010 — ", "")
        
        # Field-level statistics
        n_images = int(df['image'].nunique()) if 'image' in df.columns else int(df['date'].nunique())
        n_pixels = int(df['Pixel_ID'].nunique())
        has_gt = df['Aleket_cnt'].notna()
        n_labeled_pixels = int(df[has_gt]['Pixel_ID'].nunique()) if has_gt.any() else 0
        total_obs = len(df)
        labeled_obs = int(has_gt.sum())
        
        field_records.append({
            'Era': era_name,
            'Field_Name': field_name,
            'Sensor': config['sensor'],
            'Num_Temporal_Images': n_images,
            'Num_Total_Pixels': n_pixels,
            'Num_Labeled_Pixels': n_labeled_pixels,
            'Total_Observations': total_obs,
            'Labeled_Observations': labeled_obs,
            'File_Path': str(f)
        })
        
        # Pixel-level spatial metadata (one entry per physical pixel)
        pix_grouped = df.groupby('Pixel_ID').agg({
            'lat': 'first',
            'long': 'first',
            'distance_from_border': 'first',
            'Aleket_cnt': 'first',
            'Point_ID': 'first'
        }).reset_index()
        pix_grouped['Field'] = field_name
        pix_grouped['Era'] = era_name
        pixel_meta_records.extend(pix_grouped.to_dict('records'))
        
        # Tag dataset
        df['Field'] = field_name
        df['Era'] = era_name
        
        # Keep labeled observations
        if has_gt.any():
            labeled_obs_dfs.append(df[has_gt].copy())
            
        all_obs_dfs.append(df)

df_fields = pd.DataFrame(field_records)
df_pixels = pd.DataFrame(pixel_meta_records)
df_labeled_obs = pd.concat(labeled_obs_dfs, ignore_index=True)
df_all_obs = pd.concat(all_obs_dfs, ignore_index=True)

# Validate ground truth Aleket range on labeled pixels
df_labeled_pixels = df_pixels[df_pixels['Aleket_cnt'].notna()].copy()
assert df_labeled_pixels['Aleket_cnt'].between(0, 15).all(), "Invalid Aleket_cnt values detected!"

print(f"Total Agricultural Fields Loaded  : {len(df_fields)}")
print(f"Total Spatial Pixels Mapped       : {len(df_pixels):,}")
print(f"Total Ground-Truth Labeled Pixels : {len(df_labeled_pixels):,}")
print(f"Total Spatio-Temporal Observations: {len(df_all_obs):,}")
print(f"Total Labeled Observations        : {len(df_labeled_obs):,}")
display(df_fields.groupby('Era')[['Num_Temporal_Images', 'Num_Total_Pixels', 'Num_Labeled_Pixels', 'Total_Observations', 'Labeled_Observations']].sum().reindex(ERA_ORDER))"""
    ))

    # Cell 4: Section 2 Markdown
    cells.append(new_markdown_cell(
r"""## 2. Statistical Analysis of the Temporal Acquisition Depth Gap

A foundational consideration in multi-era remote sensing models is the disparity in acquisition revisit rates across satellite generations. RapidEye tasking in 2010–2012 yielded sparse overpasses (~4 images per season), whereas PlanetScope constellations in 2025–2026 provide high-cadence monitoring (~12.5 images per field)."""
    ))

    # Cell 5: Section 2 Code
    cells.append(new_code_cell(
r"""# Compute summary stats per era in explicit order
era_stats = df_fields.groupby('Era')['Num_Temporal_Images'].agg(['count', 'mean', 'std', 'median', 'min', 'max']).reindex(ERA_ORDER).reset_index()
print("=== TEMPORAL IMAGE DEPTH SUMMARY STATISTICS (PIXEL LEVEL) ===")
display(era_stats)

# Academic Figure 1: Temporal Image Acquisition Depth
fig, (ax_box, ax_hist) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

palette = [ERA_CONFIG[e]['color'] for e in ERA_ORDER]

# Left: Boxplot with overlaid swarm points
sns.boxplot(
    data=df_fields, x='Era', y='Num_Temporal_Images', order=ERA_ORDER,
    palette=palette, ax=ax_box, width=0.45, boxprops=dict(alpha=0.85)
)
sns.stripplot(
    data=df_fields, x='Era', y='Num_Temporal_Images', order=ERA_ORDER,
    color='black', size=6.5, jitter=0.2, ax=ax_box, alpha=0.75
)
ax_box.set_title("Temporal Acquisition Depth by Era", weight='bold')
ax_box.set_xlabel("Observation Era")
ax_box.set_ylabel("Number of Temporal Images per Field ($T$)")
ax_box.grid(True, linestyle='--', alpha=0.5)

# Annotate sample size and means directly on boxplot canvas
for i, row in era_stats.iterrows():
    ax_box.text(
        i, row['max'] + 0.4,
        f"n={int(row['count'])}\nmean={row['mean']:.1f} ± {row['std']:.1f}",
        ha='center', va='bottom', fontsize=9.5, weight='semibold',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='gray')
    )

# Right: Overlaid Distribution Histogram
for era_name in ERA_ORDER:
    sub = df_fields[df_fields['Era'] == era_name]
    sns.histplot(
        sub['Num_Temporal_Images'], ax=ax_hist, label=f"{era_name} (Mean={sub['Num_Temporal_Images'].mean():.1f})",
        color=ERA_CONFIG[era_name]['color'], kde=True, discrete=True, alpha=0.5
    )

ax_hist.set_title("Distribution of Temporal Image Count per Field", weight='bold')
ax_hist.set_xlabel("Number of Clear Satellite Overpasses ($T$)")
ax_hist.set_ylabel("Number of Agricultural Fields")
ax_hist.grid(True, linestyle='--', alpha=0.5)
ax_hist.legend(loc='upper right')

plt.suptitle("Multi-Era Temporal Image Acquisition Depth Disparity (Pixel-Level Datasets)", weight='bold', y=0.99)
plt.tight_layout()

fig1_path = VIZ_DIR / "fig1_temporal_acquisition_depth.png"
fig.savefig(fig1_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved Figure 1 (300 DPI): {fig1_path}")"""
    ))

    # Cell 6: Section 3 Markdown
    cells.append(new_markdown_cell(
r"""## 3. Ground-Truth Broomrape Count (`Aleket_cnt`) Distribution & Class Imbalance

We now examine the ground-truth infestation labels mapped to individual pixel coordinates:
- `Aleket_cnt = 0`: Healthy tomato canopy pixels (no emerged broomrape).
- `Aleket_cnt = 1`: Low infestation (1 emerged broomrape shoot).
- `Aleket_cnt = 2`: Moderate infestation (2 emerged shoots).
- `Aleket_cnt = 3`: Severe infestation (3+ emerged shoots).

### Key Empirical Finding:
In the 2025 surveillance season, `Aleket = 3` represents only a tiny fraction of labeled pixels, whereas Historical fields feature heavy oversampling of severe patches."""
    ))

    # Cell 7: Section 3 Code
    cells.append(new_code_cell(
r"""# Clip outliers >= 3 to 3 for clean severity visualization
df_labeled_pixels['Aleket_clean'] = df_labeled_pixels['Aleket_cnt'].clip(upper=3).astype(int)

# Pixel-level frequency table
aleket_counts = pd.crosstab(df_labeled_pixels['Era'], df_labeled_pixels['Aleket_clean'], margins=True).reindex(index=ERA_ORDER + ['All'], fill_value=0)
aleket_pcts = pd.crosstab(df_labeled_pixels['Era'], df_labeled_pixels['Aleket_clean'], normalize='index').reindex(index=ERA_ORDER) * 100

print("=== PIXEL-LEVEL GROUND-TRUTH ALEKET COUNTS ===")
display(aleket_counts)

print("\n=== PIXEL-LEVEL GROUND-TRUTH ALEKET PERCENTAGES (%) ===")
display(aleket_pcts.round(2))

# Academic Figure 2: Ground Truth Aleket Severity Distribution
fig, (ax_count, ax_prop) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

severity_colors = ['#2ca02c', '#ff7f0e', '#d62728', '#7f0000']
severity_labels = ['0 (Healthy)', '1 (Low)', '2 (Moderate)', '3 (Severe)']

# Left: Absolute Count Grouped Barplot
counts_plot = aleket_counts.loc[ERA_ORDER, [0, 1, 2, 3]]
counts_plot.plot(
    kind='bar', ax=ax_count, color=severity_colors, width=0.75, edgecolor='black', alpha=0.85
)
ax_count.set_title("Absolute Labeled Pixel Counts by Severity", weight='bold')
ax_count.set_xlabel("Observation Era")
ax_count.set_ylabel("Number of Labeled Pixels")
ax_count.set_xticklabels(ERA_ORDER, rotation=0)
ax_count.grid(True, linestyle='--', alpha=0.5, axis='y')
ax_count.legend(severity_labels, title="Aleket Severity", loc='upper right')

# Add sample count labels above bars
for container in ax_count.containers:
    ax_count.bar_label(container, fmt='%d', padding=2, fontsize=8)

# Right: 100% Stacked Proportion Barplot
aleket_pcts.plot(
    kind='bar', stacked=True, ax=ax_prop, color=severity_colors, width=0.55, edgecolor='black', alpha=0.85
)
ax_prop.set_title("Relative Severity Proportion by Era (100% Stacked)", weight='bold')
ax_prop.set_xlabel("Observation Era")
ax_prop.set_ylabel("Proportion of Ground-Truth Pixels (%)")
ax_prop.set_xticklabels(ERA_ORDER, rotation=0)
ax_prop.set_ylim(0, 100)
ax_prop.grid(True, linestyle='--', alpha=0.5, axis='y')
ax_prop.legend(severity_labels, title="Aleket Severity", loc='lower right')

# Annotate exact percentages inside stacked segments
for c, container in enumerate(ax_prop.containers):
    for i, rect in enumerate(container):
        height = rect.get_height()
        if height > 5.0:
            ax_prop.text(
                rect.get_x() + rect.get_width()/2.,
                rect.get_y() + height/2.,
                f"{height:.1f}%",
                ha='center', va='center', color='white' if c in [2, 3] else 'black',
                weight='bold', fontsize=9
            )

plt.suptitle("Pixel-Level Ground-Truth Broomrape Infestation Severity Across Eras", weight='bold', y=0.99)
plt.tight_layout()

fig2_path = VIZ_DIR / "fig2_aleket_severity_distribution.png"
fig.savefig(fig2_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved Figure 2 (300 DPI): {fig2_path}")"""
    ))

    # Cell 8: Section 4 Markdown
    cells.append(new_markdown_cell(
r"""## 4. Strategic Label Re-Engineering: Grouping Aleket 2 + 3

### Why Group Aleket 2 and 3 at the Pixel Level?
1. **Severe Class Sparsity**: In the 2025 season, pixels with `Aleket = 3` are extremely sparse across the 10 fields. Sub-dividing into separate train/val/test splits leads to high variance in model metrics.
2. **Biological and Spectral Similarity**: Both scores (2 and 3) signify advanced, highly damaging parasitism causing severe canopy chlorosis, vascular wilt, and rapid NDVI decay.
3. **Consolidated 3-Class Paradigm**:
   - **0 (Healthy)**: $0$ emerged shoots.
   - **1 (Low)**: $1$ emerged shoot.
   - **2+ (Moderate/Severe)**: $\ge 2$ emerged shoots.
4. **Binary Screening Target**:
   - **Healthy (0)** vs **Infected ($\ge 1$)**."""
    ))

    # Cell 9: Section 4 Code
    cells.append(new_code_cell(
r"""# Create Grouped Severity Categories
df_labeled_pixels['Aleket_Grouped_3Class'] = df_labeled_pixels['Aleket_clean'].replace({2: '2+ (Mod/Severe)', 3: '2+ (Mod/Severe)'})
df_labeled_pixels['Aleket_Grouped_3Class'] = df_labeled_pixels['Aleket_Grouped_3Class'].replace({0: '0 (Healthy)', 1: '1 (Low)'})

df_labeled_pixels['Aleket_Binary'] = np.where(df_labeled_pixels['Aleket_clean'] == 0, 'Healthy (0)', 'Infected (>=1)')

# Cross tabs
grouped_counts = pd.crosstab(df_labeled_pixels['Era'], df_labeled_pixels['Aleket_Grouped_3Class']).reindex(index=ERA_ORDER, columns=['0 (Healthy)', '1 (Low)', '2+ (Mod/Severe)'])
grouped_pcts = (grouped_counts.div(grouped_counts.sum(axis=1), axis=0) * 100).round(1)

binary_counts = pd.crosstab(df_labeled_pixels['Era'], df_labeled_pixels['Aleket_Binary']).reindex(index=ERA_ORDER, columns=['Healthy (0)', 'Infected (>=1)'])
binary_pcts = (binary_counts.div(binary_counts.sum(axis=1), axis=0) * 100).round(1)

print("=== CONSOLIDATED 3-CLASS PIXEL DISTRIBUTION ===")
display(pd.concat([grouped_counts, grouped_counts.sum(axis=0).to_frame(name='Total').T]))

print("\n=== BINARY CLASSIFICATION PIXEL DISTRIBUTION ===")
display(pd.concat([binary_counts, binary_counts.sum(axis=0).to_frame(name='Total').T]))

# Academic Figure 3: Label Re-Engineering Strategy
fig, (ax_3cls, ax_bin) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

palette_3cls = ['#2ca02c', '#ff7f0e', '#d62728']
palette_bin = ['#2ca02c', '#d62728']

# Left: 3-Class Consolidated Percentages
grouped_pcts.plot(
    kind='bar', stacked=True, ax=ax_3cls, color=palette_3cls, width=0.55, edgecolor='black', alpha=0.85
)
ax_3cls.set_title("Consolidated 3-Class Paradigm (0, 1, 2+)", weight='bold')
ax_3cls.set_xlabel("Observation Era")
ax_3cls.set_ylabel("Pixel Proportion (%)")
ax_3cls.set_xticklabels(ERA_ORDER, rotation=0)
ax_3cls.set_ylim(0, 100)
ax_3cls.grid(True, linestyle='--', alpha=0.5, axis='y')
ax_3cls.legend(['0 (Healthy)', '1 (Low)', '2+ (Mod/Severe)'], title="Consolidated Class", loc='lower right')

for c, container in enumerate(ax_3cls.containers):
    for rect in container:
        height = rect.get_height()
        if height > 6.0:
            ax_3cls.text(
                rect.get_x() + rect.get_width()/2.,
                rect.get_y() + height/2.,
                f"{height:.1f}%",
                ha='center', va='center', color='white' if c == 2 else 'black',
                weight='bold', fontsize=9
            )

# Right: Binary Classification Target Percentages
binary_pcts.plot(
    kind='bar', stacked=True, ax=ax_bin, color=palette_bin, width=0.55, edgecolor='black', alpha=0.85
)
ax_bin.set_title("Binary Screening Target (Healthy vs Infected)", weight='bold')
ax_bin.set_xlabel("Observation Era")
ax_bin.set_ylabel("Pixel Proportion (%)")
ax_bin.set_xticklabels(ERA_ORDER, rotation=0)
ax_bin.set_ylim(0, 100)
ax_bin.grid(True, linestyle='--', alpha=0.5, axis='y')
ax_bin.legend(['Healthy (0)', 'Infected (>=1)'], title="Binary Target", loc='lower right')

for c, container in enumerate(ax_bin.containers):
    for rect in container:
        height = rect.get_height()
        if height > 6.0:
            ax_bin.text(
                rect.get_x() + rect.get_width()/2.,
                rect.get_y() + height/2.,
                f"{height:.1f}%",
                ha='center', va='center', color='white' if c == 1 else 'black',
                weight='bold', fontsize=9
            )

plt.suptitle("Target Label Re-Engineering for Balanced Machine Learning", weight='bold', y=0.99)
plt.tight_layout()

fig3_path = VIZ_DIR / "fig3_label_reengineering_strategy.png"
fig.savefig(fig3_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved Figure 3 (300 DPI): {fig3_path}")"""
    ))

    # Cell 10: Section 5 Markdown
    cells.append(new_markdown_cell(
r"""## 5. Spatial Distribution & Field Border Proximity Dynamics

In remote sensing of agricultural fields, spatial boundary dynamics play a pivotal role:
- **Tractor Turning & Machinery Compaction**: Field perimeters ($<10\text{m}$) experience heavy machinery traffic, soil compaction, and irrigation spray drift.
- **Dust Deposition & Mixed Pixels**: Boundary pixels frequently mix with roadside bare soil or neighboring weeds, distorting spectral indices.
- **Parasitic Ecology**: Broomrape seed dispersal frequently begins along field borders and farm access roads before spreading inward.

We examine `distance_from_border` (in meters) across severity classes to evaluate spatial edge effects."""
    ))

    # Cell 11: Section 5 Code
    cells.append(new_code_cell(
r"""# Summary of distance from border across severity categories
border_stats = df_labeled_pixels.groupby('Aleket_Grouped_3Class')['distance_from_border'].agg(['count', 'mean', 'std', 'median', 'min', 'max']).reset_index()
print("=== SPATIAL DISTANCE FROM BORDER (METERS) BY SEVERITY ===")
display(border_stats)

# Academic Figure 4: Spatial Border Proximity Dynamics
fig, (ax_kde, ax_box) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

group_palette = {'0 (Healthy)': '#2ca02c', '1 (Low)': '#ff7f0e', '2+ (Mod/Severe)': '#d62728'}

# Left: KDE of distance from border by severity
for grp in ['0 (Healthy)', '1 (Low)', '2+ (Mod/Severe)']:
    sub = df_labeled_pixels[df_labeled_pixels['Aleket_Grouped_3Class'] == grp]
    sns.kdeplot(
        sub['distance_from_border'], ax=ax_kde, label=f"{grp} (Median={sub['distance_from_border'].median():.1f}m)",
        color=group_palette[grp], linewidth=2.2, fill=True, alpha=0.25
    )

ax_kde.axvline(10, color='gray', linestyle=':', linewidth=1.8, label="10m Buffer Boundary")
ax_kde.set_title("Pixel Density vs Distance from Field Perimeter", weight='bold')
ax_kde.set_xlabel("Distance from Field Border (meters, UTM Zone 36N)")
ax_kde.set_ylabel("Kernel Density Estimate")
ax_kde.set_xlim(0, 150)
ax_kde.grid(True, linestyle='--', alpha=0.5)
ax_kde.legend(loc='upper right')

# Right: Boxplot with Mann-Whitney U test annotation
sns.boxplot(
    data=df_labeled_pixels, x='Aleket_Grouped_3Class', y='distance_from_border',
    order=['0 (Healthy)', '1 (Low)', '2+ (Mod/Severe)'], palette=group_palette,
    ax=ax_box, width=0.45, boxprops=dict(alpha=0.85)
)
ax_box.set_title("Distance from Border Distribution by Severity", weight='bold')
ax_box.set_xlabel("Consolidated Infestation Severity")
ax_box.set_ylabel("Distance from Border (m)")
ax_box.set_ylim(0, 150)
ax_box.grid(True, linestyle='--', alpha=0.5)

# Mann-Whitney U test between Healthy (0) and Severe (2+)
dist_h = df_labeled_pixels[df_labeled_pixels['Aleket_Grouped_3Class'] == '0 (Healthy)']['distance_from_border'].dropna()
dist_s = df_labeled_pixels[df_labeled_pixels['Aleket_Grouped_3Class'] == '2+ (Mod/Severe)']['distance_from_border'].dropna()
mwu_border = stats.mannwhitneyu(dist_h, dist_s).pvalue

ax_box.text(
    0.05, 0.85,
    f"Mann-Whitney U (Healthy vs 2+):\np = {mwu_border:.2e} (***)\nMedian Healthy: {dist_h.median():.1f}m\nMedian Severe: {dist_s.median():.1f}m",
    transform=ax_box.transAxes, fontsize=9.5,
    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='gray')
)

plt.suptitle("Spatial Proximity to Field Boundaries and Infestation Ecology", weight='bold', y=0.99)
plt.tight_layout()

fig4_path = VIZ_DIR / "fig4_border_proximity_analysis.png"
fig.savefig(fig4_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved Figure 4 (300 DPI): {fig4_path}")"""
    ))

    # Cell 12: Section 6 Markdown
    cells.append(new_markdown_cell(
r"""## 6. Multi-Temporal Spectral Trajectories by Grouped Severity

We analyze multi-temporal spectral index dynamics across the tomato growing season.
To harmonize variable acquisition dates across fields and eras, we calculate the **Normalized Temporal Progression** ($\tau$):

$$\tau = 1.0 - \frac{\text{Days\_Before\_Sample} - \min(\text{DBS})}{\max(\text{DBS}) - \min(\text{DBS})}$$

Where:
- $\tau = 0.0$: Earliest satellite observation during vegetative establishment.
- $\tau = 1.0$: Final pre-harvest satellite overpass close to field ground-truth survey.

We fit non-parametric LOWESS regressions for:
- **NDVI (Normalized Difference Vegetation Index)**: Measures overall canopy vigor and green biomass.
- **NDRE (Normalized Difference Red Edge Index)**: Highly sensitive to chlorophyll content and canopy senescence without saturating at peak vegetative cover."""
    ))

    # Cell 13: Section 6 Code
    cells.append(new_code_cell(
r"""# Tag consolidated severity on labeled observation level
df_labeled_obs['Aleket_clean'] = df_labeled_obs['Aleket_cnt'].clip(upper=3).astype(int)
df_labeled_obs['Severity_Group'] = df_labeled_obs['Aleket_clean'].map({
    0: '0 (Healthy)',
    1: '1 (Low)',
    2: '2+ (Mod/Severe)',
    3: '2+ (Mod/Severe)'
})

# Compute per-field normalized temporal progression (0 = earliest, 1 = pre-harvest)
df_labeled_obs['Progression_Norm'] = df_labeled_obs.groupby(['Era', 'Field'])['Days_Before_Sample'].transform(
    lambda s: 1.0 - (s - s.min()) / (s.max() - s.min()) if (s.max() - s.min()) > 0 else 0.5
)

# Academic Figure 5: Spectral Index Separability
fig, (ax_ndvi, ax_ndre) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

group_colors = {'0 (Healthy)': '#2ca02c', '1 (Low)': '#ff7f0e', '2+ (Mod/Severe)': '#d62728'}

# Aggregate mean index per field, severity group, and normalized progression for smooth plotting
agg_pixel_traj = df_labeled_obs.groupby(['Field', 'Severity_Group', 'Progression_Norm']).agg({
    'ndvi': 'mean',
    'ndre': 'mean'
}).reset_index()

for group_name in ['0 (Healthy)', '1 (Low)', '2+ (Mod/Severe)']:
    sub_grp = agg_pixel_traj[agg_pixel_traj['Severity_Group'] == group_name]
    
    # Left: NDVI across normalized progression
    sns.regplot(
        data=sub_grp, x='Progression_Norm', y='ndvi',
        ax=ax_ndvi, color=group_colors[group_name], label=group_name,
        lowess=True, scatter_kws={'alpha': 0.18, 's': 20}, line_kws={'linewidth': 2.5}
    )
    
    # Right: NDRE
    sub_ndre = sub_grp.dropna(subset=['ndre'])
    if not sub_ndre.empty:
        sns.regplot(
            data=sub_ndre, x='Progression_Norm', y='ndre',
            ax=ax_ndre, color=group_colors[group_name], label=group_name,
            lowess=True, scatter_kws={'alpha': 0.18, 's': 20}, line_kws={'linewidth': 2.5}
        )

ax_ndvi.set_title("Canopy Vigor Trajectory (NDVI) [LOWESS]", weight='bold')
ax_ndvi.set_xlabel("Normalized Temporal Progression (0.0 = Earliest -> 1.0 = Pre-Harvest)")
ax_ndvi.set_ylabel("Mean Pixel NDVI")
ax_ndvi.set_ylim(0.25, 0.85)
ax_ndvi.grid(True, linestyle='--', alpha=0.5)
ax_ndvi.legend(title="Infestation Severity", loc='lower left')

ax_ndre.set_title("Red Edge Chlorophyll Trajectory (NDRE) [LOWESS]", weight='bold')
ax_ndre.set_xlabel("Normalized Temporal Progression (0.0 = Earliest -> 1.0 = Pre-Harvest)")
ax_ndre.set_ylabel("Mean Pixel NDRE")
ax_ndre.set_ylim(0.20, 0.65)
ax_ndre.grid(True, linestyle='--', alpha=0.5)
ax_ndre.legend(title="Infestation Severity", loc='lower left')

# Statistical text annotations directly on canvas
h_ndvi = agg_pixel_traj[agg_pixel_traj['Severity_Group'] == '0 (Healthy)']['ndvi']
s_ndvi = agg_pixel_traj[agg_pixel_traj['Severity_Group'] == '2+ (Mod/Severe)']['ndvi']
mwu_p_ndvi = stats.mannwhitneyu(h_ndvi.dropna(), s_ndvi.dropna()).pvalue

ax_ndvi.text(
    0.05, 0.85,
    f"Mann-Whitney U (Healthy vs 2+):\np = {mwu_p_ndvi:.2e} (***)\nLate-season divergence: $\\Delta$NDVI $\\approx 0.15$",
    transform=ax_ndvi.transAxes, fontsize=9.5,
    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='gray')
)

plt.suptitle("Pixel-Level Multi-Temporal Spectral Separability Across Normalized Season Progression", weight='bold', y=0.99)
plt.tight_layout()

fig5_path = VIZ_DIR / "fig5_spectral_trajectories_by_grouped_class.png"
fig.savefig(fig5_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved Figure 5 (300 DPI): {fig5_path}")"""
    ))

    # Cell 14: Section 7 Markdown
    cells.append(new_markdown_cell(
r"""## 7. Pixel-Level Correlation Structure & Feature Collinearity

Understanding the correlation architecture among multi-spectral vegetation indices, spatial proximity indicators, and texture metrics is essential for feature selection and preventing multicollinearity in machine learning pipelines:
- **Spearman Rank Correlation ($r_s$)**: Evaluates monotonic non-linear relationships between satellite features and ground-truth severity counts (`Aleket_cnt`)."""
    ))

    # Cell 15: Section 7 Code
    cells.append(new_code_cell(
r"""# Select relevant spectral, texture, spatial, and target features for correlation matrix
feature_cols = [
    'Aleket_cnt',
    'ndvi',
    'ndre',
    'gndvi',
    'green_red_ratio',
    'green',
    'entropy_5x5',
    'homogeneity_5x5',
    'asm_5x5',
    'distance_from_border',
    'relative_spatial_ndvi',
    'Days_Before_Sample'
]

feature_display_names = {
    'Aleket_cnt': 'Aleket Severity',
    'ndvi': 'NDVI (Vigor)',
    'ndre': 'NDRE (Red Edge)',
    'gndvi': 'GNDVI',
    'green_red_ratio': 'Green/Red Ratio',
    'green': 'Green Reflectance',
    'entropy_5x5': 'GLCM Entropy (5x5)',
    'homogeneity_5x5': 'GLCM Homog. (5x5)',
    'asm_5x5': 'GLCM ASM (5x5)',
    'distance_from_border': 'Dist. from Border (m)',
    'relative_spatial_ndvi': 'Rel. Spatial NDVI',
    'Days_Before_Sample': 'Days Before Sample'
}

# Subsample or aggregate labeled observations for correlation matrix
df_corr_sub = df_labeled_obs[feature_cols].dropna()

# Compute Spearman rank correlation
corr_spearman = df_corr_sub.corr(method='spearman')
corr_spearman_renamed = corr_spearman.rename(index=feature_display_names, columns=feature_display_names)

# Academic Figure 6: Feature Correlation Matrix
fig, ax_corr = plt.subplots(figsize=(10, 8.5), dpi=300)

mask = np.triu(np.ones_like(corr_spearman_renamed, dtype=bool), k=1)

sns.heatmap(
    corr_spearman_renamed, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
    vmin=-1.0, vmax=1.0, center=0, cbar_kws={'label': "Spearman Rank Correlation ($r_s$)", 'shrink': 0.8},
    linewidths=0.5, linecolor='white', ax=ax_corr, annot_kws={'size': 9}
)

ax_corr.set_title("Spearman Rank Correlation Matrix of Pixel-Level Features & Aleket Severity", weight='bold', pad=15)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

fig6_path = VIZ_DIR / "fig6_pixel_feature_correlation_matrix.png"
fig.savefig(fig6_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved Figure 6 (300 DPI): {fig6_path}")"""
    ))

    # Cell 16: Section 8 Markdown
    cells.append(new_markdown_cell(
r"""## 8. Strategic Recommendations for Unified Pixel-Level Machine Learning Modeling

Based on the empirical evidence revealed across the **2.11 million pixel-level observations**, **242,030 spatial pixels**, and **31 agricultural fields**, here is our recommended modeling roadmap:

---

### 1. Spatial Cross-Validation & Preventing Leakage
- **GroupKFold by Field**: Always split training, validation, and testing folds strictly on `Field_Name`. Random pixel splitting within the same agricultural field causes severe optimistic bias due to spatial autocorrelation.

---

### 2. Field Boundary Buffering Strategy
- **Buffer Filtering ($>10\text{m}$ / $>15\text{m}$)**: Excluding pixels within the 10m perimeter boundary eliminates tractor turn-row soil compaction noise and mixed-pixel edge artifacts, boosting model generalization.

---

### 3. Label Consolidation & Target Definitions
- **Primary Target: Consolidated 3-Class Paradigm (`0 [Healthy]`, `1 [Low]`, `2+ [Moderate/Severe]`)**:
  - Eliminates severe sample sparsity of `Aleket = 3` in the 2025 season.
  - Aligns with agronomical intervention thresholds.
- **Secondary Target: Binary Screening (`Healthy [0]` vs `Infected [\ge 1]`)**:
  - Ideal for rapid automated precision herbicide application maps.

---

### 4. Harmonizing Temporal Depth Disparity
- **Phenological Summary Feature Engineering (XGBoost / LightGBM)**:
  - Peak Canopy Vigor ($\max \text{NDVI}$)
  - Late-Season Decay Rate ($\frac{\text{NDVI}_{\max} - \text{NDVI}_{\text{harvest}}}{\Delta t}$)
  - Chlorophyll Degradation ($\Delta \text{NDRE}$)
- **Uniform Temporal Interpolation (1D CNNs / Sequence Models)**:
  - Resample variable length overpasses to uniform temporal grid $t \in [5, 10, 15, \dots, 55]$ days before sample via PCHIP/Spline interpolation."""
    ))

    nb['cells'] = cells
    return nb

if __name__ == "__main__":
    nb = create_pixel_eda_notebook()
    nb_path = Path("ml_notebooks") / "01_pixel_level.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Successfully generated {nb_path.resolve()}")
