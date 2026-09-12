"""
Global Spatio-Temporal Analysis Script (Field & Pixel Level)

This script performs global longitudinal spatio-temporal trajectory analysis across 
monitored crop fields (both historical 2010-2012 datasets and 2025 datasets). It 
contrasts healthy (Aleket = 0) vs infected (Aleket > 0) populations for:
1. Field-Level NDVI & GLCM Entropy / Homogeneity
2. Pixel-Level NDVI & GLCM Entropy (5x5) / Homogeneity (5x5 & 15x15)

Academic Visualization Standards:
- DPI: 300 DPI (PNG format)
- Palette: Soft Green (#2CA02C) for Healthy (0), Dark Red (#D62728) for Infected (> 0)
- Statistical Annotations: Mann-Whitney U test p-value, Spearman rank correlation (r_s), sample size (n/N)
- Layout Hygiene: plt.tight_layout(), explicit font sizes via plt.rc
- Scientific Reproducibility: Random seed np.random.seed(42), pathlib.Path, schema assertions
"""

import os
import glob
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

# Set strict random seed for reproducibility
np.random.seed(42)

# Configure global academic plotting standards
plt.rc('font', family='sans-serif', size=11)
plt.rc('axes', titlesize=14, labelsize=12)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)
plt.rc('legend', fontsize=10.5)

# Define directories using pathlib
BASE_DIR: Path = Path(__file__).parent.resolve()
DATASETS_DIR: Path = BASE_DIR / "datasets"
FIELD_HIST_DIR: Path = DATASETS_DIR / "historical" / "sample_level"
FIELD_2025_DIR: Path = DATASETS_DIR / "2025" / "sample_level"
PIXEL_HIST_DIR: Path = DATASETS_DIR / "historical" / "pixel_level"
PIXEL_2025_DIR: Path = DATASETS_DIR / "2025" / "pixel_level"

OUT_HIST_DIR: Path = BASE_DIR / "visualizations_global_trends"
OUT_2025_DIR: Path = BASE_DIR / "visualizations_global_trends_2025"

OUT_HIST_DIR.mkdir(parents=True, exist_ok=True)
OUT_2025_DIR.mkdir(parents=True, exist_ok=True)

# Color Palette for Healthy vs Infected
PALETTE: Dict[str, str] = {
    'Healthy (Aleket = 0)': '#2CA02C',
    'Infected (Aleket > 0)': '#D62728'
}


def load_and_aggregate_spatiotemporal_data(
    input_dir: Path,
    file_pattern: str,
    feature_cols: List[str],
    is_pixel: bool = False
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads temporal CSV datasets from specified directory, validates schema assertions,
    classifies Healthy vs Infected, and aggregates mean feature values per Field, Status,
    and Days_Before_Sample.

    Parameters
    ----------
    input_dir : Path
        Path to input CSV directory.
    file_pattern : str
        Glob pattern for matching files (e.g. '*.csv').
    feature_cols : List[str]
        List of feature columns to extract and aggregate.
    is_pixel : bool, optional
        Whether the input dataset is at pixel level. Default is False.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Aggregated dataframe containing field-level trajectories and statistical metadata dictionary.
    """
    files = list(input_dir.glob(file_pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files found matching {file_pattern} in {input_dir}")

    all_data: List[pd.DataFrame] = []
    required_schema = ['Aleket_cnt', 'Days_Before_Sample'] + feature_cols

    for f in files:
        if is_pixel:
            field_name = f.name.replace("_pixel_features.csv", "")
        else:
            field_name = f.name.split(" — ")[-1].replace("_long_features.csv", "").replace(".csv", "")

        df = pd.read_csv(f)

        # Tabular schema assertions
        for col in required_schema:
            assert col in df.columns, f"Missing required column '{col}' in file {f.name}"

        # Clean missing values and filter valid Aleket count range
        df = df.dropna(subset=required_schema).copy()
        df = df[df['Aleket_cnt'].isin([0, 1, 2, 3, 4, 5])].copy()
        if df.empty:
            continue

        df['Field'] = field_name
        all_data.append(df)

    if not all_data:
        raise ValueError(f"No valid data extracted from {input_dir}")

    master_df = pd.concat(all_data, ignore_index=True)

    # Binary Classification
    master_df['Status'] = np.where(
        master_df['Aleket_cnt'] == 0,
        'Healthy (Aleket = 0)',
        'Infected (Aleket > 0)'
    )

    # Group by Field, Status, and Days_Before_Sample to compute field-level means per status
    agg_dict = {col: 'mean' for col in feature_cols}
    agg_df = master_df.groupby(['Field', 'Status', 'Days_Before_Sample']).agg(agg_dict).reset_index()

    # Compute Statistical Annotations
    healthy_sub = agg_df[agg_df['Status'] == 'Healthy (Aleket = 0)']
    infected_sub = agg_df[agg_df['Status'] == 'Infected (Aleket > 0)']

    stats_meta: Dict[str, Any] = {
        'n_fields': master_df['Field'].nunique(),
        'n_total_records': len(master_df),
        'n_healthy_agg': len(healthy_sub),
        'n_infected_agg': len(infected_sub),
        'metrics': {}
    }

    for col in feature_cols:
        h_vals = healthy_sub[col].dropna()
        i_vals = infected_sub[col].dropna()

        if len(h_vals) > 0 and len(i_vals) > 0:
            mwu_stat, mwu_p = stats.mannwhitneyu(h_vals, i_vals, alternative='two-sided')
            rs_h, p_h = stats.spearmanr(healthy_sub['Days_Before_Sample'], healthy_sub[col])
            rs_i, p_i = stats.spearmanr(infected_sub['Days_Before_Sample'], infected_sub[col])
        else:
            mwu_p, rs_h, rs_i = np.nan, np.nan, np.nan

        stats_meta['metrics'][col] = {
            'mwu_p': mwu_p,
            'rs_healthy': rs_h,
            'rs_infected': rs_i
        }

    return agg_df, stats_meta


def plot_dual_spaghetti_loess(
    agg_df: pd.DataFrame,
    stats_meta: Dict[str, Any],
    col_left: str,
    col_right: str,
    title_left: str,
    title_right: str,
    ylabel_left: str,
    ylabel_right: str,
    suptitle: str,
    out_path: Path,
    is_pixel: bool = False
) -> Path:
    """
    Renders academic high-resolution dual-panel spaghetti plots with LOESS smoothed 
    global trendlines and statistical annotations.

    Parameters
    ----------
    agg_df : pd.DataFrame
        Aggregated dataframe containing trajectory data.
    stats_meta : Dict[str, Any]
        Statistical metadata dictionary.
    col_left : str
        Column name for left panel metric.
    col_right : str
        Column name for right panel metric.
    title_left : str
        Title for left panel.
    title_right : str
        Title for right panel.
    ylabel_left : str
        Y-axis label for left panel.
    ylabel_right : str
        Y-axis label for right panel.
    suptitle : str
        Main figure title.
    out_path : Path
        Path to save generated PNG artifact.
    is_pixel : bool, optional
        Whether the data represents pixel level analysis. Default is False.

    Returns
    -------
    Path
        Path to the saved PNG image file.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    metrics_cfg = [
        {'col': col_left, 'ax': axes[0], 'title': title_left, 'ylabel': ylabel_left},
        {'col': col_right, 'ax': axes[1], 'title': title_right, 'ylabel': ylabel_right}
    ]

    for cfg in metrics_cfg:
        ax = cfg['ax']
        col = cfg['col']

        for status, color in PALETTE.items():
            subset = agg_df[(agg_df['Status'] == status) & (agg_df[col].notna())]
            if subset.empty:
                continue

            # Spaghetti lines (individual field trajectories)
            sns.lineplot(
                data=subset,
                x='Days_Before_Sample',
                y=col,
                units='Field',
                estimator=None,
                color=color,
                alpha=0.20,
                linewidth=1.5,
                ax=ax
            )

            # LOESS smoothed global trendline
            sns.regplot(
                data=subset,
                x='Days_Before_Sample',
                y=col,
                scatter=False,
                lowess=True,
                color=color,
                line_kws={'linewidth': 4, 'solid_capstyle': 'round'},
                ax=ax
            )

        ax.set_title(cfg['title'], fontsize=15, fontweight='bold', pad=15)
        ax.set_xlabel("Days Before Sampling (Chronological →)", fontsize=13)
        ax.set_ylabel(cfg['ylabel'], fontsize=13)
        ax.grid(True, linestyle=':', alpha=0.7)

        # Reverse X-axis so time flows chronologically (e.g., 50 days down to 0 days)
        current_xlim = ax.get_xlim()
        if current_xlim[0] < current_xlim[1]:
            ax.set_xlim(current_xlim[1], current_xlim[0])

        # Statistical Annotations
        m_meta = stats_meta['metrics'].get(col, {})
        p_val = m_meta.get('mwu_p', np.nan)
        p_str = "p < 0.001" if (not np.isnan(p_val) and p_val < 0.001) else (f"p = {p_val:.3f}" if not np.isnan(p_val) else "N/A")
        rs_h = m_meta.get('rs_healthy', np.nan)
        rs_i = m_meta.get('rs_infected', np.nan)

        rec_label = "Pixels" if is_pixel else "Records"
        stats_text = (
            f"Statistical Annotations:\n"
            f"• Mann-Whitney U: {p_str}\n"
            f"• Spearman $r_s$ (Healthy): {rs_h:.2f}\n"
            f"• Spearman $r_s$ (Infected): {rs_i:.2f}\n"
            f"• Sample Size: $N_{{fields}}={stats_meta['n_fields']}$, $N_{{{rec_label}}}={stats_meta['n_total_records']:,}$"
        )

        ax.text(
            0.04, 0.05, stats_text,
            transform=ax.transAxes, fontsize=10, verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray')
        )

    # Legend
    custom_lines = [
        Line2D([0], [0], color=PALETTE['Healthy (Aleket = 0)'], lw=4),
        Line2D([0], [0], color=PALETTE['Infected (Aleket > 0)'], lw=4),
        Line2D([0], [0], color='#7F7F7F', lw=1.5, alpha=0.5)
    ]
    axes[0].legend(
        custom_lines,
        ['Global Healthy Trend', 'Global Infected Trend', 'Individual Field Trajectory'],
        loc='upper left', fontsize=11, framealpha=0.9
    )

    if axes[1].get_legend():
        axes[1].get_legend().remove()

    plt.suptitle(suptitle, fontsize=18, fontweight='bold', y=1.03)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()

    print(f"Generated Figure: {out_path}")
    return out_path


def main() -> None:
    print("================================================================================")
    print("RUNNING GLOBAL SPATIO-TEMPORAL ANALYSIS (FIELD & PIXEL LEVEL)")
    print("================================================================================")

    # 1. Field-Level Historical Spatio-Temporal Analysis (NDVI + GLCM Entropy)
    print("\n[1/4] Processing Field-Level Historical Datasets...")
    agg_field_hist, stats_field_hist = load_and_aggregate_spatiotemporal_data(
        input_dir=FIELD_HIST_DIR,
        file_pattern="*_long_features.csv",
        feature_cols=['ndvi', 'entropy', 'homogeneity'],
        is_pixel=False
    )

    plot_dual_spaghetti_loess(
        agg_df=agg_field_hist,
        stats_meta=stats_field_hist,
        col_left='ndvi',
        col_right='entropy',
        title_left='Global Vigor Trajectory (NDVI)',
        title_right='Global Structural Trajectory (GLCM Entropy)',
        ylabel_left='Mean NDVI per Field',
        ylabel_right='Mean GLCM Entropy per Field',
        suptitle='Global Field-Level Spatio-Temporal Analysis (LOESS Smoothing)',
        out_path=OUT_HIST_DIR / "global_spaghetti_loess_trends.png",
        is_pixel=False
    )

    plot_dual_spaghetti_loess(
        agg_df=agg_field_hist,
        stats_meta=stats_field_hist,
        col_left='ndvi',
        col_right='homogeneity',
        title_left='Global Vigor Trajectory (NDVI)',
        title_right='Global Structural Trajectory (GLCM Homogeneity)',
        ylabel_left='Mean NDVI per Field',
        ylabel_right='Mean GLCM Homogeneity per Field',
        suptitle='Global Field-Level Spatio-Temporal Analysis (NDVI & GLCM Homogeneity)',
        out_path=OUT_HIST_DIR / "global_spaghetti_loess_ndvi_homo.png",
        is_pixel=False
    )

    # 2. Field-Level 2025 Spatio-Temporal Analysis
    print("\n[2/4] Processing Field-Level 2025 Datasets...")
    agg_field_2025, stats_field_2025 = load_and_aggregate_spatiotemporal_data(
        input_dir=FIELD_2025_DIR,
        file_pattern="*_long_features.csv",
        feature_cols=['ndvi', 'entropy', 'homogeneity'],
        is_pixel=False
    )

    plot_dual_spaghetti_loess(
        agg_df=agg_field_2025,
        stats_meta=stats_field_2025,
        col_left='ndvi',
        col_right='entropy',
        title_left='2025 Global Vigor Trajectory (NDVI)',
        title_right='2025 Global Structural Trajectory (GLCM Entropy)',
        ylabel_left='Mean NDVI per Field',
        ylabel_right='Mean GLCM Entropy per Field',
        suptitle='2025 Global Field-Level Spatio-Temporal Analysis (LOESS Smoothing)',
        out_path=OUT_2025_DIR / "global_spaghetti_loess_ndvi_entropy_2025.png",
        is_pixel=False
    )

    # 3. Pixel-Level Historical Spatio-Temporal Analysis
    print("\n[3/4] Processing Pixel-Level Historical Datasets...")
    agg_pixel_hist, stats_pixel_hist = load_and_aggregate_spatiotemporal_data(
        input_dir=PIXEL_HIST_DIR,
        file_pattern="*_pixel_features.csv",
        feature_cols=['ndvi', 'entropy_5x5', 'homogeneity_5x5', 'entropy_15x15', 'homogeneity_15x15'],
        is_pixel=True
    )

    plot_dual_spaghetti_loess(
        agg_df=agg_pixel_hist,
        stats_meta=stats_pixel_hist,
        col_left='ndvi',
        col_right='entropy_5x5',
        title_left='Pixel Global Vigor Trajectory (NDVI)',
        title_right='Pixel Global Structural Trajectory (GLCM Entropy 5x5)',
        ylabel_left='Mean Pixel NDVI per Field',
        ylabel_right='Mean Pixel GLCM Entropy (5x5) per Field',
        suptitle='Pixel-Level Global Spatio-Temporal Analysis: NDVI & GLCM Entropy',
        out_path=OUT_HIST_DIR / "pixel_global_spaghetti_loess_ndvi_entropy.png",
        is_pixel=True
    )

    plot_dual_spaghetti_loess(
        agg_df=agg_pixel_hist,
        stats_meta=stats_pixel_hist,
        col_left='ndvi',
        col_right='homogeneity_5x5',
        title_left='Pixel Global Vigor Trajectory (NDVI)',
        title_right='Pixel Global Structural Trajectory (GLCM Homogeneity 5x5)',
        ylabel_left='Mean Pixel NDVI per Field',
        ylabel_right='Mean Pixel GLCM Homogeneity (5x5) per Field',
        suptitle='Pixel-Level Global Spatio-Temporal Analysis: NDVI & GLCM Homogeneity',
        out_path=OUT_HIST_DIR / "pixel_global_spaghetti_loess_ndvi_homo.png",
        is_pixel=True
    )

    # 4. Pixel-Level 2025 & All Combined Spatio-Temporal Analysis
    print("\n[4/4] Processing Pixel-Level 2025 & Combined Datasets...")
    agg_pixel_2025, stats_pixel_2025 = load_and_aggregate_spatiotemporal_data(
        input_dir=PIXEL_2025_DIR,
        file_pattern="*_pixel_features.csv",
        feature_cols=['ndvi', 'entropy_5x5', 'homogeneity_5x5', 'entropy_15x15', 'homogeneity_15x15'],
        is_pixel=True
    )

    plot_dual_spaghetti_loess(
        agg_df=agg_pixel_2025,
        stats_meta=stats_pixel_2025,
        col_left='ndvi',
        col_right='entropy_5x5',
        title_left='2025 Pixel Global Vigor Trajectory (NDVI)',
        title_right='2025 Pixel Global Structural Trajectory (GLCM Entropy 5x5)',
        ylabel_left='Mean Pixel NDVI per Field',
        ylabel_right='Mean Pixel GLCM Entropy (5x5) per Field',
        suptitle='2025 Pixel-Level Global Spatio-Temporal Analysis: NDVI & GLCM Entropy',
        out_path=OUT_2025_DIR / "pixel_global_spaghetti_loess_ndvi_entropy_2025.png",
        is_pixel=True
    )

    plot_dual_spaghetti_loess(
        agg_df=agg_pixel_2025,
        stats_meta=stats_pixel_2025,
        col_left='ndvi',
        col_right='homogeneity_5x5',
        title_left='2025 Pixel Global Vigor Trajectory (NDVI)',
        title_right='2025 Pixel Global Structural Trajectory (GLCM Homogeneity 5x5)',
        ylabel_left='Mean Pixel NDVI per Field',
        ylabel_right='Mean Pixel GLCM Homogeneity (5x5) per Field',
        suptitle='2025 Pixel-Level Global Spatio-Temporal Analysis: NDVI & GLCM Homogeneity',
        out_path=OUT_2025_DIR / "pixel_global_spaghetti_loess_ndvi_homo_2025.png",
        is_pixel=True
    )

    # Combined All Fields (Historical + 2025 Pixel Datasets)
    combined_agg_df = pd.concat([agg_pixel_hist, agg_pixel_2025], ignore_index=True)
    combined_stats_meta = {
        'n_fields': stats_pixel_hist['n_fields'] + stats_pixel_2025['n_fields'],
        'n_total_records': stats_pixel_hist['n_total_records'] + stats_pixel_2025['n_total_records'],
        'metrics': stats_pixel_hist['metrics']
    }

    plot_dual_spaghetti_loess(
        agg_df=combined_agg_df,
        stats_meta=combined_stats_meta,
        col_left='ndvi',
        col_right='entropy_5x5',
        title_left='All Fields Pixel Vigor Trajectory (NDVI)',
        title_right='All Fields Pixel Structural Trajectory (GLCM Entropy 5x5)',
        ylabel_left='Mean Pixel NDVI per Field',
        ylabel_right='Mean Pixel GLCM Entropy (5x5) per Field',
        suptitle='Combined All-Fields Pixel-Level Spatio-Temporal Analysis (NDVI & GLCM Entropy)',
        out_path=OUT_HIST_DIR / "pixel_combined_global_spaghetti_loess_ndvi_entropy.png",
        is_pixel=True
    )

    print("\n================================================================================")
    print("ALL GLOBAL SPATIO-TEMPORAL ANALYSES COMPLETED SUCCESSFULLY!")
    print("================================================================================")


if __name__ == "__main__":
    main()
