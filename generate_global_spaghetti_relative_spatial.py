import os
import glob
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from pathlib import Path
from typing import Tuple, Dict, Any

# Define strict random seed for reproducibility
np.random.seed(42)

# Set academic visualization standards
plt.rc('font', size=11)
plt.rc('axes', titlesize=13, labelsize=12)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)
plt.rc('legend', fontsize=10.5)

def load_and_aggregate_pixel_data(
    input_dir: Path
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads pixel-level temporal datasets, validates schema assertions,
    and aggregates mean relative spatial and temporal NDVI per Field, Status, and Days_Before_Sample.

    Parameters
    ----------
    input_dir : Path
        Path to the directory containing pixel CSV files.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Aggregated dataframe and statistical metadata dictionary.
    """
    files = list(input_dir.glob("*_pixel_features.csv"))
    if not files:
        raise FileNotFoundError(f"No pixel feature CSV files found in {input_dir}")

    all_data = []
    req_cols = ['relative_spatial_ndvi', 'relative_temporal_ndvi', 'Aleket_cnt', 'Days_Before_Sample']

    for f in files:
        field_name = f.name.replace("_pixel_features.csv", "")
        df = pd.read_csv(f)
        
        # Schema assertions
        assert 'Aleket_cnt' in df.columns, f"Missing 'Aleket_cnt' in {f.name}"
        assert 'relative_spatial_ndvi' in df.columns, f"Missing 'relative_spatial_ndvi' in {f.name}"
        
        df = df.dropna(subset=req_cols)
        df = df[df['Aleket_cnt'].isin([0, 1, 2, 3])].copy()
        if df.empty:
            continue
            
        df['Field'] = field_name
        all_data.append(df)

    if not all_data:
        raise ValueError("No valid data loaded from pixel files.")

    master_df = pd.concat(all_data, ignore_index=True)
    
    # Binary Classification (Healthy vs Infected)
    master_df['Status'] = np.where(
        master_df['Aleket_cnt'] == 0, 
        'Healthy (Aleket = 0)', 
        'Infected (Aleket > 0)'
    )

    # Aggregate Data (Average per Field, per Status, per Time Step)
    agg_df = master_df.groupby(['Field', 'Status', 'Days_Before_Sample']).agg({
        'relative_spatial_ndvi': 'mean',
        'relative_temporal_ndvi': 'mean'
    }).reset_index()

    # Compute Statistical Annotations
    healthy_spatial = agg_df[agg_df['Status'] == 'Healthy (Aleket = 0)']['relative_spatial_ndvi']
    infected_spatial = agg_df[agg_df['Status'] == 'Infected (Aleket > 0)']['relative_spatial_ndvi']
    mwu_stat_sp, mwu_p_sp = stats.mannwhitneyu(healthy_spatial, infected_spatial, alternative='two-sided')
    rs_h_sp, p_h_sp = stats.spearmanr(agg_df[agg_df['Status'] == 'Healthy (Aleket = 0)']['Days_Before_Sample'], healthy_spatial)
    rs_i_sp, p_i_sp = stats.spearmanr(agg_df[agg_df['Status'] == 'Infected (Aleket > 0)']['Days_Before_Sample'], infected_spatial)

    healthy_temp = agg_df[agg_df['Status'] == 'Healthy (Aleket = 0)']['relative_temporal_ndvi']
    infected_temp = agg_df[agg_df['Status'] == 'Infected (Aleket > 0)']['relative_temporal_ndvi']
    mwu_stat_tp, mwu_p_tp = stats.mannwhitneyu(healthy_temp, infected_temp, alternative='two-sided')

    stats_meta = {
        'n_fields': master_df['Field'].nunique(),
        'n_pixels_total': len(master_df),
        'n_healthy_pts': len(healthy_spatial),
        'n_infected_pts': len(infected_spatial),
        'mwu_p_spatial': mwu_p_sp,
        'rs_healthy_spatial': rs_h_sp,
        'rs_infected_spatial': rs_i_sp,
        'mwu_p_temporal': mwu_p_tp
    }

    return agg_df, stats_meta

def plot_global_spaghetti_relative_ndvi(
    agg_df: pd.DataFrame, 
    stats_meta: Dict[str, Any], 
    output_dir: Path
) -> Path:
    """
    Generates academic high-resolution LOESS spaghetti plots for relative spatial
    and relative temporal NDVI trajectories with statistical annotations.

    Parameters
    ----------
    agg_df : pd.DataFrame
        Aggregated dataframe containing field-level mean trajectories.
    stats_meta : Dict[str, Any]
        Dictionary of statistical summary metrics.
    output_dir : Path
        Directory where output figure will be saved.

    Returns
    -------
    Path
        Path to the saved PNG image artifact.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    palette = {'Healthy (Aleket = 0)': '#2CA02C', 'Infected (Aleket > 0)': '#D62728'}

    metrics = [
        {
            'col': 'relative_spatial_ndvi', 
            'ax_idx': 0, 
            'title': 'Global Trajectory: Relative Spatial NDVI', 
            'ylabel': 'Mean Relative Spatial NDVI per Field ($Z_{spatial}$)'
        },
        {
            'col': 'relative_temporal_ndvi', 
            'ax_idx': 1, 
            'title': 'Global Trajectory: Relative Temporal NDVI', 
            'ylabel': 'Mean Relative Temporal NDVI per Field ($MinMax_{temporal}$)'
        }
    ]

    for m in metrics:
        ax = axes[m['ax_idx']]
        
        for status, color in palette.items():
            subset = agg_df[(agg_df['Status'] == status) & (agg_df[m['col']].notna())]
            
            if subset.empty:
                continue

            # A. Spaghetti Plot (Individual Field Trajectories)
            sns.lineplot(
                data=subset, 
                x='Days_Before_Sample', 
                y=m['col'],
                units='Field',
                estimator=None,
                color=color, 
                alpha=0.15,
                linewidth=1.5, 
                ax=ax
            )

            # B. LOESS Trendline (Global Smoothed Trend)
            sns.regplot(
                data=subset, 
                x='Days_Before_Sample', 
                y=m['col'],
                scatter=False,
                lowess=True,
                color=color,
                line_kws={'linewidth': 4, 'solid_capstyle': 'round'}, 
                ax=ax
            )

        ax.set_title(m['title'], fontsize=15, fontweight='bold', pad=15)
        ax.set_xlabel("Days Before Sampling (Chronological →)", fontsize=13)
        ax.set_ylabel(m['ylabel'], fontsize=13)
        ax.grid(True, linestyle=':', alpha=0.7)

        # Reverse X-axis so time flows chronologically (e.g., 50 days to 0 days)
        current_xlim = ax.get_xlim()
        if current_xlim[0] < current_xlim[1]:
            ax.set_xlim(current_xlim[1], current_xlim[0])

    # Annotate statistical metrics directly on Panel 0 (Relative Spatial NDVI)
    p_val_str = f"p < 0.005" if stats_meta['mwu_p_spatial'] < 0.005 else f"p = {stats_meta['mwu_p_spatial']:.3f}"
    stats_text_spatial = (
        f"Statistical Annotations:\n"
        f"• Mann-Whitney U: {p_val_str}\n"
        f"• Spearman $r_s$ (Healthy): {stats_meta['rs_healthy_spatial']:.2f}\n"
        f"• Spearman $r_s$ (Infected): {stats_meta['rs_infected_spatial']:.2f}\n"
        f"• Sample Size: $n_{{healthy}}={stats_meta['n_healthy_pts']}$, $n_{{infected}}={stats_meta['n_infected_pts']}$"
    )
    axes[0].text(
        0.04, 0.05, stats_text_spatial, 
        transform=axes[0].transAxes, fontsize=10, verticalalignment='bottom',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray')
    )

    # Annotate statistical metrics on Panel 1 (Relative Temporal NDVI)
    p_val_tp_str = f"p < 0.001" if stats_meta['mwu_p_temporal'] < 0.001 else f"p = {stats_meta['mwu_p_temporal']:.3f}"
    stats_text_temp = (
        f"Statistical Annotations:\n"
        f"• Mann-Whitney U: {p_val_tp_str}\n"
        f"• Total Fields: $N={stats_meta['n_fields']}$\n"
        f"• Total Pixels: $N={stats_meta['n_pixels_total']:,}$"
    )
    axes[1].text(
        0.04, 0.05, stats_text_temp, 
        transform=axes[1].transAxes, fontsize=10, verticalalignment='bottom',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray')
    )

    # Legend
    custom_lines = [
        Line2D([0], [0], color='#2CA02C', lw=4),
        Line2D([0], [0], color='#D62728', lw=4),
        Line2D([0], [0], color='#7F7F7F', lw=1.5, alpha=0.5)
    ]
    axes[0].legend(
        custom_lines, 
        ['Global Healthy Trend', 'Global Infected Trend', 'Individual Field Trajectory'], 
        loc='upper left', fontsize=11, framealpha=0.9
    )
    
    if axes[1].get_legend():
        axes[1].get_legend().remove()

    plt.suptitle("Global Spatio-Temporal Analysis: Standardized Relative Features (LOESS)", fontsize=18, fontweight='bold', y=1.03)
    plt.tight_layout()

    out_file = output_dir / "global_spaghetti_loess_relative_spatial_ndvi.png"
    plt.savefig(out_file, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    
    return out_file

def main():
    base_dir = Path(".").resolve()
    pixel_dir = base_dir / "datasets" / "historical" / "pixel_level"
    out_dir = base_dir / "visualizations_global_trends"
    
    print(f"Loading data from {pixel_dir}...")
    agg_df, stats_meta = load_and_aggregate_pixel_data(pixel_dir)
    
    print("Generating plot...")
    out_file = plot_global_spaghetti_relative_ndvi(agg_df, stats_meta, out_dir)
    print(f"Successfully generated high-resolution spaghetti plot at: {out_file}")

if __name__ == "__main__":
    main()
