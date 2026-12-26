"""
Script: generate_gonen_macro_plots.py
Description: Generates publication-quality macro-level plots analyzing spatiotemporal
             canopy degradation, multi-feature model selection (AIC), curvature acceleration,
             and texture state-space dynamics across Aleket infestation severity groups.
"""

from pathlib import Path
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import chi2_contingency

from fit_gonen_trajectories import FEATURES_TO_FIT, fit_all_models_for_trajectory

warnings.filterwarnings("ignore")

# Academic visualization setup (Rule: academic_viz_standards.md)
plt.rc("font", family="sans-serif", size=10)
plt.rc("axes", titlesize=11, labelsize=10, titleweight="bold", labelweight="bold")
plt.rc("xtick", labelsize=9)
plt.rc("ytick", labelsize=9)
plt.rc("legend", fontsize=9)

RESULTS_CSV = Path("clean_tables/gonen_subpolygons_curve_fitting_results.csv")
BINARY_RESULTS_CSV = Path("clean_tables/gonen_subpolygons_curve_fitting_results_binary.csv")
JOINED_CSV = Path("clean_tables/gonen_subpolygons_pixels_joined.csv")
ART_DIR = Path(r"C:\Users\dani9\.gemini\antigravity-ide\brain\9fc6d7dc-9cc8-4c60-b453-798935b25eec")
VIZ_DIR = Path("visualizations_statistics")

VIZ_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

# Semantic Colors
COLOR_HEALTHY = "#2e7d32"    # Green
COLOR_MODERATE = "#e65100"   # Amber/Orange
COLOR_SEVERE = "#c62828"     # Dark Red

GROUP_COLORS = {"0": COLOR_HEALTHY, "1": COLOR_MODERATE, "2+3": COLOR_SEVERE}
GROUP_LABELS = {
    "0": "Healthy (Aleket = 0)",
    "1": "Moderate (Aleket = 1)",
    "2+3": "Severe (Aleket = 2+3)"
}

MODEL_COLORS = {
    "Exponential Decay": "#1565c0",  # Blue
    "Quadratic": "#d84315",          # Orange/Red
    "Sigmoid": "#7b1fa2",            # Purple
    "Linear": "#388e3c"              # Green
}

def parse_params_dict(params_str: str) -> dict:
    d = {}
    if pd.isna(params_str) or not params_str or params_str == "Fitting_Failed":
        return d
    for part in params_str.split(","):
        if "=" in part:
            k, v = part.split("=")
            try:
                d[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return d

def save_fig(fig: plt.Figure, basename: str):
    p_viz = VIZ_DIR / basename
    p_art = ART_DIR / basename
    fig.savefig(p_viz, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(p_art, dpi=300, facecolor="white", bbox_inches="tight")
    print(f"[SUCCESS] Saved {basename} to {p_viz} and {p_art}")
    plt.close(fig)

# -----------------------------------------------------------------------------
# Macro Plot 1: Model Selection & AIC Performance Across All 7 Features
# -----------------------------------------------------------------------------
def generate_macro_model_aic_plot(df_results: pd.DataFrame):
    """
    Evaluates optimal model function (lowest AIC) across all 7 features and 3 severity groups.
    """
    # Find lowest AIC model for each trajectory (Feature, Subpolygon, Aleket_Group)
    idx_min_aic = df_results.groupby(["Feature", "Subpolygon", "Aleket_Group"])["AIC"].idxmin()
    best_df = df_results.loc[idx_min_aic.dropna()].copy()
    
    features = ["NDRE", "NDVI", "GNDVI", "Green Band", "Entropy (5x5)", "Homogeneity (5x5)", "ASM (5x5)"]
    models = ["Exponential Decay", "Quadratic", "Sigmoid", "Linear"]
    groups = ["0", "1", "2+3"]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=300, sharey=True)
    
    for ax_idx, grp in enumerate(groups):
        ax = axes[ax_idx]
        sub_grp = best_df[best_df["Aleket_Group"] == grp]
        
        # Cross tab of Feature vs Best_Function_Fit
        ct = pd.crosstab(sub_grp["Feature"], sub_grp["Best_Function_Fit"], normalize="index") * 100
        ct = ct.reindex(index=features, columns=models).fillna(0)
        
        bottoms = np.zeros(len(features))
        x = np.arange(len(features))
        width = 0.55
        
        for m in models:
            vals = ct[m].values
            ax.bar(x, vals, width, bottom=bottoms, label=m, color=MODEL_COLORS[m], edgecolor="black", linewidth=0.5, alpha=0.9)
            for i, (v, b) in enumerate(zip(vals, bottoms)):
                if v >= 12.0:
                    ax.text(i, b + v / 2.0, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
            bottoms += vals
            
        ax.set_title(f"{GROUP_LABELS[grp]} (n = {len(sub_grp)} Trajectories)", fontsize=11, fontweight="bold", color=GROUP_COLORS[grp], pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(features, rotation=35, ha="right", fontsize=9, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4, axis="y")
        ax.set_ylim(0, 105)
        if ax_idx == 0:
            ax.set_ylabel("Optimal Model Dominance (% Lowest AIC)", fontsize=10, fontweight="bold")
            ax.legend(title="Optimal Model (AIC)", frameon=True, facecolor="white", loc="upper left", fontsize=8.5)
            
    fig.suptitle("Macro Model Selection Dominance (Lowest AIC) Across All 7 Spectral & Textural Features", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.subplots_adjust(top=0.88)
    save_fig(fig, "gonen_macro_model_aic_selection.png")


# -----------------------------------------------------------------------------
# Macro Plot 1B: Binary Model Selection & AIC Performance (0 vs 1+2+3)
# -----------------------------------------------------------------------------
def fit_binary_broomrape_trajectories(df_joined: pd.DataFrame) -> pd.DataFrame:
    """
    Fits Linear, Quadratic, Exponential Decay, and Sigmoid curves per subpolygon
    and feature for binary broomrape groups: '0' (Healthy) vs '1+2+3' (Infested).

    Parameters
    ----------
    df_joined : pd.DataFrame
        Pixel-level joined Gonen subpolygon dataset containing columns
        'Aleket_cnt', 'date', 'layer', and the 7 spectral/textural features.

    Returns
    -------
    pd.DataFrame
        Curve-fitting results table with columns ['Feature', 'Subpolygon',
        'Aleket_Group', 'Best_Function_Fit', 'Parameters', 'R2_Score', 'AIC'].
    """
    df = df_joined.copy()

    # Tabular schema assertion on Aleket_cnt (non-null integer values in [0, 15])
    valid_aleket = df["Aleket_cnt"].dropna()
    assert not valid_aleket.empty, "Aleket_cnt column contains no non-null values."
    assert np.all(np.isclose(valid_aleket, np.round(valid_aleket))), (
        "Aleket_cnt contains non-integer values."
    )
    aleket_int = valid_aleket.astype(int)
    assert int(aleket_int.min()) >= 0 and int(aleket_int.max()) <= 15, (
        f"Aleket_cnt values out of expected range [0, 15]: "
        f"[{aleket_int.min()}, {aleket_int.max()}]."
    )

    df["date_dt"] = pd.to_datetime(df["date"], format="%d/%m/%Y")

    def map_binary_label(val: float) -> str | None:
        if pd.isna(val):
            return None
        val_int = int(val)
        if val_int == 0:
            return "0"
        if val_int in (1, 2, 3):
            return "1+2+3"
        return None

    df["binary_group"] = df["Aleket_cnt"].apply(map_binary_label)
    df_filtered = df[df["binary_group"].notna()].copy()
    min_date = df_filtered["date_dt"].min()
    df_filtered["t_days"] = (df_filtered["date_dt"] - min_date).dt.days

    subpolygons = sorted(df_filtered["layer"].unique())
    binary_groups = ["0", "1+2+3"]
    records: List[Dict] = []

    for col_name, display_name in FEATURES_TO_FIT:
        grouped = (
            df_filtered.groupby(["layer", "binary_group", "date_dt", "t_days"])[col_name]
            .mean()
            .reset_index()
            .sort_values("date_dt")
        )
        for poly_name in subpolygons:
            for grp_label in binary_groups:
                sub_df = grouped[
                    (grouped["layer"] == poly_name)
                    & (grouped["binary_group"] == grp_label)
                ]
                if len(sub_df) < 3:
                    continue
                t_days = sub_df["t_days"].values.astype(float)
                y_vals = sub_df[col_name].values.astype(float)
                records.extend(
                    fit_all_models_for_trajectory(
                        display_name, poly_name, grp_label, t_days, y_vals
                    )
                )

    df_binary = pd.DataFrame(records)
    assert not df_binary.empty, "Binary curve fitting produced no rows."
    assert set(df_binary["Aleket_Group"].unique()).issubset({"0", "1+2+3"})

    BINARY_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_binary.to_csv(BINARY_RESULTS_CSV, index=False, encoding="utf-8")
    print(f"[SUCCESS] Saved binary curve fitting results to {BINARY_RESULTS_CSV}")
    return df_binary


def generate_macro_model_aic_binary_plot(df_binary_results: pd.DataFrame) -> None:
    """
    Plots optimal model dominance (% lowest AIC) across all 7 spectral and textural
    features comparing Broomrape = 0 (Healthy) vs Broomrape = 1+2+3 (Infested).

    Parameters
    ----------
    df_binary_results : pd.DataFrame
        Fitted candidate model table for binary groups ('0' and '1+2+3') containing
        'Feature', 'Subpolygon', 'Aleket_Group', 'Best_Function_Fit', and 'AIC'.
    """
    idx_min_aic = df_binary_results.groupby(
        ["Feature", "Subpolygon", "Aleket_Group"]
    )["AIC"].idxmin()
    best_df = df_binary_results.loc[idx_min_aic.dropna()].copy()

    features = [
        "NDRE",
        "NDVI",
        "GNDVI",
        "Green Band",
        "Entropy (5x5)",
        "Homogeneity (5x5)",
        "ASM (5x5)",
    ]
    models = ["Exponential Decay", "Quadratic", "Sigmoid", "Linear"]
    groups = ["0", "1+2+3"]
    binary_colors = {"0": COLOR_HEALTHY, "1+2+3": COLOR_SEVERE}
    binary_labels = {
        "0": "Healthy (Broomrape = 0)",
        "1+2+3": "Infested (Broomrape = 1+2+3)",
    }

    # Overall contingency test comparing winning model distribution (0 vs 1+2+3)
    overall_ct = pd.crosstab(best_df["Aleket_Group"], best_df["Best_Function_Fit"])
    overall_ct = overall_ct.loc[:, overall_ct.sum(axis=0) > 0]
    chi2_stat, p_val, dof, _ = chi2_contingency(overall_ct)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=300, sharey=True)

    for ax_idx, grp in enumerate(groups):
        ax = axes[ax_idx]
        sub_grp = best_df[best_df["Aleket_Group"] == grp]
        n_polys = sub_grp["Subpolygon"].nunique()

        ct = (
            pd.crosstab(
                sub_grp["Feature"], sub_grp["Best_Function_Fit"], normalize="index"
            )
            * 100.0
        )
        ct = ct.reindex(index=features, columns=models).fillna(0.0)

        bottoms = np.zeros(len(features))
        x = np.arange(len(features))
        width = 0.55

        for model_name in models:
            vals = ct[model_name].values
            ax.bar(
                x,
                vals,
                width,
                bottom=bottoms,
                label=model_name,
                color=MODEL_COLORS[model_name],
                edgecolor="black",
                linewidth=0.5,
                alpha=0.9,
            )
            for i, (val, bot) in enumerate(zip(vals, bottoms)):
                if val >= 10.0:
                    ax.text(
                        i,
                        bot + val / 2.0,
                        f"{val:.0f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontweight="bold",
                        fontsize=8.5,
                    )
            bottoms += vals

        ax.set_title(
            f"{binary_labels[grp]}\n(n = {len(sub_grp)} Trajectories, {n_polys} Subpolygons)",
            fontsize=11,
            fontweight="bold",
            color=binary_colors[grp],
            pad=10,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(features, rotation=32, ha="right", fontsize=9, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4, axis="y")
        ax.set_ylim(0, 108)
        if ax_idx == 0:
            ax.set_ylabel("Optimal Model Dominance (% Lowest AIC)", fontsize=10, fontweight="bold")

    # Shared legend above subplots so bars and labels are never obscured
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Optimal Model (Lowest AIC)",
        title_fontsize=9.5,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=len(models),
        frameon=True,
        facecolor="white",
    )

    p_text = f"p = {p_val:.4f}" if p_val >= 0.0001 else "p < 0.0001"
    fig.suptitle(
        "Macro Model Selection Dominance (Lowest AIC): Broomrape = 0 vs. Broomrape = 1+2+3",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        f"Overall Model-Distribution Difference (0 vs. 1+2+3): "
        f"χ²({dof}) = {chi2_stat:.2f}, {p_text} | Total N = {len(best_df)} trajectories",
        ha="center",
        va="bottom",
        fontsize=9,
        fontstyle="italic",
        color="#333333",
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.84))
    out_path = VIZ_DIR / "gonen_macro_model_aic_selection_binary.png"
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    print(f"[SUCCESS] Saved binary AIC plot to {out_path}")
    plt.close(fig)

# -----------------------------------------------------------------------------
# Macro Plot 2: Field-Wide Spatiotemporal Trajectories with Confidence Bands
# -----------------------------------------------------------------------------
def generate_macro_field_trajectories_plot(df_joined: pd.DataFrame):
    """
    Plots mean trajectories with ±1 standard deviation shaded ribbons across all 8 subpolygons
    for NDVI, NDRE, GNDVI, and Entropy (5x5).
    """
    df = df_joined.copy()
    df["date_dt"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    min_date = df["date_dt"].min()
    df["t_days"] = (df["date_dt"] - min_date).dt.days
    
    # Map groups
    def map_grp(c):
        if pd.isna(c):
            return None
        c_int = int(c)
        if c_int == 0:
            return "0"
        elif c_int == 1:
            return "1"
        elif c_int in [2, 3]:
            return "2+3"
        return None
        
    df["aleket_grp"] = df["Aleket_cnt"].apply(map_grp)
    df = df[df["aleket_grp"].notna()].copy()
    
    features_to_plot = [
        ("ndvi", "NDVI (Normalized Difference Vegetation Index)", (0.40, 0.88)),
        ("ndre", "NDRE (Normalized Difference Red Edge)", (0.30, 0.62)),
        ("gndvi", "GNDVI (Green Normalized Difference Veg Index)", (0.38, 0.85)),
        ("entropy_5x5", "GLCM Entropy 5x5 (Structural Disorder)", (4.40, 6.80))
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=300)
    axes_flat = axes.flatten()
    
    for idx, (col, title, ylim) in enumerate(features_to_plot):
        ax = axes_flat[idx]
        
        # Calculate subpolygon-level means first, then mean ± SD across subpolygons
        sub_means = df.groupby(["aleket_grp", "layer", "t_days"])[col].mean().reset_index()
        macro_stats = sub_means.groupby(["aleket_grp", "t_days"])[col].agg(["mean", "std", "count"]).reset_index()
        
        for grp in ["0", "1", "2+3"]:
            grp_data = macro_stats[macro_stats["aleket_grp"] == grp].sort_values("t_days")
            t = grp_data["t_days"].values
            m = grp_data["mean"].values
            s = grp_data["std"].fillna(0).values
            
            # Line + markers
            ax.plot(t, m, marker="o", markersize=4.5, linewidth=2.4, color=GROUP_COLORS[grp], label=GROUP_LABELS[grp])
            # Shaded ribbon (±1 SD across subpolygons)
            ax.fill_between(t, m - s, m + s, color=GROUP_COLORS[grp], alpha=0.18)
            
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Elapsed Days (t) Since May 1st, 2025", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Macro Field-Wide Mean (± 1 SD)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(ylim)
        ax.grid(True, linestyle="--", alpha=0.5)
        
        # Annotate divergence point at t ≈ 25 days
        if col in ["ndre", "ndvi", "gndvi"]:
            ax.axvline(x=25, color="#757575", linestyle=":", linewidth=1.2)
            ax.text(26, ylim[0] + (ylim[1] - ylim[0]) * 0.08, "Divergence Inflection (t=25d)", color="#424242", fontsize=8.5, fontstyle="italic")
            
        ax.legend(frameon=True, facecolor="white", loc="lower left" if col == "entropy_5x5" else "upper right", fontsize=8.5)
        
    fig.suptitle("Macro Field-Wide Spatiotemporal Trajectories across Gonen Subpolygons (Mean ± 1 SD Ribbon)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92, hspace=0.25, wspace=0.20)
    save_fig(fig, "gonen_macro_field_trajectories.png")

# -----------------------------------------------------------------------------
# Macro Plot 3: Curvature Acceleration Across All Spectral Indices
# -----------------------------------------------------------------------------
def generate_macro_curvature_plot(df_results: pd.DataFrame):
    """
    Compares the second-order quadratic curvature parameter 'a' across spectral indices.
    More negative 'a' indicates faster canopy degradation velocity.
    """
    df = df_results[df_results["Best_Function_Fit"] == "Quadratic"].copy()
    df["param_dict"] = df["Parameters"].apply(parse_params_dict)
    df["a"] = df["param_dict"].apply(lambda d: d.get("a", np.nan))
    
    spectral_features = ["NDRE", "NDVI", "GNDVI", "Green Band"]
    df_spec = df[df["Feature"].isin(spectral_features)].copy()
    
    # Compute mean 'a' by Feature and Group
    means = df_spec.groupby(["Feature", "Aleket_Group"])["a"].mean().unstack("Aleket_Group")
    means = means.reindex(index=spectral_features)
    
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    
    x = np.arange(len(spectral_features))
    width = 0.24
    
    for i, grp in enumerate(["0", "1", "2+3"]):
        vals = means[grp].values
        rects = ax.bar(x + (i - 1) * width, vals, width, label=GROUP_LABELS[grp], color=GROUP_COLORS[grp], edgecolor="black", linewidth=0.5, alpha=0.88)
        for rect in rects:
            h = rect.get_height()
            if not np.isnan(h):
                offset = 0.000015 if h < 0 else -0.000015
                va = "top" if h < 0 else "bottom"
                ax.text(rect.get_x() + rect.get_width() / 2.0, h - offset, f"{h:.6f}", ha="center", va=va, fontsize=8, fontweight="bold", rotation=0)
                
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_title("Macro Senescence & Collapse Curvature Parameter (a) by Infestation Severity\n(Steeper Negative 'a' = Accelerated Senescence & Chlorophyll Depletion)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylabel("Quadratic Second-Order Coefficient (a)", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(spectral_features, fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(title="Infestation Severity Group", frameon=True, facecolor="white", loc="lower left", fontsize=9)
    
    fig.tight_layout()
    save_fig(fig, "gonen_macro_curvature_acceleration.png")

# -----------------------------------------------------------------------------
# Macro Plot 4: GLCM Texture Phase-Space Trajectory (Entropy vs Homogeneity)
# -----------------------------------------------------------------------------
def generate_macro_texture_phase_plot(df_joined: pd.DataFrame):
    """
    Plots the temporal phase space trajectory of GLCM Entropy (x-axis) vs GLCM Homogeneity (y-axis)
    showing structural divergence between healthy and severely infested canopies.
    """
    df = df_joined.copy()
    df["date_dt"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    min_date = df["date_dt"].min()
    df["t_days"] = (df["date_dt"] - min_date).dt.days
    
    def map_grp(c):
        if pd.isna(c):
            return None
        c_int = int(c)
        if c_int == 0:
            return "0"
        elif c_int == 1:
            return "1"
        elif c_int in [2, 3]:
            return "2+3"
        return None
        
    df["aleket_grp"] = df["Aleket_cnt"].apply(map_grp)
    df = df[df["aleket_grp"].notna()].copy()
    
    # Calculate group means over time
    macro_texture = df.groupby(["aleket_grp", "t_days"])[["entropy_5x5", "homogeneity_5x5"]].mean().reset_index()
    
    fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
    
    for grp in ["0", "1", "2+3"]:
        sub = macro_texture[macro_texture["aleket_grp"] == grp].sort_values("t_days")
        x = sub["entropy_5x5"].values
        y = sub["homogeneity_5x5"].values
        t = sub["t_days"].values
        
        # Plot trajectory line
        ax.plot(x, y, color=GROUP_COLORS[grp], linewidth=2.4, linestyle="-", label=GROUP_LABELS[grp], alpha=0.9)
        # Plot markers
        scatter = ax.scatter(x, y, color=GROUP_COLORS[grp], s=55, edgecolor="black", linewidth=0.5, zorder=5)
        
        # Annotate start (t=0) and end (t=58)
        ax.text(x[0], y[0] + 0.008, f"t=0d", fontsize=8, fontweight="bold", color=GROUP_COLORS[grp], ha="center")
        ax.text(x[-1], y[-1] - 0.012, f"t=58d", fontsize=8, fontweight="bold", color=GROUP_COLORS[grp], ha="center")
        
        # Draw arrow along trajectory (middle transition)
        mid_idx = len(x) // 2
        dx = x[mid_idx + 1] - x[mid_idx]
        dy = y[mid_idx + 1] - y[mid_idx]
        ax.annotate("", xy=(x[mid_idx + 1], y[mid_idx + 1]), xytext=(x[mid_idx], y[mid_idx]),
                    arrowprops=dict(arrowstyle="->", color=GROUP_COLORS[grp], lw=2.0, mutation_scale=15))
        
    ax.set_title("Macro Canopy Texture State-Space Phase Plane (Entropy vs Homogeneity)\nTemporal Evolution from Canopy Closure (t=0d) to Harvest Senescence (t=58d)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel("Spatial Complexity: GLCM Entropy (5x5)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Spatial Uniformity: GLCM Homogeneity (5x5)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    
    # Annotate quadrants
    ax.text(4.7, 0.47, "Healthy Canopy Regime\n(High Uniformity, Low Entropy)", fontsize=9, fontstyle="italic", color=COLOR_HEALTHY, bbox=dict(boxstyle="round,pad=0.4", fc="#e8f5e9", ec=COLOR_HEALTHY, alpha=0.8))
    ax.text(5.5, 0.28, "Infestation Disruption Regime\n(Low Uniformity, High Randomness)", fontsize=9, fontstyle="italic", color=COLOR_SEVERE, bbox=dict(boxstyle="round,pad=0.4", fc="#ffebee", ec=COLOR_SEVERE, alpha=0.8))
    
    ax.legend(title="Infestation Severity", frameon=True, facecolor="white", loc="upper right", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "gonen_macro_texture_phase_plane.png")

def main():
    print("Loading datasets...")
    df_results = pd.read_csv(RESULTS_CSV)
    df_joined = pd.read_csv(JOINED_CSV)
    
    print("Generating Macro Plot 1: Model Selection & AIC Performance...")
    generate_macro_model_aic_plot(df_results)

    print("Generating Macro Plot 1B: Binary Model Selection & AIC Performance (0 vs 1+2+3)...")
    df_binary_results = fit_binary_broomrape_trajectories(df_joined)
    generate_macro_model_aic_binary_plot(df_binary_results)
    
    print("Generating Macro Plot 2: Field-Wide Spatiotemporal Trajectories...")
    generate_macro_field_trajectories_plot(df_joined)
    
    print("Generating Macro Plot 3: Curvature Acceleration Across All Spectral Indices...")
    generate_macro_curvature_plot(df_results)
    
    print("Generating Macro Plot 4: GLCM Texture Phase-Space Trajectory...")
    generate_macro_texture_phase_plot(df_joined)
    
    print("[ALL COMPLETE] Generated 4 macro-level plots successfully.")

if __name__ == "__main__":
    main()
