"""
Script: generate_gonen_fit_summary_plot.py
Description: Generates a unified, high-resolution 2x2 academic summary plot
             analyzing physical model behaviors, fitted trajectories, and parameter trends
             across Aleket infestation severity groups for Gonen subpolygons.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

# Academic visualization setup
plt.rc("font", family="sans-serif", size=10)
plt.rc("axes", titlesize=11, labelsize=10, titleweight="bold", labelweight="bold")
plt.rc("xtick", labelsize=9)
plt.rc("ytick", labelsize=9)
plt.rc("legend", fontsize=9)

CSV_PATH = Path("clean_tables/gonen_subpolygons_curve_fitting_results.csv")
OUT_IMG_PATH = Path("visualizations_statistics/gonen_curve_fitting_summary.png")
ART_IMG_PATH = Path(r"C:\Users\dani9\.gemini\antigravity-ide\brain\6a028ae0-3323-4396-b331-06a1f767ea23\gonen_curve_fitting_summary.png")

# Functions for curve reconstruction
def exp_decay_func(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * np.exp(-np.clip(b * t, -50.0, 50.0)) + c

def quadratic_func(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * (t ** 2) + b * t + c

def parse_params_dict(params_str: str) -> dict:
    d = {}
    if pd.isna(params_str) or not params_str:
        return d
    for part in params_str.split(","):
        if "=" in part:
            k, v = part.split("=")
            try:
                d[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return d

def main():
    df = pd.read_csv(CSV_PATH)
    
    # Parse parameter dictionaries
    df["param_dict"] = df["Parameters"].apply(parse_params_dict)
    df["curvature_a"] = df["param_dict"].apply(lambda d: d.get("a", np.nan))
    
    # 2x2 Subplots layout
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    
    # Time vector for plotting continuous curves (0 to 59 days)
    t_smooth = np.linspace(0, 59, 200)

    # Colors for Aleket Groups
    group_colors = {"0": "#2e7d32", "1": "#e65100", "2+3": "#c62828"}
    group_labels = {"0": "Group 0 (Healthy)", "1": "Group 1 (Moderate)", "2+3": "Group 2+3 (Severe)"}

    # -------------------------------------------------------------------------
    # Panel A: Mean Fitted Trajectories for NDVI across Aleket Groups
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    ndvi_df = df[df["Feature"] == "NDVI"]
    
    for grp in ["0", "1", "2+3"]:
        sub = ndvi_df[ndvi_df["Aleket_Group"] == grp]
        curves = []
        for _, row in sub.iterrows():
            fit = row["Best_Function_Fit"]
            p = row["param_dict"]
            if fit == "Exponential Decay" and "a" in p and "b" in p and "c" in p:
                y = exp_decay_func(t_smooth, p["a"], p["b"], p["c"])
            elif fit == "Quadratic" and "a" in p and "b" in p and "c" in p:
                y = quadratic_func(t_smooth, p["a"], p["b"], p["c"])
            else:
                continue
            curves.append(y)
        if curves:
            mean_curve = np.mean(curves, axis=0)
            ax_a.plot(t_smooth, mean_curve, linewidth=2.5, color=group_colors[grp], label=group_labels[grp])
            
    ax_a.set_title("A. Mean Fitted NDVI Trajectories by Aleket Severity", fontsize=12, fontweight="bold", pad=10)
    ax_a.set_xlabel("Elapsed Days (t) Since May 1st", fontsize=10, fontweight="bold")
    ax_a.set_ylabel("Fitted NDVI Value", fontsize=10, fontweight="bold")
    ax_a.set_ylim(0.40, 0.85)
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(frameon=True, facecolor="white", loc="upper left")
    
    # -------------------------------------------------------------------------
    # Panel B: Mean Fitted Trajectories for NDRE across Aleket Groups
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    ndre_df = df[df["Feature"] == "NDRE"]
    
    for grp in ["0", "1", "2+3"]:
        sub = ndre_df[ndre_df["Aleket_Group"] == grp]
        curves = []
        for _, row in sub.iterrows():
            fit = row["Best_Function_Fit"]
            p = row["param_dict"]
            if fit == "Quadratic" and "a" in p and "b" in p and "c" in p:
                y = quadratic_func(t_smooth, p["a"], p["b"], p["c"])
            elif fit == "Exponential Decay" and "a" in p and "b" in p and "c" in p:
                y = exp_decay_func(t_smooth, p["a"], p["b"], p["c"])
            else:
                continue
            curves.append(y)
        if curves:
            mean_curve = np.mean(curves, axis=0)
            ax_b.plot(t_smooth, mean_curve, linewidth=2.5, color=group_colors[grp], label=group_labels[grp])
            
    ax_b.set_title("B. Mean Fitted NDRE Trajectories by Aleket Severity", fontsize=12, fontweight="bold", pad=10)
    ax_b.set_xlabel("Elapsed Days (t) Since May 1st", fontsize=10, fontweight="bold")
    ax_b.set_ylabel("Fitted NDRE Value", fontsize=10, fontweight="bold")
    ax_b.set_ylim(0.30, 0.60)
    ax_b.grid(True, linestyle="--", alpha=0.5)
    ax_b.legend(frameon=True, facecolor="white", loc="upper left")

    # -------------------------------------------------------------------------
    # Panel C: Best Fit Model Function Dominance (%)
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    ct = pd.crosstab(df["Aleket_Group"], df["Best_Function_Fit"], normalize="index") * 100
    models = ["Exponential Decay", "Quadratic"]
    ct = ct.reindex(index=["0", "1", "2+3"], columns=models).fillna(0)
    
    bottoms = np.zeros(len(ct))
    model_colors = {"Exponential Decay": "#1565c0", "Quadratic": "#d84315"}
    
    for model in models:
        vals = ct[model].values
        ax_c.bar(["Group 0\n(Healthy)", "Group 1\n(Moderate)", "Group 2+3\n(Severe)"], vals, bottom=bottoms, label=model, color=model_colors[model], width=0.55, edgecolor="black", linewidth=0.5, alpha=0.85)
        for idx, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 5:
                ax_c.text(idx, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        bottoms += vals
        
    ax_c.set_title("C. Model Selection Dominance by Aleket Severity Group", fontsize=12, fontweight="bold", pad=10)
    ax_c.set_ylabel("Percentage of Best-Fitting Models (%)", fontsize=10, fontweight="bold")
    ax_c.set_ylim(0, 108)
    ax_c.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax_c.legend(title="Fitted Function Type", frameon=True, facecolor="white", loc="upper right")

    # -------------------------------------------------------------------------
    # Panel D: Quadratic Curvature Parameter (a) across Aleket Groups for NDRE & NDVI
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    quad_df = df[(df["Best_Function_Fit"] == "Quadratic") & (df["Feature"].isin(["NDRE", "NDVI"]))].copy()
    
    curv_stats = quad_df.groupby(["Feature", "Aleket_Group"])["curvature_a"].mean().unstack("Aleket_Group")
    
    x = np.arange(len(curv_stats))
    width = 0.25
    
    for i, grp in enumerate(["0", "1", "2+3"]):
        vals = curv_stats[grp].values
        rects = ax_d.bar(x + (i - 1) * width, vals, width, label=f"Group {grp}", color=group_colors[grp], alpha=0.85, edgecolor="black", linewidth=0.5)
        for rect in rects:
            height = rect.get_height()
            if not np.isnan(height):
                ax_d.text(rect.get_x() + rect.get_width() / 2.0, height - 0.000015, f"{height:.5f}", ha="center", va="top", fontsize=8.5, fontweight="bold", color="black")
                
    ax_d.set_title("D. Mean Quadratic Curvature (a) by Infestation Group\n(More negative 'a' = Accelerated Senescence Collapse)", fontsize=11, fontweight="bold", pad=10)
    ax_d.set_ylabel("Quadratic Curvature Coefficient (a)", fontsize=10, fontweight="bold")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(curv_stats.index, rotation=0)
    ax_d.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax_d.legend(title="Infestation Group", frameon=True, facecolor="white", loc="lower left")

    plt.suptitle("Gonen Subpolygons Mathematical Curve Fitting & Trajectory Model Analysis", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.93, hspace=0.28, wspace=0.25)
    
    # Save image
    OUT_IMG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_IMG_PATH, dpi=300, facecolor="white", bbox_inches="tight")
    print(f"[SUCCESS] Saved trajectory summary plot to {OUT_IMG_PATH}")
    
    if ART_IMG_PATH.parent.exists():
        plt.savefig(ART_IMG_PATH, dpi=300, facecolor="white", bbox_inches="tight")
        print(f"[SUCCESS] Saved summary plot to artifact folder: {ART_IMG_PATH}")
        
    plt.close()

if __name__ == "__main__":
    main()
