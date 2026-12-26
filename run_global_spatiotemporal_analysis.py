"""
Global All-Era Pixel-Level Spatio-Temporal GAMM & Spaghetti Analysis

Generates one standalone publication-grade figure per spectral index / texture feature
contrasting Healthy (Aleket = 0) vs. Infected (Aleket > 0) pixels across ALL eras:
  - Historical (2010-2012, RapidEye)
  - 2025 Surveillance Era (PlanetScope SuperDove)
  - 2026 Early-Season Era (PlanetScope / Sentinel-2)

For each feature, fits a Generalized Additive Mixed Model (GAMM):
    y ~ C(Era) + Group * cr(Days_Before_Sample, df=4, constraints="center") + (1 | Field)
using Maximum Likelihood (ML) for nested Likelihood Ratio Tests (LRT) of:
  1. Within-field Group Shift Delta(Inf - H) (additive level effect, df=1)
  2. Trajectory Shape Divergence (Group x s(DBS) interaction, df=3)
  3. Overall Group Effect (level + shape jointly, df=4)

Plots individual field spaghetti trajectories overlaid with the GAMM population-marginal
smooth curves (95% CI bands), sample/pixel counts per label, and GAMM LRT results in
the lower-left summary box. Outputs 13 PNGs (300 DPI) plus `gamm_summary_all_indices.csv`
to `visualizations_global_trends/`.
"""

import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import scipy.stats as stats
import seaborn as sns
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D

# Deterministic seed for reproducible modeling operations
np.random.seed(42)

# Explicit academic visualization typography
plt.rc("font", family="sans-serif", size=11)
plt.rc("axes", titlesize=15, labelsize=13)
plt.rc("xtick", labelsize=11)
plt.rc("ytick", labelsize=11)
plt.rc("legend", fontsize=11)

BASE_DIR: Path = Path(__file__).parent.resolve()
DATASETS_DIR: Path = BASE_DIR / "datasets"
OUTPUT_DIR: Path = BASE_DIR / "visualizations_global_trends"
ERAS: Tuple[str, ...] = ("historical", "2025", "2026")
SPLINE_DF: int = 4

# Semantic colorblind-friendly Healthy (soft green) vs. Infected (dark red) palette
PALETTE: Dict[str, str] = {
    "Healthy (Aleket = 0)": "#2CA02C",
    "Infected (Aleket > 0)": "#D62728",
}

# All 13 pixel-level spectral, relative anomaly, and GLCM texture features
FEATURE_SPECS: List[Dict[str, str]] = [
    {
        "col": "ndvi",
        "filename": "pixel_global_spaghetti_loess_ndvi.png",
        "title": "All-Era Pixel Global Trajectory: Canopy Vigor (NDVI)",
        "ylabel": "Mean Pixel NDVI per Field",
    },
    {
        "col": "gndvi",
        "filename": "pixel_global_spaghetti_loess_gndvi.png",
        "title": "All-Era Pixel Global Trajectory: Green NDVI (GNDVI)",
        "ylabel": "Mean Pixel GNDVI per Field",
    },
    {
        "col": "ndre",
        "filename": "pixel_global_spaghetti_loess_ndre.png",
        "title": "All-Era Pixel Global Trajectory: Red-Edge Chlorophyll (NDRE)",
        "ylabel": "Mean Pixel NDRE per Field",
    },
    {
        "col": "green_red_ratio",
        "filename": "pixel_global_spaghetti_loess_green_red_ratio.png",
        "title": "All-Era Pixel Global Trajectory: Green / Red Ratio",
        "ylabel": "Mean Pixel Green/Red Ratio per Field",
    },
    {
        "col": "green",
        "filename": "pixel_global_spaghetti_loess_green.png",
        "title": "All-Era Pixel Global Trajectory: Green Band Reflectance",
        "ylabel": "Mean Pixel Green Reflectance per Field",
    },
    {
        "col": "ndvi_std",
        "filename": "pixel_global_spaghetti_loess_ndvi_std.png",
        "title": "All-Era Pixel Global Trajectory: Local NDVI Std Dev (3×3)",
        "ylabel": "Mean Pixel Local NDVI Std Dev per Field",
    },
    {
        "col": "relative_spatial_ndvi",
        "filename": "pixel_global_spaghetti_loess_relative_spatial_ndvi.png",
        "title": "All-Era Pixel Global Trajectory: Relative Spatial NDVI ($Z_{spatial}$)",
        "ylabel": "Mean Pixel Relative Spatial NDVI per Field ($Z_{spatial}$)",
    },
    {
        "col": "relative_temporal_ndvi",
        "filename": "pixel_global_spaghetti_loess_relative_temporal_ndvi.png",
        "title": "All-Era Pixel Global Trajectory: Relative Temporal NDVI",
        "ylabel": "Mean Pixel Relative Temporal NDVI per Field",
    },
    {
        "col": "entropy_5x5",
        "filename": "pixel_global_spaghetti_loess_entropy_5x5.png",
        "title": "All-Era Pixel Global Trajectory: GLCM Entropy (5×5)",
        "ylabel": "Mean Pixel GLCM Entropy (5×5) per Field",
    },
    {
        "col": "homogeneity_5x5",
        "filename": "pixel_global_spaghetti_loess_homogeneity_5x5.png",
        "title": "All-Era Pixel Global Trajectory: GLCM Homogeneity (5×5)",
        "ylabel": "Mean Pixel GLCM Homogeneity (5×5) per Field",
    },
    {
        "col": "asm_5x5",
        "filename": "pixel_global_spaghetti_loess_asm_5x5.png",
        "title": "All-Era Pixel Global Trajectory: GLCM ASM (5×5)",
        "ylabel": "Mean Pixel GLCM ASM (5×5) per Field",
    },
    {
        "col": "entropy_15x15",
        "filename": "pixel_global_spaghetti_loess_entropy_15x15.png",
        "title": "All-Era Pixel Global Trajectory: GLCM Entropy (15×15)",
        "ylabel": "Mean Pixel GLCM Entropy (15×15) per Field",
    },
    {
        "col": "homogeneity_15x15",
        "filename": "pixel_global_spaghetti_loess_homogeneity_15x15.png",
        "title": "All-Era Pixel Global Trajectory: GLCM Homogeneity (15×15)",
        "ylabel": "Mean Pixel GLCM Homogeneity (15×15) per Field",
    },
]


def load_all_era_pixel_data(
    datasets_dir: Path,
    eras: Tuple[str, ...],
    feature_cols: List[str],
) -> pd.DataFrame:
    """
    Loads labeled Tier 2 pixel-level temporal datasets across all specified eras,
    enforces tabular schema assertions, and assigns binary Healthy vs. Infected status.

    Parameters
    ----------
    datasets_dir : Path
        Root `datasets/` directory containing `<era>/pixel_level/*_pixel_features.csv`.
    eras : Tuple[str, ...]
        Era subdirectories to combine (e.g., `('historical', '2025', '2026')`).
    feature_cols : List[str]
        Feature columns to retain for per-index aggregation.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame with columns
        `['Era', 'Field', 'Pixel_ID', 'Point_ID', 'Status', 'Days_Before_Sample', *feature_cols]`.
    """
    frames: List[pd.DataFrame] = []
    required_cols = ["Pixel_ID", "Point_ID", "Aleket_cnt", "Days_Before_Sample"] + feature_cols

    for era in eras:
        era_dir = datasets_dir / era / "pixel_level"
        if not era_dir.exists():
            continue

        csv_files = sorted(era_dir.glob("*_pixel_features.csv"))
        for csv_path in csv_files:
            field_name = csv_path.stem.replace("_pixel_features", "")
            df = pd.read_csv(csv_path, usecols=required_cols, low_memory=False)

            for col in required_cols:
                assert col in df.columns, f"Missing required column '{col}' in {csv_path.name}"

            df = df.dropna(subset=["Aleket_cnt", "Days_Before_Sample"]).copy()
            if df.empty:
                continue

            aleket = df["Aleket_cnt"].astype(float)
            assert (aleket >= 0).all() and (aleket <= 15).all(), (
                f"Aleket_cnt out of expected [0, 15] bounds in {csv_path.name}"
            )

            df["Era"] = era
            df["Field"] = f"{era}__{field_name}"
            df["Status"] = np.where(
                aleket == 0,
                "Healthy (Aleket = 0)",
                "Infected (Aleket > 0)",
            )
            frames.append(
                df[["Era", "Field", "Pixel_ID", "Point_ID", "Status", "Days_Before_Sample"] + feature_cols]
            )

    if not frames:
        raise FileNotFoundError(f"No valid pixel_level CSV datasets found under {datasets_dir}")

    return pd.concat(frames, ignore_index=True)


def _fit_mixedlm_ml(formula: str, data: pd.DataFrame) -> Any:
    """
    Fits a Mixed Linear Model via Maximum Likelihood (reml=False) with deterministic
    optimizer fallback for robust convergence across diverse response scales.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("lbfgs", "powell", "bfgs", "nm"):
            try:
                res = smf.mixedlm(formula, data, groups=data["Field"]).fit(
                    reml=False, method=method
                )
                if res.converged and np.isfinite(res.llf):
                    return res
            except Exception:
                continue
    raise RuntimeError(f"MixedLM failed to converge for formula: {formula}")


def fit_gamm_and_predict_curves(
    agg_df: pd.DataFrame,
    col: str,
    spline_df: int = SPLINE_DF,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Fits three nested Generalized Additive Mixed Models (GAMMs) with centered natural
    cubic regression splines over `Days_Before_Sample`, fixed `Era` controls, and a
    random intercept `(1 | Field)` to compute exact Likelihood Ratio Tests and
    population-marginal smooth curves with 95% confidence bands.

    Parameters
    ----------
    agg_df : pd.DataFrame
        Field-status-date aggregated DataFrame with columns
        `['Era', 'Field', 'Status', 'Days_Before_Sample', col]`.
    col : str
        Target index column name.
    spline_df : int, optional
        Degrees of freedom for the centered cubic regression spline (default 4).

    Returns
    -------
    Tuple[Dict[str, Any], pd.DataFrame]
        GAMM statistics dictionary and dense prediction DataFrame containing columns
        `['Status', 'Days_Before_Sample', 'pred', 'ci_low', 'ci_high']`.
    """
    df_mod = agg_df[["Era", "Field", "Status", "Days_Before_Sample", col]].copy()
    df_mod["Infected"] = (df_mod["Status"] == "Infected (Aleket > 0)").astype(int)

    # Standardize y for well-conditioned ML optimization; LRTs are scale-invariant
    y_mean = float(df_mod[col].mean())
    y_std = max(float(df_mod[col].std()), 1e-8)
    df_mod["y_z"] = (df_mod[col] - y_mean) / y_std

    spline_term = f'cr(Days_Before_Sample, df={spline_df}, constraints="center")'
    f_null = f"y_z ~ C(Era) + {spline_term}"
    f_parallel = f"y_z ~ C(Era) + Infected + {spline_term}"
    f_full = f"y_z ~ C(Era) + Infected * {spline_term}"

    m_null = _fit_mixedlm_ml(f_null, df_mod)
    m_par = _fit_mixedlm_ml(f_parallel, df_mod)
    m_full = _fit_mixedlm_ml(f_full, df_mod)

    # Nested Likelihood Ratio Tests (ML)
    lrt_level = max(0.0, 2.0 * float(m_par.llf - m_null.llf))
    p_level = float(stats.chi2.sf(lrt_level, df=1))

    df_shape = int(len(m_full.fe_params) - len(m_par.fe_params))
    lrt_shape = max(0.0, 2.0 * float(m_full.llf - m_par.llf))
    p_shape = float(stats.chi2.sf(lrt_shape, df=df_shape))

    df_overall = int(len(m_full.fe_params) - len(m_null.fe_params))
    lrt_overall = max(0.0, 2.0 * float(m_full.llf - m_null.llf))
    p_overall = float(stats.chi2.sf(lrt_overall, df=df_overall))

    # Signed average within-field shift (Infected - Healthy) in original feature units
    delta_inf_vs_h = float(m_par.fe_params["Infected"]) * y_std
    delta_se = float(m_par.bse_fe["Infected"]) * y_std

    # Intraclass Correlation Coefficient (proportion of variance due to Field_ID)
    var_field = max(0.0, float(m_full.cov_re.iloc[0, 0]))
    var_resid = float(m_full.scale)
    field_icc = var_field / max(var_field + var_resid, 1e-12)

    # Build population-marginal smooth curves over DBS (weighted across observed Era proportions)
    dbs_min = float(df_mod["Days_Before_Sample"].min())
    dbs_max = float(df_mod["Days_Before_Sample"].max())
    dbs_grid = np.linspace(dbs_min, dbs_max, 120)

    era_weights = df_mod["Era"].value_counts(normalize=True).to_dict()
    fe_names = list(m_full.fe_params.index)
    fe_beta = m_full.fe_params.to_numpy(dtype=np.float64)
    fe_cov = m_full.cov_params().loc[fe_names, fe_names].to_numpy(dtype=np.float64)
    design_info = m_full.model.data.design_info

    pred_rows: List[pd.DataFrame] = []
    for status_label, inf_val in (
        ("Healthy (Aleket = 0)", 0),
        ("Infected (Aleket > 0)", 1),
    ):
        x_marg = np.zeros((len(dbs_grid), len(fe_names)), dtype=np.float64)
        for era_name, weight in era_weights.items():
            grid_df = pd.DataFrame(
                {
                    "Era": era_name,
                    "Infected": inf_val,
                    "Days_Before_Sample": dbs_grid,
                }
            )
            x_era = np.asarray(
                patsy.build_design_matrices([design_info], grid_df, return_type="dataframe")[0][fe_names],
                dtype=np.float64,
            )
            x_marg += weight * x_era

        pred_z = x_marg @ fe_beta
        se_z = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", x_marg, fe_cov, x_marg), 0.0))

        pred_orig = pred_z * y_std + y_mean
        se_orig = se_z * y_std

        pred_rows.append(
            pd.DataFrame(
                {
                    "Status": status_label,
                    "Days_Before_Sample": dbs_grid,
                    "pred": pred_orig,
                    "ci_low": pred_orig - 1.96 * se_orig,
                    "ci_high": pred_orig + 1.96 * se_orig,
                }
            )
        )

    gamm_stats: Dict[str, Any] = {
        "gamm_delta": delta_inf_vs_h,
        "gamm_delta_se": delta_se,
        "gamm_lrt_level": lrt_level,
        "gamm_p_level": p_level,
        "gamm_lrt_shape": lrt_shape,
        "gamm_p_shape": p_shape,
        "gamm_lrt_overall": lrt_overall,
        "gamm_p_overall": p_overall,
        "gamm_field_icc": field_icc,
    }
    return gamm_stats, pd.concat(pred_rows, ignore_index=True)


def aggregate_feature_trajectories(
    master_df: pd.DataFrame,
    col: str,
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """
    Aggregates per-field, per-status mean trajectories for a single index column,
    tallies unique ground-truth samples and pixels per label, and fits the GAMM.

    Parameters
    ----------
    master_df : pd.DataFrame
        Combined labeled pixel-level DataFrame across all eras.
    col : str
        Target feature column name.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]
        Aggregated trajectory DataFrame, summary/GAMM metadata dict, and GAMM curve DataFrame.
    """
    valid_df = master_df.dropna(subset=[col]).copy()
    agg_df = (
        valid_df.groupby(["Era", "Field", "Status", "Days_Before_Sample"], as_index=False)[col]
        .mean()
        .sort_values(["Field", "Status", "Days_Before_Sample"])
    )

    h_rows = valid_df[valid_df["Status"] == "Healthy (Aleket = 0)"]
    i_rows = valid_df[valid_df["Status"] == "Infected (Aleket > 0)"]

    n_samples_h = int(h_rows.dropna(subset=["Point_ID"]).groupby(["Field", "Point_ID"]).ngroups)
    n_samples_i = int(i_rows.dropna(subset=["Point_ID"]).groupby(["Field", "Point_ID"]).ngroups)
    n_pixels_h = int(h_rows.groupby(["Field", "Pixel_ID"]).ngroups)
    n_pixels_i = int(i_rows.groupby(["Field", "Pixel_ID"]).ngroups)

    gamm_stats, gamm_curves = fit_gamm_and_predict_curves(agg_df, col, spline_df=SPLINE_DF)

    stats_meta: Dict[str, Any] = {
        "n_fields": int(valid_df["Field"].nunique()),
        "n_samples_healthy": n_samples_h,
        "n_samples_infected": n_samples_i,
        "n_samples_total": n_samples_h + n_samples_i,
        "n_pixels_healthy": n_pixels_h,
        "n_pixels_infected": n_pixels_i,
        "n_pixels_total": n_pixels_h + n_pixels_i,
        "n_pixel_obs_total": int(len(valid_df)),
        **gamm_stats,
    }
    return agg_df, stats_meta, gamm_curves


def _format_p(p_val: float) -> str:
    """Formats p-values cleanly for academic figure annotations."""
    if p_val < 1e-4:
        return f"{p_val:.1e}"
    if p_val < 0.001:
        return "< 0.001"
    return f"{p_val:.3f}"


def _format_delta(delta: float) -> str:
    """Formats signed GAMM group shift to readable precision across feature scales."""
    return f"{delta:+.2f}" if abs(delta) >= 1.0 else f"{delta:+.4f}"


def plot_single_spaghetti_gamm(
    agg_df: pd.DataFrame,
    stats_meta: Dict[str, Any],
    gamm_curves: pd.DataFrame,
    col: str,
    title: str,
    ylabel: str,
    out_path: Path,
) -> Path:
    """
    Renders a single-panel 300 DPI figure combining individual field spaghetti lines,
    GAMM population-marginal smooth curves (+ 95% CI ribbon), and a lower-left summary
    box reporting per-label sample/pixel counts and GAMM Likelihood Ratio Test results.

    Parameters
    ----------
    agg_df : pd.DataFrame
        Aggregated field-status-date trajectory DataFrame for `col`.
    stats_meta : Dict[str, Any]
        Dataset counts and GAMM LRT statistics dictionary.
    gamm_curves : pd.DataFrame
        GAMM fitted smooth curve predictions and 95% CIs per Status over DBS.
    col : str
        Column name being plotted on the Y-axis.
    title : str
        Plot title.
    ylabel : str
        Y-axis label.
    out_path : Path
        Output PNG filepath.

    Returns
    -------
    Path
        Path to the saved 300 DPI PNG image.
    """
    fig, ax = plt.subplots(figsize=(11.0, 6.8), dpi=300)

    for status, color in PALETTE.items():
        subset = agg_df[(agg_df["Status"] == status) & (agg_df[col].notna())]
        if subset.empty:
            continue

        # Individual field trajectories (spaghetti)
        sns.lineplot(
            data=subset,
            x="Days_Before_Sample",
            y=col,
            units="Field",
            estimator=None,
            color=color,
            alpha=0.16,
            linewidth=1.3,
            ax=ax,
        )

        # GAMM population-marginal smooth curve + 95% CI ribbon
        curve_sub = gamm_curves[gamm_curves["Status"] == status].sort_values("Days_Before_Sample")
        ax.fill_between(
            curve_sub["Days_Before_Sample"],
            curve_sub["ci_low"],
            curve_sub["ci_high"],
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        ax.plot(
            curve_sub["Days_Before_Sample"],
            curve_sub["pred"],
            color=color,
            linewidth=4.0,
            solid_capstyle="round",
        )

    ax.set_title(title, fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Days Before Sampling (Chronological →)", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.margins(y=0.12)

    # Reverse X-axis so time flows chronologically toward sampling (DBS -> 0)
    x_min, x_max = ax.get_xlim()
    if x_min < x_max:
        ax.set_xlim(x_max, x_min)

    delta_str = _format_delta(stats_meta["gamm_delta"])
    p_lvl_str = _format_p(stats_meta["gamm_p_level"])
    p_shp_str = _format_p(stats_meta["gamm_p_shape"])
    p_all_str = _format_p(stats_meta["gamm_p_overall"])

    stats_text = (
        f"Dataset Summary ($N = {stats_meta['n_fields']}$ fields):\n"
        f"• Healthy (Aleket = 0): {stats_meta['n_samples_healthy']:,} samples | {stats_meta['n_pixels_healthy']:,} pixels\n"
        f"• Infected (Aleket > 0): {stats_meta['n_samples_infected']:,} samples | {stats_meta['n_pixels_infected']:,} pixels\n"
        f"• Total: {stats_meta['n_samples_total']:,} samples | {stats_meta['n_pixels_total']:,} pixels ({stats_meta['n_pixel_obs_total']:,} obs)\n"
        f"GAMM [s(DBS)×Group + Era + (1|Field)]:\n"
        f"• Within-Field Shift Δ(Inf−H): {delta_str} (LRT p = {p_lvl_str})\n"
        f"• Shape p = {p_shp_str} | Overall p = {p_all_str} | Field ICC = {stats_meta['gamm_field_icc']:.2f}"
    )
    ax.text(
        0.025,
        0.035,
        stats_text,
        transform=ax.transAxes,
        fontsize=9.2,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", alpha=0.93, edgecolor="gray"),
    )

    custom_lines = [
        Line2D([0], [0], color=PALETTE["Healthy (Aleket = 0)"], lw=4.0),
        Line2D([0], [0], color=PALETTE["Infected (Aleket > 0)"], lw=4.0),
    ]
    ax.legend(
        custom_lines,
        ["Healthy GAMM Smooth (95% CI)", "Infected GAMM Smooth (95% CI)"],
        loc="upper left",
        fontsize=10.5,
        framealpha=0.93,
    )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    print("=" * 94)
    print("ALL-ERA PIXEL-LEVEL GAMM + SPAGHETTI ANALYSIS (SINGLE INDEX PER FIGURE)")
    print("=" * 94)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    old_pngs = sorted(OUTPUT_DIR.glob("*.png"))
    for old_png in old_pngs:
        old_png.unlink()
    print(f"Cleared {len(old_pngs)} previous PNG file(s) from {OUTPUT_DIR.name}/")

    feature_cols = [spec["col"] for spec in FEATURE_SPECS]
    master_df = load_all_era_pixel_data(DATASETS_DIR, ERAS, feature_cols)
    print(
        f"Loaded {len(master_df):,} labeled pixel-observations across "
        f"{master_df['Field'].nunique()} fields ({', '.join(ERAS)}).\n"
    )

    summary_rows: List[Dict[str, Any]] = []
    for idx, spec in enumerate(FEATURE_SPECS, start=1):
        col = spec["col"]
        agg_df, stats_meta, gamm_curves = aggregate_feature_trajectories(master_df, col)
        saved_path = plot_single_spaghetti_gamm(
            agg_df=agg_df,
            stats_meta=stats_meta,
            gamm_curves=gamm_curves,
            col=col,
            title=spec["title"],
            ylabel=spec["ylabel"],
            out_path=OUTPUT_DIR / spec["filename"],
        )
        summary_rows.append({"feature": col, "figure": saved_path.name, **stats_meta})
        print(
            f"[{idx:02d}/{len(FEATURE_SPECS)}] {saved_path.name:<56s} | "
            f"Δ={_format_delta(stats_meta['gamm_delta']):>8s} | "
            f"p_lvl={_format_p(stats_meta['gamm_p_level']):>7s} | "
            f"p_all={_format_p(stats_meta['gamm_p_overall']):>7s} | "
            f"ICC={stats_meta['gamm_field_icc']:.2f}"
        )

    csv_out = OUTPUT_DIR / "gamm_summary_all_indices.csv"
    pd.DataFrame(summary_rows).to_csv(csv_out, index=False)
    print(f"\nSaved GAMM summary table -> {csv_out}")
    print("Completed all single-index GAMM + spaghetti plots successfully.")


if __name__ == "__main__":
    main()
