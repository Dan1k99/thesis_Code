"""
Script: fit_gonen_trajectories.py
Description: Fits Linear, Quadratic, Exponential Decay, and Sigmoid models to temporal trajectories 
             for each feature, subpolygon, and Aleket severity group in the Gonen 2025 dataset.
             Outputs R^2 and Akaike Information Criterion (AIC) for ALL candidate models without filtering.
"""

import os
import warnings
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# Suppress optimization warnings during fitting trials
warnings.filterwarnings("ignore")

# Define file paths
GPKG_PATH = Path("qgis/gonen_8_poly.gpkg")
PIXEL_CSV_PATH = Path("pixel_temporal_datasets_long_2025/Gonen_2025_pixel_features.csv")
JOINED_CSV_PATH = Path("clean_tables/gonen_subpolygons_pixels_joined.csv")
OUTPUT_CSV_PATH = Path("clean_tables/gonen_subpolygons_curve_fitting_results.csv")

# Feature mapping: (column_name, display_name)
FEATURES_TO_FIT: List[Tuple[str, str]] = [
    ("ndvi", "NDVI"),
    ("ndre", "NDRE"),
    ("gndvi", "GNDVI"),
    ("entropy_5x5", "Entropy (5x5)"),
    ("green", "Green Band"),
    ("homogeneity_5x5", "Homogeneity (5x5)"),
    ("asm_5x5", "ASM (5x5)"),
]

# Aleket grouping mapping
def map_aleket_label(val: float) -> Optional[str]:
    if pd.isna(val):
        return None
    val_int = int(val)
    if val_int == 0:
        return "0"
    elif val_int == 1:
        return "1"
    elif val_int in [2, 3]:
        return "2+3"
    return None

# Mathematical Fit Model Definitions
def linear_func(t: np.ndarray, m: float, c: float) -> np.ndarray:
    """Linear model: y = m * t + c"""
    return m * t + c

def quadratic_func(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Quadratic model: y = a * t^2 + b * t + c"""
    return a * (t ** 2) + b * t + c

def exp_decay_func(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Exponential Decay model: y = a * exp(-b * t) + c with overflow protection."""
    return a * np.exp(-np.clip(b * t, -50.0, 50.0)) + c

def sigmoid_func(t: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Sigmoid (4-Parameter Logistic) model: y = d + a / (1 + exp(b * (t - c)))"""
    return d + a / (1.0 + np.exp(np.clip(b * (t - c), -50.0, 50.0)))

def calculate_aic(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """Compute Akaike Information Criterion (AIC) for least-squares curve fitting."""
    n = len(y_true)
    rss = np.sum((y_true - y_pred) ** 2)
    if rss <= 0:
        rss = 1e-12
    return float(n * np.log(rss / n) + 2 * k)

def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R^2 (Coefficient of Determination)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0

def fit_all_models_for_trajectory(
    display_name: str, poly_name: str, group_label: str, t_days: np.ndarray, y_vals: np.ndarray
) -> List[Dict]:
    """
    Fits Linear, Quadratic, Exponential Decay, and Sigmoid models to (t_days, y_vals).
    Returns a list of dicts for ALL models evaluated.
    """
    model_records = []

    # 1. Linear Fit (k=2)
    try:
        popt, _ = curve_fit(linear_func, t_days, y_vals, p0=[0.0, np.mean(y_vals)], maxfev=5000)
        y_pred = linear_func(t_days, *popt)
        r2 = calculate_r2(y_vals, y_pred)
        aic = calculate_aic(y_vals, y_pred, k=2)
        params_str = f"m={popt[0]:.6f}, c={popt[1]:.4f}"
    except Exception:
        params_str, r2, aic = "Fitting_Failed", 0.0, np.nan

    model_records.append({
        "Feature": display_name,
        "Subpolygon": poly_name,
        "Aleket_Group": group_label,
        "Best_Function_Fit": "Linear",
        "Parameters": params_str,
        "R2_Score": round(r2, 4),
        "AIC": round(aic, 4) if not np.isnan(aic) else np.nan,
    })

    # 2. Quadratic Fit (k=3)
    try:
        popt, _ = curve_fit(quadratic_func, t_days, y_vals, p0=[0.0, 0.0, np.mean(y_vals)], maxfev=10000)
        y_pred = quadratic_func(t_days, *popt)
        r2 = calculate_r2(y_vals, y_pred)
        aic = calculate_aic(y_vals, y_pred, k=3)
        params_str = f"a={popt[0]:.6f}, b={popt[1]:.6f}, c={popt[2]:.4f}"
    except Exception:
        params_str, r2, aic = "Fitting_Failed", 0.0, np.nan

    model_records.append({
        "Feature": display_name,
        "Subpolygon": poly_name,
        "Aleket_Group": group_label,
        "Best_Function_Fit": "Quadratic",
        "Parameters": params_str,
        "R2_Score": round(r2, 4),
        "AIC": round(aic, 4) if not np.isnan(aic) else np.nan,
    })

    # 3. Exponential Decay Fit (k=3)
    try:
        best_r2, best_p, best_aic = -np.inf, None, np.nan
        guesses = [
            [y_vals[0] - y_vals[-1], 0.05, y_vals[-1]],
            [1.0, 0.01, np.mean(y_vals)],
            [-1.0, 0.01, np.mean(y_vals)],
        ]
        for p0 in guesses:
            try:
                popt, _ = curve_fit(exp_decay_func, t_days, y_vals, p0=p0, maxfev=10000)
                y_pred = exp_decay_func(t_days, *popt)
                r2_cur = calculate_r2(y_vals, y_pred)
                if r2_cur > best_r2:
                    best_r2 = r2_cur
                    best_p = popt
                    best_aic = calculate_aic(y_vals, y_pred, k=3)
            except Exception:
                continue
        if best_p is not None:
            params_str = f"a={best_p[0]:.6f}, b={best_p[1]:.6f}, c={best_p[2]:.4f}"
            r2, aic = best_r2, best_aic
        else:
            params_str, r2, aic = "Fitting_Failed", 0.0, np.nan
    except Exception:
        params_str, r2, aic = "Fitting_Failed", 0.0, np.nan

    model_records.append({
        "Feature": display_name,
        "Subpolygon": poly_name,
        "Aleket_Group": group_label,
        "Best_Function_Fit": "Exponential Decay",
        "Parameters": params_str,
        "R2_Score": round(r2, 4),
        "AIC": round(aic, 4) if not np.isnan(aic) else np.nan,
    })

    # 4. Sigmoid Fit (k=4)
    try:
        best_r2, best_p, best_aic = -np.inf, None, np.nan
        sig_guesses = [
            [y_vals[0] - y_vals[-1], 0.1, np.median(t_days), y_vals[-1]],
            [y_vals[-1] - y_vals[0], -0.1, np.median(t_days), y_vals[0]],
            [1.0, 0.05, 30.0, np.mean(y_vals)],
            [-1.0, -0.05, 30.0, np.mean(y_vals)],
        ]
        for p0 in sig_guesses:
            try:
                popt, _ = curve_fit(sigmoid_func, t_days, y_vals, p0=p0, maxfev=10000)
                y_pred = sigmoid_func(t_days, *popt)
                r2_cur = calculate_r2(y_vals, y_pred)
                if r2_cur > best_r2:
                    best_r2 = r2_cur
                    best_p = popt
                    best_aic = calculate_aic(y_vals, y_pred, k=4)
            except Exception:
                continue
        if best_p is not None:
            params_str = f"a={best_p[0]:.6f}, b={best_p[1]:.6f}, c={best_p[2]:.4f}, d={best_p[3]:.4f}"
            r2, aic = best_r2, best_aic
        else:
            params_str, r2, aic = "Fitting_Failed", 0.0, np.nan
    except Exception:
        params_str, r2, aic = "Fitting_Failed", 0.0, np.nan

    model_records.append({
        "Feature": display_name,
        "Subpolygon": poly_name,
        "Aleket_Group": group_label,
        "Best_Function_Fit": "Sigmoid",
        "Parameters": params_str,
        "R2_Score": round(r2, 4),
        "AIC": round(aic, 4) if not np.isnan(aic) else np.nan,
    })

    return model_records

def main() -> pd.DataFrame:
    print("Loading pixel dataset...")
    if JOINED_CSV_PATH.exists():
        df_joined = pd.read_csv(JOINED_CSV_PATH, encoding="utf-8")
    else:
        gdf_subpolys = gpd.read_file(GPKG_PATH)
        df_pixels = pd.read_csv(PIXEL_CSV_PATH, encoding="utf-8")
        df_pixels = df_pixels[df_pixels["date"] != "18/05/2025"].copy()
        gdf_pixels = gpd.GeoDataFrame(
            df_pixels,
            geometry=gpd.points_from_xy(df_pixels["long"], df_pixels["lat"]),
            crs="EPSG:4326",
        )
        gdf_pixels_proj = gdf_pixels.to_crs(gdf_subpolys.crs)
        df_joined = pd.DataFrame(
            gpd.sjoin(gdf_pixels_proj, gdf_subpolys, how="inner", predicate="intersects").drop(columns=["geometry"])
        )

    df_joined["date_dt"] = pd.to_datetime(df_joined["date"], format="%d/%m/%Y")
    df_joined["aleket_group"] = df_joined["Aleket_cnt"].apply(map_aleket_label)

    gdf_filtered = df_joined[df_joined["aleket_group"].notna()].copy()
    min_date = gdf_filtered["date_dt"].min()
    gdf_filtered["t_days"] = (gdf_filtered["date_dt"] - min_date).dt.days

    subpolygons = sorted(gdf_filtered["layer"].unique())
    aleket_groups = ["0", "1", "2+3"]

    results = []

    for col_name, display_name in FEATURES_TO_FIT:
        print(f"Processing feature: {display_name} ({col_name})...")
        grouped = (
            gdf_filtered.groupby(["layer", "aleket_group", "date_dt", "t_days"])[col_name]
            .mean()
            .reset_index()
            .sort_values("date_dt")
        )

        for poly_name in subpolygons:
            for group_label in aleket_groups:
                sub_df = grouped[
                    (grouped["layer"] == poly_name) & (grouped["aleket_group"] == group_label)
                ]

                if len(sub_df) < 3:
                    continue

                t_days = sub_df["t_days"].values.astype(float)
                y_vals = sub_df[col_name].values.astype(float)

                records = fit_all_models_for_trajectory(display_name, poly_name, group_label, t_days, y_vals)
                results.extend(records)

    df_results = pd.DataFrame(results)

    # Assert tabular schema integrity
    assert not df_results.empty, "Error: Curve fitting output table is empty."
    assert set(df_results["Aleket_Group"].unique()).issubset({"0", "1", "2+3"}), "Invalid Aleket groups."
    assert "AIC" in df_results.columns, "Missing AIC column in output schema."

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        df_results.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8")
        print(f"\n[SUCCESS] Updated curve fitting results saved directly to {OUTPUT_CSV_PATH}")
    except PermissionError:
        temp_path = OUTPUT_CSV_PATH.with_suffix(".tmp.csv")
        df_results.to_csv(temp_path, index=False, encoding="utf-8")
        print(f"[WARNING] Could not overwrite open file {OUTPUT_CSV_PATH}. Saved to {temp_path} instead.")

    return df_results

if __name__ == "__main__":
    df_res = main()
    print(f"\nTotal fitted rows (all candidate models shown): {len(df_res)}")
    print("\nFirst 16 rows of updated results table:")
    print(df_res.head(16).to_string(index=False))
