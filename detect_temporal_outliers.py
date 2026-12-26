"""Temporal Satellite Outlier Detection Module.

This script implements a physics-informed 'V-Dip' residual filter to detect
unphysical satellite scenes (clouds, shadows, sensor dropouts) characterized
by an unphysical plunge and recovery drop across agricultural field time series.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class TemporalOutlierDetector:
    """Detects unphysical temporal drops (V-dips: drop & plunge) in NDVI time series.

    Attributes:
        d_threshold (float): Minimum drop in NDVI below linear interpolation to be flagged.
        require_preceding_drop (bool): If True, requires y_i < y_{i-1} (true drop from previous date).
    """

    def __init__(
        self,
        d_threshold: float = 0.08,
        require_preceding_drop: bool = True,
    ) -> None:
        """Initialize detector hyperparameters.

        Args:
            d_threshold: Minimum plunge drop (hat{y}_i - y_i) threshold.
            require_preceding_drop: Whether observed NDVI must drop below the previous date.
        """
        self.d_threshold = d_threshold
        self.require_preceding_drop = require_preceding_drop

    def detect_field_outliers(
        self,
        df: pd.DataFrame,
        field_name: str,
        index_col: str = "ndvi",
    ) -> List[Dict[str, Union[str, int, float]]]:
        """Detect outlier image dates for a single field long-table dataframe.

        Args:
            df: Input long-table DataFrame containing ['date', 'Days_Before_Sample', 'image', index_col].
            field_name: Name or filename of the agricultural field.
            index_col: Column name of the vegetation index (default: 'ndvi').

        Returns:
            List of dictionaries, each describing a flagged outlier scene.
        """
        if index_col not in df.columns or "Days_Before_Sample" not in df.columns:
            return []

        # Parse date and aggregate field-level mean per acquisition
        df_copy = df.copy()
        df_copy["date_dt"] = pd.to_datetime(df_copy["date"], format="%d/%m/%Y", errors="coerce")

        agg = (
            df_copy.groupby(["date_dt", "Days_Before_Sample", "image"])[index_col]
            .mean()
            .reset_index()
        )
        # Sort chronologically (from earliest acquisition to latest sampling date)
        agg = agg.sort_values("Days_Before_Sample", ascending=False).reset_index(drop=True)

        # Drop NaN values so interpolation connects true valid temporal neighbors
        valid_agg = agg.dropna(subset=[index_col]).reset_index(drop=True)
        n_dates = len(valid_agg)
        if n_dates < 3:
            # A true V-dip requires at least 3 valid temporal points (t_{i-1}, t_i, t_{i+1})
            return []

        t = valid_agg["Days_Before_Sample"].values
        y = valid_agg[index_col].values
        outliers: List[Dict[str, Union[str, int, float]]] = []

        # Check Interior Dates for V-Dip Plunges
        for i in range(1, n_dates - 1):
            t_prev, t_curr, t_next = t[i - 1], t[i], t[i + 1]
            y_prev, y_curr, y_next = y[i - 1], y[i], y[i + 1]

            dt_total = t_prev - t_next
            if dt_total == 0:
                continue

            # Linear expected interpolation between non-NaN neighbors
            y_hat = y_prev + (y_next - y_prev) * ((t_prev - t_curr) / dt_total)
            d_i = y_hat - y_curr

            # Must satisfy plunge threshold
            if d_i >= self.d_threshold:
                # Require actual drop from previous point if requested
                if self.require_preceding_drop and y_curr >= y_prev:
                    continue

                outliers.append({
                    "field": field_name,
                    "image": int(valid_agg.loc[i, "image"]),
                    "date": valid_agg.loc[i, "date_dt"].strftime("%d/%m/%Y"),
                    "days_before_sample": int(t_curr),
                    "observed_ndvi": round(float(y_curr), 4),
                    "expected_ndvi": round(float(y_hat), 4),
                    "plunge_drop_d": round(float(d_i), 4),
                    "outlier_type": "V-Dip Plunge & Recovery",
                    "reason": f"Observed {y_curr:.3f} plunged by {d_i:.3f} below expected {y_hat:.3f} (prev={y_prev:.3f}, next={y_next:.3f})",
                })

        return outliers

    def scan_directory(
        self,
        patterns: List[str],
    ) -> pd.DataFrame:
        """Scan multiple directories of long-table CSVs and detect all outliers.

        Args:
            patterns: List of glob patterns matching field long-table CSVs.

        Returns:
            DataFrame containing all flagged outlier images across datasets.
        """
        all_outliers: List[Dict[str, Union[str, int, float]]] = []
        matched_files: List[str] = []

        for p in patterns:
            matched_files.extend(glob.glob(p))

        for file_path in sorted(set(matched_files)):
            try:
                df = pd.read_csv(file_path)
            except Exception as err:
                print(f"Warning: Failed to read {file_path}: {err}")
                continue

            clean_name = (
                Path(file_path)
                .stem.replace("Boundary_Fields_Addition_2010-12 — ", "")
                .replace("Boundary_Fields_Baseline_2011 — ", "")
                .replace("fields_2010 — ", "")
                .replace("_long_features", "")
            )

            field_outliers = self.detect_field_outliers(df, clean_name)
            all_outliers.extend(field_outliers)

        return pd.DataFrame(all_outliers)


def plot_outlier_trajectories(
    outliers_df: pd.DataFrame,
    output_path: Path = Path("visualizations_outliers/outlier_trajectories.png"),
) -> None:
    """Generate high-resolution (300 DPI) publication-ready diagnostic plots of outlier fields.

    Args:
        outliers_df: DataFrame of detected outliers.
        output_path: Destination path for the saved figure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rc("font", size=10)

    unique_fields = outliers_df["field"].unique()
    n_fields = len(unique_fields)
    if n_fields == 0:
        return

    cols = 3
    rows = int(np.ceil(n_fields / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 3.5), sharey=False)
    axes_flat = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    # Search for matching files
    all_files = glob.glob("field_temporal_datasets_long*/*.csv")

    for idx, field in enumerate(unique_fields):
        ax = axes_flat[idx]
        field_files = [f for f in all_files if field in f]
        if not field_files:
            continue

        df = pd.read_csv(field_files[0])
        df["date_dt"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
        agg = df.groupby(["date_dt", "Days_Before_Sample"])["ndvi"].mean().reset_index()
        agg = agg.sort_values("Days_Before_Sample", ascending=False).dropna(subset=["ndvi"])

        # Plot full trajectory
        ax.plot(
            agg["Days_Before_Sample"],
            agg["ndvi"],
            marker="o",
            color="#2b5c8f",
            linewidth=1.8,
            label="Observed NDVI",
        )

        # Highlight outliers
        field_outliers = outliers_df[outliers_df["field"] == field]
        for _, row in field_outliers.iterrows():
            dbs = row["days_before_sample"]
            ndvi_val = row["observed_ndvi"]
            d_drop = row["plunge_drop_d"]
            ax.scatter(
                dbs,
                ndvi_val,
                color="#d62728",
                s=120,
                zorder=5,
                edgecolor="black",
                linewidth=1.2,
                label="Flagged Outlier" if idx == 0 else "",
            )
            ax.annotate(
                f"{row['date']}\nDrop: {d_drop:.2f}",
                (dbs, ndvi_val),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8,
                weight="bold",
                color="#d62728",
            )

        ax.invert_xaxis()
        ax.set_title(field, fontsize=10, weight="bold")
        ax.set_xlabel("Days Before Sampling")
        ax.set_ylabel("Mean NDVI")
        ax.grid(True, linestyle="--", alpha=0.5)

    # Hide extra unused subplots
    for j in range(idx + 1, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved diagnostic plots to {output_path}")


def main() -> None:
    """CLI entry point for temporal outlier detection."""
    parser = argparse.ArgumentParser(description="Detect unphysical outlier scenes in satellite time series.")
    parser.add_argument("--d_threshold", type=float, default=0.08, help="Plunge drop threshold (default: 0.08)")
    parser.add_argument("--export_csv", type=str, default="clean_tables/flagged_outliers.csv", help="Path to export outlier summary CSV")
    parser.add_argument("--plot", action="store_true", help="Generate 300 DPI diagnostic spaghetti trajectory plots")
    args = parser.parse_args()

    detector = TemporalOutlierDetector(
        d_threshold=args.d_threshold,
        require_preceding_drop=True,
    )

    patterns = [
        "field_temporal_datasets_long/*.csv",
        "field_temporal_datasets_long_2025/*.csv",
        "field_temporal_datasets_long_2026/*.csv",
    ]

    outliers_df = detector.scan_directory(patterns)
    print(f"\n=======================================================")
    print(f" TEMPORAL OUTLIER DETECTION RESULTS (d_threshold={args.d_threshold})")
    print(f" Total Flagged Outlier Scenes: {len(outliers_df)}")
    print(f"=======================================================\n")

    cols_to_show = ["field", "image", "date", "days_before_sample", "observed_ndvi", "expected_ndvi", "plunge_drop_d", "outlier_type"]
    print(outliers_df[cols_to_show].to_string(index=False))

    # Export CSV
    export_path = Path(args.export_csv)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    outliers_df.to_csv(export_path, index=False)
    print(f"\nExported flagged outliers table to: {export_path}")

    if args.plot:
        plot_outlier_trajectories(outliers_df)


if __name__ == "__main__":
    main()
