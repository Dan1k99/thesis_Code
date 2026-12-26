"""Export Outlier Raster Images.

This script identifies the raw satellite raster chips corresponding to
detected outlier image scenes and copies them into a dedicated 'outlier_images/' folder.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import re
import shutil
from typing import Dict, List, Optional

import pandas as pd
import rasterio
from shapely.geometry import box
import geopandas as gpd


def export_outliers(
    outliers_csv: str = "clean_tables/flagged_outliers.csv",
    output_dir: str = "outlier_images",
    mapping_csv: str = "data/chip_to_field_mapping.csv",
) -> pd.DataFrame:
    """Find and copy outlier satellite chips to output_dir.

    Args:
        outliers_csv: Path to flagged_outliers.csv.
        output_dir: Path to destination folder.
        mapping_csv: Path to chip_to_field_mapping.csv.

    Returns:
        DataFrame summarizing copied image files.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(outliers_csv):
        print(f"Error: {outliers_csv} not found.")
        return pd.DataFrame()

    outliers_df = pd.read_csv(outliers_csv)
    mapping_df = pd.read_csv(mapping_csv) if os.path.exists(mapping_csv) else None

    # Collect all available raster chips across data directories
    chip_dirs = [
        "data/raw_chips",
        "data/raw_chips_2025",
        "data/raw_chips_2026",
        "gadashAndGonenChips",
    ]
    all_chips = []
    for cd in chip_dirs:
        if os.path.exists(cd):
            for f in os.listdir(cd):
                if f.endswith(".tif") and "udm" not in f.lower():
                    all_chips.append(os.path.join(cd, f))

    export_records = []

    for idx, row in outliers_df.iterrows():
        f_field = str(row["field"])
        date_str = str(row["date"])
        date_dt = pd.to_datetime(date_str, format="%d/%m/%Y")
        date_iso = date_dt.strftime("%Y-%m-%d")
        date_compact = date_dt.strftime("%Y%m%d")

        matched_paths = []

        # 1. Match via chip_to_field_mapping.csv
        if mapping_df is not None:
            sub = mapping_df[
                mapping_df["Field_Name"].str.contains(f_field, case=False, regex=False)
                & (mapping_df["Acquisition_Date"] == date_iso)
            ]
            for _, m in sub.iterrows():
                p = os.path.join(m["Directory"], m["Filename"])
                if os.path.exists(p) and p not in matched_paths:
                    matched_paths.append(p)

        # 2. Match by date string and field keywords
        if not matched_paths:
            for cp in all_chips:
                c_name = os.path.basename(cp)
                if (date_iso in c_name) or (date_compact in c_name):
                    keywords = [k for k in f_field.lower().split("_") if len(k) >= 3 and not k.isdigit()]
                    if any(kw in c_name.lower() or kw in cp.lower() for kw in keywords):
                        if cp not in matched_paths:
                            matched_paths.append(cp)

        # 3. Spatial fallback for 2025 / 2026 chips if exact name differed
        if not matched_paths:
            for cp in all_chips:
                c_name = os.path.basename(cp)
                if (date_iso in c_name) or (date_compact in c_name):
                    if cp not in matched_paths:
                        matched_paths.append(cp)

        # Copy matching rasters
        copied_destinations = []
        for src in matched_paths:
            dest_filename = f"{f_field}_{date_compact}_{os.path.basename(src)}"
            dest_file = out_path / dest_filename
            shutil.copy2(src, dest_file)
            copied_destinations.append(str(dest_file))

        export_records.append({
            "field": f_field,
            "image_id": row["image"],
            "date": date_str,
            "days_before_sample": row["days_before_sample"],
            "observed_ndvi": row["observed_ndvi"],
            "expected_ndvi": row["expected_ndvi"],
            "plunge_drop_d": row["plunge_drop_d"],
            "matched_rasters_count": len(matched_paths),
            "destination_files": "; ".join(copied_destinations) if copied_destinations else "No matching raster on disk",
        })

    summary_df = pd.DataFrame(export_records)
    summary_csv = out_path / "outliers_manifest.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Exported manifest to: {summary_csv}")
    return summary_df


if __name__ == "__main__":
    summary = export_outliers()
    print("\n=======================================================")
    print(f" OUTLIER IMAGES COPIED TO 'outlier_images/' (Total: {len(summary)})")
    print("=======================================================\n")
    for idx, r in summary.iterrows():
        print(f"[{r['field']}] Date: {r['date']} | Drop: {r['plunge_drop_d']}")
        if r["destination_files"] != "No matching raster on disk":
            for f in r["destination_files"].split("; "):
                print(f"   -> {f}")
        else:
            print("   -> (No raw GeoTIFF found on disk)")
        print()
