"""Purge Outlier Scenes and Synchronize Clean Datasets & GUI.

This script:
1. Re-organizes 'outlier_images/' to strictly contain confirmed outliers:
   - Sde_Eliyahu_kemach_E (29/05/2011)
   - Maale_gilboa_makruz_2011 (29/05/2011)
   - Sde_Eliyahu_Kemach_W_2012 (29/05/2011)
   - Mesilot_mafrek_E_2011 (19/05/2011 & 16/05/2011)
   - Eden_gimel (19/05/2011 & 16/05/2011)
   - Monitor_GDD714 (18/05/2025 & 01/06/2025)
   - manara_160725 (02/06/2025)
   - TZ_airport_N_270526 (16/04/2026)
   (Removes Kfar_horash_2011 and Mesilot_um_savisa_2011).
2. Purges outlier data points across all long-table datasets:
   - field_temporal_datasets_long*
   - pixel_temporal_datasets_long*
   - datasets/*/*
3. Updates 'clean_tables/flagged_outliers.csv' and 'outlier_images/outliers_manifest.csv'.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import re
import shutil
from typing import Dict, List, Set, Tuple

import pandas as pd
import rasterio
from shapely.geometry import box

from field_index_visualizer import FieldCatalog

# Confirmed outlier definitions: (Field keyword, list of matching date representations)
CONFIRMED_OUTLIERS = [
    {
        "field_key": "manara_160725",
        "display_name": "manara_160725",
        "dates": ["01/06/2025", "02/06/2025", "30/06/2025", "2025-06-01", "2025-06-02", "2025-06-30", "20250601", "20250602", "20250630"],
        "reason": "Severe NDVI drop on 02/06/2025 and incomplete / half empty captures on 01/06/2025 (26.1%) and 30/06/2025 (43.5%)",
    },
    {
        "field_key": "Sde_Eliyahu_kemach_E",
        "display_name": "Sde_Eliyahu_kemach_E",
        "dates": ["29/05/2011", "2011-05-29", "20110529"],
        "reason": "Regional 2011 drop (0.232 vs expected 0.568)",
    },
    {
        "field_key": "Maale_gilboa_makruz_2011",
        "display_name": "Maale_gilboa_makruz_2011",
        "dates": ["29/05/2011", "2011-05-29", "20110529"],
        "reason": "Regional 2011 drop (0.293 vs expected 0.565)",
    },
    {
        "field_key": "Sde_Eliyahu_Kemach_W_2012",
        "display_name": "Sde_Eliyahu_Kemach_W_2012",
        "dates": ["29/05/2011", "2011-05-29", "20110529"],
        "reason": "Regional 2011 drop (0.196 vs expected 0.341)",
    },
    {
        "field_key": "Mesilot_mafrek_E_2011",
        "display_name": "Mesilot_mafrek_E_2011",
        "dates": ["19/05/2011", "16/05/2011", "2011-05-19", "2011-05-16", "20110519", "20110516"],
        "reason": "Mid-May 2011 unphysical drop (0.678 vs expected 0.761)",
    },
    {
        "field_key": "Eden_gimel",
        "display_name": "Eden_gimel",
        "dates": ["19/05/2011", "16/05/2011", "2011-05-19", "2011-05-16", "20110519", "20110516"],
        "reason": "Mid-May 2011 unphysical drop / cloud artifact",
    },
    {
        "field_key": "Monitor_GDD714",
        "display_name": "Monitor_GDD714_Broomrape_2025-06-05",
        "dates": ["18/05/2025", "2025-05-18", "20250518"],
        "reason": "V-dip plunge drop (0.304 vs expected 0.435)",
    },
    {
        "field_key": "Monitor_GDD714",
        "display_name": "Monitor_GDD714_Broomrape_2025-06-05",
        "dates": ["01/06/2025", "2025-06-01", "20250601"],
        "reason": "V-dip plunge drop (0.393 vs expected 0.546)",
    },
    {
        "field_key": "TZ_airport_N_270526",
        "display_name": "TZ_airport_N_270526",
        "dates": ["16/04/2026", "2026-04-16", "20260416"],
        "reason": "Severe single-date NDVI drop (0.240 vs expected 0.435)",
    },
    {
        "field_key": "Reem_damon_5",
        "display_name": "Reem_damon_5",
        "dates": ["27/05/2011", "2011-05-27", "20110527"],
        "reason": "Corrupted/partially missing capture (NDVI drop to 0.060)",
    },
    {
        "field_key": "Kfar_sald_shaked_east_240725",
        "display_name": "Kfar_sald_shaked_east_240725",
        "dates": ["01/06/2025", "08/06/2025", "14/06/2025", "2025-06-01", "2025-06-08", "2025-06-14", "20250601", "20250608", "20250614"],
        "reason": "Classic V-dip plunge drop (NDVI 0.092 vs 0.78) and incomplete/empty coverage",
    },
    {
        "field_key": "gonen_maagar_220725",
        "display_name": "gonen_maagar_220725",
        "dates": ["30/06/2025", "2025-06-30", "20250630"],
        "reason": "Incomplete raster capture / partly empty scene",
    },
    {
        "field_key": "rimonim_100725",
        "display_name": "rimonim_100725",
        "dates": ["29/05/2025", "2025-05-29", "20250529"],
        "reason": "Incomplete raster capture / unphysical drop (NDVI 0.231)",
    },
    {
        "field_key": "Havat_gadash_25",
        "display_name": "Havat_gadash_25",
        "dates": ["02/05/2025", "2025-05-02", "20250502"],
        "aliases": ["HavatGadash", "havat_gadash"],
        "reason": "V-dip plunge outlier (NDVI plunge to 0.075 vs expected 0.35+)",
    },
    {
        "field_key": "Havat_mataim_7.7.2025",
        "display_name": "Havat_mataim_7.7.2025",
        "dates": ["17/06/2025", "2025-06-17", "20250617"],
        "aliases": ["Havat_mataim"],
        "reason": "Incomplete / half empty raster capture (39.6% and 66.6% valid coverage)",
    },
    {
        "field_key": "Sasa_7_3.8.25",
        "display_name": "Sasa_7_3.8.25",
        "dates": ["30/06/2025", "2025-06-30", "20250630"],
        "aliases": ["Sasa_7"],
        "reason": "Incomplete / half empty raster capture (29.1% valid coverage)",
    },
]


def sync_outlier_images_folder(output_dir: str = "outlier_images") -> None:
    """Clear and repopulate outlier_images with confirmed outliers only."""
    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    mapping_csv = Path("data/chip_to_field_mapping.csv")
    mapping_df = pd.read_csv(mapping_csv) if mapping_csv.exists() else None

    # Collect available raw chips
    chip_dirs = ["data/raw_chips", "data/raw_chips_2025", "data/raw_chips_2026", "gadashAndGonenChips"]
    all_chips: List[str] = []
    for cd in chip_dirs:
        if os.path.exists(cd):
            for f in os.listdir(cd):
                if f.endswith(".tif") and "udm" not in f.lower():
                    all_chips.append(os.path.join(cd, f))

    manifest_records = []

    for entry in CONFIRMED_OUTLIERS:
        f_key = entry["field_key"]
        d_name = entry["display_name"]
        date_candidates = entry["dates"]
        reason = entry["reason"]

        matched_chips: List[str] = []

        # 1. Search in mapping_df
        if mapping_df is not None:
            f_keys = [f_key.lower()] + [a.lower() for a in entry.get("aliases", [])]
            for fk in f_keys:
                sub = mapping_df[mapping_df["Field_Name"].str.contains(fk, case=False, regex=False)]
                for _, m in sub.iterrows():
                    acq_d = str(m["Acquisition_Date"]).strip()
                    if any(acq_d in dc or dc in acq_d for dc in date_candidates):
                        p = os.path.join(m["Directory"], m["Filename"])
                        if os.path.exists(p) and p not in matched_chips:
                            matched_chips.append(p)

        # 2. Search all chips by date and name
        for cp in all_chips:
            c_name = os.path.basename(cp)
            if any(dc in c_name or dc.replace("-", "") in c_name for dc in date_candidates):
                keywords = [k.lower() for k in f_key.split("_") if len(k) >= 3 and not k.isdigit()]
                for a in entry.get("aliases", []):
                    keywords.extend([k.lower() for k in a.split("_") if len(k) >= 3 and not k.isdigit()])
                if any(kw in c_name.lower() or kw in cp.lower() for kw in keywords):
                    if cp not in matched_chips:
                        matched_chips.append(cp)

        # 3. Spatial intersection matching: finds all overlapping GeoTIFFs on disk
        catalog = FieldCatalog()
        poly = catalog.get_polygon(f_key)
        if poly is not None:
            poly_box = box(*poly.bounds)
            clean_dates = [dc.replace("-", "").replace("/", "") for dc in date_candidates]
            for cp in all_chips:
                c_name = os.path.basename(cp)
                if any(cd in c_name for cd in clean_dates):
                    try:
                        with rasterio.open(cp) as src:
                            if poly_box.intersects(box(*src.bounds)):
                                if cp not in matched_chips:
                                    matched_chips.append(cp)
                    except Exception:
                        pass

        copied_files = []
        for src in matched_chips:
            dest_name = f"{d_name}_{os.path.basename(src)}"
            dest_path = out_path / dest_name
            shutil.copy2(src, dest_path)
            copied_files.append(str(dest_path))

        manifest_records.append({
            "field": d_name,
            "target_dates": ", ".join(date_candidates[:2]),
            "reason": reason,
            "matched_rasters": len(matched_chips),
            "copied_files": "; ".join(copied_files) if copied_files else "No raw GeoTIFF on disk",
        })

    manifest_df = pd.DataFrame(manifest_records)
    manifest_df.to_csv(out_path / "outliers_manifest.csv", index=False)
    # Also update clean_tables/flagged_outliers.csv
    Path("clean_tables").mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv("clean_tables/flagged_outliers.csv", index=False)
    print(f"Synchronized {len(manifest_df)} confirmed outlier scenes in {output_dir}/")


def purge_chip_to_field_mapping() -> None:
    """Remove confirmed outlier records from data/chip_to_field_mapping.csv."""
    mapping_csv = Path("data/chip_to_field_mapping.csv")
    if not mapping_csv.exists():
        return

    df = pd.read_csv(mapping_csv)
    initial_len = len(df)
    drop_mask = pd.Series(False, index=df.index)

    for entry in CONFIRMED_OUTLIERS:
        f_keys = [entry["field_key"].lower()] + [a.lower() for a in entry.get("aliases", [])]
        field_mask = pd.Series(False, index=df.index)
        for fk in f_keys:
            field_mask = field_mask | df["Field_Name"].astype(str).str.lower().str.contains(fk, regex=False)
        date_mask = pd.Series(False, index=df.index)
        for dc in entry["dates"]:
            clean_d = dc.replace("-", "").replace("/", "")
            date_mask = date_mask | (
                df["Acquisition_Date"].astype(str).str.contains(dc, regex=False)
                | df["Acquisition_Date"].astype(str).str.contains(clean_d, regex=False)
                | df["Filename"].astype(str).str.contains(clean_d, regex=False)
            )
        drop_mask = drop_mask | (field_mask & date_mask)

    purged_df = df[~drop_mask].copy()
    purged_count = initial_len - len(purged_df)
    if purged_count > 0:
        purged_df.to_csv(mapping_csv, index=False)
        print(f"Purged {purged_count} outlier rows from data/chip_to_field_mapping.csv")


def purge_datasets() -> None:
    """Purge outlier image rows from all CSV datasets across the project."""
    folders = [
        "field_temporal_datasets_long",
        "field_temporal_datasets_long_2025",
        "field_temporal_datasets_long_2026",
        "pixel_temporal_datasets_long",
        "pixel_temporal_datasets_long_2025",
        "pixel_temporal_datasets_long_2026",
        "pixel_temporal_datasets_long_2025_5bands",
        "pixel_temporal_datasets_long_2026_5bands",
        "pixel_temporal_datasets_long_historical_5bands",
        "datasets/historical/sample_level",
        "datasets/historical/pixel_level",
        "datasets/historical/5_band",
        "datasets/2025/sample_level",
        "datasets/2025/pixel_level",
        "datasets/2025/5_band",
        "datasets/2026/sample_level",
        "datasets/2026/pixel_level",
        "datasets/2026/5_band",
    ]

    total_purged_rows = 0
    modified_files_count = 0

    for folder in folders:
        folder_path = Path(folder)
        if not folder_path.exists():
            continue

        for csv_file in folder_path.glob("*.csv"):
            fname_lower = csv_file.stem.lower()

            # Find if this file belongs to an outlier field
            matching_outlier_entries = []
            for entry in CONFIRMED_OUTLIERS:
                f_keys = [entry["field_key"].lower()] + [a.lower() for a in entry.get("aliases", [])]
                if any(fk in fname_lower for fk in f_keys):
                    matching_outlier_entries.append(entry)

            if not matching_outlier_entries:
                continue

            try:
                df = pd.read_csv(csv_file)
            except Exception as e:
                print(f"Warning: Could not read {csv_file}: {e}")
                continue

            if "date" not in df.columns:
                continue

            initial_len = len(df)
            drop_mask = pd.Series(False, index=df.index)

            for entry in matching_outlier_entries:
                for target_date in entry["dates"]:
                    # Check string match
                    drop_mask = drop_mask | (df["date"].astype(str).str.contains(target_date, regex=False))

            purged_df = df[~drop_mask].copy()
            purged_count = initial_len - len(purged_df)

            if purged_count > 0:
                purged_df.to_csv(csv_file, index=False)
                total_purged_rows += purged_count
                modified_files_count += 1
                print(f"Purged {purged_count} rows from: {csv_file}")

    print(f"\nSuccessfully purged {total_purged_rows} outlier rows across {modified_files_count} dataset CSV files.")


if __name__ == "__main__":
    print("=======================================================")
    print(" 1. Synchronizing outlier_images/ Folder & Manifest")
    print("=======================================================")
    sync_outlier_images_folder()

    print("\n=======================================================")
    print(" 2. Purging Outlier Records from Chip-to-Field Mapping")
    print("=======================================================")
    purge_chip_to_field_mapping()

    print("\n=======================================================")
    print(" 3. Purging Outlier Records from All Datasets")
    print("=======================================================")
    purge_datasets()

