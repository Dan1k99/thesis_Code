"""
Build `dataset_tier2_20m_buffer` (Directory & Colab-Ready `.zip` Archive) from `datasets_tier2_pixel_level.zip`.

This script:
1. Reads all 31 multi-era `*_pixel_features.csv` files from `datasets_tier2_pixel_level.zip`.
2. Applies the 20-meter inward border buffer (`distance_from_border > 20.0` meters in UTM Zone 36N `EPSG:32636`):
   - For labeled ground-truth pixels (`Aleket_cnt` is not NaN) located within <= 20.0 m of the field border,
     sets `Aleket_cnt = NaN` so they are excluded from model training and evaluation, while preserving all
     pixel coordinates (`lat`, `long`) in the CSV so that `_build_utm36n_footprint` in `colab_deep_tier2_vi.ipynb`
     still renders each field's true full metric polygon outline in light gray.
   - Drops any field that has 0 remaining labeled pixels after the 20.0 m border buffer (e.g., `Havat_gadash_25`,
     whose maximum distance from border is 19.63 m).
3. Exports both:
   - `dataset_tier2_20m_buffer/` (structured directory containing `datasets/{era}/pixel_level/*_pixel_features.csv`)
   - `dataset_tier2_20m_buffer.zip` (Colab-ready archive with internal paths `datasets/{era}/pixel_level/*_pixel_features.csv`).
"""

from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

BASE_DIR: Path = Path(__file__).parent.resolve()
SRC_ZIP_PATH: Path = BASE_DIR / "datasets_tier2_pixel_level.zip"
OUT_DIR_PATH: Path = BASE_DIR / "dataset_tier2_20m_buffer"
OUT_ZIP_PATH: Path = BASE_DIR / "dataset_tier2_20m_buffer.zip"
BORDER_BUFFER_M: float = 20.0


def build_tier2_20m_buffer_dataset(
    src_zip: Path = SRC_ZIP_PATH,
    out_dir: Path = OUT_DIR_PATH,
    out_zip: Path = OUT_ZIP_PATH,
    border_buffer_m: float = BORDER_BUFFER_M,
) -> pd.DataFrame:
    """
    Constructs the 20m border-filtered Tier 2 pixel-level dataset folder and ZIP archive.

    Parameters
    ----------
    src_zip : Path
        Path to source `datasets_tier2_pixel_level.zip`.
    out_dir : Path
        Output directory path (`dataset_tier2_20m_buffer`).
    out_zip : Path
        Output zip archive path (`dataset_tier2_20m_buffer.zip`).
    border_buffer_m : float
        Minimum metric distance from field boundary (in meters, EPSG:32636) required
        for a labeled pixel to be retained (`distance_from_border > border_buffer_m`).

    Returns
    -------
    pd.DataFrame
        Summary statistics table per field before and after 20m border filtering.
    """
    if not src_zip.exists():
        raise FileNotFoundError(f"Source archive not found: {src_zip}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []

    with zipfile.ZipFile(src_zip, mode="r") as zf_in, zipfile.ZipFile(
        out_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf_out:
        csv_entries: List[str] = sorted(
            [name for name in zf_in.namelist() if name.endswith("_pixel_features.csv")]
        )

        for rel_csv_path in csv_entries:
            df = pd.read_csv(zf_in.open(rel_csv_path), low_memory=False)
            if "distance_from_border" not in df.columns or "Aleket_cnt" not in df.columns:
                raise ValueError(
                    f"Missing required columns ('distance_from_border', 'Aleket_cnt') in {rel_csv_path}"
                )

            # Unique pixel statistics before filtering
            df_px = df.drop_duplicates(subset=["Pixel_ID"], keep="first")
            tot_px = int(len(df_px))
            lbl_before = int(df_px["Aleket_cnt"].notna().sum())

            # Identify pixels inside the 20m border buffer (distance_from_border <= 20.0m)
            border_mask = df["distance_from_border"].astype(float) <= border_buffer_m
            df_filtered = df.copy()
            # Mask out labels within <= 20m of the border while keeping pixel coordinates for full field footprint
            df_filtered.loc[border_mask, "Aleket_cnt"] = np.nan

            df_px_after = df_filtered.drop_duplicates(subset=["Pixel_ID"], keep="first")
            lbl_after = int(df_px_after["Aleket_cnt"].notna().sum())
            removed_lbl_px = lbl_before - lbl_after

            parts = Path(rel_csv_path).parts
            era = parts[1] if len(parts) >= 3 else "unknown"
            field_name = Path(rel_csv_path).stem.replace("_pixel_features", "")

            if lbl_after == 0:
                summary_rows.append(
                    {
                        "Era": era,
                        "Field": field_name,
                        "Total_Field_Px": tot_px,
                        "Labeled_Px_Before": lbl_before,
                        "Removed_Border_Px": removed_lbl_px,
                        "Labeled_Px_After_20m": lbl_after,
                        "Status": "EXCLUDED (0 core pixels > 20m)",
                    }
                )
                continue

            # Save CSV to structured directory `dataset_tier2_20m_buffer/datasets/{era}/pixel_level/...`
            target_file_path = out_dir / rel_csv_path
            target_file_path.parent.mkdir(parents=True, exist_ok=True)
            csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
            target_file_path.write_bytes(csv_bytes)

            # Write to `dataset_tier2_20m_buffer.zip` under `datasets/{era}/pixel_level/...`
            zf_out.writestr(rel_csv_path, csv_bytes)

            summary_rows.append(
                {
                    "Era": era,
                    "Field": field_name,
                    "Total_Field_Px": tot_px,
                    "Labeled_Px_Before": lbl_before,
                    "Removed_Border_Px": removed_lbl_px,
                    "Labeled_Px_After_20m": lbl_after,
                    "Status": "INCLUDED",
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "border_20m_filtering_summary.csv", index=False)
    return summary_df


if __name__ == "__main__":
    print(f"Building 20m border-filtered Tier 2 dataset from: {SRC_ZIP_PATH.name}...")
    df_summary = build_tier2_20m_buffer_dataset()
    print(df_summary.to_string(index=False))
    inc = df_summary[df_summary["Status"] == "INCLUDED"]
    print("-" * 80)
    print(
        f"Retained Fields       : {len(inc)} / {len(df_summary)} fields "
        f"(Excluded: {len(df_summary) - len(inc)})"
    )
    print(
        f"Labeled Pixels Before : {df_summary['Labeled_Px_Before'].sum():,} px"
    )
    print(
        f"Removed Edge Pixels   : {df_summary['Removed_Border_Px'].sum():,} px (<= {BORDER_BUFFER_M:.1f}m from border)"
    )
    print(
        f"Core Labeled Pixels   : {df_summary['Labeled_Px_After_20m'].sum():,} px (> {BORDER_BUFFER_M:.1f}m from border)"
    )
    print(
        f"Folder Output         : {OUT_DIR_PATH.resolve()}"
    )
    print(
        f"ZIP Archive Output    : {OUT_ZIP_PATH.resolve()} ({OUT_ZIP_PATH.stat().st_size / (1024**2):.2f} MB)"
    )
