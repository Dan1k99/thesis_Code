"""
Dataset Organization & Consolidation Script

This script collects, validates, and hierarchically structures all historical, 2025,
and 2026 broomrape research datasets into a unified `datasets/` directory tree.

Granularity Levels per Era:
- sample_level (Field / Sample level tabular features)
- pixel_level (Pixel-level index & GLCM texture features)
- 5_band (Raw 5-band pixel spectral signatures over time)
"""

import os
import shutil
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Base working directory
BASE_DIR: Path = Path(__file__).parent.resolve()
TARGET_DATASETS_DIR: Path = BASE_DIR / "datasets"

# Mapping source directories to target era and granularity level
SOURCE_TARGET_MAPPING: Dict[str, Tuple[str, str]] = {
    "field_temporal_datasets_long": ("historical", "sample_level"),
    "pixel_temporal_datasets_long": ("historical", "pixel_level"),
    "pixel_temporal_datasets_long_historical_5bands": ("historical", "5_band"),
    "field_temporal_datasets_long_2025": ("2025", "sample_level"),
    "pixel_temporal_datasets_long_2025": ("2025", "pixel_level"),
    "pixel_temporal_datasets_long_2025_5bands": ("2025", "5_band"),
    "field_temporal_datasets_long_2026": ("2026", "sample_level"),
    "pixel_temporal_datasets_long_2026": ("2026", "pixel_level"),
    "pixel_temporal_datasets_long_2026_5bands": ("2026", "5_band"),
}


def validate_and_copy_csv_file(src_file: Path, dst_dir: Path) -> bool:
    """
    Validates CSV file non-emptiness and copies it to the target directory.

    Parameters
    ----------
    src_file : Path
        Absolute path to the source CSV dataset.
    dst_dir : Path
        Target directory path.

    Returns
    -------
    bool
        True if copy succeeded, False otherwise.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_file: Path = dst_dir / src_file.name

    try:
        # Check non-empty file size
        if src_file.stat().st_size == 0:
            logger.warning(f"Skipping empty file: {src_file.name}")
            return False

        # Quick pandas read verification to ensure valid tabular schema
        df_head = pd.read_csv(src_file, nrows=2)
        if df_head.empty and len(df_head.columns) == 0:
            logger.warning(f"Skipping unparseable CSV file: {src_file.name}")
            return False

        shutil.copy2(src_file, dst_file)
        logger.info(f"Copied [{src_file.name}] ({src_file.stat().st_size / 1024:.1f} KB) -> {dst_dir.relative_to(BASE_DIR)}")
        return True
    except Exception as exc:
        logger.error(f"Failed to copy {src_file.name}: {exc}")
        return False


def organize_all_datasets() -> Dict[Tuple[str, str], int]:
    """
    Scans all source dataset directories and copies CSV files into the structured
    datasets/ master directory.

    Returns
    -------
    Dict[Tuple[str, str], int]
        Summary count of files copied per (era, granularity_level).
    """
    summary: Dict[Tuple[str, str], int] = {}

    logger.info("Starting Dataset Consolidation into 'datasets/' directory...")

    for src_dir_name, (era, level) in SOURCE_TARGET_MAPPING.items():
        src_path: Path = BASE_DIR / src_dir_name
        dst_path: Path = TARGET_DATASETS_DIR / era / level
        copied_count = 0

        if not src_path.exists():
            logger.info(f"Source directory '{src_dir_name}' does not exist. Ensuring target dir '{era}/{level}' exists.")
            dst_path.mkdir(parents=True, exist_ok=True)
            summary[(era, level)] = 0
            continue

        csv_files: List[Path] = list(src_path.glob("*.csv"))
        logger.info(f"Processing source '{src_dir_name}' ({len(csv_files)} files) -> datasets/{era}/{level}")

        for csv_file in csv_files:
            if validate_and_copy_csv_file(csv_file, dst_path):
                copied_count += 1

        summary[(era, level)] = copied_count

    return summary


def log_summary_report(summary: Dict[Tuple[str, str], int]) -> None:
    """
    Logs a structured report of all organized datasets.
    """
    logger.info("=" * 60)
    logger.info("DATASET ORGANIZATION SUMMARY")
    logger.info("=" * 60)
    total_files = 0
    for (era, level), count in summary.items():
        logger.info(f"  • datasets/{era}/{level:<15} : {count} CSV files")
        total_files += count
    logger.info("-" * 60)
    logger.info(f"Total CSV datasets organized: {total_files}")
    logger.info("=" * 60)


if __name__ == "__main__":
    summary_report = organize_all_datasets()
    log_summary_report(summary_report)
