"""
Read-only Planet Quick-Search dry-run audit for 2025-era tomato fields across
5 consecutive historical seasons (2020-2024).

Strictly READ-ONLY:
- Uses ONLY the free Planet Data API (`GET /data/v1/item-types` and
  `POST /data/v1/quick-search`).
- NEVER submits Planet Orders API requests and consumes ZERO download quota.

For each of the 10 canonical 2025 fields:
- Uses the exact same field polygon (from `qgis/cached_field_polygons_32636.gpkg`)
  across every historical season.
- Anchors each prior season to the field's exact 2025 sample month/day in Israel
  local time (`Asia/Jerusalem`), looking back `window_days` (default 56 days,
  matching `pipeline.ipynb` Cell 50).
- Verifies full-field spatial coverage in metric UTM Zone 36N (`EPSG:32636`),
  checks which of the 5 required spectral bands (`Blue, Green, Red, RedEdge, NIR`)
  and `udm2` cloud mask are genuinely present (never substituting proxy bands),
  checks `:download` token permissions, applies the 2025 `>= 4 day` temporal
  pruning, and exports ready-to-inspect CSV manifests and quota forecasts.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

# Deterministic seed for reproducibility
np.random.seed(42)

# Planet Data API (read-only, zero quota)
ITEM_TYPES_URL: str = "https://api.planet.com/data/v1/item-types"
QUICK_SEARCH_URL: str = "https://api.planet.com/data/v1/quick-search"

# Spatial & temporal constants
METRIC_EPSG: int = 32636
WGS84_EPSG: int = 4326
ISRAEL_TZ: ZoneInfo = ZoneInfo("Asia/Jerusalem")
REQUIRED_5_BANDS: Tuple[str, ...] = ("Blue", "Green", "Red", "RedEdge", "NIR")


@dataclass(frozen=True)
class Field2025Spec:
    """Canonical specification for a 2025-era field."""

    field_name: str
    polygon_key: str
    sample_date_2025: date


# Exact 10 canonical 2025-era fields verified from datasets/2025/sample_level/
# and qgis/cached_field_polygons_32636.gpkg.
FIELDS_2025: Tuple[Field2025Spec, ...] = (
    Field2025Spec(
        field_name="Monitor_GDD714_Broomrape_2025-06-05",
        polygon_key="Havat_gadash_25",
        sample_date_2025=date(2025, 6, 5),
    ),
    Field2025Spec(
        field_name="Broomrape_Sampling_Gonen_2025-06-30",
        polygon_key="Gonen_2025",
        sample_date_2025=date(2025, 6, 30),
    ),
    Field2025Spec(
        field_name="Havat_mataim_7.7.2025",
        polygon_key="Havat_mataim_7.7.2025_poly",
        sample_date_2025=date(2025, 7, 7),
    ),
    Field2025Spec(
        field_name="rimonim_100725",
        polygon_key="rimonim_100725_poly",
        sample_date_2025=date(2025, 7, 10),
    ),
    Field2025Spec(
        field_name="manara_160725",
        polygon_key="manara_160725_poly",
        sample_date_2025=date(2025, 7, 16),
    ),
    Field2025Spec(
        field_name="gonen_maagar_220725",
        polygon_key="gonen_maagar_220725_poly",
        sample_date_2025=date(2025, 7, 22),
    ),
    Field2025Spec(
        field_name="Kfar_sald_shaked_east_240725",
        polygon_key="Kfar_sald_shaked_east_240725_poly",
        sample_date_2025=date(2025, 7, 24),
    ),
    Field2025Spec(
        field_name="Shamir_har_100725",
        polygon_key="Shamir_har_100725_poly",
        sample_date_2025=date(2025, 7, 24),
    ),
    Field2025Spec(
        field_name="Sasa_7_3.8.25",
        polygon_key="Sasa_7_3.8.25_poly",
        sample_date_2025=date(2025, 8, 3),
    ),
    Field2025Spec(
        field_name="hazorea_100825",
        polygon_key="hazorea_100825_poly",
        sample_date_2025=date(2025, 8, 10),
    ),
)


def load_planet_api_key(repo_root: Path) -> str:
    """Loads and validates `PLANET_API_KEY` from local `.env` files.

    Args:
        repo_root: Path to the repository root directory.

    Returns:
        Non-empty Planet API key string.
    """
    load_dotenv(repo_root / ".env")
    load_dotenv(Path.home() / ".env")
    api_key = os.getenv("PLANET_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] PLANET_API_KEY not found in .env or environment.")
        sys.exit(1)
    return api_key


def verify_planet_auth(session: requests.Session, api_key: str) -> None:
    """Verifies Planet Data API credentials via a free read-only endpoint.

    Args:
        session: Reusable HTTP session.
        api_key: Planet API key.
    """
    resp = session.get(ITEM_TYPES_URL, auth=(api_key, ""), timeout=30)
    if resp.status_code != 200:
        print(
            f"[ERROR] Planet API auth failed (HTTP {resp.status_code}): "
            f"{resp.text[:300]}"
        )
        sys.exit(1)
    print("[OK] Planet Data API authenticated (READ-ONLY mode; 0 quota used).")


def load_field_polygons(
    gpkg_path: Path,
    field_specs: Sequence[Field2025Spec],
) -> Dict[str, Tuple[BaseGeometry, Dict[str, Any], float]]:
    """Loads exact metric field polygons (EPSG:32636) and WGS84 GeoJSON copies.

    Args:
        gpkg_path: Path to `qgis/cached_field_polygons_32636.gpkg`.
        field_specs: Sequence of 2025 field definitions.

    Returns:
        Mapping `field_name -> (geom_utm36n, geom_wgs84_geojson, area_km2)`.
    """
    if not gpkg_path.exists():
        raise FileNotFoundError(f"Polygon GeoPackage not found: {gpkg_path}")

    poly_gdf = gpd.read_file(gpkg_path)
    assert poly_gdf.crs is not None and poly_gdf.crs.to_epsg() == METRIC_EPSG, (
        f"Expected CRS EPSG:{METRIC_EPSG}, got {poly_gdf.crs}"
    )

    poly_lookup = poly_gdf.set_index("field_key")["geometry"].to_dict()
    result: Dict[str, Tuple[BaseGeometry, Dict[str, Any], float]] = {}

    for spec in field_specs:
        if spec.polygon_key not in poly_lookup:
            raise KeyError(
                f"Polygon key '{spec.polygon_key}' for field '{spec.field_name}' "
                f"not found in {gpkg_path}"
            )
        geom_utm = poly_lookup[spec.polygon_key]
        area_km2 = float(geom_utm.area) / 1e6

        wgs_series = gpd.GeoSeries([geom_utm], crs=f"EPSG:{METRIC_EPSG}").to_crs(
            epsg=WGS84_EPSG
        )
        geom_wgs84_geojson: Dict[str, Any] = wgs_series.iloc[0].__geo_interface__
        result[spec.field_name] = (geom_utm, geom_wgs84_geojson, area_km2)

    return result


def build_season_window_israel_tz(
    sample_date_2025: date,
    target_year: int,
    window_days: int,
) -> Tuple[datetime, datetime]:
    """Constructs `[start_local, end_local]` in `Asia/Jerusalem` timezone.

    Args:
        sample_date_2025: Field's 2025 sampling date.
        target_year: Historical season year (e.g., 2024..2020).
        window_days: Number of days prior to the seasonal anchor date.

    Returns:
        Tuple of timezone-aware `(start_local, end_local)` in `Asia/Jerusalem`.
    """
    # Handle leap-day edge case defensively
    day = min(sample_date_2025.day, 28) if sample_date_2025.month == 2 else sample_date_2025.day
    anchor_date = date(target_year, sample_date_2025.month, day)
    start_date = anchor_date - timedelta(days=window_days)

    start_local = datetime(
        start_date.year, start_date.month, start_date.day, 0, 0, 0, tzinfo=ISRAEL_TZ
    )
    end_local = datetime(
        anchor_date.year, anchor_date.month, anchor_date.day, 23, 59, 59, tzinfo=ISRAEL_TZ
    )
    return start_local, end_local


def classify_scene_bands_and_bundle(
    feature: Dict[str, Any],
) -> Dict[str, Any]:
    """Inspects scene metadata, assets, and permissions for the 5 required bands.

    Strictly follows scientific formula integrity: NEVER substitutes Red for
    RedEdge. If `ortho_analytic_8b_sr` is absent, RedEdge is reported missing.

    Args:
        feature: GeoJSON feature returned by Planet Quick-Search.

    Returns:
        Dictionary describing available bands, missing bands, UDM2 status,
        recommended Orders API v2 bundle, and download permission flags.
    """
    props: Dict[str, Any] = feature.get("properties", {})
    assets: List[str] = list(feature.get("assets", []))
    perms: List[str] = list(feature.get("_permissions", []))
    instrument: str = str(props.get("instrument", "UNKNOWN"))

    has_8b_sr = "ortho_analytic_8b_sr" in assets
    has_4b_sr = "ortho_analytic_4b_sr" in assets
    has_8b_toa = "ortho_analytic_8b" in assets
    has_4b_toa = "ortho_analytic_4b" in assets
    has_udm2 = "ortho_udm2" in assets

    can_dl_8b_sr = "assets.ortho_analytic_8b_sr:download" in perms
    can_dl_4b_sr = "assets.ortho_analytic_4b_sr:download" in perms
    can_dl_udm2 = "assets.ortho_udm2:download" in perms

    if has_8b_sr:
        available_5 = list(REQUIRED_5_BANDS)
        missing_5: List[str] = []
        bundle = "analytic_8b_sr_udm2" if has_udm2 else "analytic_8b_sr"
        downloadable_sr = can_dl_8b_sr and (can_dl_udm2 if has_udm2 else True)
    elif has_4b_sr:
        available_5 = ["Blue", "Green", "Red", "NIR"]
        missing_5 = ["RedEdge"]
        bundle = "analytic_sr_udm2" if has_udm2 else "analytic_sr"
        downloadable_sr = can_dl_4b_sr and (can_dl_udm2 if has_udm2 else True)
    elif has_8b_toa:
        available_5 = list(REQUIRED_5_BANDS)
        missing_5 = []
        bundle = "analytic_8b_udm2 (TOA_ONLY)" if has_udm2 else "analytic_8b (TOA_ONLY)"
        downloadable_sr = False
    elif has_4b_toa:
        available_5 = ["Blue", "Green", "Red", "NIR"]
        missing_5 = ["RedEdge"]
        bundle = "analytic_udm2 (TOA_ONLY)" if has_udm2 else "analytic (TOA_ONLY)"
        downloadable_sr = False
    else:
        available_5 = []
        missing_5 = list(REQUIRED_5_BANDS)
        bundle = "NONE"
        downloadable_sr = False

    return {
        "instrument": instrument,
        "has_8b_sr": has_8b_sr,
        "has_4b_sr": has_4b_sr,
        "has_udm2": has_udm2,
        "bands_5_count": len(available_5),
        "available_5_bands": ",".join(available_5),
        "missing_5_bands": ",".join(missing_5) if missing_5 else "NONE",
        "has_red_edge_sr": has_8b_sr,
        "recommended_bundle": bundle,
        "downloadable_sr": downloadable_sr,
    }


def compute_footprint_coverage_pct(
    feature_geom_wgs84: Dict[str, Any],
    field_geom_utm36n: BaseGeometry,
) -> float:
    """Computes exact percentage of field polygon covered by a scene in EPSG:32636.

    Args:
        feature_geom_wgs84: Scene footprint GeoJSON geometry in EPSG:4326.
        field_geom_utm36n: Field polygon geometry in metric EPSG:32636.

    Returns:
        Percentage of field area covered by the scene footprint (`0.0` to `100.0`).
    """
    scene_poly_wgs = shape(feature_geom_wgs84)
    scene_utm = (
        gpd.GeoSeries([scene_poly_wgs], crs=f"EPSG:{WGS84_EPSG}")
        .to_crs(epsg=METRIC_EPSG)
        .iloc[0]
    )
    if not scene_utm.is_valid:
        scene_utm = scene_utm.buffer(0)
    inter_area = field_geom_utm36n.intersection(scene_utm).area
    field_area = field_geom_utm36n.area
    if field_area <= 0:
        return 0.0
    return float(min(100.0, (inter_area / field_area) * 100.0))


def quick_search_season(
    session: requests.Session,
    api_key: str,
    geom_wgs84_geojson: Dict[str, Any],
    start_local: datetime,
    end_local: datetime,
    max_cloud_cover: float,
) -> List[Dict[str, Any]]:
    """Executes paginated read-only Planet Quick-Search for one `(field, season)`.

    Args:
        session: Reusable HTTP session.
        api_key: Planet API key.
        geom_wgs84_geojson: Field polygon GeoJSON in EPSG:4326.
        start_local: Season start datetime in `Asia/Jerusalem`.
        end_local: Season end datetime in `Asia/Jerusalem`.
        max_cloud_cover: Maximum scene-level cloud cover (`0.0` to `1.0`).

    Returns:
        List of all matching GeoJSON feature dicts across all pages.
    """
    start_utc_iso = start_local.astimezone(ZoneInfo("UTC")).strftime(
        "%Y-%m-%dT%H:%M:%S.000Z"
    )
    end_utc_iso = end_local.astimezone(ZoneInfo("UTC")).strftime(
        "%Y-%m-%dT%H:%M:%S.999Z"
    )

    payload: Dict[str, Any] = {
        "item_types": ["PSScene"],
        "filter": {
            "type": "AndFilter",
            "config": [
                {
                    "type": "GeometryFilter",
                    "field_name": "geometry",
                    "config": geom_wgs84_geojson,
                },
                {
                    "type": "DateRangeFilter",
                    "field_name": "acquired",
                    "config": {"gte": start_utc_iso, "lte": end_utc_iso},
                },
                {
                    "type": "RangeFilter",
                    "field_name": "cloud_cover",
                    "config": {"lt": max_cloud_cover},
                },
            ],
        },
    }

    features: List[Dict[str, Any]] = []
    next_url: Optional[str] = f"{QUICK_SEARCH_URL}?_page_size=250"
    is_first = True

    while next_url:
        for attempt in range(4):
            if is_first:
                resp = session.post(
                    next_url, json=payload, auth=(api_key, ""), timeout=45
                )
            else:
                resp = session.get(next_url, auth=(api_key, ""), timeout=45)

            if resp.status_code == 429:
                wait_s = 2.0 * (attempt + 1)
                time.sleep(wait_s)
                continue
            break

        if resp.status_code != 200:
            raise RuntimeError(
                f"Quick-Search failed (HTTP {resp.status_code}): {resp.text[:300]}"
            )

        body = resp.json()
        features.extend(body.get("features", []))
        next_url = body.get("_links", {}).get("_next")
        is_first = False

    return features


def select_best_scene_per_day_and_prune(
    candidates: List[Dict[str, Any]],
    min_spacing_days: int,
) -> List[Dict[str, Any]]:
    """Selects best candidate per local calendar day and applies temporal pruning.

    Prioritizes: (1) 5/5 required bands (`has_8b_sr`), (2) `has_udm2`,
    (3) lower `cloud_cover`, (4) higher `coverage_pct`. Then retains scenes
    spaced by at least `min_spacing_days` in Israel local dates (matching the
    2025 `>= 4 day` cadence in `pipeline.ipynb`).

    Args:
        candidates: List of valid scene metadata records for one `(field, season)`.
        min_spacing_days: Minimum spacing in days between selected scenes.

    Returns:
        Chronologically sorted list of pruned scene records.
    """
    if not candidates:
        return []

    # 1. Pick the single highest-quality scene per Israel local calendar date
    by_day: Dict[date, List[Dict[str, Any]]] = {}
    for rec in candidates:
        local_day = rec["acquired_local"].date()
        by_day.setdefault(local_day, []).append(rec)

    daily_best: List[Dict[str, Any]] = []
    for local_day in sorted(by_day.keys()):
        day_recs = by_day[local_day]
        day_recs.sort(
            key=lambda r: (
                not r["has_8b_sr"],
                not r["has_udm2"],
                r["cloud_cover"],
                -r["coverage_pct"],
                r["item_id"],
            )
        )
        daily_best.append(day_recs[0])

    # 2. Temporal pruning (>= min_spacing_days)
    selected: List[Dict[str, Any]] = []
    for rec in daily_best:
        if not selected:
            selected.append(rec)
        else:
            delta_days = (
                rec["acquired_local"].date() - selected[-1]["acquired_local"].date()
            ).days
            if delta_days >= min_spacing_days:
                selected.append(rec)

    return selected


def run_dry_run_audit(
    repo_root: Path,
    years: Sequence[int],
    window_days: int,
    max_cloud_cover: float,
    min_coverage_pct: float,
    min_spacing_days: int,
    output_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Runs full read-only Planet Quick-Search dry-run across 2025 fields.

    Args:
        repo_root: Repository root directory.
        years: Historical years to inspect (e.g., `[2024, 2023, 2022, 2021, 2020]`).
        window_days: Lookback window in days before each field's sample date.
        max_cloud_cover: Maximum scene-level cloud cover fraction (`< max_cloud_cover`).
        min_coverage_pct: Minimum field polygon overlap percentage (`0..100`).
        min_spacing_days: Minimum days between pruned scenes (2025 baseline: 4).
        output_dir: Directory where CSV dry-run manifests will be saved.

    Returns:
        Tuple of `(field_season_df, season_quota_df, pruned_manifest_df)`.
    """
    api_key = load_planet_api_key(repo_root)
    gpkg_path = repo_root / "qgis" / "cached_field_polygons_32636.gpkg"
    polygons = load_field_polygons(gpkg_path, FIELDS_2025)

    session = requests.Session()
    verify_planet_auth(session, api_key)

    print(
        f"\nAuditing {len(FIELDS_2025)} 2025-era fields x {len(years)} seasons "
        f"({min(years)}-{max(years)}) | window={window_days}d | "
        f"tz=Asia/Jerusalem | cloud<{max_cloud_cover:.2f} | "
        f"min_cov>={min_coverage_pct:.0f}% | prune>={min_spacing_days}d\n"
    )

    summary_rows: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []

    for spec in FIELDS_2025:
        geom_utm, geom_wgs84_geojson, area_km2 = polygons[spec.field_name]
        print(
            f"Field: {spec.field_name} (poly={spec.polygon_key}, "
            f"area={area_km2 * 100:.2f} ha, 2025_sample={spec.sample_date_2025})"
        )

        for yr in years:
            start_local, end_local = build_season_window_israel_tz(
                spec.sample_date_2025, yr, window_days
            )
            features = quick_search_season(
                session=session,
                api_key=api_key,
                geom_wgs84_geojson=geom_wgs84_geojson,
                start_local=start_local,
                end_local=end_local,
                max_cloud_cover=max_cloud_cover,
            )

            valid_sr_candidates: List[Dict[str, Any]] = []
            raw_in_tz = 0
            full_cov_count = 0

            for feat in features:
                props = feat.get("properties", {})
                acq_raw = props.get("acquired")
                if not acq_raw:
                    continue
                acq_utc = pd.to_datetime(acq_raw, utc=True).to_pydatetime()
                acq_local = acq_utc.astimezone(ISRAEL_TZ)

                # Strict Israel timezone boundary check
                if not (start_local <= acq_local <= end_local):
                    continue
                raw_in_tz += 1

                cov_pct = compute_footprint_coverage_pct(
                    feat["geometry"], geom_utm
                )
                if cov_pct < min_coverage_pct:
                    continue
                full_cov_count += 1

                band_info = classify_scene_bands_and_bundle(feat)
                # Keep surface reflectance scenes (8b SR or 4b SR)
                if not (band_info["has_8b_sr"] or band_info["has_4b_sr"]):
                    continue

                dbs = (end_local.date() - acq_local.date()).days
                valid_sr_candidates.append(
                    {
                        "field_name": spec.field_name,
                        "polygon_key": spec.polygon_key,
                        "field_area_km2": round(area_km2, 5),
                        "season_year": yr,
                        "window_start_israel": start_local.strftime("%Y-%m-%d"),
                        "window_end_israel": end_local.strftime("%Y-%m-%d"),
                        "item_id": feat["id"],
                        "acquired_utc": acq_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "acquired_local": acq_local,
                        "acquired_israel_str": acq_local.strftime(
                            "%Y-%m-%d %H:%M:%S %Z"
                        ),
                        "days_before_anchor": dbs,
                        "cloud_cover": float(props.get("cloud_cover", np.nan)),
                        "clear_percent": (
                            float(props["clear_percent"])
                            if props.get("clear_percent") is not None
                            else np.nan
                        ),
                        "coverage_pct": round(cov_pct, 2),
                        **band_info,
                    }
                )

            pruned = select_best_scene_per_day_and_prune(
                valid_sr_candidates, min_spacing_days=min_spacing_days
            )

            all_5b_total = sum(1 for r in valid_sr_candidates if r["has_8b_sr"])
            only_4b_total = sum(
                1
                for r in valid_sr_candidates
                if (not r["has_8b_sr"]) and r["has_4b_sr"]
            )
            pruned_5b = sum(1 for r in pruned if r["has_8b_sr"])
            pruned_4b = sum(
                1 for r in pruned if (not r["has_8b_sr"]) and r["has_4b_sr"]
            )
            pruned_udm2 = sum(1 for r in pruned if r["has_udm2"])
            pruned_dl_ok = sum(1 for r in pruned if r["downloadable_sr"])
            instruments = sorted({r["instrument"] for r in pruned})
            bundles = sorted({r["recommended_bundle"] for r in pruned})

            if pruned_5b == len(pruned) and len(pruned) > 0:
                band_status = "5/5 (Blue,Green,Red,RedEdge,NIR)"
            elif pruned_5b > 0 and pruned_4b > 0:
                band_status = f"MIXED ({pruned_5b}x 5/5 + {pruned_4b}x 4/5 no RedEdge)"
            elif pruned_4b > 0:
                band_status = "4/5 (MISSING RedEdge)"
            else:
                band_status = "0/5 (NO SR SCENES)"

            summary_rows.append(
                {
                    "field_name": spec.field_name,
                    "polygon_key": spec.polygon_key,
                    "area_ha": round(area_km2 * 100.0, 2),
                    "season_year": yr,
                    "window_israel": (
                        f"{start_local.strftime('%Y-%m-%d')}.."
                        f"{end_local.strftime('%Y-%m-%d')}"
                    ),
                    "raw_scenes_in_tz": raw_in_tz,
                    "full_cov_scenes": full_cov_count,
                    "sr_valid_total": len(valid_sr_candidates),
                    "sr_5band_total": all_5b_total,
                    "sr_4band_no_re_total": only_4b_total,
                    "pruned_scenes": len(pruned),
                    "pruned_5band_8b_sr": pruned_5b,
                    "pruned_4band_no_re": pruned_4b,
                    "pruned_with_udm2": pruned_udm2,
                    "pruned_downloadable": pruned_dl_ok,
                    "instruments": ",".join(instruments) if instruments else "NONE",
                    "bundles": ",".join(bundles) if bundles else "NONE",
                    "band_status": band_status,
                }
            )

            for rec in pruned:
                clean_rec = {k: v for k, v in rec.items() if k != "acquired_local"}
                manifest_rows.append(clean_rec)

            print(
                f"  [{yr}] {start_local.strftime('%d/%m')}..{end_local.strftime('%d/%m')} | "
                f"raw={raw_in_tz:2d}, fullCov={full_cov_count:2d}, "
                f"pruned={len(pruned):2d} (5/5={pruned_5b:2d}, 4/5={pruned_4b:2d}, "
                f"udm2={pruned_udm2:2d}, dlOK={pruned_dl_ok:2d}) | {band_status}"
            )

    field_season_df = pd.DataFrame(summary_rows)
    manifest_df = pd.DataFrame(manifest_rows)

    # Aggregate unique scenes & quota estimates per season year (accounting for swath sharing!)
    quota_rows: List[Dict[str, Any]] = []
    for yr in years:
        sub = (
            manifest_df[manifest_df["season_year"] == yr]
            if not manifest_df.empty
            else pd.DataFrame()
        )
        if sub.empty:
            quota_rows.append(
                {
                    "season_year": yr,
                    "fields_with_data": 0,
                    "field_season_scene_pairs": 0,
                    "unique_item_ids": 0,
                    "unique_8b_sr_5band": 0,
                    "unique_4b_sr_no_re": 0,
                    "unique_downloadable": 0,
                    "est_quota_min1km2_per_scene_km2": 0.0,
                    "est_true_clipped_area_km2": 0.0,
                }
            )
            continue

        uniq = sub.drop_duplicates(subset=["item_id"])
        # True clipped area sum: for each unique scene, sum areas of fields it covers
        true_clipped_km2 = float(
            sub.groupby("item_id")["field_area_km2"].sum().sum()
        )
        min1_km2 = float(
            sub.groupby("item_id")["field_area_km2"]
            .sum()
            .apply(lambda a: max(1.0, float(a)))
            .sum()
        )

        quota_rows.append(
            {
                "season_year": yr,
                "fields_with_data": int(sub["field_name"].nunique()),
                "field_season_scene_pairs": int(len(sub)),
                "unique_item_ids": int(len(uniq)),
                "unique_8b_sr_5band": int(uniq["has_8b_sr"].sum()),
                "unique_4b_sr_no_re": int(
                    ((~uniq["has_8b_sr"]) & uniq["has_4b_sr"]).sum()
                ),
                "unique_downloadable": int(uniq["downloadable_sr"].sum()),
                "est_quota_min1km2_per_scene_km2": round(min1_km2, 2),
                "est_true_clipped_area_km2": round(true_clipped_km2, 3),
            }
        )

    season_quota_df = pd.DataFrame(quota_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    field_season_df.to_csv(output_dir / "summary_by_field_and_season.csv", index=False)
    season_quota_df.to_csv(output_dir / "summary_by_season_quota.csv", index=False)
    manifest_df.to_csv(output_dir / "dry_run_scene_manifest.csv", index=False)

    print("\n=== PER-SEASON UNIQUE SCENES & QUOTA FORECAST (0 QUOTA SPENT) ===")
    print(season_quota_df.to_string(index=False))
    print(f"\nSaved dry-run reports to: {output_dir.resolve()}")
    return field_season_df, season_quota_df, manifest_df


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments for the read-only dry-run audit."""
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Planet Quick-Search dry-run audit for 2025-era fields "
            "across prior consecutive seasons (0 quota consumed)."
        )
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[2024, 2023, 2022, 2021, 2020],
        help="Consecutive historical season years to inspect (default: 2024 2023 2022 2021 2020).",
    )
    parser.add_argument(
        "--window-days",
        type=int,
        default=56,
        help="Pre-sampling window length in days (default: 56; use 61 for ~2 months).",
    )
    parser.add_argument(
        "--max-cloud-cover",
        type=float,
        default=0.50,
        help="Planet Quick-Search scene cloud_cover upper bound (default: 0.50).",
    )
    parser.add_argument(
        "--min-coverage-pct",
        type=float,
        default=95.0,
        help="Minimum percentage of field polygon covered by scene footprint (default: 95.0).",
    )
    parser.add_argument(
        "--min-spacing-days",
        type=int,
        default=4,
        help="Minimum spacing in days for temporal pruning (default: 4, matching 2025).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("coverage_matrices_multiseason_2025"),
        help="Output directory for CSV dry-run reports.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    run_dry_run_audit(
        repo_root=repo_root,
        years=args.years,
        window_days=args.window_days,
        max_cloud_cover=args.max_cloud_cover,
        min_coverage_pct=args.min_coverage_pct,
        min_spacing_days=args.min_spacing_days,
        output_dir=repo_root / args.output_dir,
    )


if __name__ == "__main__":
    main()
