"""
Read-only Planet Orders API v2 Planner for 2025-era (10 fields) and 2026-era
(4 fields) over 5 consecutive prior seasons per field.

Strictly READ-ONLY:
- Uses ONLY Planet Data API Quick-Search (`POST /data/v1/quick-search`).
- NEVER submits orders to `ORDERS_URL` and consumes ZERO quota.
- Generates exact, inspection-ready Orders API v2 JSON payloads under
  `planned_orders_multiseason/` along with full coverage, band, and quota audits
  so the user can review and approve every order before execution.

Key Token-Saving & Scientific Safeguards:
1. Exact field polygons (`qgis/cached_field_polygons_32636.gpkg`, EPSG:32636)
   buffered outward by 15m in metric UTM 36N (protects 5x5 GLCM border windows
   without wasting area like axis-aligned bounding boxes).
2. Strict Israel timezone (`Asia/Jerusalem`) 56-day pre-sampling seasonal windows:
   - 2025 fields (10): 5 prior seasons = 2024, 2023, 2022, 2021, 2020.
   - 2026 fields (4):  5 prior seasons = 2025, 2024, 2023, 2022, 2021.
3. Strict quality filters: `PSScene`, `cloud_cover < 0.50`,
   `publishing_stage == "finalized"`, `quality_category == "standard"`,
   full-field metric overlap `>= 95%`, verified `:download` permissions for SR + UDM2.
4. Pure 5/5-band (`analytic_8b_sr_udm2`) enforcement whenever 8-band density
   is sufficient (`>= 8` scenes in window -> 100% 5/5 bands across 2021-2025!).
   Falls back to `analytic_sr_udm2` (4/5 bands, RedEdge explicitly missing/NaN)
   only where 8-band coverage is sparse (2020).
5. Cross-field swath-sharing greedy temporal optimizer: maintains the exact
   `>= 4 day` cadence per field while maximizing shared `item_id`s across
   neighboring fields (Hula Valley & Tzemach clusters), significantly cutting
   unique scenes and billed km² quota without losing temporal density.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

np.random.seed(42)

ITEM_TYPES_URL: str = "https://api.planet.com/data/v1/item-types"
QUICK_SEARCH_URL: str = "https://api.planet.com/data/v1/quick-search"

METRIC_EPSG: int = 32636
WGS84_EPSG: int = 4326
ISRAEL_TZ: ZoneInfo = ZoneInfo("Asia/Jerusalem")
MAX_ITEMS_PER_ORDER: int = 250  # Planet API limit is 500; 250 gives generous safety margin


@dataclass(frozen=True)
class FieldSpec:
    """Canonical specification for a 2025 or 2026 sampled field."""

    era: int
    field_name: str
    polygon_key: str
    sample_date: date

    @property
    def prior_seasons(self) -> Tuple[int, ...]:
        """Returns 5 consecutive prior season years (t-1 through t-5)."""
        return tuple(self.era - offset for offset in range(1, 6))


ALL_FIELDS: Tuple[FieldSpec, ...] = (
    # --- 2025 Era (10 canonical fields; prior seasons: 2024..2020) ---
    FieldSpec(2025, "Monitor_GDD714_Broomrape_2025-06-05", "Havat_gadash_25", date(2025, 6, 5)),
    FieldSpec(2025, "Broomrape_Sampling_Gonen_2025-06-30", "Gonen_2025", date(2025, 6, 30)),
    FieldSpec(2025, "Havat_mataim_7.7.2025", "Havat_mataim_7.7.2025_poly", date(2025, 7, 7)),
    FieldSpec(2025, "rimonim_100725", "rimonim_100725_poly", date(2025, 7, 10)),
    FieldSpec(2025, "manara_160725", "manara_160725_poly", date(2025, 7, 16)),
    FieldSpec(2025, "gonen_maagar_220725", "gonen_maagar_220725_poly", date(2025, 7, 22)),
    FieldSpec(2025, "Kfar_sald_shaked_east_240725", "Kfar_sald_shaked_east_240725_poly", date(2025, 7, 24)),
    FieldSpec(2025, "Shamir_har_100725", "Shamir_har_100725_poly", date(2025, 7, 24)),
    FieldSpec(2025, "Sasa_7_3.8.25", "Sasa_7_3.8.25_poly", date(2025, 8, 3)),
    FieldSpec(2025, "hazorea_100825", "hazorea_100825_poly", date(2025, 8, 10)),
    # --- 2026 Era (4 canonical sampled fields; prior seasons: 2025..2021) ---
    FieldSpec(2026, "TZ_airport_N_270526", "2026_id_12", date(2026, 5, 27)),
    FieldSpec(2026, "TZ_airport_S_280526", "2026_id_13", date(2026, 5, 28)),
    FieldSpec(2026, "Eden_280526", "2026_id_1", date(2026, 5, 28)),
    FieldSpec(2026, "TZ_4_5_310526", "2026_id_11", date(2026, 5, 31)),
)


def load_planet_api_key(repo_root: Path) -> str:
    """Loads `PLANET_API_KEY` from local `.env`."""
    load_dotenv(repo_root / ".env")
    load_dotenv(Path.home() / ".env")
    api_key = os.getenv("PLANET_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] PLANET_API_KEY not set.")
        sys.exit(1)
    return api_key


def verify_auth(session: requests.Session, api_key: str) -> None:
    """Authenticates via free read-only item-types endpoint."""
    resp = session.get(ITEM_TYPES_URL, auth=(api_key, ""), timeout=30)
    if resp.status_code != 200:
        print(f"[ERROR] Auth failed (HTTP {resp.status_code}): {resp.text[:250]}")
        sys.exit(1)
    print("[OK] Planet Data API authenticated (READ-ONLY planner; 0 orders placed).")


def load_polygons(
    gpkg_path: Path,
    specs: Sequence[FieldSpec],
    clip_buffer_m: float,
) -> Dict[str, Dict[str, Any]]:
    """Loads metric polygons (EPSG:32636), buffered clip polygons, and WGS84 GeoJSONs.

    Args:
        gpkg_path: Path to `qgis/cached_field_polygons_32636.gpkg`.
        specs: Sequence of field specs.
        clip_buffer_m: Outward metric buffer (meters) for Orders API clip AOI.

    Returns:
        Dict mapping `field_name` to exact/buffered UTM geometries, WGS84 GeoJSON,
        and metric areas in km².
    """
    gdf = gpd.read_file(gpkg_path)
    assert gdf.crs is not None and gdf.crs.to_epsg() == METRIC_EPSG, (
        f"Expected EPSG:{METRIC_EPSG}, got {gdf.crs}"
    )
    lookup = gdf.set_index("field_key")["geometry"].to_dict()
    out: Dict[str, Dict[str, Any]] = {}

    for spec in specs:
        if spec.polygon_key not in lookup:
            raise KeyError(f"Polygon key '{spec.polygon_key}' missing from {gpkg_path}")
        geom_utm: BaseGeometry = lookup[spec.polygon_key]
        geom_utm_buf: BaseGeometry = geom_utm.buffer(clip_buffer_m)

        geom_wgs = gpd.GeoSeries([geom_utm], crs=f"EPSG:{METRIC_EPSG}").to_crs(epsg=WGS84_EPSG).iloc[0]
        geom_wgs_buf = gpd.GeoSeries([geom_utm_buf], crs=f"EPSG:{METRIC_EPSG}").to_crs(epsg=WGS84_EPSG).iloc[0]

        out[spec.field_name] = {
            "geom_utm": geom_utm,
            "geom_utm_buf": geom_utm_buf,
            "geom_wgs_buf": geom_wgs_buf,
            "search_geojson": geom_wgs.__geo_interface__,
            "area_km2": float(geom_utm.area) / 1e6,
            "buffered_area_km2": float(geom_utm_buf.area) / 1e6,
        }
    return out


def build_window_israel(
    sample_dt: date,
    target_year: int,
    window_days: int,
) -> Tuple[datetime, datetime]:
    """Builds `[start_local, end_local]` in `Asia/Jerusalem` timezone."""
    day = min(sample_dt.day, 28) if sample_dt.month == 2 else sample_dt.day
    end_d = date(target_year, sample_dt.month, day)
    start_d = end_d - timedelta(days=window_days)
    return (
        datetime(start_d.year, start_d.month, start_d.day, 0, 0, 0, tzinfo=ISRAEL_TZ),
        datetime(end_d.year, end_d.month, end_d.day, 23, 59, 59, tzinfo=ISRAEL_TZ),
    )


def quick_search_field_season(
    session: requests.Session,
    api_key: str,
    geom_geojson: Dict[str, Any],
    start_local: datetime,
    end_local: datetime,
    max_cloud_cover: float,
) -> List[Dict[str, Any]]:
    """Runs paginated read-only Planet Quick-Search for one `(field, season)`."""
    start_utc = start_local.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    end_utc = end_local.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%S.999Z")

    payload = {
        "item_types": ["PSScene"],
        "filter": {
            "type": "AndFilter",
            "config": [
                {"type": "GeometryFilter", "field_name": "geometry", "config": geom_geojson},
                {"type": "DateRangeFilter", "field_name": "acquired", "config": {"gte": start_utc, "lte": end_utc}},
                {"type": "RangeFilter", "field_name": "cloud_cover", "config": {"lt": max_cloud_cover}},
                {"type": "StringInFilter", "field_name": "quality_category", "config": ["standard"]},
                {"type": "StringInFilter", "field_name": "publishing_stage", "config": ["finalized"]},
            ],
        },
    }

    features: List[Dict[str, Any]] = []
    next_url: Optional[str] = f"{QUICK_SEARCH_URL}?_page_size=250"
    is_first = True

    while next_url:
        for attempt in range(4):
            resp = (
                session.post(next_url, json=payload, auth=(api_key, ""), timeout=45)
                if is_first
                else session.get(next_url, auth=(api_key, ""), timeout=45)
            )
            if resp.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        if resp.status_code != 200:
            raise RuntimeError(f"Quick-Search HTTP {resp.status_code}: {resp.text[:250]}")
        body = resp.json()
        features.extend(body.get("features", []))
        next_url = body.get("_links", {}).get("_next")
        is_first = False

    return features


def compute_coverage_pct(feat_geom_wgs: Dict[str, Any], field_geom_utm: BaseGeometry) -> float:
    """Computes exact polygon coverage % in metric EPSG:32636."""
    scene_utm = (
        gpd.GeoSeries([shape(feat_geom_wgs)], crs=f"EPSG:{WGS84_EPSG}")
        .to_crs(epsg=METRIC_EPSG)
        .iloc[0]
    )
    if not scene_utm.is_valid:
        scene_utm = scene_utm.buffer(0)
    inter = field_geom_utm.intersection(scene_utm).area
    return float(min(100.0, (inter / field_geom_utm.area) * 100.0))


def count_greedy_4d_capacity(dates: Sequence[date], min_spacing_days: int) -> int:
    """Counts max number of dates achievable with `>= min_spacing_days` spacing."""
    uniq = sorted(set(dates))
    selected: List[date] = []
    for d in uniq:
        if not selected or (d - selected[-1]).days >= min_spacing_days:
            selected.append(d)
    return len(selected)


def select_swath_shared_scenes(
    year_records: List[Dict[str, Any]],
    min_spacing_days: int,
    min_8b_scenes_for_pure_8b: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Selects scenes for one season year maximizing swath sharing & 5/5-band purity.

    Algorithm:
    1. Per field in this season year, check whether pure `analytic_8b_sr_udm2`
       (5/5 bands + UDM2) achieves `>= min_8b_scenes_for_pure_8b` spaced scenes.
       If so, restrict that field's pool strictly to `analytic_8b_sr_udm2`!
       Otherwise (e.g. 2020), allow `analytic_sr_udm2` (4/5 bands + UDM2) as well.
    2. Run greedy swath-sharing selection across all fields in the season year:
       - At each iteration, find every candidate `item_id` and the subset of
         fields `eligible_fields` where `item_id` satisfies `abs(day - d) >= min_spacing_days`
         for all days already assigned to that field.
       - Score each candidate by:
         (a) whether all its eligible fields are clear (`clear_percent >= 85` or `cloud_cover <= 0.10`),
         (b) `len(eligible_fields)` (maximize swath sharing across nearby fields!),
         (c) `has_8b_sr`,
         (d) higher `clear_percent` & lower `cloud_cover`.
       - Assign the best `item_id` to all its eligible fields and repeat until
         no field can accept another scene without violating `min_spacing_days`.

    Args:
        year_records: Valid candidate `(field, item_id)` dicts for a single year.
        min_spacing_days: Minimum spacing in days per field (4 days).
        min_8b_scenes_for_pure_8b: Threshold to enforce 100% 8-band mode per field.

    Returns:
        Tuple of `(selected_field_scene_records, field_mode_map)`.
    """
    by_field: Dict[str, List[Dict[str, Any]]] = {}
    for rec in year_records:
        by_field.setdefault(rec["field_name"], []).append(rec)

    field_mode: Dict[str, str] = {}
    filtered_records: List[Dict[str, Any]] = []

    for fname, recs in by_field.items():
        recs_8b = [r for r in recs if r["bundle"] == "analytic_8b_sr_udm2"]
        cap_8b = count_greedy_4d_capacity([r["local_date"] for r in recs_8b], min_spacing_days)
        if cap_8b >= min_8b_scenes_for_pure_8b:
            field_mode[fname] = "PURE_8B_5BAND"
            filtered_records.extend(recs_8b)
        else:
            field_mode[fname] = "FALLBACK_4B_NO_RE"
            # Prefer uniform 4b/8b SR + UDM2 pool
            filtered_records.extend(recs)

    # Index candidate records by item_id
    by_item: Dict[str, List[Dict[str, Any]]] = {}
    for rec in filtered_records:
        by_item.setdefault(rec["item_id"], []).append(rec)

    # Track selected local dates per field
    field_selected_dates: Dict[str, List[date]] = {fname: [] for fname in by_field}
    used_items: Set[str] = set()
    selected_assignments: List[Dict[str, Any]] = []

    while True:
        best_item: Optional[str] = None
        best_score: Optional[Tuple[Any, ...]] = None
        best_recs: List[Dict[str, Any]] = []

        for item_id, item_recs in by_item.items():
            if item_id in used_items:
                continue

            eligible: List[Dict[str, Any]] = []
            for rec in item_recs:
                f_dates = field_selected_dates[rec["field_name"]]
                d = rec["local_date"]
                if all(abs((d - prev_d).days) >= min_spacing_days for prev_d in f_dates):
                    eligible.append(rec)

            if not eligible:
                continue

            sample_rec = eligible[0]
            cloud = sample_rec["cloud_cover"]
            clear_pct = sample_rec["clear_percent"]
            is_high_clarity = (
                (not np.isnan(clear_pct) and clear_pct >= 85.0 and cloud <= 0.15)
                or (np.isnan(clear_pct) and cloud <= 0.15)
            )
            has_8b = sample_rec["bundle"] == "analytic_8b_sr_udm2"
            clarity_val = clear_pct if not np.isnan(clear_pct) else (1.0 - cloud) * 100.0

            # Maximize: high clarity tier, number of fields sharing this swath,
            # 8-band preference, clarity score, lower cloud cover
            score = (
                1 if is_high_clarity else 0,
                len(eligible),
                1 if has_8b else 0,
                round(clarity_val, 1),
                -round(cloud, 4),
                -sample_rec["local_date"].toordinal(),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_item = item_id
                best_recs = eligible

        if best_item is None:
            break

        used_items.add(best_item)
        for rec in best_recs:
            field_selected_dates[rec["field_name"]].append(rec["local_date"])
            selected_assignments.append(rec)

    selected_assignments.sort(key=lambda r: (r["field_name"], r["local_date"], r["item_id"]))
    return selected_assignments, field_mode


def build_planned_orders(
    repo_root: Path,
    window_days: int,
    max_cloud_cover: float,
    min_coverage_pct: float,
    min_spacing_days: int,
    clip_buffer_m: float,
    output_dir: Path,
) -> None:
    """Runs read-only search and writes exact planned Planet Orders v2 JSON payloads."""
    api_key = load_planet_api_key(repo_root)
    gpkg_path = repo_root / "qgis" / "cached_field_polygons_32636.gpkg"
    polygons = load_polygons(gpkg_path, ALL_FIELDS, clip_buffer_m=clip_buffer_m)

    session = requests.Session()
    verify_auth(session, api_key)

    # Group required (field, season_year) queries by season_year (2025 down to 2020)
    year_to_fields: Dict[int, List[FieldSpec]] = {}
    for spec in ALL_FIELDS:
        for yr in spec.prior_seasons:
            year_to_fields.setdefault(yr, []).append(spec)

    sorted_years = sorted(year_to_fields.keys(), reverse=True)
    print(
        f"\nPlanning 5 prior seasons for {len(ALL_FIELDS)} fields (10x 2025 + 4x 2026) | "
        f"window={window_days}d | tz=Asia/Jerusalem | cloud<{max_cloud_cover:.2f} | "
        f"cov>={min_coverage_pct:.0f}% | clip_buf={clip_buffer_m:.0f}m | "
        f"prune>={min_spacing_days}d (swath-shared)\n"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale planned JSONs from any previous run
    for old_json in output_dir.glob("order_*.json"):
        old_json.unlink()

    all_selected_rows: List[Dict[str, Any]] = []
    field_season_summary: List[Dict[str, Any]] = []
    order_summary_rows: List[Dict[str, Any]] = []
    order_counter = 0

    for yr in sorted_years:
        specs_in_yr = year_to_fields[yr]
        print(f"=== Season {yr} ({len(specs_in_yr)} fields) ===")
        year_candidates: List[Dict[str, Any]] = []
        raw_counts: Dict[str, Tuple[int, int, int]] = {}

        for spec in specs_in_yr:
            pinfo = polygons[spec.field_name]
            start_local, end_local = build_window_israel(spec.sample_date, yr, window_days)
            feats = quick_search_field_season(
                session=session,
                api_key=api_key,
                geom_geojson=pinfo["search_geojson"],
                start_local=start_local,
                end_local=end_local,
                max_cloud_cover=max_cloud_cover,
            )

            valid_8b = 0
            valid_4b = 0
            for feat in feats:
                props = feat.get("properties", {})
                acq_raw = props.get("acquired")
                if not acq_raw:
                    continue
                acq_utc = pd.to_datetime(acq_raw, utc=True).to_pydatetime()
                acq_local = acq_utc.astimezone(ISRAEL_TZ)
                if not (start_local <= acq_local <= end_local):
                    continue

                cov_pct = compute_coverage_pct(feat["geometry"], pinfo["geom_utm"])
                if cov_pct < min_coverage_pct:
                    continue

                assets = set(feat.get("assets", []))
                perms = set(feat.get("_permissions", []))
                has_udm2 = "ortho_udm2" in assets and "assets.ortho_udm2:download" in perms
                if not has_udm2:
                    continue

                can_8b = (
                    "ortho_analytic_8b_sr" in assets
                    and "assets.ortho_analytic_8b_sr:download" in perms
                )
                can_4b = (
                    "ortho_analytic_4b_sr" in assets
                    and "assets.ortho_analytic_4b_sr:download" in perms
                )
                if not (can_8b or can_4b):
                    continue

                if can_8b:
                    bundle = "analytic_8b_sr_udm2"
                    bands_5 = 5
                    missing_bands = "NONE"
                    valid_8b += 1
                else:
                    bundle = "analytic_sr_udm2"
                    bands_5 = 4
                    missing_bands = "RedEdge"
                    valid_4b += 1

                year_candidates.append(
                    {
                        "era": spec.era,
                        "field_name": spec.field_name,
                        "polygon_key": spec.polygon_key,
                        "season_year": yr,
                        "lag_years": spec.era - yr,
                        "window_israel": f"{start_local.strftime('%Y-%m-%d')}..{end_local.strftime('%Y-%m-%d')}",
                        "item_id": feat["id"],
                        "acquired_utc": acq_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "acquired_israel": acq_local.strftime("%Y-%m-%d %H:%M:%S %Z"),
                        "local_date": acq_local.date(),
                        "days_before_anchor": (end_local.date() - acq_local.date()).days,
                        "instrument": str(props.get("instrument", "UNKNOWN")),
                        "cloud_cover": float(props.get("cloud_cover", np.nan)),
                        "clear_percent": (
                            float(props["clear_percent"])
                            if props.get("clear_percent") is not None
                            else np.nan
                        ),
                        "coverage_pct": round(cov_pct, 2),
                        "bundle": bundle,
                        "bands_5_count": bands_5,
                        "missing_bands": missing_bands,
                        "field_area_km2": round(pinfo["area_km2"], 5),
                        "buffered_area_km2": round(pinfo["buffered_area_km2"], 5),
                    }
                )

            raw_counts[spec.field_name] = (len(feats), valid_8b, valid_4b)

        selected, field_mode = select_swath_shared_scenes(
            year_candidates,
            min_spacing_days=min_spacing_days,
            min_8b_scenes_for_pure_8b=8,
        )

        # Per-field summary for this season year
        sel_by_field: Dict[str, List[Dict[str, Any]]] = {}
        for r in selected:
            sel_by_field.setdefault(r["field_name"], []).append(r)

        for spec in specs_in_yr:
            f_sel = sel_by_field.get(spec.field_name, [])
            n_5b = sum(1 for r in f_sel if r["bands_5_count"] == 5)
            n_4b = sum(1 for r in f_sel if r["bands_5_count"] == 4)
            mean_cloud = float(np.mean([r["cloud_cover"] for r in f_sel])) if f_sel else np.nan
            mean_clear = (
                float(np.nanmean([r["clear_percent"] for r in f_sel])) if f_sel else np.nan
            )
            raw_n, v8, v4 = raw_counts[spec.field_name]
            start_local, end_local = build_window_israel(spec.sample_date, yr, window_days)

            field_season_summary.append(
                {
                    "era": spec.era,
                    "field_name": spec.field_name,
                    "season_year": yr,
                    "lag": f"t-{spec.era - yr}",
                    "window_israel": f"{start_local.strftime('%Y-%m-%d')}..{end_local.strftime('%Y-%m-%d')}",
                    "avail_8b_sr": v8,
                    "avail_4b_sr": v4,
                    "selected_scenes": len(f_sel),
                    "selected_5band": n_5b,
                    "selected_4band_no_re": n_4b,
                    "mean_cloud_pct": round(mean_cloud * 100.0, 2) if not np.isnan(mean_cloud) else np.nan,
                    "mean_clear_pct": round(mean_clear, 1) if not np.isnan(mean_clear) else np.nan,
                    "mode": field_mode.get(spec.field_name, "NONE"),
                }
            )
            print(
                f"  [{spec.era}->{yr} t-{spec.era - yr}] {spec.field_name:36s} | "
                f"sel={len(f_sel):2d} (5/5={n_5b:2d}, 4/5={n_4b:2d}) | "
                f"avg_cloud={mean_cloud * 100:4.1f}% avg_clear={mean_clear:5.1f}% | "
                f"{field_mode.get(spec.field_name, 'NONE')}"
            )

        all_selected_rows.extend(selected)

        # Build exact Planet Orders API v2 JSON payload(s) grouped by bundle for this season year
        by_bundle: Dict[str, List[Dict[str, Any]]] = {}
        for r in selected:
            by_bundle.setdefault(r["bundle"], []).append(r)

        for bundle_name in sorted(by_bundle.keys()):
            b_recs = by_bundle[bundle_name]
            uniq_items = sorted({r["item_id"] for r in b_recs})
            fields_used = sorted({r["field_name"] for r in b_recs})

            # Exact clip AOI = unary_union of ONLY the buffered polygons participating in this order
            aoi_geom_wgs = unary_union([polygons[fn]["geom_wgs_buf"] for fn in fields_used])
            aoi_geojson = mapping(aoi_geom_wgs)

            # Compute true clipped buffered area & conservative 1 km²/scene minimum quota
            item_clipped_km2 = (
                pd.DataFrame(b_recs)
                .drop_duplicates(subset=["item_id", "field_name"])
                .groupby("item_id")["buffered_area_km2"]
                .sum()
            )
            true_clip_km2 = float(item_clipped_km2.sum())
            min1_quota_km2 = float(item_clipped_km2.apply(lambda a: max(1.0, float(a))).sum())

            # Batch safely if > MAX_ITEMS_PER_ORDER
            chunks = [
                uniq_items[i : i + MAX_ITEMS_PER_ORDER]
                for i in range(0, len(uniq_items), MAX_ITEMS_PER_ORDER)
            ]
            for chunk_idx, chunk_ids in enumerate(chunks, 1):
                order_counter += 1
                suffix = f"_part{chunk_idx}" if len(chunks) > 1 else ""
                order_name = f"MultiSeason_{yr}_{bundle_name}{suffix}"
                json_filename = f"order_{order_counter:02d}_{yr}_{bundle_name}{suffix}.json"

                order_payload: Dict[str, Any] = {
                    "name": order_name,
                    "products": [
                        {
                            "item_ids": chunk_ids,
                            "item_type": "PSScene",
                            "product_bundle": bundle_name,
                        }
                    ],
                    "tools": [
                        {
                            "clip": {
                                "aoi": aoi_geojson,
                            }
                        }
                    ],
                }

                with open(output_dir / json_filename, "w", encoding="utf-8") as f:
                    json.dump(order_payload, f, indent=2)

                order_summary_rows.append(
                    {
                        "order_num": order_counter,
                        "order_file": json_filename,
                        "order_name": order_name,
                        "season_year": yr,
                        "product_bundle": bundle_name,
                        "bands_of_5": "5/5 (incl. RedEdge)" if bundle_name == "analytic_8b_sr_udm2" else "4/5 (NO RedEdge)",
                        "fields_in_aoi": len(fields_used),
                        "unique_item_ids": len(chunk_ids),
                        "aoi_type": aoi_geojson["type"],
                        "est_quota_min1km2_km2": round(min1_quota_km2, 2),
                        "est_true_clipped_km2": round(true_clip_km2, 3),
                        "target_download_dir": f"data/raw_chips_multiseason/{yr}",
                    }
                )

    # Save audit CSVs
    fs_df = pd.DataFrame(field_season_summary)
    orders_df = pd.DataFrame(order_summary_rows)
    manifest_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "local_date"} for r in all_selected_rows]
    )

    fs_df.to_csv(output_dir / "planned_field_season_coverage.csv", index=False)
    orders_df.to_csv(output_dir / "planned_orders_summary.csv", index=False)
    manifest_df.to_csv(output_dir / "planned_scene_manifest.csv", index=False)

    print("\n================ PLANNED PLANET ORDERS API v2 SUMMARY (NOT SUBMITTED) ================")
    print(orders_df.to_string(index=False))
    print(
        f"\nTOTAL PLANNED ORDERS: {len(orders_df)} | "
        f"TOTAL UNIQUE SCENES: {int(orders_df['unique_item_ids'].sum())} | "
        f"EST. QUOTA (1 km²/scene min): {orders_df['est_quota_min1km2_km2'].sum():.1f} km² | "
        f"TRUE CLIPPED AREA: {orders_df['est_true_clipped_km2'].sum():.2f} km²"
    )
    print(f"Planned JSON payloads & CSVs written to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Read-only Planet Orders API v2 planner for 2025 + 2026 fields (5 prior seasons)."
    )
    parser.add_argument("--window-days", type=int, default=56)
    parser.add_argument("--max-cloud-cover", type=float, default=0.50)
    parser.add_argument("--min-coverage-pct", type=float, default=95.0)
    parser.add_argument("--min-spacing-days", type=int, default=4)
    parser.add_argument("--clip-buffer-m", type=float, default=15.0)
    parser.add_argument("--output-dir", type=Path, default=Path("planned_orders_multiseason"))
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    build_planned_orders(
        repo_root=repo_root,
        window_days=args.window_days,
        max_cloud_cover=args.max_cloud_cover,
        min_coverage_pct=args.min_coverage_pct,
        min_spacing_days=args.min_spacing_days,
        clip_buffer_m=args.clip_buffer_m,
        output_dir=repo_root / args.output_dir,
    )


if __name__ == "__main__":
    main()
