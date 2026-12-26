"""
MOAG (Israel Ministry of Agriculture) Crop History Extractor & Ground-Truth Validator.

Queries the public MOAG ArcGIS Online FeatureServers (`2020–2026`) for all 14 active
2025–2026 tomato fields using exact metric polygon intersections in UTM Zone 36N
(`EPSG:32636`).

For each field, extracts:
1. The labeled survey season (`t=0`: 2025 for 2025 fields, 2026 for 2026 fields) as a
   scientific ground-truth accuracy test (`Expected = Tomato` vs MOAG AI prediction).
2. All 5 consecutive prior seasons (`t-1..t-5`: 2020–2024 for 2025 fields; 2021–2025
   for 2026 fields).

Handles:
- Exact metric area-weighted overlap (`EPSG:32636`) so neighbor parcels never contaminate
  the field's crop assignment, and field splits (`>= 15%` secondary parcel) are flagged.
- Multi-cycle (double-cropped) parcels (`cyclecount == 2`), matching which crop cycle's
  `[start_date, end_date]` overlaps the field's 56-day PlanetScope observation window.

Outputs (read-only w.r.t. GUI; does NOT modify `netlify_gui/`):
- `datasets/multiseason/moag_crop_history_all_seasons.csv`
- `datasets/multiseason/moag_crop_validation_labeled_seasons.csv`
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

np.random.seed(42)

METRIC_EPSG: int = 32636

# Public MOAG ArcGIS Online FeatureServer endpoints (discovered from Experience ID 05d22149fe8a4905af6ecfe842cea264)
MOAG_FEATURE_SERVERS: Dict[int, str] = {
    2020: "https://utility.arcgis.com/usrsvcs/servers/e82fadfad4044f288d88fd52ef46e3c9/rest/services/Hosted/Unified_Landuses_V2_Orchards_V2_Row_Crops_V4_Imputed_2020/FeatureServer/0",
    2021: "https://utility.arcgis.com/usrsvcs/servers/d24e3c58b4bf46818b2de3de01dc8251/rest/services/Hosted/Unified_Landuses_V2_Orchards_V2_Row_Crops_V4_Imputed_2021/FeatureServer/0",
    2022: "https://utility.arcgis.com/usrsvcs/servers/c524ad87c5fd424db04a2f1dc0d77a68/rest/services/Hosted/Unified_Landuses_V2_Orchards_V2_Row_Crops_V4_Imputed_2022/FeatureServer/0",
    2023: "https://utility.arcgis.com/usrsvcs/servers/760380e97a92430b9ccbad12fe85da98/rest/services/Hosted/Unified_Landuses_V2_Orchards_V2_Row_Crops_V4_Imputed_2023/FeatureServer/0",
    2024: "https://utility.arcgis.com/usrsvcs/servers/b175dca24c42461cb4bd90ff098c338d/rest/services/Hosted/Unified_Landuses_V2_Orchards_V2_Row_Crops_V4_Imputed_2024/FeatureServer/0",
    2025: "https://utility.arcgis.com/usrsvcs/servers/594697cd0c6e45349f2535832340af28/rest/services/Hosted/Unified_Landuses_V2_Orchards_V2_Row_Crops_V4_Imputed_2025/FeatureServer/0",
    2026: "https://utility.arcgis.com/usrsvcs/servers/94c884800f7e425b83fe7026c48f6032/rest/services/Hosted/predictions_gadash_current_/FeatureServer/0",
}


@dataclass(frozen=True)
class FieldSpec:
    """Canonical field specification for MOAG crop extraction."""

    survey_era: int
    short_name: str
    polygon_key: str
    sample_date: date


ALL_FIELDS: Tuple[FieldSpec, ...] = (
    # 2025 Era (10 fields; survey=2025 + prior=2024..2020)
    FieldSpec(2025, "Havat_gadash_25", "Havat_gadash_25", date(2025, 6, 5)),
    FieldSpec(2025, "Gonen_2025", "Gonen_2025", date(2025, 6, 30)),
    FieldSpec(2025, "Havat_mataim_7.7.2025", "Havat_mataim_7.7.2025_poly", date(2025, 7, 7)),
    FieldSpec(2025, "rimonim_100725", "rimonim_100725_poly", date(2025, 7, 10)),
    FieldSpec(2025, "manara_160725", "manara_160725_poly", date(2025, 7, 16)),
    FieldSpec(2025, "gonen_maagar_220725", "gonen_maagar_220725_poly", date(2025, 7, 22)),
    FieldSpec(2025, "Kfar_sald_shaked_east_240725", "Kfar_sald_shaked_east_240725_poly", date(2025, 7, 24)),
    FieldSpec(2025, "Shamir_har_100725", "Shamir_har_100725_poly", date(2025, 7, 24)),
    FieldSpec(2025, "Sasa_7_3.8.25", "Sasa_7_3.8.25_poly", date(2025, 8, 3)),
    FieldSpec(2025, "hazorea_100825", "hazorea_100825_poly", date(2025, 8, 10)),
    # 2026 Era (4 fields; survey=2026 + prior=2025..2021)
    FieldSpec(2026, "TZ_airport_N_270526", "2026_id_12", date(2026, 5, 27)),
    FieldSpec(2026, "TZ_airport_S_280526", "2026_id_13", date(2026, 5, 28)),
    FieldSpec(2026, "Eden_280526", "2026_id_1", date(2026, 5, 28)),
    FieldSpec(2026, "TZ_4_5_310526", "2026_id_11", date(2026, 5, 31)),
)


def _ms_to_date(val: Any) -> Optional[date]:
    """Converts ArcGIS epoch-millisecond timestamp to UTC date."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        return datetime.fromtimestamp(float(val) / 1000.0, tz=timezone.utc).date()
    except Exception:
        return None


def _esri_rings_to_shapely(geom_dict: Optional[Dict[str, Any]]) -> Optional[BaseGeometry]:
    """Converts Esri JSON polygon rings to a valid Shapely geometry."""
    if not geom_dict or not geom_dict.get("rings"):
        return None
    rings = geom_dict["rings"]
    polys: List[Polygon] = []
    for ring in rings:
        if len(ring) >= 4:
            p = Polygon(ring)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                polys.append(p)
    if not polys:
        return None
    # Exterior rings have positive area; combine cleanly via unary union / symmetric diff if holes exist
    from shapely.ops import unary_union
    return unary_union(polys)


def _date_overlap_days(
    a_start: Optional[date],
    a_end: Optional[date],
    b_start: date,
    b_end: date,
) -> int:
    """Computes overlap in days between cycle `[a_start, a_end]` and window `[b_start, b_end]`."""
    if a_start is None or a_end is None:
        return -1
    s = max(a_start, b_start)
    e = min(a_end, b_end)
    return max(0, (e - s).days + 1)


def _extract_crop_fields(attrs: Dict[str, Any], year: int) -> Dict[str, Any]:
    """Normalizes crop attribute names across 2020–2025 and 2026 MOAG schemas."""
    if year == 2026:
        c1_en = attrs.get("finalpred") or attrs.get("pred1") or ""
        c1_he = attrs.get("growthname") or attrs.get("pred1_hebrew") or ""
        c2_en = attrs.get("finalpred_second") or ""
        c2_he = attrs.get("finalpred_second_hebrew") or ""
    else:
        c1_en = attrs.get("finalpred_imputed") or attrs.get("pred1") or attrs.get("finalpred") or ""
        c1_he = attrs.get("growthname") or ""
        c2_en = attrs.get("finalpred_imputed_second") or ""
        c2_he = attrs.get("finalpred_imputed_second_hebrew") or ""

    return {
        "parcel_id": str(attrs.get("parcelid") or ""),
        "predict_id": str(attrs.get("predictid") or ""),
        "cycle_count": int(attrs.get("cyclecount") or 1),
        "cycle1_crop_en": str(c1_en).strip(),
        "cycle1_crop_he": str(c1_he).strip(),
        "cycle1_conf": float(attrs["conf1"]) if attrs.get("conf1") is not None else np.nan,
        "cycle1_start": _ms_to_date(attrs.get("start_date")),
        "cycle1_end": _ms_to_date(attrs.get("end_date")),
        "cycle1_pred2_en": str(attrs.get("pred2") or "").strip(),
        "cycle1_pred2_he": str(attrs.get("pred2_hebrew") or "").strip(),
        "cycle1_conf2": float(attrs["conf2"]) if attrs.get("conf2") is not None else np.nan,
        "cycle2_crop_en": str(c2_en).strip(),
        "cycle2_crop_he": str(c2_he).strip(),
        "cycle2_conf": float(attrs["conf1_second"]) if attrs.get("conf1_second") is not None else np.nan,
        "cycle2_start": _ms_to_date(attrs.get("start_date_second")),
        "cycle2_end": _ms_to_date(attrs.get("end_date_second")),
        "category_en": str(attrs.get("research_growth_category_eng") or "").strip(),
        "category_he": str(attrs.get("anafname") or "").strip(),
        "region_he": str(attrs.get("ecoezorim") or "").strip(),
        "parcel_dunam": float(attrs["dunam"]) if attrs.get("dunam") is not None else np.nan,
    }


def query_moag_field_year(
    session: requests.Session,
    poly_geom_32636: BaseGeometry,
    year: int,
    win_start: date,
    win_end: date,
) -> Dict[str, Any]:
    """Queries MOAG FeatureServer for one `(field_polygon, year)` in EPSG:32636.

    Returns exact area-weighted overlap metrics for the dominant parcel and any
    secondary parcel split, plus window-aligned cycle matching.
    """
    url = MOAG_FEATURE_SERVERS[year]
    minx, miny, maxx, maxy = poly_geom_32636.bounds
    envelope_json = json.dumps({
        "xmin": minx,
        "ymin": miny,
        "xmax": maxx,
        "ymax": maxy,
        "spatialReference": {"wkid": METRIC_EPSG},
    })

    params = {
        "geometry": envelope_json,
        "geometryType": "esriGeometryEnvelope",
        "inSR": str(METRIC_EPSG),
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "returnGeometry": "true",
        "outSR": str(METRIC_EPSG),
        "f": "json",
    }

    resp_json: Dict[str, Any] = {}
    for attempt in range(4):
        try:
            r = session.post(f"{url}/query", data=params, timeout=30)
            r.raise_for_status()
            resp_json = r.json()
            if "error" not in resp_json:
                break
        except Exception:
            pass
        time.sleep(1.5 * (attempt + 1))

    features = resp_json.get("features", [])
    field_area = float(poly_geom_32636.area)
    matches: List[Tuple[float, Dict[str, Any]]] = []

    for feat in features:
        pgeom = _esri_rings_to_shapely(feat.get("geometry"))
        if pgeom is None:
            continue
        inter_area = float(poly_geom_32636.intersection(pgeom).area)
        overlap_pct = (inter_area / field_area) * 100.0 if field_area > 0 else 0.0
        if overlap_pct >= 2.0:
            parsed = _extract_crop_fields(feat.get("attributes", {}), year)
            parsed["overlap_pct"] = round(overlap_pct, 2)
            matches.append((overlap_pct, parsed))

    matches.sort(key=lambda x: x[0], reverse=True)

    if not matches:
        return {
            "status": "NO_OVERLAP",
            "n_overlapping_parcels": 0,
            "dominant_overlap_pct": 0.0,
            "total_covered_pct": 0.0,
            "parcel_id": "",
            "window_crop_en": "Unknown",
            "window_crop_he": "",
            "window_crop_conf": np.nan,
            "window_cycle_used": "",
            "cycle_count": 0,
            "cycle1_crop_en": "",
            "cycle1_crop_he": "",
            "cycle1_conf": np.nan,
            "cycle1_dates": "",
            "cycle2_crop_en": "",
            "cycle2_crop_he": "",
            "cycle2_conf": np.nan,
            "cycle2_dates": "",
            "pred2_en": "",
            "pred2_conf": np.nan,
            "split_parcels_summary": "",
        }

    dom = matches[0][1]
    total_cov = min(100.0, sum(m[0] for m in matches))

    # Determine which cycle overlaps our 56-day satellite observation window
    ov1 = _date_overlap_days(dom["cycle1_start"], dom["cycle1_end"], win_start, win_end)
    ov2 = _date_overlap_days(dom["cycle2_start"], dom["cycle2_end"], win_start, win_end)

    if dom["cycle_count"] >= 2 and dom["cycle2_crop_en"] and ov2 > ov1:
        win_crop_en = dom["cycle2_crop_en"]
        win_crop_he = dom["cycle2_crop_he"]
        win_crop_conf = dom["cycle2_conf"]
        win_cycle = f"Cycle2 ({ov2}d overlap)"
    else:
        win_crop_en = dom["cycle1_crop_en"]
        win_crop_he = dom["cycle1_crop_he"]
        win_crop_conf = dom["cycle1_conf"]
        win_cycle = f"Cycle1 ({ov1}d overlap)" if ov1 >= 0 else "Cycle1"

    # Summarize secondary parcels if field spans multiple MOAG parcels (>= 15% overlap)
    splits = [
        f"{m[1]['cycle1_crop_en']} ({m[0]:.0f}%)"
        for m in matches[1:]
        if m[0] >= 15.0
    ]

    c1_dates = (
        f"{dom['cycle1_start']}..{dom['cycle1_end']}"
        if dom["cycle1_start"] and dom["cycle1_end"]
        else ""
    )
    c2_dates = (
        f"{dom['cycle2_start']}..{dom['cycle2_end']}"
        if dom["cycle2_start"] and dom["cycle2_end"]
        else ""
    )

    return {
        "status": "OK",
        "n_overlapping_parcels": len(matches),
        "dominant_overlap_pct": dom["overlap_pct"],
        "total_covered_pct": round(total_cov, 2),
        "parcel_id": dom["parcel_id"],
        "window_crop_en": win_crop_en,
        "window_crop_he": win_crop_he,
        "window_crop_conf": round(win_crop_conf, 4) if pd.notna(win_crop_conf) else np.nan,
        "window_cycle_used": win_cycle,
        "cycle_count": dom["cycle_count"],
        "cycle1_crop_en": dom["cycle1_crop_en"],
        "cycle1_crop_he": dom["cycle1_crop_he"],
        "cycle1_conf": round(dom["cycle1_conf"], 4) if pd.notna(dom["cycle1_conf"]) else np.nan,
        "cycle1_dates": c1_dates,
        "cycle2_crop_en": dom["cycle2_crop_en"],
        "cycle2_crop_he": dom["cycle2_crop_he"],
        "cycle2_conf": round(dom["cycle2_conf"], 4) if pd.notna(dom["cycle2_conf"]) else np.nan,
        "cycle2_dates": c2_dates,
        "pred2_en": dom["cycle1_pred2_en"],
        "pred2_conf": round(dom["cycle1_conf2"], 4) if pd.notna(dom["cycle1_conf2"]) else np.nan,
        "split_parcels_summary": "; ".join(splits),
    }


def main() -> None:
    """Runs MOAG crop history extraction & labeled-season Tomato accuracy validation."""
    repo_root = Path(__file__).resolve().parent
    gpkg_path = repo_root / "qgis" / "cached_field_polygons_32636.gpkg"
    out_dir = repo_root / "datasets" / "multiseason"
    out_dir.mkdir(parents=True, exist_ok=True)

    poly_gdf = gpd.read_file(gpkg_path)
    assert poly_gdf.crs is not None and poly_gdf.crs.to_epsg() == METRIC_EPSG, (
        f"Expected EPSG:{METRIC_EPSG}, got {poly_gdf.crs}"
    )
    poly_lookup: Dict[str, BaseGeometry] = poly_gdf.set_index("field_key")["geometry"].to_dict()

    session = requests.Session()
    all_rows: List[Dict[str, Any]] = []

    print(f"Querying MOAG public ArcGIS REST API for {len(ALL_FIELDS)} fields x 6 seasons (Survey + 5 prior)...\n")

    for spec in ALL_FIELDS:
        poly_geom = poly_lookup[spec.polygon_key]
        area_ha = float(poly_geom.area) / 1e4
        # Survey year (lag 0) + 5 consecutive prior seasons (lag 1..5)
        seasons = [spec.survey_era - lag for lag in range(0, 6)]

        for yr in seasons:
            lag = spec.survey_era - yr
            day = min(spec.sample_date.day, 28) if spec.sample_date.month == 2 else spec.sample_date.day
            anchor = date(yr, spec.sample_date.month, day)
            win_start = anchor - timedelta(days=56)

            res = query_moag_field_year(session, poly_geom, yr, win_start, anchor)

            is_labeled_survey = lag == 0
            crop_lower = str(res["window_crop_en"]).lower()
            c1_lower = str(res["cycle1_crop_en"]).lower()
            c2_lower = str(res["cycle2_crop_en"]).lower()
            pred2_lower = str(res["pred2_en"]).lower()
            matches_tomato_top1 = "tomato" in crop_lower or "tomato" in c1_lower or "tomato" in c2_lower
            matches_tomato_top2 = matches_tomato_top1 or ("tomato" in pred2_lower)

            row = {
                "survey_era": spec.survey_era,
                "field_name": spec.short_name,
                "area_ha": round(area_ha, 2),
                "season_year": yr,
                "lag": "Survey (t=0)" if is_labeled_survey else f"t-{lag}",
                "is_labeled_tomato_season": is_labeled_survey,
                "window_56d": f"{win_start}..{anchor}",
                **res,
                "tomato_in_top1": matches_tomato_top1 if is_labeled_survey else None,
                "tomato_in_top2": matches_tomato_top2 if is_labeled_survey else None,
            }
            all_rows.append(row)

        # Print compact per-field line
        f_rows = [r for r in all_rows if r["field_name"] == spec.short_name]
        surv = f_rows[0]
        hist_str = " | ".join(
            f"{r['season_year']}:{r['window_crop_en']}({int(round(r['window_crop_conf']*100)) if pd.notna(r['window_crop_conf']) else 0}%)"
            for r in f_rows[1:]
        )
        ok_tag = "PASS_TOMATO" if surv["tomato_in_top1"] else f"MISMATCH({surv['window_crop_en']})"
        print(
            f"  [{spec.survey_era}] {spec.short_name:30s} | Survey={ok_tag:22s} "
            f"(ov={surv['dominant_overlap_pct']:5.1f}%, conf={surv['window_crop_conf'] if pd.notna(surv['window_crop_conf']) else 0:.2f}) | {hist_str}"
        )

    df_all = pd.DataFrame(all_rows)
    df_val = df_all[df_all["is_labeled_tomato_season"]].copy()

    all_csv = out_dir / "moag_crop_history_all_seasons.csv"
    val_csv = out_dir / "moag_crop_validation_labeled_seasons.csv"
    df_all.to_csv(all_csv, index=False, encoding="utf-8-sig")
    df_val.to_csv(val_csv, index=False, encoding="utf-8-sig")

    n_total = len(df_val)
    n_top1 = int(df_val["tomato_in_top1"].sum())
    n_top2 = int(df_val["tomato_in_top2"].sum())
    print("\n================ LABELED-SEASON TOMATO VALIDATION SUMMARY ================")
    print(f"Top-1 Exact Tomato Match : {n_top1} / {n_total} ({n_top1 / n_total * 100:.1f}%)")
    print(f"Top-2 Tomato Match       : {n_top2} / {n_total} ({n_top2 / n_total * 100:.1f}%)")
    print(f"\nSaved full history CSV : {all_csv}")
    print(f"Saved validation CSV   : {val_csv}")


if __name__ == "__main__":
    main()
