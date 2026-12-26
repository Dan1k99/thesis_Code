"""
Resumable Planet Orders API v2 executor for the 7 user-authorized multi-season
orders (`planned_orders_multiseason/order_*.json`).

Features:
- Strictly idempotent via `planned_orders_multiseason/submitted_orders_ledger.json`:
  records each Planet `order_id` immediately upon submission so restarts never
  duplicate orders or waste quota.
- Submits all 7 planned orders so Planet's backend processes them in parallel,
  then polls until all reach a terminal state (`success`, `partial`, `failed`).
- Streams `.tif` and `.json` outputs directly into
  `data/raw_chips_multiseason/{year}/`, writing atomically via `.part` temp files
  and skipping files that already exist with non-zero size.
- Verifies all downloaded `.tif` rasters using `rasterio.open(...)` context
  managers and generates `planned_orders_multiseason/download_verification_report.csv`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import rasterio
import requests
from dotenv import load_dotenv

ORDERS_URL: str = "https://api.planet.com/compute/ops/orders/v2"
ITEM_TYPES_URL: str = "https://api.planet.com/data/v1/item-types"

TERMINAL_STATES = {"success", "partial", "failed", "cancelled"}


def load_api_key(repo_root: Path) -> str:
    """Loads and validates `PLANET_API_KEY` from `.env`."""
    load_dotenv(repo_root / ".env")
    load_dotenv(Path.home() / ".env")
    api_key = os.getenv("PLANET_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] PLANET_API_KEY not found.", flush=True)
        sys.exit(1)
    return api_key


def load_ledger(ledger_path: Path) -> Dict[str, Any]:
    """Loads persistent submission ledger if it exists."""
    if ledger_path.exists():
        with open(ledger_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_ledger(ledger_path: Path, ledger: Dict[str, Any]) -> None:
    """Atomically writes submission ledger to disk."""
    tmp_path = ledger_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    tmp_path.replace(ledger_path)


def download_order_results(
    session: requests.Session,
    order_data: Dict[str, Any],
    dest_dir: Path,
) -> Tuple[int, int, int]:
    """Streams `.tif` and `.json` results from a completed Planet order.

    Args:
        session: Reusable HTTP session.
        order_data: Order status JSON returned by Planet Orders API v2.
        dest_dir: Local destination directory (`data/raw_chips_multiseason/{year}`).

    Returns:
        Tuple of `(downloaded_new, skipped_existing, failed_files)`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = order_data.get("_links", {}).get("results", [])

    downloaded = 0
    skipped = 0
    failed = 0

    for item in results:
        name = str(item.get("name", ""))
        location = str(item.get("location", ""))
        if not location:
            continue
        if not (name.endswith(".tif") or name.endswith(".json")):
            continue

        filename = Path(name).name
        # Avoid overwriting generic manifest.json across multiple orders in same year (e.g. 2020)
        if filename == "manifest.json":
            order_id = order_data.get("id", "unknown")
            filename = f"manifest_{order_id}.json"

        dest_path = dest_dir / filename
        if dest_path.exists() and dest_path.stat().st_size > 0:
            skipped += 1
            continue

        part_path = dest_dir / f"{filename}.part"
        ok = False
        for attempt in range(4):
            try:
                with session.get(location, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(part_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
                part_path.replace(dest_path)
                downloaded += 1
                ok = True
                break
            except Exception as exc:
                if part_path.exists():
                    part_path.unlink(missing_ok=True)
                print(
                    f"    [WARN] Retry {attempt + 1}/4 for {filename}: {exc}",
                    flush=True,
                )
                time.sleep(3.0 * (attempt + 1))

        if not ok:
            failed += 1
            print(f"    [ERROR] Failed to download {filename}", flush=True)

    return downloaded, skipped, failed


def verify_downloaded_rasters(
    base_dir: Path,
    report_path: Path,
) -> pd.DataFrame:
    """Verifies every downloaded GeoTIFF with `rasterio.open` context managers.

    Args:
        base_dir: Root directory `data/raw_chips_multiseason/`.
        report_path: Output CSV path for the verification report.

    Returns:
        Verification summary DataFrame grouped by year and raster type.
    """
    rows: List[Dict[str, Any]] = []
    for tif_path in sorted(base_dir.rglob("*.tif")):
        year_dir = tif_path.parent.name
        fname = tif_path.name
        is_udm = "udm" in fname.lower()
        size_mb = tif_path.stat().st_size / (1024.0 * 1024.0)
        try:
            with rasterio.open(tif_path) as src:
                rows.append(
                    {
                        "season_year": year_dir,
                        "filename": fname,
                        "is_udm": is_udm,
                        "bands": src.count,
                        "width": src.width,
                        "height": src.height,
                        "crs": str(src.crs),
                        "dtype": str(src.dtypes[0]) if src.count > 0 else "NONE",
                        "size_mb": round(size_mb, 3),
                        "valid": True,
                        "error": "",
                    }
                )
        except Exception as exc:
            rows.append(
                {
                    "season_year": year_dir,
                    "filename": fname,
                    "is_udm": is_udm,
                    "bands": 0,
                    "width": 0,
                    "height": 0,
                    "crs": "",
                    "dtype": "",
                    "size_mb": round(size_mb, 3),
                    "valid": False,
                    "error": str(exc),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(report_path, index=False)
    return df


def main() -> None:
    """Submits all 7 planned orders, monitors to completion, downloads, and verifies."""
    repo_root = Path(__file__).resolve().parent
    plan_dir = repo_root / "planned_orders_multiseason"
    summary_csv = plan_dir / "planned_orders_summary.csv"
    ledger_path = plan_dir / "submitted_orders_ledger.json"

    if not summary_csv.exists():
        print(f"[ERROR] Planned orders summary not found: {summary_csv}", flush=True)
        sys.exit(1)

    api_key = load_api_key(repo_root)
    session = requests.Session()
    auth_resp = session.get(ITEM_TYPES_URL, auth=(api_key, ""), timeout=30)
    if auth_resp.status_code != 200:
        print(f"[ERROR] Planet auth failed (HTTP {auth_resp.status_code})", flush=True)
        sys.exit(1)
    print("[OK] Planet API authenticated.", flush=True)

    orders_df = pd.read_csv(summary_csv)
    ledger = load_ledger(ledger_path)

    # Phase 1: Submit any orders not yet recorded in the ledger
    print(f"\n=== Phase 1: Submitting {len(orders_df)} Authorized Planet Orders ===", flush=True)
    for _, row in orders_df.iterrows():
        order_file = str(row["order_file"])
        order_name = str(row["order_name"])
        season_year = int(row["season_year"])
        target_dir = str(row["target_download_dir"])
        bundle = str(row["product_bundle"])
        n_items = int(row["unique_item_ids"])

        existing = ledger.get(order_file)
        if existing and existing.get("order_id") and existing.get("state") != "failed":
            print(
                f"  [RESUME] {order_file} already submitted -> "
                f"order_id={existing['order_id']} (last state={existing.get('state')})",
                flush=True,
            )
            continue

        payload_path = plan_dir / order_file
        with open(payload_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        print(
            f"  [SUBMIT] {order_name} ({n_items} scenes, bundle={bundle})...",
            flush=True,
        )
        for attempt in range(4):
            resp = session.post(ORDERS_URL, json=payload, auth=(api_key, ""), timeout=60)
            if resp.status_code in (200, 201, 202):
                resp_json = resp.json()
                oid = resp_json["id"]
                state = resp_json.get("state", "queued")
                ledger[order_file] = {
                    "order_id": oid,
                    "order_name": order_name,
                    "season_year": season_year,
                    "product_bundle": bundle,
                    "unique_item_ids": n_items,
                    "target_download_dir": target_dir,
                    "state": state,
                    "downloaded": False,
                    "submitted_at_utc": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
                save_ledger(ledger_path, ledger)
                print(f"    [OK] Created order_id={oid} (state={state})", flush=True)
                break
            elif resp.status_code == 429:
                wait_s = 10 * (attempt + 1)
                print(f"    [RATE LIMIT 429] Waiting {wait_s}s...", flush=True)
                time.sleep(wait_s)
            else:
                print(
                    f"    [ERROR] HTTP {resp.status_code}: {resp.text[:500]}",
                    flush=True,
                )
                break
        time.sleep(2.0)

    # Phase 2: Poll all orders in parallel until completed and stream downloads
    print("\n=== Phase 2: Polling Orders & Streaming Downloads ===", flush=True)
    poll_round = 0
    while True:
        poll_round += 1
        pending_files = [
            of
            for of, meta in ledger.items()
            if meta.get("order_id") and not meta.get("downloaded", False)
            and meta.get("state") not in ("failed", "cancelled")
        ]
        if not pending_files:
            break

        status_line_parts: List[str] = []
        for order_file in sorted(pending_files):
            meta = ledger[order_file]
            oid = meta["order_id"]
            try:
                resp = session.get(f"{ORDERS_URL}/{oid}", auth=(api_key, ""), timeout=45)
                if resp.status_code != 200:
                    status_line_parts.append(f"{meta['season_year']}:HTTP{resp.status_code}")
                    continue
                odata = resp.json()
                state = str(odata.get("state", "unknown"))
                meta["state"] = state
                meta["last_message"] = str(odata.get("last_message", ""))
                save_ledger(ledger_path, ledger)

                status_line_parts.append(f"{meta['order_name']}={state}")

                if state in ("success", "partial"):
                    dest_dir = repo_root / meta["target_download_dir"]
                    print(
                        f"\n  [READY] {meta['order_name']} (state={state}) -> "
                        f"downloading to {dest_dir}...",
                        flush=True,
                    )
                    dl_new, skipped, failed = download_order_results(
                        session, odata, dest_dir
                    )
                    meta["downloaded"] = failed == 0
                    meta["files_downloaded_new"] = dl_new
                    meta["files_skipped_existing"] = skipped
                    meta["files_failed"] = failed
                    meta["completed_at_utc"] = datetime.now(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                    save_ledger(ledger_path, ledger)
                    print(
                        f"    [DONE] {meta['order_name']}: new={dl_new}, "
                        f"skipped={skipped}, failed={failed}",
                        flush=True,
                    )
                elif state in ("failed", "cancelled"):
                    print(
                        f"\n  [FAILED] {meta['order_name']} ({oid}): "
                        f"{meta.get('last_message', '')}",
                        flush=True,
                    )
            except Exception as exc:
                status_line_parts.append(f"{meta['season_year']}:ERR({exc})")

        # Re-check if any orders remain active before sleeping
        still_pending = [
            of
            for of, meta in ledger.items()
            if meta.get("order_id") and not meta.get("downloaded", False)
            and meta.get("state") not in ("failed", "cancelled")
        ]
        if not still_pending:
            break

        if poll_round == 1 or poll_round % 2 == 0:
            ts = datetime.now().strftime("%H:%M:%S")
            print(
                f"  [{ts}] Poll #{poll_round}: " + " | ".join(status_line_parts),
                flush=True,
            )
        time.sleep(20.0)

    # Phase 3: Rasterio Integrity Verification
    print("\n=== Phase 3: Verifying All Downloaded GeoTIFFs with Rasterio ===", flush=True)
    base_dir = repo_root / "data" / "raw_chips_multiseason"
    report_path = plan_dir / "download_verification_report.csv"
    vdf = verify_downloaded_rasters(base_dir, report_path)

    if vdf.empty:
        print("[WARN] No GeoTIFF files found to verify.", flush=True)
    else:
        summary = (
            vdf.groupby(["season_year", "is_udm", "bands", "valid"])
            .agg(file_count=("filename", "count"), total_mb=("size_mb", "sum"))
            .reset_index()
        )
        print(summary.to_string(index=False), flush=True)
        n_invalid = int((~vdf["valid"]).sum())
        total_mb = float(vdf["size_mb"].sum())
        print(
            f"\nTOTAL VERIFIED RASTERS: {len(vdf)} | INVALID: {n_invalid} | "
            f"TOTAL SIZE: {total_mb:.1f} MB",
            flush=True,
        )
        print(f"Verification report saved to: {report_path}", flush=True)


if __name__ == "__main__":
    main()
