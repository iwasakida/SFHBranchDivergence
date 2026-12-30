#!/usr/bin/env python3
"""Step 3: Extract full SubLink MPB and All-Branch SFHs for representative TNG100-1 (3,271)
and TNG300-1 (160) z=0 galaxies.

Reuses local GalaxyUnmixing full tree HDF5s when available, and fetches remaining
SubLink full trees via the TNG API with resumable SQLite caching.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import io
import json
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from sfh_metrics import (
    N_SNAPS,
    compute_sfh_distances,
    compute_sfh_summary,
    extract_tree_sfh,
    load_snapshot_table,
)

SNAP_CSV = WORKSPACE / "MergerTreeInfoLimit/data/derived/snapshots.csv"
TNG100_META = WORKSPACE / "MergerTreeInfoLimit/data/derived/tree_metadata.parquet"
TNG300_META = WORKSPACE / "MergerTreeInfoLimit/data/derived/tng300_metadata.parquet"
UNMIX_DATA = WORKSPACE / "GalaxyUnmixing/data"
ENV_TNG = WORKSPACE / "GalaxyMergerMemory/.env.tng"

DERIVED_DIR = ROOT / "data/derived"
CACHE_DB = DERIVED_DIR / "sfh_trees_cache.sqlite"

DB_LOCK = threading.Lock()
THREAD_LOCAL = threading.local()


def load_api_key() -> str:
    env_key = os.environ.get("TNG_API_KEY")
    if env_key:
        return env_key.strip()
    if ENV_TNG.exists():
        for line in ENV_TNG.read_text().splitlines():
            if "TNG_API_KEY=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("TNG_API_KEY not found in environment or GalaxyMergerMemory/.env.tng")


def get_session(api_key: str) -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4,
                    backoff_factor=1.0,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        sess.headers.update({"api-key": api_key})
        THREAD_LOCAL.session = sess
    return sess


def init_cache(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sfh_trees (
                sim TEXT NOT NULL,
                snap INTEGER NOT NULL,
                subfind_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                source TEXT NOT NULL,
                payload_json TEXT,
                PRIMARY KEY (sim, snap, subfind_id)
            )
            """
        )
        conn.commit()


def load_done_ids(db_path: Path, sim: str, snap: int) -> set[int]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT subfind_id FROM sfh_trees WHERE sim=? AND snap=? AND status='ok'",
            (sim, snap),
        ).fetchall()
    return {int(r[0]) for r in rows}


def build_local_tree_map() -> dict[int, str]:
    tmap: dict[int, str] = {}
    for p in sorted(glob.glob(f"{UNMIX_DATA}/**/*_tree.h5", recursive=True)):
        m = re.search(r"(\d+)_tree\.h5$", os.path.basename(p))
        if m:
            sid = int(m.group(1))
            if sid not in tmap:
                tmap[sid] = p
    return tmap


def serialize_tree_result(res: dict) -> str:
    payload = {
        "sfr_mpb": [round(float(x), 6) for x in res["sfr_mpb"]],
        "sfr_all": [round(float(x), 6) for x in res["sfr_all"]],
        "mstar_mpb": [float(x) for x in res["mstar_mpb"]],
        "mstar_all": [float(x) for x in res["mstar_all"]],
        "n_prog_per_snap": [int(x) for x in res["n_prog_per_snap"]],
        "n_nodes_total": int(res["n_nodes_total"]),
        "n_nodes_mpb": int(res["n_nodes_mpb"]),
        "mstar_z0": float(res["mstar_z0"]),
        "f_ex_sfr": float(res["f_ex_sfr"]),
        "f_ex_mpeak": float(res["f_ex_mpeak"]),
        "n_major": int(res["n_major"]),
        "n_minor": int(res["n_minor"]),
        "max_mu": float(res["max_mu"]),
        "t_last_major_gyr": None if np.isnan(res["t_last_major_gyr"]) else float(res["t_last_major_gyr"]),
        "t_last_minor_gyr": None if np.isnan(res["t_last_minor_gyr"]) else float(res["t_last_minor_gyr"]),
    }
    return json.dumps(payload, separators=(",", ":"))


def fetch_one(
    sim: str,
    snap: int,
    sid: int,
    local_path: str | None,
    snap_table: dict,
    api_key: str,
) -> tuple[int, str, str, str | None]:
    if local_path is not None:
        try:
            with h5py.File(local_path, "r") as f:
                res = extract_tree_sfh(f, snap_table)
            return sid, "ok", "local_unmixing", serialize_tree_result(res)
        except Exception as e:
            return sid, f"err_local:{type(e).__name__}", "local_unmixing", None

    fields = "SubhaloID,FirstProgenitorID,NextProgenitorID,SnapNum,SubhaloMassType,SubhaloSFR"
    url = f"https://www.tng-project.org/api/{sim}/snapshots/{snap}/subhalos/{sid}/sublink/full.hdf5?{fields}"
    sess = get_session(api_key)
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=180, allow_redirects=True)
            if r.status_code == 200:
                with h5py.File(io.BytesIO(r.content), "r") as f:
                    res = extract_tree_sfh(f, snap_table)
                return sid, "ok", "tng_api", serialize_tree_result(res)
            elif r.status_code in (404, 403):
                return sid, f"http_{r.status_code}", "tng_api", None
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            if attempt == 2:
                return sid, f"err_{type(e).__name__}", "tng_api", None
            time.sleep(1.5 * (attempt + 1))
    return sid, "err_retries", "tng_api", None


def process_simulation(
    sim: str,
    meta_df: pd.DataFrame,
    snap_table: dict,
    local_map: dict[int, str],
    api_key: str,
    workers: int,
) -> None:
    snap = 99
    sub_ids = meta_df["subfind_id"].astype(int).tolist()
    done = load_done_ids(CACHE_DB, sim, snap)
    todo = [sid for sid in sub_ids if sid not in done]
    print(f"[{sim}] total={len(sub_ids)}, already_done={len(done)}, todo={len(todo)}")

    if todo:
        t0 = time.time()
        ok_cnt = 0
        err_cnt = 0
        batch: list[tuple[str, int, int, str, str, str | None]] = []

        def flush_batch() -> None:
            if not batch:
                return
            with DB_LOCK:
                with sqlite3.connect(CACHE_DB) as conn:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO sfh_trees
                        (sim, snap, subfind_id, status, source, payload_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        batch,
                    )
                    conn.commit()
            batch.clear()

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    fetch_one,
                    sim,
                    snap,
                    sid,
                    local_map.get(sid) if sim == "TNG100-1" else None,
                    snap_table,
                    api_key,
                )
                for sid in todo
            ]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                sid, status, src, payload = fut.result()
                if status == "ok":
                    ok_cnt += 1
                else:
                    err_cnt += 1
                batch.append((sim, snap, sid, status, src, payload))
                if len(batch) >= 50:
                    flush_batch()
                if i % 100 == 0 or i == len(todo):
                    elapsed = time.time() - t0
                    rate = i / max(elapsed, 0.1)
                    print(
                        f"  [{sim}] {i}/{len(todo)} (ok={ok_cnt}, err={err_cnt}) "
                        f"elapsed={elapsed:.1f}s rate={rate:.1f}/s",
                        flush=True,
                    )
            flush_batch()

    # Export consolidated arrays + summary parquet
    export_consolidated(sim, snap, meta_df, snap_table)


def export_consolidated(
    sim: str,
    snap: int,
    meta_df: pd.DataFrame,
    snap_table: dict,
) -> None:
    with sqlite3.connect(CACHE_DB) as conn:
        rows = conn.execute(
            "SELECT subfind_id, payload_json FROM sfh_trees WHERE sim=? AND snap=? AND status='ok'",
            (sim, snap),
        ).fetchall()
    payload_map = {int(r[0]): json.loads(r[1]) for r in rows}

    matched_meta = meta_df[meta_df["subfind_id"].isin(payload_map)].reset_index(drop=True)
    n = len(matched_meta)
    print(f"[{sim}] Exporting {n}/{len(meta_df)} galaxies with valid full trees.")

    sfr_mpb_all = np.zeros((n, N_SNAPS), dtype=np.float32)
    sfr_all_all = np.zeros((n, N_SNAPS), dtype=np.float32)
    mstar_mpb_all = np.zeros((n, N_SNAPS), dtype=np.float32)
    mstar_all_all = np.zeros((n, N_SNAPS), dtype=np.float32)

    summary_rows = []
    for idx, row in matched_meta.iterrows():
        sid = int(row["subfind_id"])
        p = payload_map[sid]
        s_mpb = np.asarray(p["sfr_mpb"], dtype=np.float64)
        s_all = np.asarray(p["sfr_all"], dtype=np.float64)
        sfr_mpb_all[idx] = s_mpb.astype(np.float32)
        sfr_all_all[idx] = s_all.astype(np.float32)
        mstar_mpb_all[idx] = np.asarray(p["mstar_mpb"], dtype=np.float32)
        mstar_all_all[idx] = np.asarray(p["mstar_all"], dtype=np.float32)

        # Primary threshold (-11.0)
        sm = compute_sfh_summary(s_mpb, snap_table, ssfr_quench_thresh=-11.0)
        sa = compute_sfh_summary(s_all, snap_table, ssfr_quench_thresh=-11.0)
        # Sensitivity thresholds (-10.5 and -11.5)
        sm_105 = compute_sfh_summary(s_mpb, snap_table, ssfr_quench_thresh=-10.5, rejuv_high_thresh=-10.0)
        sa_105 = compute_sfh_summary(s_all, snap_table, ssfr_quench_thresh=-10.5, rejuv_high_thresh=-10.0)
        sm_115 = compute_sfh_summary(s_mpb, snap_table, ssfr_quench_thresh=-11.5, rejuv_high_thresh=-11.0)
        sa_115 = compute_sfh_summary(s_all, snap_table, ssfr_quench_thresh=-11.5, rejuv_high_thresh=-11.0)

        dists = compute_sfh_distances(s_all, s_mpb, snap_table)

        rec = dict(row)
        rec.update(
            {
                "n_nodes_total": p["n_nodes_total"],
                "n_nodes_mpb": p["n_nodes_mpb"],
                "f_ex_sfr": p["f_ex_sfr"],
                "f_ex_mpeak": p["f_ex_mpeak"],
                "n_major": p["n_major"],
                "n_minor": p["n_minor"],
                "max_mu": p["max_mu"],
                "t_last_major_gyr": np.nan if p["t_last_major_gyr"] is None else p["t_last_major_gyr"],
                "t_last_minor_gyr": np.nan if p["t_last_minor_gyr"] is None else p["t_last_minor_gyr"],
                # MPB & All-Branch metrics (-11.0)
                "t50_mpb": sm["t50_gyr"],
                "t50_all": sa["t50_gyr"],
                "dt50": sa["t50_gyr"] - sm["t50_gyr"],
                "abs_dt50": abs(sa["t50_gyr"] - sm["t50_gyr"]),
                "t90_mpb": sm["t90_gyr"],
                "t90_all": sa["t90_gyr"],
                "dt90": sa["t90_gyr"] - sm["t90_gyr"],
                "age_mpb": sm["t_mw_age_gyr"],
                "age_all": sa["t_mw_age_gyr"],
                "dage": sa["t_mw_age_gyr"] - sm["t_mw_age_gyr"],
                "is_quenched_mpb": sm["is_quenched_z0"],
                "is_quenched_all": sa["is_quenched_z0"],
                "tq_mpb": sm["tq_gyr"],
                "tq_all": sa["tq_gyr"],
                "dtq": sa["tq_gyr"] - sm["tq_gyr"],
                "abs_dtq": abs(sa["tq_gyr"] - sm["tq_gyr"]) if np.isfinite(sa["tq_gyr"]) and np.isfinite(sm["tq_gyr"]) else np.nan,
                "rejuv_mpb": sm["rejuv_flag"],
                "rejuv_all": sa["rejuv_flag"],
                # Sensitivity thresholds
                "tq_mpb_105": sm_105["tq_gyr"],
                "tq_all_105": sa_105["tq_gyr"],
                "dtq_105": sa_105["tq_gyr"] - sm_105["tq_gyr"],
                "rejuv_mpb_105": sm_105["rejuv_flag"],
                "rejuv_all_105": sa_105["rejuv_flag"],
                "tq_mpb_115": sm_115["tq_gyr"],
                "tq_all_115": sa_115["tq_gyr"],
                "dtq_115": sa_115["tq_gyr"] - sm_115["tq_gyr"],
                "rejuv_mpb_115": sm_115["rejuv_flag"],
                "rejuv_all_115": sa_115["rejuv_flag"],
                # Distances
                "w1_gyr": dists["w1_gyr"],
                "tvd": dists["tvd"],
            }
        )
        summary_rows.append(rec)

    prefix = "tng100" if sim == "TNG100-1" else "tng300"
    out_parquet = DERIVED_DIR / f"{prefix}_sfh_summary.parquet"
    out_npz = DERIVED_DIR / f"{prefix}_sfh_arrays.npz"

    pd.DataFrame(summary_rows).to_parquet(out_parquet, index=False)
    np.savez_compressed(
        out_npz,
        subfind_id=matched_meta["subfind_id"].to_numpy(dtype=np.int64),
        ages_gyr=snap_table["ages"].astype(np.float32),
        lookback_gyr=snap_table["lookback"].astype(np.float32),
        dt_gyr=snap_table["dt_gyr"].astype(np.float32),
        sfr_mpb=sfr_mpb_all,
        sfr_all=sfr_all_all,
        mstar_mpb=mstar_mpb_all,
        mstar_all=mstar_all_all,
    )
    print(f"[{sim}] Saved {out_parquet} and {out_npz}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--skip-tng300", action="store_true")
    parser.add_argument("--full-tng100", action="store_true", help="Use all 12,200 TNG100-1 snap99 galaxies")
    args = parser.parse_args()

    init_cache(CACHE_DB)
    snap_table = load_snapshot_table(SNAP_CSV)
    local_map = build_local_tree_map()
    api_key = load_api_key()

    if args.full_tng100:
        m100_99 = pd.read_parquet(DERIVED_DIR / "tng100_full_metadata.parquet").reset_index(drop=True)
    else:
        m100 = pd.read_parquet(TNG100_META)
        m100_99 = m100[m100["snap"] == 99].reset_index(drop=True)
    process_simulation("TNG100-1", m100_99, snap_table, local_map, api_key, args.workers)

    if not args.skip_tng300:
        m300 = pd.read_parquet(TNG300_META)
        m300_99 = m300[m300["snap"] == 99].reset_index(drop=True)
        process_simulation("TNG300-1", m300_99, snap_table, {}, api_key, args.workers)


if __name__ == "__main__":
    main()
