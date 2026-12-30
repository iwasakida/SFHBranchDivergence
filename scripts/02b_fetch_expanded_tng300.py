#!/usr/bin/env python3
"""Fetch an expanded stratified TNG300-1 z=0 sample (1,000 galaxies: 200 per mass bin
across [9.5, 10.0, 10.5, 11.0, 11.5, 12.6]) with observables (L1/L2) + full SubLink SFH."""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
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
    LITTLE_H,
    N_SNAPS,
    compute_sfh_distances,
    compute_sfh_summary,
    extract_tree_sfh,
    load_snapshot_table,
)

SNAP_CSV = WORKSPACE / "MergerTreeInfoLimit/data/derived/snapshots.csv"
ENV_TNG = WORKSPACE / "GalaxyMergerMemory/.env.tng"
DERIVED_DIR = ROOT / "data/derived"
CACHE_DB = DERIVED_DIR / "sfh_trees_cache.sqlite"
OBS_DB = DERIVED_DIR / "tng300_expanded_obs.sqlite"
BASE_URL = "https://www.tng-project.org/api/TNG300-1"
Z_SOLAR = 0.0127

DB_LOCK = threading.Lock()
THREAD_LOCAL = threading.local()


def load_api_key() -> str:
    env_key = os.environ.get("TNG_API_KEY")
    if env_key:
        return env_key.strip()
    for line in ENV_TNG.read_text().splitlines():
        if "TNG_API_KEY=" in line:
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("TNG_API_KEY not found")


def get_session(api_key: str) -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504]
                )
            ),
        )
        sess.headers.update({"api-key": api_key})
        THREAD_LOCAL.session = sess
    return sess


def init_obs_db() -> None:
    with sqlite3.connect(OBS_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tng300_obs (
                subfind_id INTEGER PRIMARY KEY,
                status TEXT NOT NULL,
                obs_json TEXT
            )
            """
        )
        conn.commit()


def query_tng300_ids(api_key: str, per_bin: int = 200) -> list[int]:
    sess = get_session(api_key)
    bins_log = [(9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 11.5), (11.5, 12.6)]
    rng = np.random.default_rng(2026)
    picked: list[int] = []
    # Include existing 160 ids first to avoid wasting already-fetched trees
    existing_meta = pd.read_parquet(WORKSPACE / "MergerTreeInfoLimit/data/derived/tng300_metadata.parquet")
    existing_99 = set(existing_meta[existing_meta["snap"] == 99]["subfind_id"].astype(int).tolist())

    for lo, hi in bins_log:
        m_lo = (10**lo) * LITTLE_H / 1e10
        m_hi = (10**hi) * LITTLE_H / 1e10
        url = (
            f"{BASE_URL}/snapshots/99/subhalos/"
            f"?mass_stars__gt={m_lo:.6f}&mass_stars__lt={m_hi:.6f}"
            f"&subhaloflag=1&limit=1000"
        )
        r = sess.get(url, timeout=60)
        r.raise_for_status()
        ids = [int(item["id"]) for item in r.json().get("results", [])]
        # Prefer keeping existing ones in this bin + random sample from remaining
        keep = [i for i in ids if i in existing_99]
        rest = [i for i in ids if i not in existing_99]
        need = max(per_bin - len(keep), 0)
        if len(rest) > need:
            add = rng.choice(rest, size=need, replace=False).tolist()
        else:
            add = rest
        chosen = keep[:per_bin] + add
        picked.extend(chosen)
        print(f"  TNG300-1 bin [{lo}, {hi}): pool={len(ids)}, picked={len(chosen)} (reused={min(len(keep), per_bin)})")
    return sorted(set(picked))


def fetch_obs_and_tree(sid: int, snap_table: dict, api_key: str, need_obs: bool, need_tree: bool):
    sess = get_session(api_key)
    obs_res = None
    tree_res = None

    if need_obs:
        try:
            r = sess.get(f"{BASE_URL}/snapshots/99/subhalos/{sid}/", timeout=60)
            if r.status_code == 200:
                d = r.json()
                mstar = max(float(d["mass_stars"]) * 1e10 / LITTLE_H, 1e5)
                mgas = max(float(d["mass_gas"]) * 1e10 / LITTLE_H, 0.0)
                sfr = max(float(d["sfr"]), 0.0)
                re_kpc = max(float(d["halfmassrad_stars"]) / LITTLE_H, 0.05)
                zstar = float(d["starmetallicity"])
                obs_res = (
                    "ok",
                    json.dumps(
                        {
                            "snap": 99,
                            "z_obs": 0.0,
                            "subfind_id": sid,
                            "fof_id": int(d["grnr"]),
                            "is_central": int(d.get("primary_flag", 0)),
                            "log_mstar": float(np.log10(mstar)),
                            "log_ssfr": float(np.log10(np.clip(sfr / mstar, 1e-13, 1e-7))),
                            "f_gas": float(mgas / max(mgas + mstar, 1.0)),
                            "log_zstar": float(np.log10(np.clip(zstar / Z_SOLAR, 10**-2.5, 10.0))),
                            "log_re_kpc": float(np.log10(re_kpc)),
                            "color_ub": float(d["stellarphotometrics_u"] - d["stellarphotometrics_b"]),
                            "color_gr": float(d["stellarphotometrics_g"] - d["stellarphotometrics_r"]),
                            "color_ri": float(d["stellarphotometrics_r"] - d["stellarphotometrics_i"]),
                            "color_iz": float(d["stellarphotometrics_i"] - d["stellarphotometrics_z"]),
                        }
                    ),
                )
            else:
                obs_res = (f"http_{r.status_code}", None)
        except Exception as e:
            obs_res = (f"err_{type(e).__name__}", None)

    if need_tree:
        fields = "SubhaloID,FirstProgenitorID,NextProgenitorID,SnapNum,SubhaloMassType,SubhaloSFR"
        url = f"{BASE_URL}/snapshots/99/subhalos/{sid}/sublink/full.hdf5?{fields}"
        for attempt in range(3):
            try:
                r = sess.get(url, timeout=180, allow_redirects=True)
                if r.status_code == 200:
                    with h5py.File(io.BytesIO(r.content), "r") as f:
                        res = extract_tree_sfh(f, snap_table)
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
                    tree_res = ("ok", json.dumps(payload, separators=(",", ":")))
                    break
                elif r.status_code in (403, 404):
                    tree_res = (f"http_{r.status_code}", None)
                    break
                time.sleep(1.5 * (attempt + 1))
            except Exception as e:
                if attempt == 2:
                    tree_res = (f"err_{type(e).__name__}", None)
                time.sleep(1.5 * (attempt + 1))

    return sid, obs_res, tree_res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-bin", type=int, default=200)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    init_obs_db()
    snap_table = load_snapshot_table(SNAP_CSV)
    api_key = load_api_key()

    ids = query_tng300_ids(api_key, per_bin=args.per_bin)
    print(f"Total TNG300-1 target IDs: {len(ids)}")

    with sqlite3.connect(OBS_DB) as conn:
        done_obs = {int(r[0]) for r in conn.execute("SELECT subfind_id FROM tng300_obs WHERE status='ok'").fetchall()}
    with sqlite3.connect(CACHE_DB) as conn:
        done_tree = {
            int(r[0])
            for r in conn.execute(
                "SELECT subfind_id FROM sfh_trees WHERE sim='TNG300-1' AND snap=99 AND status='ok'"
            ).fetchall()
        }

    todo = [(sid, sid not in done_obs, sid not in done_tree) for sid in ids if (sid not in done_obs or sid not in done_tree)]
    print(f"Already done: obs={len(done_obs & set(ids))}, tree={len(done_tree & set(ids))}, todo={len(todo)}")

    t0 = time.time()
    obs_batch = []
    tree_batch = []

    def flush() -> None:
        with DB_LOCK:
            if obs_batch:
                with sqlite3.connect(OBS_DB) as conn:
                    conn.executemany("INSERT OR REPLACE INTO tng300_obs VALUES (?, ?, ?)", obs_batch)
                    conn.commit()
                obs_batch.clear()
            if tree_batch:
                with sqlite3.connect(CACHE_DB) as conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO sfh_trees (sim, snap, subfind_id, status, source, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                        tree_batch,
                    )
                    conn.commit()
                tree_batch.clear()

    if todo:
        ok_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_obs_and_tree, sid, snap_table, api_key, no, nt) for sid, no, nt in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                sid, o_res, t_res = fut.result()
                if o_res is not None:
                    obs_batch.append((sid, o_res[0], o_res[1]))
                if t_res is not None:
                    tree_batch.append(("TNG300-1", 99, sid, t_res[0], "tng_api", t_res[1]))
                    if t_res[0] == "ok":
                        ok_cnt += 1
                if len(obs_batch) >= 40 or len(tree_batch) >= 40:
                    flush()
                if i % 100 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  [TNG300-1] {i}/{len(todo)} (tree_ok={ok_cnt}) elapsed={el:.1f}s rate={i/max(el,0.1):.1f}/s", flush=True)
            flush()

    # Export consolidated TNG300-1 parquet + npz using same export helper
    with sqlite3.connect(OBS_DB) as conn:
        obs_rows = [json.loads(r[0]) for r in conn.execute("SELECT obs_json FROM tng300_obs WHERE status='ok'").fetchall()]
    meta_df = pd.DataFrame(obs_rows).sort_values("subfind_id").reset_index(drop=True)
    # Import export_consolidated from 02_fetch_representative_trees
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    mod02 = import_module("02_fetch_representative_trees")
    mod02.export_consolidated("TNG300-1", 99, meta_df, snap_table)


if __name__ == "__main__":
    main()
