#!/usr/bin/env python3
"""Extension 2-2: Redshift dependence of SFH branch divergence in TNG100-1
comparing z=0.0 (snap 99, already fetched), z=0.5 (snap 67), and z=1.0 (snap 50).

Fetches a stratified representative sample (400 galaxies per redshift across mass bins)
of full SubLink trees at snap 67 and snap 50 via the field-filtered TNG API.
"""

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
from collections import deque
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

from sfh_metrics import LITTLE_H, load_snapshot_table

SNAP_CSV = WORKSPACE / "MergerTreeInfoLimit/data/derived/snapshots.csv"
META_PATH = WORKSPACE / "MergerTreeInfoLimit/data/derived/tree_metadata.parquet"
ENV_TNG = WORKSPACE / "GalaxyMergerMemory/.env.tng"
DERIVED = ROOT / "data/derived"
OUT_DIR = ROOT / "results"
CACHE_DB = DERIVED / "sfh_trees_multiz_cache.sqlite"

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
            HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])),
        )
        sess.headers.update({"api-key": api_key})
        THREAD_LOCAL.session = sess
    return sess


def init_db() -> None:
    with sqlite3.connect(CACHE_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS multiz_trees (
                snap INTEGER NOT NULL,
                subfind_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT,
                PRIMARY KEY (snap, subfind_id)
            )
            """
        )
        conn.commit()


def extract_tree_at_snap(f: h5py.File, snap_obs: int, snap_table: dict) -> dict:
    sub_ids = f["SubhaloID"][:]
    fp_ids = f["FirstProgenitorID"][:]
    np_ids = f["NextProgenitorID"][:]
    snaps = f["SnapNum"][:]
    sfr = np.maximum(f["SubhaloSFR"][:].astype(np.float64), 0.0)
    id_to_idx = {int(sid): i for i, sid in enumerate(sub_ids)}

    mpb_idx = []
    cur = 0
    while cur is not None:
        mpb_idx.append(cur)
        fp = int(fp_ids[cur])
        cur = id_to_idx.get(fp) if fp != -1 else None

    all_idx = []
    visited = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        all_idx.append(u)
        fp = int(fp_ids[u])
        if fp != -1 and fp in id_to_idx:
            v = id_to_idx[fp]
            while v is not None:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
                np_id = int(np_ids[v])
                v = id_to_idx.get(np_id) if np_id != -1 else None

    n_bins = snap_obs + 1
    s_mpb = np.zeros(n_bins, dtype=np.float64)
    s_all = np.zeros(n_bins, dtype=np.float64)
    m_arr = np.array(mpb_idx, dtype=np.int64)
    a_arr = np.array(all_idx, dtype=np.int64)
    vm = (snaps[m_arr] >= 0) & (snaps[m_arr] <= snap_obs)
    va = (snaps[a_arr] >= 0) & (snaps[a_arr] <= snap_obs)
    np.add.at(s_mpb, snaps[m_arr[vm]], sfr[m_arr[vm]])
    np.add.at(s_all, snaps[a_arr[va]], sfr[a_arr[va]])

    ages = snap_table["ages"][:n_bins]
    t_obs = float(ages[-1])
    edges = np.empty(n_bins + 1, dtype=np.float64)
    edges[0] = 0.0
    edges[1:n_bins] = 0.5 * (ages[:-1] + ages[1:])
    edges[n_bins] = t_obs
    dt_gyr = np.diff(edges)
    dt_yr = dt_gyr * 1e9

    wm = s_mpb * dt_yr
    wa = s_all * dt_yr
    tm, ta = float(wm.sum()), float(wa.sum())
    if tm <= 0.0 or ta <= 0.0:
        return {"valid": False}

    cm = np.concatenate([[0.0], np.cumsum(wm / tm)])
    ca = np.concatenate([[0.0], np.cumsum(wa / ta)])
    t50_mpb = t_obs - float(np.interp(0.50, cm, edges))
    t50_all = t_obs - float(np.interp(0.50, ca, edges))
    diff = np.abs(ca - cm)
    w1 = float(np.sum(0.5 * (diff[:-1] + diff[1:]) * dt_gyr))
    f_ex_sfr = float(1.0 - tm / ta)

    return {
        "valid": True,
        "t_obs_gyr": t_obs,
        "t50_mpb": t50_mpb,
        "t50_all": t50_all,
        "dt50": t50_all - t50_mpb,
        "abs_dt50": abs(t50_all - t50_mpb),
        "w1_gyr": w1,
        "f_ex_sfr": f_ex_sfr,
    }


def fetch_one(snap: int, sid: int, snap_table: dict, api_key: str):
    fields = "SubhaloID,FirstProgenitorID,NextProgenitorID,SnapNum,SubhaloSFR"
    url = f"https://www.tng-project.org/api/TNG100-1/snapshots/{snap}/subhalos/{sid}/sublink/full.hdf5?{fields}"
    sess = get_session(api_key)
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=120, allow_redirects=True)
            if r.status_code == 200:
                with h5py.File(io.BytesIO(r.content), "r") as f:
                    res = extract_tree_at_snap(f, snap, snap_table)
                return snap, sid, "ok", json.dumps(res)
            elif r.status_code in (403, 404):
                return snap, sid, f"http_{r.status_code}", None
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            if attempt == 2:
                return snap, sid, f"err_{type(e).__name__}", None
            time.sleep(1.5 * (attempt + 1))
    return snap, sid, "err_retries", None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-bin", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    init_db()
    snap_table = load_snapshot_table(SNAP_CSV)
    meta = pd.read_parquet(META_PATH)
    api_key = load_api_key()

    bins = [(9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 13.0)]
    targets = []
    for snap in (67, 50):
        sub_s = meta[meta["snap"] == snap].reset_index(drop=True)
        rng = np.random.default_rng(500 + snap)
        for lo, hi in bins:
            b = sub_s[(sub_s["log_mstar"] >= lo) & (sub_s["log_mstar"] < hi)]
            pick = b.sample(n=min(args.per_bin, len(b)), random_state=int(rng.integers(0, 10000)))
            targets.append(pick)
    target_df = pd.concat(targets, ignore_index=True)

    with sqlite3.connect(CACHE_DB) as conn:
        done = {(int(r[0]), int(r[1])) for r in conn.execute("SELECT snap, subfind_id FROM multiz_trees WHERE status='ok'").fetchall()}

    todo = [(int(r["snap"]), int(r["subfind_id"])) for _, r in target_df.iterrows() if (int(r["snap"]), int(r["subfind_id"])) not in done]
    print(f"Multi-z TNG100-1 targets: {len(target_df)}, already_done={len(target_df)-len(todo)}, todo={len(todo)}")

    if todo:
        t0 = time.time()
        batch = []
        ok_cnt = 0

        def flush():
            if not batch:
                return
            with DB_LOCK:
                with sqlite3.connect(CACHE_DB) as conn:
                    conn.executemany("INSERT OR REPLACE INTO multiz_trees VALUES (?, ?, ?, ?)", batch)
                    conn.commit()
            batch.clear()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_one, sp, sid, snap_table, api_key) for sp, sid in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                sp, sid, st, pl = fut.result()
                batch.append((sp, sid, st, pl))
                if st == "ok":
                    ok_cnt += 1
                if len(batch) >= 40:
                    flush()
                if i % 100 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  [multiz] {i}/{len(todo)} (ok={ok_cnt}) elapsed={el:.1f}s rate={i/max(el,0.1):.1f}/s", flush=True)
            flush()

    # Load all z=0.5, 1.0 results and compare with z=0.0
    with sqlite3.connect(CACHE_DB) as conn:
        rows_db = conn.execute("SELECT snap, subfind_id, payload_json FROM multiz_trees WHERE status='ok'").fetchall()
    pmap = {(int(r[0]), int(r[1])): json.loads(r[2]) for r in rows_db}

    mz_rows = []
    for _, r in target_df.iterrows():
        key = (int(r["snap"]), int(r["subfind_id"]))
        if key not in pmap or not pmap[key].get("valid", False):
            continue
        p = pmap[key]
        mz_rows.append(
            {
                "snap": key[0],
                "z_obs": float(r["z_obs"]),
                "t_obs_gyr": p["t_obs_gyr"],
                "subfind_id": key[1],
                "log_mstar": float(r["log_mstar"]),
                "f_ex_sfr": p["f_ex_sfr"],
                "dt50": p["dt50"],
                "abs_dt50": p["abs_dt50"],
                "rel_abs_dt50": p["abs_dt50"] / p["t_obs_gyr"],
                "w1_gyr": p["w1_gyr"],
                "rel_w1": p["w1_gyr"] / p["t_obs_gyr"],
            }
        )
    df_mz = pd.DataFrame(mz_rows)
    df_mz.to_parquet(DERIVED / "tng100_multiz_sfh_summary.parquet", index=False)

    # Combine with z=0.0 full sample for summary table
    df0 = pd.read_parquet(DERIVED / "tng100_sfh_summary.parquet").dropna(subset=["abs_dt50", "w1_gyr"]).copy()
    t0_age = float(snap_table["t0"])
    df0["t_obs_gyr"] = t0_age
    df0["rel_abs_dt50"] = df0["abs_dt50"] / t0_age
    df0["rel_w1"] = df0["w1_gyr"] / t0_age

    sum_rows = []
    for z_label, sdf in [("z=0.0 (snap 99)", df0), ("z=0.5 (snap 67)", df_mz[df_mz["snap"] == 67]), ("z=1.0 (snap 50)", df_mz[df_mz["snap"] == 50])]:
        t_age = float(sdf["t_obs_gyr"].iloc[0])
        for mlabel, (lo, hi) in [("All (9.5+)", (9.5, 13.0)), ("9.5-10.5", (9.5, 10.5)), ("10.5-11.0", (10.5, 11.0)), ("11.0+", (11.0, 13.0))]:
            s = sdf[(sdf["log_mstar"] >= lo) & (sdf["log_mstar"] < hi)]
            if len(s) == 0:
                continue
            sum_rows.append(
                {
                    "epoch": z_label,
                    "t_obs_gyr": t_age,
                    "mass_bin": mlabel,
                    "n_gal": len(s),
                    "f_ex_sfr_med": float(s["f_ex_sfr"].median()),
                    "dt50_med": float(s["dt50"].median()),
                    "abs_dt50_med": float(s["abs_dt50"].median()),
                    "rel_abs_dt50_pct_med": float(s["rel_abs_dt50"].median()) * 100,
                    "frac_abs_dt50_gt05": float((s["abs_dt50"] > 0.5).mean()),
                    "w1_med": float(s["w1_gyr"].median()),
                    "rel_w1_pct_med": float(s["rel_w1"].median()) * 100,
                }
            )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "ext4_redshift_dependence.csv", index=False)
    print("\n=== Extension 2-2: Redshift Dependence (TNG100-1) ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
