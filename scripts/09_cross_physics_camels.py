#!/usr/bin/env python3
"""Extension 2-1: Cross-physics validation across CAMELS-SIMBA (Gizmo MFM + jet AGN)
and CAMELS-Astrid (MP-Gadget SPH) using local full SubLink tree_extended.hdf5 files.

Also evaluates zero-shot transfer of a TNG100-1 trained common-feature model
(L1: M*, sSFR; L2_Phys: M*, sSFR, Z*, Re, f_gas) onto SIMBA and Astrid.
"""

from __future__ import annotations

import glob
from collections import deque
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.integrate import quad
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DERIVED = ROOT / "data/derived"
OUT_DIR = ROOT / "results"

CAMELS_H0 = 67.11
CAMELS_H = CAMELS_H0 / 100.0
CAMELS_OM = 0.30
CAMELS_OL = 0.70
Z_SOLAR = 0.0127

CAMELS_SCALE_FACTORS = np.array(
    [
        0.14285714285714285, 0.16666666666666666, 0.20000000000000001, 0.22222222222222221,
        0.25000000000000000, 0.26224106383075863, 0.27508150223635208, 0.28855066314649669,
        0.30267933149043275, 0.31749979955853558, 0.33304594080913202, 0.34935328728921061,
        0.36645911084598093, 0.38440250831489575, 0.40322449087884116, 0.42296807780273343,
        0.44367839475775949, 0.46540277695999255, 0.48819087735911099, 0.51209478012449861,
        0.53716911968810777, 0.56347120561616593, 0.59106115359513400, 0.62000202283129346,
        0.65035996017800268, 0.68220435132003698, 0.71560797936055653, 0.75064719117316747,
        0.78740207189928924, 0.82595662798965230, 0.86639897920829023, 0.90882156003786141,
        0.95332133094663396, 1.00000000000000000,
    ],
    dtype=np.float64,
)
N_CAMELS = len(CAMELS_SCALE_FACTORS)


def cosmic_age_gyr(z: float, h0: float, om: float, ol: float) -> float:
    t_h = 977.7922216731282 / h0
    val, _ = quad(lambda zp: 1.0 / ((1.0 + zp) * np.sqrt(om * (1.0 + zp) ** 3 + ol)), z, np.inf, epsabs=1e-10, epsrel=1e-10)
    return float(t_h * val)


def build_camels_time_grid() -> dict[str, np.ndarray]:
    ages = np.array([cosmic_age_gyr(1.0 / a - 1.0, CAMELS_H0, CAMELS_OM, CAMELS_OL) for a in CAMELS_SCALE_FACTORS])
    t0 = float(ages[-1])
    edges = np.empty(N_CAMELS + 1, dtype=np.float64)
    edges[0] = 0.0
    edges[1:N_CAMELS] = 0.5 * (ages[:-1] + ages[1:])
    edges[N_CAMELS] = t0
    dt_gyr = np.diff(edges)
    return {"ages": ages, "edges": edges, "dt_gyr": dt_gyr, "t0": t0}


def summarize_sfh(sfr: np.ndarray, tg: dict[str, np.ndarray]) -> dict[str, float]:
    sfr = np.maximum(sfr, 0.0)
    dt_gyr = tg["dt_gyr"]
    dt_yr = dt_gyr * 1e9
    edges = tg["edges"]
    ages = tg["ages"]
    t0 = float(tg["t0"])
    dm = sfr * dt_yr
    tot = float(dm.sum())
    if tot <= 0.0:
        return {"t50": np.nan, "tq": np.nan, "is_q": 1.0, "tot": 0.0}
    cum_m = np.cumsum(dm)
    cum_f = np.concatenate([[0.0], cum_m / tot])
    t50 = t0 - float(np.interp(0.50, cum_f, edges))
    ssfr = np.where(cum_m > 0, sfr / np.maximum(cum_m, 1.0), 0.0)
    log_ssfr = np.log10(np.clip(ssfr, 1e-13, 1e-7))
    is_q = float(log_ssfr[-1] < -11.0)
    tq = np.nan
    if log_ssfr[-1] < -11.0:
        above = np.where(log_ssfr >= -11.0)[0]
        if len(above) > 0:
            ls = int(above[-1])
            if ls < len(ages) - 1:
                y0, y1 = log_ssfr[ls], log_ssfr[ls + 1]
                frac = (-11.0 - y0) / (y1 - y0) if y1 != y0 else 0.5
                tq = float(t0 - (ages[ls] + np.clip(frac, 0.0, 1.0) * (ages[ls + 1] - ages[ls])))
            else:
                tq = 0.0
        else:
            tq = float(t0 - ages[0])
    return {"t50": t50, "tq": tq, "is_q": is_q, "tot": tot}


def w1_distance(sfr_a: np.ndarray, sfr_b: np.ndarray, tg: dict[str, np.ndarray]) -> float:
    dt_gyr = tg["dt_gyr"]
    dt_yr = dt_gyr * 1e9
    wa = np.maximum(sfr_a, 0.0) * dt_yr
    wb = np.maximum(sfr_b, 0.0) * dt_yr
    sa, sb = float(wa.sum()), float(wb.sum())
    if sa <= 0.0 or sb <= 0.0:
        return np.nan
    ca = np.concatenate([[0.0], np.cumsum(wa / sa)])
    cb = np.concatenate([[0.0], np.cumsum(wb / sb)])
    diff = np.abs(ca - cb)
    return float(np.sum(0.5 * (diff[:-1] + diff[1:]) * dt_gyr))


def extract_camels_sim(sim_name: str, raw_dir: Path, tg: dict[str, np.ndarray]) -> pd.DataFrame:
    files = sorted(glob.glob(str(raw_dir / "CV_*_tree_extended.hdf5")))
    rows = []
    for fpath in files:
        cv_box = Path(fpath).name.split("_tree")[0]
        with h5py.File(fpath, "r") as f:
            sub_ids = f["SubhaloID"][:]
            fp_ids = f["FirstProgenitorID"][:]
            np_ids = f["NextProgenitorID"][:]
            snaps = f["SnapNum"][:]
            sfr = np.maximum(f["SubhaloSFR"][:].astype(np.float64), 0.0)
            mtype = f["SubhaloMassType"][:]
            mstar = np.maximum(mtype[:, 4].astype(np.float64) * 1e10 / CAMELS_H, 0.0)
            mgas = np.maximum(mtype[:, 0].astype(np.float64) * 1e10 / CAMELS_H, 0.0)
            zstar = f["SubhaloStarMetallicity"][:].astype(np.float64)
            re_kpc = f["SubhaloHalfmassRadType"][:, 4].astype(np.float64) / CAMELS_H
            subfind_id = f["SubfindID"][:] if "SubfindID" in f else sub_ids
            fof_id = f["SubhaloGrNr"][:] if "SubhaloGrNr" in f else np.arange(len(sub_ids))

        id_to_idx = {int(sid): i for i, sid in enumerate(sub_ids)}
        roots = np.where((snaps == 33) & (mstar >= 10**9.5))[0]
        print(f"  [{sim_name} {cv_box}] roots(z=0, logM>=9.5) = {len(roots)}")

        for r_idx in roots:
            # MPB
            mpb_idx = []
            cur = int(r_idx)
            while cur is not None:
                mpb_idx.append(cur)
                fp = int(fp_ids[cur])
                cur = id_to_idx.get(fp) if fp != -1 else None

            # All progenitors via BFS
            all_idx = []
            visited = {int(r_idx)}
            q = deque([int(r_idx)])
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

            s_mpb = np.zeros(N_CAMELS, dtype=np.float64)
            s_all = np.zeros(N_CAMELS, dtype=np.float64)
            m_arr = np.array(mpb_idx, dtype=np.int64)
            a_arr = np.array(all_idx, dtype=np.int64)
            np.add.at(s_mpb, snaps[m_arr], sfr[m_arr])
            np.add.at(s_all, snaps[a_arr], sfr[a_arr])

            sm = summarize_sfh(s_mpb, tg)
            sa = summarize_sfh(s_all, tg)
            if np.isnan(sm["t50"]) or np.isnan(sa["t50"]):
                continue
            w1 = w1_distance(s_all, s_mpb, tg)
            f_ex_sfr = float(1.0 - sm["tot"] / sa["tot"]) if sa["tot"] > 0 else 0.0

            m0 = max(float(mstar[r_idx]), 1e5)
            mg0 = max(float(mgas[r_idx]), 0.0)
            sfr0 = float(sfr[r_idx])
            rows.append(
                {
                    "sim": sim_name,
                    "cv_box": cv_box,
                    "subfind_id": int(subfind_id[r_idx]),
                    "fof_id": f"{cv_box}_{int(fof_id[r_idx])}",
                    "log_mstar": float(np.log10(m0)),
                    "log_ssfr": float(np.log10(np.clip(sfr0 / m0, 1e-13, 1e-7))),
                    "f_gas": float(mg0 / max(mg0 + m0, 1.0)),
                    "log_zstar": float(np.log10(np.clip(zstar[r_idx] / Z_SOLAR, 10**-2.5, 10.0))),
                    "log_re_kpc": float(np.log10(max(float(re_kpc[r_idx]), 0.05))),
                    "f_ex_sfr": f_ex_sfr,
                    "t50_mpb": sm["t50"],
                    "t50_all": sa["t50"],
                    "dt50": sa["t50"] - sm["t50"],
                    "abs_dt50": abs(sa["t50"] - sm["t50"]),
                    "w1_gyr": w1,
                    "is_quenched_both": int(sm["is_q"] == 1 and sa["is_q"] == 1),
                    "dtq": sa["tq"] - sm["tq"],
                    "abs_dtq": abs(sa["tq"] - sm["tq"]) if np.isfinite(sa["tq"]) and np.isfinite(sm["tq"]) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    tg = build_camels_time_grid()
    df_simba = extract_camels_sim("CAMELS-SIMBA", WORKSPACE / "MergerTreeInfoLimit/data/raw/camels_simba", tg)
    df_astrid = extract_camels_sim("CAMELS-Astrid", WORKSPACE / "MergerTreeInfoLimit/data/raw/camels_astrid", tg)
    df_camels = pd.concat([df_simba, df_astrid], ignore_index=True)
    df_camels.to_parquet(DERIVED / "camels_sfh_summary.parquet", index=False)

    # Compare mass-binned statistics across TNG100-1, TNG300-1, CAMELS-SIMBA, CAMELS-Astrid
    tng100 = pd.read_parquet(DERIVED / "tng100_sfh_summary.parquet").dropna(subset=["abs_dt50", "w1_gyr"])
    tng300 = pd.read_parquet(DERIVED / "tng300_sfh_summary.parquet").dropna(subset=["abs_dt50", "w1_gyr"])

    comp_rows = []
    for sname, sdf in [("TNG100-1", tng100), ("TNG300-1", tng300), ("CAMELS-SIMBA", df_simba), ("CAMELS-Astrid", df_astrid)]:
        for mlabel, (lo, hi) in [("All (9.5+)", (9.5, 13.0)), ("9.5-10.5", (9.5, 10.5)), ("10.5-11.0", (10.5, 11.0)), ("11.0+", (11.0, 13.0))]:
            s = sdf[(sdf["log_mstar"] >= lo) & (sdf["log_mstar"] < hi)]
            if len(s) == 0:
                continue
            comp_rows.append(
                {
                    "sim": sname,
                    "mass_bin": mlabel,
                    "n_gal": len(s),
                    "f_ex_sfr_med": float(s["f_ex_sfr"].median()),
                    "dt50_med": float(s["dt50"].median()),
                    "abs_dt50_med": float(s["abs_dt50"].median()),
                    "frac_abs_dt50_gt05": float((s["abs_dt50"] > 0.5).mean()),
                    "frac_abs_dt50_gt10": float((s["abs_dt50"] > 1.0).mean()),
                    "w1_med": float(s["w1_gyr"].median()),
                    "frac_w1_gt05": float((s["w1_gyr"] > 0.5).mean()),
                }
            )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "ext3_cross_physics_summary.csv", index=False)

    # Zero-shot transfer of TNG100-1 trained common-feature models onto TNG300-1, SIMBA, Astrid
    tr = tng100[tng100["split"] == "train"].reset_index(drop=True)
    feat_sets = {
        "L1_Basic": ["log_mstar", "log_ssfr"],
        "L2_PhysNoColor": ["log_mstar", "log_ssfr", "log_zstar", "log_re_kpc", "f_gas"],
    }
    zs_rows = []
    for tcol, tname in [("abs_dt50", "abs_dt50_gt05"), ("w1_gyr", "w1_gt05")]:
        y_tr = (tr[tcol] > 0.5).astype(int).to_numpy()
        for lvl, cols in feat_sets.items():
            meds = {c: float(tr[c].median()) for c in cols}
            clf = HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=25, l2_regularization=2.0, random_state=42
            )
            clf.fit(tr[cols].fillna(meds).to_numpy(dtype=np.float64), y_tr)

            for sname, sdf in [
                ("TNG100-1 (test)", tng100[tng100["split"] == "test"]),
                ("TNG300-1", tng300),
                ("CAMELS-SIMBA", df_simba),
                ("CAMELS-Astrid", df_astrid),
            ]:
                y_ev = (sdf[tcol] > 0.5).astype(int).to_numpy()
                p_ev = clf.predict_proba(sdf[cols].fillna(meds).to_numpy(dtype=np.float64))[:, 1]
                zs_rows.append(
                    {
                        "task": tname,
                        "level": lvl,
                        "sim": sname,
                        "n": len(y_ev),
                        "pos_rate": float(y_ev.mean()),
                        "auroc": float(roc_auc_score(y_ev, p_ev)) if len(np.unique(y_ev)) == 2 else np.nan,
                        "brier": float(brier_score_loss(y_ev, p_ev)),
                    }
                )
    zs_df = pd.DataFrame(zs_rows)
    zs_df.to_csv(OUT_DIR / "ext3_cross_physics_zeroshot.csv", index=False)

    print("\n=== Extension 2-1: Cross-Physics Summary ===")
    print(comp_df.to_string(index=False))
    print("\n=== Extension 2-1: Zero-Shot Transfer Across 4 Simulations ===")
    print(zs_df.to_string(index=False))


if __name__ == "__main__":
    main()
