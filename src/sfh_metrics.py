"""Core SFH extraction and divergence metrics for SFHBranchDivergence."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

LITTLE_H = 0.6774
N_SNAPS = 100


def load_snapshot_table(path: Path | str) -> dict[str, np.ndarray]:
    """Load TNG snapshot cosmic age / lookback time table and compute bin edges."""
    df = pd.read_csv(path).sort_values("snap").reset_index(drop=True)
    assert len(df) == N_SNAPS, f"Expected {N_SNAPS} snapshots, got {len(df)}"
    ages = df["age_gyr"].to_numpy(dtype=np.float64)
    scale_factors = df["scale_factor"].to_numpy(dtype=np.float64)
    t0 = float(ages[-1])
    lookback = t0 - ages  # 0 at snap 99

    # Partition [0, t0] using midpoints between adjacent snapshots
    edges = np.empty(N_SNAPS + 1, dtype=np.float64)
    edges[0] = 0.0
    edges[1:N_SNAPS] = 0.5 * (ages[:-1] + ages[1:])
    edges[N_SNAPS] = t0
    dt_gyr = np.diff(edges)

    return {
        "snaps": df["snap"].to_numpy(dtype=np.int32),
        "ages": ages,
        "lookback": lookback,
        "scale_factors": scale_factors,
        "edges": edges,
        "dt_gyr": dt_gyr,
        "t0": t0,
    }


def extract_tree_sfh(
    f: h5py.File,
    snap_table: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Extract MPB SFH, All-Branch SFH, and merger statistics from a full SubLink HDF5 file.

    Strictly traverses only true progenitors of the root node (index 0) via
    FirstProgenitorID / NextProgenitorID to guarantee no unrelated subtrees leak in.
    """
    sub_ids = f["SubhaloID"][:]
    fp_ids = f["FirstProgenitorID"][:]
    np_ids = f["NextProgenitorID"][:]
    snaps = f["SnapNum"][:]
    sfr = np.maximum(f["SubhaloSFR"][:].astype(np.float64), 0.0)
    mstar = np.maximum(f["SubhaloMassType"][:, 4].astype(np.float64) * 1e10 / LITTLE_H, 0.0)
    mgas = np.maximum(f["SubhaloMassType"][:, 0].astype(np.float64) * 1e10 / LITTLE_H, 0.0)

    id_to_idx = {int(sid): i for i, sid in enumerate(sub_ids)}

    # 1. Walk Main Progenitor Branch (MPB) from root index 0
    mpb_indices: list[int] = []
    mpb_set: set[int] = set()
    cur: int | None = 0
    while cur is not None:
        mpb_indices.append(cur)
        mpb_set.add(cur)
        fp = int(fp_ids[cur])
        cur = id_to_idx.get(fp) if fp != -1 else None

    # 2. Traverse ALL progenitors of root index 0 via BFS over First/Next Progenitor links
    all_indices: list[int] = []
    visited: set[int] = set()
    q: deque[int] = deque([0])
    visited.add(0)
    while q:
        u = q.popleft()
        all_indices.append(u)
        fp = int(fp_ids[u])
        if fp != -1 and fp in id_to_idx:
            v = id_to_idx[fp]
            while v is not None:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
                np_id = int(np_ids[v])
                v = id_to_idx.get(np_id) if np_id != -1 else None

    mpb_arr = np.array(mpb_indices, dtype=np.int64)
    all_arr = np.array(all_indices, dtype=np.int64)

    sfr_mpb = np.zeros(N_SNAPS, dtype=np.float64)
    mstar_mpb = np.zeros(N_SNAPS, dtype=np.float64)
    sfr_all = np.zeros(N_SNAPS, dtype=np.float64)
    mstar_all = np.zeros(N_SNAPS, dtype=np.float64)
    n_prog_per_snap = np.zeros(N_SNAPS, dtype=np.int32)

    s_mpb = snaps[mpb_arr]
    valid_m = (s_mpb >= 0) & (s_mpb < N_SNAPS)
    np.add.at(sfr_mpb, s_mpb[valid_m], sfr[mpb_arr[valid_m]])
    np.add.at(mstar_mpb, s_mpb[valid_m], mstar[mpb_arr[valid_m]])

    s_all = snaps[all_arr]
    valid_a = (s_all >= 0) & (s_all < N_SNAPS)
    np.add.at(sfr_all, s_all[valid_a], sfr[all_arr[valid_a]])
    np.add.at(mstar_all, s_all[valid_a], mstar[all_arr[valid_a]])
    np.add.at(n_prog_per_snap, s_all[valid_a], 1)

    # 3. Direct merger summary along MPB (Rodriguez-Gomez+2015 t_max convention)
    ages = snap_table["ages"]
    t0 = float(snap_table["t0"])
    n_major = 0
    n_minor = 0
    max_mu = 0.0
    t_last_major = np.nan
    t_last_minor = np.nan
    sum_sec_mpeak = 0.0

    for idx in mpb_indices:
        fp = int(fp_ids[idx])
        if fp == -1 or fp not in id_to_idx:
            continue
        fp_idx = id_to_idx[fp]
        t_merge_lb = t0 - float(ages[int(snaps[idx])])
        np_id = int(np_ids[fp_idx])
        while np_id != -1 and np_id in id_to_idx:
            sec_idx = id_to_idx[np_id]
            # Walk secondary MPB to find peak stellar mass
            best_m = mstar[sec_idx]
            best_snap = int(snaps[sec_idx])
            sc = sec_idx
            while True:
                if mstar[sc] > best_m:
                    best_m = mstar[sc]
                    best_snap = int(snaps[sc])
                sfp = int(fp_ids[sc])
                if sfp == -1 or sfp not in id_to_idx:
                    break
                sc = id_to_idx[sfp]

            if best_m > 0.0:
                # Primary mass at best_snap (fallback to fp_idx)
                m_prim = mstar_mpb[best_snap] if mstar_mpb[best_snap] > 0 else mstar[fp_idx]
                if m_prim > 0.0:
                    mu = min(best_m / m_prim, 1.0)
                    sum_sec_mpeak += best_m
                    if mu > max_mu:
                        max_mu = float(mu)
                    if mu >= 0.25:
                        n_major += 1
                        if np.isnan(t_last_major) or t_merge_lb < t_last_major:
                            t_last_major = t_merge_lb
                    elif mu >= 0.10:
                        n_minor += 1
                        if np.isnan(t_last_minor) or t_merge_lb < t_last_minor:
                            t_last_minor = t_merge_lb

            next_np = int(np_ids[sec_idx])
            np_id = next_np

    dt_yr = snap_table["dt_gyr"] * 1e9
    int_mpb = float(np.sum(sfr_mpb * dt_yr))
    int_all = float(np.sum(sfr_all * dt_yr))
    f_ex_sfr = float(1.0 - int_mpb / int_all) if int_all > 0 else 0.0
    m0 = float(mstar[0])
    f_ex_mpeak = float(sum_sec_mpeak / m0) if m0 > 0 else 0.0

    return {
        "sfr_mpb": sfr_mpb,
        "sfr_all": sfr_all,
        "mstar_mpb": mstar_mpb,
        "mstar_all": mstar_all,
        "n_prog_per_snap": n_prog_per_snap,
        "n_nodes_total": len(all_indices),
        "n_nodes_mpb": len(mpb_indices),
        "mstar_z0": m0,
        "f_ex_sfr": f_ex_sfr,
        "f_ex_mpeak": f_ex_mpeak,
        "n_major": n_major,
        "n_minor": n_minor,
        "max_mu": max_mu,
        "t_last_major_gyr": t_last_major,
        "t_last_minor_gyr": t_last_minor,
    }


def extract_particle_sfh(
    stars_h5_path: Path | str,
    snap_table: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Build archaeological SFH directly from PartType4 stellar particle formation times."""
    with h5py.File(stars_h5_path, "r") as f:
        pt4 = f["PartType4"]
        a_form = pt4["GFM_StellarFormationTime"][:].astype(np.float64)
        masses = pt4["Masses"][:].astype(np.float64) * 1e10 / LITTLE_H  # Msun (current mass)

    # Filter out wind particles (GFM_StellarFormationTime <= 0)
    is_star = a_form > 0.0
    a_star = a_form[is_star]
    m_star = masses[is_star]

    # Interpolate scale factor -> cosmic age (Gyr) using snapshot table
    # Prepend (a=0, age=0) for exact low-a interpolation
    sf_grid = np.concatenate([[0.0], snap_table["scale_factors"]])
    age_grid = np.concatenate([[0.0], snap_table["ages"]])
    t_form = np.interp(a_star, sf_grid, age_grid)

    # Histogram stellar mass into snapshot age bins
    edges = snap_table["edges"]
    dt_yr = snap_table["dt_gyr"] * 1e9
    mass_per_bin, _ = np.histogram(t_form, bins=edges, weights=m_star)
    sfr_part = mass_per_bin / dt_yr

    return {
        "sfr_part": sfr_part,
        "mass_per_bin": mass_per_bin,
        "n_stars": int(is_star.sum()),
        "total_mass_msun": float(m_star.sum()),
    }


def compute_sfh_summary(
    sfr: np.ndarray,
    snap_table: dict[str, np.ndarray],
    ssfr_quench_thresh: float = -11.0,
    rejuv_high_thresh: float = -10.5,
    min_quench_dur_gyr: float = 0.5,
    min_rejuv_dur_gyr: float = 0.3,
) -> dict[str, float]:
    """Compute t50, t90, mass-weighted age, quenching time, and rejuvenation flag from an SFH."""
    sfr = np.maximum(np.asarray(sfr, dtype=np.float64), 0.0)
    dt_gyr = snap_table["dt_gyr"]
    dt_yr = dt_gyr * 1e9
    edges = snap_table["edges"]
    ages = snap_table["ages"]
    t0 = float(snap_table["t0"])

    dm = sfr * dt_yr  # Msun formed in each bin
    total_m = float(np.sum(dm))
    if total_m <= 0.0:
        return {
            "t50_gyr": np.nan,
            "t90_gyr": np.nan,
            "t_mw_age_gyr": np.nan,
            "log_ssfr_z0": -13.0,
            "is_quenched_z0": 1.0,
            "tq_gyr": np.nan,
            "rejuv_flag": 0.0,
            "total_formed_msun": 0.0,
        }

    # Cumulative mass fraction at bin right edges: C(edges[0])=0, C(edges[s+1])=sum_{j<=s} dm[j]/total_m
    cum_m = np.cumsum(dm)
    cum_frac = np.concatenate([[0.0], cum_m / total_m])

    # Interpolate cosmic time when cumulative fraction hits 0.50 and 0.90
    t_cosmic_50 = float(np.interp(0.50, cum_frac, edges))
    t_cosmic_90 = float(np.interp(0.90, cum_frac, edges))
    t50_lb = t0 - t_cosmic_50
    t90_lb = t0 - t_cosmic_90

    # Mass-weighted age (lookback time of formation)
    bin_mid = 0.5 * (edges[:-1] + edges[1:])
    t_mw_age = float(np.sum(dm * (t0 - bin_mid)) / total_m)

    # sSFR(s) = SFR(s) / M_formed_cum(s), smoothed over 3-snap window (~0.4 Gyr) or raw
    ssfr = np.where(cum_m > 0.0, sfr / np.maximum(cum_m, 1.0), 0.0)
    log_ssfr = np.log10(np.clip(ssfr, 1e-13, 1e-7))
    log_ssfr_z0 = float(log_ssfr[-1])
    is_quenched_z0 = float(log_ssfr_z0 < ssfr_quench_thresh)

    # Quenching time tq (lookback time when galaxy last dropped below ssfr_quench_thresh)
    tq_gyr = np.nan
    if log_ssfr_z0 < ssfr_quench_thresh:
        above = np.where(log_ssfr >= ssfr_quench_thresh)[0]
        if len(above) > 0:
            last_sf = int(above[-1])
            if last_sf < N_SNAPS - 1:
                y0, y1 = log_ssfr[last_sf], log_ssfr[last_sf + 1]
                t_a, t_b = ages[last_sf], ages[last_sf + 1]
                frac = (ssfr_quench_thresh - y0) / (y1 - y0) if y1 != y0 else 0.5
                t_q_cosmic = t_a + np.clip(frac, 0.0, 1.0) * (t_b - t_a)
                tq_gyr = float(t0 - t_q_cosmic)
            else:
                tq_gyr = 0.0
        else:
            tq_gyr = float(t0 - ages[0])

    # Rejuvenation detection:
    # After cumulative mass reaches >= 10% of final (avoid noisy early universe),
    # galaxy stays quenched (< ssfr_quench_thresh) for >= min_quench_dur_gyr,
    # and subsequently rises >= rejuv_high_thresh for >= min_rejuv_dur_gyr.
    rejuv_flag = 0.0
    start_idx = int(np.searchsorted(cum_m / total_m, 0.10))
    quenched_dur = 0.0
    was_quenched = False
    rejuv_dur = 0.0
    for s in range(start_idx, N_SNAPS):
        if not was_quenched:
            if log_ssfr[s] < ssfr_quench_thresh:
                quenched_dur += dt_gyr[s]
                if quenched_dur >= min_quench_dur_gyr:
                    was_quenched = True
            else:
                quenched_dur = 0.0
        else:
            if log_ssfr[s] >= rejuv_high_thresh:
                rejuv_dur += dt_gyr[s]
                if rejuv_dur >= min_rejuv_dur_gyr:
                    rejuv_flag = 1.0
                    break
            else:
                rejuv_dur = 0.0

    return {
        "t50_gyr": t50_lb,
        "t90_gyr": t90_lb,
        "t_mw_age_gyr": t_mw_age,
        "log_ssfr_z0": log_ssfr_z0,
        "is_quenched_z0": is_quenched_z0,
        "tq_gyr": tq_gyr,
        "rejuv_flag": rejuv_flag,
        "total_formed_msun": total_m,
    }


def compute_sfh_distances(
    sfr_a: np.ndarray,
    sfr_b: np.ndarray,
    snap_table: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute 1-Wasserstein distance W1 (Gyr) and Total Variation Distance (TVD) between two SFHs."""
    dt_gyr = snap_table["dt_gyr"]
    dt_yr = dt_gyr * 1e9
    wa = np.maximum(np.asarray(sfr_a, dtype=np.float64), 0.0) * dt_yr
    wb = np.maximum(np.asarray(sfr_b, dtype=np.float64), 0.0) * dt_yr
    sa = float(wa.sum())
    sb = float(wb.sum())
    if sa <= 0.0 or sb <= 0.0:
        return {"w1_gyr": np.nan, "tvd": np.nan}

    pa = wa / sa
    pb = wb / sb
    ca = np.cumsum(pa)
    cb = np.cumsum(pb)

    # Exact integral of |C_a(t) - C_b(t)| dt on piecewise-linear CDFs (trapezoidal on bin edges)
    ca_e = np.concatenate([[0.0], ca])
    cb_e = np.concatenate([[0.0], cb])
    diff_e = np.abs(ca_e - cb_e)
    w1_gyr = float(np.sum(0.5 * (diff_e[:-1] + diff_e[1:]) * dt_gyr))
    tvd = float(0.5 * np.sum(np.abs(pa - pb)))
    return {"w1_gyr": w1_gyr, "tvd": tvd}
