#!/usr/bin/env python3
"""Extension 1-2: Aperture effect (central fiber vs. whole galaxy) using 3D stellar particles
from the 422 local GalaxyUnmixing galaxies (TNG100-1 snap99).

Measures 2D projected circular apertures (0.5 Re, 1.0 Re, 2.0 Re, All stars) averaged over
3 orthogonal projections (xy, xz, yz) and compares each aperture's archaeological SFH against
both the MPB SFH and the full-galaxy particle SFH.
"""

from __future__ import annotations

import glob
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from sfh_metrics import (
    LITTLE_H,
    compute_sfh_distances,
    compute_sfh_summary,
    extract_tree_sfh,
    load_snapshot_table,
)

SNAP_CSV = WORKSPACE / "MergerTreeInfoLimit/data/derived/snapshots.csv"
UNMIX_DATA = WORKSPACE / "GalaxyUnmixing/data"
OUT_DIR = ROOT / "results"
BOX_CKPC_H = 75000.0


def periodic_delta(coords: np.ndarray, center: np.ndarray, box: float) -> np.ndarray:
    d = coords - center
    d -= box * np.round(d / box)
    return d


def main() -> None:
    snap_table = load_snapshot_table(SNAP_CSV)
    sf_grid = np.concatenate([[0.0], snap_table["scale_factors"]])
    age_grid = np.concatenate([[0.0], snap_table["ages"]])
    edges = snap_table["edges"]
    dt_yr = snap_table["dt_gyr"] * 1e9

    def extract_id(p: str) -> int | None:
        m = re.search(r"(\d+)_(?:tree|stars)\.h5$", os.path.basename(p))
        return int(m.group(1)) if m else None

    tree_map, star_map = {}, {}
    for p in sorted(glob.glob(f"{UNMIX_DATA}/**/*_tree.h5", recursive=True)):
        sid = extract_id(p)
        if sid is not None and sid not in tree_map:
            tree_map[sid] = p
    for p in sorted(glob.glob(f"{UNMIX_DATA}/**/*_stars.h5", recursive=True)):
        sid = extract_id(p)
        if sid is not None and sid not in star_map:
            star_map[sid] = p

    common_ids = sorted(set(tree_map) & set(star_map))
    print(f"Running aperture analysis on {len(common_ids)} galaxies...")

    apertures = [("0.5Re", 0.5), ("1.0Re", 1.0), ("2.0Re", 2.0), ("All", np.inf)]
    rows = []

    for i, sid in enumerate(common_ids):
        with h5py.File(tree_map[sid], "r") as ft:
            tr = extract_tree_sfh(ft, snap_table)
        s_mpb = tr["sfr_mpb"]
        sum_mpb = compute_sfh_summary(s_mpb, snap_table)

        with h5py.File(star_map[sid], "r") as fs:
            pt4 = fs["PartType4"]
            a_form = pt4["GFM_StellarFormationTime"][:].astype(np.float64)
            is_star = a_form > 0.0
            a_star = a_form[is_star]
            m_star = pt4["Masses"][is_star].astype(np.float64) * 1e10 / LITTLE_H
            coords = pt4["Coordinates"][is_star].astype(np.float64)  # ckpc/h

        # Center on dense stellar core (shrinking-sphere / median of inner stars)
        # First shift near particle 0 to avoid periodic wrap
        c0 = coords[0]
        rel0 = periodic_delta(coords, c0, BOX_CKPC_H)
        med = np.median(rel0, axis=0)
        rel = rel0 - med
        r3d = np.linalg.norm(rel, axis=1)
        # Refine center using inner 10% stars
        inner = r3d <= np.quantile(r3d, 0.10)
        if inner.sum() >= 20:
            center_shift = np.average(rel[inner], axis=0, weights=m_star[inner])
            rel = rel - center_shift
            r3d = np.linalg.norm(rel, axis=1)

        # 3D stellar half-mass radius from particles (ckpc/h)
        order = np.argsort(r3d)
        cum_m = np.cumsum(m_star[order])
        re_3d = float(r3d[order[np.searchsorted(cum_m, 0.5 * cum_m[-1])]])
        re_3d = max(re_3d, 1e-3)

        t_form = np.interp(a_star, sf_grid, age_grid)

        # Full-galaxy particle SFH
        m_full, _ = np.histogram(t_form, bins=edges, weights=m_star)
        sfr_full = m_full / dt_yr
        sum_full = compute_sfh_summary(sfr_full, snap_table)

        rec = {
            "subfind_id": sid,
            "f_ex_sfr": tr["f_ex_sfr"],
            "re_kpc": re_3d / LITTLE_H,
            "t50_mpb": sum_mpb["t50_gyr"],
            "t50_full_part": sum_full["t50_gyr"],
        }

        # Average aperture metrics across 3 orthogonal 2D projections (xy, xz, yz)
        proj_radii = [
            np.hypot(rel[:, 0], rel[:, 1]),
            np.hypot(rel[:, 0], rel[:, 2]),
            np.hypot(rel[:, 1], rel[:, 2]),
        ]

        for ap_name, mult in apertures:
            if np.isinf(mult):
                d_mpb = compute_sfh_distances(sfr_full, s_mpb, snap_table)
                rec[f"dt50_vs_mpb_{ap_name}"] = sum_full["t50_gyr"] - sum_mpb["t50_gyr"]
                rec[f"abs_dt50_vs_mpb_{ap_name}"] = abs(sum_full["t50_gyr"] - sum_mpb["t50_gyr"])
                rec[f"w1_vs_mpb_{ap_name}"] = d_mpb["w1_gyr"]
                rec[f"dt50_vs_full_{ap_name}"] = 0.0
                rec[f"mass_frac_{ap_name}"] = 1.0
            else:
                dt50_m_l, abs_dt50_m_l, w1_m_l, dt50_f_l, mfrac_l = [], [], [], [], []
                r_cut = mult * re_3d
                for rp in proj_radii:
                    mask = rp <= r_cut
                    if mask.sum() < 20:
                        continue
                    mb, _ = np.histogram(t_form[mask], bins=edges, weights=m_star[mask])
                    sfr_ap = mb / dt_yr
                    s_ap = compute_sfh_summary(sfr_ap, snap_table)
                    d_m = compute_sfh_distances(sfr_ap, s_mpb, snap_table)
                    dt50_m_l.append(s_ap["t50_gyr"] - sum_mpb["t50_gyr"])
                    abs_dt50_m_l.append(abs(s_ap["t50_gyr"] - sum_mpb["t50_gyr"]))
                    w1_m_l.append(d_m["w1_gyr"])
                    dt50_f_l.append(s_ap["t50_gyr"] - sum_full["t50_gyr"])
                    mfrac_l.append(float(m_star[mask].sum() / m_star.sum()))
                rec[f"dt50_vs_mpb_{ap_name}"] = float(np.mean(dt50_m_l))
                rec[f"abs_dt50_vs_mpb_{ap_name}"] = float(np.mean(abs_dt50_m_l))
                rec[f"w1_vs_mpb_{ap_name}"] = float(np.mean(w1_m_l))
                rec[f"dt50_vs_full_{ap_name}"] = float(np.mean(dt50_f_l))
                rec[f"mass_frac_{ap_name}"] = float(np.mean(mfrac_l))

        rows.append(rec)
        if (i + 1) % 100 == 0 or (i + 1) == len(common_ids):
            print(f"  processed {i + 1}/{len(common_ids)}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ext2_aperture_particles.csv", index=False)

    # Summary table
    sum_rows = []
    for ap_name, _ in apertures:
        sum_rows.append(
            {
                "aperture": ap_name,
                "mass_frac_med": float(df[f"mass_frac_{ap_name}"].median()),
                "dt50_vs_mpb_med": float(df[f"dt50_vs_mpb_{ap_name}"].median()),
                "abs_dt50_vs_mpb_med": float(df[f"abs_dt50_vs_mpb_{ap_name}"].median()),
                "frac_abs_dt50_gt05": float((df[f"abs_dt50_vs_mpb_{ap_name}"] > 0.5).mean()),
                "w1_vs_mpb_med": float(df[f"w1_vs_mpb_{ap_name}"].median()),
                "dt50_vs_full_med": float(df[f"dt50_vs_full_{ap_name}"].median()),
            }
        )
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(OUT_DIR / "ext2_aperture_summary.csv", index=False)
    print("\n=== Extension 1-2: Aperture Effect (N = %d, 3-projection mean) ===" % len(df))
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
