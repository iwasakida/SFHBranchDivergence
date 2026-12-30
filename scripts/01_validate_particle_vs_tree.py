#!/usr/bin/env python3
"""Step 2 (Q1): Validate All-Branch Tree SFH against true Stellar Particle Archaeological SFH
on the 422 local GalaxyUnmixing galaxies (TNG100-1 snap99)."""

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
sys.path.insert(0, str(ROOT / "src"))

from sfh_metrics import (
    compute_sfh_distances,
    compute_sfh_summary,
    extract_particle_sfh,
    extract_tree_sfh,
    load_snapshot_table,
)

WORKSPACE = ROOT.parent
SNAP_CSV = WORKSPACE / "MergerTreeInfoLimit/data/derived/snapshots.csv"
UNMIX_DATA = WORKSPACE / "GalaxyUnmixing/data"
OUT_DIR = ROOT / "results"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap_table = load_snapshot_table(SNAP_CSV)

    def extract_id(p: str) -> int | None:
        m = re.search(r"(\d+)_(?:tree|stars)\.h5$", os.path.basename(p))
        return int(m.group(1)) if m else None

    tree_map: dict[int, str] = {}
    for p in sorted(glob.glob(f"{UNMIX_DATA}/**/*_tree.h5", recursive=True)):
        sid = extract_id(p)
        if sid is not None and sid not in tree_map:
            tree_map[sid] = p

    star_map: dict[int, str] = {}
    for p in sorted(glob.glob(f"{UNMIX_DATA}/**/*_stars.h5", recursive=True)):
        sid = extract_id(p)
        if sid is not None and sid not in star_map:
            star_map[sid] = p

    common_ids = sorted(set(tree_map) & set(star_map))
    print(f"Found {len(common_ids)} galaxies with both full tree.h5 and stars.h5.")

    rows = []
    for i, sid in enumerate(common_ids):
        with h5py.File(tree_map[sid], "r") as f:
            tr = extract_tree_sfh(f, snap_table)
        pt = extract_particle_sfh(star_map[sid], snap_table)

        sum_mpb = compute_sfh_summary(tr["sfr_mpb"], snap_table)
        sum_all = compute_sfh_summary(tr["sfr_all"], snap_table)
        sum_part = compute_sfh_summary(pt["sfr_part"], snap_table)

        dist_all_part = compute_sfh_distances(tr["sfr_all"], pt["sfr_part"], snap_table)
        dist_mpb_part = compute_sfh_distances(tr["sfr_mpb"], pt["sfr_part"], snap_table)
        dist_all_mpb = compute_sfh_distances(tr["sfr_all"], tr["sfr_mpb"], snap_table)

        rows.append(
            {
                "subfind_id": sid,
                "log_mstar_z0": np.log10(max(tr["mstar_z0"], 1.0)),
                "f_ex_sfr": tr["f_ex_sfr"],
                "f_ex_mpeak": tr["f_ex_mpeak"],
                "n_major": tr["n_major"],
                "n_minor": tr["n_minor"],
                "n_stars": pt["n_stars"],
                # t50
                "t50_mpb": sum_mpb["t50_gyr"],
                "t50_all": sum_all["t50_gyr"],
                "t50_part": sum_part["t50_gyr"],
                "dt50_all_minus_part": sum_all["t50_gyr"] - sum_part["t50_gyr"],
                "dt50_mpb_minus_part": sum_mpb["t50_gyr"] - sum_part["t50_gyr"],
                "dt50_all_minus_mpb": sum_all["t50_gyr"] - sum_mpb["t50_gyr"],
                # mass-weighted age
                "age_mpb": sum_mpb["t_mw_age_gyr"],
                "age_all": sum_all["t_mw_age_gyr"],
                "age_part": sum_part["t_mw_age_gyr"],
                "dage_all_minus_part": sum_all["t_mw_age_gyr"] - sum_part["t_mw_age_gyr"],
                "dage_all_minus_mpb": sum_all["t_mw_age_gyr"] - sum_mpb["t_mw_age_gyr"],
                # tq
                "tq_mpb": sum_mpb["tq_gyr"],
                "tq_all": sum_all["tq_gyr"],
                "tq_part": sum_part["tq_gyr"],
                # distances
                "w1_all_part": dist_all_part["w1_gyr"],
                "w1_mpb_part": dist_mpb_part["w1_gyr"],
                "w1_all_mpb": dist_all_mpb["w1_gyr"],
                "tvd_all_part": dist_all_part["tvd"],
                "tvd_mpb_part": dist_mpb_part["tvd"],
                "tvd_all_mpb": dist_all_mpb["tvd"],
            }
        )
        if (i + 1) % 100 == 0 or (i + 1) == len(common_ids):
            print(f"  processed {i + 1}/{len(common_ids)}")

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "q1_particle_vs_tree_validation.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv} ({len(df)} rows)")

    # Print key validation summary
    print("\n=== Q1 Validation Summary (N = %d) ===" % len(df))
    for label, col in [
        ("All-Branch vs Particle (t50 diff, Gyr)", "dt50_all_minus_part"),
        ("MPB vs Particle        (t50 diff, Gyr)", "dt50_mpb_minus_part"),
        ("All-Branch vs MPB      (t50 diff, Gyr)", "dt50_all_minus_mpb"),
        ("All-Branch vs Particle (W1, Gyr)", "w1_all_part"),
        ("MPB vs Particle        (W1, Gyr)", "w1_mpb_part"),
        ("All-Branch vs MPB      (W1, Gyr)", "w1_all_mpb"),
    ]:
        v = df[col].dropna()
        print(
            f"  {label:40s}: median={v.median():+.3f}, IQR=[{v.quantile(0.25):+.3f}, {v.quantile(0.75):+.3f}], "
            f"MAE={v.abs().mean():.3f}"
        )

    # Correlations between (All - MPB) and (Particle - MPB)
    dt_tree = df["t50_all"] - df["t50_mpb"]
    dt_part = df["t50_part"] - df["t50_mpb"]
    r_pearson = float(np.corrcoef(dt_tree, dt_part)[0, 1])
    r_spearman = float(dt_tree.corr(dt_part, method="spearman"))
    print(f"\n  Corr(t50_All - t50_MPB, t50_Part - t50_MPB): Pearson r = {r_pearson:.3f}, Spearman rho = {r_spearman:.3f}")

    w1_r = float(df["w1_all_mpb"].corr(df["w1_mpb_part"], method="spearman"))
    print(f"  Spearman rho(W1(All, MPB), W1(Part, MPB))  : {w1_r:.3f}")

    # Fraction where All-Branch is closer to Particle than MPB is
    closer_w1 = float((df["w1_all_part"] < df["w1_mpb_part"]).mean())
    closer_t50 = float((df["dt50_all_minus_part"].abs() < df["dt50_mpb_minus_part"].abs()).mean())
    print(f"  All-Branch closer to Particle than MPB: W1={closer_w1*100:.1f}%, |dt50|={closer_t50*100:.1f}%")


if __name__ == "__main__":
    main()
