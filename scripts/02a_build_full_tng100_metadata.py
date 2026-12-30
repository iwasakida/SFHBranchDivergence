#!/usr/bin/env python3
"""Build full TNG100-1 z=0 metadata (all 12,200 galaxies with log M* >= 9.5),
merging stellar kinematics/3D shape from stellar_circs.hdf5 and inheriting the
exact triple-leak-free spatial_block -> split assignment from MergerTreeInfoLimit."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
POOL_PATH = WORKSPACE / "MergerTreeInfoLimit/data/derived/observables_pool.parquet"
META_PATH = WORKSPACE / "MergerTreeInfoLimit/data/derived/tree_metadata.parquet"
CIRCS_PATH = WORKSPACE / "MergerTreeInfoLimit/data/raw/stellar_circs.hdf5"
OUT_PATH = ROOT / "data/derived/tng100_full_metadata.parquet"


def main() -> None:
    pool = pd.read_parquet(POOL_PATH)
    meta = pd.read_parquet(META_PATH)
    p99 = pool[pool["snap"] == 99].sort_values("subfind_id").reset_index(drop=True)

    # Inherit exact spatial_block -> split mapping (0 FoF overlap guaranteed)
    sb_map = meta.groupby("spatial_block")["split"].first().to_dict()
    p99["split"] = p99["spatial_block"].map(sb_map)
    assert p99["split"].notna().all(), "Unmapped spatial_block found!"

    # Verify zero FoF leak across splits
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        fa = set(p99[p99["split"] == a]["fof_id"])
        fb = set(p99[p99["split"] == b]["fof_id"])
        assert len(fa & fb) == 0, f"FoF overlap between {a} and {b}!"

    # Merge stellar kinematics and 3D shape (identical formula to MergerTreeInfoLimit/06_fetch_kinematics.py)
    with h5py.File(CIRCS_PATH, "r") as f:
        g = f["Snapshot_99"]
        sub_ids = g["SubfindID"][:]
        c07 = g["CircAbove07Frac"][:].astype(np.float32)
        c0_2 = g["CircTwiceBelow0Frac"][:].astype(np.float32)
        c07_m = g["CircAbove07MinusBelowNeg07Frac"][:].astype(np.float32)
        j_raw = g["SpecificAngMom"][:].astype(np.float64)
        j_mag = np.linalg.norm(j_raw, axis=1) if j_raw.ndim == 2 else np.abs(j_raw)
        log_j = np.log10(np.maximum(j_mag, 1.0)).astype(np.float32)
        eig = np.sort(np.maximum(g["ReducedMassTensorEigenVals"][:].astype(np.float64), 1e-12), axis=1)
        c_over_a = np.clip(eig[:, 0] / eig[:, 2], 0.05, 1.0).astype(np.float32)

    id_to_pos = {int(sid): idx for idx, sid in enumerate(sub_ids)}
    n = len(p99)
    kin = {
        "circ_above07": np.full(n, np.nan, dtype=np.float32),
        "circ_twice_below0": np.full(n, np.nan, dtype=np.float32),
        "circ_above07_minus_below": np.full(n, np.nan, dtype=np.float32),
        "log_spec_ang_mom": np.full(n, np.nan, dtype=np.float32),
        "shape_c_over_a": np.full(n, np.nan, dtype=np.float32),
        "kin_valid": np.zeros(n, dtype=np.int8),
    }
    for i, sid in enumerate(p99["subfind_id"].to_numpy(dtype=np.int64)):
        pos = id_to_pos.get(int(sid))
        if pos is not None:
            kin["circ_above07"][i] = c07[pos]
            kin["circ_twice_below0"][i] = c0_2[pos]
            kin["circ_above07_minus_below"][i] = c07_m[pos]
            kin["log_spec_ang_mom"][i] = log_j[pos]
            kin["shape_c_over_a"][i] = c_over_a[pos]
            kin["kin_valid"][i] = 1

    for k, v in kin.items():
        p99[k] = v

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    p99.to_parquet(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH}: {len(p99)} galaxies, {p99['fof_id'].nunique()} FoF groups")
    print("Splits:", p99["split"].value_counts().to_dict())
    print("Kinematics valid:", int(p99["kin_valid"].sum()), "/", len(p99))


if __name__ == "__main__":
    main()
