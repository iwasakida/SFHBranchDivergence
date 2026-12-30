#!/usr/bin/env python3
"""Step 4 (Q2): Quantify systematic divergence between All-Branch (archaeological) SFH
and Main Progenitor Branch (MPB) SFH on the unbiased TNG100-1 z=0 representative sample."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data/derived"
OUT_DIR = ROOT / "results"


def fof_bootstrap_ci(
    df: pd.DataFrame,
    stat_fn,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and 95% CI via FoF-group block bootstrap."""
    pt = float(stat_fn(df))
    if len(df) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("fof_id", sort=False)]
    n_g = len(groups)
    # Pre-extract numpy arrays only when needed? Here n_g <= 2167, fast enough with index sampling
    g_indices = [g.index.to_numpy() for g in groups]
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_indices[k] for k in pick])
        vals[b] = float(stat_fn(df.loc[idx]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def summarize_group(sub: pd.DataFrame, label: str) -> dict:
    n = len(sub)
    n_fof = int(sub["fof_id"].nunique()) if n > 0 else 0
    q = sub[(sub["is_quenched_mpb"] == 1) & (sub["is_quenched_all"] == 1)].dropna(subset=["dtq"])

    rec = {
        "group": label,
        "n_gal": n,
        "n_fof": n_fof,
        "f_ex_sfr_med": float(sub["f_ex_sfr"].median()),
        "f_ex_sfr_q25": float(sub["f_ex_sfr"].quantile(0.25)),
        "f_ex_sfr_q75": float(sub["f_ex_sfr"].quantile(0.75)),
        "dt50_med": float(sub["dt50"].median()),
        "dt50_q25": float(sub["dt50"].quantile(0.25)),
        "dt50_q75": float(sub["dt50"].quantile(0.75)),
        "abs_dt50_med": float(sub["abs_dt50"].median()),
        "abs_dt50_q90": float(sub["abs_dt50"].quantile(0.90)),
        "frac_abs_dt50_gt05": float((sub["abs_dt50"] > 0.5).mean()),
        "frac_abs_dt50_gt10": float((sub["abs_dt50"] > 1.0).mean()),
        "frac_dt50_pos05": float((sub["dt50"] > 0.5).mean()),
        "frac_dt50_neg05": float((sub["dt50"] < -0.5).mean()),
        "dt90_med": float(sub["dt90"].median()),
        "dage_med": float(sub["dage"].median()),
        "w1_med": float(sub["w1_gyr"].median()),
        "w1_q25": float(sub["w1_gyr"].quantile(0.25)),
        "w1_q75": float(sub["w1_gyr"].quantile(0.75)),
        "w1_q90": float(sub["w1_gyr"].quantile(0.90)),
        "frac_w1_gt05": float((sub["w1_gyr"] > 0.5).mean()),
        "tvd_med": float(sub["tvd"].median()),
        "n_quenched_both": len(q),
        "dtq_med": float(q["dtq"].median()) if len(q) > 0 else np.nan,
        "dtq_q25": float(q["dtq"].quantile(0.25)) if len(q) > 0 else np.nan,
        "dtq_q75": float(q["dtq"].quantile(0.75)) if len(q) > 0 else np.nan,
        "abs_dtq_med": float(q["abs_dtq"].median()) if len(q) > 0 else np.nan,
        "frac_abs_dtq_gt05": float((q["abs_dtq"] > 0.5).mean()) if len(q) > 0 else np.nan,
        "frac_abs_dtq_gt10": float((q["abs_dtq"] > 1.0).mean()) if len(q) > 0 else np.nan,
    }
    return rec


def rejuvenation_confusion(df: pd.DataFrame, col_mpb: str, col_all: str, label: str) -> dict:
    m = df[col_mpb].astype(int).to_numpy()
    a = df[col_all].astype(int).to_numpy()
    tp = int(((m == 1) & (a == 1)).sum())
    fp = int(((m == 0) & (a == 1)).sum())
    fn = int(((m == 1) & (a == 0)).sum())
    tn = int(((m == 0) & (a == 0)).sum())
    n = len(df)
    fdr = fp / (tp + fp) if (tp + fp) > 0 else np.nan
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    fnr = fn / (tp + fn) if (tp + fn) > 0 else np.nan
    return {
        "threshold": label,
        "n": n,
        "tp": tp,
        "fp_spurious": fp,
        "fn_missed": fn,
        "tn": tn,
        "mpb_rate": (tp + fn) / n,
        "all_rate": (tp + fp) / n,
        "fdr_spurious_share": fdr,
        "fpr": fpr,
        "fnr": fnr,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DERIVED / "tng100_sfh_summary.parquet")
    print(f"Loaded TNG100-1 summary: {len(df)} galaxies, {df['fof_id'].nunique()} FoF groups.")

    # 1. Mass bins
    mass_bins = [
        ("All (9.5-12.6)", (9.5, 13.0)),
        ("9.5-10.0", (9.5, 10.0)),
        ("10.0-10.5", (10.0, 10.5)),
        ("10.5-11.0", (10.5, 11.0)),
        ("11.0-11.5", (11.0, 11.5)),
        ("11.5+", (11.5, 13.0)),
    ]
    rows_mass = []
    for label, (lo, hi) in mass_bins:
        sub = df[(df["log_mstar"] >= lo) & (df["log_mstar"] < hi)]
        rows_mass.append(summarize_group(sub, label))
    df_mass = pd.DataFrame(rows_mass)
    df_mass.to_csv(OUT_DIR / "q2_divergence_by_mass.csv", index=False)

    # 2. Central vs Satellite (overall + mass-matched bins)
    rows_cs = []
    for cen, cname in [(1, "Central"), (0, "Satellite")]:
        rows_cs.append(summarize_group(df[df["is_central"] == cen], f"{cname} (All)"))
        for mlabel, (lo, hi) in [("9.5-10.5", (9.5, 10.5)), ("10.5-11.0", (10.5, 11.0)), ("11.0+", (11.0, 13.0))]:
            sub = df[(df["is_central"] == cen) & (df["log_mstar"] >= lo) & (df["log_mstar"] < hi)]
            if len(sub) >= 10:
                rows_cs.append(summarize_group(sub, f"{cname} ({mlabel})"))
    df_cs = pd.DataFrame(rows_cs)
    df_cs.to_csv(OUT_DIR / "q2_divergence_by_central_sat.csv", index=False)

    # 3. By merger history & f_ex_sfr
    rows_m = []
    rows_m.append(summarize_group(df[df["n_major"] == 0], "Major=0"))
    rows_m.append(summarize_group(df[df["n_major"] == 1], "Major=1"))
    rows_m.append(summarize_group(df[df["n_major"] >= 2], "Major>=2"))
    for flabel, (lo, hi) in [("f_ex<0.1", (0.0, 0.1)), ("0.1-0.3", (0.1, 0.3)), ("0.3-0.5", (0.3, 0.5)), ("0.5+", (0.5, 1.01))]:
        sub = df[(df["f_ex_sfr"] >= lo) & (df["f_ex_sfr"] < hi)]
        rows_m.append(summarize_group(sub, flabel))
    df_m = pd.DataFrame(rows_m)
    df_m.to_csv(OUT_DIR / "q2_divergence_by_merger.csv", index=False)

    # 4. Rejuvenation confusion matrices across 3 threshold settings
    rejuv_rows = [
        rejuvenation_confusion(df, "rejuv_mpb", "rejuv_all", "std (-11.0/-10.5)"),
        rejuvenation_confusion(df, "rejuv_mpb_105", "rejuv_all_105", "high (-10.5/-10.0)"),
        rejuvenation_confusion(df, "rejuv_mpb_115", "rejuv_all_115", "low (-11.5/-11.0)"),
        # Mass-split for standard threshold
        rejuvenation_confusion(df[df["log_mstar"] >= 10.5], "rejuv_mpb", "rejuv_all", "std (logM>=10.5)"),
        rejuvenation_confusion(df[df["log_mstar"] >= 11.0], "rejuv_mpb", "rejuv_all", "std (logM>=11.0)"),
    ]
    df_rejuv = pd.DataFrame(rejuv_rows)
    df_rejuv.to_csv(OUT_DIR / "q2_rejuvenation_confusion.csv", index=False)

    # 5. Quenching time threshold sensitivity
    q_sens = []
    for label, col_dtq in [("-11.0 (std)", "dtq"), ("-10.5", "dtq_105"), ("-11.5", "dtq_115")]:
        v = df[col_dtq].dropna()
        q_sens.append(
            {
                "threshold": label,
                "n_valid": len(v),
                "dtq_med": float(v.median()),
                "dtq_q25": float(v.quantile(0.25)),
                "dtq_q75": float(v.quantile(0.75)),
                "abs_dtq_med": float(v.abs().median()),
                "frac_gt05": float((v.abs() > 0.5).mean()),
                "frac_gt10": float((v.abs() > 1.0).mean()),
            }
        )
    df_qsens = pd.DataFrame(q_sens)
    df_qsens.to_csv(OUT_DIR / "q2_quenching_sensitivity.csv", index=False)

    # 6. FoF-block bootstrap 95% CIs for key headline numbers
    headline = {}
    metrics = {
        "all_frac_abs_dt50_gt05": (df, lambda d: (d["abs_dt50"] > 0.5).mean()),
        "all_frac_abs_dt50_gt10": (df, lambda d: (d["abs_dt50"] > 1.0).mean()),
        "all_w1_med": (df, lambda d: d["w1_gyr"].median()),
        "massive11_frac_abs_dt50_gt05": (df[df["log_mstar"] >= 11.0], lambda d: (d["abs_dt50"] > 0.5).mean()),
        "massive11_frac_abs_dt50_gt10": (df[df["log_mstar"] >= 11.0], lambda d: (d["abs_dt50"] > 1.0).mean()),
        "massive11_dt50_med": (df[df["log_mstar"] >= 11.0], lambda d: d["dt50"].median()),
        "massive11_w1_med": (df[df["log_mstar"] >= 11.0], lambda d: d["w1_gyr"].median()),
        "quenched_frac_abs_dtq_gt05": (
            df[(df["is_quenched_mpb"] == 1) & (df["is_quenched_all"] == 1)].dropna(subset=["dtq"]),
            lambda d: (d["abs_dtq"] > 0.5).mean(),
        ),
        "rejuv_fdr_std": (
            df,
            lambda d: ((d["rejuv_mpb"] == 0) & (d["rejuv_all"] == 1)).sum()
            / max((d["rejuv_all"] == 1).sum(), 1),
        ),
    }
    for k, (sub, fn) in metrics.items():
        pt, lo, hi = fof_bootstrap_ci(sub, fn, n_boot=2000, seed=42)
        headline[k] = {"point": pt, "ci_lo": lo, "ci_hi": hi}

    (OUT_DIR / "q2_headline_cis.json").write_text(json.dumps(headline, indent=2))

    print("\n=== Q2 Divergence by Mass ===")
    print(df_mass[["group", "n_gal", "f_ex_sfr_med", "dt50_med", "abs_dt50_med", "frac_abs_dt50_gt05", "frac_abs_dt50_gt10", "w1_med", "dtq_med", "frac_abs_dtq_gt05"]].to_string(index=False))
    print("\n=== Q2 Rejuvenation Confusion ===")
    print(df_rejuv.to_string(index=False))
    print("\n=== Q2 Headline FoF-Bootstrap 95% CIs ===")
    for k, v in headline.items():
        print(f"  {k:32s}: {v['point']:.4f} [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]")


if __name__ == "__main__":
    main()
