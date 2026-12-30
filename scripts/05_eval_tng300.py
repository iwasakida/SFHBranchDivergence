#!/usr/bin/env python3
"""Step 6 (Q4): Zero-shot cross-simulation transfer validation on TNG300-1 (z=0, N=160)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data/derived"
OUT_DIR = ROOT / "results"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def main() -> None:
    df = pd.read_parquet(DERIVED / "tng300_sfh_summary.parquet")
    n_raw = len(df)
    df = df.dropna(subset=["abs_dt50", "w1_gyr"]).reset_index(drop=True)
    if len(df) < n_raw:
        print(f"Dropped {n_raw - len(df)} TNG300-1 galaxies with NaN SFH metrics (remaining {len(df)}).")
    models = joblib.load(OUT_DIR / "tng100_transfer_models.joblib")
    print(f"Loaded TNG300-1 summary: {len(df)} galaxies, {df['fof_id'].nunique()} FoF groups.")

    # 1. Mass-binned divergence summary in TNG300-1
    mass_rows = []
    for label, (lo, hi) in [
        ("All (9.5-12.6)", (9.5, 13.0)),
        ("9.5-10.0", (9.5, 10.0)),
        ("10.0-10.5", (10.0, 10.5)),
        ("10.5-11.0", (10.5, 11.0)),
        ("11.0-11.5", (11.0, 11.5)),
        ("11.5+", (11.5, 13.0)),
    ]:
        sub = df[(df["log_mstar"] >= lo) & (df["log_mstar"] < hi)]
        q = sub[(sub["is_quenched_mpb"] == 1) & (sub["is_quenched_all"] == 1)].dropna(subset=["dtq"])
        mass_rows.append(
            {
                "group": label,
                "n_gal": len(sub),
                "f_ex_sfr_med": float(sub["f_ex_sfr"].median()),
                "dt50_med": float(sub["dt50"].median()),
                "abs_dt50_med": float(sub["abs_dt50"].median()),
                "frac_abs_dt50_gt05": float((sub["abs_dt50"] > 0.5).mean()),
                "frac_abs_dt50_gt10": float((sub["abs_dt50"] > 1.0).mean()),
                "w1_med": float(sub["w1_gyr"].median()),
                "n_quenched_both": len(q),
                "frac_abs_dtq_gt05": float((q["abs_dtq"] > 0.5).mean()) if len(q) > 0 else np.nan,
            }
        )
    df_mass = pd.DataFrame(mass_rows)
    df_mass.to_csv(OUT_DIR / "q4_tng300_divergence_by_mass.csv", index=False)

    # 2. Zero-shot transfer of TNG100-1 trained L1/L2 classifiers & quantile regressors
    df["high_dt50_05"] = (df["abs_dt50"] > 0.5).astype(int)
    df["high_dt50_10"] = (df["abs_dt50"] > 1.0).astype(int)
    df["high_w1_05"] = (df["w1_gyr"] > 0.5).astype(int)

    clf_rows = []
    for tcol, tname in [
        ("high_dt50_05", "abs_dt50_gt05"),
        ("high_dt50_10", "abs_dt50_gt10"),
        ("high_w1_05", "w1_gt05"),
    ]:
        y = df[tcol].to_numpy(dtype=np.int32)
        for level in ("L1_Basic", "L2_PopStruct"):
            bundle = models[f"clf_{tname}_{level}"]
            X = df[bundle["cols"]].fillna(bundle["medians"]).to_numpy(dtype=np.float64)
            p = bundle["model"].predict_proba(X)[:, 1]
            clf_rows.append(
                {
                    "task": tname,
                    "level": level,
                    "n_tng300": len(y),
                    "pos_rate": float(y.mean()),
                    "auroc": float(roc_auc_score(y, p)),
                    "prauc": float(average_precision_score(y, p)),
                    "brier": float(brier_score_loss(y, p)),
                    "ece": compute_ece(y, p),
                }
            )
    df_clf = pd.DataFrame(clf_rows)
    df_clf.to_csv(OUT_DIR / "q4_tng300_zero_shot_clf.csv", index=False)

    qreg_rows = []
    for tcol, tname in [("abs_dt50", "abs_dt50"), ("w1_gyr", "w1_gyr")]:
        y = df[tcol].to_numpy(dtype=np.float64)
        for level in ("L1_Basic", "L2_PopStruct"):
            bundle = models[f"qreg_{tname}_{level}"]
            X = df[bundle["cols"]].fillna(bundle["medians"]).to_numpy(dtype=np.float64)
            q10 = np.maximum(bundle["models"][0.10].predict(X) - bundle["cqr_pad"], 0.0)
            q50 = np.maximum(bundle["models"][0.50].predict(X), 0.0)
            q90 = np.maximum(bundle["models"][0.90].predict(X) + bundle["cqr_pad"], q10)
            qreg_rows.append(
                {
                    "task": tname,
                    "level": level,
                    "n_tng300": len(y),
                    "mae_median": float(np.mean(np.abs(y - q50))),
                    "cov80": float(np.mean((y >= q10) & (y <= q90))),
                    "width80_gyr": float(np.mean(q90 - q10)),
                    "spearman": float(pd.Series(y).corr(pd.Series(q50), method="spearman")),
                }
            )
    df_qreg = pd.DataFrame(qreg_rows)
    df_qreg.to_csv(OUT_DIR / "q4_tng300_zero_shot_qreg.csv", index=False)

    print("\n=== Q4 TNG300-1 Divergence by Mass ===")
    print(df_mass.to_string(index=False))
    print("\n=== Q4 TNG300-1 Zero-Shot Classification ===")
    print(df_clf.to_string(index=False))
    print("\n=== Q4 TNG300-1 Zero-Shot Quantile Regression ===")
    print(df_qreg.to_string(index=False))


if __name__ == "__main__":
    main()
