#!/usr/bin/env python3
"""Extension 1-1: Observational noise & random-inclination 2D projection robustness test
on the full TNG100-1 dataset (train=8,087, val=2,331, test=1,760).

Compares:
  (1) Clean (3D noiseless truth)
  (2) Naive (clean-trained model evaluated on noisy + 2D-projected test observables)
  (3) Noise-Aware (retrained & recalibrated with forward-injected observational noise + 2D projection)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data/derived"
OUT_DIR = ROOT / "results"

LEVEL_FEATURES = {
    "L1_Basic": ["log_mstar", "log_ssfr"],
    "L2_PopStruct": [
        "log_mstar", "log_ssfr", "log_zstar", "log_re_kpc",
        "color_ub", "color_gr", "color_ri", "color_iz", "f_gas",
    ],
    "L3_Env": [
        "log_mstar", "log_ssfr", "log_zstar", "log_re_kpc",
        "color_ub", "color_gr", "color_ri", "color_iz", "f_gas",
        "is_central", "log_m200", "r_over_r200", "log_rho5",
    ],
    "L4_Kin": [
        "log_mstar", "log_ssfr", "log_zstar", "log_re_kpc",
        "color_ub", "color_gr", "color_ri", "color_iz", "f_gas",
        "is_central", "log_m200", "r_over_r200", "log_rho5",
        "circ_above07", "circ_twice_below0", "circ_above07_minus_below",
        "log_spec_ang_mom", "shape_c_over_a",
    ],
}

# Realistic DESI/SDSS/MaNGA observational uncertainties
NOISE_SIGMA = {
    "log_mstar": 0.10,
    "log_ssfr": 0.30,
    "log_zstar": 0.15,
    "log_re_kpc": 0.05,
    "color_ub": 0.04,
    "color_gr": 0.03,
    "color_ri": 0.03,
    "color_iz": 0.03,
    "f_gas": 0.10,
    "log_m200": 0.25,
    "r_over_r200": 0.15,
    "log_rho5": 0.20,
    "circ_above07": 0.08,
    "circ_twice_below0": 0.08,
    "circ_above07_minus_below": 0.10,
    "log_spec_ang_mom": 0.12,
}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def inject_obs_noise(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    for col, sig in NOISE_SIGMA.items():
        if col in out.columns:
            vals = out[col].to_numpy(dtype=np.float64) + rng.normal(0.0, sig, size=n)
            if col == "f_gas":
                vals = np.clip(vals, 0.0, 1.0)
            elif col in ("circ_above07", "circ_twice_below0"):
                vals = np.clip(vals, 0.0, 1.0)
            elif col == "r_over_r200":
                vals = np.maximum(vals, 0.0)
            out[col] = vals

    # 3D flattening c/a -> random isotropic viewing angle 2D apparent axis ratio b/a + measurement noise
    if "shape_c_over_a" in out.columns:
        ca = np.clip(out["shape_c_over_a"].to_numpy(dtype=np.float64), 0.05, 1.0)
        cos_i = rng.uniform(0.0, 1.0, size=n)
        sin2_i = 1.0 - cos_i**2
        ba = np.sqrt(cos_i**2 + (ca**2) * sin2_i) + rng.normal(0.0, 0.03, size=n)
        out["shape_c_over_a"] = np.clip(ba, 0.05, 1.0)

    return out


def main() -> None:
    df = pd.read_parquet(DERIVED / "tng100_sfh_summary.parquet")
    df = df.dropna(subset=["abs_dt50", "w1_gyr"]).reset_index(drop=True)
    df["high_dt50_05"] = (df["abs_dt50"] > 0.5).astype(int)
    df["high_w1_05"] = (df["w1_gyr"] > 0.5).astype(int)

    tr_clean = df[df["split"] == "train"].reset_index(drop=True)
    va_clean = df[df["split"] == "val"].reset_index(drop=True)
    te_clean = df[df["split"] == "test"].reset_index(drop=True)

    # Create 5x augmented noisy training/val sets for Noise-Aware retraining
    rng_tr = np.random.default_rng(101)
    tr_noisy_list = [inject_obs_noise(tr_clean, rng_tr) for _ in range(5)]
    tr_noisy = pd.concat(tr_noisy_list, ignore_index=True)
    va_noisy = inject_obs_noise(va_clean, np.random.default_rng(202))

    # 20 Monte Carlo noisy test realizations
    n_mc = 20
    te_noisy_list = [inject_obs_noise(te_clean, np.random.default_rng(1000 + k)) for k in range(n_mc)]

    rows = []
    for tcol, tname in [("high_dt50_05", "abs_dt50_gt05"), ("high_w1_05", "w1_gt05")]:
        y_tr_c = tr_clean[tcol].to_numpy(dtype=np.int32)
        y_tr_n = tr_noisy[tcol].to_numpy(dtype=np.int32)
        y_te = te_clean[tcol].to_numpy(dtype=np.int32)

        for level, cols in LEVEL_FEATURES.items():
            meds_c = {c: float(tr_clean[c].median()) for c in cols}
            X_tr_c = tr_clean[cols].fillna(meds_c).to_numpy(dtype=np.float64)
            X_te_c = te_clean[cols].fillna(meds_c).to_numpy(dtype=np.float64)

            clf_c = HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=25, l2_regularization=2.0, random_state=42
            )
            clf_c.fit(X_tr_c, y_tr_c)
            p_clean = clf_c.predict_proba(X_te_c)[:, 1]

            # Noise-aware model
            meds_n = {c: float(tr_noisy[c].median()) for c in cols}
            X_tr_n = tr_noisy[cols].fillna(meds_n).to_numpy(dtype=np.float64)
            clf_n = HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=3.0, random_state=42
            )
            clf_n.fit(X_tr_n, y_tr_n)

            naive_au, naive_bs, naive_ece = [], [], []
            re_au, re_bs, re_ece = [], [], []
            for te_n in te_noisy_list:
                X_te_n_c = te_n[cols].fillna(meds_c).to_numpy(dtype=np.float64)
                p_naive = clf_c.predict_proba(X_te_n_c)[:, 1]
                naive_au.append(roc_auc_score(y_te, p_naive))
                naive_bs.append(brier_score_loss(y_te, p_naive))
                naive_ece.append(compute_ece(y_te, p_naive))

                X_te_n_n = te_n[cols].fillna(meds_n).to_numpy(dtype=np.float64)
                p_re = clf_n.predict_proba(X_te_n_n)[:, 1]
                re_au.append(roc_auc_score(y_te, p_re))
                re_bs.append(brier_score_loss(y_te, p_re))
                re_ece.append(compute_ece(y_te, p_re))

            rows.append(
                {
                    "task": tname,
                    "level": level,
                    "auroc_clean": float(roc_auc_score(y_te, p_clean)),
                    "brier_clean": float(brier_score_loss(y_te, p_clean)),
                    "ece_clean": compute_ece(y_te, p_clean),
                    "auroc_naive_mean": float(np.mean(naive_au)),
                    "auroc_naive_std": float(np.std(naive_au)),
                    "brier_naive_mean": float(np.mean(naive_bs)),
                    "ece_naive_mean": float(np.mean(naive_ece)),
                    "auroc_retrained_mean": float(np.mean(re_au)),
                    "auroc_retrained_std": float(np.std(re_au)),
                    "brier_retrained_mean": float(np.mean(re_bs)),
                    "ece_retrained_mean": float(np.mean(re_ece)),
                }
            )

    # Also check CQR 80% coverage under noise for W1
    y_tr_c = tr_clean["w1_gyr"].to_numpy(dtype=np.float64)
    y_va_c = va_clean["w1_gyr"].to_numpy(dtype=np.float64)
    y_tr_n = tr_noisy["w1_gyr"].to_numpy(dtype=np.float64)
    y_va_n = va_noisy["w1_gyr"].to_numpy(dtype=np.float64)
    y_te_w1 = te_clean["w1_gyr"].to_numpy(dtype=np.float64)

    q_rows = []
    for level, cols in LEVEL_FEATURES.items():
        meds_n = {c: float(tr_noisy[c].median()) for c in cols}
        X_tr_n = tr_noisy[cols].fillna(meds_n).to_numpy(dtype=np.float64)
        X_va_n = va_noisy[cols].fillna(meds_n).to_numpy(dtype=np.float64)
        regs = {}
        pva = {}
        for q in (0.10, 0.50, 0.90):
            r = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=3.0, random_state=42
            )
            r.fit(X_tr_n, y_tr_n)
            regs[q] = r
            pva[q] = np.maximum(r.predict(X_va_n), 0.0)
        scores = np.maximum(pva[0.10] - y_va_n, y_va_n - pva[0.90])
        pad = float(np.quantile(scores, min(np.ceil(0.80 * (len(y_va_n) + 1)) / len(y_va_n), 1.0)))

        covs, maes, widths = [], [], []
        for te_n in te_noisy_list:
            X_te_n = te_n[cols].fillna(meds_n).to_numpy(dtype=np.float64)
            q10 = np.maximum(regs[0.10].predict(X_te_n) - pad, 0.0)
            q50 = np.maximum(regs[0.50].predict(X_te_n), 0.0)
            q90 = np.maximum(regs[0.90].predict(X_te_n) + pad, q10)
            covs.append(np.mean((y_te_w1 >= q10) & (y_te_w1 <= q90)))
            maes.append(np.mean(np.abs(y_te_w1 - q50)))
            widths.append(np.mean(q90 - q10))
        q_rows.append(
            {
                "level": level,
                "w1_mae_noisy_retrained": float(np.mean(maes)),
                "w1_cov80_noisy_retrained": float(np.mean(covs)),
                "w1_width80_noisy_retrained": float(np.mean(widths)),
            }
        )

    out_clf = pd.DataFrame(rows)
    out_q = pd.DataFrame(q_rows)
    out_clf.to_csv(OUT_DIR / "ext1_obs_noise_classification.csv", index=False)
    out_q.to_csv(OUT_DIR / "ext1_obs_noise_quantile.csv", index=False)
    print("\n=== Extension 1-1: Observational Noise & 2D Projection Robustness ===")
    print(out_clf[["task", "level", "auroc_clean", "auroc_naive_mean", "auroc_retrained_mean", "ece_naive_mean", "ece_retrained_mean"]].to_string(index=False))
    print("\n=== W1 Noise-Aware CQR Calibration ===")
    print(out_q.to_string(index=False))


if __name__ == "__main__":
    main()
