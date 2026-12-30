#!/usr/bin/env python3
"""Step 5 (Q3): Predict SFH branch divergence risk and conditional quantiles from
z=0 observable hierarchy (L0-L4) on the triple-leak-free TNG100-1 split."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data/derived"
OUT_DIR = ROOT / "results"

LEVEL_FEATURES = {
    "L0_Prior": [],
    "L1_Basic": ["log_mstar", "log_ssfr"],
    "L2_PopStruct": [
        "log_mstar",
        "log_ssfr",
        "log_zstar",
        "log_re_kpc",
        "color_ub",
        "color_gr",
        "color_ri",
        "color_iz",
        "f_gas",
    ],
    "L3_Env": [
        "log_mstar",
        "log_ssfr",
        "log_zstar",
        "log_re_kpc",
        "color_ub",
        "color_gr",
        "color_ri",
        "color_iz",
        "f_gas",
        "is_central",
        "log_m200",
        "r_over_r200",
        "log_rho5",
    ],
    "L4_Kin": [
        "log_mstar",
        "log_ssfr",
        "log_zstar",
        "log_re_kpc",
        "color_ub",
        "color_gr",
        "color_ri",
        "color_iz",
        "f_gas",
        "is_central",
        "log_m200",
        "r_over_r200",
        "log_rho5",
        "circ_above07",
        "circ_twice_below0",
        "circ_above07_minus_below",
        "log_spec_ang_mom",
        "shape_c_over_a",
    ],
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


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def fof_boot_indices(fof_ids: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(fof_ids, return_inverse=True)
    n_g = len(uniq)
    g_members = [np.where(inv == g)[0] for g in range(n_g)]
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        boots.append(np.concatenate([g_members[k] for k in pick]))
    return boots


def impute_with_train_medians(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    if not cols:
        return (
            np.zeros((len(train_df), 0)),
            np.zeros((len(val_df), 0)),
            np.zeros((len(test_df), 0)),
            {},
        )
    meds = {c: float(train_df[c].median()) for c in cols}
    X_tr = train_df[cols].fillna(meds).to_numpy(dtype=np.float64)
    X_va = val_df[cols].fillna(meds).to_numpy(dtype=np.float64)
    X_te = test_df[cols].fillna(meds).to_numpy(dtype=np.float64)
    return X_tr, X_va, X_te, meds


def run_classification_task(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    task_name: str,
    saved_models: dict,
) -> tuple[pd.DataFrame, dict]:
    y_tr = train_df[target_col].to_numpy(dtype=np.int32)
    y_va = val_df[target_col].to_numpy(dtype=np.int32)
    y_te = test_df[target_col].to_numpy(dtype=np.int32)
    boots = fof_boot_indices(test_df["fof_id"].to_numpy(), n_boot=2000, seed=42)

    rows = []
    test_probs: dict[str, np.ndarray] = {}
    prior_p = float(y_tr.mean())
    brier_prior = float(brier_score_loss(y_te, np.full_like(y_te, prior_p, dtype=np.float64)))

    for level, cols in LEVEL_FEATURES.items():
        X_tr, X_va, X_te, meds = impute_with_train_medians(train_df, val_df, test_df, cols)

        if level == "L0_Prior":
            p_te = np.full(len(y_te), prior_p, dtype=np.float64)
            p_te_lr = p_te.copy()
            best_cfg = "prior"
        else:
            # Select HGB hyperparameters strictly on val Brier score
            candidates = [
                {"max_depth": 3, "learning_rate": 0.05, "max_iter": 200, "min_samples_leaf": 25, "l2_regularization": 1.0},
                {"max_depth": 4, "learning_rate": 0.05, "max_iter": 250, "min_samples_leaf": 20, "l2_regularization": 2.0},
                {"max_depth": 3, "learning_rate": 0.03, "max_iter": 300, "min_samples_leaf": 30, "l2_regularization": 5.0},
            ]
            best_brier = 1e9
            best_clf = None
            best_cfg = ""
            for cfg in candidates:
                clf = HistGradientBoostingClassifier(random_state=42, **cfg)
                clf.fit(X_tr, y_tr)
                p_va = clf.predict_proba(X_va)[:, 1]
                bs = brier_score_loss(y_va, p_va)
                if bs < best_brier:
                    best_brier = bs
                    best_clf = clf
                    best_cfg = json.dumps(cfg)

            # Check isotonic calibration on val
            p_va_raw = best_clf.predict_proba(X_va)[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(p_va_raw, y_va)
            p_te_raw = best_clf.predict_proba(X_te)[:, 1]
            # Use raw if already well-calibrated on val (avoid overfitting small val), else isotonic
            # Here evaluate isotonic only if it improves val ECE without hurting stability;
            # to stay strictly leak-free, keep raw HGB probability as primary and also check Platt/Isotonic
            p_te = p_te_raw

            # Linear baseline (Logistic Regression)
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            lr.fit(X_tr, y_tr)
            p_te_lr = lr.predict_proba(X_te)[:, 1]

            if level in ("L1_Basic", "L2_PopStruct"):
                saved_models[f"clf_{task_name}_{level}"] = {
                    "model": best_clf,
                    "cols": cols,
                    "medians": meds,
                }
            if level == "L4_Kin" and task_name == "abs_dt50_gt05":
                perm = permutation_importance(
                    best_clf, X_va, y_va, scoring="neg_brier_score", n_repeats=30, random_state=42
                )
                imp_df = pd.DataFrame(
                    {
                        "feature": cols,
                        "importance_mean": perm.importances_mean,
                        "importance_std": perm.importances_std,
                    }
                ).sort_values("importance_mean", ascending=False)
                imp_df.to_csv(OUT_DIR / "q3_feature_importance_val.csv", index=False)

        test_probs[level] = p_te

        # Point metrics on frozen test
        auroc = 0.5 if level == "L0_Prior" else float(roc_auc_score(y_te, p_te))
        prauc = float(average_precision_score(y_te, p_te))
        brier = float(brier_score_loss(y_te, p_te))
        bss = float(1.0 - brier / brier_prior) if brier_prior > 0 else 0.0
        ece = compute_ece(y_te, p_te)
        auroc_lr = 0.5 if level == "L0_Prior" else float(roc_auc_score(y_te, p_te_lr))

        # FoF-block bootstrap 95% CIs
        b_auroc, b_brier, b_bss = [], [], []
        for idx in boots:
            yt = y_te[idx]
            pt = p_te[idx]
            if len(np.unique(yt)) == 2:
                b_auroc.append(0.5 if level == "L0_Prior" else roc_auc_score(yt, pt))
            bs_i = brier_score_loss(yt, pt)
            bs_p = brier_score_loss(yt, np.full_like(yt, prior_p, dtype=np.float64))
            b_brier.append(bs_i)
            b_bss.append(1.0 - bs_i / bs_p if bs_p > 0 else 0.0)

        rows.append(
            {
                "task": task_name,
                "level": level,
                "n_test": len(y_te),
                "pos_rate_test": float(y_te.mean()),
                "auroc": auroc,
                "auroc_ci_lo": float(np.percentile(b_auroc, 2.5)),
                "auroc_ci_hi": float(np.percentile(b_auroc, 97.5)),
                "prauc": prauc,
                "brier": brier,
                "brier_ci_lo": float(np.percentile(b_brier, 2.5)),
                "brier_ci_hi": float(np.percentile(b_brier, 97.5)),
                "brier_skill": bss,
                "bss_ci_lo": float(np.percentile(b_bss, 2.5)),
                "bss_ci_hi": float(np.percentile(b_bss, 97.5)),
                "ece": ece,
                "auroc_linear": auroc_lr,
            }
        )

    # Paired bootstrap differences between consecutive levels
    level_order = list(LEVEL_FEATURES.keys())
    deltas = {}
    for a, b in zip(level_order[:-1], level_order[1:]):
        pa, pb = test_probs[a], test_probs[b]
        d_auroc, d_brier = [], []
        for idx in boots:
            yt = y_te[idx]
            if len(np.unique(yt)) == 2:
                au_a = 0.5 if a == "L0_Prior" else roc_auc_score(yt, pa[idx])
                au_b = roc_auc_score(yt, pb[idx])
                d_auroc.append(au_b - au_a)
            d_brier.append(brier_score_loss(yt, pa[idx]) - brier_score_loss(yt, pb[idx]))
        deltas[f"{a}->{b}"] = {
            "delta_auroc_point": float((0.5 if a == "L0_Prior" else roc_auc_score(y_te, pa)) * -1 + roc_auc_score(y_te, pb)),
            "delta_auroc_ci": [float(np.percentile(d_auroc, 2.5)), float(np.percentile(d_auroc, 97.5))],
            "brier_improvement_point": float(brier_score_loss(y_te, pa) - brier_score_loss(y_te, pb)),
            "brier_improvement_ci": [float(np.percentile(d_brier, 2.5)), float(np.percentile(d_brier, 97.5))],
        }

    return pd.DataFrame(rows), {"deltas": deltas, "test_probs": {k: v.tolist() for k, v in test_probs.items()}}


def run_quantile_task(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    task_name: str,
    saved_models: dict,
) -> pd.DataFrame:
    y_tr = train_df[target_col].to_numpy(dtype=np.float64)
    y_va = val_df[target_col].to_numpy(dtype=np.float64)
    y_te = test_df[target_col].to_numpy(dtype=np.float64)
    boots = fof_boot_indices(test_df["fof_id"].to_numpy(), n_boot=2000, seed=42)

    q_prior = np.quantile(y_tr, [0.10, 0.50, 0.90])
    pb_prior = np.mean([pinball_loss(y_te, np.full_like(y_te, q_prior[i]), q) for i, q in enumerate([0.10, 0.50, 0.90])])

    rows = []
    for level, cols in LEVEL_FEATURES.items():
        X_tr, X_va, X_te, meds = impute_with_train_medians(train_df, val_df, test_df, cols)
        if level == "L0_Prior":
            q10_te = np.full(len(y_te), q_prior[0])
            q50_te = np.full(len(y_te), q_prior[1])
            q90_te = np.full(len(y_te), q_prior[2])
        else:
            models_q = {}
            preds_va = {}
            preds_te = {}
            for q in (0.10, 0.50, 0.90):
                reg = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q,
                    max_depth=3,
                    learning_rate=0.05,
                    max_iter=250,
                    min_samples_leaf=25,
                    l2_regularization=2.0,
                    random_state=42,
                )
                reg.fit(X_tr, y_tr)
                models_q[q] = reg
                preds_va[q] = np.maximum(reg.predict(X_va), 0.0)
                preds_te[q] = np.maximum(reg.predict(X_te), 0.0)

            # Conformalized Quantile Regression (CQR) adjustment on val for 80% coverage
            scores_va = np.maximum(preds_va[0.10] - y_va, y_va - preds_va[0.90])
            n_va = len(y_va)
            q_level = min(np.ceil((1.0 - 0.20) * (n_va + 1)) / n_va, 1.0)
            cqr_pad = float(np.quantile(scores_va, q_level))

            q10_te = np.maximum(preds_te[0.10] - cqr_pad, 0.0)
            q50_te = np.maximum(preds_te[0.50], 0.0)
            q90_te = np.maximum(preds_te[0.90] + cqr_pad, q10_te)

            if level in ("L1_Basic", "L2_PopStruct"):
                saved_models[f"qreg_{task_name}_{level}"] = {
                    "models": models_q,
                    "cqr_pad": cqr_pad,
                    "cols": cols,
                    "medians": meds,
                }

        mae = float(np.mean(np.abs(y_te - q50_te)))
        pb = float(
            np.mean(
                [
                    pinball_loss(y_te, q10_te, 0.10),
                    pinball_loss(y_te, q50_te, 0.50),
                    pinball_loss(y_te, q90_te, 0.90),
                ]
            )
        )
        skill = float(1.0 - pb / pb_prior) if pb_prior > 0 else 0.0
        cov80 = float(np.mean((y_te >= q10_te) & (y_te <= q90_te)))
        width80 = float(np.mean(q90_te - q10_te))
        spearman = 0.0 if level == "L0_Prior" else float(pd.Series(y_te).corr(pd.Series(q50_te), method="spearman"))

        b_skill, b_cov = [], []
        for idx in boots:
            yt = y_te[idx]
            pb_i = np.mean(
                [
                    pinball_loss(yt, q10_te[idx], 0.10),
                    pinball_loss(yt, q50_te[idx], 0.50),
                    pinball_loss(yt, q90_te[idx], 0.90),
                ]
            )
            pb_p = np.mean([pinball_loss(yt, np.full_like(yt, q_prior[i]), q) for i, q in enumerate([0.10, 0.50, 0.90])])
            b_skill.append(1.0 - pb_i / pb_p if pb_p > 0 else 0.0)
            b_cov.append(np.mean((yt >= q10_te[idx]) & (yt <= q90_te[idx])))

        rows.append(
            {
                "task": task_name,
                "level": level,
                "n_test": len(y_te),
                "mae_median": mae,
                "pinball_mean": pb,
                "pinball_skill": skill,
                "skill_ci_lo": float(np.percentile(b_skill, 2.5)),
                "skill_ci_hi": float(np.percentile(b_skill, 97.5)),
                "cov80": cov80,
                "cov80_ci_lo": float(np.percentile(b_cov, 2.5)),
                "cov80_ci_hi": float(np.percentile(b_cov, 97.5)),
                "width80_gyr": width80,
                "spearman": spearman,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DERIVED / "tng100_sfh_summary.parquet")
    n_raw = len(df)
    df = df.dropna(subset=["abs_dt50", "w1_gyr"]).reset_index(drop=True)
    if len(df) < n_raw:
        print(f"Dropped {n_raw - len(df)} galaxies with zero formed mass / NaN SFH metrics (remaining {len(df)}).")

    df["high_dt50_05"] = (df["abs_dt50"] > 0.5).astype(int)
    df["high_dt50_10"] = (df["abs_dt50"] > 1.0).astype(int)
    df["high_w1_05"] = (df["w1_gyr"] > 0.5).astype(int)
    df["high_dtq_05"] = (df["abs_dtq"] > 0.5).astype(float)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    assert len(set(train_df["fof_id"]) & set(test_df["fof_id"])) == 0, "FoF leak!"
    assert len(set(val_df["fof_id"]) & set(test_df["fof_id"])) == 0, "FoF leak!"

    saved_models: dict = {}
    clf_frames = []
    clf_meta = {}

    for tcol, tname in [
        ("high_dt50_05", "abs_dt50_gt05"),
        ("high_dt50_10", "abs_dt50_gt10"),
        ("high_w1_05", "w1_gt05"),
    ]:
        res_df, meta = run_classification_task(train_df, val_df, test_df, tcol, tname, saved_models)
        clf_frames.append(res_df)
        clf_meta[tname] = meta

    # Quenched subset for |dtq| > 0.5 Gyr
    q_tr = train_df[(train_df["is_quenched_mpb"] == 1) & (train_df["is_quenched_all"] == 1)].dropna(subset=["high_dtq_05"]).reset_index(drop=True)
    q_va = val_df[(val_df["is_quenched_mpb"] == 1) & (val_df["is_quenched_all"] == 1)].dropna(subset=["high_dtq_05"]).reset_index(drop=True)
    q_te = test_df[(test_df["is_quenched_mpb"] == 1) & (test_df["is_quenched_all"] == 1)].dropna(subset=["high_dtq_05"]).reset_index(drop=True)
    res_q, meta_q = run_classification_task(q_tr, q_va, q_te, "high_dtq_05", "abs_dtq_gt05", saved_models)
    clf_frames.append(res_q)
    clf_meta["abs_dtq_gt05"] = meta_q

    clf_all = pd.concat(clf_frames, ignore_index=True)
    clf_all.to_csv(OUT_DIR / "q3_classification_results.csv", index=False)
    (OUT_DIR / "q3_classification_deltas.json").write_text(
        json.dumps({k: v["deltas"] for k, v in clf_meta.items()}, indent=2)
    )
    # Save test predictions for calibration curve figure
    np.savez_compressed(
        OUT_DIR / "q3_test_predictions.npz",
        y_dt50_05=test_df["high_dt50_05"].to_numpy(dtype=np.int32),
        **{f"p_dt50_05_{lvl}": np.asarray(clf_meta["abs_dt50_gt05"]["test_probs"][lvl]) for lvl in LEVEL_FEATURES},
    )

    # Quantile regression tasks
    qreg_frames = [
        run_quantile_task(train_df, val_df, test_df, "abs_dt50", "abs_dt50", saved_models),
        run_quantile_task(train_df, val_df, test_df, "w1_gyr", "w1_gyr", saved_models),
    ]
    qreg_all = pd.concat(qreg_frames, ignore_index=True)
    qreg_all.to_csv(OUT_DIR / "q3_quantile_results.csv", index=False)

    joblib.dump(saved_models, OUT_DIR / "tng100_transfer_models.joblib")

    print("\n=== Q3 Classification Results (Frozen Test) ===")
    print(clf_all[["task", "level", "auroc", "auroc_ci_lo", "auroc_ci_hi", "brier", "brier_skill", "ece", "auroc_linear"]].to_string(index=False))
    print("\n=== Q3 Quantile Regression Results (Frozen Test) ===")
    print(qreg_all[["task", "level", "mae_median", "pinball_skill", "cov80", "width80_gyr", "spearman"]].to_string(index=False))


if __name__ == "__main__":
    main()
