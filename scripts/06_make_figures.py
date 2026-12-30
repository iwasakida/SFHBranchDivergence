#!/usr/bin/env python3
"""Step 7: Generate publication-quality figures (PDF + PNG) following 科学論文の図作成ガイド.md."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_sfh_div")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data/derived"
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"Saved {FIG_DIR / name}.pdf and .png")


def make_fig1() -> None:
    """Fig 1: Q1 particle vs all-branch validation (N=422) + 2 concrete TNG100-1 galaxy examples."""
    q1 = pd.read_csv(RESULTS / "q1_particle_vs_tree_validation.csv")
    df100 = pd.read_parquet(DERIVED / "tng100_sfh_summary.parquet")
    arr = np.load(DERIVED / "tng100_sfh_arrays.npz")
    tlb = arr["lookback_gyr"]
    sfr_mpb = arr["sfr_mpb"]
    sfr_all = arr["sfr_all"]
    sids = arr["subfind_id"]
    sid_to_idx = {int(s): i for i, s in enumerate(sids)}

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))

    # (a) Scatter: (t50_All - t50_MPB) vs (t50_Part - t50_MPB)
    ax = axes[0, 0]
    x = q1["t50_part"] - q1["t50_mpb"]
    y = q1["t50_all"] - q1["t50_mpb"]
    sc = ax.scatter(x, y, c=q1["f_ex_sfr"], cmap="viridis", s=16, alpha=0.8, vmin=0, vmax=0.7, edgecolors="none")
    lim = [-3.0, 4.5]
    ax.plot(lim, lim, "k--", lw=1.1, label="1:1 line")
    ax.axhline(0, color="0.7", lw=0.7, ls=":")
    ax.axvline(0, color="0.7", lw=0.7, ls=":")
    r_p = float(np.corrcoef(x, y)[0, 1])
    mae = float(np.mean(np.abs(y - x)))
    ax.text(
        0.04, 0.94,
        f"N = {len(q1)}\nPearson r = {r_p:.3f}\nMAE = {mae:.3f} Gyr",
        transform=ax.transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.9),
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(r"$f_{\mathrm{ex,SFR}}$ (All-branch ex-situ frac.)")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"Particle $\Delta t_{50} = t_{50}^{\mathrm{Part}} - t_{50}^{\mathrm{MPB}}$ [Gyr]")
    ax.set_ylabel(r"Tree $\Delta t_{50} = t_{50}^{\mathrm{All}} - t_{50}^{\mathrm{MPB}}$ [Gyr]")
    ax.set_title("(a) Tree All-Branch vs. Stellar Particle Validation", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)

    # (b) W1 distance distributions: All vs Part vs MPB vs Part
    ax = axes[0, 1]
    bins = np.linspace(0.0, 1.8, 30)
    ax.hist(q1["w1_all_part"], bins=bins, density=True, alpha=0.75, color="#1f77b4", label=f"All-Branch vs. Particle (med={q1['w1_all_part'].median():.3f} Gyr)")
    ax.hist(q1["w1_mpb_part"], bins=bins, density=True, alpha=0.45, color="#d62728", histtype="stepfilled", edgecolor="#d62728", lw=1.2, label=f"MPB vs. Particle (med={q1['w1_mpb_part'].median():.3f} Gyr)")
    ax.axvline(q1["w1_all_part"].median(), color="#1f77b4", ls="-", lw=1.5)
    ax.axvline(q1["w1_mpb_part"].median(), color="#d62728", ls="--", lw=1.5)
    ax.set_xlabel(r"1-Wasserstein Distance $W_1$ [Gyr]")
    ax.set_ylabel("Probability Density")
    ax.set_title("(b) Fidelity of All-Branch SFH to Particle Ages", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True)

    # Pick 2 illustrative massive galaxies from TNG100-1:
    # (c) Large positive dt50 (older archaeological SFH from dry/early-forming mergers)
    cand_pos = df100[(df100["log_mstar"] >= 11.0) & (df100["dt50"] > 1.2) & (df100["dt50"] < 2.8) & (df100["n_major"] >= 1)].sort_values("dt50")
    ex1 = cand_pos.iloc[len(cand_pos) // 2] if len(cand_pos) > 0 else df100.sort_values("dt50", ascending=False).iloc[0]

    # (d) Large negative dt50 or large quenching shift / spurious rejuvenation
    cand_neg = df100[(df100["log_mstar"] >= 10.5) & (df100["dt50"] < -0.8) & (df100["dt50"] > -2.5)].sort_values("dt50")
    ex2 = cand_neg.iloc[len(cand_neg) // 2] if len(cand_neg) > 0 else df100.sort_values("dt50").iloc[0]

    for ax, ex, panel_title in [
        (axes[1, 0], ex1, "(c) Example: Older Apparent SFH ($\\Delta t_{50} > 0$)"),
        (axes[1, 1], ex2, "(d) Example: Younger Apparent SFH ($\\Delta t_{50} < 0$)"),
    ]:
        sid = int(ex["subfind_id"])
        idx = sid_to_idx[sid]
        ax.plot(tlb, sfr_all[idx], color="#1f77b4", lw=1.8, label=f"All-Branch SFH ($t_{{50}}={ex['t50_all']:.2f}$ Gyr)")
        ax.plot(tlb, sfr_mpb[idx], color="#d62728", lw=1.6, ls="--", label=f"MPB SFH ($t_{{50}}={ex['t50_mpb']:.2f}$ Gyr)")
        ax.fill_between(tlb, sfr_mpb[idx], sfr_all[idx], where=sfr_all[idx] >= sfr_mpb[idx], color="#1f77b4", alpha=0.16, label="Ex-situ branch SFR")
        ax.axvline(ex["t50_all"], color="#1f77b4", ls=":", lw=1.3)
        ax.axvline(ex["t50_mpb"], color="#d62728", ls=":", lw=1.3)
        ymax = float(max(sfr_all[idx].max(), sfr_mpb[idx].max()))
        ax.set_ylim(0.0, ymax * 1.32)
        ax.set_xlim(13.5, 0.0)
        ax.set_xlabel("Lookback Time [Gyr]")
        ax.set_ylabel(r"SFR [$M_\odot\,\mathrm{yr}^{-1}$]")
        ax.set_title(panel_title, loc="left", fontweight="bold")
        ax.text(
            0.025, 0.96,
            f"ID {sid}, $\\log M_\\star={ex['log_mstar']:.2f}$\n"
            f"$f_{{\\mathrm{{ex,SFR}}}}={ex['f_ex_sfr']:.2f}$, $\\Delta t_{{50}}={ex['dt50']:+.2f}$ Gyr\n"
            f"$W_1={ex['w1_gyr']:.2f}$ Gyr",
            transform=ax.transAxes, va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", alpha=0.92),
        )
        ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, "fig1_particle_validation_and_examples")


def make_fig2() -> None:
    """Fig 2: Q2 systematic divergence vs mass, central/sat, ex-situ fraction, and quenching time."""
    df100 = pd.read_parquet(DERIVED / "tng100_sfh_summary.parquet")
    df300 = pd.read_parquet(DERIVED / "tng300_sfh_summary.parquet")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))

    # (a) dt50 vs log_mstar for Central vs Satellite
    ax = axes[0, 0]
    edges = np.array([9.5, 9.85, 10.2, 10.55, 10.9, 11.25, 11.6, 12.6])
    mids = 0.5 * (edges[:-1] + edges[1:])
    for cen, label, col, ls, mk in [
        (1, "Central (TNG100-1)", "#1f77b4", "-", "o"),
        (0, "Satellite (TNG100-1)", "#ff7f0e", "--", "s"),
    ]:
        xs, med, q16, q84 = [], [], [], []
        sub_c = df100[df100["is_central"] == cen]
        for lo, hi, m in zip(edges[:-1], edges[1:], mids):
            s = sub_c[(sub_c["log_mstar"] >= lo) & (sub_c["log_mstar"] < hi)]
            if len(s) >= 15:
                xs.append(float(s["log_mstar"].median()))
                med.append(float(s["dt50"].median()))
                q16.append(float(s["dt50"].quantile(0.16)))
                q84.append(float(s["dt50"].quantile(0.84)))
        ax.plot(xs, med, color=col, ls=ls, marker=mk, ms=5, lw=1.8, label=label)
        ax.fill_between(xs, q16, q84, color=col, alpha=0.16)
    ax.axhline(0.0, color="0.3", ls=":", lw=1.0)
    ax.set_xlabel(r"$\log_{10}(M_\star / M_\odot)$")
    ax.set_ylabel(r"$\Delta t_{50} = t_{50}^{\mathrm{All}} - t_{50}^{\mathrm{MPB}}$ [Gyr]")
    ax.set_title("(a) Signed $t_{50}$ Shift vs. Stellar Mass (Median & 16–84%)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True)

    # (b) Fraction of severe divergence vs stellar mass (TNG100-1 + TNG300-1)
    ax = axes[0, 1]
    mbins = [(9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 11.5), (11.5, 12.6)]
    xs, f05, f10, fq05 = [], [], [], []
    for lo, hi in mbins:
        s = df100[(df100["log_mstar"] >= lo) & (df100["log_mstar"] < hi)]
        q = s[(s["is_quenched_mpb"] == 1) & (s["is_quenched_all"] == 1)].dropna(subset=["dtq"])
        xs.append(float(s["log_mstar"].median()))
        f05.append(float((s["abs_dt50"] > 0.5).mean()) * 100)
        f10.append(float((s["abs_dt50"] > 1.0).mean()) * 100)
        fq05.append(float((q["abs_dtq"] > 0.5).mean()) * 100 if len(q) >= 10 else np.nan)
    ax.plot(xs, f05, "o-", color="#1f77b4", lw=1.9, label=r"$|\Delta t_{50}| > 0.5$ Gyr (TNG100-1)")
    ax.plot(xs, f10, "s--", color="#d62728", lw=1.7, label=r"$|\Delta t_{50}| > 1.0$ Gyr (TNG100-1)")
    ax.plot(xs, fq05, "^-.", color="#2ca02c", lw=1.6, label=r"$|\Delta t_q| > 0.5$ Gyr (Quenched)")

    # Overlay TNG300-1 across all 5 mass bins
    xs3, f05_3 = [], []
    for lo, hi in [(9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 11.5), (11.5, 12.6)]:
        s = df300[(df300["log_mstar"] >= lo) & (df300["log_mstar"] < hi)]
        if len(s) >= 10:
            xs3.append(float(s["log_mstar"].median()))
            f05_3.append(float((s["abs_dt50"] > 0.5).mean()) * 100)
    ax.scatter(xs3, f05_3, marker="D", s=45, color="black", zorder=5, label=r"$|\Delta t_{50}| > 0.5$ Gyr (TNG300-1)")
    ax.set_xlabel(r"$\log_{10}(M_\star / M_\odot)$")
    ax.set_ylabel("Contaminated Galaxy Fraction [%]")
    ax.set_ylim(-2, 102)
    ax.set_title("(b) Fraction with Severe SFH Divergence vs. Mass", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    # (c) W1 distance vs f_ex_sfr stratified by major merger count
    ax = axes[1, 0]
    fbins = np.linspace(0.0, 0.85, 10)
    for cond, label, col, mk in [
        (df100["n_major"] == 0, "No major merger", "#1f77b4", "o"),
        (df100["n_major"] == 1, "1 major merger", "#ff7f0e", "s"),
        (df100["n_major"] >= 2, r"$\geq 2$ major mergers", "#d62728", "^"),
    ]:
        sub = df100[cond]
        fx, wy, wq25, wq75 = [], [], [], []
        for lo, hi in zip(fbins[:-1], fbins[1:]):
            s = sub[(sub["f_ex_sfr"] >= lo) & (sub["f_ex_sfr"] < hi)]
            if len(s) >= 15:
                fx.append(float(s["f_ex_sfr"].median()))
                wy.append(float(s["w1_gyr"].median()))
                wq25.append(float(s["w1_gyr"].quantile(0.25)))
                wq75.append(float(s["w1_gyr"].quantile(0.75)))
        ax.plot(fx, wy, color=col, marker=mk, lw=1.8, ms=5, label=label)
        ax.fill_between(fx, wq25, wq75, color=col, alpha=0.16)
    ax.set_xlabel(r"Ex-situ Formed Mass Fraction $f_{\mathrm{ex,SFR}}$")
    ax.set_ylabel(r"1-Wasserstein Distance $W_1(\mathrm{All}, \mathrm{MPB})$ [Gyr]")
    ax.set_title("(c) Full-Curve SFH Divergence vs. Ex-situ Fraction", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True)

    # (d) Quenching time shift distribution across 3 sSFR thresholds
    ax = axes[1, 1]
    bins_q = np.linspace(-3.5, 3.5, 36)
    for col_name, label, col, ls in [
        ("dtq", r"$\log\mathrm{sSFR} < -11.0$ (std)", "#1f77b4", "-"),
        ("dtq_105", r"$\log\mathrm{sSFR} < -10.5$", "#ff7f0e", "--"),
        ("dtq_115", r"$\log\mathrm{sSFR} < -11.5$", "#2ca02c", ":"),
    ]:
        v = df100[col_name].dropna()
        v = v[(v >= -3.5) & (v <= 3.5)]
        ax.hist(v, bins=bins_q, density=True, histtype="step", lw=1.8, ls=ls, color=col, label=f"{label} (N={len(df100[col_name].dropna())})")
    ax.axvline(0.0, color="0.3", ls=":", lw=1.0)
    rejuv = pd.read_csv(RESULTS / "q2_rejuvenation_confusion.csv")
    std_r = rejuv[rejuv["threshold"] == "std (-11.0/-10.5)"].iloc[0]
    ax.text(
        0.03, 0.94,
        f"Spurious Rejuvenation FDR:\n{std_r['fdr_spurious_share']*100:.1f}% "
        f"({int(std_r['fp_spurious'])}/{int(std_r['tp']+std_r['fp_spurious'])})\n"
        f"Missed True Rejuv. FNR:\n{std_r['fnr']*100:.1f}% ({int(std_r['fn_missed'])}/{int(std_r['tp']+std_r['fn_missed'])})",
        transform=ax.transAxes, va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.92),
    )
    ax.set_xlabel(r"Quenching Time Shift $\Delta t_q = t_q^{\mathrm{All}} - t_q^{\mathrm{MPB}}$ [Gyr]")
    ax.set_ylabel("Probability Density")
    ax.set_title("(d) Quenching Time Shift & Rejuvenation Sensitivity", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig2_divergence_vs_mass_and_exsitu")


def make_fig3() -> None:
    """Fig 3: Q3 observable hierarchy (L0-L4) prediction, calibration, importance, and TNG300 transfer."""
    clf = pd.read_csv(RESULTS / "q3_classification_results.csv")
    qreg = pd.read_csv(RESULTS / "q3_quantile_results.csv")
    imp = pd.read_csv(RESULTS / "q3_feature_importance_val.csv").head(10)
    clf300 = pd.read_csv(RESULTS / "q4_tng300_zero_shot_clf.csv")
    qreg300 = pd.read_csv(RESULTS / "q4_tng300_zero_shot_qreg.csv")
    preds = np.load(RESULTS / "q3_test_predictions.npz")

    levels = ["L0_Prior", "L1_Basic", "L2_PopStruct", "L3_Env", "L4_Kin"]
    lvl_short = ["L0\nPrior", "L1\nBasic", "L2\n+Pop/Str", "L3\n+Env", "L4\n+Kin"]
    x_pos = np.arange(len(levels))

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))

    # (a) Classification AUROC across L0-L4
    ax = axes[0, 0]
    task_styles = [
        ("abs_dt50_gt05", r"$|\Delta t_{50}| > 0.5$ Gyr", "#1f77b4", "o", "-"),
        ("abs_dt50_gt10", r"$|\Delta t_{50}| > 1.0$ Gyr", "#d62728", "s", "--"),
        ("w1_gt05", r"$W_1 > 0.5$ Gyr", "#2ca02c", "^", "-."),
        ("abs_dtq_gt05", r"$|\Delta t_q| > 0.5$ Gyr (Quenched)", "#9467bd", "D", ":"),
    ]
    for tname, label, col, mk, ls in task_styles:
        sub = clf[clf["task"] == tname].set_index("level").loc[levels]
        y = sub["auroc"].to_numpy()
        yerr = np.vstack([y - sub["auroc_ci_lo"].to_numpy(), sub["auroc_ci_hi"].to_numpy() - y])
        ax.errorbar(x_pos, y, yerr=yerr, color=col, marker=mk, ls=ls, lw=1.7, ms=5, capsize=3, label=label)

    # TNG300-1 zero-shot overlay for abs_dt50_gt05
    sub3 = clf300[clf300["task"] == "abs_dt50_gt05"].set_index("level")
    ax.scatter([1, 2], [sub3.loc["L1_Basic", "auroc"], sub3.loc["L2_PopStruct", "auroc"]],
               marker="*", s=110, color="black", zorder=6, label=r"TNG300-1 zero-shot ($|\Delta t_{50}|>0.5$)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(lvl_short)
    ax.set_ylim(0.45, 0.96)
    ax.set_ylabel("Test AUROC (FoF 95% CI)")
    ax.set_title("(a) SFH Contamination Alert AUROC Across Observables", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    # (b) Quantile Regression Pinball Skill & 80% Coverage
    ax = axes[0, 1]
    for tname, label, col, mk in [
        ("abs_dt50", r"$|\Delta t_{50}|$ Pinball Skill", "#1f77b4", "o"),
        ("w1_gyr", r"$W_1$ Pinball Skill", "#2ca02c", "^"),
    ]:
        sub = qreg[qreg["task"] == tname].set_index("level").loc[levels]
        y = sub["pinball_skill"].to_numpy()
        yerr = np.vstack([y - sub["skill_ci_lo"].to_numpy(), sub["skill_ci_hi"].to_numpy() - y])
        ax.errorbar(x_pos, y, yerr=yerr, color=col, marker=mk, lw=1.8, ms=5, capsize=3, label=label)

    ax2 = ax.twinx()
    sub_cov = qreg[qreg["task"] == "abs_dt50"].set_index("level").loc[levels]
    ax2.plot(x_pos, sub_cov["cov80"].to_numpy() * 100, "s--", color="#ff7f0e", lw=1.4, ms=4.5, label=r"80% CI Coverage ($|\Delta t_{50}|$)")
    ax2.axhline(80.0, color="#ff7f0e", ls=":", lw=1.0)
    # TNG300 coverage
    q3_dt = qreg300[qreg300["task"] == "abs_dt50"].set_index("level")
    ax2.scatter([1, 2], [q3_dt.loc["L1_Basic", "cov80"] * 100, q3_dt.loc["L2_PopStruct", "cov80"] * 100],
                marker="*", s=95, color="#ff7f0e", edgecolors="black", zorder=6, label="TNG300-1 80% Cov.")
    ax2.set_ylim(55, 100)
    ax2.set_ylabel("80% Prediction Interval Coverage [%]", color="#cc6600")
    ax2.spines["top"].set_visible(False)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(lvl_short)
    ax.set_ylabel("Pinball Skill Score (vs. L0)")
    ax.set_title("(b) Conditional Quantile Skill & Coverage Calibration", loc="left", fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, fontsize=7.6)

    # (c) Reliability diagram on frozen test for abs_dt50 > 0.5 Gyr
    ax = axes[1, 0]
    y_true = preds["y_dt50_05"]
    bins = np.linspace(0.0, 1.0, 9)
    for lvl, label, col, mk in [
        ("L1_Basic", "L1: Basic", "#ff7f0e", "s"),
        ("L2_PopStruct", "L2: +Pop/Struct", "#1f77b4", "o"),
        ("L4_Kin", "L4: +Env+Kin", "#2ca02c", "^"),
    ]:
        p = preds[f"p_dt50_05_{lvl}"]
        bx, by = [], []
        for i in range(len(bins) - 1):
            m = (p >= bins[i]) & (p < bins[i + 1] if i < len(bins) - 2 else p <= bins[i + 1])
            if m.sum() >= 8:
                bx.append(float(p[m].mean()))
                by.append(float(y_true[m].mean()))
        sub_row = clf[(clf["task"] == "abs_dt50_gt05") & (clf["level"] == lvl)].iloc[0]
        ax.plot(bx, by, marker=mk, lw=1.7, color=col, label=f"{label} (ECE={sub_row['ece']:.3f}, BSS={sub_row['brier_skill']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"Predicted $P(|\Delta t_{50}| > 0.5\,\mathrm{Gyr})$")
    ax.set_ylabel("Observed Fraction on Frozen Test")
    ax.set_title(f"(c) Probability Calibration on Frozen Test (N = {len(y_true)})", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    # (d) Top 10 feature importances on val (L4)
    ax = axes[1, 1]
    imp_rev = imp.iloc[::-1]
    y_idx = np.arange(len(imp_rev))
    ax.barh(y_idx, imp_rev["importance_mean"], xerr=imp_rev["importance_std"], color="#1f77b4", alpha=0.85, capsize=2.5)
    ax.set_yticks(y_idx)
    ax.set_yticklabels(imp_rev["feature"])
    ax.set_xlabel("Val Permutation Importance (Brier Score Gain)")
    ax.set_title("(d) Top Predictive Observables (L4 Validation Set)", loc="left", fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig3_observables_risk_prediction")


def make_fig4() -> None:
    """Fig 4: Extensions — (a) observational noise/2D projection, (b) particle aperture effect,
    (c) cross-physics (TNG/SIMBA/Astrid), (d) redshift dependence (z=0, 0.5, 1.0)."""
    noise = pd.read_csv(RESULTS / "ext1_obs_noise_classification.csv")
    ap = pd.read_csv(RESULTS / "ext2_aperture_summary.csv")
    phys = pd.read_csv(RESULTS / "ext3_cross_physics_summary.csv")
    red = pd.read_csv(RESULTS / "ext4_redshift_dependence.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))

    # (a) Observational noise & 2D projection robustness (W1 > 0.5 Gyr)
    ax = axes[0, 0]
    lvls = ["L1_Basic", "L2_PopStruct", "L3_Env", "L4_Kin"]
    lbls = ["L1\nBasic", "L2\n+Pop/Str", "L3\n+Env", "L4\n+Kin"]
    x = np.arange(len(lvls))
    sub = noise[noise["task"] == "w1_gt05"].set_index("level").loc[lvls]
    ax.plot(x, sub["auroc_clean"], "o-", color="#1f77b4", lw=1.9, label="Clean 3D Truth")
    ax.errorbar(x, sub["auroc_retrained_mean"], yerr=sub["auroc_retrained_std"], fmt="s--", color="#2ca02c", lw=1.8, capsize=3, label="Obs-Noise + 2D Proj. (Retrained)")
    ax.errorbar(x, sub["auroc_naive_mean"], yerr=sub["auroc_naive_std"], fmt="^:", color="#d62728", lw=1.6, capsize=3, label="Obs-Noise + 2D Proj. (Naive)")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylim(0.62, 0.86)
    ax.set_ylabel(r"Test AUROC ($W_1 > 0.5$ Gyr)")
    ax.set_title("(a) Robustness to Obs. Noise & 2D Projection", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)

    # (b) Aperture effect (422 galaxies, 3-projection mean)
    ax = axes[0, 1]
    ap_x = np.arange(len(ap))
    ax.plot(ap_x, ap["w1_vs_mpb_med"], "o-", color="#1f77b4", lw=1.9, label=r"Median $W_1(\mathrm{Ap}, \mathrm{MPB})$ [Gyr]")
    ax.plot(ap_x, ap["abs_dt50_vs_mpb_med"], "s--", color="#d62728", lw=1.7, label=r"Median $|\Delta t_{50}(\mathrm{Ap}, \mathrm{MPB})|$ [Gyr]")
    ax.plot(ap_x, ap["dt50_vs_full_med"], "^-.", color="#ff7f0e", lw=1.6, label=r"Aperture bias $t_{50}^{\mathrm{Ap}} - t_{50}^{\mathrm{Full}}$ [Gyr]")
    ax.axhline(0.0, color="0.4", ls=":", lw=0.9)
    ax.set_xticks(ap_x)
    ax.set_xticklabels(ap["aperture"])
    ax.set_xlabel(r"2D Projected Circular Aperture ($N = 422$)")
    ax.set_ylabel("SFH Shift / Distance [Gyr]")
    ax.set_title("(b) Fiber Aperture vs. Full-Galaxy Particle SFH", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    # (c) Cross-physics comparison across 4 simulations
    ax = axes[1, 0]
    mbins = ["9.5-10.5", "10.5-11.0", "11.0+"]
    mx = np.arange(len(mbins))
    sim_styles = [
        ("TNG100-1", "#1f77b4", "o", "-"),
        ("TNG300-1", "#ff7f0e", "s", "--"),
        ("CAMELS-SIMBA", "#2ca02c", "^", "-."),
        ("CAMELS-Astrid", "#9467bd", "D", ":"),
    ]
    for sname, col, mk, ls in sim_styles:
        s = phys[(phys["sim"] == sname) & (phys["mass_bin"].isin(mbins))].set_index("mass_bin")
        ys = [s.loc[b, "w1_med"] if b in s.index else np.nan for b in mbins]
        n_tot = int(phys[(phys["sim"] == sname) & (phys["mass_bin"] == "All (9.5+)")]["n_gal"].iloc[0])
        ax.plot(mx, ys, color=col, marker=mk, ls=ls, lw=1.8, ms=5.5, label=f"{sname} (N={n_tot})")
    ax.set_xticks(mx)
    ax.set_xticklabels([r"$9.5\text{–}10.5$", r"$10.5\text{–}11.0$", r"$11.0+$"])
    ax.set_xlabel(r"Stellar Mass Bin $\log_{10}(M_\star / M_\odot)$")
    ax.set_ylabel(r"Median $W_1(\mathrm{All}, \mathrm{MPB})$ [Gyr]")
    ax.set_title("(c) Cross-Physics Universality Across 4 Simulations", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    # (d) Redshift dependence (z=0.0, 0.5, 1.0)
    ax = axes[1, 1]
    z_styles = [
        ("z=0.0 (snap 99)", "#1f77b4", "o"),
        ("z=0.5 (snap 67)", "#ff7f0e", "s"),
        ("z=1.0 (snap 50)", "#d62728", "^"),
    ]
    ax2 = ax.twinx()
    for zlab, col, mk in z_styles:
        s = red[(red["epoch"] == zlab) & (red["mass_bin"].isin(mbins))].set_index("mass_bin")
        y_abs = [s.loc[b, "w1_med"] if b in s.index else np.nan for b in mbins]
        y_rel = [s.loc[b, "rel_w1_pct_med"] if b in s.index else np.nan for b in mbins]
        ax.plot(mx, y_abs, color=col, marker=mk, ls="-", lw=1.8, ms=5.5, label=f"{zlab} (abs Gyr)")
        ax2.plot(mx, y_rel, color=col, marker=mk, ls="--", lw=1.4, ms=4.5, alpha=0.8)
    ax.plot([], [], "k-", lw=1.6, label="Solid: Absolute $W_1$ [Gyr]")
    ax.plot([], [], "k--", lw=1.4, label=r"Dashed: Relative $W_1 / t_{\mathrm{age}}(z)$ [%]")
    ax.set_xticks(mx)
    ax.set_xticklabels([r"$9.5\text{–}10.5$", r"$10.5\text{–}11.0$", r"$11.0+$"])
    ax.set_xlabel(r"Stellar Mass Bin $\log_{10}(M_\star / M_\odot)$")
    ax.set_ylabel(r"Median $W_1$ [Gyr]")
    ax2.set_ylabel(r"Relative $W_1 / t_{\mathrm{age}}(z)$ [%]")
    ax2.spines["top"].set_visible(False)
    ax.set_title("(d) Redshift Evolution in TNG100-1 ($z = 0, 0.5, 1.0$)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig4_extensions_robustness")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    if (RESULTS / "ext4_redshift_dependence.csv").exists():
        make_fig4()


if __name__ == "__main__":
    main()
