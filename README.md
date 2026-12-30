# SFHBranchDivergence

**How Much Does the Archaeological Star Formation History Diverge from a Galaxy's Main Progenitor Branch?**

**English** | [日本語 (Japanese)](README.ja.md)

> **Quick Access:** [**Open Paper PDF (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [LaTeX Source (`paper/manuscript.tex`)](paper/manuscript.tex) · [Japanese Outline (`paper/OUTLINE_JA.md`)](paper/OUTLINE_JA.md) · [Full Results Report (`results/SUMMARY_REPORT.md`)](results/SUMMARY_REPORT.md)

![Systematic SFH divergence vs stellar mass and ex-situ fraction](figures/fig2_divergence_vs_mass_and_exsitu.png)

## Overview

Observational SED fitting measures a galaxy's **archaeological SFH** (the age distribution of all stars currently inside the galaxy, combining in-situ stars and merger-accreted ex-situ stars), whereas galaxy-evolution theory typically tracks the **Main Progenitor Branch (MPB) SFH**. Using virtually the entire $z=0$ IllustrisTNG TNG100-1 population (**12,188 / 12,200 galaxies**, 7,244 FoF groups, $\log_{10}(M_\star/M_\odot) \ge 9.5$), direct 3D stellar-particle cutouts (**422 galaxies**), and cross-simulation/multi-redshift suites (**TNG300-1**: 996, **CAMELS-SIMBA**: 1,550, **CAMELS-Astrid**: 303, **TNG100-1 $z=0.5, 1.0$**: 800), we quantify this divergence and build a calibrated warning framework from present-day observables.

## Key Findings

1. **Particle Validation ($N=422$)**: Summing SFR across all merging `SubLink` branches reproduces true 3D stellar-particle archaeological SFHs with $t_{50}$ **MAE = 0.085 Gyr**, median $W_1 = \mathbf{0.070\,Gyr}$ (vs. 0.418 Gyr for MPB), and Pearson **$r = 0.989$** for $\Delta t_{50}$.
2. **Full TNG100-1 Population ($N=12{,}188$)**:
   - **19.5%** (95% CI [18.7%, 20.3%]) have $|\Delta t_{50}| > 0.5\,$Gyr, rising to **40.6%** at $\log M_\star \ge 11.0$ ($N=694$) and **65.9%** at $\log M_\star \ge 11.5$ ($N=138$; median $W_1 = 0.919\,$Gyr, $|\Delta t_q| > 0.5\,$Gyr in **59.7%** of quiescent galaxies).
   - **Spurious Rejuvenation**: **34.9%** (46.9% at $\log M_\star \ge 11.0$) of galaxies flagged as rejuvenating from archaeological SFHs are merger-induced false positives whose MPB never rejuvenated, while **69.6%** (84.3% at $\log M_\star \ge 11.0$) of true MPB rejuvenation events are missed.
3. **Observable Warning Framework (L0–L4, Frozen Test $N=1{,}760$)**:
   - **L4 (+kinematics/3D shape)** reaches **AUROC = 0.828** ($W_1 > 0.5\,$Gyr, ECE = 0.018), **0.829** ($|\Delta t_{50}| > 1.0\,$Gyr), **0.828** ($|\Delta t_q| > 0.5\,$Gyr), and **0.786** ($|\Delta t_{50}| > 0.5\,$Gyr), with CQR 80% interval coverage **80.5–82.2%**.
   - Dominant information gains occur at **L1→L2** (effective radius & optical colors) and **L3→L4** (stellar kinematics & 3D shape), while environment (**L2→L3**) adds negligible independent gain.
4. **Four Stress Tests**:
   - **Obs. Noise & 2D Projection**: Noise-aware retraining retains $W_1$ L4 **AUROC = 0.794** (ECE = 0.021) and 81.2–82.0% coverage.
   - **Fiber Apertures ($N=422$)**: Small central fibers ($0.5\,R_e$) worsen MPB agreement ($W_1 = 0.571$ vs. $0.418\,$Gyr full-galaxy) due to inside-out core age gradients ($+0.176\,$Gyr); $2.0\,R_e$ IFU apertures form a sweet spot.
   - **Cross-Simulation**: Universal mass-driven divergence across TNG100-1, TNG300-1, SIMBA, and Astrid; zero-shot transfer to TNG300-1 reaches $W_1$ **AUROC = 0.893** ($\rho = 0.765$), while distinct feedback codes exhibit L2 zero-point shifts.
   - **Redshift Evolution ($z = 0, 0.5, 1.0$)**: Age-normalized divergence $W_1 / t_{\mathrm{age}}(z)$ is nearly scale-invariant (**1.4–3.6%**) across $0 \le z \le 1$.

![Observable prediction and robustness](figures/fig3_observables_risk_prediction.png)

| Tier | Observables | $|\Delta t_{50}|>0.5$ AUROC | $|\Delta t_{50}|>1.0$ AUROC | $W_1>0.5$ AUROC | $W_1>0.5$ ECE | $|\Delta t_q|>0.5$ AUROC | $W_1$ 80% Cov. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0: Prior** | Constant prior | 0.500 | 0.500 | 0.500 | 0.002 | 0.500 | 80.5% |
| **L1: Basic** | $M_\star, \mathrm{sSFR}$ | 0.651 | 0.690 | 0.693 | 0.012 | 0.796 | 82.2% |
| **L2: +Pop/Struct** | L1 $+ Z_\star, R_e$, colors, $f_{\mathrm{gas}}$ | 0.726 | 0.798 | 0.763 | 0.015 | 0.812 | 81.4% |
| **L3: +Env** | L2 $+$ environment | 0.731 | 0.794 | 0.761 | 0.018 | 0.811 | 80.7% |
| **L4: +Kin/Shape** | L3 $+$ kinematics & 3D shape | **0.786** | **0.829** | **0.828** | **0.018** | **0.828** | **81.4%** |

![Robustness to observational noise, aperture, cross-physics, and redshift](figures/fig4_extensions_robustness.png)

## Repository Structure & Reproduction

| Path | Description |
| --- | --- |
| [`paper/`](paper/) | Manuscript PDF (`manuscript.pdf`), LaTeX source (`manuscript.tex`), BibTeX, and Japanese outline (`OUTLINE_JA.md`) |
| [`src/sfh_metrics.py`](src/sfh_metrics.py) | Exact BFS All-Branch, MPB, and stellar-particle SFH extraction and divergence metrics |
| [`scripts/`](scripts/) | End-to-end pipeline (`01_`–`10_`): particle validation, API extraction, statistics, L0–L4 models, stress tests, and figures |
| [`figures/`](figures/) · [`results/`](results/) | Publication PDF/PNG figures (`fig1`–`fig4`), summary CSV/JSON tables, and `SUMMARY_REPORT.md` |

```sh
uv sync --python 3.12
# Requires TNG_API_KEY from https://www.tng-project.org/
uv run python scripts/01_validate_particle_vs_tree.py
uv run python scripts/02a_build_full_tng100_metadata.py
uv run python scripts/02_fetch_representative_trees.py --full-tng100 --skip-tng300 --workers 12
uv run python scripts/02b_fetch_expanded_tng300.py --per-bin 200 --workers 12
uv run python scripts/03_analyze_divergence.py
uv run python scripts/04_predict_divergence.py
uv run python scripts/05_eval_tng300.py
uv run python scripts/07_obs_noise_and_projection.py
uv run python scripts/08_aperture_effect_particles.py
uv run python scripts/09_cross_physics_camels.py
uv run python scripts/10_redshift_dependence_tng100.py --per-bin 100 --workers 12
uv run python scripts/06_make_figures.py
```
