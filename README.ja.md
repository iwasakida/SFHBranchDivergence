# SFHBranchDivergence

**観測的な「恒星年齢分布の SFH」と銀河本体の「主枝 SFH」はどれだけズレるか ── 宇宙論的シミュレーション横断による ex-situ 汚染の定量化と観測量からの事前警告限界**

[English](README.md) | **日本語 (Japanese)**

> **論文へのクイックアクセス:** [**論文 PDF を開く (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [LaTeX 原稿 (`paper/manuscript.tex`)](paper/manuscript.tex) · [日本語要旨・章立て (`paper/OUTLINE_JA.md`)](paper/OUTLINE_JA.md) · [詳細レポート (`results/SUMMARY_REPORT.md`)](results/SUMMARY_REPORT.md)

![恒星質量帯別・ex-situ 率別の SFH 乖離と若返り汚染](figures/fig2_divergence_vs_mass_and_exsitu.png)

---

## この研究でわかること（概要）

望遠鏡で銀河のスペクトルや色を観測して星形成史（SFH）を推定するとき、観測が測るのは **「今その銀河に入っている全恒星の年齢分布（考古学的 SFH）」** です。ここには銀河本体で生まれた星（in-situ）だけでなく、過去の合体でよそから取り込んだ星（ex-situ）も混ざっています。一方、銀河進化の理論が議論するクエンチングや若返りは、銀河本体の系譜である **「主枝 SFH（Main Progenitor Branch; MPB）」** の歴史です。

本研究では、IllustrisTNG と CAMELS の計 **15,000 超の模擬銀河** と **422 銀河の 3 次元恒星粒子データ** を用い、両者の系統的なズレを定量化し、**今の観測量から「歴史が合体星で大きく歪んでいそうな銀河」を事前に見分ける警告モデル**を構築・検証しました。

---

## 使用データ

- **IllustrisTNG TNG100-1（主標本・$z=0$）**：$\log_{10}(M_\star/M_\odot) \ge 9.5$ の全母集団 **12,188 / 12,200 銀河**（99.9%、7,244 FoF 群）のフル `SubLink` 合体ツリー・観測量・恒星運動学（`stellar_circs.hdf5`）。空間ブロック・FoF 群独立の 3 重リーク防止分割（学習 8,087 / 検証 2,331 / 凍結テスト 1,760）。
- **3 次元恒星粒子検証標本（$z=0$）**：TNG100-1 の **422 銀河**の恒星粒子 cutout（`PartType4`）とフルツリー（手法の妥当性検証・ファイバー開口効果検証用）。
- **クロスシミュレーション・多赤方偏移検証標本**：
  - **TNG300-1**（$z=0$、解像度 8 倍粗）：5 質量帯層化 **996 銀河**
  - **CAMELS-SIMBA**（$z=0$、Gizmo MFM + jet AGN）：**1,550 銀河**
  - **CAMELS-Astrid**（$z=0$、MP-Gadget SPH）：**303 銀河**
  - **TNG100-1 高赤方偏移**：$z=0.5$（**400 銀河**）・$z=1.0$（**400 銀河**）

---

## 手法

1. **3 種の SFH を同一宇宙時間格子（100 スナップショット）で比較**：
   - **主枝 SFH（MPB）**：`FirstProgenitorID` のみを辿った銀河本体の SFR 履歴。
   - **全合流枝合算 SFH（All-Branch）**：幅優先探索（BFS）で $z=0$ に合流する全祖先枝の SFR を厳密合算した考古学的 SFH。
   - **恒星粒子 SFH（Particle）**：422 銀河の星粒子形成時刻（`GFM_StellarFormationTime`）から直接構築し、All-Branch の妥当性検証および 2D 投影円開口（$0.5, 1.0, 2.0\,R_e$, 全体）の比較を実施。
2. **観測量 5 階層（L0–L4）からの乖離リスク予測と較正**：
   - **L0（Prior）**：事前分布のみ
   - **L1（Basic）**：$\log M_\star, \log\mathrm{sSFR}$
   - **L2（+Pop/Struct）**：L1 $+ \log Z_\star, \log R_e$, 光学色 ($u-b, g-r, r-i, i-z$), $f_{\mathrm{gas}}$
   - **L3（+Env）**：L2 $+$ 中心/衛星, $\log M_{200c}, R/R_{200c}, \log\rho_5$
   - **L4（+Kin/Shape）**：L3 $+$ 恒星円軌道比, 比角運動量 $\log j_\star$, 3D 軸比 $c/a$
   - 勾配ブースティング分類器（高乖離警告）＋ Conformalized Quantile Regression（CQR による 80% 予測区間較正）を学習し、凍結テスト（1,760 銀河）上で 2,000 回 FoF 群ブロックブートストラップにより 95% 信頼区間を評価。

---

## 主な成果

![恒星粒子データとの妥当性検証および典型例](figures/fig1_particle_validation_and_examples.png)

### 1. 恒星粒子年齢分布との高い一致（手法妥当性・$N=422$）
- 全合流枝合算 SFH は真の 3 次元恒星粒子 SFH を $t_{50}$ **MAE = 0.085 Gyr**、$W_1$ 中央値 **0.070 Gyr**（MPB は 0.418 Gyr）で再現し、主枝からのズレ $\Delta t_{50}$ の相関は **Pearson $r = 0.989$（Spearman $\rho = 0.985$）** に達しました。

### 2. 重い銀河ほど深刻な SFH 汚染と「偽の若返り」（TNG100-1 全母集団・$N=12{,}188$）
- **形成時刻・クエンチング時刻のズレ**：全体で **19.5%**（約 5 個に 1 個）が $|\Delta t_{50}| > 0.5\,$Gyr 乖離し、$\log M_\star \ge 11.0$ で **40.6%**、$\log M_\star \ge 11.5$ では **65.9%**（$>1.0\,$Gyr が **37.7%**、$W_1$ 中央値 **0.919 Gyr**）に達します。$\log M_\star \ge 11.5$ の静穏銀河では **59.7%** がクエンチング時刻で $0.5\,$Gyr 以上ズレ（中央値 $+0.680\,$Gyr）、実際より約 7 億年早く星形成が止まったように見えます。
- **見かけの若返り（Rejuvenation）の 3〜5 割が合体による錯覚**：考古学的 SFH で「若返った」と判定された銀河の **34.9%**（$\log M_\star \ge 11.0$ では **46.9%**）は本体がまったく若返っていない**合体由来の偽陽性**でした。逆に、本体が本当に若返った銀河の **69.6%**（大質量では **84.3%**）は合体星に埋もれて見逃されます。

### 3. 今の観測量 5 階層（L0–L4）からの事前警告と情報獲得（凍結テスト・$N=1{,}760$）

![観測量 5 階層による乖離リスク予測と較正](figures/fig3_observables_risk_prediction.png)

| 階層 | 条件付け観測量 | $|\Delta t_{50}|>0.5$ AUROC | $|\Delta t_{50}|>1.0$ AUROC | $W_1>0.5$ AUROC | $W_1>0.5$ ECE | $|\Delta t_q|>0.5$ AUROC | $W_1$ 80% 被覆率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0: Prior** | 事前分布のみ | 0.500 | 0.500 | 0.500 | 0.002 | 0.500 | 80.5% |
| **L1: Basic** | $M_\star, \mathrm{sSFR}$ | 0.651 | 0.690 | 0.693 | 0.012 | 0.796 | 82.2% |
| **L2: +Pop/Struct** | L1 $+ Z_\star, R_e$, 色, $f_{\mathrm{gas}}$ | 0.726 | 0.798 | 0.763 | 0.015 | 0.812 | 81.4% |
| **L3: +Env** | L2 $+$ 環境 | 0.731 | 0.794 | 0.761 | 0.018 | 0.811 | 80.7% |
| **L4: +Kin/Shape** | L3 $+$ 恒星運動学・3D 形状 | **0.786** | **0.829** | **0.828** | **0.018** | **0.828** | **81.4%** |

- ペアブートストラップ検定により、情報獲得は **L1→L2（有効半径 $R_e$・光学色：`+0.070〜+0.108`）** と **L3→L4（恒星運動学・3D 形状：`+0.036〜+0.068`）** に集中し、環境（L2→L3）の独立寄与はほぼゼロであることを確定しました。

### 4. 実観測条件・異物理モデル・赤方偏移に対する頑健性

![観測誤差・開口効果・異物理モデル・赤方偏移依存性の検証](figures/fig4_extensions_robustness.png)

- **観測誤差・2D 投影**：DESI/SDSS/MaNGA 相当誤差＋ランダム視線 2D 軸比投影を注入しても、ノイズ前方注入で再学習すれば $W_1$ L4 **AUROC = 0.794**（ECE `0.021`）、80% 区間被覆率 **81.2–82.0%** を維持します。
- **開口効果（422 銀河粒子）**：「中心ファイバー（$0.5\,R_e$）に絞れば外側の合体星を避けられる」は逆効果で、inside-out 成長による中心高齢化バイアス（$+0.176\,$Gyr）が上回り MPB とのズレが悪化（$W_1 = 0.571$ vs. 全体 $0.418\,$Gyr）。**$2.0\,R_e$（MaNGA IFU 相当）** が最小のスイートスポットとなります。
- **異物理モデル横断（TNG300-1 / SIMBA / Astrid）**：4 シミュレーションすべてで質量に伴う乖離増加が普遍的。TNG300-1（996 銀河）へのゼロショット転移は $W_1$ **AUROC = 0.893**（$\rho = 0.765$）と極めて頑健。一方、異なるフィードバック物理コード（SIMBA / Astrid）間では L1 が最も転移頑健で、L2（$R_e, Z_\star, f_{\mathrm{gas}}$）にはスケーリング関係のゼロ点シフト境界が存在します。
- **赤方偏移依存性（$z = 0, 0.5, 1.0$）**：絶対ズレ $W_1$ は宇宙年齢の伸長とともに拡大する一方、宇宙年齢規格化ズレ $W_1 / t_{\mathrm{age}}(z)$ は $0 \le z \le 1$ にわたり **1.4–3.6%** とほぼスケール不変です。

---

## リポジトリ構成と再現手順

| パス | 内容 |
| --- | --- |
| [`paper/`](paper/) | 英語論文 PDF（`manuscript.pdf`）、LaTeX 原稿（`manuscript.tex`）、`references.bib`、日本語要旨（`OUTLINE_JA.md`） |
| [`src/sfh_metrics.py`](src/sfh_metrics.py) | 厳密 BFS 全合流枝 SFH・MPB SFH・恒星粒子 SFH 抽出および乖離指標計算モジュール |
| [`scripts/`](scripts/) | 全再現パイプライン（`01_`〜`10_`：粒子検証・API 抽出・統計集計・L0–L4 予測・ノイズ/開口/異物理/赤方偏移検証・作図） |
| [`figures/`](figures/) · [`results/`](results/) | 論文図（`fig1`–`fig4` の PDF/PNG）、集計 CSV/JSON、`SUMMARY_REPORT.md` |

```sh
uv sync --python 3.12
# https://www.tng-project.org/ から取得した TNG_API_KEY が必要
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
