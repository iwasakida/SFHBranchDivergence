# 研究計画書：観測的な「恒星年齢分布の SFH」と銀河本体の「主枝 SFH」はどれだけズレるか

**プロジェクト名**: `SFHBranchDivergence`（研究アイデア #53、34・46 関連）  
**作成日**: 2026-12-29  
**実行環境**: `MergerTreeInfoLimit/.venv/bin/python`（Python 3.12）

---

## 1. 背景と科学的問い

銀河の分光・測光 SED フィッティング（Prospector, PROVABGS, Pipe3D 等）が観測的に復元する星形成史（SFH）は、観測時点（$z=0$）で銀河内に存在する**全恒星（自銀河形成の in-situ 恒星 ＋ 合体で取り込まれた ex-situ 恒星）の年齢分布**、すなわち「**考古学的 SFH（Archaeological / All-Branch SFH）**」である。  
一方、銀河進化理論やシミュレーション解析で議論される星形成史・クエンチング時刻・若返り（rejuvenation）は、銀河本体の系譜である「**主枝 SFH（Main Progenitor Branch; MPB SFH）**」を指すことが多い。

本研究では、IllustrisTNG の大規模代表標本と恒星粒子データを用い、以下の 4 つの問いに定量的に答える。

1. **Q1（手法の妥当性検証：ツリー全枝合算 vs 恒星粒子年齢分布）**  
   `GalaxyUnmixing` のローカル 422 銀河（完全な恒星粒子 `*_stars.h5` ＋ フル SubLink ツリー `*_tree.h5`）を用い、SubLink ツリーの「全合流枝合算 SFR 履歴（All-Branch SFH）」が、真の恒星粒子形成時刻（`GFM_StellarFormationTime`）から構築した「粒子考古学的 SFH（Particle SFH）」をどの精度で再現するか（潮汐剥離・恒星質量損失・未解像枝による系統差）を直接検証する。
2. **Q2（代表標本における系統ズレの定量化）**  
   TNG100-1 ($z=0$, snap=99) の無偏代表標本 **3,271 銀河**（$9.5 \le \log_{10}(M_\star/M_\odot) \le 12.57$、中心 2,006・衛星 1,265、2,167 FoF 群）のフル SubLink ツリーから、同一銀河について MPB SFH と All-Branch SFH を共通宇宙時間軸（snap 0–99）上に構築し、以下を恒星質量・中心/衛星・ex-situ 代理指標・合体履歴別に定量化する：
   - 形成中央時刻のズレ：$\Delta t_{50} = t_{50}^{\mathrm{All}} - t_{50}^{\mathrm{MPB}}$（および $\Delta t_{90}$、質量加重平均年齢ズレ $\Delta \bar{t}_{\mathrm{age}}$）
   - クエンチング時刻のズレ：$\Delta t_q = t_q^{\mathrm{All}} - t_q^{\mathrm{MPB}}$（静穏銀河 $\log\mathrm{sSFR}(z=0) < -11$ 対象、閾値感度 $\{-10.5, -11.0, -11.5\}$ も確認）
   - 見かけの若返り（rejuvenation）の偽検出率（FP）および見逃し率（FN）
   - 規格化 SFH 確率分布間の 1-Wasserstein 距離 $W_1$（Gyr 単位）および全変動距離（TVD）
3. **Q3（現在の観測量からの乖離リスク予測と情報限界）**  
   `MergerTreeInfoLimit` と同一の 3 重リーク防止分割（`train: 2,157 / val: 633 / test: 481`、FoF・空間ブロック・系譜完全独立）および 5 階層の観測量（L0: Prior → L1: $M_\star, \mathrm{sSFR}$ → L2: $+Z_\star, R_e, \text{色}, f_{\mathrm{gas}}$ → L3: $+$環境 → L4: $+$恒星運動学・3D 形状）を用い、
   - 乖離量 $|\Delta t_{50}|$ および $W_1$ の条件付き分位点分布（10%, 50%, 90% → 80% 予測区間被覆率・Pinball/MAE・$R^2$）
   - 高乖離リスク（$|\Delta t_{50}| > 0.5\,$Gyr, $> 1.0\,$Gyr、または $|\Delta t_q| > 0.5\,$Gyr）の事前警告分類（AUROC・PR-AUC・Brier・ECE）
   を評価し、FoF 群ブロックブートストラップ（2,000 回）で 95% 信頼区間を算出する。テスト集合は最終評価で 1 回のみ使用する。
4. **Q4（クロスシミュレーション転移検証：TNG300-1）**  
   解像度が 8 倍粗い TNG300-1 ($z=0$, snap=99, 160 銀河) のフル SubLink ツリーで同一指標を集計し、TNG100-1 学習済みモデル（L1 / L2）を再学習なしでゼロショット評価して解像度頑健性を確認する。

---

## 2. 使用データと標本設計（データ保管ルール準拠）

| データセット | 件数 | ソース | 用途 | 選択バイアス監査 |
| --- | ---: | --- | --- | --- |
| TNG100-1 代表標本 (`snap=99`) | 3,271 銀河 (2,167 FoF) | `MergerTreeInfoLimit/data/derived/tree_metadata.parquet` ＋ TNG API フル SubLink ツリー | 主解析（Q2・Q3） | 無偏の質量帯代表標本（$9.5 \le \log M_\star \le 12.57$、中心＋衛星）。`train/val/test` 事前固定。 |
| TNG300-1 検証標本 (`snap=99`) | 160 銀河 | `MergerTreeInfoLimit/data/derived/tng300_metadata.parquet` ＋ TNG API フル SubLink ツリー | ゼロショット転移検証（Q4） | 無偏の質量帯代表標本（$9.5 \le \log M_\star \le 12.4$）。 |
| GalaxyUnmixing 粒子検証標本 (`snap=99`) | 422 銀河 (422 FoF) | `GalaxyUnmixing/data/*/raw/*_{tree,stars}.h5`（ローカル既存） | 粒子 SFH vs ツリー全枝 SFH クロス検証（Q1） | 大質量中心銀河かつ一部高 ex-situ 選抜を含むため、**代表統計（Q2）には使わず**、粒子対ツリーの手法検証（Q1）専用に用いる。 |

---

## 3. SFH および乖離指標の厳密定義

### 3.1 共通時間格子と 3 種類の SFH
TNG の 100 スナップショット（$s = 0, \dots, 99$、宇宙年齢 $t(s) \in [0.179, 13.803]\,$Gyr、ルックバック時間 $t_{\mathrm{lb}}(s) = t(99) - t(s)$）を用いる。各スナップショット $s$ の時間幅 $\Delta t_s$ は隣接スナップショット中点間の幅とする。

1. **主枝 SFH（MPB SFH）**：根ノード（$z=0$）から `FirstProgenitorID` を辿った主枝ノード集合 $\mathcal{M}$ の各スナップショットにおける `SubhaloSFR`（$M_\odot\,\mathrm{yr}^{-1}$）。
2. **全合流枝合算 SFH（All-Branch SFH）**：`SubLink` ツリー内の根ノードに合流する全祖先ノード集合 $\mathcal{T}$（すなわち $z=0$ の銀河のツリー全体）について、スナップショット $s$ ごとに全枝の `SubhaloSFR` を合算した $\mathrm{SFR}_{\mathrm{All}}(s) = \sum_{v \in \mathcal{T}, \mathrm{snap}(v)=s} \mathrm{SFR}(v)$。
   - 併せて、全枝の恒星質量和 $M_{\star,\mathrm{All}}(s)$ と主枝の恒星質量 $M_{\star,\mathrm{MPB}}(s)$ から、ツリー由来 ex-situ 寄与率の代理指標 $f_{\mathrm{ex,tree}} = 1 - \frac{\int \mathrm{SFR}_{\mathrm{MPB}}(t)\,dt}{\int \mathrm{SFR}_{\mathrm{All}}(t)\,dt}$ も算出する。
3. **恒星粒子考古学的 SFH（Particle SFH、Q1 検証用）**：`*_stars.h5` の `PartType4` から星粒子（`GFM_StellarFormationTime > 0`、風粒子を除外）を取り出し、形成スケール因子 $a_{\mathrm{form}}$ を宇宙年齢 $t_{\mathrm{form}}$ へ変換し、スナップショット時間ビンごとに現在の恒星質量 `Masses` を積算して $\Delta t_s$ で割った SFR 履歴（および初期質量補正の感度も確認）。

### 3.2 乖離指標
各 SFH $\mathrm{SFR}(t)$ に対し、累積形成質量 $C(t) = \int_0^t \mathrm{SFR}(t')\,dt' / \int_0^{t_0} \mathrm{SFR}(t')\,dt'$ を定義する（$t_0 = t(99) = 13.803\,$Gyr）。
- **$t_{50}, t_{90}$**（ルックバック時間, Gyr）：$C(t)$ がそれぞれ $0.50, 0.90$ に達する時刻のルックバック時間 $t_{\mathrm{lb}}$。$\Delta t_{50} = t_{50}^{\mathrm{All}} - t_{50}^{\mathrm{MPB}}$。
- **質量加重平均年齢 $\bar{t}_{\mathrm{age}}$**（Gyr）：$\int_0^{t_0} (t_0 - t)\,\mathrm{SFR}(t)\,dt / \int_0^{t_0} \mathrm{SFR}(t)\,dt$。$\Delta \bar{t}_{\mathrm{age}} = \bar{t}_{\mathrm{age}}^{\mathrm{All}} - \bar{t}_{\mathrm{age}}^{\mathrm{MPB}}$。
- **1-Wasserstein 距離 $W_1$**（Gyr）：$W_1 = \int_0^{t_0} |C_{\mathrm{All}}(t) - C_{\mathrm{MPB}}(t)|\,dt$。SFH 曲線全体の時間的なズレを測る指標（符号なし・モデル非依存）。
- **全変動距離 TVD**：$\frac{1}{2} \int_0^{t_0} |p_{\mathrm{All}}(t) - p_{\mathrm{MPB}}(t)|\,dt \in [0, 1]$。
- **クエンチング時刻 $t_q$**（ルックバック時間, Gyr）：各スナップショットで $\mathrm{sSFR}(s) = \mathrm{SFR}(s) / M_{\star,\mathrm{cum}}(s)$ を定義し、$z=0$ で静穏（$\log\mathrm{sSFR}(z=0) < -11$）な銀河について、最後に $\log\mathrm{sSFR} \ge -11$ を下回ったルックバック時間。$\Delta t_q = t_q^{\mathrm{All}} - t_q^{\mathrm{MPB}}$。閾値 $-10.5, -11.5$ の感度も検証。
- **見かけの若返り（Rejuvenation）**：$\log\mathrm{sSFR}$ が一度連続して $\ge 0.5\,$Gyr 以上 $-11$ 未満（静穏）になった後、再び $-10.5$ 以上に回復し $\ge 0.3\,$Gyr 以上持続したイベントと定義（および閾値感度チェック）。MPB と All-Branch の $2 \times 2$ 混同行列から偽陽性率（見かけの若返り）と偽陰性率（見逃し）を算出。

---

## 4. 実験・検証手順

1. **Step 1（完了）**：プロジェクト構造と本計画書の整備。
2. **Step 2（Q1 粒子クロスチェック）**：`scripts/01_validate_particle_vs_tree.py` を作成・実行し、`GalaxyUnmixing` 422 銀河で Particle SFH・All-Branch SFH・MPB SFH の 3 者比較を実施。
3. **Step 3（代表標本ツリー抽出）**：`scripts/02_fetch_representative_trees.py` を作成・実行し、TNG100-1 (`snap=99`, 3,271 銀河) と TNG300-1 (`snap=99`, 160 銀河) のフル SubLink ツリーから MPB・All-Branch SFH 配列を並列取得してコンパクトな SQLite・NPZ・Parquet に確定保存。
4. **Step 4（Q2 統計集計）**：`scripts/03_analyze_divergence.py` で質量帯・中心/衛星・ex-situ 代理指標・合体履歴別のズレ（$\Delta t_{50}, \Delta t_{90}, \Delta \bar{t}_{\mathrm{age}}, W_1, \Delta t_q$、若返り偽検出率、閾値感度）を集計。
5. **Step 5（Q3 観測量 5 階層からの乖離リスク予測）**：`scripts/04_predict_divergence.py` で L0〜L4 の入れ子特徴量から HistGradientBoosting（分位点回帰＋分類）および Ridge/Logistic 基準モデルを `train` で学習、`val` でハイパーパラメータ・較正（Platt/Isotonic）を確認し、凍結 `test`（481 銀河）で 1 回のみ最終評価（2,000 回 FoF 群ブートストラップ）。
6. **Step 6（Q4 TNG300-1 ゼロショット転移）**：`scripts/05_eval_tng300.py` で TNG300-1 160 銀河の統計集計および L1/L2 モデルのゼロショット転移評価を実施。
7. **Step 7（図表・最終報告）**：`scripts/06_make_figures.py` で `科学論文の図作成ガイド.md` に準拠した論文品質図表（PDF + PNG）を作成し、`results/SUMMARY_REPORT.md` に全数値・再現手順・限界をまとめる。
