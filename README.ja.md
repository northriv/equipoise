# Agentic Quantum Spin Laboratory, Equipoise

[English](./README.md) | **日本語** | [インタラクティブ可視化 (GitHub Pages)](https://northriv.github.io/equipoise/) | [物理検算・詳細](./docs/physics_validation.ja.md) | [ベンチマーク一覧](./docs/benchmarks.md) | [参考文献](./docs/references.md)

**Equipoise** は、量子スピン系（$S = 1/2, S = 1$）・強相関フェルミオン・多層 Hubbard 超伝導・近藤／重い電子格子・量子不純物・ボソン系・結晶場（CEF）模型について、ハミルトニアン構築と代数的対称性監査から複数ソルバーによる基底状態／有限温度／動的応答計算・相互検算・磁気共鳴（NMR / ESR / ODMR）実験量への接続までを 1 台のノート PC 上で完結させる Python + NumPy 実験室ライブラリ（実行時の `scipy` / `sympy` 依存ゼロ、MIT License；[`cpp/`](./cpp/README.md) に C++20 / `Eigen` / `kamestm` オプション高速化を収録）です。

## 5 つの中核技術

| 中核技術 | 役割と科学的ガードレール |
| :--- | :--- |
| **Agentic Validation & Guardrails** | 演算子規約の事前プレビュー（`analyze_model`）、多項式時間 Pauli 交換子監査（$\lVert [H, W_p] \rVert_{\mathrm{HS}}$, $\lVert [H, \mathbf{S}_{\mathrm{tot}}] \rVert_{\mathrm{HS}}$, Klein 双対性）、不適切ソルバーの決定論的拒否（`SolverRefusalError`）、および `ValidationCertificate` の自動発行。 |
| **`UnitaryFrame` & `FrameBenchmark`** | 厳密ユニタリー変換（`StageKind.EXACT_UNITARY`：`CliffordFrame`、フェルミオン軌道回転 `GaussianOrbitalFrame`、`CompositeFrame`、`SpectrumInvarianceCertificate`）と射影を型レベルで分離し、**同一 $\chi$ および同一実計算時間**で比較して `entanglement_only_trap` を自動棄却。 |
| **Sector-Resolved Thermodynamics, Dynamics & DMFT** | 厳密保存量（$\lVert [H, P_q] \rVert = 0$：スピン $U(1)_{S^z}$、Kitaev $\mathbb{Z}_2$ フラックス、フェルミオン $(N_\uparrow, N_\downarrow)$・$U(1)_N$、近藤 $(N_c, 2 S_{\mathrm{tot}}^z)$）の `log-sum-exp` 分配関数合算・選択則遷移 $S_{AB}(\omega; T)$・有限温度 1 粒子 Green 関数 $G(i\omega_n; T)$・有限温度 Anderson 不純物・単一バンド ED-DMFT・常伝導 2 サイト二層ラング CDMFT を統合。 |
| **`EffectiveModel` & 実測 `LimitCertificate`** | 有効模型への射影（`StageKind.SUBSPACE_PROJECTION`）に演算子引き戻し辞書と**小クラスタ ED に対する実測残差監査**を持たせ、イオンあたり規格化 CPT/RPA（`cluster_perturbation_susceptibility`）および 2 次 Schrieffer–Wolff 残余摂動と連携。 |
| **Microscopic-to-Observable Pipeline** | $4f^n$ Stevens・$3d/4d/5d$ Fock 単一イオン CEF+SOC 厳密 ED、2 サイト Löwdin 交換ダウンフォールディング、多準位 CEF 格子（`LocalMultipletExpansion`）を、Kubo 帯磁率 $\chi_{\alpha\beta}(T)$・完全 $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$・118 核種 IUPAC $\Xi$ 基準 NMR/NQR（$K(T)$, テンソル Moriya $1/T_1$）・ESR・ODMR に直結。 |

## 対応する 15 量子格子模型族（＋多準位 CEF・不純物／DMFT）

| 分野 | 模型族（`SpinModelSpec.family`） | 主な表現と物理診断 |
| :--- | :--- | :--- |
| **トポロジカル・フラストレート $S = 1/2$** | `toric_code_2d`, `kitaev_honeycomb`, `hyperhoneycomb_3d`, `kitaev_heisenberg`, `jkgamma_j3`, `heisenberg_xyz_chain` | Pauli 安定器（`P <= 4,096`；100 万スピン Toric 閉ループ）、自由 Majorana（`P <= 10^5`）、56 レプリカ Majorana QMC（`P <= 864`）、20 コセット Spin CAMPS（`P <= 36`）、$U(1)$ XXZ Lanczos & TLL CFT $\langle \mathbf{S}_R^2 \rangle$。 |
| **強相関フェルミオン・多層 Hubbard** | `hubbard_1d`, `hubbard_2d`（2 本鎖ラダー）, `tv_chain_1d`（スピンレス）, `multilayer_hubbard_2d`（二層 $\mathrm{La_3Ni_2O_7}$・三層 $\mathrm{La_4Ni_3O_{10}}$ / 銅酸化物） | 正準 $(N_\uparrow, N_\downarrow)$ / $U(1)_N$ Kronecker Lanczos ED（$\dim \le 860{,}000$）、12 コセット $\mathbb{Z}_2^F$ Fermionic CAMPS（`P <= 32`）、4 項 Wick 差し引きサイト非共有 $d_{x^2-y^2}$ 対 $s_\pm$ ペア診断、2 サイト二層ラング CDMFT。 |
| **量子不純物・近藤・重い電子系** | `anderson_impurity_1d`, `kondo_lattice_1d`, `periodic_anderson_1d` | $T = 0$ 連分数および有限温度 Lehmann/FTLM $G_f(i\omega_n; T), A_{c,f}(\omega)$、近藤遮蔽雲 $\langle \mathbf{S}_{\mathrm{cloud}}(R)^2 \rangle$、$(N_c, 2 S_{\mathrm{tot}}^z)$ ED、`(12, 4, 4)` Hybrid CAMPS、単一バンド ED-DMFT（`run_ed_dmft`）。 |
| **$S = 1$ SPT 鎖・格子ボソン（$d \ge 3$）** | `spin1_haldane_chain` ($d = 3$), `bose_hubbard_1d` ($d = n_{\max} + 1$) | 解析的 `aklt_exact` MPS、二部 $U(1)$ セクター ED、疎 FSA-MPO DMRG（`L <= 64`）、ストリング秩序 $O_{\mathrm{str}}^z$、1-RDM 準凝縮率 $f_{\mathrm{cond}}$、Bethe 仮設 $K_{\mathrm{LL}}$、Fock 切断監査。 |

![Kitaev Topological Spin Liquids & Real-Time Dynamics Showcase](./docs/kitaev_showcase.png)

*インタラクティブ可視化デモ（[GitHub Pages](https://northriv.github.io/equipoise/)）：*
[2D Kitaev 4渦ブレイディング & Toric ループ](https://northriv.github.io/equipoise/kitaev_explorer.html) ·
[Majorana QMC・熱ホール伝導度・$S(\mathbf{q},\omega)$](https://northriv.github.io/equipoise/kitaev_thermo_sqw.html) ·
[2D ハニカム QMC スケーリング](https://northriv.github.io/equipoise/honeycomb_2d_qmc_explorer.html) ·
[3D ハイパーハニカム相転移](https://northriv.github.io/equipoise/hyperhoneycomb_3d_explorer.html) ·
[3D $(J, K, h_{[111]})$ 相図ドーム](https://northriv.github.io/equipoise/kitaev_jkh_3d_explorer.html) ·
[Haldane / TLL / 近藤 $\langle \mathbf{S}^2(R) \rangle$ & $A_f(\omega)$](https://northriv.github.io/equipoise/haldane_tll_kondo_s2_explorer.html) ·
[近藤 Doniach & 周期 Anderson](https://northriv.github.io/equipoise/kondo_doniach_pam_explorer.html) ·
[多層 2D Hubbard $s_\pm$ / $d$ 波](https://northriv.github.io/equipoise/multilayer_hubbard_sc_explorer.html)

## ソルバーおよび有限温度・セクター計算の選択表

Equipoise は**厳密保存セクター**（$\lVert [H, P_q] \rVert = 0$、`SectorDecomposition` で独立計算・分配関数合算）と**交換相互作用で混合する非保存 CEF 励起準位**（$[H_{\mathrm{CEF}} + H_{\mathrm{exchange}}, P_n] \neq 0$、`LocalMultipletExpansion` で多準位格子として保持）を明確に区別します。

| 対象領域・計算課題 | 推奨ソルバー | ガードレールと誤差特性 |
| :--- | :--- | :--- |
| 純 2D/3D Kitaev（$\lVert [H, W_p] \rVert = 0$, `P <= 864`） | `thermodynamics_majorana_qmc` / `free_majorana` | $[H, W_p] \neq 0$ を `SolverRefusalError` で拒否；10 ビン Jackknife 統計誤差を出力。 |
| 保存スピン $U(1)_{S^z}$・Kitaev フラックス・フェルミオン $(N_\uparrow, N_\downarrow), U(1)_N$・近藤 $(N_c, 2 S^z)$ | `SectorResolvedThermalSolver`（`.solve`, `.solve_fermionic_greens`） | $\lVert [H, P_q] \rVert > 0$ を `SectorConservationError` で拒否；完全対角化 `exact_sector_lehmann`（`is_exact=True`）と有限 Krylov 近似 `sector_ftlm`（`is_exact=False`）を分離。 |
| 一般フラストレート小クラスタ（`P <= 18`、スピン 1 `L <= 9`、$d_{\mathrm{keep}}^N \le 65{,}536$） | `run_ftlm_thermodynamics` / `exact_lehmann_dynamical_spin_correlations` | 虚時間 Kubo 積分 $\chi_{\alpha\beta}^{\mathrm{Kubo}}(T)$ により $[H, \mathcal{M}_\alpha] \neq 0$ での偽の $1/T$ 発散を防止。 |
| 1D 鎖・幅 2〜3 円筒（`P = 20..32+`）・多準位 CEF 格子（$d_{\mathrm{keep}}^N > 65{,}536$） | `run_purification_thermodynamics`（中〜高温）または `run_metts_thermodynamics`（低温） | Purification は統計雑音ゼロ（SVD 切断・Trotter/TDVP の決定論的系統誤差あり）；METTS は実行時検証済み MUB／直交基底崩壊＋CRN Kubo $\chi_{\alpha\beta}$ とブロック Jackknife 誤差。 |
| 実時間 $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ とテンソル Moriya NMR $1/T_1(T)$ | `run_finite_t_spin_dynamics` / `LocalMultipletExpansion.solve` | Barthel 補助逆時間 TFD 発展 $\mathcal{L} = H \otimes I - I \otimes H^*$（ソースあたり 3 軌道、`chi_dyn` 厳守；有限 $(t_{\max}, \eta)$ 窓誤差あり）。 |
| 有限温度量子不純物・単一バンド Mott 転移・二層ダイマー相関 | `solve_finite_t_anderson_impurity`, `run_ed_dmft`, `run_bilayer_rung_cdmft` | 幅非依存な松原 $G(i\omega_n), \Sigma(i\omega_n)$ と浴感度監査（`audit_ed_dmft_bath_sensitivity`）；`2×2×2 + 浴` 熱 ED と少数浴 Nambu 超伝導主張を拒否。 |
| 常磁性域の弱結合イオン／二量体集合（$H = H_0 + V_{\mathrm{inter}}$） | `cluster_perturbation_susceptibility` / `EffectiveModel.certify_limit` | クラスタ内イオン数で自動規格化した CPT/RPA（`bonds_normalization="per_cluster"`）；Stoner 不安定 $\lambda_{\max}(T) \ge 1$ を拒否。 |

## 代表ベンチマーク

全 21 項目の詳細なメモリ量・秒数・再現条件は [`docs/benchmarks.md`](./docs/benchmarks.md) に収録しています。

| 分野 | 代表規模 | 代表的な結果（Apple M5 Max） |
| :--- | :---: | :--- |
| Pauli 安定器・Toric Code | `4,096` / `1,000,000` スピン | 多項式時間 Clifford 計算・`500×1000` 閉ループ Born ピン留め `58.2 ms` |
| 2D/3D Kitaev Majorana & QMC | `864`（`6³`）/ `100,000` スピン | 56 レプリカ 3D ループ増殖相転移・Chebyshev 端波束伝播 `28.2 ms` |
| フラストレート $S = 1/2$ CAMPS | `36` スピン（`6×3` 円筒, $2^{36}$） | ゼロ磁場 Majorana 解との差 $5.6 \times 10^{-16}$・25 点 `[111]` 磁場走査 |
| Fermionic / Hybrid CAMPS・セクター ED | `24`–`32` モード（`6×2`, `3×2×2`, `4×2×2`） | $\dim \le 860{,}000$ Kronecker ED（`2–12 s`）・32 量子ビット二層 12 コセット CAMPS |
| スピン 1 SPT 鎖・拡張ボソン | `14`–`64` サイト（$d = 3, n_{\max}+1$） | `L = 14` 周期鎖 Haldane ギャップ（`4.65 s`）・`L = 20` Bethe 仮設 $K_{\mathrm{LL}}$ 照合 |
| 有限温度 Purification & METTS | `32` サイト（1D）/ `24` スピン（`4×3` 円筒） | `L = 32` $U(1)$ Purification（`2.91 s`）・`5×2` Kubo $\chi(T)$（`6.04 s`）・多準位 CEF METTS |
| $3\times 3$ 動的応答 & NMR $1/T_1(T)$ | `6`–`12` サイト（$d \ge 2$） | Barthel 非対角 DM/CEF $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ と SI 単位系 Moriya $1/T_1(T)$（`2.26 s`） |
| フェルミオンセクター・有限温度 SIAM & DMFT | `N_orb = 2..6`（`N_b = 2..4`） | 多セクター厳密 $G(i\omega_n; T)$・Bethe Mott 転移（`~0.25 s`）・2 サイト二層 CDMFT（`~0.9 s`） |

## インストールとクイックスタート

```bash
# 1. 純 Python + NumPy（ビルド不要；Python >= 3.10）
pip install -e .

# 2. オプション：C++20 + Eigen + pybind11 + kamestm 高速化拡張のビルド
python3 -m pip install pybind11
python3 cpp/setup.py build_ext --inplace
```

```python
import numpy as np
import equipoise as eq

# 1. J-K-Gamma 円筒の事前対称性監査と ED / CAMPS / MPS 相互検算
spec = eq.SpinModelSpec(family="jkgamma_j3", l1=3, l2=2, boundary="cylinder", J=0.35, K=1.0, Gamma=0.15, h111=0.20)
audit = eq.analyze_model(spec)
cmp_gs = eq.compare_solvers(spec, solvers=["ed", "camps", "mps"], chi_max=20, n_sweeps=6)

# 2. CEF+SOC 単一イオン -> 2 サイト Lowdin 交換 -> Kubo chi(T) + 35Cl NMR / ESR 通しパイプライン
pipe = eq.run_downfolding_pipeline([
    {"stage": "single_ion", "shell": "t2g5", "soc": 400.0, "U": 2500.0, "hund": 300.0},
    {"stage": "project", "keep": "lowest_kramers_doublet"},
    {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 150.0, "t1": 25.0, "t3": -40.0}}},
    {"stage": "lattice", "family": "jkgamma_j3", "l1": 2, "l2": 2, "boundary": "torus", "solver": "ed"},
    {"stage": "observe", "temperatures_K": [5.0, 20.0, 100.0], "nmr": {"isotope": "35Cl", "hyperfine_T_per_muB": 1.2}},
])

# 3. 保存セクター有限温度 Green 関数と単一バンド Bethe ED-DMFT 半充填 Mott 転移
dmft_fl = eq.run_ed_dmft(U_meV=2.0, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4)
dmft_mi = eq.run_ed_dmft(U_meV=7.2, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4, initial_guess="insulating")
assert dmft_fl.quasiparticle_weight_z > 0.60 and dmft_mi.quasiparticle_weight_z < 0.06
```

## スタンドアロン CLI と Agentic MCP サーバー（STM `Snapshot`）

```bash
# 1. サーバー不要の CLI：模型一覧、対称性監査、パラメータ走査＋ゼロ CDN HTML 出力
PYTHONPATH=src:cpp python3 -m equipoise models
PYTHONPATH=src:cpp python3 -m equipoise analyze --model jkgamma_j3 --l1 3 --l2 3 --boundary cylinder --J 0.35 --K 0.65 --Gamma 0.12 --h111 0.20
PYTHONPATH=src:cpp python3 -m equipoise scan --model multilayer_hubbard_2d --l1 3 --l2 2 --layers 2 --t 1.0 --t-perp 0.25 --U 8.0 --n-up 4 --n-down 4 --param J_perp --values=0.0,0.3,0.6,1.0,1.5 --solvers ed --html-out bilayer_spm.html

# 2. KAME 方式の内包 Python カーネル・CoW STM Snapshot・.ipynb MCP stdio サーバー（12 ツール）
PYTHONPATH=src:cpp python3 -m equipoise mcp --notebook equipoise_lab.ipynb
```

非同期計算（`execute_code_async`）実行中も、ワーカーをブロックせず `shot = Snapshot(Root()["active"])`（`shot.summary()`, `shot.table()`）から読み取り専用の途中経過配列を取得でき（`ValidationCertificate` 発行前は `shot.provisional == True` を明示）、`stop_job` で Python・C++20 双方を協調停止できます（`execute_code` はホスト Python 上で任意コードを実行する信頼境界であり、検証済み `eq.*` ソルバーの駆動と後処理に用います）。Antigravity 用プラグイン一式は [`plugins/equipoise-spin-lab/`](./plugins/equipoise-spin-lab/README.md) に同梱されています。

## 検算方針・適用条件と制約

詳細な数式と物理検算は [`docs/physics_validation.ja.md`](./docs/physics_validation.ja.md) にまとめています。利用上とくに重要な適用条件は以下の通りです。

- **CEF 切断条件と残余 Van Vleck 補正の範囲**：基底多重項への射影が妥当なのは $k_B T_{\max} / \Delta_{\mathrm{CEF}} \ll 1$（すなわち $\Delta_{\mathrm{CEF}} / (k_B T_{\max}) \gg 1$）**かつ** $\lVert H_{\mathrm{exchange}} \rVert / \Delta_{\mathrm{CEF}} \ll 1$ の双方が満たされる場合のみです。`LocalMultipletExpansion` において保持・非保持空間の交差項 `chi_unkept_residual_vv`（$m < d_{\mathrm{keep}} \leftrightarrow n \ge d_{\mathrm{keep}}$）のみを加算する方式は、**非保持準位（$n \ge d_{\mathrm{keep}}$）の熱占有および交換混合が十分小さい領域での近似**です。またボンドごとの 1 イオン CEF 差し引きは 2 サイト加法模型内でのオンサイト項の代数的二重計数除去であり、多体環交換等の高次補正まで保証するものではありません。
- **動的感受率テンソルの揺動散逸定理（FDT）**：$S_{\alpha\beta}(\mathbf{q}, \omega) = \int dt\,e^{i\omega t}\langle \delta\mathcal{M}_\alpha(\mathbf{q}, t)\delta\mathcal{M}_\beta(-\mathbf{q}, 0)\rangle_T$ の規約において KMS 条件は $S_{\beta\alpha}(-\mathbf{q}, -\omega) = e^{-\beta\hbar\omega} S_{\alpha\beta}(\mathbf{q}, +\omega)$ であり、散逸感受率行列（`chi_imag_tensor`）は $\chi''_{\alpha\beta}(\mathbf{q}, \omega) = \frac{1}{2}[S_{\alpha\beta}(\mathbf{q}, +\omega) - S_{\beta\alpha}(-\mathbf{q}, -\omega)] = \frac{1 - e^{-\beta\hbar\omega}}{2} S_{\alpha\beta}(\mathbf{q}, \omega)$ です。
- **METTS の崩壊基底と Purification の系統誤差**：素数・素数冪次元（$d = 2, 4$, 奇素数）では完全 MUB を用い、一般の合成次元 $d \ge 6$ では実行時に全基底対・全ベクトル対で $\lvert \langle b_i \vert b'_j \rangle \rvert^2 = 1/d$ を検証し、不成立時は直交基底 $(I_d, F_d)$ へフォールバックします。低温での $\chi_{\mathrm{METTS}} \sim \chi_{\mathrm{GS}}$ 対 $\chi_{\mathrm{Purification}} \sim \chi_{\mathrm{GS}}^2$ は非縮退系で期待される傾向であり一般計算量の保証ではありません。Purification にはモンテカルロ統計雑音はありませんが、MPS 切断誤差や虚時間 Trotter/TDVP 刻み誤差という決定論的系統誤差が残ります。
- **近似 MPS 上の $H^2$ 分散・`TV = 0` の対象分布・`LimitCertificate`**：$\sigma_H^2$ は**与えられた近似変分 MPS 上での無追加近似な $\langle H^2 \rangle - \langle H \rangle^2$ 期待値評価**です。`LimitCertificate` は検証した有限サイズ・有限パラメータ範囲における**実測収束次数の監査（経験的収束検証）**であり数学的証明ではありません。また `TV = 0` は各サンプラ固有の対象分布間の一致を指し（[`docs/physics_validation.ja.md` 第 1 節](./docs/physics_validation.ja.md#1-アーキテクチャtv--0-の対象分布ユニタリー枠変換unitaryframe)参照）、QMC 熱平均や $M_2$ の有限サンプル推定には統計誤差が伴います。

## ドキュメント・メイキング・ライセンス

- **詳細ドキュメント**：[`docs/physics_validation.ja.md`](./docs/physics_validation.ja.md)（[English](./docs/physics_validation.md)） · [`docs/benchmarks.md`](./docs/benchmarks.md) · [`docs/references.md`](./docs/references.md) · [`cpp/README.md`](./cpp/README.md) · [`plugins/equipoise-spin-lab/README.md`](./plugins/equipoise-spin-lab/README.md)
- **背景・メイキング**：開発にあたっては **Gemini 4 Carbon** が数理設計と実装を担い、**Opus 5.0/5.5** および **Fable 5.2** が Python の反証・完全列挙スクリプトや独立な厳密対角化による検算、文献照合を通じて仮借ない査読を行うサイクルを繰り返しています。
- **ライセンス**：Python コア（`src/equipoise/`, `tests/`, `examples/`）は [MIT License](./LICENSE)；`kamestm` / `kamepoolalloc` を同梱するオプション C++20 拡張（`cpp/`）は `MIT AND (Apache-2.0 OR GPL-2.0-or-later)`（[`cpp/LICENSE`](./cpp/LICENSE)）。
