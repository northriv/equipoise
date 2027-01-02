# Agentic Quantum Spin Laboratory, Equipoise

[English](./README.md) | **日本語** | [インタラクティブ可視化 (GitHub Pages)](https://northriv.github.io/equipoise/) | [物理検算・詳細](./docs/physics_validation.ja.md) | [ベンチマーク一覧 (English)](./docs/benchmarks.md) | [参考文献 (English)](./docs/references.md)

**Equipoise** は、研究者・学生・LLM エージェントが量子スピン（$S = 1/2$ および $S = 1$）、強相関フェルミオン・多層（2層／3層）2次元 Hubbard / Hubbard–Heisenberg 超伝導（層内 $d_{x^2-y^2}$ 波 vs 層間シングレット $s_\pm$ 波・加圧ニッケル酸化物 $\mathrm{La_3Ni_2O_7}$ / $\mathrm{La_4Ni_3O_{10}}$ 型 $J_\perp$ 機構・3層内外層自己ドーピング）・近藤格子／重い電子系（Doniach RKKY–近藤競合・周期 Anderson 混成ギャップ）・磁性／非磁性不純物（単一不純物 Anderson / Kondo 模型・格子空孔・ED-DMFT / 二層ラング CDMFT）・格子ボソン（超流動–Mott 転移・Bosonization）・結晶場（CEF+SOC から NMR / ESR / ODMR 実験量まで）模型のハミルトニアン構築から対称性診断、複数ソルバーによる基底状態／有限温度／動的応答計算・相互検算、可視化までを一貫実行できる軽量な Python + NumPy 実験環境（実行時の `scipy` / `sympy` 依存ゼロ、MIT License；[`cpp/`](./cpp/README.md) にオプション C++20 / NEON / `kamestm` 高速化カーネル同梱）です。大規模クラスター向けの最速専用ソルバーを目指すのではなく、**Agentic AI との親和性**と**一般的なノート PC で数ミリ秒〜数時間程度で完結する計算規模**の 2点を核に設計されています：

- **Agent 親和性と代数的ガードレール（多体ソルバー本体を LLM にスクラッチ実装させない 2層設計）**: 宣言的模型仕様（`SpinModelSpec`）から Pauli 文字列ハミルトニアンを構築し、演算子規約・単位系・曖昧になりやすい条件の事前明示（`hamiltonian_preview` / `assumption_checklist`）、多項式時間の厳密交換関係・対称性診断（$\lVert [H, W_p] \rVert_{\mathrm{HS}}$、4副格子 Klein 双対性、クラマース縮退）、および登録済み適用条件に基づく不適切ソルバーの拒否（`SolverRefusalError`）を経て、**ED ↔ CAMPS ↔ 自由 Majorana / 符号問題なし Majorana & Directed-Loop SSE QMC / パウリ安定器 / 有限温度 Kubo・保存セクターソルバー**を同一模型定義上で横断比較し、近似 MPS 上のエネルギー分散 $\sigma_H^2 / P^2$・統計誤差・有限サイズ制約・乱数シードを記録した検算証明書（`ValidationCertificate`）と CDN 不要のインタラクティブ HTML を出力します（`stdio` MCP サーバーとサーバー不要の通常 CLI に両対応。なお KAME 方式の MCP `execute_code`／`.ipynb` ノートブック層は、これら検証済みソルバーのオーケストレーション・実行中 CoW `Snapshot` の途中診断・後処理プロットのためにホスト Python を実行する層であり、物理的妥当性の保証は `provisional == False` かつ `ValidationCertificate` 発行済みのソルバー出力に対してのみ与えられます）。
- **ノート PC 1台（数ミリ秒〜2時間程度）で完結する実用スケール**: 既知の可解なゲージ・安定器構造や `UnitaryFrame` エンタングルメント・軌道分離（[物理検算・詳細](./docs/physics_validation.ja.md)）を適材適所で切り替えることで、対話的な対称性確認・小クラスタ相互検算（`P <= 18`）は**数ミリ秒〜数秒**、`3,757` ボクセルの直交3次元相図（`99.3 min`）・`36` スピン（$\dim = 2^{36}$）磁場スキャン（`117.7 min`）・`864` スピン 56温度レプリカ 3D Majorana QMC（`103.9 min`）といった相図・有限サイズスケーリング計算も**一般的なノート PC 上の数十分〜2時間程度**で再現できます（一様離散 Clifford 群サンプリングや `1,000,000` スピン Toric Code 閉ループ計算基底 Born ピン留めも同一基盤に統合）。

## 5 つの中核技術

| 中核技術 | 役割と科学的ガードレール |
| :--- | :--- |
| **Agentic Validation & Guardrails** | 演算子規約の事前プレビュー（`analyze_model`）、多項式時間 Pauli 交換子監査（$\lVert [H, W_p] \rVert_{\mathrm{HS}}$, $\lVert [H, \mathbf{S}_{\mathrm{tot}}] \rVert_{\mathrm{HS}}$, Klein 双対性）、不適切ソルバーの決定論的拒否（`SolverRefusalError`）、および `ValidationCertificate` の自動発行。 |
| **`UnitaryFrame` & `FrameBenchmark`** | 厳密ユニタリー変換（`StageKind.EXACT_UNITARY`：`CliffordFrame`、フェルミオン軌道回転 `GaussianOrbitalFrame`、`CompositeFrame`、`SpectrumInvarianceCertificate`）と射影を型レベルで分離し、**同一 $\chi$ および同一実計算時間**で比較して `entanglement_only_trap` を自動棄却。 |
| **保存セクター & 自動既約表現縮約（`SymmetryReducedSolver`）** | 厳密保存量（$\lVert [H, P_q] \rVert = 0$：スピン $U(1)_{S^z}$、$[P_q, U_g] = 0$ 安定化監査付き任意傾斜軸 $U(1)_{\hat{\mathbf{n}}}$、最高ウェイト Wigner–Eckart $SU(2)$、Bravais 並進群、射影因子系監査付き結合スピン空間群 $J_{g(i)g(j)} = R_g J_{ij} R_g^T$、項別 GF(2) Kitaev $\mathbb{Z}_2$ フラックス、フェルミオン $(N_\uparrow, N_\downarrow)$・近藤 $(N_c, 2 S_{\mathrm{tot}}^z)$）の `log-sum-exp` 分配関数合算・選択則 $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$・INS・Moriya $1/T_1$・有限温度 $G(i\omega_n; T)$・ED-DMFT／2 サイト二層 CDMFT を統合。 |
| **`EffectiveModel` & 実測 `LimitCertificate`** | 有効模型への射影（`StageKind.SUBSPACE_PROJECTION`）に演算子引き戻し辞書と**小クラスタ ED に対する実測残差監査**を持たせ、イオンあたり規格化 CPT/RPA（`cluster_perturbation_susceptibility`）および 2 次 Schrieffer–Wolff 残余摂動と連携。 |
| **Microscopic-to-Observable & 第一原理（`CIF`/`QE`/`Wannier90`/`GIPAW`）統合** | 結晶 `.cif`（`parse_cif_structure`、結晶直交軸を回転させない原始胞縮約、`export_qe_pw_input`）・Quantum ESPRESSO `pw.x`・Wannier90 `_hr.dat`（$t_{mn}(\mathbf{R})$ と 4 添字 $U_{mnpq}$ ゲージ変換）・QE-GIPAW（$V_n^{\mathrm{EFG}} \to C_Q, \nu_Q, \eta_Q$；遮蔽 $\boldsymbol{\sigma}_n \to K_{\mathrm{chem}}$；`include_core_relax` 対応 $3\times 3$ 超微細 $A_{ni}$）・`TB2J`・QE `ph.x` の $\Gamma$ 点 DFPT（`parse_qe_fildyn` → `analyze_gamma_dielectric`：$\varepsilon_\infty$、Born $Z^*$、因子群の既約表現と IR／Raman 活性つきの TO モード、$\Phi^+$ と照合したモード分解 $\varepsilon_0$、電場によるイオン変位。変位から重ね合わせモデルの結晶場 Stark 演算子を作り（`fit_superposition_cef` → `stark_operators_from_displacements`）、その静的分極率は `static_operator_susceptibility` で求める；$\varepsilon_0$ は異方的 eFNV 補正にそのまま渡せる；対称性で許される物性テンソルは `invariant_tensor_basis`）・$4f^n$ Stevens／$3d\text{–}5d$ Fock CEF+SOC ED・2 サイト Löwdin $J_{ij} \in \mathbb{R}^{3\times 3}$（$9 = 1 + 5 + 3$, 局所座標系 $R_i \in SO(3)$）を、Kubo 帯磁率 $\chi_{\alpha\beta}(T)$・完全 $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$・118 核種 IUPAC $\Xi$ 基準 NMR/NQR（$K(T)$, テンソル Moriya $1/T_1$）・ESR・ODMR に直結（`AbInitioMaterialModel`）。 |

## 対応する 21 量子格子模型族（＋多準位 CEF・不純物／DMFT）

| 分野 | 模型族（`SpinModelSpec.family`） | 主な表現と物理診断 |
| :--- | :--- | :--- |
| **トポロジカル・フラストレート $S = 1/2$** | `toric_code_2d`, `kitaev_honeycomb`, `hyperhoneycomb_3d`, `kitaev_heisenberg`, `jkgamma_j3`, `heisenberg_xyz_chain`, `triangular_2d`, `kagome_2d`, `shastry_sutherland_2d`, `custom_spin_lattice`（`CrystalSpinGraph`：任意 1D/2D/3D Bravais 単位胞・$3\times 3$ ボンドグラフ＋RCM 1D 配列最適化；$J_1$–$J_2$ 正方・$z = 5$ Maple-Leaf・呼吸カゴメ／3D パイロクロア等） | Pauli 安定器（`P <= 4,096`；100 万スピン Toric 閉ループ）、自由 Majorana（`P <= 10^5`）、56 レプリカ Majorana QMC（`P <= 864`）、20 コセット Spin CAMPS（`P <= 36`；SS 直交ダイマーの $\chi = 1$ 分離）、$U(1)_{S^z}$ 下側凸包磁化プラトー（`P <= 36`）、OYA 整合監査、超格子 NMR 線分裂。 |
| **強相関フェルミオン・多層 Hubbard & 二重占有禁止 `t-J`** | `hubbard_1d`, `hubbard_2d`（2 本鎖ラダー）, `tv_chain_1d`（スピンレス）, `multilayer_hubbard_2d`（二層 $\mathrm{La_3Ni_2O_7}$・三層 $\mathrm{La_4Ni_3O_{10}}$ / 銅酸化物）, `tj_lattice`（`TJLatticeModel`：$d = 3$ 二重占有禁止 1D/2D/二層/三層 `t-t_⊥-J-J_⊥`＋オプション $O(t^2/U)$ 3 サイト相関ホッピング）, `custom_fermion_lattice`（`FermionGraphModel`：任意グラフ、Hund スピン交換 $J_{\mathrm{hund}} \mathbf{S}_a \cdot \mathbf{S}_b$ およびペアホッピング込み回転不変 Kanamori `kanamori_J_H`） | 正準 $(N_\uparrow, N_\downarrow)$ / $U(1)_N$ BLAS-Kronecker Lanczos ED（$\dim \le 860{,}000$）および Combinadic `(D_occ, D_spin)` $d = 3$ `t-J` ED（`4×4` & `4×2×2` 2 正孔 $\dim = 411{,}840$ を `< 1 s`、C++20 `0-ULP`）、12 コセット $\mathbb{Z}_2^F$ Fermionic CAMPS（`P <= 32`）および実数値 Graded-JW $d = 3$ FSA-MPO DMRG（`N <= 64`）、4 項 Wick 差し引きサイト非共有 $d_{x^2-y^2}$ 対 $s_\pm$ ペア診断・2 正孔ペア束縛エネルギー、Mott `1 - x` / `2x` 重み移動、有限温度多セクター $G_{ab}(i\omega_n; T)$、2 サイト二層ラング CDMFT。 |
| **量子不純物・近藤・重い電子系** | `anderson_impurity_1d`, `kondo_lattice_1d`, `periodic_anderson_1d` | $T = 0$ 連分数および有限温度 Lehmann/FTLM $G_f(i\omega_n; T), A_{c,f}(\omega)$、近藤遮蔽雲 $\langle \mathbf{S}_{\mathrm{cloud}}(R)^2 \rangle$、$(N_c, 2 S_{\mathrm{tot}}^z)$ ED、`(12, 4, 4)` Hybrid CAMPS、単一バンド ED-DMFT（`run_ed_dmft`）。 |
| **$S = 1$ SPT 鎖・格子ボソン（$d \ge 3$）** | `spin1_haldane_chain` ($d = 3$), `bose_hubbard_1d` ($d = n_{\max} + 1$) | 解析的 `aklt_exact` MPS、二部 $U(1)$ セクター ED、疎 FSA-MPO DMRG（`L <= 64`）、ストリング秩序 $O_{\mathrm{str}}^z$、1-RDM 準凝縮率 $f_{\mathrm{cond}}$、Bethe 仮説 $K_{\mathrm{LL}}$、Fock 切断監査。 |

![Kitaev トポロジカル・スピン液体と実時間ダイナミクスの数値検証](./docs/kitaev_showcase.png)

*インタラクティブ表示: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_explorer.html)（[ソース `./docs/kitaev_explorer.html`](./docs/kitaev_explorer.html)）— 4渦 Kato 非可換ブレイディング・カイラル端波束空孔迂回・Toric Code 閉ループ Born pinning*

![Kitaev ハニカム模型の有限温度 Majorana QMC 熱力学・半整数熱ホール伝導率・動的スピン構造因子](./docs/kitaev_thermodynamics_sqw.png)

*インタラクティブ表示: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_thermo_sqw.html)（[ソース `./docs/kitaev_thermo_sqw.html`](./docs/kitaev_thermo_sqw.html)）— Majorana QMC 分数化エントロピー・半整数熱ホール伝導率・動的スピン構造因子*

![2D Kitaev ハニカム模型の有限温度クロスオーバー収束と有限サイズスケーリング](./docs/honeycomb_2d_qmc.png)

*インタラクティブ表示: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/honeycomb_2d_qmc_explorer.html)（[ソース `./docs/honeycomb_2d_qmc_explorer.html`](./docs/honeycomb_2d_qmc_explorer.html)）— 2D ハニカム Majorana QMC 有限サイズスケーリング（`8²`–`16²`, 56温度レプリカ）*

![3D ハイパーハニカム (10,3)b Kitaev スピン液体の有限温度トポロジカル相転移と有限サイズスケーリング](./docs/hyperhoneycomb_3d_qmc.png)

*インタラクティブ表示: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/hyperhoneycomb_3d_explorer.html)（[ソース `./docs/hyperhoneycomb_3d_explorer.html`](./docs/hyperhoneycomb_3d_explorer.html)）— 3D ハイパーハニカム `(10,3)b` ループ増殖相転移スケーリング（`3³`–`6³`, `P <= 864`）*

![[111] 磁場付き反強磁性 Kitaev ハニカム模型の CAMPS エンタングルメント分解と相転移ベンチマーク](./docs/kitaev_magnetic_field_camps.png?v=2)

> **上の図に関する既知の制限と修正状況（2026年12月28日更新）**: v0.12.0 と比べ、パネル (d) の 18 スピン Lanczos 動的スペクトル（`n_krylov = 300`、`ω ≤ 4.2` 内での最大値は `h = 0.45, 0.73, 0.90` で `0.44, 0.33, 0.52`）および 18 スピン厳密対角化の基底状態曲線は収束値に更新されています。一方、描画データ（`docs/kitaev_magnetic_field_camps_results.json`）には次の制限が残っています：(1) パネル (c) の 24 スピン CAMPS 曲線は `h = 0.55`〜`1.20` の 14 点（`0.55, 0.62, 0.67, 0.70, 0.73, 0.76, 0.80, 0.85, 0.90, 0.96, 1.02, 1.08, 1.14, 1.20`）が JSON 内で `"converged": false` と明記されています（`h = 0.73` の描画値はプラケット磁束 `0.406`・`E/N = -0.85485`、厳密値は `0.220`・`-0.85536`）。30・36 スピン曲線は `"converged": null`（36 スピンで分散最大 `3e-3`、厳密参照値なし）です；(2) パネル (d) の周波数窓が `ω = 4.2` で切れているため、`h = 0.45`（`4.18`）と `h = 0.73`（`4.15`）の `ω_pk` 表示は窓端の値であり、真のピークは `5.30` と `5.39` にあります；(3) 18 スピンのギャップは `h = 0` が `"gap_converged": false` ですが、50% 基準のため `h = 0.70`（`0.00696` 対 厳密値 `0.00576`）は `true` になっています；(4) `h = 0` のスペクトルと静的総和則（`1.54087`）は縮退した基底状態多様体から選ばれるベクトルに依存します；(5) 網掛け磁場範囲（`0.72`〜`1.05`）は文献目安の手動設定値であり、JSON の `software_provenance`（`v0.11.0-48-g18e30ab-dirty`）はタグ整備前の生成記録です。詳細は[監査の記録](./docs/audits/AUDIT_HANDOFF.md)の WP25・WP36（`V13-131`, `V13-133`）・WP39（`X8-9`, `V16-259`, `V16-261`）を参照してください。

![磁場付き反強磁性 J-K-Γ-J3 ハニカム模型の 7指標 CAMPS 検算・励起ギャップ軟化・30/32スピン円筒磁場応答](./docs/kitaev_jkgamma_magnetic_response.png)

![スピン1/2 Kitaev–Heisenberg ハニカム模型の直交3次元 (J, K, h_[111]) 相図・Klein 双対性・32スピン CAMPS 断面](./docs/kitaev_jkh_3d_phase_diagram.png)

*インタラクティブ 3D 相図: [**Live 3D Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_jkh_3d_explorer.html)（[ソース `./docs/kitaev_jkh_3d_explorer.html`](./docs/kitaev_jkh_3d_explorer.html)）— マウス回転可能な直交3次元 `(J, K, h_[111])` 相ドーム・`h_[111] / K / J` 任意断面スライス・`4×4` (`2^32` CAMPS) 照合*

*インタラクティブ $\langle \mathbf{S}^2(R) \rangle$ ・不純物スペクトル比較: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/haldane_tll_kondo_s2_explorer.html)（[ソース `./docs/haldane_tll_kondo_s2_explorer.html`](./docs/haldane_tll_kondo_s2_explorer.html)）— AKLT/Haldane SPT ブロックスピン分散の O(1) 抑制・非磁性空孔による分数化 $S = 1/2$ 端モーメント・1D TLL の CFT 弦長対数成長・Kondo 一重項遮蔽雲 $\langle \mathbf{S}_{\mathrm{cloud}}(R)^2 \rangle$ ・不純物遅延スペクトル関数 $A_f(\omega)$ の 5タブ比較*

*インタラクティブ近藤格子・周期 Anderson 重い電子系比較: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/kondo_doniach_pam_explorer.html)（[ソース `./docs/kondo_doniach_pam_explorer.html`](./docs/kondo_doniach_pam_explorer.html)）— 半充填 Doniach RKKY ↔ 近藤絶縁体クロスオーバー・ドープ系 Tsunetsugu–Sigrist–Ueda 運動機構強磁性転移・周期 Anderson 軌道分解スペクトル混成ギャップ $A_c(\omega), A_f(\omega)$ & Schrieffer–Wolff 収束・ボンド選択型 `(12, 4, 4)` Hybrid CAMPS の 4タブ比較*

*インタラクティブ多層 2D Hubbard 超伝導（2層 $s_\pm$ vs $d_{x^2-y^2}$ ・ $\mathrm{La_3Ni_2O_7}$ 型 $J_\perp$ ・3層自己ドーピング）比較: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/multilayer_hubbard_sc_explorer.html)（[ソース `./docs/multilayer_hubbard_sc_explorer.html`](./docs/multilayer_hubbard_sc_explorer.html)）— 4点 Wick 差し引き済みサイト非共有の2層 $t_\perp / t$ ペアドームとバンド間 $P_{BA}^{\mathrm{conn}} \lt 0$ ・ $\mathrm{La_3Ni_2O_7}$ 型 `3×2×2` $J_\perp / t$ クロスオーバー・3層 `2×2×3` 内外層（IP/OP）自己ドーピングと鏡映対称性・縦ラング配列 12コセット $\mathbb{Z}_2^F$ Fermionic CAMPS（`4×2×2`, `P = 32`）の 4タブ比較*

*インタラクティブ 2D フラストレート磁化プラトー・古典熱的秩序選択と超格子 NMR スペクトル比較: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/frustrated_plateaus_nmr_explorer.html)（[ソース `./docs/frustrated_plateaus_nmr_explorer.html`](./docs/frustrated_plateaus_nmr_explorer.html)）— 三角格子 $1/3$（`uud`）量子零点対古典 $O(3)$ 熱的 order-by-disorder プラトー・単一クラスタ全域 $[0, 1]$ の $3\times 3$ カゴメ（$N = 27$、$1/3$・$7/9$ プラトー候補を抽出）と高磁場域 $m \ge 1/2$ の $D_6$ 対称 36 サイトカゴメ（`kagome_36`, $N = 36$, $2^{36}$、拡大した $5/9$・$7/9$ プラトー候補と $\Delta m = 2/9$ ジャンプを抽出、`meV`/`K`・`J`/`T` 単位切替付き）・Shastry–Sutherland 直交ダイマー（$J, J'$）$\chi = 1$ Spin CAMPS 分離・四重極 ${}^{59}\mathrm{Co}$ / ${}^{11}\mathrm{B}$ / ${}^{63}\mathrm{Cu}$ 超格子 NMR 線分裂の 4タブ比較*

*インタラクティブ・スピン波ビューア: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/spin_wave_explorer.html) ([source `./docs/spin_wave_explorer.html`](./docs/spin_wave_explorer.html)) — 非共線磁性体のマグノン分散と非弾性中性子散乱断面積、および三角格子 $1/3$ プラトーにおける up-up-down 状態の零点ゆらぎによる選択（線形スピン波理論、厳密な 1 マグノン状態と照合）。*

*インタラクティブ・パイロクロアスピンアイスビューア: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/spin_ice_explorer.html) ([source `./docs/spin_ice_explorer.html`](./docs/spin_ice_explorer.html)) — Pauling 残留エントロピー、中性子ピンチポイント、$[111]$ 磁場下のカゴメアイスプラトー、モノポールが作る ${}^{17}\mathrm{O}$ NMR 局所磁場（双極子イジングスピンの古典モンテカルロ）。*

*インタラクティブ熱ホール効果ビューア: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/thermal_hall_explorer.html) ([source `./docs/thermal_hall_explorer.html`](./docs/thermal_hall_explorer.html)) — Kitaev スピン液体の半整数量子化 Majorana プラトーと、マグノン（カゴメ、磁場偏極 $\alpha\text{-}\mathrm{RuCl_3}$）・トリプロン（$\mathrm{SrCu_2(BO_3)_2}$）の熱ホール信号の対比、および有限クラスタでの久保公式の検証。*

*インタラクティブ $\mathrm{YbCl_3}$ 量子臨界ビューア: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/ybcl3_saturation_qcp_explorer.html) ([source `./docs/ybcl3_saturation_qcp_explorer.html`](./docs/ybcl3_saturation_qcp_explorer.html)) — 全磁場域（`0–7.6 T`）および飽和磁場 $H_s = 5.93\text{ T}$ 近傍（`3.6–7.6 T`）で切替可能な $N = 288$ 2D SSE QMC 対 準 2 次元ボース気体の $C_{\mathrm{mag}}/T$・$S_{\mathrm{mag}}$・$(\partial M/\partial T)_H$ カラーマップ（$T_{\mathrm{SRO}} \approx 1.24\text{ K}$ の 2D ハニカム短距離相関ピークと Matsumoto *et al.* [2024] 実験相境界点を収録）、マグノン凝縮、量子臨界ファン、全磁場域 $M(H)$・$\mathrm{d}M/\mathrm{d}H$、層間結合を含む準 2 次元 3D Néel／BEC 転移ドーム $T_N(H)$ 対 純 2 次元 BKT Pollock–Ceperley スピン剛性ドーム $T_{\mathrm{BKT}}(H)$、マグノンギャップ、${}^{35}\mathrm{Cl}$ NMR $1/T_1$（符号問題なし 2D Directed-Loop SSE QMC 最大 $N = 288$ ワーム $\chi_\perp$＋層間 RPA と直接 3D 積層ハニカム SSE QMC 最大 $N = 432$, $\dim = 2^{432}$・希薄ボース気体理論・12 サイト厳密対角化の横断比較）。*

*インタラクティブ・クエンチボンド乱れ・強乱れ繰り込み群ランダム一重項状態 & 不均一 NMR／拡張指数 $T_1$ 緩和比較: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/random_singlet_nmr_explorer.html)（[ソース `./docs/random_singlet_nmr_explorer.html`](./docs/random_singlet_nmr_explorer.html)）— 1D ランダムボンド XXZ 鎖の Dasgupta–Ma–Fisher 強乱れ繰り込み群（非交差ランダム一重項アーチ、Fisher 無限乱れ固定点 $\ln(\Omega_0/\Omega) \propto \sqrt{r}$ 活性化スケーリング、$P(r) \propto r^{-2}$、4 準位 RG ダイマー $\chi(T), C(T)/T$）と保存 $U(1)_{S^z}$ 2D カゴメ／ハニカムクエンチ乱れアンサンブルを統合し、ピークシフト $K_{\mathrm{peak}}(T)$ と厳密 1 次モーメント重心 $\langle K \rangle(T) \equiv K_{\mathrm{orb}} + A_{\mathrm{hf}} m_{\mathrm{bulk}}/B_0$ の乖離および拡張指数緩和 $R(t) \approx \exp[-(t/T_1^*)^\beta]$（Johnston の 1 次モーメント平均緩和時間 $\langle T_1 \rangle = (T_1^*/\beta)\Gamma(1/\beta)$ 付き）を可視化する 4タブ比較*

*インタラクティブ分光ビューア（実周波数 ARPES・光学伝導度・内殻正孔 RIXS・磁気ラマン・ED 超え $S(\mathbf{q},\omega)$）: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/spectroscopy_arpes_rixs_explorer.html)（[ソース `./docs/spectroscopy_arpes_rixs_explorer.html`](./docs/spectroscopy_arpes_rixs_explorer.html)）— 単層／二層 Hubbard の実周波数 `FLEX` ARPES $A(\mathbf{k},\omega)$ と Wannier 速度 Kubo 光学伝導度 $\sigma(\Omega)$、相関 Anderson 不純物での 4 手法因果的松原解析接続（80 桁 Nevanlinna・事後 $1\sigma$ 付き Bryan MaxEnt・Thiele Padé 対 厳密 Lehmann）、Kramers–Heisenberg 内殻正孔 RIXS & XAS と `UCL` 漸近極限の比較、および偏光角分解 Loudon–Fleury ラマン（Kitaev Majorana $E_g$ 偏光角無依存連続体 対 $J_1$–$J_2$ 正方格子）と 24 スピン（$2^{24}$）`CAMPS` Chebyshev-MPS 動的構造因子 $S(\mathbf{q},\omega)$ の 3タブ比較。*

*インタラクティブ四重極 NQR / NMR・単イオン CEF + SOC・超微細テンソルビューア: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/quadrupolar_nqr_cef_explorer.html)（[ソース `./docs/quadrupolar_nqr_cef_explorer.html`](./docs/quadrupolar_nqr_cef_explorer.html)）— 内部磁場下の四重極 NQR に対するリアルタイム $(2I+1)\times(2I+1)$ 核スピン厳密対角化（EFG 主軸 $V_{xx}$ vs $V_{yy}$ vs $V_{zz}$ 比較、$I = 3/2, 5/2, 7/2$）、$\mathrm{Co^{2+}}$（120 状態 $3d^7$）・$\mathrm{Ru^{3+}/Ir^{4+}}$（$t_{2g}^5$）・$\mathrm{Yb^{3+}}$（$J = 7/2$）全多重項 Kramers $g$ テンソル異方性と Van Vleck 磁化率 $\chi(T)$、および移行接触＋双極子超微細テンソルからの角度依存 Knight シフト $K(\theta)$ と 10 T 四重極サテライト NMR スペクトルの 3タブ比較。*

*インタラクティブ・フェルミ面スピンゆらぎ超伝導（`RPA` / `Eliashberg` / `FLEX`）・スピンゆらぎ NMR & モット `DMFT` ビューア: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/fluctuation_sc_dmft_explorer.html)（[ソース `./docs/fluctuation_sc_dmft_explorer.html`](./docs/fluctuation_sc_dmft_explorer.html)）— 静的 `RPA`・質量繰り込み $Z(i\omega_n)$ 付き線形化 `Eliashberg`・自己無撞着 `FLEX` の 3 階層にわたる 2D ブリルアンゾーン上のフェルミ面ギャップ $\Delta(\mathbf{k}_F)$ と二層 $d_{x^2-y^2} \to s_\pm$ 対称性転移、オンサイト金属核での反強磁性 $(T_1 T)^{-1}$ 増強・Korringa 比増大と架橋酸素サイトでの $\mathbf{Q} = (\pi,\pi)$ 形状因子フィルタリング、および単サイト `ED-DMFT` Brinkman–Rice モット転移と二層ラング `CDMFT` 一重項形成の 3タブ比較。*

*インタラクティブ有限温度ソルバー横断監査（`cTPQ` / `mTPQ` / `FTLM`）・自動対称性縮約・量子古典クロスオーバービューア: [**Live Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/finite_t_symmetry_crossover_explorer.html)（[ソース `./docs/finite_t_symmetry_crossover_explorer.html`](./docs/finite_t_symmetry_crossover_explorer.html)）— 非可換磁場 $[H, M_z] \neq 0$ 下での前方接線カノニカル Kubo 帯磁率 $\chi^{\mathrm{Kubo}}(T)$ と素朴な Curie 分散の乖離を含む 5 手法有限温度クロス検証（`Exact Full` / `FTLM` / `cTPQ` / `Purification` / `METTS`）および $N = 18$（$2^{18}$）カゴメ `cTPQ`/`mTPQ` 等価性、一般交換テンソルからの $SU(2)$・隠れた傾斜 $U(1)$・結合スピン空間群の自動既約表現ブロック縮約、量子 $S = 1/2$ 対 古典 $O(3)$ モンテカルロ（三角格子 $1/3$ プラトーとカゴメ $11/12$ ウェザーベーン比熱）の 3タブ比較。*

## ソルバーおよび有限温度・セクター計算の選択表

Equipoise は**厳密保存セクター**（$\lVert [H, P_q] \rVert = 0$、`SectorDecomposition` で独立計算・分配関数合算）と**交換相互作用で混合する非保存 CEF 励起準位**（$[H_{\mathrm{CEF}} + H_{\mathrm{exchange}}, P_n] \neq 0$、`LocalMultipletExpansion` で多準位格子として保持）を明確に区別します。

| 対象領域・計算課題 | 推奨ソルバー | ガードレールと誤差特性 |
| :--- | :--- | :--- |
| 純 2D/3D Kitaev（$\lVert [H, W_p] \rVert = 0$, `P <= 864`） | `thermodynamics_majorana_qmc` / `free_majorana` | $[H, W_p] \neq 0$ を `SolverRefusalError` で拒否；10 ビン Jackknife 統計誤差を出力。 |
| 符号問題なし 1D/2D/3D 非フラストレート `XXZ + h`・二部格子磁性体（`N <= 1,000+`；2D 正方／ハニカム／3D Heisenberg・$\mathrm{YbCl_3}$ $\mathbf{H} \parallel a$ BEC-QCP・2D XY BKT・準 2D $T_N(H)$） | `run_sse_thermodynamics`, `estimate_quasi2d_neel_temperature`, `estimate_3d_sse_winding_crossing`, `audit_sse_sign_problem`, `continue_sse_dynamical_structure_factor` | 傾斜保存軸 $U(1)_{\hat{\mathbf{n}}}$ 自動回転＋$\mathbb{Z}_2$ 二部ボンド符号 BFS を行い、横 XY 奇閉路フラストレーションを奇閉路証跡付き `SolverRefusalError` で拒否；閉 3 状態トライアド最小バウンス Syljuåsen–Sandvik 有向ループ（固定ループ数可逆更新、C++20 `0-ULP` スレッド不変）、Pollock–Ceperley 2D/3D 巻き数スピン剛性率 $\rho_s(T, H)$、厳密 $(m+1)$ 区間 Dirichlet ワーム横 Kubo $\chi_\perp(\mathbf{q}, T, H) \to$ Yasuda–Scalapino 層間結合 $T_N(H)$、順序統計松原 $\chi^{zz}(\mathbf{q}, i\Omega_m)$＋$f$ 総和則 $\to$ `MaxEnt` $S^{zz}(\mathbf{q}, \omega; T)$ & NMR $1/T_1$。 |
| ドープ Mott／強相関極限の 1D・2D・多層（二層／三層）`t-J` & `t-t_⊥-J-J_⊥` 超伝導模型（$n_i \le 1$, $d = 3$）・弱結合↔強結合ペアリング比較 | `TJLatticeModel`（`exact_sector_ed`, `run_dmrg`）, `compute_tj_pair_binding`, `run_tj_thermodynamics`, `compute_tj_dynamical_response`, `EffectiveModel.hubbard_to_tj`, `compare_hubbard_and_tj_strong_coupling`, `compare_rpa_with_cluster_ed`, `compare_weak_and_strong_pairing` | $N_e > N_{\mathrm{sites}}$ を `SolverRefusalError` で拒否；`0-ULP` C++20 Combinadic `(D_occ, D_spin)` ED（`4×4` & `4×2×2` 2 正孔 $\dim = 411{,}840$ を `< 1 s`）と Graded-JW $d = 3$ FSA-MPO DMRG（`N <= 64`）、切替可能な $O(t^2/U)$ 3 サイト相関ホッピング（$E_0$・$\Delta_{\mathrm{pair}}$ の $O((t/U)^2)$ 対 $O(t/U)$ `LimitCertificate` と有限 $U$ ペア相関収束）、4 点 Wick 差し引き $d_{x^2-y^2}$ / $s_\pm$ ペア相関、弱結合（`RPA`/`Eliashberg`/`FLEX`）↔ 強結合（`Hubbard`/`t-J`/多軌道 `FTLM`）対称性・応答比較、Eskes–Meinders–Sawatzky `1 - x` / `2x` Mott スペクトル重み総和則。 |
| 保存スピン $U(1)_{S^z}$・Kitaev フラックス・フェルミオン $(N_\uparrow, N_\downarrow), U(1)_N$・近藤 $(N_c, 2 S^z)$ | `SectorResolvedThermalSolver`（`.solve`, `.solve_fermionic_greens`） | $\lVert [H, P_q] \rVert > 0$ を `SectorConservationError` で拒否；完全対角化 `exact_sector_lehmann`（`is_exact=True`）と有限 Krylov 近似 `sector_ftlm`（`is_exact=False`）を分離。 |
| ハミルトニアン対称性の自動検出と既約表現ブロック縮約（`SU(2)`, 傾斜軸 `U(1)_n`, 並進, 結合スピン空間点群） | `SymmetryReducedSolver`（`discover_symmetries`, `build_irrep_decomposition`, `verify_symmetry_reduction_against_unreduced`） | `[P_q, U_g] = 0` 軸保存監査・射影因子系監査（巡回部分群への安全フォールバック）・次元総和 $\sum g_b \dim H_b = D_{\mathrm{Hilbert}}$ を毎回検証；単一チャネル Wigner–Eckart 則による $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$・INS・Moriya $1/T_1$ と $R_{\mathrm{dim}}, R_{\mathrm{time}}$ の分離記録。 |
| 一般フラストレート小クラスタ（`P <= 20`、スピン 1 `L <= 11`）と $O(D)$ メモリ中規模クラスタ（`n_deflate=0` で `P <= 24`、$U(1)_{S^z}$ `N <= 26`） | `run_ftlm_thermodynamics`, `run_tpq_thermodynamics`（`cTPQ`/`mTPQ`）, `run_fermion_tpq_thermodynamics`, `run_tpq_dynamical_correlations` | マルチコア 2-Krylov Kubo `FTLM` と前進接線 Chebyshev `cTPQ` により $[H, \mathcal{M}_\alpha] \neq 0$ での偽の $1/T$ 発散を防止し、同じ乱数ベクトルを使う `mTPQ` Legendre 変換（統計的に独立ではなく、アルゴリズム間の照合）と、実時間 `cTPQ` $S(\omega)$ 対厳密 Lehmann をバッチ標準誤差単位で照合（KMS はサンプリング誤差の範囲でのみ成立）。 |
| ED 上限超え絶対零度 $3\times 3$ $S_{\alpha\beta}(\mathbf{q},\omega;T=0)$（`P = 24..64`）・`RIXS`（`P <= 14` KH, `P <= 64` UCL）・Loudon–Fleury 磁気ラマン（`P <= 2,048` Kitaev, `P <= 64` 一般） | `run_zero_t_mps_dynamical_structure_factor`（`chebyshev_mps` / `tdvp2`）, `compute_magnetic_raman`, `compute_rixs_spectrum` | `CAMPS` 分離フレーム $C_0$ 内の両側 2 量子ビット Weyl 境界（$\|\widetilde{H}\|_\infty \le 0.97$）＋Chebyshev 倍角監査；複素 BiCGSTAB 内殻正孔 Kramers–Heisenberg RIXS（`SC` $\Delta S = 0$・`NSC` $\Delta S = 1$＋XAS）と `UCL`・Majorana BdG ラマンの相互検算。 |
| 因果的松原解析接続と実周波数 `FLEX` ARPES／光学伝導度／`ED-DMFT`／`RPA` 分光 | `continue_nevanlinna`, `continue_maxent`, `continue_pade`, `flex_real_frequency_arpes`, `dmft_real_frequency_spectrum`, `continue_dynamic_susceptibility` | 80 桁 Nevanlinna–Schur＋Pick 半正定値監査＋単体 NNLS 因果錐ノイズ除去、事後 $1\sigma$ 誤差付き Bryan SVD MaxEnt（フェルミオン／ボソン核）、行列 Dyson `FLEX` ARPES $A(\mathbf{k},\omega)$ と Wannier 速度 Kubo 光学伝導度 $\sigma_{\alpha\alpha}(\Omega)$。 |
| 2D/3D およびスピノル SOC 2 粒子自己無撞着（`TPSC`）相関・ペアリング（弱〜中結合 $U$・常磁性相 $T > T_{\mathrm{SDW}}$） | `run_tpsc`, `find_tpsc_3d_ordering_temperature`, `solve_tpsc_pairing_gap`, `run_spinor_tpsc`, `solve_spinor_tpsc_pairing_gap` | 弱〜中結合 $U$ の常磁性相（$T > T_{\mathrm{SDW}}$）が適用範囲：Pauli 局所モーメント・電荷和則、2D Mermin–Wagner $\alpha_S < 1$、格子グリーン関数による 3D $T_{\mathrm{SDW}}(t_z) < T_{\mathrm{SDW}}^{\mathrm{RPA}}$、および Galitskii–Migdal $\mathrm{Tr}[\Sigma^{(1)} G^{(0)}] = U(D^* - n^2/4)$ を監査；3D $T_{\mathrm{SDW}}$ 以下の秩序相では常磁性自己エネルギー・ペアリングを拒否し（秩序相は `run_sdw_hartree_fock` を使用）、相関長 $\xi_{\mathrm{sp}} > \min(\mathrm{nk})$ で有限サイズ警告を出力。 |
| 対称性の破れた SDW／反強磁性金属（$T < T_{\mathrm{SDW}}$・$\alpha_S \ge 1$）：再構成 ARPES・副格子 NQR・Goldstone 集団励起 RPA | `run_sdw_hartree_fock`, `compute_sdw_generalized_rpa`, `audit_sdw_goldstone_mode`, `simulate_sdw_nqr_spectrum` | 整合 `(L_1, L_2, L_3)` 超格子 Pulay/DIIS 多軌道 HF（`"full"`/`"relative"` 二重計上・凝縮自由エネルギー $\Delta F \le 0$）、Ku–Berlijn–Lee Bloch ARPES（$\sum W_\nu = M_{\mathrm{prim}}$）、Ward–Takahashi Goldstone 監査 $(I - \chi_0^{+-}(\mathbf{0},0)U^s)\mathbf{m}^z = \mathbf{0}$（$< 10^{-11}$）、および競合波数／縦位相子鞍点検出。 |
| 1D 鎖・幅 2〜3 円筒（`P = 20..32+`）・多準位 CEF 格子（$d_{\mathrm{keep}}^N > 65{,}536$） | `run_purification_thermodynamics`（中〜高温）または `run_metts_thermodynamics`（低温） | Purification は統計雑音ゼロ（SVD 切断・Trotter/TDVP の決定論的系統誤差あり）；METTS は実行時検証済み MUB／直交基底崩壊＋CRN Kubo $\chi_{\alpha\beta}$ とブロック Jackknife 誤差。 |
| 実時間 $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ とテンソル Moriya NMR $1/T_1(T)$ | `run_finite_t_spin_dynamics` / `LocalMultipletExpansion.solve` | Barthel 補助逆時間 TFD 発展 $\mathcal{L} = H \otimes I - I \otimes H^*$（ソースあたり 3 軌道、`chi_dyn` 厳守；有限 $(t_{\max}, \eta)$ 窓誤差あり）。 |
| 2D フラストレート磁化プラトー（$1/3, 5/9, 7/9$、SS トリプロン候補状態）と高磁場 NMR | `solve_magnetization_plateaus` / `simulate_plateau_nmr_spectrum` / `scan_field_magnetization` | 1 回の $U(1)_{S^z}$ セクター走査＋下側凸包（$[H_0, S^z] \neq 0$ は `SectorConservationError` で拒否）、OYA 定理＋Bragg ピークによる $1/N$ 段差フィルタ（`unscaled_finite_cluster_candidate`, `hc1_within_scanned_window`）、`NMRProbe` 内部磁場分裂（三角 `uud` 1:2、${}^{11}\mathrm{B}$ / ${}^{63}\mathrm{Cu}$）。 |
| 古典 $O(3)$ ベクトルスピン熱力学と熱的 order-by-disorder（`N <= 1,000+`） | `run_classical_spin_mc` / `luttinger_tisza_lower_bound` / `compare_quantum_and_classical_plateaus` | 部分格子彩色ベクトル化・並列テンパリング球面 Heatbath＋Overrelaxation MC（一般 $3\times 3$ 交換＋DM＋1 イオン異方性対応；多体安定器／遍歴系を拒否し、$S^2$ 対 $S(S+1)$ Curie 比および低温古典等分配 $C \to k_B$ を自動警告）。 |
| 一般非共線マグノン分散・INS $I(\mathbf{q}, \omega)$・$\mathbf{q} = \mathbf{0}$ ESR/AFMR・量子零点エネルギー | `LinearSpinWaveModel` / `run_experiment(..., solver="lswt")` | 非停留配置（$\lVert \mathbf{S}_i \times \mathbf{h}_i^{\mathrm{mol}} \rVert > \varepsilon$）を `SolverRefusalError` で拒否；コヒーレント状態 $(1 - \frac{1}{2S})$ 1 イオン繰り込み・Colpa 動的不安定性監査・$1/S$ スピン収縮監査（$\Delta S_\mu \ge S_\mu$）を実装。 |
| 3D パイロクロア最近接 & Ewald 双極子スピンアイス（$\mathrm{Dy_2Ti_2O_7}, \mathrm{Ho_2Ti_2O_7}$）と ${}^{17}\mathrm{O}(1)/{}^{17}\mathrm{O}(2)$ NMR | `PyrochloreSpinIceModel.run_cmc` / `scan_kagome_ice_111_field` / `simulate_spin_ice_17o_nmr` | スケジュール不変 `kamestm` 1D 因果波面 PT＋可逆 Melko–Barkema `2-in-2-out` 短ループ更新＋離散幾何 BKL（`P_BKL == P_Metropolis`、C++20 と純 Python 間で `max |dE| = 0.0` 一致；`8a/8b` 四面体中心と `48f` 架橋の両サイトに対する 3D 周期 Ewald 双極子＋$6\times 6$ $I = 5/2$ $C_{2v}$ 四重極 ${}^{17}\mathrm{O}$ NMR、Ewald $\alpha$ 不変性 $< 10^{-12}\text{ T}$）。 |
| トポロジカル熱ホール効果（Majorana・LSWT マグノン・SS トリプロン・開放クラスタ Kubo+$2M_E^z/T$） | `compute_magnon_thermal_hall`, `compute_triplon_thermal_hall`, `compute_open_cluster_kubo_thermal_hall` | 4 頂点対称化 Cayley 非可換 Wilson ループ $c_2(\rho)$ Berry 曲率（$\sum C_\nu = 0$、$< 10^{-15}$ の $\mathbf{B} \to -\mathbf{B}$ 反対称性；不安定／無ギャップモード・$J'/J \ge 0.675$・トリプロン凝縮・周期トーラス $M_E^z$ を拒否；開放クラスタ有限 $\eta$ 曲線は `open_cluster_finite_eta_diagnostic_only` として $\eta \to 0^+$ Ward 恒等式を検証）。 |
| 準 2 次元ハニカム Kramers 二重項マグノン BEC 量子臨界点（$\mathrm{YbCl_3}$, $\mathbf{H} \parallel a$ で $H_s \approx 5.93\text{ T}$） | `Quasi2DMagnonBECModel.scan_phase_diagram`, `Quasi2DMagnonBECModel.point_state`, `solve_ybcl3_single_ion_cef`, `exact_honeycomb_cluster_thermodynamics` | Stage 1–2 $\mathrm{Yb^{3+}}$ CEF（$\Delta_1 \approx 21\text{ meV}, g_a \approx 3.68$）、2 次元対数 T 行列反発くりこみと $C^1$ 連続 Bogoliubov–Popov グランドポテンシャル $\Omega(T, H)$（純 2D Mermin–Wagner $T_c^{\mathrm{3D}}(J_\perp = 0) \equiv 0$ 対 2D BKT `estimate_2d_bkt_temperature_K`、希薄気体妥当窓ガードレール $H \ge 0.65 H_s$、Maxwell 関係は診断値のみ（両辺が同じ $\Omega$ の差分のため検算にならない）、${}^{35}\mathrm{Cl}$ NMR $1/T_1$、12 サイト $U(1)_{S^z}$ 厳密 ED 照合）。 |
| クエンチボンド乱れ・1D 強乱れ繰り込み群ランダム一重項 & 不均一 NMR／拡張指数 $T_1$ 緩和 | `run_dasgupta_ma_sdrg`, `run_disordered_spin_ensemble`, `simulate_disordered_nmr_and_stretched_t1` | 対数変数によるアンダーフロー耐性 XXZ Dasgupta–Ma–Fisher SDRG（$L \le 4000$、強磁性ボンド $J \le 0$・Ising 域 $\Delta > 1$ を拒否、弱乱れ前漸近域を警告）と保存 $U(1)_{S^z}$ 全固有状態クエンチ乱れ／非磁性空孔アンサンブル（`P_active <= 12`）。サイト別帯磁率総和 $P^{-1}\sum_i \chi_i = \chi_{\mathrm{bulk}}$（構成上厳密に成り立つ恒等式のため、相互検算ではなく実装ガード）、NMR スペクトル重心 $\langle K \rangle_{\mathrm{spec}} \equiv K_{\mathrm{orb}} + A_{\mathrm{hf}} m_{\mathrm{bulk}}/B_0$ 対 $K_{\mathrm{peak}}(T)$、および Johnston 平均緩和時間 $\langle T_1 \rangle = (T_1^*/\beta)\Gamma(1/\beta)$ を監査。 |
| 有限温度量子不純物・単一バンド Mott クロスオーバー／転移・二層ダイマー相関 | `solve_finite_t_anderson_impurity`, `run_ed_dmft`, `run_bilayer_rung_cdmft` | 幅非依存な松原 $G(i\omega_n), \Sigma(i\omega_n)$ と浴感度監査（対話実行は `N_b in {2..4}`；未収束時は `unconverged_*` 明示）；`2×2×2 + 浴` 熱 ED と少数浴 Nambu 超伝導主張を拒否。 |
| 常磁性域の弱結合イオン／二量体集合（$H = H_0 + V_{\mathrm{inter}}$） | `cluster_perturbation_susceptibility` / `EffectiveModel.certify_limit` | クラスタ内イオン数で自動規格化した CPT/RPA（`bonds_normalization="per_cluster"`）；Stoner 不安定 $\lambda_{\max}(T) \ge 1$ を拒否。 |
| 第一原理 `QE` + `Wannier90` + `QE-GIPAW` / `TB2J` 材料モデル連携 | `AbInitioMaterialModel`（`derive_exchange_from_wannier`, `simulate_many_body_nmr`, `audit_abinitio_consistency`） | 第一級 $J_{ij} \in \mathbb{R}^{3\times 3}$（$9 = 1 + 5 + 3$）と局所座標系 $R_i \in SO(3)$ 共変性（$< 10^{-13}$）、符号付き $C_Q$ と $\nu_Q$ の分離（`234.965 MHz/(barn·a.u.)`）、$K_{\mathrm{chem}} \approx \sigma_{\mathrm{ref}} I - \boldsymbol{\sigma}$ 符号反転監査、および 1 配置 `site_summed` 超微細での $\mathbf{q}$ 依存 Moriya $1/T_1$ 拒否（`SolverRefusalError`）。 |

## 相互検算マップとワンコマンド検証

`equipoise verify` は 30 個の組み込みスイートを実行します。各スイートは、同じハミルトニアンを 2 つ以上の手法で解いて比べるか、1 つの手法を解析解や文献値と比べます。比較の 1 つ 1 つを検算として申告し、次の 5 つを記録します：検算対象のモジュール、比較相手、その参照の種類、実測の不一致、許容値。参照の種類は、解析解・独立実装・文献値・自己整合・同一コード回帰のいずれかです。下の図はこの申告から描いたものです。どのモジュールが何と比べて検算されているか、どのスイートにも含まれないモジュールはどれかが一目で分かります。

[![検証マップ：系統別に円周上に並べたモジュールと、申告された検算 1 件ごとの線](./docs/verification_map.ja.svg)](https://northriv.github.io/equipoise/verification_map.html)

*円周上の点が 1 つのモジュールで、系統ごとにまとめてあります。線は検算対象のモジュールと、その比較相手を結びます。比較相手は別のモジュールか、中央の 3 つのアンカー（解析解・文献値・スイート内厳密計算）のどれかです。小さなループは、1 つのモジュール内での比較を表します。線の色が参照の種類を表し、破線は弱い検算です。弱い検算とは、自己整合の検算、許容値が信号の 10 % を超える検算、確率的な結果を誤差棒なしで比べる検算のことです。灰色のモジュールには単体テストしかありません。[インタラクティブ版](https://northriv.github.io/equipoise/verification_map.html)では、モジュール・線・中央のアンカーにカーソルを置くと、その検算の中身（何と何を比べたか、数値、参照、出典の文献と DOI・arXiv へのリンク）がカードに表示されます。クリックするとカードが固定され、リンクをたどれます。*

```bash
# 1. 全 30 スイートを一括実行（部分実行は --suite kitaev,thermo,dynamics,... 等）。--graph でこの実行の検証マップも描画
PYTHONPATH=src:cpp python3 -m equipoise verify --graph verification_map.html

# 2. 任意の模型定義に対する複数ソルバー横断検算（T = 0 基底状態 / 有限温度熱力学 / 実時間 S(q,w;T) & NMR 1/T1）
PYTHONPATH=src:cpp python3 -m equipoise compare --model kitaev_honeycomb --l1 3 --l2 2 --boundary torus --K -4.0 --solvers ed,free_majorana,camps
PYTHONPATH=src:cpp python3 -m equipoise compare-thermo --model kitaev_honeycomb --l1 2 --l2 2 --boundary torus --K -4.0 --temperatures 4.0,15.0,60.0
PYTHONPATH=src:cpp python3 -m equipoise compare-dynamics --model heisenberg_xyz_chain --sites 4 --boundary open --Jx 1.0 --Jy 0.7 --Jz 1.3 --Dm 0.0,0.0,0.35 --temperatures 8.0
```

<!-- verification-matrix:begin -->
*30 スイート・223 件の検算（合格 30/30 スイート、弱い検算 19 件）。89 モジュールのうち強い検算の対象 89、弱い検算のみ 0、参照としてのみ使用 0、どのスイートにも含まれないもの 0。実行時間の合計 512 秒（cpp バックエンド、`v0.11.0-290-g88fd4fc`、2027-01-02）。*

| スイート（`--suite`） | 比較するモジュール | 参照の種類（件数） | 最悪の 実測／許容 | 判定 |
| :--- | :--- | :--- | :---: | :---: |
| `kitaev` | `kitaev` ↔ `lab`（ED）; `camps` ↔ `lab`（ED）; `sectors` ↔ `kitaev`（自由フェルミオン厳密解）; `kitaev` ↔ `sectors`（ED）; `kitaev3d` ↔ `kitaev3d`（自由フェルミオン厳密解）; `kitaev3d` ↔ 解析解; `kitaev` ↔ 文献値（自由フェルミオン厳密解）; `kitaev` ↔ 解析解; `kitaev` ↔ `kitaev`（自由フェルミオン厳密解） | 解析解 2 · 独立実装 7（厳密 7） · 文献値 1（厳密 1） | 0.13 (`vortex_free_e0_per_cell_vs_kitaev2006`) | ✅ declared |
| `toric` | `clifford`, `kitaev` ↔ `lab`（ED）; `camps` ↔ `lab`（ED）; `clifford` ↔ 解析解 | 解析解 2 · 独立実装 2（厳密 2） | 0 (`stabilizer_tableau_e0_vs_ed`) | ✅ declared |
| `spin1` | `spin1` ↔ 解析解; `spin1` ↔ `spin1`; `spin1` ↔ 文献値（ED）; `spin1` ↔ 文献値 | 解析解 1 · 独立実装 2 · 文献値 3（厳密 2） | 0.21 (`heisenberg_bulk_e0_vs_white_huse1993`) | ✅ declared |
| `fermion` | `fermion` ↔ `fermion`（ED）; `kondo` ↔ `kondo`（ED） | 独立実装 3（厳密 3） | 0 (`hubbard_fermionic_camps_e0_vs_ed`) | ✅ declared |
| `thermo` | `ftlm` ↔ 解析解; `sectors` ↔ `ftlm`（ED）; `purification` ↔ `ftlm`（ED）; `metts` ↔ `ftlm`（ED）; `ftlm` ↔ `sectors`（ED）; `sectors` ↔ 文献値（ED） | 解析解 2 · 独立実装 8（厳密 8） · 文献値 2（厳密 2） | 0.53 (`heisenberg_chain_c_max_klumper_johnston_2000`) | ✅ declared |
| `dynamics` | `thermo_dynamics` ↔ `thermo_dynamics`（ED） | 独立実装 2（厳密 2） | 0.17 (`barthel_tfd_wightman_vs_lehmann`) | ✅ declared |
| `cef` | `downfolding`, `single_ion` ↔ 解析解; `purification` ↔ `multiplet_lattice`（ED）; `effective_models`, `downfolding` ↔ 解析解; `downfolding`, `single_ion` ↔ 文献値; `single_ion` ↔ 文献値 | 解析解 2 · 独立実装 1（厳密 1） · 文献値 3 | 0.23 (`fock_sw_vs_rau_lee_kee`) | ✅ declared |
| `impurity` | `dmft` ↔ `impurity`（ED）; `dmft` ↔ 解析解; `dmft` ↔ 自己整合 | 解析解 1 · 独立実装 1（厳密 1） · 自己整合 1（弱 1） | 0.13 (`bethe_dmft_fixed_point_residual`) | ✅ mixed |
| `plateaus` | `lswt` ↔ `plateaus`（ED）; `lab`, `camps`, `plateaus` ↔ 解析解; `plateaus`, `lab` ↔ 文献値（ED）; `classical_mc` ↔ 解析解; `lattice_graph`, `plateaus` ↔ 文献値（ED） | 解析解 3（弱 1） · 独立実装 1（厳密 1） · 文献値 3（厳密 3） | 0.4 (`square_4x4_e_per_site_vs_sandvik1997`) | ✅ mixed |
| `spin_ice` | `spin_ice` ↔ `spin_ice`（全状態和）; `spin_ice` ↔ スイート内の和 | 独立実装 3（厳密 2、弱 1） | 0.36 (`cmc_chi_iso_vs_exact_partition_function`) | ✅ mixed |
| `thermal_hall` | `thermal_hall` ↔ `thermal_hall`（ED）; `thermal_hall` ↔ 自己整合; `thermal_hall` ↔ 解析解; `lswt`, `bec_qcp` ↔ 解析解; `bec_qcp` ↔ `plateaus`（ED）; `bec_qcp` ↔ 解析解 | 解析解 3 · 独立実装 4（厳密 4） · 自己整合 2（弱 2） | 0.59 (`bec_dilute_bose_two_thirds_critical_scaling`) | ✅ mixed |
| `disorder` | `disorder` ↔ スイート内 ED; `disorder` ↔ 解析解; `disorder` ↔ 自己整合 | 解析解 1 · 独立実装 1（厳密 1） · 自己整合 2（弱 2） | 0.63 (`sdrg_gap_vs_4spin_ed`) | ✅ mixed |
| `abinitio` | `abinitio`, `downfolding` ↔ 解析解; `abinitio` ↔ 自己整合; `abinitio` ↔ `abinitio` | 解析解 1 · 独立実装 1 · 自己整合 3（弱 3） | 0.045 (`wannier_lowdin_j_vs_rau_lee_kee`) | ✅ mixed |
| `symmetry` | `symmetry` ↔ `ftlm`, `thermo_dynamics`（ED） | 独立実装 3（厳密 3） | 0.014 (`coupled_c3v_spin_space_irreps_vs_unreduced`) | ✅ declared |
| `rpa` | `fluctuation_pairing` ↔ `fluctuation_pairing`; `fluctuation_pairing` ↔ 解析解; `fluctuation_pairing` ↔ 自己整合; `fluctuation_pairing` ↔ 文献値; `fluctuation_pairing`, `fluctuation_eliashberg`, `fluctuation_flex_gap` ↔ `multilayer_hubbard`, `tj_model`（ED） | 解析解 1 · 独立実装 2（厳密 1） · 文献値 1 · 自己整合 2（弱 2） | 3.1e-06 (`pairing_vertex_hermiticity`) | ✅ mixed |
| `tpq` | `tpq` ↔ `ftlm`（ED）; `tpq` ↔ `thermo_dynamics`（ED）; `mps_dynamics`, `camps` ↔ `mps_dynamics`（ED）; `mps_dynamics` ↔ `camps`; `mps_dynamics` ↔ 解析解 | 解析解 1 · 独立実装 5（厳密 4） | 0.38 (`zero_t_first_moment_chebyshev_vs_tdvp2`) | ✅ declared |
| `continuation` | `analytic_continuation` ↔ `dmft`（ED）; `analytic_continuation` ↔ 解析解; `fluctuation_flex` ↔ `fluctuation_dynamic`（自由フェルミオン厳密解）; `fluctuation_flex`, `analytic_continuation` ↔ 解析解 | 解析解 3 · 独立実装 4（厳密 4、弱 3） | 0.55 (`flex_weak_coupling_sigma_vs_direct_second_order`) | ✅ mixed |
| `rixs` | `rixs_raman`, `kitaev` ↔ `rixs_raman`（ED）; `rixs_raman` ↔ 解析解; `rixs_raman` ↔ `rixs_raman` | 解析解 2（弱 1） · 独立実装 2（厳密 1） | 0.31 (`kramers_heisenberg_vs_ucl_rixs`) | ✅ mixed |
| `sdw` | `broken_symmetry_rpa` ↔ 解析解; `broken_symmetry_rpa` ↔ 自己整合; `broken_symmetry_rpa` ↔ `broken_symmetry_rpa` | 解析解 1 · 独立実装 1 · 自己整合 2（弱 2） | 0.17 (`hf_finite_difference_vs_longitudinal_rpa`) | ✅ mixed |
| `sse` | `sse_qmc` ↔ `ftlm`（ED）; `sse_qmc` ↔ スイート内 ED; `sse_qmc` ↔ 文献値; `sse_qmc`, `analytic_continuation` ↔ 自己整合; `sse_qmc` ↔ 解析解 | 解析解 1 · 独立実装 5（厳密 5） · 文献値 1 · 自己整合 1（弱 1） | 0.47 (`sse_chi_parallel_vs_exact_gibbs`) | ✅ mixed |
| `tj` | `tj_model` ↔ `tj_model`（ED）; `effective_models`, `tj_model`, `multilayer_hubbard` ↔ 解析解; `multilayer_hubbard` ↔ `lattice_graph`（ED）; `tj_model` ↔ スイート内 ED; `purification` ↔ `tj_model`（ED）; `tj_model`, `effective_models` ↔ `multilayer_hubbard`（ED） | 解析解 2 · 独立実装 6（厳密 6） | 0.17 (`sw_3site_energy_order`) | ✅ declared |
| `purification_2d` | `purification` ↔ `ftlm`（ED）; `purification` ↔ `tj_model`（ED）; `purification` ↔ 解析解 | 解析解 1 · 独立実装 6（厳密 6） | 0.32 (`canonical_tj_2hole_3x2_purification_perp_pairing_vs_exact_sector`) | ✅ declared |
| `nambu` | `superconducting_nambu` ↔ `fluctuation_pairing`, `fluctuation_nmr`（自由フェルミオン厳密解）; `superconducting_nambu` ↔ `superconducting_nambu`; `superconducting_nambu` ↔ 解析解; `superconducting_nambu` ↔ スイート内の和（自由フェルミオン厳密解）; `superconducting_nambu` ↔ 文献値 | 解析解 2 · 独立実装 5（厳密 4） · 文献値 1 | 0.69 (`raman_b1g_pair_breaking_vs_tsuneto_sum`) | ✅ declared |
| `filon` | `fluctuation_filon`, `fluctuation_dynamic` ↔ `fluctuation_dynamic`（自由フェルミオン厳密解）; `fluctuation_eliashberg` ↔ 解析解; `fluctuation_eliashberg` ↔ 文献値; `fluctuation_instability`, `fluctuation_eliashberg` ↔ `fluctuation_dynamic`（自由フェルミオン厳密解）; `fluctuation_flex_gap` ↔ 解析解; `fluctuation_flex_hf` ↔ `fluctuation_pairing`; `fluctuation_nmr` ↔ 解析解; `fluctuation_nmr` ↔ `resonance`; `impurity` ↔ 解析解; `impurity` ↔ `lattice_graph`（ED）; `tpsc_correlations` ↔ 解析解; `tpsc_correlations` ↔ `fluctuation_flex`; `tpsc_correlations` ↔ `spin_orbit_pairing` | 解析解 7 · 独立実装 7（厳密 3） · 文献値 1 | 0.79 (`fluctuation_nmr_u0_korringa_relation`) | ✅ declared |
| `cce` | `cce` ↔ スイート内 ED; `p1_bath` ↔ 解析解; `open_system` ↔ 解析解; `pulsed_odmr` ↔ 解析解; `odmr_uncertainty` ↔ `resonance`; `nv_stress`, `spin_stress` ↔ スイート内 ED; `ruby_pair` ↔ 解析解; `single_ion` ↔ 文献値 | 解析解 6 · 独立実装 5（厳密 4） · 文献値 1 | 0.062 (`p1_bath_quartile_vs_kittel_abrahams`) | ✅ declared |
| `fnv` | `defect_candidates` ↔ 文献値; `charge_neutrality` ↔ 解析解; `charge_environment` ↔ 解析解; `defect_screening` ↔ 解析解; `substitutional_lattice` ↔ 解析解; `excitation_kmc` ↔ `inline_exact_enumeration`（全状態和）; `excitation_kmc` ↔ 解析解 | 解析解 5 · 独立実装 1（厳密 1） · 文献値 1 | 0.59 (`substitutional_lattice_binomial_single_fraction`) | ✅ declared |
| `dfpt` | `dfpt` ↔ 解析解; `property_tensors` ↔ 解析解; `elasticity` ↔ 解析解; `phase_stability` ↔ 解析解; `cluster_expansion` ↔ 解析解; `cluster_expansion` ↔ `inline_exact_enumeration`（全状態和）; `melt_growth` ↔ 解析解; `vapor_growth` ↔ 解析解; `vapor_growth` ↔ 文献値; `solid_state_synthesis` ↔ 解析解; `post_growth_annealing` ↔ 文献値; `post_growth_annealing` ↔ 解析解; `container_compatibility` ↔ 解析解; `powder_xrd` ↔ 解析解; `pourbaix_leaching` ↔ 解析解; `ttt_kinetics` ↔ 解析解; `distribution_average` ↔ 解析解; `cef_superposition` ↔ 解析解; `fitting` ↔ `resonance`; `fitting` ↔ 文献値; `multiplet_lattice` ↔ スイート内 ED | 解析解 21 · 独立実装 3（厳密 2） · 文献値 3 | 0.29 (`pourbaix_leaching_nernst_pka_and_selective_wash`) | ✅ declared |
| `boson` | `boson` ↔ 解析解; `boson` ↔ `impurity`（ED）; `jkgamma` ↔ 解析解; `jkgamma` ↔ `ftlm`（ED）; `statevector` ↔ スイート内 ED; `statevector` ↔ 解析解; `lattice_graph_components` ↔ `lattice_graph`（ED）; `resonance` ↔ 解析解; `frames` ↔ 解析解; `frame_benchmark` ↔ `lab`（ED）; `versor` ↔ 解析解 | 解析解 6 · 独立実装 5（厳密 5） | 0.37 (`resonance_la139_pure_nqr_and_al27_abragam`) | ✅ declared |
| `cpp` | `fluctuation_dynamic`, `fluctuation_filon` ↔ `fluctuation_dynamic`（自由フェルミオン厳密解）; `tj_model` ↔ `tj_model`（ED）; `sse_qmc` ↔ `ftlm`（ED）; `mps_dynamics`, `cce` ↔ `mps_dynamics` | 独立実装 4（厳密 3） | 0.13 (`sse_qmc_thread_0ulp_and_python_vs_ed`) | ✅ declared |
| `vdw` | `spin_crossover` ↔ 解析解; `spin_crossover` ↔ `spin_crossover`（全状態和）; `spin_crossover` ↔ `inline_exact_enumeration`（全状態和）; `vdw_magnetism` ↔ 解析解; `spin_orbit_pairing` ↔ `fluctuation_pairing`; `spin_orbit_pairing` ↔ 解析解 | 解析解 9 · 独立実装 3（厳密 2） | 0.5 (`spin_orbit_quantum_geometric_stiffness_vs_phase_twist_and_metric`) | ✅ declared |
<!-- verification-matrix:end -->

表と図は `python tools/update_verification_map.py` が [`docs/verification_map.json`](./docs/verification_map.json) から生成します。「最悪の 実測／許容」は、スイート内の検算のうち比が最大のものです。比が 1 未満なら合格です。モジュール名の後の（ED）などは、参照が厳密計算であることを表します。厳密計算とは、厳密対角化（ED）、全状態和、自由フェルミオン厳密解のいずれかです。このような検算は、指定した模型・サイズ・パラメータ・観測量について、参照側の近似誤差を含まずに検証対象の手法の差を評価します（マップではオレンジの線）。判定欄の `declared` はすべての検算の参照が強いこと、`mixed` は一部の検算が弱いこと、`WEAK` はすべてが弱いことを表します。各検算は申告された模型・境界条件・計算メッシュでの比較です（たとえば `vdw` における SOC ゼロでの `fluctuation_pairing` との他実装照合は Pauli 感受率と Stoner 指標を対象としており、特定の物質で臨界磁場や転移温度を定量利用する場合は、磁場方向・相互作用の規格化・温度および運動量メッシュの刻み幅収束を個別に確認してください）。各スイートが扱う物理課題と手法は [`docs/cross_verification_matrix.ja.md`](./docs/cross_verification_matrix.ja.md) にまとめています。

## 代表ベンチマーク

全 21 項目の詳細なメモリ量・秒数・再現条件は [`docs/benchmarks.md`](./docs/benchmarks.md) に収録しています。

| 分野 | 代表規模 | 代表的な結果（Apple M5 Max） |
| :--- | :---: | :--- |
| Pauli 安定器・Toric Code | `4,096` / `1,000,000` スピン | 多項式時間 Clifford 計算・`500×1000` 閉ループ Born ピン留め `58.2 ms` |
| 2D/3D Kitaev Majorana & QMC | `864`（`6³`）/ `100,000` スピン | 56 レプリカ 3D ループ増殖相転移・Chebyshev 端波束伝播 `28.2 ms` |
| フラストレート $S = 1/2$ CAMPS | `36` スピン（`6×3` 円筒, $2^{36}$） | ゼロ磁場 Majorana 解との差 $5.6 \times 10^{-16}$・25 点 `[111]` 磁場走査 |
| Fermionic / Hybrid CAMPS・セクター ED | `24`–`32` モード（`6×2`, `3×2×2`, `4×2×2`） | $\dim \le 860{,}000$ Kronecker ED（`2–12 s`）・32 量子ビット二層 12 コセット CAMPS |
| スピン 1 SPT 鎖・拡張ボソン | `14`–`64` サイト（$d = 3, n_{\max}+1$） | `L = 14` 周期鎖 Haldane ギャップ（`4.65 s`）・`L = 20` Bethe 仮説 $K_{\mathrm{LL}}$ 照合 |
| 有限温度 Purification & METTS | `32` サイト（1D）/ `24` スピン（`4×3` 円筒） | `L = 32` $U(1)$ Purification（`2.91 s`）・`5×2` Kubo $\chi(T)$（`6.04 s`）・多準位 CEF METTS |
| $3\times 3$ 動的応答 & NMR $1/T_1(T)$ | `6`–`12` サイト（$d \ge 2$） | Barthel 非対角 DM/CEF $S_{\alpha\beta}(\mathbf{q}, \omega; T)$ と SI 単位系 Moriya $1/T_1(T)$（`2.26 s`） |
| 2D フラストレート磁化プラトー & NMR | `12`–`36` スピン（`bernu_12`, カゴメ `P=27,36`, SS `2×2`） | 三角 $1/3$ `uud`（2:1 ${}^{59}\mathrm{Co}$ NMR, `0.34 s`）・全域 `N=27` & `N=36` カゴメ $5/9, 7/9$ プラトー候補と $\Delta m = 2/9$ ジャンプ（$\dim \le 9.4 \times 10^7$）・SS $\chi = 1$ CAMPS と ${}^{11}\mathrm{B}$ 分裂 |
| フェルミオンセクター・有限温度 SIAM & DMFT | `N_orb = 2..5`（対話 `N_b = 2..4`） | 多セクター厳密 $G(i\omega_n; T)$・Bethe 格子 Mott クロスオーバー（`~0.25 s`）・2 サイト二層 CDMFT（`~0.9 s`） |

## インストールとクイックスタート

> **注記（`Python >= 3.10`）**：直接 `import equipoise` する場合は **Python 3.10 以上**が必要です（Fock 空間ビット演算の `int.bit_count()` 等を使用しているため、macOS 標準の `/usr/bin/python3` [3.9] では動作しません。MCP 経由では `mcp_entry.py` が `uv` で自動解決します）。

```bash
# 1. 純 Python + NumPy（ビルド不要；Python >= 3.10、NumPy >= 2.0）
pip install -e .

# 2. オプション：C++20 + Eigen + pybind11 + kamestm 高速化拡張のビルド
python3 -m pip install pybind11
python3 cpp/setup.py build_ext --inplace
```

```python
import numpy as np
import equipoise as eq

# 1. 全 29 スイートの複数手法・相互検算一括実行と基底状態／有限温度の横断比較
report = eq.verify_cross_methods("all", raise_on_failure=True)  # 29/29 スイートの相互検算
spec = eq.SpinModelSpec(family="jkgamma_j3", l1=3, l2=2, boundary="cylinder", J=0.35, K=1.0, Gamma=0.15, h111=0.20)
audit = eq.analyze_model(spec)
cmp_gs = eq.compare_solvers(spec, solvers=["ed", "camps", "mps"], chi_max=20, n_sweeps=6)
cmp_th = eq.compare_finite_t_solvers(
    eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="open", Jx=2.0, Jy=2.0, Jz=0.0),
    temperatures_K=[6.0, 20.0, 60.0],  # free_xx_exact / exact_full / sector_exact / purification / ftlm を一括照合
)

# 2. CEF+SOC 単一イオン -> 2 サイト Lowdin 交換 -> Kubo chi(T) + 35Cl NMR / ESR 通しパイプライン
pipe = eq.run_downfolding_pipeline([
    {"stage": "single_ion", "shell": "t2g5", "soc": 400.0, "U": 2500.0, "hund": 300.0},
    {"stage": "project", "keep": "lowest_kramers_doublet"},
    {"stage": "exchange", "bonds": {"z": {"angle": 90, "t2": 150.0, "t1": 25.0, "t3": -40.0}}},
    {"stage": "lattice", "family": "jkgamma_j3", "l1": 2, "l2": 2, "boundary": "torus", "solver": "ed"},
    {"stage": "observe", "temperatures_K": [5.0, 20.0, 100.0], "nmr": {"isotope": "35Cl", "hyperfine_T_per_muB": 1.2}},
])

# 3. 保存セクター有限温度 Green 関数と単一バンド Bethe ED-DMFT 半充填 Mott クロスオーバー（k_B T / D ~ 0.05）
dmft_fl = eq.run_ed_dmft(U_meV=2.0, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4)
dmft_mi = eq.run_ed_dmft(U_meV=7.2, t_meV=1.0, temperature_K=1.2, lattice="bethe", n_bath=4, initial_guess="insulating")
assert dmft_fl.quasiparticle_weight_z > 0.60 and dmft_mi.quasiparticle_weight_z < 0.06

# 4. フラストレート 2D 磁化プラトー（U(1)_Sz 下側凸包 + OYA 整合監査 + 三角 uud 2:1 59Co NMR 分裂）
sp_tri = eq.SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.2)
plat = eq.solve_magnetization_plateaus(sp_tri)
nmr_uud = eq.simulate_plateau_nmr_spectrum(sp_tri, target_m_over_msat=(1, 3), isotope="59Co", b_ext_T=10.0, hyperfine_T_per_muB=-5.0)
assert nmr_uud["num_distinct_nmr_sites"] == 2  # 2:1（up 8サイト : down 4サイト）二峰性分裂
assert [g["multiplicity"] for g in nmr_uud["sublattice_internal_fields"]] == [8, 4]

# 5. ゼロオーバーヘッド任意結晶グラフ（z=5 Ghosh-Shastry Maple-Leaf 定理 & ペアホッピング込み回転不変 Kanamori 2軌道鎖）
g_maple = eq.CrystalSpinGraph.maple_leaf_2d(2, 1, J_dimer=2.5, J_tri=1.0, J_hex=1.0, bc_x="periodic", bc_y="periodic")
assert abs(eq.run_experiment(g_maple.to_spec(), solver="ed")["observables"]["energy_per_spin"] - (-0.375 * 2.5)) < 1e-11
fg_2orb = eq.FermionGraphModel.two_orbital_chain_or_ladder(n_cells=2, U_a=4.5, U_b=4.5, U_interorb=None, kanamori_J_H=0.5)
res_2orb = eq.run_experiment(fg_2orb.to_spec(), solver="ed", compute_gap=True)

# 6. ハミルトニアン対称性の自動検出と Wigner-Eckart / スピン空間既約表現縮約（この XXZ Bernu-12 三角格子で次元 55 倍圧縮、等方 Heisenberg 点では 157 倍）
sym = eq.SymmetryReducedSolver(sp_tri)
th_sym = sym.solve_thermodynamics([5.0, 20.0], method="exact_irrep_lehmann")

# 7. Loudon-Fleury 磁気ラマン散乱（自由 Majorana BdG 対 スピン ED / CAMPS）と Kramers-Heisenberg 内殻正孔 RIXS
sp_kit = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", Kx=-2.8, Ky=-3.2, Kz=-6.4)
ram_maj = eq.compute_magnetic_raman(sp_kit, polarization="Eg_1", method="free_majorana")
ram_ed = eq.compute_magnetic_raman(sp_kit, polarization="Eg_1", method="exact_lanczos_ed")
assert np.max(np.abs(ram_maj.intensity_per_site - ram_ed.intensity_per_site)) < 1e-12
rixs = eq.compute_rixs_spectrum(sp_kit, q_vectors=[[0.0, 0.0], [np.pi, 0.0]], method="kramers_heisenberg", gamma_core_meV=2.0)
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

- **検算の強さの明示**：テストと相互検算の規則は [`docs/verification_policy.ja.md`](./docs/verification_policy.ja.md) にまとめています。各検算は参照の種類（解析解・独立実装・文献・自己整合・同一コード回帰）を明示し、確率的な結果は標準誤差単位で比較し、総和則・正値性はクリップ前の生データで監査し、フィットしたパラメータは held-out データで検証します。`equipoise verify` の各項目は構成チェック（`verification.CheckRecord`）を列挙し、弱いものを `WEAK` と表示します。それを図にしたものが[検証マップ](https://northriv.github.io/equipoise/verification_map.html)です。CI では `tools/check_verification_rules.py` が、タグのない新しい数値期待値と NaN で合格してしまう判定を拒否します。

- **CEF 切断条件と残余 Van Vleck 補正の範囲**：基底多重項への射影が妥当なのは $k_B T_{\max} / \Delta_{\mathrm{CEF}} \ll 1$（すなわち $\Delta_{\mathrm{CEF}} / (k_B T_{\max}) \gg 1$）**かつ** $\lVert H_{\mathrm{exchange}} \rVert / \Delta_{\mathrm{CEF}} \ll 1$ の双方が満たされる場合のみです。`LocalMultipletExpansion` において保持・非保持空間の交差項 `chi_unkept_residual_vv`（$m < d_{\mathrm{keep}} \leftrightarrow n \ge d_{\mathrm{keep}}$）のみを加算する方式は、**非保持準位（$n \ge d_{\mathrm{keep}}$）の熱占有および交換混合が十分小さい領域での近似**です。またボンドごとの 1 イオン CEF 差し引きは 2 サイト加法模型内でのオンサイト項の代数的二重計数除去であり、多体環交換等の高次補正まで保証するものではありません。
- **動的感受率テンソルの揺動散逸定理（FDT）**：$S_{\alpha\beta}(\mathbf{q}, \omega) = \int dt\,e^{i\omega t}\langle \delta\mathcal{M}_\alpha(\mathbf{q}, t)\delta\mathcal{M}_\beta(-\mathbf{q}, 0)\rangle_T$ の規約において KMS 条件は $S_{\beta\alpha}(-\mathbf{q}, -\omega) = e^{-\beta\hbar\omega} S_{\alpha\beta}(\mathbf{q}, +\omega)$ であり、SI／一般単位での散逸感受率行列は $\chi''_{\alpha\beta}(\mathbf{q}, \omega) = \frac{1}{2\hbar}[S_{\alpha\beta}(\mathbf{q}, +\omega) - S_{\beta\alpha}(-\mathbf{q}, -\omega)] = \frac{1 - e^{-\beta\hbar\omega}}{2\hbar} S_{\alpha\beta}(\mathbf{q}, \omega)$ です（コード内の `chi_imag_tensor` は $\hbar = 1$ のエネルギー単位 `meV^-1` で格納）。
- **METTS の崩壊基底と Purification の系統誤差**：素数・素数冪次元（$d = 2, 4$, 奇素数）では完全 MUB を用い、一般の合成次元 $d \ge 6$ では実行時に全基底対・全ベクトル対で $\lvert \langle b_i \vert b'_j \rangle \rvert^2 = 1/d$ を検証し、不成立時は直交基底 $(I_d, F_d)$ へフォールバックします。低温での $\chi_{\mathrm{METTS}} \sim \chi_{\mathrm{GS}}$ 対 $\chi_{\mathrm{Purification}} \sim \chi_{\mathrm{GS}}^2$ は非縮退系で期待される傾向であり一般計算量の保証ではありません。Purification にはモンテカルロ統計雑音はありませんが、MPS 切断誤差や虚時間 Trotter/TDVP 刻み誤差という決定論的系統誤差が残ります。
- **近似 MPS 上の $H^2$ 分散・`TV = 0` の対象分布・`LimitCertificate`**：$\sigma_H^2$ は**与えられた近似変分 MPS 上での無追加近似な $\langle H^2 \rangle - \langle H \rangle^2$ 期待値評価**です。`LimitCertificate` は検証した有限サイズ・有限パラメータ範囲における**実測収束次数の監査（経験的収束検証）**であり数学的証明ではありません。また `TV = 0` は各サンプラ固有の対象分布間の一致を指し（[`docs/physics_validation.ja.md` 第 1 節](./docs/physics_validation.ja.md#1-アーキテクチャtv--0-の対象分布ユニタリー枠変換unitaryframe)参照）、QMC 熱平均や $M_2$ の有限サンプル推定には統計誤差が伴います。
- **Wannier 4 添字 $U_{mnpq}$ 対 $O(N_{\mathrm{orb}})$ Kanamori・`TB2J` 対 Löwdin・`ValidationCertificate` の保証範囲**：一般の複素 Wannier 軌道ゲージ変換 $W \in U(N_{\mathrm{orb}})$ 下で多体スペクトルを厳密不変に保つには $(H_1, U_{mnpq})$ の同時変換（`rotate_four_index_coulomb_tensor`）が必要であり、3 パラメータ実 Kanamori 形が閉じるのは実直交変換 $O(N_{\mathrm{orb}})$ に限られます（`project_four_index_to_kanamori`）。`parse_tb2j_exchange` は参照磁気状態周りの磁気力定理 Green 関数交換を取り込む機能であり、強相関 2 サイト Fock/Löwdin `derive_exchange_from_wannier` とは前提が異なります。また `ValidationCertificate` は**指定された模型ハミルトニアンおよび明示された表現・近似階層内での数理的・数値的整合性の記録**であり、模型仮定外の任意実物質との一致まで自動的に保証するものではありません。

## ドキュメント・メイキング・ライセンス

- **詳細ドキュメント**：[`docs/physics_validation.ja.md`](./docs/physics_validation.ja.md)（[English](./docs/physics_validation.md)） · [`docs/benchmarks.md`](./docs/benchmarks.md) · [`docs/references.md`](./docs/references.md) · [`cpp/README.md`](./cpp/README.md) · [`plugins/equipoise-spin-lab/README.md`](./plugins/equipoise-spin-lab/README.md)
- **背景・メイキング**：開発にあたっては **Gemini 4 Carbon** が数理設計と実装を担い、**Opus 5.0/5.5**、**Opus 5.6**、**Fable 5.2**、および **GPT 6.3 Astra** が Python の反証・完全列挙スクリプトや独立な厳密対角化による検算、文献照合を通じて仮借ない査読を行うサイクルを繰り返しています。
- **ライセンス**：Python コア（`src/equipoise/`, `tests/`, `examples/`）は [MIT License](./LICENSE)；`kamestm` / `kamepoolalloc` を同梱するオプション C++20 拡張（`cpp/`）は `MIT AND (Apache-2.0 OR GPL-2.0-or-later)`（[`cpp/LICENSE`](./cpp/LICENSE)）。

---

*この README は Gemini 4 Carbon によって生成されました。*
