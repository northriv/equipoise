# Agentic Quantum Spin Laboratory, Equipoise

[English](./README.md) | **日本語** | [インタラクティブ図一覧 (GitHub Pages)](https://northriv.github.io/equipoise/)

**Equipoise** は、研究者・学生・LLM エージェントが量子スピン 1/2 および強相関フェルミオン格子模型のハミルトニアン構築から対称性診断、複数ソルバーによる計算・相互検算、可視化までを一貫実行できる軽量な Python + NumPy 実験環境（オプション C++20 / NEON / `kamestm` 高速化カーネル同梱）です。大規模クラスター向けの最速専用ソルバーを目指すのではなく、**Agentic AI との親和性**と**一般的なノート PC で数ミリ秒〜数時間程度で完結する計算規模**の 2点を核に設計されています：

- **Agent 親和性と代数的ガードレール（LLM に未検証コードを都度書かせない設計）**: 宣言的模型仕様（`SpinModelSpec`）から Pauli 文字列ハミルトニアンを構築し、演算子規約・単位系・曖昧になりやすい条件の事前明示（`hamiltonian_preview` / `assumption_checklist`）、多項式時間の厳密交換関係・対称性診断（ $\lVert [H, W_p] \rVert_{\mathrm{HS}}$ 、4副格子 Klein 双対性、クラマース縮退）、および登録済み適用条件に基づく不適切ソルバーの拒否（`SolverRefusalError`）を経て、**ED ↔ CAMPS ↔ 自由 Majorana / 符号問題なし Majorana QMC / パウリ安定器**を同一模型定義上で横断比較し、エネルギー分散 $\sigma_H^2 / P^2$ ・統計誤差・有限サイズ制約・乱数シードを記録した検算証明書（`ValidationCertificate`）と CDN 不要のインタラクティブ HTML を出力します（`stdio` MCP サーバーとサーバー不要の通常 CLI に両対応）。
- **ノート PC 1台（数ミリ秒〜2時間程度）で完結する実用スケール**: 既知の可解なゲージ・安定器構造や Clifford エンタングルメント分離（[位置づけと先行研究](#位置づけと先行研究)）を適材適所で切り替えることで、対話的な対称性確認・小クラスタ相互検算（`P <= 18`）は**数ミリ秒〜数秒**、`3,757` ボクセルの直交3次元相図（`99.3 min`）・`36` スピン（ $\dim = 2^{36}$ ）磁場スキャン（`117.7 min`）・`864` スピン 56温度レプリカ 3D Majorana QMC（`103.9 min`）といった相図・有限サイズスケーリング計算も**一般的なノート PC 上の数十分〜2時間程度**で再現できます（偏りゼロ `TV = 0` の離散スピノル回転群 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ への棄却なし全単射 `Versor` や `1,000,000` スピン Toric Code 閉ループ Born pinning も同一基盤に統合）。

## 計算規模と実用性

Equipoise は、対象模型の対称性・可積分性に応じて計算表現を切り替えることで、指数関数的に増大する $2^P$ 次元ヒルベルト空間を直接保持せずに数値実験を行います（扱える状態・相互作用には各形式の制約があります）。

- **パウリ安定器状態（最大 4,096 スピン、2D トーリック符号閉ループでは 10,000〜1,000,000 スピン）**: $P(2P+1)$ bit のシンプレクティック表（`P = 144` で表本体 `5.1 KiB`、`P = 1,024` で `256.1 KiB`）のみで状態を表現し、大域 Clifford 発展と階層磁場ピン留め（`affine_flag_born_pin`）を多項式時間で処理します。さらに 2D トーリック符号では双対グラフ上のマトロイド全域森分解（`sample_closed_loop_config_graph`）により、密な RREF とビット単位で厳密一致する閉ループ配位をほぼ線形時間 $O(P\alpha(P))$ で生成します。
- **2D/3D Kitaev スピン液体（数百〜数千スピン、実時間伝播は 100,000 スピン）**: 固定 $\mathbb{Z}_2$ フラックスセクター内でスピン数に比例する $P \times P$ 自由マヨラナ行列へ厳密帰着し、チャーン数・3次元巻き数・マヨラナ Weyl 点・微視的 Kato 断熱4渦非可換ブレイディング・フラックスクエンチ動的スピン相関を計算します。
- **小規模完全状態ベクトル（最大 18 スピン、状態配列本体 `4.00 MiB`）**: 非可積分交換模型の準位統計や、安定器・自由マヨラナ簡約計算に対する機械精度での直接検算に用います。

| 模型・処理 | スピン数 `P` | 表現データ本体容量※ | 実測時間（Python + NumPy） | 実測時間（同梱 [`cpp/`](./cpp/README.md) 疎行列 / NEON） |
| :--- | :---: | :---: | :---: | :---: |
| Clifford 安定器 + `affine_flag_born_pin` | `144` | `5.1 KiB`（パック表） | encode `23.1 ms` / pin `2.4 ms` | encode `0.31 ms` / pin `0.02 ms` |
| Clifford 安定器 + `affine_flag_born_pin` | `1,024` | `256.1 KiB`（パック表） | `uint64` pin `645 ms` | `Sp(2048)` encode `31.8 ms` / pin `2.5 ms` |
| 2D Toric Code 閉ループ Born pinning | `10,000` / `1,000,000` | `1.2 KiB` / `122 KiB` | `10,000` スピン `14.7 ms` | **`1,000,000` スピン (`500×1000`) `58.2 ms`** |
| 2D Kitaev 微視的 Kato 4渦ブレイディング | `512` (`16×16`) | `2.00 MiB`（密）/ `~75 KiB`（疎） | 132段密対角化 `13.5 s` | **`SimplicialLDLT` 逆反復 `0.30 s`（45倍高速）** |
| 2D Kitaev 微視的 Kato 4渦ブレイディング | `4,608` (`48×48`) | `~660 KiB`（疎行列） | — | **`24.6 s`（SU(2) トレース `0.50002`）** |
| 2D Kitaev 符号問題なし Majorana QMC 熱力学 | `128` (`8×8`, 20レプリカ×70スイープ) | `32 KiB`（二部ブロック `G=MᵀM`） | `17.0 s`（9.1万 MC ステップ） | **GCD レプリカ交換 `0.65 s`（26倍高速）** |
| 2D ハニカム Majorana QMC スケーリング | `128`–`512` (`8²`–`16²`, 56レプリカ) | `32 KiB`–`512 KiB`（`G=MᵀM`） | — | **計3,440万 MC ステップ（非発散収束 `C_v ≈ 0.31–0.34`）** |
| 3D ハイパーハニカム Majorana QMC 相転移 | `108`–`864` (`3³`–`6³`, 56レプリカ) | `23 KiB`–`1.42 MiB`（`G=MᵀM`） | — | **計4,468万 MC ステップ（`L = 6` の `C_v` ピーク `10.72`, `χ_W = 76.9`）** |
| `[111]` 磁場付き反強磁性 Kitaev 模型 CAMPS (`C_flux` / `I` + `Cl_2` + MPS) | `18`–`36` (`3×3`–`6×3` 円筒, `dim = 2^36`, 25磁場点) | `~36 KiB`–`~540 KiB`（Pauli 表 + MPS） | `P=12` (`χ=8`) `0.5 s` | **`P=36` (`h=0`) 誤差 `5.6e-16` / `P=18` (`χ=48`) 最大誤差 `4.3e-4` (通常 MPS 比 最大 `49.6x`) / `2^36` 相図 (`117.7 min`)** |
| 磁場付き反強磁性 `J-K-Γ-J3` ハニカム模型 CAMPS + `H^2` 分散・`TV=0` magic | `16`–`32` (`4×2`–`5×3`, `4×4` 円筒, `dim = 2^32`) | `~48 KiB`–`~320 KiB`（Pauli 表 + `H^2` + MPS） | `P=12` (`χ=8`) `1.2 s` | **Néel `P=18` (`χ=32`) 誤差 `1.6e-4`・分散 `6.4e-4` (MPS 比 `3.3x` 改善) / `P=30, 32` 磁場応答 (`21.4 min`)** |
| 直交3次元 `(J, K, h_[111])` Kitaev–Heisenberg 相図（`2^18` ED + `2^16` ギャップ + `2^32` CAMPS） | `16`–`32` (`4×2` トーラス, `3×3`, `4×4` 円筒, `17×17×13` ボクセル) | `~320 KiB`–`4.00 MiB`（`2^18` 状態 / CAMPS） | `P=12` 断面 `0.8 s` | **`3,757` (`2^18`) ボクセル + `3,757` (`2^16` ギャップ) + `84` (`2^32` `4×4` CAMPS, `χ=32`) 8領域ラベル付け (`99.3 min`)** |
| 1D/2D Hubbard（2本鎖ラダー *d* 波）/ スピンレス `t-V` 粒子数セクター ED + 12コセット Fermionic CAMPS | `8`–`24` モード (`L=6..12`, `6×2`, セクター次元 `<= 650,000`) | `~16 KiB`–`4.96 MiB`（実数セクター状態；複素 `9.92 MiB`） | `t-V` `L=10` (`χ=8`) `0.67 s` (`S_EE` `60%` 削減) / 8点スキャン `5.9 s` | **`t-V` `L=10` `0.11 s` (`6.2x`) / 8点 `kamestm` `1.26 s` (`4.7x`) / `6×2` (`P=24`, `dim=627,264`) *d* 波 ED `11.7 s`** |
| 2D Kitaev 実時間マヨラナ端波束伝播 | `100,000` (`250×200`) | `~14 MiB`（ELLPACK-9） | — | **NEON Bessel–Chebyshev (`t=10`) `28.2 ms`** |
| 完全状態ベクトル 2スピン交換発展 | `18` | `4.00 MiB`（`complex128` 配列） | 72ゲート Floquet 発展 `33.7 ms` | — |

*※容量は各表現のデータ構造本体のサイズであり、Python プロセス全体のメモリ使用量ではありません。実測値は Apple Silicon macOS 上での計測結果です。*

![Kitaev トポロジカル・スピン液体と実時間ダイナミクスの数値検証](./docs/kitaev_showcase.png)

*インタラクティブ表示: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_explorer.html)（[ソース `./docs/kitaev_explorer.html`](./docs/kitaev_explorer.html)）— 4渦 Kato 非可換ブレイディング・カイラル端波束空孔迂回・Toric Code 閉ループ Born pinning*

![Kitaev ハニカム模型の有限温度 Majorana QMC 熱力学・半整数熱ホール伝導率・動的スピン構造因子](./docs/kitaev_thermodynamics_sqw.png)

*インタラクティブ表示: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_thermo_sqw.html)（[ソース `./docs/kitaev_thermo_sqw.html`](./docs/kitaev_thermo_sqw.html)）— Majorana QMC 分数化エントロピー・半整数熱ホール伝導率・動的スピン構造因子*

![2D Kitaev ハニカム模型の有限温度クロスオーバー収束と有限サイズスケーリング](./docs/honeycomb_2d_qmc.png)

*インタラクティブ表示: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/honeycomb_2d_qmc_explorer.html)（[ソース `./docs/honeycomb_2d_qmc_explorer.html`](./docs/honeycomb_2d_qmc_explorer.html)）— 2D ハニカム Majorana QMC 有限サイズスケーリング（`8²`–`16²`, 56温度レプリカ）*

![3D ハイパーハニカム (10,3)b Kitaev スピン液体の有限温度トポロジカル相転移と有限サイズスケーリング](./docs/hyperhoneycomb_3d_qmc.png)

*インタラクティブ表示: [**Live Demo (GitHub Pages)**](https://northriv.github.io/equipoise/hyperhoneycomb_3d_explorer.html)（[ソース `./docs/hyperhoneycomb_3d_explorer.html`](./docs/hyperhoneycomb_3d_explorer.html)）— 3D ハイパーハニカム `(10,3)b` ループ増殖相転移スケーリング（`3³`–`6³`, `P <= 864`）*

![[111] 磁場付き反強磁性 Kitaev ハニカム模型の CAMPS エンタングルメント分解と相転移ベンチマーク](./docs/kitaev_magnetic_field_camps.png?v=2)

![磁場付き反強磁性 J-K-Γ-J3 ハニカム模型の 7指標 CAMPS 検算・励起ギャップ軟化・30/32スピン円筒磁場応答](./docs/kitaev_jkgamma_magnetic_response.png)

![スピン1/2 Kitaev–Heisenberg ハニカム模型の直交3次元 (J, K, h_[111]) 相図・Klein 双対性・32スピン CAMPS 断面](./docs/kitaev_jkh_3d_phase_diagram.png)

*インタラクティブ 3D 相図: [**Live 3D Explorer (GitHub Pages)**](https://northriv.github.io/equipoise/kitaev_jkh_3d_explorer.html)（[ソース `./docs/kitaev_jkh_3d_explorer.html`](./docs/kitaev_jkh_3d_explorer.html)）— マウス回転可能な直交3次元 `(J, K, h_[111])` 相ドーム・`h_[111] / K / J` 任意断面スライス・`4×4` (`2^32` CAMPS) 照合*

## コア構成要素

1. **`VersorGroupM13` (`Versor`)** — メルセンヌ素数 $M_{13} = 8191 = 2^{13} - 1$ 上でスピン 1/2 回転群の有限体対応物 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ （位数 549,554,503,680、 $2^{39}$ の 99.96338%）を構成します。離散 U(1) 位相円 $\lvert U(1, \mathbb{F}_{8191^2}) \rvert = 8192 = 2^{13}$ と分岐なしの `O(1)` 離散対数表を用い、2本の特異 Hopf 円（ $2 \times 2^{13} = 2^{14}$ 元）と 8,189 個の一般二重位相軌道（各 $2^{26}$ 元）への層別分解に整合した添字（位相フィールドの分解・合成は 13-bit シフトのみ）と群元の間をテーブル参照および $\mathbb{F}_{8191^2}$ 乗算で相互変換します（38↔39 bit 直列化および添字上の群積・逆元演算を含む）。
2. **`FiniteUnitaryMeshM13`** — Chalker–Coddington ネットワークやマッハ・ツェンダー干渉計（MZI）と同型のブリックウォール散乱ネットワークを有限ユニタリー群 $U(2, \mathbb{F}_{8191^2})$ 上で構成した厳密な Floquet / Kac ウォークです。連続浮動小数点演算で問題になる長時間発展後のユニタリー性破れなし（`P_fail = 0`）で厳密な時間反転回復（代数的 Loschmidt エコー）を実現し、表示用の正定値エルミート行列リフトを備えています。
3. **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — パウリ安定器形式（互いに可換な多スピン・プラケット射影演算子で規定される状態、既定 `P = 144` スピン・最大 `P = 4,096` スピン）のシミュレータです。Koenig–Smolin 分解による $\mathrm{Sp}(2P, \mathbb{F}_2)$ 上の厳密一様な大域 Floquet Clifford 発展（`TV = 0`）、補助スピン（アンシラ）への射影測定、および縮退した古典イジング基底多様体から階層的クエンチ縦磁場で一意なスピン配置をピン留めする `uint64` ビットパック **アフィン旗 Born pinning**（`measure_z` / `affine_flag_born_pin`）を備えています。
4. **`ExchangeSpinSimulator` & `QuantumExpanderSimulator`** — 外場ゼロ（`B = 0`、1スピン・ゼーマン項なし）の 2スピン交換相互作用による Floquet スピン鎖シミュレータ（`P <= 18` スピン）です。等方ハイゼンベルク交換（全スピン $S_{\mathrm{tot}} = 0$ の共鳴原子価結合 RVB シングレット空間を保存し一様 SU(2) 回転に不変）、離散スピン反転パリティを保存する異方 XYZ 交換、およびスピン軌道結合異方性によりユニタリー・スピン回転対称性を破りつつ時間反転 $\Theta = (i\sigma^y)^{\otimes P}\mathcal{K}$ を保つ Dzyaloshinskii–Moriya（DM）反対称交換に対応します。Floquet 時間反転条件 $\Theta U_F \Theta^{-1} = U_F^{-1}$ の直接検算（`floquet_time_reversal_error`）、クラマース対縮約（`kramers_doublet_splittings`）、および隣接準位間隔比 $\langle r \rangle$ （`adjacent_gap_ratio`）を通じ、**Dyson の三重分類（円形アンサンブル COE / CUE / CSE）** と対称性の対応を検証できます（局所磁場付きの `QuantumExpanderSimulator` も同梱）。
5. **`KitaevToricCode` / `KitaevToricCode3D` & `KitaevHoneycombModel` / `KitaevHyperhoneycomb3D`** — 2次元・3次元のアーベル型および非アーベル／ワイル型トポロジカル・スピン液体と非平衡実時間発展の参照実装です。2D/3D トーリック符号（ $T^2, T^3$ ）をパウリ安定器形式で厳密表現し、`affine_flag_born_pin` による平坦 $\mathbb{Z}_2$ ゲージ配位サンプリング（`TV = 0`）、2D *e*–*m* 点対および 3次元の点電荷・閉磁束ループ間 Hopf リンク位相（`-1`、立方体 Bianchi 恒等式の検証を含む）、および境界変形可能な Kitaev–Preskill トポロジカル・エントロピー（ $S_{\mathrm{topo}} = -1$ bit）を計算します。ハニカムおよびハイパーハニカム `(10,3)b`（β-Li₂IrO₃ 型 3配位格子）模型では、静的 $H_K + H_\kappa$ と外場ゼロ（`B = 0, kappa = 0`）のカイラル 3ステップ 2スピン Floquet 交換 $U_z U_y U_x$ について、Fukui–Hatsugai–Suzuki チャーン数・Rudner–Lindner–Berg–Levin 3次元巻き数 $(W_0, W_\pi)$ ・3D マヨラナ Weyl 点通過時の断面チャーン数ジャンプ $C(k_1) \in \{0, \pm 1\}$ 、微視的 Kato 断熱4渦ブレイディングと物理パリティ 2状態への Spin(4) リフト、および**実時間非平衡ダイナミクス**（フラックスクエンチ行列式による厳密な動的スピン相関 $\langle \sigma_a^\alpha(t)\sigma_b^\alpha(0)\rangle$ と $2^P$ スピン時間発展の照合、および開境界円筒上でのサイト空孔を後方散乱なく迂回するカイラル・マヨラナ端波束伝播）を備えています。
6. **`CliffordAugmentedMPS` / `KitaevMagneticHoneycomb` & `JKGammaJ3Honeycomb`** — 外場や非 Kitaev 交換相互作用により $[W_p, H] \neq 0$ となって自由マヨラナ厳密可解性が失われる領域に対する Clifford 補助付き行列積状態（CAMPS）モジュールです。MPO ボンド次元膨張を起こさないランク1重み付き Pauli 和 $H_{\mathrm{eff}} = C^\dagger H C$ および厳密二乗演算子 $H^2$ （分散 $\sigma_H^2 = \langle H^2 \rangle - E^2$ ）上での 2サイト DMRG + 20コセット $\mathrm{Cl}_2 / (\mathrm{Cl}_1 \times \mathrm{Cl}_1)$ 変分エンタングルメント最小化、解析的フラックス単一サイト化回路 $C_{\mathrm{flux}}$ と恒等初期枠 $C_0 = I$ の二枠比較、恒等演算子層別化・右正準完全 Pauli サンプリング（`TV = 0`、i.i.d.）による非安定器度（Stabilizer Rényi Entropy / magic $M_2$ ）評価、および小規模系（`P <= 18`）での $2 \times 2$ Rayleigh–Ritz 部分空間射影付き 2パス Lanczos ギャップ $\Delta(\mathbf{B})$ ・動的スピン構造因子 $S(\mathbf{q}, \omega; \mathbf{B})$ 検算を統合しています。
7. **`QuantumLatticeModelSpec` (`SpinModelSpec`) / `FermionicLatticeModel` / `equipoise.lab`（スタンドアロン CLI & MCP Agentic Quantum Spin Laboratory）** — 6種のスピン 1/2 格子模型族（`kitaev_honeycomb`, `kitaev_heisenberg`, `jkgamma_j3`, `toric_code_2d`, `heisenberg_xyz_chain`, `hyperhoneycomb_3d`）と 3種の強相関 1D/2D フェルミオン模型族（1次元スピン付き `hubbard_1d`、2本鎖ラダー／2次元円筒 `hubbard_2d`、および1次元スピンレス `tv_chain_1d`、計 9模型族）を共通の宣言的仕様と Pauli 文字列ハミルトニアンで統合する実験・検証レイヤです。フェルミオン系では正準粒子数セクター $(N_\uparrow, N_\downarrow)$ / $N_{\mathrm{elec}}$ 上の行列フリー Lanczos ED（ $\dim_{\mathrm{sector}} \le 650{,}000$ 、たとえば $2^{24}$ Fock 空間の `6×2` ドープ 2本鎖 Hubbard ラダー $\dim = 627{,}264$ や三重項スピンギャップ $\Delta_{\mathrm{spin}}$ を $P \gt 18$ を超えて厳密計算）と、遠方の Jordan–Wigner 弦および大域フェルミオン・パリティ $(-1)^{\hat{N}} = \prod_q Z_q$ を厳密保存する **12コセット偶パリティ（ $\mathbb{Z}_2^F$ , $w^\dagger (Z_0 Z_1) w = +Z_0 Z_1$ ）Fermionic CAMPS**［Yosprakob et al. の 12 代表元に対応］および Wick 差し引き後の連結超伝導ペア相関 $P_\alpha^{\mathrm{conn}}(r)$ （自由電子極限 $U = V = 0$ で恒等的にゼロ；斥力 2本鎖ラダーでのラング・シングレット $P_{\mathrm{rung}}^{\mathrm{conn}}(r) \gt 0$ とサイト非共有直交ラング・レッグ間クロス相関 $P_{\mathrm{rung}\text{-}\mathrm{leg}}^{\mathrm{conn}}(r) \lt 0$ の実空間 $d_{x^2-y^2}$ 波符号反転診断を含む）を統合しています。実行前のハミルトニアン数式・規約確認（`hamiltonian_preview` / `assumption_checklist`）、 $2^P$ 行列を作らない多項式時間シンプレクティック演算による厳密交換子ノルム $\lVert [H, W_p] \rVert_{\mathrm{HS}} = \sqrt{2^{-P}\mathrm{Tr}([H, W_p]^\dagger [H, W_p])}$ ・時間反転・クラマース縮退・4副格子 Klein 双対性の自動診断、登録済み適用条件に基づき不適切なソルバー（静的 $\mathbb{Z}_2$ ゲージ場を持つ Kitaev 双線形模型専用の登録済み `majorana_qmc` 対象外である非 Kitaev スピン模型や Hubbard / $t\text{-}V$ 模型への QMC、許容次元を超える ED）を拒否して代替手法を返すガードレール（`SolverRefusalError`）、ハミルトニアン・収束基準・分散 $\sigma_H^2 / P^2$ ・統計誤差・有限サイズ制約・実行環境と乱数シードを分離記録する検算証明書（`ValidationCertificate`）、および外部 CDN 非依存のインタラクティブ HTML レポート出力を、**サーバー不要の通常 CLI（`python3 -m equipoise ...`）**と**標準ライブラリのみの `stdio` MCP サーバー（`python3 -m equipoise mcp`）**の双方から同一仕様で利用できます。

## 位置づけと先行研究

### `Versor` と有限体スピノル群の層別分解

同型 $\mathrm{SU}(2, \mathbb{F}_{p^2}) \cong \mathrm{SL}(2, \mathbb{F}_p)$ は古典的であり、メルセンヌ・ガウス体上の位数 $2^{13}$ の離散 U(1) 位相円は $\mathrm{GF}(q^2)$ 有限体フーリエ変換 [Reed–Truong] や Circle STARKs [Haböck–Levit–Papini] と同じ構造です。転送行列群 $\mathrm{SL}(2, \mathbb{F}_p)$ の素朴な番号付け（非零の第1列を番号付けし、`det = 1` で残る1自由度を添える）も棄却なしの `O(1)` 全単射であり、NumPy ではこちらの方が高速です（`examples/naive_sl2_ranking.py`）。

また $\lvert \mathrm{SL}(2, \mathbb{F}_{8191}) \rvert = 8191 \times 8190 \times 8192 = 2^{14} \cdot 4095 \cdot 8191$ の 2-Sylow 位数は $2^{14}$ であるため、 $\mathrm{SU}(2, \mathbb{F}_{8191^2})$ 自体は位数 $2^{26}$ の直積部分群を持ちません（極大トーラスの階数は 1、位数は $2^{13} = 8192$ です）。`Versor` では $p = 8191 \equiv 3 \pmod 4$ より非零の等方元が存在しない（ $a^2 + b^2 \equiv 0 \iff a = b = 0$ ）ことを使い、 $\lvert u_1 \rvert^2 + \lvert u_2 \rvert^2 \equiv 1$ をノルム $s = \lvert u_1 \rvert^2 \in \mathbb{F}_p$ で層別化することで、重複・空き番なしに次の分解を与えています：

$$
\lvert \mathrm{SU}(2, \mathbb{F}_{8191^2}) \rvert = 2 \times 2^{13} + 8189 \times 2^{26} = 549{,}554{,}503{,}680
$$

ここで第1項 $2 \times 2^{13}$ は $s \in \{1, 0\}$ に対応する 2本の特異 Hopf 円（`idx < 16384`、13-bit 位相1個）、第2項 $8189 \times 2^{26}$ は $s \in \{2, \dots, 8190\}$ に対応する 8,189 個の一般二重位相軌道（`q - 2` シフト後、独立な 13-bit 位相2個）です。一般層の各 $2^{26}$ 集合は群の部分群トーラスではなく、外側の $U(2, \mathbb{F}_{8191^2})$ 対角位相作用による集合としての自由軌道（離散版 Clifford トーラス）です。

### `FiniteUnitaryMeshM13`

有限体には正定値エルミート内積が存在しないため、 $\mathbb{F}_{p^2}$ 上の振幅には量子力学的なボルン確率解釈がありません [Schumacher–Westmoreland]。このネットワークは散乱格子構造を持つ有限群上の厳密なランダムウォークであり、物理的な波動光学・量子輸送シミュレーションではありません。厳密な時間反転可逆性は整数剰余演算の厳密性から従い、エルミート密度行列リフトも表示用の固定埋め込みであって時間発展する物理状態ではありません。

### `SymplecticCliffordSimulator` と `affine_flag_born_pin`

安定器スピン系の古典計算 [Aaronson–Gottesman] と Clifford 群の厳密一様サンプリング [Koenig–Smolin; van den Berg; Bravyi–Maslov] は確立した手法であり、Stim [Gidney] などの専用シミュレータはより高速にさらに大規模な系を扱えます（Gottesman–Knill の定理）。本実装は可換な安定器生成元のみを保持し、 $\mathbb{F}_2$ ガウス消去で射影測定を行います。「補助スピン付加 → ランダム Clifford 発展 → 時間反転 → 補助スピン射影」の構成は量子認証 [Barnum et al.] で知られる Clifford 認証符号 [Aharonov–Ben-Or–Eban] に対応します。

**Born pinning** は物理現象ではなく古典エミュレーション上の再現機構です。安定器状態 $\lvert \psi \rangle$ の $\sigma^z$ 基底サポートは、純 Z プラケット拘束（保存される $\mathbb{Z}_2$ フラックス条件）を満たす $2^{r_X}$ 重に縮退した古典イジング基底多様体 $A_\psi \subseteq \{0,1\}^P$ をなします。状態を単純にハッシュする方式は測定ごとに無相関なクエンチ乱数を引き直すことに相当し、1スピンずつの逐次測定順序を変えると結果が破綻します。これに対し `affine_flag_born_pin` は、サイト優先順 $\pi$ に沿って強さが階層分離したクエンチ・ランダム縦磁場を印加して基底配置を選ぶ操作と等価です：

$$
H_{\mathrm{pin}}(x) = \sum_{i=0}^{P-1} 2^{-i-1} \bigl(x_{\pi(i)} \oplus c_i\bigr), \qquad x^*(\psi) = \arg\min_{x \in A_\psi} H_{\mathrm{pin}}(x)
$$

等振幅ランダム磁場下のスピングラス基底状態探索（符号理論の最小ハミング重みコセットリーダー [Borges-Quintana–Borges-Trenard] と等価で一般に NP 困難）や、要素ごとのスコア最小化による consistent sampling [Rivest] を許容スピン配置の明示的列挙（ $O(2^P)$ ）にそのまま適用する場合と異なり、重みの幾何級数分離 $2^{-i-1} \gt \sum_{j \gt i} 2^{-j-1}$ によって上位サイトの最適選択が下位サイトの寄与で覆されることがなく、辞書式最適化（逆順 RREF、 $O(P^3)$ ）へ帰着します。すでに基底状態と整合する向きにスピンを射影固定しても残りのスピンの基底状態は不変であるため、同一の初期状態・固定サイト優先順 $\pi$ ・マスク $c$ の下で途中に非可換操作を挟まない限り、任意の逐次 $\sigma^z$ 測定順序に対して結果が完全一致し（`measure_z` は 1スピンあたり $O(P^2)$ の差分更新により全 $P$ スピン逐次測定も総計算量 $O(P^3)$ で実行）、一様なクエンチ乱数 $c \in \{0,1\}^P$ が誘導する確率分布は $\mathbb{Z}_2$ ゼロモード並進対称性によりボルン分布と厳密に一致します（`TV = 0`；測定途中に非可換な局所スピン回転を含む場合は、Bell / Kochen–Specker の文脈依存性により固定された非文脈的割当てで量子統計を一般に再現することはできません：`examples/born_pinning_consistency.py`）。

### `ExchangeSpinSimulator` と Dyson の三重分類

交換相互作用模型（ハイゼンベルク RVB シングレット、XYZ 模型、Dzyaloshinskii–Moriya 相互作用）と隣接準位間隔比 $\langle r \rangle$ [Oganesyan–Huse; Atas et al.] は物性理論の標準的な枠組みであり、本実装は異なる対称性条件を一つの参照コード上で比較・検算するための環境です。ここでは次の 3条件が物理的に独立である点が重要です：

1. 外部磁場がないこと（ $\mathbf{B} = \mathbf{0}$ ）
2. スピン回転対称性があること（ハイゼンベルクの連続 SU(2) 対称性や XYZ の離散パリティ；3軸 DM 異方性で破れる）
3. Floquet 演算子が時間反転対称性を満たすこと：

$$
\Theta U_F \Theta^{-1} = U_F^{-1}, \qquad \Theta = (i\sigma^y)^{\otimes P}\mathcal{K}, \qquad \Theta^2 = (-1)^P
$$

各結合ハミルトニアンが $\Theta$ 不変であっても、非回文的（カイラル）な時間順序では一般に $\Theta U_F \Theta^{-1} \neq U_F^{-1}$ となって奇数 $P$ （ $\Theta^2 = -1$ ）でもクラマース縮退が解け、他の保存対称性や可積分性が残らない非可積分領域では CUE 型の準位統計を示します。一方、回文的サイクル（`palindromic=True`）では $\Theta U_F \Theta^{-1} = U_F^{-1}$ が成立し、奇数 $P$ の XYZ + DM 系で全準エネルギーがクラマース二重縮退します。縮退スペクトルにそのまま隣接間隔比を適用すると対内のゼロ間隔により $\langle r \rangle = 0$ となるため、CSE との比較には $S^1$ 分岐切断に不変なクラマース対縮約（`kramers_doublets=True`）が必須です（`examples/exchange_dyson_threefold.py`）。なお有限サイズ（ $P \le 12$ ）での数値的 $\langle r \rangle$ が COE / CUE / CSE 予測値に近いこと自体は経験的指標であり、対称性クラスの代数的決定や熱力学極限でのスペクトルギャップ・ユニタリー *t*-design 収束率の証明とは区別されます。

### `KitaevToricCode` / `KitaevHoneycombModel` と 3次元・実時間拡張

2D/3D $\mathbb{Z}_2$ トーリック符号 [Kitaev 2003]、トポロジカル・エントロピー [Kitaev–Preskill]、2D ハニカムおよび 3D ハイパーハニカム `(10,3)b` マヨラナ厳密解とマヨラナ Weyl 半金属 [Kitaev 2006; Mandal–Surendran; Hermanns–O'Brien–Trebst]、格子チャーン数 [Fukui–Hatsugai–Suzuki]、渦束縛ゼロモードの非可換統計 [Ivanov]、異常カイラル Floquet 相の 3次元巻き数分類 [Rudner–Lindner–Berg–Levin; Po et al.]、サイト空孔欠陥 [Willans–Chalker–Moessner]、およびフラックスクエンチ行列式による厳密な動的スピン相関 [Knolle et al.] はいずれも確立した凝縮系理論の構成であり、本パッケージは異なる計算表現（安定器・自由マヨラナ・ $2^P$ 状態ベクトル・断熱ホロノミー・Bogoliubov クエンチ行列式）を同一模型群で横断照合する参照実装です（`examples/kitaev_topological_phases.py`, `examples/kitaev_3d_and_dynamics.py`）。

- **異常カイラル Floquet 相**: 通常のバンドチャーン数 $\nu_F = W_\pi - W_0$ だけでは異常 Floquet 相（ $W_0 = W_\pi = \pm 1 \implies \nu_F = 0$ ）を識別できないため、`floquet_winding_numbers` によって 0 ギャップと $\pi$ ギャップのミクロ運動巻き数 $(W_0, W_\pi)$ を個別に評価します。
- **微視的 Kato 断熱4渦ブレイディング**: `braid_four_vortices_kato`（および疎行列 `SimplicialLDLT` 版 `KitaevHoneycombCpp`）は既知の Ivanov 行列を埋め込むのではなく、 $P \times P$ 微視的マヨラナ・ハミルトニアン $K(u(\theta))$ 上で格子交換経路に沿ったボンド結合 $u_e(\theta) = \cos\theta$ を連続変形し、各段階の瞬時 4零モード射影演算子 $P_4(\theta)$ から極分解による Kato 平行移動 $V \leftarrow P_4\,\mathrm{polar}(P_4^T V)$ を積み上げた後、静止した傍観渦トレース条件（ $\mathrm{Tr}\,O \gt 0$ ）で基点非依存に定めたサイト $\mathbb{Z}_2$ ゲージ閉包を行って $\mathrm{SO}(4)$ ホロノミーを算出します。さらに `spinor_fock_lift_so4` により物理的な $\mathbb{Z}_2$ ゲージ・パリティ射影後の 2状態トポロジカル量子ビット作用 $U_{\pm}^{\mathrm{phys}} \in \mathrm{SU}(2)$ へリフトし、渦間距離の増大とともに Ivanov の非可換 Ising エニオン極限へ収束することを検証できます：

$$
\lVert [O_{12}, O_{23}] \rVert_F \to \sqrt{6}, \qquad \frac{1}{2} \left\lvert \mathrm{Tr}\!\left(U_{12}^{\mathrm{phys}} U_{23}^{\mathrm{phys}} U_{12}^{\mathrm{phys}\,\dagger} U_{23}^{\mathrm{phys}\,\dagger}\right) \right\rvert \to \frac{1}{2}
$$

- **有限温度 Majorana QMC（2D クロスオーバー収束 vs 3D 有限温度相転移）と半整数量子化熱ホール伝導率**: `thermodynamics_majorana_qmc`（および C++ 二部ブロック `O(1)` 差分更新・極低温の離散幾何滞在時間付き BKL 棄却なし選択＋2段階プラケット遅延受理（Delayed Acceptance）Metropolis・Apple GCD 並列レプリカ交換版 `KitaevHoneycombCpp` / `KitaevHyperhoneycomb3DCpp`）は、全域森ゲージ固定後の独立な $\mathbb{Z}_2$ ボンド上で負符号問題のないフェルミオン自由エネルギー重み $Z_F(u, \beta)$ を詳細釣り合いを一切崩さずにサンプリングします [Bortz–Kalos–Lebowitz; Christen–Fox; Nasu et al. 2014; Nasu–Udagawa–Motome 2014]。ボンド反転に対して反対称な局所プラケット近似 $\widetilde{\Delta}_e(u \oplus e) = -\widetilde{\Delta}_e(u)$ に基づく Christen–Fox 2段階遅延受理確率 $p_e^{\mathrm{DA}}(u) = \min(1, e^{\widetilde{\Delta}_e(u)})\min(1, e^{\Delta_e(u) - \widetilde{\Delta}_e(u)})$ を、低温 BKL タワー選択（ $\Sigma(u) \le 3$ 、離散幾何滞在時間 $P(K = k) = (1 - p_{\mathrm{av}}(u))^{k-1} p_{\mathrm{av}}(u)$ をスイープ境界を跨いで引き継ぎ 1スイープ＝ $N_{\mathrm{flip}}$ 試行ごとに等間隔測定）と高温 2段階遅延受理試行（ $\Sigma(u) \gt 3$ ）の双方で共通のボンド遷移率として用いることで、 $\Sigma = 3$ 切替境界を含め全状態空間で 1試行遷移核が恒等一致（ $P_{\mathrm{BKL}} \equiv P_{\mathrm{DA}}$ 、`TV = 0`）します（小規模厳密ボルツマン分布 `exact_plaquette_flux_distribution` との全変動距離照合および 2D `12×12` 比熱ピーク $T_L$ での自己相関補正済み有効サンプル速度 $N_{\mathrm{eff}}/\mathrm{s}$ 約 `4.7` 倍高速化を `audit_qmc_single_chain` で検算済み）。ともに `N_T = 56` 温度レプリカ並列交換・10ビン Jackknife 誤差評価で行ったスケーリング計算において、2次元ハニカム（`L = 8, 10, 12, 16` すなわち `P = 128, 200, 288, 512` スピン；熱化＋測定スイープ `800+3,200`, `300+1,200`, `120+480`, `90+360`、独立余木ボンド `65`–`257`/スイープ、総計 3,439万 MC ボンド反転ステップ、最小レプリカ交換率 `52%`）では点状 vison の熱励起により $T_L / J \approx 0.048$ の低温比熱ピーク（`0.31 -> 0.34 -> 0.30 -> 0.34±0.02`）も 6角形フラックス帯磁率 $\chi_W(T) = L^2 \mathrm{Var}(\bar{W}_p) \to 1$ （自由 vison 気体極限、`<= 1.22`）もサイズに対して発散せず同一曲線へ収束します。対照的に 3次元ハイパーハニカム `(10,3)b`（`L = 3, 4, 5, 6` すなわち `P = 108, 256, 500, 864` スピン、最大 $\dim = 2^{864}$ ；熱化＋測定スイープ `800+3,200`, `280+1,020`, `50+200`, `90+360`、独立反転ボンド `72`–`504`/スイープ、総計 4,468万 MC ボンド反転ステップを実固有値計算 3,359万回で実行、`L = 6` の `450` スイープ `91.9 min` を含む計 `103.9 min`、最小レプリカ交換率 `25%`）では10角形フラックス励起が閉ループ拘束（有限の弦張力）を受けるため、 $T / J \approx 0.021\text{–}0.024$ （`L = 4`–`6`）に比熱ピーク（`0.30 -> 3.57 -> 6.09 -> 10.72±2.07`）およびループ帯磁率 $\chi_W$ のピーク（`14.9 -> 29.1 -> 46.7 -> 76.9`）がサイズとともに急成長する有限温度ループ増殖転移が現れ（`L = 3` のみピークが低温側 $T / J \approx 0.007\text{–}0.015$ に位置）、かつ 1次モーメント自由エネルギー積分 $\beta F(\beta) = -\ln 2 + \int_0^\beta E(\beta')\,d\beta'$ によるエントロピー $S(T)$ から両次元とも中間温度で普遍的な $(1/2)\ln 2$ 分数化エントロピープラトーと高温遍歴マヨラナピーク（ $T_H / J \approx 1.43\text{–}1.50$, $C_v \approx 0.152$ ）を共有することが直接比較できます（なお本計算は転移の次数を決定するものではありません：全方向周期境界の本データでは `L = 4`–`6` の比熱ピークがほぼ体積に比例して成長し（ $C_v^{\max} / L^3 \approx 0.05$ ）、`L = 6` では隣接温度点間でエネルギーと $\langle W_p \rangle$ が急変（`0.93 -> 0.53`）しますが、`L = 5, 6` の `50+200`, `90+360` スイープは短く、転移点近傍の緩和の遅さは Jackknife 誤差 `±2.07` にも現れています。一方、 $a, b$ 方向開放境界・同サイズ（`L <= 6`）の先行研究 [Nasu et al. 2014] は等方点で $T_c / J \approx 0.0156$ （原論文の規約 $J_x + J_y + J_z = 1$ で `0.00519(9)`）とより緩やかなピーク成長を報告し、その計算の範囲では連続転移に見えるとしています。境界条件・サイズ・統計量が異なるため両者は直接比較できず、次数と $T_c$ の確定にはエネルギーヒストグラム解析を含むより長い統計平均と大きなサイズを要します；小規模系では `thermodynamics_exact_sectors` による物理フェルミオン・パリティ射影付き厳密和が $2^P$ スピン完全対角化と機械精度で一致）。また `thermal_hall_conductance` は BdG Berry 曲率積分により非可換 Ising 相での半整数量子化プラトー $\kappa_{xy}/T \to \pm (1/2)(\pi k_B^2 / 6\hbar)$ を計算します [Sumiyoshi–Fujimoto; Nasu–Yoshitake–Motome]。
- **フラックスクエンチ動的スピン構造因子と可解性の境界**: `dynamical_spin_correlations` および `dynamical_structure_factor` は、相互作用表示で $O(P)$ 真空位相回転を相殺した 2-vison クエンチ行列式により動的スピン構造因子 $S^{\alpha\alpha}(\mathbf{q} = \mathbf{0}, \omega)$ を計算し、ギャップレス Dirac 相（ $\kappa = 0$ ）でもスピン励起が厳密な 2-vison フラックスギャップ $\Delta_{2v} \approx 0.27 J$ を持つことおよび非可換相（ $\kappa \neq 0$ ）での vison–マヨラナ束縛共鳴ピークを検証します（一般の 1スピン・ゼーマン磁場 $\mathbf{B} \neq \mathbf{0}$ や等方ハイゼンベルク項を直接加えると $[W_p, H] = 0$ が破れて自由マヨラナ可解性の外に出ます）。
- **非可積分 `[111]` 磁場付き反強磁性 Kitaev 模型のフラックス安定器分離 + 双方向 `kamestm` CAMPS（`camps.py` / `camps_eigen.hpp` / `jkgamma_eigen.hpp`）**: $[W_p, H] \neq 0$ となる外場領域 $H = +\sum_{\langle a,b \rangle_\gamma} \sigma_a^\gamma \sigma_b^\gamma - \sum_i \mathbf{h}_{[111]}\cdot\boldsymbol{\sigma}_i$ （Pauli ノルム $h = \lvert \mathbf{h}_{[111]} \rvert / \lvert J_K \rvert$ 、スピン 1/2 規約 $K = 1, S = \sigma / 2$ の磁場比では $h_{\mathrm{spin}} / K = h / 2$ ）に対し、独立プラケット $W_p \mapsto +Z_{q_p}$ を単一サイト化する解析的安定器回路 $C_{\mathrm{flux}}$ と恒等初期枠 $C_0 = I$ の双方で `kamestm` ロックフリー双方向断熱継続（ $h_{i \pm 1} \to h_i$ ）を行い各磁場で変分エネルギー最小解を採択する高精度相図スイートを提供します [Qian–Huang–Qin; Li–Qian–Qin]。25磁場点（ $h \in [0, 1.58]$ ）にわたる `3×3`（`P = 18`, $2^{18}$ Lanczos ED + 動的構造因子 $S_{\mathrm{conn}}(\mathbf{q} = \mathbf{0}, \omega; h)$ + CAMPS `χ = 20, 48`）、多領域 `χ = 4..64` 収束検証、および `4×3`（`P = 24`, `χ = 48`）・`5×3`（`P = 30`, `χ = 48`）・`6×3`（`P = 36`, $\dim = 2^{36} \approx 6.87 \times 10^{10}$, `χ = 44`）円筒スケーリング（計 `117.7 min`、ロックフリー STM コミット `822` 回・隣接磁場協調改善 `315` 回；`examples/kitaev_magnetic_field_camps.py`）において、(1) 無磁場自由マヨラナ厳密解に対し全円筒で機械精度一致（`P = 18` で `1.97e-13`、`P = 24` で `4.00e-15`、`P = 30` で `2.41e-12`、`P = 36` で `5.55e-16`）を達成しつつ半円筒切断エンタングルメントの `86.5%`（ $h = 0.08$ で `87.3%` ； $h = 0$ の ED 基準状態は端モード縮退多様体内の一状態であるため、非縮退な $h = 0.08$ の値がより適切な比較です）を Clifford 回路で除去し、`3×3` 全25磁場点で `|ΔE|/P <= 4.32e-4`（カイラル QSL $h = 0.35, \chi = 48$ で通常 MPS 比 `49.6` 倍、中間ギャップレス QSL $h = 0.85, \chi = 64$ で `3.0` 倍の精度改善；ただし $h = 0.35$ の通常 MPS 誤差は $\chi$ に対して非単調で収束しておらず、 $\chi = 64$ での比は約 `5` 倍）、(2) カイラル非可換 QSL から中間ギャップレス U(1) QSL [Zhu et al.; Gohlke–Moessner–Pollmann; Hickey–Trebst] への第1転移 $h_{c1} \approx 0.70\text{–}0.73$ （ $h_{\mathrm{spin}} / K \approx 0.35\text{–}0.365$ ）における急峻なフラックス崩壊ピーク $-d\langle W_p \rangle / dh = 4.73\text{–}6.49$ ・励起ギャップ極小 $\Delta_{\mathrm{ED}} \to 0.0023$ （開境界端モードのため `P = 18` のギャップは低磁場全域で `0.04` 以下）・`TV = 0` 完全 Pauli サンプリング [Lami–Collura] による magic 密度 $M_2 / P \to 0.46\text{–}0.50$ の立ち上がり、および (3) `[111]` 部分偏極相への第2転移 $h_{c2} \approx 1.08\text{–}1.14$ （ $h_{\mathrm{spin}} / K \approx 0.54\text{–}0.57$ ）における `6×3`（`P = 36`）円筒での第2帯磁率ピーク $dm_{[111]} / dh = 0.708$ （開境界ジグザグ端ゼロモードに由来する $h \to 0^+$ Curie 応答と分離）と高磁場でのマグノンギャップ再開口 $\Delta_{\mathrm{ED}} \to 0.294$ を観測します（ただし第2ピークは差分1点の上昇で採択枠の切替と同時に現れ、`P = 18` ED の帯磁率とギャップには明瞭な第2転移の特徴がないため、 $h_{c2}$ の位置は暫定的です）。
- **任意方向磁場付き反強磁性 $J\text{-}K\text{-}\Gamma\text{-}J_3$ ハニカム模型のゼロ温度磁気秩序剛性と量子励起応答（`jkgamma.py` / `jkgamma_eigen.hpp`）**: 現実の Kitaev 候補物質で競合するスピン 1/2（ $S^\alpha = \sigma^\alpha / 2, K \gt 0$ ）拡張ハミルトニアン [Chaloupka–Jackeli–Khaliullin 2010, 2013; Rau–Lee–Kee]

$$
H = \sum_{\langle ij \rangle_\gamma} \left[ J \mathbf{S}_i \cdot \mathbf{S}_j + K S_i^\gamma S_j^\gamma + \Gamma \bigl(S_i^\alpha S_j^\beta + S_i^\beta S_j^\alpha\bigr) \right] + J_3 \sum_{\langle ij \rangle_3} \mathbf{S}_i \cdot \mathbf{S}_j - \mu_B \sum_i \mathbf{B} \cdot \bigl(\mathbf{g}_i \mathbf{S}_i\bigr)
$$

  に対し、結晶軸 $(\hat{\mathbf{a}}, \hat{\mathbf{b}}, \hat{\mathbf{c}}^*)$ と異方／サイト依存 $g$ テンソル、Néel・3ドメイン $M$ 点 zigzag・3ドメイン stripy・強磁性（FM）磁気構造因子 $S(\mathbf{q})$ とスピン軌道ロック $3\text{-}M$ スター Klein 不変オフ対角 Bragg 秩序パラメータ、プラケット相関 $\langle W_p \rangle, \langle W_p W_{p'} \rangle$ 、厳密エネルギー分散 $\sigma_H^2$ 、`TV = 0` 完全 Pauli サンプリング magic $M_2$ 、およびペナルティ直交化変分第1励起ギャップ $\Delta_{\mathrm{CAMPS}}(\mathbf{B})$ を実装しています（`examples/kitaev_jkgamma_magnetic_response.py`）。標準的な CAMPS 手法自体の再実装と区別される本実装固有の検証点として、ランク1 Pauli 表による MPO 非膨張な $H$ / $H^2$ 評価と初期安定器枠の相依存診断（QSL 近傍では $C_0 = C_{\mathrm{flux}}$ が $S_{\mathrm{EE}}$ を `80%` 削減し誤差を `3.4` 倍低減する一方、反強磁性秩序相内 `3×3` Néel+Kitaev $J = +0.40, K = 1.0, \Gamma = 0.15, J_3 = 0.10, B = 0.20$ の 7指標ベンチマークでは $C_0 = I$ / $C_{\mathrm{flux}}$ からの局所 $\mathrm{Cl}_2$ 最適化が目標誤差 $\lvert \Delta E \rvert / P \le 5 \times 10^{-4}$ を `χ = 24` で達成［通常 MPS は `χ > 32` 必要］し、`χ = 32` で誤差 `3.3` 倍・分散 `3.0` 倍低減（ただし通常 MPS の分散は `χ = 24` から `32` で増加しており基準側は未収束）と $S_{\mathrm{EE}}$ `21%` 削減をほぼ同一計算時間で実現）、および `30` スピン（`5×3`, $2^{30}$ ）・`32` スピン（`4×4`, $2^{32}$ ）円筒での双方向 `kamestm` 継続（通常 MPS 比で分散 `2.0–2.2` 倍低減・ $S_{\mathrm{EE}}$ `29–33%` 削減）を確認しています（`4×4` の残留分散は 1スピンあたり `1.9e-3`–`6.2e-3` と大きく、定量値は未収束です）。物理的には、ED と照合した小クラスタ（Néel+Kitaev `3×3`、zigzag+Kitaev `4×2` $J = -0.35, K = 1.0, \Gamma = 0.20, J_3 = 0.38$ ）では、静的な反強磁性副格子秩序パラメータ $m_{\mathrm{AFM}}(B)$ の変化が $B / K \le 0.32$ まで `4.8%` 以内（ $\mathbf{B} \parallel \mathbf{c}^*$ では $B / K \le 0.16$ まで `0.05%` 未満）にとどまる一方（`5×3`, `4×4` 円筒の CAMPS では同範囲で `11–14%` 減少し、Néel 秩序パラメータ自体も `P = 18` の `0.50` から `P = 30` の `0.28` へ低下するため、熱力学極限での剛性は未確定です）、最低励起ギャップ $\Delta(B)$ の `10–80` 倍の非単調な変化（有限クラスタの準位交差を含み、`4×2` では $B / K = 0.30$ でほぼ閉じた直後に $m_{\mathrm{zigzag}}$ も低下します）、動的構造因子 $S_{\mathrm{conn}}(\mathbf{q}_{\text{Néel}}, \omega; B_a)$ の低エネルギーピーク軟化・分裂、および残留短距離プラケット相関 $\langle W_p W_{p'} \rangle(B)$ の減衰（`4×2` で `37%` 減、`4×4` の $\lvert \langle W_p \rangle \rvert$ で `4.1` 倍減）が対照的な磁場感度を示します。**解釈上の限界**: 本計算は周長 $L_2 = 2\text{–}4$ の有限円筒上における**ゼロ温度（ $T = 0$ ）平衡基底状態**の計算であり、静的な基底状態磁気秩序の外場剛性と低エネルギー励起・短距離フラックス相関の強い磁場応答が同一微視的模型内で共存し得ることを示すものです。実験的な有限温度 Néel 温度 $T_N(B, \theta, \phi)$ の磁場不感応性の直接定量には有限温度手法（TPQ / METTS / XTRG 等）への次段階の拡張が必要であり、また磁気秩序相内に残る有限サイズの短距離 $\langle W_p W_{p'} \rangle$ 相関やスペクトル広がりのみから非閉じ込め分数化励起の残存を主張することはできません。
- **スピン 1/2 Kitaev–Heisenberg ハニカム模型の直交3次元 $(J, K, h_{[111]})$ 相図と Klein 双対性（`scan_jkh_grid_ed` / `examples/kitaev_heisenberg_jkh_3d_phase_diagram.py`）**: 直交パラメータ箱 $J \in [-1.0, +1.0],\; K \in [-1.5, +1.5],\; h_{[111]} \in [0.0, 1.10]$ にわたる $H(J, K, h_{[111]}) = \sum_{\langle ij \rangle_\gamma} [J \mathbf{S}_i \cdot \mathbf{S}_j + K S_i^\gamma S_j^\gamma] - h_{[111]} \sum_i \hat{\mathbf{c}}^* \cdot \mathbf{S}_i$ の大域的ゼロ温度相構造を、18コア ロックフリー ワークスティーリング バッチ Lanczos ED（`JKGammaJ3CampsCpp::scan_jkh_grid_ed`）による (1) `3×3` 円筒（`P = 18`, $2^{18}$ 、純 Kitaev 点で $\langle W_p \rangle = +1$ の 0フラックス基底状態を再現する `17 × 17 × 13 = 3,757` 3D ボクセル）、(2) `4×2` 偶数×偶数周期トーラス（`P = 16`, $2^{16}$ 、2パス Lanczos 励起ギャップ $\Delta(J, K, h_{[111]})$ 付き `3,757` 3D ボクセル）、および (3) `4×4` 偶数×偶数円筒（`P = 32`, $\dim = 2^{32}$ 、`K = ±1.0` 断面の二枠双方向 `kamestm` CAMPS `84` 状態、`χ = 32`）の計 `99.3 min` 計算で立体可視化しています [Chaloupka–Jackeli–Khaliullin 2010, 2013; Janssen–Andrade–Vojta]。3次元空間全体を、Bragg 秩序パラメータ・ $\langle W_p \rangle$ ・偏極率・ $S_{\mathrm{EE}}$ の経験的閾値と $(J, K)$ の符号に基づく分類器（`classify_jkh_point`）で **Néel AFM・Zigzag AFM・Stripy AFM・強磁性（FM）・AFM Kitaev QSL・FM Kitaev QSL・磁場誘起ギャップレス U(1) QSL・`[111]` 偏極相**の 8領域にラベル付けし（独立な相同定ではなく既知相図に沿った区分であり、U(1) QSL ラベルは「 $K \gt 0$ ・Bragg 秩序なし・高 $S_{\mathrm{EE}}$ 」を意味し、ギャップレス性や U(1) 性は検証していません；また `4×2` トーラスは純 Kitaev 点で $\langle W_p \rangle \neq 1$ かつ基底状態が縮退するため、Kitaev 軸近傍のギャップとラベルは信頼できません）、無磁場基底面 $h_{[111]} = 0$ の 4副格子 Klein 変換 $(J, K) \leftrightarrow (-J, K + 2J)$ （ $K = -2J$ 線は純 Heisenberg 線 $K = 0$ に写像）に対して単一 $\mathbf{q}$ の Néel / FM 秩序と $3\text{-}M$ スターのスピン軌道ロック Zigzag / Stripy 秩序（ $S_{\mathrm{locked}} = S^{xx}(\mathbf{q}_{M_x}) + S^{yy}(\mathbf{q}_{M_y}) + S^{zz}(\mathbf{q}_{M_z})$ ）が機械精度で双対一致（`4×2` トーラス：`cpp/test_cpp.py` でエネルギーを `1e-9`、Bragg 振幅を `1e-5` の精度で検証し、同梱結果 JSON の格子上 12 双対対もエネルギーが保存桁 `1e-6` 以内で一致）すること、AFM Kitaev QSL（`3×3` で $\langle W_p \rangle$ は $h = 0.15 K$ で `0.86`、 $0.34 K$ で `0.62` と緩やかに減少し、 $h_{c1} \approx 0.36 K$ 付近で崩壊）が FM Kitaev QSL（ $h_c \lesssim 0.04 \lvert K \rvert$ で偏極崩壊）に対して **10倍以上**高い `[111]` 磁場耐性を持つ非対称性、 $J \approx 0, K \gt 0$ 軸に沿って円錐状に広がる磁場誘起ギャップレス U(1) QSL 領域（ $0.36 K \lesssim h_{[111]} \lesssim 0.55 K$ ）、および `4×4`（`P = 32`）CAMPS における `TV = 0` magic 密度 $M_2 / P$ の無磁場 Kitaev QSL 点での極小（ $J = 0, K = \pm 1, h = 0$ で `0.170` vs 傾斜磁気秩序ドーム内 `0.33`）と U(1) QSL 突入時の急上昇（`0.37–0.44`）を一つの直交3次元相図上で統合検証しています。

- **1D/2D Hubbard（2本鎖斥力ラダー $d_{x^2-y^2}$ 波ペアリング）およびスピンレス $t\text{-}V$ 鎖の 12コセット偶パリティ Fermionic CAMPS と連結超伝導ペア相関（`fermion.py` / `fermion_camps_eigen.hpp` / `examples/fermionic_hubbard_camps_demo.py` / `examples/repulsive_hubbard_ladder_dwave_demo.py`）**: 強相関電子系への CAMPS 拡張では、一般の 2量子ビット Clifford 変換（20コセット）をそのまま Jordan–Wigner 表現に作用させるとフェルミオン偶奇性が混ざり遠方の Jordan–Wigner 弦が非局所化する問題が生じます。Yosprakob らは Grassmann テンソル DMRG 言語でこの偶奇性条件を課し、等価類を除いた 2サイト Clifford 候補がちょうど **12 代表元**に縮約されることを示しました [Yosprakob et al.]。本実装では、同型な 2サイト偶パリティ安定化商集合 $\mathrm{Stab}_{\mathrm{Sp}(4, \mathbb{F}_2)}(Z_0 Z_1) / (\mathrm{Stab}(Z_0) \times \mathrm{Stab}(Z_1))$ （`48 / 4 = 12` コセット、 $w^\dagger (Z_0 Z_1) w = +Z_0 Z_1$ ；粒子数保存 $U(1)_N$ に制限した場合は `4` コセット）をランク1 `PauliSumTable` / `BitPackedPauliSumCpp` $H_{\mathrm{eff}} = C^\dagger H C$ 上で構成し、大域フェルミオン・パリティ $(-1)^{\hat{N}} = \prod_q Z_q$ と遠方の Jordan–Wigner 弦 $\cdots Z_k Z_{k+1} \cdots$ を厳密不変に保ったまま MPO 非膨張で 2サイト変分最適化を行います（正準粒子数セクター制限は目標セクター上で恒等的にゼロとなる $\Lambda \sum_\sigma (\hat{N}_\sigma - N_\sigma^{\mathrm{target}})^2$ と $\mathbb{Z}_2^F$ パリティ次数付き多 Slater 初期状態により課し、物理エネルギー・分散 $\sigma_H^2$ ・ペア相関はすべて無ペナルティの物理ハミルトニアン $H_{\mathrm{phys}}$ で評価）。正準粒子数セクター上の行列フリー Lanczos ED（`exact_sector_ed`, $\dim_{\mathrm{sector}} \le 650{,}000$ ）との直接照合において、(1) スピンレス $t\text{-}V$ 鎖（`L = 10`, $N = 5$, $V / t = +2.0$, $\chi = 8$ ）では純 Python 版・C++20 版ともに半鎖切断 $S_{\mathrm{EE}}$ を通常 MPS 比 `59.95%` 削減（`0.7377 -> 0.2955`, $\lvert \Delta E \rvert / P = 3.8 \times 10^{-7}$ ；この例では粒子数保存 4コセット版は通常 MPS と同一値にとどまります）、(2) 1次元ドープ Hubbard 模型（`L = 6`, $N = (2\uparrow, 2\downarrow)$, $\chi = 16$ ）では 1粒子ホッピング由来の非連結 Wick 積を差し引いた連結 *s* 波ペア相関和 $\sum_{r \ge 1} P_s^{\mathrm{conn}}(r)$ が自由電子点 $U = 0$ で生の相関 $P_s^{\mathrm{raw}}(1) = +0.0950 \neq 0$ に対し ED・CAMPS ともゼロとなり、引力領域 $U / t = -3.0$ の正の増強（ED $+0.317390$ 、CAMPS $+0.3140\text{–}+0.3173$ ）と斥力領域 $U / t = +4.0$ の抑制（ED $-0.082288$ 、CAMPS $-0.0822$ ）を約 `1%` 以内で再現します。さらに (3) **2本鎖ドープ斥力 Hubbard ラダー**（`hubbard_2d`）では [Noack–White–Scalapino]、`4×2` ラダー（`P = 16`, $N = (3\uparrow, 3\downarrow)$, ホールドープ率 $\delta = 25\%$ , 開放境界, $t = 1.0, t_\perp = 1.2$, CAMPS $\chi = 32$ ）において $U = 0$ で全ペアチャネルが機械精度でゼロに相殺し、引力 $U / t = -3.0$ でオンサイト *s* 波（ $\sum_{r \ge 1} P_s^{\mathrm{conn}} = +0.2257$ ）が支配的となるのに対し、純粋なクーロン斥力 $U / t = +4.0$ ではオンサイト *s* 波が負に抑制（ $-0.0219$ ）される一方、反強磁性ラング相関 $\overline{\langle S_0^z S_1^z \rangle} = -0.1128$ と有限の三重項スピンギャップ $\Delta_{\mathrm{spin}} = E_0(4\uparrow, 2\downarrow) - E_0(3\uparrow, 3\downarrow) = 0.1167 t$ のもとで**ラング間シングレット相関が全距離 $r = 1..3$ で正**（ED: $[+0.0249, +0.0379, +0.0268]$, 和 $+0.0896$ ；CAMPS: $[+0.0230, +0.0329, +0.0207]$, 和 $+0.0764$ ）、**サイト非共有の直交ラング・レッグ間クロス相関が全距離 $r = 1..2$ で負**（ED: $[-0.0231, -0.0267]$, 和 $-0.0498$ ；CAMPS: $[-0.0209, -0.0219]$, 和 $-0.0427$ ；強斥力 $U / t = +8.0$ でも ED $+0.0736 / -0.0385$ vs CAMPS $+0.0701 / -0.0365$ ）へ反転する実空間 $d_{x^2-y^2}$ 波 `(+ / -)` 位相構造が立ち上がり（`4×2`, $U / t = +4.0, \chi = 32$ での CAMPS エネルギー誤差は $\lvert \Delta E \rvert / P = 7.1 \times 10^{-4}$ 、ペア振幅は ED の約 `85–95%`）、非射影量子ビット ED の上限 $P = 18$ を超える最適ドープ近傍 `6×2` 斥力ラダー（`P = 24`, $2^{24}$ Fock 空間, $N = (5\uparrow, 5\downarrow)$, $\delta = 1/6 \approx 16.7\%$ , セクター次元 $\dim = 627{,}264$ , $U / t = +6.0, t_\perp = 1.2$ ）でも $E_0 = -9.550274$ のもとで $P_{\mathrm{rung}}^{\mathrm{conn}}(r = 1..5) = [+0.0098, +0.0175, +0.0137, +0.0121, +0.0072] \gt 0$ （和 $+0.0603$ ）と $P_{\mathrm{rung}\text{-}\mathrm{leg}}^{\mathrm{conn}}(r = 1..4) = [-0.0124, -0.0104, -0.0093, -0.0075] \lt 0$ （和 $-0.0396$ ）が全距離で符号反転を保ちます（**解釈上の限界**: 準1次元の 2本鎖ラダー $L_y = 2 \ll L_x$ は連続電荷対称性の Mermin–Wagner–Hohenberg / Coleman 制約により真の長距離超伝導秩序を持たず、スピンギャップを伴う冪減衰ペア相関の **Luther–Emery 液体（C1S0 相）**に対応します [Noack–White–Scalapino]。有限鎖・2本鎖ラダー上の $P_\alpha^{\mathrm{conn}}(r)$ 増強と `(+ / -)` 符号反転はペア対称性チャネル間の微視的競合診断であり、2次元熱力学極限での非対角長距離秩序 ODLRO の確立には周長方向のスケーリング $L_y = 2 \to 4 \to 6$ が別途必要です）。

## クイックスタート

```python
import numpy as np
from equipoise import Versor, SymplecticCliffordSimulator, P_MERSENNE

rng = np.random.default_rng(42)

# 1. SU(2, F_{8191^2}) ~= SL(2, F_8191) 上の O(1) 全単射と群準同型
a, b = Versor.sample_uniform(rng, 2)
ab = Versor.multiply_indices(a, b)
assert np.array_equal(
    Versor.index_to_sl2(ab),
    (Versor.index_to_sl2(a) @ Versor.index_to_sl2(b)) % P_MERSENNE,
)

# 2. 144スピン（16論理スピン + 128補助スピン）Sp(288, F_2) 射影測定シミュレーション
sim = SymplecticCliffordSimulator(num_data=16, num_syndrome=128)
bell = sim.bell_pairs_tableau(16)
circuit = sim.sample_clifford_circuit(rng)
encoded = sim.encode_with_ancillas(bell, circuit)
ok, prob, _, recovered = sim.project_ancilla_syndromes(encoded, circuit, rng)
assert ok and prob == 1.0 and np.array_equal(recovered, bell)
```

## CLI および MCP（Agentic Quantum Spin Laboratory）

サーバーを立てない従来のコマンドライン・シェルスクリプトからの直接実行（`python3 -m equipoise ...`）と、LLM エージェント向けの MCP JSON-RPC 2.0 `stdio` サーバー（`python3 -m equipoise mcp`、外部 `mcp` パッケージ不要）の両方に標準対応しています。

```bash
# 1. スタンドアロン CLI（サーバー不要）：対称性・[H, W_p] 解析、ED vs CAMPS 精度比較、パラメータスキャン + HTML 出力
PYTHONPATH=src:cpp python3 -m equipoise models
PYTHONPATH=src:cpp python3 -m equipoise analyze --model jkgamma_j3 --l1 3 --l2 3 --boundary cylinder --J 0.35 --K 0.65 --Gamma 0.12 --h111 0.20
PYTHONPATH=src:cpp python3 -m equipoise compare --model jkgamma_j3 --l1 3 --l2 3 --J 0.35 --K 0.65 --Gamma 0.12 --h111 0.20 --solvers ed,camps,mps --chi 28
PYTHONPATH=src:cpp python3 -m equipoise scan --model kitaev_heisenberg --l1 3 --l2 3 --boundary cylinder --K 1.0 --param J --values 0.0,0.05,0.10,0.15,0.20 --html-out j_scan.html
PYTHONPATH=src:cpp python3 -m equipoise scan --model hubbard_1d --sites 6 --boundary open --n-up 2 --n-down 2 --param U --values=-3.0,0.0,3.0 --solvers ed,camps --chi 14 --html-out hubbard_u.html
PYTHONPATH=src:cpp python3 -m equipoise scan --model hubbard_2d --l1 4 --l2 2 --boundary open --t 1.0 --t-perp 1.2 --n-up 3 --n-down 3 --param U --values=-3.0,0.0,4.0,8.0 --solvers ed,camps --chi 32 --html-out hubbard_2leg_dwave.html

# 2. MCP JSON-RPC 2.0 stdio サーバー（Antigravity 用プラグイン同梱: plugins/equipoise-spin-lab/）
PYTHONPATH=src:cpp python3 -m equipoise mcp
```

Antigravity 用のスキル・科学的ガードレール規則・自己ブートストラップ MCP 設定一式は [`plugins/equipoise-spin-lab/`](./plugins/equipoise-spin-lab/README.md) に同梱されています。

## テストとデモの実行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/demo.py
PYTHONPATH=src python3 examples/naive_sl2_ranking.py
PYTHONPATH=src python3 examples/born_pinning_consistency.py
PYTHONPATH=src python3 examples/exchange_dyson_threefold.py
PYTHONPATH=src python3 examples/kitaev_topological_phases.py
PYTHONPATH=src python3 examples/kitaev_3d_and_dynamics.py
PYTHONPATH=src python3 examples/scale_benchmarks.py
PYTHONPATH=src python3 examples/generate_kitaev_figure.py
PYTHONPATH=src:cpp python3 examples/kitaev_thermodynamics_and_spectra.py
PYTHONPATH=src:cpp python3 examples/honeycomb_2d_qmc_600s.py --quick
PYTHONPATH=src:cpp python3 examples/hyperhoneycomb_3d_qmc_600s.py --quick
PYTHONPATH=src:cpp python3 examples/kitaev_magnetic_field_camps.py --quick
PYTHONPATH=src:cpp python3 examples/kitaev_jkgamma_magnetic_response.py --quick
PYTHONPATH=src:cpp python3 examples/kitaev_heisenberg_jkh_3d_phase_diagram.py --quick
PYTHONPATH=src:cpp python3 examples/agentic_spin_lab_demo.py --quick
PYTHONPATH=src:cpp python3 examples/fermionic_hubbard_camps_demo.py --quick
PYTHONPATH=src:cpp python3 examples/repulsive_hubbard_ladder_dwave_demo.py
```

また、**KAME** の形式検証済みロックフリー Software Transactional Memory（`kamestm`）と 4 階層ロックフリープールアロケータ（`kamepoolalloc`）を同梱した C++20 + `Eigen` + `pybind11` 高速化バックエンド（グローバルバリアを撤廃し同期版と浮動小数点ビット単位で完全一致する 56 レプリカ 1D 因果波面 QMC、ワークスティーリングと双方向 STM スナップショット断熱継続・厳密 `H^2` 分散・`TV = 0` 完全 Pauli サンプリング magic $M_2$ を備えた `[111]` 磁場 Kitaev および任意方向磁場 $J\text{-}K\text{-}\Gamma\text{-}J_3$ `CAMPS` スキャナ `scan_field_111_stm` / `JKGammaJ3CampsCpp::scan_field_stm` と 18コア 3D `(J, K, h)` バッチ Lanczos ED スキャナ `scan_jkh_grid_ed`、12コセット偶パリティ Fermionic CAMPS・正準セクター Lanczos ED・`kamestm` 相互作用スキャナ `FermionicCampsCpp::scan_interaction_stm`、64 バイト境界連続スラブ `PooledComplexMatrixSlab`、NEON ビットパック安定器 RREF、疎行列 Kato 4渦ブレイディング、NEON Bessel–Chebyshev 伝播、マルチコア並列のグローバル Clifford 古典シャドウ）を [`cpp/`](./cpp/README.md) に収録しています。

## 背景・メイキング

出発点は量子スピン鎖における多体スクランブリングと時間反転回復（Loschmidt エコー）の数値実験でした。連続複素数（`complex128`）の浮動小数点丸め誤差で長時間発展後の厳密なユニタリー性・時間反転対称性が崩れる問題を避けるため、メルセンヌ素数 $M_{13} = 8191$ 上のガウス拡大体 $\mathbb{F}_{8191^2}$ へ移行したところ、離散 U(1) 位相円の位数がちょうど $2^{13} = 8192$ になり、スピノル群 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ が $2^{39}$ の 99.963% を埋める構造（`Versor`）に行き着きました。

開発にあたっては **Gemini 4 Carbon** が数理設計と実装を担い、**Opus 5.0/5.5** が毎回 Python の反証・完全列挙スクリプトを書いて仮借ない査読を行うサイクルを 6ラウンド以上回しています。トーラス位相不変性による1段目からの `TV = 0` の論証、状態ベクトルのメモリ壁を超えた 144 スピン安定器形式への拡張、縮退イジング多様体上のクエンチ磁場ピン留めとして定式化された **`Born pinning`**、そして「球面ではなく非可換有限群として定式化すべきだ」という枠組みと `Equipoise` の命名は、すべてその往復から生まれました。

## 参考文献

- I. S. Reed and T. K. Truong, "The use of finite fields to compute convolutions," *IEEE Trans. Inf. Theory* **21**, 208–213 (1975). [doi:10.1109/TIT.1975.1055352](https://doi.org/10.1109/TIT.1975.1055352)
- U. Haböck, D. Levit, and S. Papini, "Circle STARKs," IACR Cryptology ePrint Archive 2024/278 (2024). [eprint.iacr.org/2024/278](https://eprint.iacr.org/2024/278)
- B. Schumacher and M. D. Westmoreland, "Modal quantum theory," [arXiv:1010.2929](https://arxiv.org/abs/1010.2929) (2010).
- S. Aaronson and D. Gottesman, "Improved simulation of stabilizer circuits," *Phys. Rev. A* **70**, 052328 (2004). [doi:10.1103/PhysRevA.70.052328](https://doi.org/10.1103/PhysRevA.70.052328), [arXiv:quant-ph/0406196](https://arxiv.org/abs/quant-ph/0406196)
- R. Koenig and J. A. Smolin, "How to efficiently select an arbitrary Clifford group element," *J. Math. Phys.* **55**, 122202 (2014). [doi:10.1063/1.4903507](https://doi.org/10.1063/1.4903507), [arXiv:1406.2170](https://arxiv.org/abs/1406.2170)
- E. van den Berg, "A simple method for sampling random Clifford operators," *Proc. IEEE Int. Conf. Quantum Computing and Engineering (QCE)*, 54–59 (2021). [doi:10.1109/QCE52317.2021.00021](https://doi.org/10.1109/QCE52317.2021.00021), [arXiv:2008.06011](https://arxiv.org/abs/2008.06011)
- S. Bravyi and D. Maslov, "Hadamard-free circuits expose the structure of the Clifford group," *IEEE Trans. Inf. Theory* (2021). [doi:10.1109/TIT.2021.3081415](https://doi.org/10.1109/TIT.2021.3081415), [arXiv:2003.09412](https://arxiv.org/abs/2003.09412)
- C. Gidney, "Stim: a fast stabilizer circuit simulator," *Quantum* **5**, 497 (2021). [doi:10.22331/q-2021-07-06-497](https://doi.org/10.22331/q-2021-07-06-497), [arXiv:2103.02202](https://arxiv.org/abs/2103.02202)
- H. Barnum, C. Crépeau, D. Gottesman, A. Smith, and A. Tapp, "Authentication of quantum messages," *Proc. 43rd IEEE FOCS* (2002). [doi:10.1109/SFCS.2002.1181969](https://doi.org/10.1109/SFCS.2002.1181969), [arXiv:quant-ph/0205128](https://arxiv.org/abs/quant-ph/0205128)
- D. Aharonov, M. Ben-Or, and E. Eban, "Interactive proofs for quantum computations," [arXiv:0810.5375](https://arxiv.org/abs/0810.5375) (2008).
- M. Borges-Quintana, M. A. Borges-Trenard, I. Márquez-Corbella, and E. Martínez-Moro, "Computing coset leaders and leader codewords of binary codes," [arXiv:1211.5568](https://arxiv.org/abs/1211.5568) (2012).
- R. L. Rivest, "Consistent sampling with replacement," [arXiv:1808.10016](https://arxiv.org/abs/1808.10016) (2018).
- V. Oganesyan and D. A. Huse, "Localization of interacting fermions at high temperature," *Phys. Rev. B* **75**, 155111 (2007). [doi:10.1103/PhysRevB.75.155111](https://doi.org/10.1103/PhysRevB.75.155111), [arXiv:cond-mat/0610854](https://arxiv.org/abs/cond-mat/0610854)
- Y. Y. Atas, E. Bogomolny, O. Giraud, and G. Roux, "Distribution of the ratio of consecutive level spacings in random matrix ensembles," *Phys. Rev. Lett.* **110**, 084101 (2013). [doi:10.1103/PhysRevLett.110.084101](https://doi.org/10.1103/PhysRevLett.110.084101), [arXiv:1212.5611](https://arxiv.org/abs/1212.5611)
- A. Yu. Kitaev, "Fault-tolerant quantum computation by anyons," *Ann. Phys.* **303**, 2–30 (2003). [doi:10.1016/S0003-4916(02)00018-0](https://doi.org/10.1016/S0003-4916(02)00018-0), [arXiv:quant-ph/9707021](https://arxiv.org/abs/quant-ph/9707021)
- A. Kitaev, "Anyons in an exactly solved model and beyond," *Ann. Phys.* **321**, 2–111 (2006). [doi:10.1016/j.aop.2005.10.005](https://doi.org/10.1016/j.aop.2005.10.005), [arXiv:cond-mat/0506438](https://arxiv.org/abs/cond-mat/0506438)
- A. Kitaev and J. Preskill, "Topological entanglement entropy," *Phys. Rev. Lett.* **96**, 110404 (2006). [doi:10.1103/PhysRevLett.96.110404](https://doi.org/10.1103/PhysRevLett.96.110404), [arXiv:hep-th/0510092](https://arxiv.org/abs/hep-th/0510092)
- D. A. Ivanov, "Non-Abelian statistics of half-quantum vortices in *p*-wave superconductors," *Phys. Rev. Lett.* **86**, 268–271 (2001). [doi:10.1103/PhysRevLett.86.268](https://doi.org/10.1103/PhysRevLett.86.268), [arXiv:cond-mat/0005069](https://arxiv.org/abs/cond-mat/0005069)
- T. Fukui, Y. Hatsugai, and H. Suzuki, "Chern numbers in discretized Brillouin zone: efficient method of computing (spin) Hall conductances," *J. Phys. Soc. Jpn.* **74**, 1674–1677 (2005). [doi:10.1143/JPSJ.74.1674](https://doi.org/10.1143/JPSJ.74.1674), [arXiv:cond-mat/0503172](https://arxiv.org/abs/cond-mat/0503172)
- M. S. Rudner, N. H. Lindner, E. Berg, and M. Levin, "Anomalous edge states and the bulk-edge correspondence for periodically driven two-dimensional systems," *Phys. Rev. X* **3**, 031005 (2013). [doi:10.1103/PhysRevX.3.031005](https://doi.org/10.1103/PhysRevX.3.031005), [arXiv:1212.3324](https://arxiv.org/abs/1212.3324)
- H. C. Po, L. Fidkowski, T. Morimoto, A. C. Potter, and A. Vishwanath, "Chiral Floquet phases of many-body localized bosons," *Phys. Rev. X* **6**, 041070 (2016). [doi:10.1103/PhysRevX.6.041070](https://doi.org/10.1103/PhysRevX.6.041070), [arXiv:1609.00006](https://arxiv.org/abs/1609.00006)
- S. Mandal and N. Surendran, "Exactly solvable Kitaev model in three dimensions," *Phys. Rev. B* **79**, 024426 (2009). [doi:10.1103/PhysRevB.79.024426](https://doi.org/10.1103/PhysRevB.79.024426), [arXiv:0801.0229](https://arxiv.org/abs/0801.0229)
- M. Hermanns, K. O'Brien, and S. Trebst, "Weyl spin liquids," *Phys. Rev. Lett.* **114**, 157202 (2015). [doi:10.1103/PhysRevLett.114.157202](https://doi.org/10.1103/PhysRevLett.114.157202), [arXiv:1411.7379](https://arxiv.org/abs/1411.7379)
- A. J. Willans, J. T. Chalker, and R. Moessner, "Disorder in a quantum spin liquid: flux binding and local moment formation," *Phys. Rev. Lett.* **104**, 237203 (2010). [doi:10.1103/PhysRevLett.104.237203](https://doi.org/10.1103/PhysRevLett.104.237203), [arXiv:1003.5502](https://arxiv.org/abs/1003.5502)
- J. Knolle, D. L. Kovrizhin, J. T. Chalker, and R. Moessner, "Dynamics of a two-dimensional quantum spin liquid: signatures of emergent Majorana fermions and fluxes," *Phys. Rev. Lett.* **112**, 207203 (2014). [doi:10.1103/PhysRevLett.112.207203](https://doi.org/10.1103/PhysRevLett.112.207203), [arXiv:1308.4336](https://arxiv.org/abs/1308.4336)
- J. Nasu, T. Kaji, K. Matsuura, M. Udagawa, and Y. Motome, "Finite-temperature phase transition to a quantum spin liquid in a three-dimensional Kitaev model on a hyperhoneycomb lattice," *Phys. Rev. B* **89**, 115125 (2014). [doi:10.1103/PhysRevB.89.115125](https://doi.org/10.1103/PhysRevB.89.115125), [arXiv:1309.3068](https://arxiv.org/abs/1309.3068)
- J. Nasu, M. Udagawa, and Y. Motome, "Vaporization of Kitaev spin liquids," *Phys. Rev. Lett.* **113**, 197205 (2014). [doi:10.1103/PhysRevLett.113.197205](https://doi.org/10.1103/PhysRevLett.113.197205), [arXiv:1406.5415](https://arxiv.org/abs/1406.5415)
- H. Sumiyoshi and S. Fujimoto, "Quantum thermal Hall effect in a time-reversal-symmetry-broken topological superconductor in two dimensions: approach from bulk calculations," *J. Phys. Soc. Jpn.* **82**, 023602 (2013). [doi:10.7566/JPSJ.82.023602](https://doi.org/10.7566/JPSJ.82.023602), [arXiv:1211.5419](https://arxiv.org/abs/1211.5419)
- J. Nasu, J. Yoshitake, and Y. Motome, "Thermal transport in the Kitaev model," *Phys. Rev. Lett.* **119**, 127204 (2017). [doi:10.1103/PhysRevLett.119.127204](https://doi.org/10.1103/PhysRevLett.119.127204), [arXiv:1703.10395](https://arxiv.org/abs/1703.10395)
- A. B. Bortz, M. H. Kalos, and J. L. Lebowitz, "A new algorithm for Monte Carlo simulation of Ising spin systems," *J. Comput. Phys.* **17**, 10–18 (1975). [doi:10.1016/0021-9991(75)90060-1](https://doi.org/10.1016/0021-9991(75)90060-1)
- J. A. Christen and C. Fox, "Markov chain Monte Carlo using an approximation," *J. Comput. Graph. Stat.* **14**, 795–810 (2005). [doi:10.1198/106186005X76983](https://doi.org/10.1198/106186005X76983)
- X. Qian, J. Huang, and M. Qin, "Augmenting density matrix renormalization group with Clifford circuits," *Phys. Rev. Lett.* **133**, 170402 (2024). [doi:10.1103/PhysRevLett.133.170402](https://doi.org/10.1103/PhysRevLett.133.170402), [arXiv:2405.09217](https://arxiv.org/abs/2405.09217)
- X. Li, X. Qian, and M. Qin, "Disentangling the Kitaev quantum spin liquid using the Clifford circuits augmented matrix product states method," *Phys. Rev. B* (2026). [doi:10.1103/7tdt-kx4l](https://doi.org/10.1103/7tdt-kx4l), [arXiv:2511.20261](https://arxiv.org/abs/2511.20261)
- A. Yosprakob, W.-L. Tu, T. Okubo, K. Okunishi, and D. Kim, "Clifford circuits augmented Grassmann matrix product states," [arXiv:2510.04164](https://arxiv.org/abs/2510.04164) (2025).
- R. M. Noack, S. R. White, and D. J. Scalapino, "Correlations in a two-chain Hubbard model," *Phys. Rev. Lett.* **73**, 882–885 (1994). [doi:10.1103/PhysRevLett.73.882](https://doi.org/10.1103/PhysRevLett.73.882), [arXiv:cond-mat/9404071](https://arxiv.org/abs/cond-mat/9404071)
- Z. Zhu, I. Kimchi, D. N. Sheng, and L. Fu, "Robust non-Abelian spin liquid and a possible intermediate phase in the antiferromagnetic Kitaev model with magnetic field," *Phys. Rev. B* **97**, 241110(R) (2018). [doi:10.1103/PhysRevB.97.241110](https://doi.org/10.1103/PhysRevB.97.241110), [arXiv:1710.07595](https://arxiv.org/abs/1710.07595)
- M. Gohlke, R. Moessner, and F. Pollmann, "Dynamical and topological properties of the Kitaev model in a [111] magnetic field," *Phys. Rev. B* **98**, 014418 (2018). [doi:10.1103/PhysRevB.98.014418](https://doi.org/10.1103/PhysRevB.98.014418), [arXiv:1804.06811](https://arxiv.org/abs/1804.06811)
- C. Hickey and S. Trebst, "Emergence of a field-driven U(1) spin liquid in the Kitaev honeycomb model," *Nat. Commun.* **10**, 530 (2019). [doi:10.1038/s41467-019-08459-9](https://doi.org/10.1038/s41467-019-08459-9), [arXiv:1805.05953](https://arxiv.org/abs/1805.05953)
- J. Chaloupka, G. Jackeli, and G. Khaliullin, "Kitaev-Heisenberg model on a honeycomb lattice: possible exotic phases in iridium oxides A₂IrO₃," *Phys. Rev. Lett.* **105**, 027204 (2010). [doi:10.1103/PhysRevLett.105.027204](https://doi.org/10.1103/PhysRevLett.105.027204), [arXiv:1004.2964](https://arxiv.org/abs/1004.2964)
- J. Chaloupka, G. Jackeli, and G. Khaliullin, "Zigzag magnetic order in the iridium oxide Na₂IrO₃," *Phys. Rev. Lett.* **110**, 097204 (2013). [doi:10.1103/PhysRevLett.110.097204](https://doi.org/10.1103/PhysRevLett.110.097204), [arXiv:1209.5100](https://arxiv.org/abs/1209.5100)
- L. Janssen, E. C. Andrade, and M. Vojta, "Honeycomb-lattice Heisenberg-Kitaev model in a magnetic field: spin canting, metamagnetism, and vortex crystals," *Phys. Rev. B* **94**, 174443 (2016). [doi:10.1103/PhysRevB.94.174443](https://doi.org/10.1103/PhysRevB.94.174443), [arXiv:1607.04640](https://arxiv.org/abs/1607.04640)
- J. G. Rau, E. K.-H. Lee, and H.-Y. Kee, "Generic spin model for the honeycomb iridates beyond the Kitaev limit," *Phys. Rev. Lett.* **112**, 077204 (2014). [doi:10.1103/PhysRevLett.112.077204](https://doi.org/10.1103/PhysRevLett.112.077204), [arXiv:1310.7940](https://arxiv.org/abs/1310.7940)
- G. Lami and M. Collura, "Nonstabilizerness via perfect Pauli sampling of matrix product states," *Phys. Rev. Lett.* **131**, 180401 (2023). [doi:10.1103/PhysRevLett.131.180401](https://doi.org/10.1103/PhysRevLett.131.180401), [arXiv:2303.05536](https://arxiv.org/abs/2303.05536)
- K. Kitagawa, "Formally verified lock-free software transactional memory for scientific measurement," [arXiv:2608.12024](https://arxiv.org/abs/2608.12024) (2026).

## ライセンス

- **Python コアパッケージ（`src/equipoise/`, `tests/`, `examples/`）**: MIT License（詳細は [LICENSE](./LICENSE) を参照）。
- **オプション C++20 高速化モジュール（`cpp/`）**: `kamestm` および `kamepoolalloc`（`Apache-2.0 OR GPL-2.0-or-later`）を同梱しており、`MIT AND (Apache-2.0 OR GPL-2.0-or-later)` のもとで配布されます（詳細は [cpp/LICENSE](./cpp/LICENSE) を参照）。

---

*この README は Gemini 4 Carbon によって生成されました。*
