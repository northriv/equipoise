# Equipoise 物理検算・アルゴリズム詳細・適用限界ドキュメント

[← `README.ja.md` に戻る](../README.ja.md) | [English (`docs/physics_validation.md`)](./physics_validation.md) | [ベンチマーク一覧 (`docs/benchmarks.md`)](./benchmarks.md) | [参考文献 (`docs/references.md`)](./references.md)

本ドキュメントでは、Equipoise の各モジュールにおける主張を以下の 3 水準に明確に区別して整理します。
1. **数学的・代数的に厳密な性質**（シンプレクティック代数または倍精度丸め誤差の範囲で恒等的に成立）、
2. **有限クラスタ・有限パラメータでの数値検算結果**（独立な厳密対角化 ED 等と照合された経験的精度）、
3. **特定条件下で期待される物理的傾向と適用限界**（有限サイズ効果・離散浴・切断誤差の制約）。

---

## 1. アーキテクチャ・`TV = 0` の対象分布・ユニタリー枠変換（`UnitaryFrame`）

### 各モジュールにおける全変動距離 `TV = 0` の対象分布
`TV = 0`（全変動距離 $\mathrm{TV}(P, Q) = \frac{1}{2}\sum_x \lvert P(x) - Q(x) \rvert = 0$）は、対象ごとに以下の分布間の一致を指します。
- **一様 Clifford 群サンプリング（`SymplecticCliffordSimulator`）**：Koenig–Smolin アルゴリズムによる有限シンプレクティック群 $\mathrm{Sp}(2P, \mathbb{F}_2)$ 上の一様計数測度との一致。
- **Born ピン留め（`affine_flag_born_pin` / `KitaevToricCode`）**：固定安定器状態 $\lvert \psi \rangle$ と一様乱数マスク $c \in \{0, 1\}^P$ に対し、可換な $\sigma^z$ 測定の順序に依存せず計算基底の単発 Born 分布 $\lvert \langle x \vert \psi \rangle \rvert^2$ を再現する性質（途中に非可換な局所回転を挟む場合は Bell / Kochen–Specker 文脈依存性により固定割当では再現不可）。
- **MPS 完全 Pauli サンプリング（`stabilizer_renyi_entropy_mps_markov`）**：右正準 MPS から各 Pauli 弦を厳密重み $\Xi_\psi(P) = 2^{-P}\langle \psi \vert P \vert \psi \rangle^2$ で独立抽出する性質（有限サンプルから推定する magic $M_2$ には通常の $1/\sqrt{N_{\mathrm{samples}}}$ 統計誤差が伴います）。
- **Majorana QMC 遷移核の境界一致（`thermodynamics_majorana_qmc`）**：低温 BKL 滞在時間選択（$\Sigma(u) \le 3$）と高温 2段階遅延棄却 Metropolis（$\Sigma(u) > 3$）が同一の反対称局所プラケット代理量を用いることで、1 試行あたりの Markov 遷移確率行列がモード切替境界を含め恒等的に一致（$P_{\mathrm{BKL}} \equiv P_{\mathrm{DA}}$）する性質（有限スイープの熱平均値には自己相関を含むモンテカルロ統計誤差が存在し、10 ビン Jackknife 誤差として出力されます）。

### 有限体離散スピノル（`VersorGroupM13` / `FiniteUnitaryMeshM13`）
- $M_{13} = 8191 = 2^{13} - 1 \equiv 3 \pmod 4$ 上の $\lvert \mathrm{SU}(2, \mathbb{F}_{8191^2}) \rvert = 2 \times 2^{13} + 8189 \times 2^{26} = 549{,}554{,}503{,}680$ を 2 個の特異 Hopf 円と 8,189 個の一般二重位相軌道（部分群ではなく $U(2)$ 対角位相作用の自由軌道）に層別化する全単射です。`FiniteUnitaryMeshM13` は有限群上の厳密モジュラ乱歩であり、Born 確率を伴う物理的量子輸送計算ではありません。

### `UnitaryFrame`・`SpectrumInvarianceCertificate`・`FrameBenchmark`
- `UnitaryFrame`（`StageKind.EXACT_UNITARY`）は離散 `CliffordFrame`、連続フェルミオン軌道回転 `GaussianOrbitalFrame`（`rung_bonding_frame`、`kinetic_band_mps`、`hartree_fock_natural_orbital_frame`、BdG 回転）、および `CompositeFrame` を統一的に扱います。
- **近似 MPS 上での無追加近似な $H^2$ 分散評価**：CAMPS / DMRG が返す $\sigma_H^2 = \langle H^2 \rangle - \langle H \rangle^2$ は、MPO 圧縮近似を加えずに $H^2$ 演算子を構成し、**与えられた近似変分 MPS 上での期待値**を無追加近似で評価した値です（真の基底状態の厳密解を意味するものではなく、準縮退励起状態がある場合は ED 等との突合が必要です）。
- `FrameBenchmark` は**同一 $\chi$ および同一計算時間**での ED 残差・$\sigma_H^2 / P^2$・有効 Pauli 項数・1D スパン伸長比を比較し、エンタングルメントのみ減って変分エネルギーが悪化する `entanglement_only_trap` を自動棄却します。

---

## 2. Kitaev スピン液体・Majorana QMC・フラストレート磁性体 CAMPS

- **微視的 Kato 4 渦ブレイディング（`braid_four_vortices_kato`）**：$P \times P$ 微視的 Majorana 結合の断熱変形と Kato 極分解平行移動（`P = 512..4,608`）により $\lVert [O_{12}, O_{23}] \rVert_F \to \sqrt{6}$、物理 SU(2) 交換子トレース $0.50002 \to 1/2$ を確認。
- **Majorana QMC（`thermodynamics_majorana_qmc`）**：$\lVert [H, W_p] \rVert_{\mathrm{HS}} = 0$ の静的 $\mathbb{Z}_2$ ゲージ模型専用（違反時は `SolverRefusalError`）。56 レプリカ並列テンパリングにより、2D ハニカム（`8²`–`16²`）の非発散クロスオーバー（$T_L / J \approx 0.048, C_v \approx 0.31\text{–}0.34$）と 3D ハイパーハニカム `(10,3)b`（`3³`–`6³`, `P <= 864`）のループ増殖相転移ピーク成長（$C_v \to 10.72\pm 2.07$；周期境界 `L <= 6` のみでは転移次数の確定には至りません）を対比。
- **磁場下 Kitaev・$J\text{-}K\text{-}\Gamma\text{-}J_3$ CAMPS**：ゼロ磁場 `P = 36` 円筒での自由 Majorana 解との機械精度一致（$5.6 \times 10^{-16}$）、`[111]` 磁場誘起ギャップレス U(1) QSL 転移（$h_{\mathrm{spin}}/K \approx 0.35\text{–}0.365$）、および 3D `(J, K, h_[111])` 相図における 4 副格子 Klein 双対性 $(J, K) \leftrightarrow (-J, K + 2J)$ を検証。

---

## 3. 強相関フェルミオン・スピン 1 Haldane・ボソン化・不純物・近藤・多層 Hubbard

- **1D/2D Hubbard・スピンレス $t\text{-}V$（`fermion.py`）**：12 コセット偶パリティ（$\mathbb{Z}_2^F$）Fermionic CAMPS（有限 $\chi$ ペナルティ最適化下でパリティ期待値を数値精度 $\sim 10^{-8}\text{–}10^{-6}$ で保持）とセクター ED（`6×2` ラダー $\dim = 627{,}264$）。Wick 差し引き済みサイト非共有ペア相関は $U = 0$ で機械精度ゼロとなり、斥力 2 本鎖ラダーでのラング対正・直交ラング–レッグ対負の短距離符号反転（Luther–Emery `C1S0` 領域の短距離診断）を確認。
- **スピン 1（$d = 3$）Haldane / AKLT 鎖（`spin1.py`）**：AKLT 厳密 MPS（$E_0/(J N_{\mathrm{bonds}}) = -2/3$、端磁化の $(-1/3)^i$ 指数減衰、距離非依存ストリング秩序 $4/9 + O(3^{-L})$）、`L = 14` 周期鎖 ED（$\dim = 616{,}227, \Delta = 0.458965 J$）、および疎 FSA-MPO DMRG（有限開放鎖の $S_{\mathrm{tot}}^z = 0$ セクターでは両端結合により Haldane 領域内でも主 Schmidt 値が非縮退化するため、2 重縮退の確認には $S_{\mathrm{tot}}^z = +1$ を用います）。
- **1D 拡張 Bose–Hubbard・ボソン化（`boson.py`）**：1-RDM 準凝縮率 $f_{\mathrm{cond}}$（1D $T = 0, U > 0$ では Pitaevskii–Stringari の不確定性関係定理により真の BEC は存在せず $L^{-1/(2 K_{\mathrm{LL}})}$ で冪減衰）、正準セクター間電荷ギャップ $\Delta_{\mathrm{charge}}$、および構造因子推定子 $\widehat{K}_{q_1} = L \cdot S_n(2\pi / L)$ と Bethe 仮説厳密値の照合（ギャップ相では $K_{\mathrm{LL}}$ は未定義）。Fock 境界占有率 $> 0.02$（$n_{\max} = 3, U/t = 1.5$ を含む）を自動警告。
- **Anderson 不純物・$\langle \mathbf{S}_R^2 \rangle$ 距離依存性（`impurity.py`）**：AKLT の $O(1)$ 飽和・空孔誘起端スピンと 1D TLL の CFT 弦対数成長（傾き $1/\pi^2, 1/(2\pi^2), 3/(2\pi^2)$）を対比し、`L = 10` SIAM の局所モーメント形成（$\langle \mathbf{S}_f^2 \rangle = 0.72740$）・半遮蔽半径の収縮（$R_{1/2} = 8.500 \to 6.384$）・連分数スペクトル総和則を検算。
- **近藤・Heisenberg 格子 & 周期 Anderson（`kondo.py`）**：$(N_c, 2 S_{\mathrm{tot}}^z)$ セクター ED と `(12, 4, 4)` Hybrid CAMPS により、半充填 Doniach RKKY $\leftrightarrow$ 近藤絶縁体クロスオーバー（$\Delta_c > \Delta_s$）、ドープ鎖の二重交換的運動強磁性（有限鎖準位交差）、PAM の混成ギャップ形成と Schrieffer–Wolff 収束を検証。
- **多層（二層 `327`・三層 `4310`）2D Hubbard / Hubbard–$J_\perp$（`multilayer_hubbard.py`）**：実対称 Kronecker ED（`3×2×2`, `2×2×3`）と縦ラング 12 コセット CAMPS（`4×2×2`, `P = 32`）。$U = J_\perp = V = 0$ での 4 項 Wick 完全相殺、$t_\perp / t$ および $J_\perp / t$ による短距離のサイト非共有層間一重項ペア相関増強（$P_{BA}^{\mathrm{conn}} < 0$；局所ラング過二量体化との分離にはより大きな面内サイズが必要）、および三層 `2×2×3` の外層鏡映対称性と内層・外層自己ドーピング（実銅酸化物に対応する $n_{\mathrm{IP}} > n_{\mathrm{OP}}$ は $\Delta\epsilon_{\mathrm{IP}} < 0$ 側）を検算。
- **弱結合のスピン・電荷揺らぎペアリング（`fluctuation_pairing.py`）**：層状格子の静的多軌道 RPA（$\chi_s = (1 - \chi_0 U^s)^{-1}\chi_0$、$\chi_c = (1 + \chi_0 U^c)^{-1}\chi_0$）と Fermi 面射影の線形化ギャップ方程式。検算した極限は、$U = 0$、単一バンドのスカラー式、$\chi_c^0(\mathbf q = 0) = dn/d\mu$、層の分離（$t_\perp = 0$）と層の偶奇ブロック、k 空間と実空間トーラスの RPA の一致（$< 10^{-10}$）、同一サイトのペア空間への縮約と全ペア空間の一致、Kanamori の $U^s$・$U^c$ 行列、`2×2×2` クラスタの厳密対角化（層について奇の電荷応答が $U$ の一次まで一致し、差が $U^2$ で縮む）。ベンチマークは、半充填近傍の正方格子での $d_{x^2-y^2}$（$B_{1g}$）と、二層で $t_\perp$ を増やしたときの $d \to s_\pm$ の入れ替わり。反証テスト（添字縮約の誤り、頂点の符号反転、スピン・電荷チャネルの取り違え、層ポテンシャルの置き間違い）は監査に落ちることを確かめます。$\lambda$ はチャネルの順位づけ専用（静的頂点、裸の $G_0$）で $T_c$ は出しません。Stoner 不安定な入力にはペアリングではなく不安定性の報告を返します。
- **揺らぎペアリングの拡張（`fluctuation_pairing.py`）**：サイト間の密度–密度相互作用 $V$ と交換相互作用 $J_\perp$ は直接項としてだけ入れます（$U^c(\mathbf q) = U + 2V(\mathbf q)$。$(\pi,\pi)$ で $U - 8V$ になることを代数的に確認）。$U = 4V$ で $\alpha_S = \alpha_C$ になるのは $t' = 0$ の半充填に限った検算で、一般の境界としては扱いません。落とした交換（梯子）項は $V$ の一次で効き、その大きさは厳密対角化との差として測ります。$J_\perp$ は出所の申告が必須で、模型に入っているホッピングから導いた交換を重ねて入れる入力は、診断用と明示しない限り拒否します。縮退バンドは正準基底で扱い、時間反転の相手を固定します。`pairing_sensitivity_map` は、Stoner 因子を揃えた比較と相互作用を固定した比較の両方でチャネルを順位づけし、不安定・未収束・拒否の点を別の状態として残します。`compare_rpa_with_cluster_ed` は周期格子の RPA とクラスタ ED を並べます。`MultilayerHubbardModel` の層別ゼーマン場 `layer_fields` により、層について奇のスピン応答も $U$ の一次まで一致します。両者が比べているのは同じ量ではなく（静的な局所応答と同時刻相関）、その旨を報告に書きます。証明書では Fermi 面の状態密度を熱的な状態密度と照合します。バンドを解像できていないメッシュ（エネルギー順に並べたバンドの交差での折れ）では、他の監査がすべて通ったまま射影の重みが狂うためです。ずれが 15% を超えると警告、50% を超えると不合格にします。
- **静的 RPA からの NMR 観測量（`fluctuation_nmr.py`）**：Knight シフトは $\chi_s(\mathbf q = 0)$ から、$1/(T_1T)$ は低周波の傾き $\lim_{\omega\to0}\mathrm{Im}\,\chi_s(\mathbf q,\omega)/\omega = D\,Y_0\,D^\dagger$（$D = (1 - \chi_0U^s)^{-1}$）から求め、核ごとの超微細形状因子を掛けます。検算したのは、単一バンド・接触型結合・$U = 0$ での Korringa の関係 $T_1TK^2 = (\hbar/4\pi k_B)(\gamma_e/\gamma_n)^2$（比 $0.99$–$1.01$）、Knight シフトの Stoner 増強 $1/(1 - U\chi_0(0))$、既存の `moriya_t1_form_factor_rate` との一致（3 通りの結合配置で 6 桁）、二層に対称に結合した核で層について奇のスピン揺らぎが厳密に打ち消されること。超微細結合は入力です。$\delta$ 関数は幅 $\eta$ で正則化し、$\eta$ はメッシュの準位間隔より小さくできません。$\eta > k_BT$ のときは警告を出し、$\eta$ への感度を報告します。スピン部分だけを扱います（軌道緩和、四重極緩和、スピン軌道結合は対象外）。
- **Matsubara 周波数依存の感受率と同時刻相関（`fluctuation_dynamic.py`）**：静的な場合と同じペア基底で $\chi_0(\mathbf q, i\Omega_m)$ を求めます。虚時間の FFT（一様な $\tau$ 格子の上で伝播関数を解析的に作り、$\mathbf k$ についての FFT で畳み込み、$\tau \to \Omega$ には区分線形補間の厳密な変換を使う。$1/\Omega^2$ の裾を正しく持つ）と、参照用のバンドの直接和の 2 通りです。検算したのは、静的極限が `bare_susceptibility` と一致すること（直接和で $< 10^{-12}$）、FFT が $\Delta\tau$ について 2 次で収束すること（点数を倍にすると誤差が $1/4$。既定の格子で $0.05\%$ 以下）、裾の係数 $C_2$（$\Omega^2\chi_0 \to C_2$、一次モーメントの和則）、$k_BT\sum_m \chi_0(i\Omega_m) = \chi_0(\tau = 0)$、局所の Wick 和則 $n_\sigma(1 - n_\sigma)$（機械精度）。RPA を周波数について和を取ると同時刻のスピン・電荷相関が出ます。`2×2×2` クラスタでは、層間の $\langle \mathbf S\cdot\mathbf S\rangle$ と二重占有が $U = 0$ で厳密対角化と一致し、差は $U^2$ で増えます。RPA の同時刻相関は一次より先で Pauli 原理を破ります。スピンチャネルと電荷チャネルから求めた二重占有が $U^2$ の次数で食い違うので、両方の値を返します。
- **周波数依存の線形化 Eliashberg 方程式（`fluctuation_eliashberg.py`）**：静的なギャップ方程式に、RPA 頂点の Matsubara 周波数依存と質量増強 $Z$ を加えます。運動量は Fermi 面上に保ち、Fermi 面に垂直なエネルギーは広いバンドの極限で積分します。$Z_i(n) = 1 + (\pi k_BT/\omega_n)\sum_{n',j} w_j V^Z_{ij}(\omega_n - \omega_{n'})\,\mathrm{sgn}\,\omega_{n'}$、$\lambda\,\phi_i(n) = -\pi k_BT\sum_{n',j}\Gamma_{ij}(\omega_n - \omega_{n'})\,w_j\,\phi_j(n')/(|\omega_{n'}|Z_j(n'))$ で、正常頂点は $\tfrac32 U^s\chi_sU^s + \tfrac12 U^c\chi_cU^c - \tfrac14(U^s + U^c)\chi_0(U^s + U^c)$ です。偶周波数の解だけを扱い、行列を作らない Lanczos 法で解きます（密行列の解法を照合用に持つ）。検算したのは、頂点を静的に置いて $Z = 1$ にすると固有値が静的な値の $L = \sum_{n<N} 2/(2n+1)$ 倍に機械精度で一致し、ギャップ関数も同じになること（静的な方程式の順位に戻る）、Einstein フォノンの核での強結合極限 $T_c = 0.1827\,\Omega_E\sqrt{\lambda}$（$\lambda = 800$ で固有値 $1.00000$）と弱結合 $\lambda = 1$ での $T_c/\Omega_E = 0.1147$、Lanczos と密行列の一致（10 桁）、単一バンドでの正常頂点の式（12 桁）、複素ユニタリーな軌道回転に対する正常頂点の不変性。最後の検査は、複素共役の位置の誤りを検出します。この誤りは実数の軌道基底では結果を変えません。ドライバは同じ頂点から、動的で $Z$ あり、動的で $Z$ なし、静的、の 3 通りを返します。あわせて 2 つの診断を返します。静的な各チャネルの結合の周波数依存 $\lambda_g(m) = -\langle g|w\,\Gamma(i\Omega_m)\,w|g\rangle$ と、主要なスピンモードの周波数幅です。これらを用意したのは、磁気不安定の近くでは静的なギャップ方程式が偏った物差しになるためです。$\alpha_S \to 1$ で臨界スピンモードの静的な重みは $1/(1 - \alpha_S)$ のように発散しますが、周波数幅は同じ割合で狭くなり、静的な頂点は $\Omega = 0$ の値しか使いません。そのため、臨界モードに媒介されるチャネルが過大評価されます。$\alpha_S$ を 1 の近くに揃えてパラメータを比べるときに最も強く効きます。静的な固有値が同じでも、周波数依存が違う 2 つのチャネルは同等ではありません。ペアリングの証明書にこの注意を載せてあり、静的な計算で僅差の順位は周波数依存の方程式で確かめる必要があります。自己無撞着ではありません（裸の $G_0$ と RPA の頂点。FLEX ではない）。$\lambda = 1$ はこの近似の中での不安定条件で、固有値は温度と Matsubara の打ち切りに依存し、転移温度は報告しません。$\mathbf k$ メッシュと Fermi 面の点数についての収束は、小さいメッシュでしか確かめていません。

---

## 4. 厳密保存セクター分解と非保存多準位結晶場（CEF）ダウンフォールディング

1. **厳密保存セクター（`equipoise.sectors`：$\lVert [H, P_q] \rVert = 0$）**：
   - スピン $U(1)_{S^z}$、2D Kitaev $\mathbb{Z}_2$ フラックス、スピン付きフェルミオン $(N_\uparrow, N_\downarrow)$、スピンレス $U(1)_N$、および近藤格子 $(N_c, 2 S_{\mathrm{tot}}^z)$ に対応し、$\lVert [H, P_q] \rVert > 0$ では `SectorConservationError` で独立合算を拒否します。
   - `log-sum-exp` による $Z(T) = \sum_q Z_q(T)$ と非零選択則ブロック $P_{q'}\mathcal{O}P_q$ のみからボソン型応答（$S_{B^\dagger B}(\omega; T)$, Kubo $\chi_{\alpha\beta}(T)$）およびフェルミオン 1 粒子 Green 関数（`solve_fermionic_greens`：$G_{\alpha\beta}(i\omega_n; T), G_{\alpha\beta}^R(\omega + i\eta; T), A_{\alpha\beta}(\omega; T), G_{\alpha\beta}(\tau; T)$）を計算し、全ブロック完全 Lehmann 分解 `exact_sector_lehmann`（`is_exact=True`）と有限 Krylov 2 セクター近似 `sector_ftlm`（`is_exact=False`、Jackknife 誤差＋Krylov 収束監査付き）を明確に区別します。
2. **微視的 CEF+SOC ダウンフォールディングと多準位 CEF 格子（`single_ion.py`, `downfolding.py`, `multiplet_lattice.py`）**：
   - $4f^1\text{–}4f^{13}$ Stevens 結晶場と $3d/4d/5d$ Fock 空間厳密 ED、時間反転対 Kramers ゲージ固定、および 2 サイト Löwdin 正準射影（$\zeta_{\mathrm{SOC}} \ll U$ 摂動極限での Rau–Lee–Kee 発表式 $J, K, \Gamma, \Gamma'$ との一致を確認）を実装。
   - **基底多重項射影の妥当条件**：基底擬スピン＋定数 $\boldsymbol{\chi}_{\mathrm{VV}}$ への射影が妥当なのは、
     $$\frac{k_B T_{\max}}{\Delta_{\mathrm{CEF}}} \ll 1 \quad \left(\text{すなわち }\frac{\Delta_{\mathrm{CEF}}}{k_B T_{\max}} \gg 1\right) \qquad \text{かつ} \qquad \frac{\lVert H_{\mathrm{exchange}} \rVert}{\Delta_{\mathrm{CEF}}} \ll 1$$
     の**双方**が成り立つ場合に限られます。
   - 励起 CEF 準位が熱占有または交換混合する領域（$[H_{\mathrm{CEF}} + H_{\mathrm{exchange}}, P_n] \neq 0$）では `LocalMultipletExpansion` が多重項完結な $d_{\mathrm{keep}}$ 準位を明示保持します。ボンドごとの 1 イオン CEF 差し引きは 2 サイト加法模型内でのオンサイト項の代数的二重計数除去であり、多体環交換や配位環境依存補正まで保証するものではありません。
   - **残余 Van Vleck 補正 `chi_unkept_residual_vv` の適用範囲**：保持空間と非保持空間の交差項（$m < d_{\mathrm{keep}} \leftrightarrow n \ge d_{\mathrm{keep}}$）のみを加算する方式は、**非保持準位（$n \ge d_{\mathrm{keep}}$）の熱占有および交換混合が十分小さい低温・弱混合領域での近似**です（非保持準位が熱占有される温度域では、非保持準位内部の Curie・Van Vleck 応答や Schottky 比熱・エントロピーが効くため $d_{\mathrm{keep}}$ を増やす必要があります）。

---

## 5. 有限温度 Kubo 熱力学・$3\times 3$ 動的応答・磁気共鳴・ED-DMFT / 二層 CDMFT

- **Kubo FTLM（`ftlm.py`）・MPS Purification（`purification.py`）・純粋状態 METTS（`metts.py`）**：
  - 全熱力学ソルバーが虚時間 Kubo 積分 $\chi_{\alpha\beta}^{\mathrm{Kubo}}(T)$（`emu/mol`）で統一され、$[H, \mathcal{M}_\alpha] \neq 0$ での等時刻分散の偽発散を排除します。
  - **Purification の誤差特性**：超サイト TFD Purification にはモンテカルロ由来の**サンプリング統計雑音はありません**が、MPS ボンド切断誤差・虚時間 Trotter/TDVP 刻みおよび射影誤差という**決定論的な系統誤差**は残ります。
  - **METTS の崩壊基底と低温ボンド次元傾向**：非縮退ギャップ系などの低温極限では $\chi_{\mathrm{METTS}} \sim \chi_{\mathrm{GS}}$（対 $\chi_{\mathrm{Purification}} \sim \chi_{\mathrm{GS}}^2$）となる傾向が期待されますが、一般模型に対する計算量保証ではなく縮退基底状態や臨界系では変化します。素数・素数冪次元（$d = 2$ Pauli、$d = 4$ 2量子ビット安定器 5 基底、奇素数 Wootters–Fields $d+1$ 基底）では完全 MUB を用い、一般の合成次元 $d \ge 6$ では実行時に全基底対・全ベクトル対で $\lvert \langle b_i \vert b'_j \rangle \rvert^2 = 1/d$ を検証し、満たされない場合は検証済み直交基底 $(I_d, F_d)$ へ安全にフォールバックします（METTS の正準定常性自体に MUB は必須ではありません）。
- **完全 $3\times 3$ 実時間 Barthel TFD 動的応答と揺動散逸定理（`thermo_dynamics.py`）**：
  - $S_{\alpha\beta}(\mathbf{q}, \omega; T) = \int dt\,e^{i\omega t} \langle \delta\mathcal{M}_\alpha(\mathbf{q}, t)\delta\mathcal{M}_\beta(-\mathbf{q}, 0)\rangle_T$ の規約のもとで KMS 条件は $S_{\beta\alpha}(-\mathbf{q}, -\omega; T) = e^{-\beta\hbar\omega} S_{\alpha\beta}(\mathbf{q}, +\omega; T)$ であり、散逸感受率テンソル（`chi_imag_tensor`）は
    $$\chi''_{\alpha\beta}(\mathbf{q}, \omega; T) = \frac{1}{2}\bigl[S_{\alpha\beta}(\mathbf{q}, +\omega; T) - S_{\beta\alpha}(-\mathbf{q}, -\omega; T)\bigr] = \frac{1 - e^{-\beta\hbar\omega}}{2} S_{\alpha\beta}(\mathbf{q}, \omega; T)$$
    で与えられます（$\hbar = 1$ エネルギー単位；有限打ち切り時間 $t_{\max}$ と窓幅 $\eta$ による系統誤差が伴い、有限クラスタの NMR $1/T_1(T)$ 絶対値比較には $(N, \eta)$ 外挿が必要です）。
- **磁気共鳴（`resonance.py`）**：118 核種 IUPAC 2001 $\Xi$ 基準化合物原点に基づく NMR/NQR（`NMRProbe`）、ESR（`ESRProbe`）、ダイヤモンド $\mathrm{NV}^-$ / hBN $\mathrm{V_B}^-$ ODMR（`ODMRProbe`）。
- **有限温度 Anderson 不純物・単一バンド ED-DMFT・2 サイト二層ラング Cellular DMFT（`dmft.py`）**：
  - `solve_finite_t_anderson_impurity`：スター浴・鎖浴上の松原 $G_f(i\omega_n; T)$、Dyson 自己エネルギー $\Sigma_f(i\omega_n; T)$、局所／増分 Kubo $\chi_{\mathrm{imp}}(T)$ を計算し、$U_f = 0$ レゾルベント一致・因果律 $\mathrm{Im}\,\Sigma_f(i\omega_n > 0) \le 0$・粒子正孔対称性・高周波モーメント（$\Sigma_\infty, \Sigma_1$）・$T \to 0$ 連分数 Lanczos 収束を自動監査（離散少数浴のため実軸 $A_f(\omega)$ は幅 $\eta$ 依存であり、幅非依存な松原軸を主出力とします）。
  - `run_ed_dmft` & `audit_ed_dmft_bath_sensitivity`：Bethe 格子（$D = 2t$）・2D 正方格子上の解析的ヤコビアン多初期値 Levenberg–Marquardt 浴フィッティング（対話実行は $N_b \in \{2, 3, 4\}$ で 1 秒未満；$N_b \ge 6$ は `allow_large_bath=True` 指定時を除き拒否）により、半充填 Mott 金属–絶縁体クロスオーバー（$k_B T / D > 0.025$）および低温転移における浴サイズ $N_b$・周波数重み $1/\omega_n^p$・初期解依存性を定量監査し、未収束時は `phase_diagnosis = "unconverged_*"` と警告を明示します。
  - `run_bilayer_rung_cdmft` & `compare_bilayer_cdmft_and_clusters`：常伝導 2 サイト層間ダイマー Cellular DMFT（$N_c = 2$＋鏡映結合／反結合浴 $N_b \in \{2, 4\}$）。$U = 0$ 二層状態密度・$t = 0$ 16 状態孤立二量体・$t_\perp = J_\perp = 0$ での単一サイト ED-DMFT への機械精度還元を満たし、ED 限界を超える `2×2×2 + 浴` 熱計算や離散浴アーティファクトと分離できない少数浴 Nambu 超伝導秩序主張を `SolverRefusalError` で決定論的に拒否します。

---

## 6. 有効模型の実測収束監査（`LimitCertificate`）とイオンあたり規格化 CPT/RPA

- **実測収束次数の監査（`EffectiveModel` / `LimitCertificate`）**：有限個の小クラスタ ED 残差から対数回帰指数 $p_{\mathrm{emp}}$ と演算子引き戻し誤差を評価する機構は、数学的な意味での収束証明ではなく**検証した有限サイズ・有限パラメータ範囲における経験的収束検証（実測収束次数の監査）**です（例：周期 Anderson $\to$ 近藤格子で $U_f / t = 48$ でも約 $10\%$ 残る近藤相関残差を明示警告）。
- **イオンあたり規格化 CPT / RPA（`cluster_perturbation_susceptibility`）**：1 イオンあたりのモル帯磁率 $\boldsymbol{\chi}_0^{\mathrm{ion}}$ と整合するよう、クラスタ間結合行列 $\mathbf{J}_{\mathrm{cluster}}(\mathbf{q})$ をクラスタ内磁性イオン数 $N_{\mathrm{cluster}}$（`result.num_sites` から自動取得）で割る規格化（`bonds_normalization="per_cluster"`）を標準とし（8 サイト周期交替二量体鎖 ED と $10\text{–}60\text{ K}$ で相対誤差 $\le 0.12\%$ で一致）、Stoner 不安定 $\lambda_{\max}(T) \ge 1$ を `ProjectionRefusalError` で拒否します。

---

## 7. 2D フラストレート磁化プラトー・OYA 整合監査と超格子 NMR 分裂（`plateaus.py`）

- **二部分割 $U(1)_{S^z}$ Kronecker Lanczos と下側凸包 Legendre 変換（`solve_magnetization_plateaus`, `plateaus_eigen.hpp`）**：
  - `triangular_2d`（$C_6$ 対称かつ 3 副格子 $\mathbf{K} = (4\pi/3, 0)$ 整合な Bernu 傾斜トーラス `bernu_12` [$N = 12$]・`bernu_21` [$N = 21$] 対応）、`kagome_2d`（$N = 3 l_1 l_2$ および $D_6$ 対称 12 セル傾斜 36 サイトトーラス `cluster_preset="kagome_36"` [$N = 36$, $2^{36} = 6.87 \times 10^{10}$]）、および `shastry_sutherland_2d`（ダイマー隣接配列 `(2d, 2d+1)`, $N = 4 l_1 l_2$）を実装し、XXZ 異方性と $U(1)_{S^z}$ を保存する面外 Dzyaloshinskii–Moriya 相互作用 $D_z$（独立 $2^N$ 密行列 ED と $T = 0$・有限温度の双方で $< 10^{-14}$ 一致）に加え、`energy_unit in {"meV", "K", "J"}`（`j_coupling_value`, `j_coupling_unit`）と `field_unit in {"J", "T"}` の厳密単位換算に対応します。
  - マルチスレッド C++20 行集約型（destination-row gather）二部分割 3 項 Lanczos カーネル（`cpp/plateaus_eigen.hpp`、RAM 3 ベクトルのみ使用）により、**クラスタ継ぎ合わせなしで $3\times 3$ カゴメ（$N = 27$、全 14 セクター $\max\dim = 20{,}058{,}300$、$E_0 / N = -0.4362780 J$ で Läuchli, Sudan & Sørensen, *PRB* **83**, 212401 [2011] と全桁一致）の完全な $m / m_{\mathrm{sat}} \in [0, 1]$ 磁化曲線**と、36 サイト `kagome_36` の高磁場域 $m / m_{\mathrm{sat}} \ge 1/2$（$\dim \le 94{,}143{,}280$）を厳密計算します。
- **解析的固有状態検算と $\chi = 1$ Clifford 分離**：
  - **カゴメ格子 $m / m_{\mathrm{sat}} = 1/9, 1/3, 5/9, 7/9$ プラトー系列と $7/9$ 局在マグノン六角形結晶** [Schulenburg et al., *PRL* **88**, 167207 (2002); Capponi et al., *PRB* **88**, 144416 (2013); Nishimoto, Shibata & Hotta, *Nat. Commun.* **4**, 2287 (2013)]：`verify_kagome_localized_magnon_crystal()` が非接触 $\sqrt{3}\times\sqrt{3}$ 六角形上の 3 マグノン（$N = 27$, $E_0 = +4.5 J$, 残差 $1.5 \times 10^{-15}$）および 4 マグノン（$N = 36$ `kagome_36`, $E_0 = +6.0 J$, 残差 $1.0 \times 10^{-15}$, 分散 $\sigma_H^2 = 1.0 \times 10^{-30}$）厳密固有状態を構成し、飽和磁場 $h_{\mathrm{sat}} = 2 J_z + J$ 直下の巨視的ジャンプ $\Delta(m / m_{\mathrm{sat}}) = 2/9$（$N = 27$ で $n_{\mathrm{down}} = 1, 2$、$N = 36$ で $n_{\mathrm{down}} = 1, 2, 3$ をスキップ）と $5/9$ プラトーの成長（$N = 27$ の $\Delta h = 0.3126 J$ から $N = 36$ で $\Delta h = 0.3379 J = 2.03 \times \Delta h_{\mathrm{FS}}$）を検証します。なお周長 2 の `3×2` トーラス（$L_2 = 2$ で六角形が周期境界を跨いで自己接触し有限サイズ $2/3$ 段差を生じる）は `"short_periodic_axis_finite_size_artifact_candidate"` として自動警告・区別されます。
  - **Shastry–Sutherland 直交ダイマー一重項** [Shastry & Sutherland, *Physica B+C* **108**, 1069 (1981); Miyahara & Ueda, *PRL* **82**, 3701 (1999); Kageyama et al., *PRL* **82**, 3168 (1999)]：$\mathrm{SrCu_2(BO_3)_2}$ の標準文献規約に従い、**`J`（別名 `J_dimer`）をダイマー内対角結合、`J_prime`（$J'$, 別名 `J_inter`）をダイマー間正方格子結合**（$\mathrm{SrCu_2(BO_3)_2}$ では $J/k_B \approx 85\text{ K}, J'/J \approx 0.63 < 0.675, g_c \approx 2.28$）と定義します。ダイマー対間の必要十分消滅条件 $\lvert J_{u_1 u_2} - J_{u_1 v_2} - J_{v_1 u_2} + J_{v_1 v_2} \rvert = 0$ と厳密基底エネルギー $E_0 = -\frac{3}{8} J N$（$N = 16$ で残差 $7.1 \times 10^{-15}$）を検証し、20 コセット Spin `CAMPS` が直交ダイマー一重項相を **$\chi = 1$（$S_{\max} = 0$）** へ分離することを実証しています（通常 `MPS` は $\chi = 2, S_{\max} = \ln 2$）。
- **OYA 定理・$1/N$ 段差フィルタと超格子 NMR スペクトル接続（`audit_plateau_commensurability`, `simulate_plateau_nmr_spectrum`）**：
  - Oshikawa–Yamanaka–Affleck 条件 $V_{\mathrm{mag}} (S - \langle S^z \rangle) \in \mathbb{Z}$ [Oshikawa, Yamanaka, Affleck, *PRL* **78**, 1984 (1997)]、周期境界超格子の整合性、段差幅増強比（$\ge 1.55\text{–}1.60$）、および縦 Bragg ピーク $S^{zz}(\mathbf{Q}) \ge 0.45$ により通常の $1/N$ 有限サイズ段差を除外します（`bernu_12` では有限サイズ段差の $0, 2/3$ を除外し $1/3$ のみを候補抽出）。単一クラスタの段差幅は熱力学極限の下限にはならないため、各候補に `"thermodynamic_certification": "unscaled_finite_cluster_candidate"` を明記し、`hc1_within_scanned_window` は走査 $S^z$ 窓が下側で打ち切られていないことのみを表します。
  - プラトー上の局所磁気モーメント $\boldsymbol{\mu}_j = \mathbf{g}\langle \mathbf{S}_j \rangle$ を `NMRProbe`（`onsite`, `bond_midpoint`, `dimer_bridging`, または任意の転移超微細結合 `ligand_couplings`）へ直結し、三角 $1/3$ プラトーの `2:1`（`uud`）二峰性分裂や Shastry–Sutherland $1/2$ プラトーの ${}^{11}\mathrm{B}$ / ${}^{63}\mathrm{Cu}$ 超格子線分裂を出力します（周期トーラスでの微小副格子対称性破れ磁場 `pinning_field` と未ピン留め並進対称平均の違いを出力に明記）。

---

## 8. 古典 $O(3)$ 並列テンパリング MC・Luttinger–Tisza 下界と熱的 Order-by-Disorder（`classical_mc.py`）

- **部分格子彩色ベクトル化・球面 Heatbath＋Overrelaxation＋並列テンパリング（`run_classical_spin_mc`）**：
  - 量子ソルバーと同一の `SpinModelSpec` から一般の双線形 $3\times 3$ ボンド交換行列（Heisenberg, XXZ, Kitaev, $\Gamma$, $J_3$, $J'$, 反対称 DM）、1 イオン異方性 $\mathbf{S}_i^T \mathbf{K}_i \mathbf{S}_i$、および $\mathbf{g}$ テンソル Zeeman 項をコンパイルします（4 体 Toric Code・3 体 $\kappa$・双二次 $\beta_{\mathrm{bq}} \neq 0$・フェルミオン／ボソン模型は `SolverRefusalError` で拒否）。
  - Welsh–Powell 頂点彩色により、桁落ち・オーバーフロー耐性を持つ厳密球面 Heatbath（`expm1`/`log1p` 逆 CDF）とエネルギー保存 Overrelaxation（$S^2$ 上の鏡映 $\Delta E = 0$）を同一色サイト・全 $R$ 温度レプリカ一括でベクトル更新し、STM `qmc_parallel_tempering` ライブ進捗・Madras–Sokal 自己相関時間 $\tau_{\mathrm{int}}$・10 ビン Jackknife 誤差に加えて、古典 $S^2$ 対量子 $S(S+1)$ Curie 比および低温古典等分配（$T \to 0$ で $C \to k_B$）のガードレール警告を出力します。
- **厳密解析参照と量子零点対古典熱的プラトー比較**：
  - 開放 1D 古典 Heisenberg 鎖の厳密解析解 [M. E. Fisher, *Am. J. Phys.* **32**, 343 (1964)] およびゼロ磁場 $(3N)\times (3N)$ 行列による厳密 Luttinger–Tisza 基底エネルギー下界 $E_{\mathrm{cl}} / N \ge \lambda_{\min}(\mathbf{M}) S^2$ [Luttinger & Tisza, *Phys. Rev.* **70**, 954 (1946)]（$S = 1/2$ で三角 $120^\circ$ の $-0.375 J$、カゴメの $-0.25 J$）と照合します。
  - `compare_quantum_and_classical_plateaus` により、等方三角格子の $T = 0$ 古典線形磁化 $m / m_{\mathrm{sat}} = h / (4.5 J)$（連続共面縮退により $T = 0$ プラトー幅ゼロ）と、`bernu_12` の $T = 0$ 量子零点 `1/3` プラトーおよび有限温度での古典エントロピー的 `uud` 共線秩序選択 [Kawamura & Miyashita, *J. Phys. Soc. Jpn.* **54**, 4530 (1985)] を直接比較できます。


---

## 9. 横断トポロジカル熱ホール効果の近似階層と準 2 次元マグノン BEC 量子臨界点（`thermal_hall.py`, `bec_qcp.py`）

- **近似階層の明示と可解極限の異表現相互検算（`verify_thermal_hall_solvable_limits`）**：
  - 4 種の熱ホール機構に `approximation_tier` を付与し、厳密可解無渦セクターの自由 Majorana（カイラル 2D Kitaev $H_K + H_\kappa$）、磁気秩序・磁場偏極状態の調和 $1/S$ LSWT マグノン（カゴメ強磁性＋DM $\mathrm{Lu_2V_2O_7}$ および高磁場傾斜 $\alpha\text{-}\mathrm{RuCl_3}$；`14 T` LSWT 曲線は磁場偏極相のマグノンでありゼロ〜低磁場 Kitaev スピン液体の Majorana とは別領域）、ダイマー一重項相のボンド演算子トリプロン（$\mathrm{SrCu_2(BO_3)_2}$ $12\times 12$ Nambu BdG）、および孤立開放クラスタの有限幅診断 `"open_cluster_finite_eta_diagnostic_only"`（$\eta \to 0^+$ での 0 次元 Ward 相殺 $< 10^{-16}$ は孤立小片の恒等式であり熱力学極限の輸送量子化とは区別）を明確に分離します。
  - `verify_thermal_hall_solvable_limits()` により、偏極カゴメ強磁性＋DM における $6\times 6$ Colpa パラユニタリ LSWT と $S_{\mathrm{tot}}^z = N/2 - 1$ の厳密 1 マグノン $3\times 3$ Bloch ハミルトニアンの $< 10^{-13}$ 一致、ランダム $\mathbf{q}$ 依存 $U(1)^M$ 固有ベクトル位相ゲージ不変性（$< 10^{-14}$）、粒子正孔共役 Chern 双対 $C_{\nu, -}^{(-\Sigma_z)} = -C_{\nu, +}^{(+\Sigma_z)}$、$k$ メッシュ収束（$N_k = 16 \to 24 \to 36$）、および孤立ダイマー極限での 4 スピン 16 次元厳密 ED との $< 10^{-13}$ 一致を検証します。
- **$\mathrm{YbCl_3}$ 準 2 次元マグノン BEC-QCP・2D BKT クロスオーバーと希薄気体妥当窓（`Quasi2DMagnonBECModel`）**：
  - 2 次元対数 T 行列頂点 $U_{\mathrm{eff}}(T, H) = [U_{\mathrm{bare}}^{-1} + \Pi_{\mathrm{2D}}(\mathcal{E})]^{-1}$（短距離 UV 尺度 $U_{\mathrm{bare}}$ と純ハードコア極限 $U_{\mathrm{bare}} = \infty$ の双方に対応）を単一の $C^1$ 連続 Bogoliubov–Popov グランドポテンシャル $\Omega(T, H)$ で評価し（Maxwell 残差 $< 10^{-11}$；$H_s \approx 5.93\text{ T}$ は面内磁場 $\mathbf{H} \parallel a$ および $(J = 0.421\text{ meV}, g_a = 3.68)$ に対応）、純 2D（$J_\perp = 0$）での Mermin–Wagner $T_c^{\mathrm{3D\text{-}BEC}} \equiv 0$ と 2D BKT 準凝縮転移 `estimate_2d_bkt_temperature_K`（$T_{\mathrm{BKT}}(H) > 0$）、および微小層間結合 $J_\perp > 0$ による 3D BEC ドームを区別します。また $H_s$ 近傍の希薄ボース気体展開が定量的に妥当な磁場領域 $H \ge 0.65 H_s \approx 3.85\text{ T}$ を `audit_dilute_bose_gas_validity`（`dilute_validity_mask`, `strict_dilute_window`）で自動監査します。

---

## 10. クエンチボンド乱れ・強乱れ繰り込み群ランダム一重項状態と不均一 NMR／拡張指数 $T_1$（`disorder.py`）

- **対数変数によるアンダーフロー耐性 Dasgupta–Ma–Fisher 強乱れ繰り込み群（`run_dasgupta_ma_sdrg`）**：
  - 1D ランダムボンド XXZ 鎖（$0 \le \Delta \le 1, L \le 4000$）を $(\ln J_b^\perp, \ln J_b^z)$ の双方向連結グラフ上で繰り込み、2 次 Schrieffer–Wolff 消去則 $\tilde{J}_{\mathrm{eff}}^\perp = \frac{J_L^\perp J_R^\perp}{\Omega_\perp + \Omega_z}, \tilde{J}_{\mathrm{eff}}^z = \frac{J_L^z J_R^z}{2\Omega_\perp}$ と 2 次自己エネルギー補正・周期リング並列ボンド `logaddexp` 合算により（$\Delta \in \{0, 0.5, 1\}$ の 4 サイト開放／周期厳密 ED と $< 10^{-5}\text{ meV}$ で一致）、Fisher の無限乱れ固定点における活性化トンネルスケーリング $\ln(\Omega_0/\Omega) \propto \sqrt{r}$、一重項長分布 $P(r) \propto r^{-2}$、および滑らかな 4 準位 RG ダイマー熱力学 $\chi(T), C(T), S(T)$ を再現します（強磁性ボンド $J \le 0$・Ising 域 $\Delta > 1$ は `SolverRefusalError` で拒否、弱乱れ前漸近域を自動警告）。
- **保存 $U(1)_{S^z}$ クエンチ乱れアンサンブル・不均一 NMR 広幅化と Johnston 拡張指数 $T_1$（`run_disordered_spin_ensemble`, `simulate_disordered_nmr_and_stretched_t1`）**：
  - `1d_chain`, `kagome_2d`, `triangular_2d`, `honeycomb_2d`（`P_active <= 12`, $\max\dim = 924$）上でクエンチボンド乱れと非磁性サイト空孔の $N_{\mathrm{samples}}$ 実現を全 $U(1)_{S^z}$ セクター完全対角化し、サイト別・バルク帯磁率総和則 $\lvert P^{-1}\sum_i \chi_i^{\mathrm{unif}}(T) - \chi_{\mathrm{bulk}}^{zz}(T) \rvert < 10^{-15}$ と NMR スペクトル 1 次モーメント重心恒等式 $\langle K \rangle_{\mathrm{spec}}(T) \equiv K_{\mathrm{orb}} + A_{\mathrm{hf}} m_{\mathrm{bulk}}(T, B_0)/B_0$ を機械精度で保証しつつ、低温での一重項凍結ピーク $K_{\mathrm{peak}}(T) \to K_{\mathrm{orb}}$ と孤立スピン裾野による $\langle K \rangle(T)$ の乖離、およびセクター間 Lehmann 緩和率 $\{W_{1, s, k}(T)\}$ の多サイト緩和 $R(t) \approx \exp[-(t/T_1^*)^\beta]$ と Johnston の 1 次モーメント平均緩和時間 $\langle T_1 \rangle = (T_1^*/\beta)\Gamma(1/\beta)$（解析的 $\beta = 1/2$ Pollak–Johnston 逆 Laplace 分布で誤差 $< 2 \times 10^{-3}$）を検算します。

---

## 11. 3D パイロクロア双極子スピンアイス決定論的 CMC と ${}^{17}\mathrm{O}(1)/{}^{17}\mathrm{O}(2)$ モノポール磁気クーロン NMR（`spin_ice.py`）

- **3 次元周期 Ewald 双極子内部磁場テンソルと空間群 $Fd\bar{3}m$ 酸素 Wyckoff サイトの明示的区別（`build_ewald_dipolar_field_tensor_T`, `build_pyrochlore_oxygen_sites`, `simulate_spin_ice_17o_nmr`）**：
  - パイロクロア文献で混在する $Fd\bar{3}m$ の 2 種の原点選択——**Origin Choice 1** [G. Sala, ..., K. Kitagawa, M. Takigawa et al., *PRL* **108**, 217203 (2012)：`O(1) = 8a` $\mathrm{Dy_4}$ 四面体中心（$1/\text{f.u.}, T_d, \nu_Q = 0, r_{\mathrm{Dy\text{-}O}} = 2.192\,\text{\AA}$）、`O(2) = 48f` $\mathrm{Dy_2Ti_2}$ 架橋サイト（$6/\text{f.u.}, C_{2v}, x = 0.329, r_{\mathrm{Dy\text{-}O}} = 2.490\,\text{\AA}, r_{\mathrm{Ti\text{-}O}} = 1.960\,\text{\AA}$）] と **Origin Choice 2** [$\mathrm{Dy_2Ti_2O(1)_6O(2)_1}$：`O(1) = 48f, O(2) = 8b`]——の双方に同時対応し、Ewald 分割パラメータ不変性 $\max\lvert \mathbf{F}_{\mathrm{Ewald}}(\alpha_1) - \mathbf{F}_{\mathrm{Ewald}}(\alpha_2) \rvert < 10^{-12}\text{ T}$ に加え、磁化状態の $\mathbf{G} = \mathbf{0}$ 反磁場項 $-N_d \mu_0 \mathbf{M}$（球状試料 $N_d = 1/3$）を開放空間の球状打ち切り直接和と照合（$\mathbf{q} = \mathbf{0}$ 秩序状態で差 $< 2\text{ mT}$）しています。
  - **四面体中心酸素（`8a/8b`, $\nu_Q = 0$）**：3D 周期 Ewald 双極子総和により、`2-in-2-out` 氷則ループ相関が最近接 4 スピン値（$4.068\text{ T}$）をフリーパラメータなしで $4.325 \pm 0.038\text{ T}$（$24.96\text{ MHz}$, $T = 0.35\text{ K}$）へ強め、熱励起した `3-in-1-out` モノポールが $3.70\text{ T}$（$21.4\text{ MHz}$）近傍の副ピークを生むと同時に長距離 $1/r^2$ 磁気クーロン場によって `2-in-2-out` ピーク幅を約 $4.4$ 倍（$38.0\text{ mT} \to 167.4\text{ mT}$）に広幅化します。
  - **$\mathrm{Dy_2Ti_2}$ 架橋酸素（`48f`, $I = 5/2$ 回転 $C_{2v}$ EFG）**：右手系局所主軸 $R_{\mathrm{EFG}, p} = [\hat{\mathbf{e}}_{\mathrm{Dy\text{-}Dy}}, \hat{\mathbf{e}}_{C_2}, \hat{\mathbf{e}}_{\mathrm{Ti\text{-}Ti}}] \in SO(3)$ で回転した $6\times 6$ Zeeman＋四重極ハミルトニアンを厳密対角化します。各 `48f` の最近接 2 個の $\mathrm{Dy}^{3+}$ は**同一四面体**に属するため、任意の `2-in-2-out` 状態（および `[111]` カゴメアイスプラトー）では反平行 `in-out` 対（3D Ewald $0.179\text{ T}$；最近接 2 スピンのみでは $0.501\text{ T}$）と平行 `in-in/out-out` 対（3D Ewald $0.802\text{ T}$；最近接 2 スピンのみでは $1.158\text{ T}$）が厳密に **$2 : 1$（$0.667 : 0.333$）** に分裂し、高磁場 $\mathbf{B} \parallel [111]$ の `3-in-1-out` モノポール結晶相で **$1 : 1$（$0.500 : 0.500$）** へ不連続に遷移します（モノポールホッピング BPP 緩和＋高温結晶場 Orbach 緩和 $1/T_1(T)$ [K. Kitagawa et al., *PRB* **77**, 214403 (2008)] も統合）。

---

## 12. ハミルトニアン対称性の自動検出・既約表現縮約と Agentic `QE` / `QE-GIPAW` 連携ノウハウ（`symmetry.py`, `abinitio.py`）

- **3 層自動対称性縮約パイプライン（`discover_symmetries` $\to$ `build_irrep_decomposition` $\to$ `SymmetryReducedSolver`）**：
  - **ハミルトニアンからの連続・結合スピン空間対称性検出（`SymmetryDiscoveryReport`）**：結晶座標だけでなく実際の交換テンソル $J_{ij} \in \mathbb{R}^{3\times 3}$・Zeeman 磁場・$g$ テンソル・Pauli 項から、連続 $SU(2)$（$\lVert [H, \mathbf{S}_{\mathrm{tot}}] \rVert = 0$）、任意の傾いた連続 $U(1)_{\hat{\mathbf{n}}}$ 保存軸（$\hat{\mathbf{n}} \to \hat{\mathbf{z}}$ へ整列する $R_{\mathrm{align}} \in SO(3)$）、Bravais 並進群、および SOC 結合スピン空間群 $J_{g(i)g(j)} = R_g J_{ij} R_g^T, R_g^T \mathbf{h}_{g(i)} = \mathbf{h}_i$（反転・鏡映に対する軸性ベクトル変換則を含む）を検証します。
  - **項別 GF(2) Pauli 中心化核の局所性・相互可換性監査**：Pauli 項ごとの GF(2) シンプレクティック中心化核（$\forall a: [P_a, Q] = 0$、異なる項間の相殺を含まない十分条件）から Pauli 重みと空間局所性順に候補を抽出し（Kitaev プラケット／ループ安定器 $W_p$ 等）、生成元間の相互可換性 $[Q_\mu, Q_\nu] = 0$ と全ハミルトニアンに対する $\lVert [H, Q_\mu] \rVert = 0$ を明示検証します。
  - **同時対角化の可換性・射影表現因子系・反ユニタリー時間反転の厳密分離**：
    1. *固定磁化セクターとの可換性監査（$[P_q, U_g] = 0$）*：$U(1)$ 保存軸を反転させる操作（$R_g \hat{\mathbf{n}} = -\hat{\mathbf{n}}, M \to -M$）は固定 $M$ 射影演算子と非可換であるため、同時既約表現射影は軸保存部分群 $G_{\mathrm{stab}}(\hat{\mathbf{n}})$ に厳密制限し、$M \leftrightarrow -M$ 対称性は厳密縮重度として合算します。
    2. *小群 $G_{\mathbf{k}}$ の射影因子系監査と巡回部分群フォールバック*：固定運動量空間 $\mathcal{V}_{\mathbf{k}}$ 上で $U_g U_h = U_{gh}$（非射影表現）を数値監査してから Dixon クラス和指標射影を構築し、非共型空間群や半整数スピン $SU(2)$ 二重群による射影位相因子 $\omega(g, h) \neq 1$ が現れた場合は漏洩ゼロで検証済み巡回部分群へ決定論的にフォールバックします（全実行で次元総和 $\sum_b g_b \dim H_b \equiv D_{\mathrm{Hilbert}}$ を検証）。
    3. *反ユニタリー時間反転 $\Theta = (-i\sigma^y)^{\otimes N} K$*：線形ユニタリー射影からは分離し、奇数サイト半整数スピン系のクラマース二重縮退（$\Theta^2 = (-1)^N = -1$）および $\pm\mathbf{k}$ ペアリング監査にのみ用います。
    4. *条件付き Wigner–Eckart $SU(2)$ 最高ウェイト単一チャネル縮約と $R_{\mathrm{dim}}, R_{\mathrm{time}}$ 分離記録*：`max_su2_sector_dim` 以下で最高ウェイト空間 $\ker S_{\mathrm{tot}}^+$ を構築し、完全 $3\times 3$ $S_{\alpha\beta}(\mathbf{q}, \omega; T)$・非偏極中性子散乱 $I_{\mathrm{INS}}(\mathbf{q}, \omega; T)$・Moriya NMR $1/T_1(T)$ を **1 本の縦スカラーチャネル**（$\Delta S \in \{0, \pm 1\}, 0 \not\to 0$）と Clebsch–Gordan 係数から厳密復元し、次元圧縮比 $R_{\mathrm{dim}}$ と実測高速化率 $R_{\mathrm{time}}$ を分離して `SymmetryReductionCertificate` に記録します。
- **結晶 `.cif` 取り込み・4 添字 Wannier $U_{mnpq}$ ゲージ範囲と Agentic `QE` / `QE-GIPAW` 実務ノウハウ（`abinitio.py`）**：
  - **依存ゼロ `.cif` $\to$ 原始胞 `QE` `pw.x` 変換（`parse_cif_structure`, `export_qe_pw_input`）**：Wyckoff 軌道の対応を保持したまま CIF 対称操作を展開し、底心・体心・面心格子（`A, B, C, I, F`）では `reduce_to_primitive=True` により**結晶直交座標軸 $(a, b, c^*)$ を一切回転させずに**原子数半減（面心は $1/4$）の原始胞へ縮約します（GIPAW の $V_{\alpha\beta}, A_{\alpha\beta}$ がそのまま実験結晶軸に一致）。
  - **4 添字 Wannier クーロンテンソル $U_{mnpq}$ 対 $O(N_{\mathrm{orb}})$ Kanamori・`TB2J` 対 Löwdin の適用範囲**：複素 Wannier ゲージ変換 $W \in U(N_{\mathrm{orb}})$ 下で多体スペクトルを厳密不変に保つには $(H_1, U_{mnpq})$ の同時変換（`rotate_four_index_coulomb_tensor`）が必要であり、3 パラメータ実 Kanamori 形が閉じるのは実直交変換 $O(N_{\mathrm{orb}})$ に限られます（`project_four_index_to_kanamori` で非 Kanamori 残差を定量化）。また `parse_tb2j_exchange` は参照磁気状態周りの磁気力定理（摂動 Green 関数）交換であり、強相関極限の 2 サイト Fock/Löwdin `derive_exchange_from_wannier` と相補的です。
  - **エージェントによる `Quantum ESPRESSO` + `QE-GIPAW` 実行時の 5 つの実務上の注意点**：
    1. *MPI $\times$ OpenMP/BLAS スレッド過剰生成の防止*：マルチコア環境・Apple Silicon 等では必ず `mpirun -np P -x OMP_NUM_THREADS=1 -x OPENBLAS_NUM_THREADS=1 pw.x`（`gipaw.x` も同様）を指定し、$P \times N_{\mathrm{cores}}$ スレッド競合による $100$ 倍以上の速度低下を防ぎます。
    2. *GIPAW PAW 事前検査・バルク `local-TF` 禁止ガードレール・上流 `gipaw_setup.f90` の `two_fermi_energies` バンド切断バグ検知*：`preflight_qe_gipaw_calculation` および `inspect_upf_pseudopotential`（`patch_upf_gipaw_orbital_cutoffs`、UPF v2 / 旧 UPF v1 両対応）により、検証済み GIPAW 擬ポテンシャルの属性・カットオフ・`nbnd` を事前監査します。`export_qe_pw_input` はバルク PAW 計算でセミコア節のゼロ交差発散（`QE` `mix_rho.f90` の $|\tilde{\rho}(\mathbf{r})|^{-1/3}$ 重み）を招く `mixing_mode = 'local-TF'` を拒否し、`'plain'`（`nspin = 2` 時は `verbosity = 'high'`）を既定とします。また金属スメアリング下で `tot_magnetization` を固定すると（`two_fermi_energies = .true. .and. lgauss`）、`pw.x` は `ef_up, ef_dw` のみを設定して `pwcom%ef = 0.0 Ry` のまま残すため、`qe-gipaw` の 7.4 までのリリース版の `src/gipaw_setup.f90`（`nmr`/`epr` のみをエラー停止；現行 `master` では `ef_up` / `ef_dw` を使うよう修正済み）が `nbnd_occ(ik)` を `0.0 + xmax * degauss` で打ち切り、`efg` / `hyperfine` の GIPAW 再構成項を狂わせます（誤差の大きさは系に依存し、ここで調べた例では約 $2$ 倍）。`tot_magnetization` を使わず `starting_magnetization` のみで解いた単一 $E_F$ の `nspin = 2` 状態は `nspin = 1` と $< 3\times 10^{-5}\text{ a.u.}$ で一致するため、金属系の GIPAW 計算では `tot_magnetization` 固定＋スメアリングを禁止します（${}^{139}\mathrm{La}$ の $Q$ は IAEA `INDC(NDS)-0833` / Itkin 2011 推奨値 $+0.206(4)\text{ barn}$ を採用）。
    3. *`qe-gipaw` 既定半径 $r_{\max} = 5.0\text{ Bohr}$（$2.646\text{ \AA}$）`core-relax` の隣接磁性イオン重なり誤差*：`qe-gipaw`（`hyperfine.f90`）の内殻スピン分極項（`core-relax`）は既定で半径 $5.0\text{ Bohr}$ の球内でスピン密度を積分するため（現行 `qe-gipaw` では `&INPUTGIPAW` の `core_relax_r_max` で変更可能、旧版では固定値）、結合長 $d < 2.65\text{ \AA}$ の酸化物・ハロゲン化物配位子核（$\mathrm{Ni\text{–}O} \approx 1.93\text{ \AA}$, $\mathrm{Cu\text{–}O}$, $\mathrm{Yb\text{–}Cl} \approx 2.6\text{ \AA}$ 等）では隣接磁性イオンの $3d/4f$ スピン殻を巻き込んで `core-relax` 列と `total` 列が破綻します。`core_relax_r_max` が使える版では最近接磁性イオン距離より小さく設定するか、`&INPUTGIPAW` で `core_relax_method = 0` とするか、 `parse_qe_gipaw_output(..., include_core_relax=False)`（`bare + GIPAW` 価電子再構成のみ）を使用します。
    4. *希土類 $4f$-in-core 対 open-$4f$ `DFT+U` の EFG 歪みと Landé スピン射影*：素の GGA で開殻 $4f$ を価電子扱いするとフェルミ面直上の偽結晶場分裂で配位子 EFG（$\nu_Q$）が $30\text{–}50\%$ 歪むため、閉殻格子 EFG 基準には $4f$-in-core PAW を併用し、開殻 $4f$ `DFT+U` からの移動超微細は `lande_spin_projection_factor(L, S, J)`（`(g_J - 1)/(g_J S_{\mathrm{DFT}})`、例：$\mathrm{Yb^{3+}}$ ${}^2F_{7/2}$ で $0.25$）により全角運動量 $J$ モーメント基準 $[T/\mu_B]$ へ換算します。
    5. *完全 $3\times 3$ テンソル出力・`spin_den` 非規格化規約（`select_spin`）・複数磁気副格子配置によるボンド分解*：`&INPUTGIPAW` に `verbosity = 'high'` を指定して直交 $3\times 3$ テンソル全文を出力させます。`qe-gipaw`（`hyperfine.f90`）は $S = 1/2$ ラジカル規約でありスピン密度 $\rho_\uparrow - \rho_\downarrow$ を `tot_magnetization` で割らないため、$A_{\mathrm{GIPAW}} / (2\gamma_n)$ は収束状態の**実内部超微細磁場 $B_{\mathrm{hf}}$［Tesla］そのもの**になります（`select_spin` で `rho_diff < 0` となった場合は全体の符号が反転）。したがって単位胞に複数の磁性イオンがある結晶では必ず収束サイト磁気モーメント $m_i\;[\mu_B]$ で規格化するか、`export_qe_pw_input(..., site_starting_magnetization=...)` による FM／副格子 AFM 等の複数配置から `fit_transferred_hyperfine_from_configurations` でボンド分解 $A_{ni}\;[\mathrm{T/\mu_B}]$ を抽出します。
