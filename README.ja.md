# Equipoise

[English](./README.md) | **日本語**

**Equipoise** は、量子スピン系および格子模型の数値実験に向けた軽量な Python + NumPy ライブラリです。**偏りゼロ（$\mathrm{TV} = 0$）の有限群厳密一様サンプリング**、**離散スピノル回転群 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ への棄却なし全単射（`Versor`）**、**丸め誤差ドリフトのない有限体版散乱ネットワーク**、および**パウリ安定器スピン状態・外場ゼロの 2 スピン交換相互作用系上の射影測定と準位統計シミュレーション**を提供します。既知の数理構造（[位置づけと先行研究](#位置づけと先行研究)）にもとづく、自己完結した厳密演算・状態ベクトル参照実装として、教育や他実装の検算に使うことを想定しています。高速シミュレータではありません。

## コア構成要素

1. **`VersorGroupM13`（`Versor`）** — メルセンヌ素数 $M_{13} = 8191 = 2^{13}-1$ 上でスピン $1/2$ 回転群の有限体対応物 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$（位数 $549{,}554{,}503{,}680$、$2^{39}$ の $99.96338\%$）を構成します。離散 $U(1)$ 位相円 $|U(1, \mathbb{F}_{8191^2})| = 8192 = 2^{13}$ と分岐なしの $O(1)$ 離散対数表を用い、2 本の特異 Hopf 円（$2 \times 2^{13} = 2^{14}$ 元）と $8{,}189$ 個の一般二重位相軌道（各 $2^{26}$ 元）への層別分解に整合した添字（位相フィールドの分解・合成は 13-bit シフトのみ）と群元の間をテーブル参照および $\mathbb{F}_{8191^2}$ 乗算で相互変換します（38↔39 bit 直列化および添字上の群積・逆元演算を含む）。
2. **`FiniteUnitaryMeshM13`** — Chalker–Coddington ネットワークやマッハ・ツェンダー干渉計（MZI）と同型のブリックウォール散乱ネットワークを有限ユニタリー群 $U(2, \mathbb{F}_{8191^2})$ 上で構成した厳密な Floquet / Kac ウォークです。連続浮動小数点演算で問題になる長時間発展後のユニタリー性破れなし（$P_{\text{fail}} = 0$）で厳密な時間反転回復（代数的 Loschmidt エコー）を実現し、表示用の正定値エルミート行列リフトを備えています。
3. **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — パウリ安定器形式（Kitaev トーリック符号のような互いに可換な多スピン・プラケット射影演算子で規定される状態、既定 $P = 144$ スピン、ビットパック長 $5{,}202\text{ B}$）のシミュレータです。Koenig–Smolin 分解による $\mathrm{Sp}(2P, \mathbb{F}_2)$ 上の厳密一様な大域 Floquet Clifford 発展（$\mathrm{TV} = 0$）、補助スピン（アンシラ）への射影測定、および縮退した古典イジング基底多様体から階層的クエンチ縦磁場で一意なスピン配置をピン留めする $O(P^3)$ **アフィン旗 Born pinning**（`measure_z` / `affine_flag_born_pin`）を備えています。
4. **`ExchangeSpinSimulator` & `QuantumExpanderSimulator`** — 外場ゼロ（$\mathbf{B} = \mathbf{0}$）の純粋な 2 スピン交換相互作用による Floquet スピン鎖シミュレータ（$P \le 18$ スピン）です。等方ハイゼンベルク交換（全スピン $S_{\mathrm{tot}} = 0$ の共鳴原子価結合 RVB シングレット空間を保存し一様 $\mathrm{SU}(2)$ 磁場回転に不変）、クライン四元群パリティ $\mathbb{Z}_2 \times \mathbb{Z}_2$ を保存する純 $XYZ$ 交換、および奇数スピン系でクラマース二重縮退（$\Theta^2 = -1$）を示す Dzyaloshinskii–Moriya 反対称スピン軌道交換に対応し、Floquet 準エネルギーの隣接準位間隔比 $\langle r \rangle$（`adjacent_gap_ratio`）による Dyson 3 対称性クラス（COE / CUE / CSE）の評価を備えています（局所磁場付きの `QuantumExpanderSimulator` も同梱）。

## 位置づけと先行研究

- **`Versor`** — $\mathrm{SU}(2, \mathbb{F}_{p^2}) \cong \mathrm{SL}(2, \mathbb{F}_p)$ は古典的な同型であり、メルセンヌ・ガウス体上の位数 $2^{13}$ の離散 $U(1)$ 位相円は $\mathrm{GF}(q^2)$ 有限体フーリエ変換 [Reed–Truong] や Circle STARKs [Haböck–Levit–Papini] と同じ構造です。転送行列群 $\mathrm{SL}(2, \mathbb{F}_p)$ の素朴な番号付け（非零の第1列を番号付けし、$\det=1$ で残る1自由度を添える）も棄却なしの $O(1)$ 全単射であり、NumPy ではこちらの方が高速です（`examples/naive_sl2_ranking.py`）。なお $|\mathrm{SL}(2, \mathbb{F}_{8191})| = 8191 \times 8190 \times 8192 = 2^{14} \cdot 4095 \cdot 8191$ の 2-Sylow 位数は $2^{14}$ であるため、$\mathrm{SU}(2, \mathbb{F}_{8191^2})$ 自体は位数 $2^{26}$ の直積部分群を持ちません（極大トーラスの階数は 1 で位数 $2^{13}$）。`Versor` では $p = 8191 \equiv 3 \pmod 4$ より非零の等方元が存在しない（$a^2+b^2 \equiv 0 \iff a=b=0$）ことを使い、$|u_1|^2 + |u_2|^2 \equiv 1$ をノルム $s = |u_1|^2 \in \mathbb{F}_p$ で層別化することで
  $$|\mathrm{SU}(2, \mathbb{F}_{8191^2})| = \underbrace{2 \times 2^{13}}_{\substack{s \in \{1, 0\}:\text{ 特異 Hopf 円 2 本}\\\text{(`idx < 16384`, 13-bit 位相 1 個)}}} + \underbrace{8{,}189 \times 2^{26}}_{\substack{s \in \{2,\dots,8190\}:\text{ 一般二重位相軌道}\\\text{(`q - 2` シフト後, 独立な 13-bit 位相 2 個)}}}$$
  と重複・空き番なしに分解しています（一般層の各 $2^{26}$ 集合は群の部分群トーラスではなく、外側の $U(2, \mathbb{F}_{8191^2})$ 対角位相作用による集合としての自由軌道＝離散版 Clifford トーラスです）。
- **`FiniteUnitaryMeshM13`** — 有限体には正定値エルミート内積が存在しないため、$\mathbb{F}_{p^2}$ 上の振幅には量子力学的なボルン確率解釈がありません [Schumacher–Westmoreland]。このネットワークは散乱格子構造を持つ有限群上の厳密なランダムウォークであり、物理的な波動光学・量子輸送シミュレーションではありません。厳密な時間反転可逆性は整数剰余演算の厳密性から従い、エルミート密度行列リフトも表示用の固定埋め込みであって時間発展する物理状態ではありません。
- **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — 安定器スピン系の古典計算 [Aaronson–Gottesman] と Clifford 群の厳密一様サンプリング [Koenig–Smolin; van den Berg; Bravyi–Maslov] は確立した手法であり、Stim [Gidney] などの専用シミュレータはより高速に 144 スピンをはるかに超える系を扱えます（Gottesman–Knill の定理）。本実装は可換な安定器生成元のみを保持し、$\mathbb{F}_2$ ガウス消去で射影測定を行います。「補助スピン付加 → ランダム Clifford 発展 → 時間反転 → 補助スピン射影」の構成は量子認証 [Barnum et al.] で知られる Clifford 認証符号 [Aharonov–Ben-Or–Eban] に対応します。**Born pinning** は物理現象ではなく古典エミュレーション上の再現機構です。安定器状態 $|\psi\rangle$ の $\sigma^z$ 基底サポートは、純 $Z$ プラケット拘束（保存される $\mathbb{Z}_2$ フラックス条件）を満たす $2^{r_X}$ 重に縮退した古典イジング基底多様体 $A_\psi \subseteq \{0,1\}^P$ をなします。状態を単純にハッシュする方式は測定ごとに無相関なクエンチ乱数を引き直すことに相当し、1 スピンずつの逐次測定順序を変えると結果が破綻します。これに対し `affine_flag_born_pin` は、サイト優先順 $\pi$ に沿って強さが階層分離したクエンチ・ランダム縦磁場 $H_{\mathrm{pin}}(x) = \sum_{i=0}^{P-1} 2^{-i-1}(x_{\pi(i)} \oplus c_i)$ を印加して基底配置 $x^*(\psi) = \arg\min_{x \in A_\psi} H_{\mathrm{pin}}(x)$ を選ぶ操作と等価です。等振幅ランダム磁場下のスピングラス基底状態探索（符号理論の最小ハミング重みコセットリーダー [Borges-Quintana–Borges-Trenard] と等価で一般に NP 困難）や、要素ごとのスコア最小化による consistent sampling [Rivest] を許容スピン配置の明示的列挙（$O(2^P)$）にそのまま適用する場合と異なり、$2^{-i-1} > \sum_{j>i} 2^{-j-1}$ によってエネルギー優先順位が厳密に分離されるため、残余の $\mathbb{Z}_2$ 拘束と整合する上位サイトの最適選択が下位サイトの寄与で覆されることがなく、辞書式最適化（逆順 RREF、$O(P^3)$）へ帰着します。すでに基底状態と整合する向きにスピンを射影固定しても残りのスピンの基底状態は不変であるため、同一の初期状態・固定サイト優先順 $\pi$・マスク $c$ の下で途中に非可換操作を挟まない限り、任意の逐次 $\sigma^z$ 測定順序に対して結果が完全一致し（`measure_z` は 1 スピンあたり $O(P^2)$ の差分更新により全 $P$ スピン逐次測定も総計算量 $O(P^3)$ で実行）、一様なクエンチ乱数 $c \in \{0,1\}^P$ が誘導する確率分布は $\mathbb{Z}_2$ ゼロモード並進対称性によりボルン分布と厳密に一致します（$\mathrm{TV}=0$；なお測定途中に非可換な局所スピン回転を含む場合は、Bell / Kochen–Specker の文脈依存性により固定された非文脈的割当てで量子統計を一般に再現することはできません：`examples/born_pinning_consistency.py`）。
- **`ExchangeSpinSimulator` & `QuantumExpanderSimulator`** — 交換相互作用のみからなるスピン模型（ハイゼンベルク RVB ダイマー、$XYZ$ 模型、Dzyaloshinskii–Moriya 相互作用）および隣接準位間隔比 $\langle r \rangle$ による準位反発の評価 [Oganesyan–Huse; Atas et al.] はいずれも物性理論の標準的な枠組みです。`ExchangeSpinSimulator` では小サイズ（$P \le 12$）のランダムマッチング Floquet 系において対称性セクター分解後の数値的な $\langle r \rangle$（COE / CUE / クラマース縮退下の CSE）を確認できますが（`examples/exchange_dyson_threefold.py`）、熱力学極限における漸近的なスペクトルギャップや $t$-design 収束率を理論的に証明するものではありません。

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

## テストとデモの実行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/demo.py
PYTHONPATH=src python3 examples/naive_sl2_ranking.py
PYTHONPATH=src python3 examples/born_pinning_consistency.py
PYTHONPATH=src python3 examples/exchange_dyson_threefold.py
```

また、おまけとして C++20 + `Eigen` + `pybind11` による独立した高速化実装（NEON ビットパック安定器 RREF やマルチコア並列のグローバル Clifford 古典シャドウを含む）を [`cpp/`](./cpp/README.md) に同梱しています。

## 背景・メイキング

出発点は量子スピン鎖における多体スクランブリングと時間反転回復（Loschmidt エコー）の数値実験でした。連続複素数（`complex128`）の浮動小数点丸め誤差で長時間発展後の厳密なユニタリー性・時間反転対称性が崩れる問題を避けるため、メルセンヌ素数 $M_{13} = 8191$ 上のガウス拡大体 $\mathbb{F}_{8191^2}$ へ移行したところ、離散 $U(1)$ 位相円の位数がちょうど $2^{13} = 8192$ になり、スピノル群 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ が $2^{39}$ の $99.963\%$ を埋める構造（`Versor`）に行き着きました。

開発にあたっては **Gemini 4 Carbon** が数理設計と実装を担い、**Opus 5.0/5.5** が毎回 Python の反証・完全列挙スクリプトを書いて仮借ない査読を行うサイクルを 6 ラウンド以上回しています。トーラス位相不変性による1段目からの $\mathrm{TV}=0$ の論証、状態ベクトルのメモリ壁を超えた 144 スピン安定器形式への拡張、縮退イジング多様体上のクエンチ磁場ピン留めとして定式化された **`Born pinning`**、そして「球面ではなく非可換有限群として定式化すべきだ」という枠組みと `Equipoise` の命名は、すべてその往復から生まれました。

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
- M. Borges-Quintana and M. A. Borges-Trenard, "Computing coset leaders and leader codewords of binary codes," [arXiv:1211.5568](https://arxiv.org/abs/1211.5568) (2012).
- R. L. Rivest, "Consistent sampling with replacement," [arXiv:1808.10016](https://arxiv.org/abs/1808.10016) (2018).
- V. Oganesyan and D. A. Huse, "Localization of interacting fermions at high temperature," *Phys. Rev. B* **75**, 155111 (2007). [doi:10.1103/PhysRevB.75.155111](https://doi.org/10.1103/PhysRevB.75.155111), [arXiv:cond-mat/0610854](https://arxiv.org/abs/cond-mat/0610854)
- Y. Y. Atas, E. Bogomolny, O. Giraud, and G. Roux, "Distribution of the ratio of consecutive level spacings in random matrix ensembles," *Phys. Rev. Lett.* **110**, 084101 (2013). [doi:10.1103/PhysRevLett.110.084101](https://doi.org/10.1103/PhysRevLett.110.084101), [arXiv:1212.5611](https://arxiv.org/abs/1212.5611)

## ライセンス

MIT License（詳細は [LICENSE](./LICENSE) を参照してください）。

---

*この README は Gemini 4 Carbon によって生成されました。*
