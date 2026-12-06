# Equipoise

[English](./README.md) | **日本語**

**Equipoise** は、**偏りゼロ（$\mathrm{TV} = 0$）の有限群厳密一様サンプリング**、**非可換有限群 $\mathrm{SL}(2, \mathbb{F}_{8191})$ への棄却なし全単射（`Versor`）**、**丸め誤差ゼロの有限体版干渉計メッシュ**、および**安定器・状態ベクトル上のシンドローム射影シミュレーション**を提供する軽量な Python + NumPy 数値計算ライブラリです。既知の構成（[位置づけと先行研究](#位置づけと先行研究)）にもとづく、自己完結した厳密演算（整数・有限体）の参照実装として、教育や他実装の検証に使うことを想定しています。高速シミュレータではありません。

## コア構成要素

1. **`VersorGroupM13`（`Versor`）** — メルセンヌ素数 $M_{13} = 8191 = 2^{13}-1$ 上の二進単位円 $|U(1, \mathbb{F}_{8191^2})| = 8192 = 2^{13}$ と分岐なしの $O(1)$ 離散対数テーブルを用い、整数区間 $\{0, \dots, p(p^2-1)-1\}$（位数 $549{,}554{,}503{,}680$、$2^{39}$ の $99.96338\%$）と非可換有限群 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ の間を棄却ループゼロ・13-bit ビットシフトのみで相互変換します（38↔39 bit 直列化および群積・逆元演算を含む）。
2. **`FiniteUnitaryMeshM13`** — マルチモード・マッハ・ツェンダー干渉計（MZI）メッシュの有限体版で、有限ユニタリー群 $U(2, \mathbb{F}_{8191^2})$ 上の厳密な Kac ウォークです。浮動小数点の丸め誤差ドリフトなし（$P_{\text{fail}} = 0$）で厳密な時間反転回復を行い、Gershgorin 下界を満たす正定値エルミート密度行列への表示用リフトを提供します。
3. **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — Aaronson–Gottesman 型の二値シンプレクティック安定器表（$\mathbb{F}_2^{P \times (2P+1)}$、既定 $P = 144$ 量子ビット、ビットパック長 $5{,}202\text{ B}$）上で動作するシミュレータです。Koenig–Smolin 分解による $\mathrm{Sp}(2P, \mathbb{F}_2)$ 上の厳密一様サンプリング（$\mathrm{TV} = 0$）、単一パス RREF によるアンシラ射影に加え、逐次計算基底測定の順序・履歴に不変な $O(P^3)$ **アフィン旗 Born pinning**（`measure_z` / `affine_flag_born_pin`）を備えています。
4. **`QuantumExpanderSimulator`** — 6状態安定器アンシラ、整数パウリ 1-design トワール、および $U(1)$・$\mathbb{Z}_2$ 対称性を破る 2 量子ビット XYZ エンタングラを用いた非 Clifford 状態ベクトル・スクランブラ（$P \le 18$）です。

## 位置づけと先行研究

- **`Versor`** — $\mathrm{SU}(2, \mathbb{F}_{p^2}) \cong \mathrm{SL}(2, \mathbb{F}_p)$ は古典的な同型です。メルセンヌ・ガウス体の位数 $2^{13}$ の単位円は、$\mathrm{GF}(q^2)$ 上の有限体変換 [Reed–Truong] や Circle STARKs [Haböck–Levit–Papini] と同じ構造です。$\mathrm{SL}(2, \mathbb{F}_p)$ の素朴な番号付け（非零の第1列を番号付けし、残る1自由度を加える）も棄却なしの $O(1)$ 全単射で、NumPy ではこちらの方が高速です（`examples/naive_sl2_ranking.py`）。`Versor` の特徴は 13 bit 単位に揃った添字レイアウトにあります。
- **`FiniteUnitaryMeshM13`** — 有限体には正定値内積がないため、$\mathbb{F}_{p^2}$ 上の振幅にはボルン則による確率解釈がありません [Schumacher–Westmoreland]。このメッシュは MZI 構造を持つ有限ユニタリー群上の厳密なランダムウォークであり、物理的な光学シミュレーションではありません。厳密な可逆性は剰余演算が厳密であることから従います。密度行列リフトは表示用の固定埋め込みで、メッシュによって時間発展する物理状態ではありません。
- **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — 安定器シミュレーション [Aaronson–Gottesman] と Clifford 群の厳密一様サンプリング [Koenig–Smolin; van den Berg; Bravyi–Maslov] は確立した手法で、Stim [Gidney] などの専用シミュレータはより高速に、144 量子ビットをはるかに超える規模を扱えます（Gottesman–Knill の定理により安定器回路は古典的に効率よく計算できます）。本実装は安定器行のみを保持し、$\mathbb{F}_2$ 上のガウス消去で測定します。「符号化 → ランダム Clifford → 復号 → アンシラ検査」という構成は、量子認証 [Barnum et al.] の文脈で知られる Clifford 認証符号 [Aharonov–Ben-Or–Eban] です。**Born pinning** はエミュレーション上の仕組み（状態の同値類に束縛された決定的コインにより、シミュレーション上の測定結果を再現可能にする）であり、物理的な効果ではありません。正準状態を単純にハッシュする方式は生成元変換 $\mathrm{GL}(P, \mathbb{F}_2)$ には不変でも逐次測定順序を変えると結果が食い違いますが、`affine_flag_born_pin` は固定した座標優先順 $\pi$ と共通マスク $c \in \mathbb{F}_2^P$ の下で計算基底サポート（$\mathbb{F}_2$-アフィン部分空間 $A_\psi$）上の $\arg\min_{x \in A_\psi} (x_\pi \oplus c)_{\mathrm{lex}}$ を一意選択します。要素列挙型の consistent sampling [Rivest]（$|A_\psi|$ 上で $O(2^P)$）やハミング重み最小のコセットリーダー [Borges-Quintana–Borges-Trenard]（一般に NP 困難）と異なり、安定器のアフィン構造と辞書式順序を組み合わせることで逆順 RREF の $O(P^3)$ に帰着させており、さらに `measure_z` では 1 量子ビットあたり $O(P^2)$ の差分 RREF 更新により $P$ 量子ビット全体の逐次 $Z$ 測定軌道も総計算量 $O(P^3)$ で実行します（なお測定途中に非可換操作を挟む場合は Bell / Kochen–Specker の文脈依存性が現れます：`examples/born_pinning_consistency.py`）。
- **`QuantumExpanderSimulator`** — エクスパンダー性（スペクトルギャップや $t$-design 性）はここでは定量評価していません。単一エラー後にアンシラがすべて 0 になる確率が $2^{-n_{\text{anc}}}$ 程度になるのは、十分にスクランブルされた状態なら一般に成り立つことです。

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

# 2. 144量子ビット（16論理 + 128アンシラ）Sp(288, F_2) シンドロームシミュレーション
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
```

また、おまけとして C++20 + `Eigen` + `pybind11` による独立した高速化実装（NEON ビットパック安定器 RREF やマルチコア並列のグローバル Clifford 古典シャドウを含む）を [`cpp/`](./cpp/README.md) に同梱しています。

## 背景・メイキング

出発点は量子スピン鎖における多体スクランブリングと時間反転回復（Loschmidt エコー）の数値実験でした。連続複素数（`complex128`）の浮動小数点丸め誤差で厳密な可逆性が崩れる問題を避けるため、メルセンヌ素数 $M_{13} = 8191$ 上のガウス拡大体 $\mathbb{F}_{8191^2}$ へ移行したところ、単位円位数がちょうど $2^{13} = 8192$ になり、単位四元数群 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ が $2^{39}$ の $99.963\%$ を埋める構造（`Versor`）に行き着きました。

開発にあたっては **Gemini 4 Carbon** が数理設計と実装を担い、**Opus 5.0/5.5** が毎回 Python の反証・完全列挙スクリプトを書いて仮借ない査読を行うサイクルを 6 ラウンド以上回しています。トーラス不変性による1段目からの $\mathrm{TV}=0$ の論証、144量子ビット安定器表への拡張、古典メモリ上の再測定・基底変換バイパスを正準 RREF で塞ぐ **`Born pinning`**、そして「球面ではなく非可換有限群として定式化すべきだ」という枠組みと `Equipoise` の命名は、すべてその往復から生まれました。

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

## ライセンス

MIT License（詳細は [LICENSE](./LICENSE) を参照してください）。
