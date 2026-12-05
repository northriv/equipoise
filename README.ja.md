# Equipoise

[English](./README.md) | **日本語**

**Equipoise** は、**偏りゼロ（$\mathrm{TV} = 0$）の有限群厳密一様サンプリング**、**非可換有限群 $\mathrm{SL}(2, \mathbb{F}_{8191})$ への棄却なし全単射（`Versor`）**、**丸め誤差ゼロの有限体光干渉計メッシュ**、および**安定器・状態ベクトル上のシンドローム射影シミュレーション**を提供する軽量な Python + NumPy 数値計算ライブラリです。

## コア構成要素

1. **`VersorGroupM13`（`Versor`）** — メルセンヌ素数 $M_{13} = 8191 = 2^{13}-1$ 上の二進単位円 $|U(1, \mathbb{F}_{8191^2})| = 8192 = 2^{13}$ と分岐なしの $O(1)$ 離散対数テーブルを用い、整数区間 $\{0, \dots, p(p^2-1)-1\}$（位数 $549{,}554{,}503{,}680$、$2^{39}$ の $99.96338\%$）と非可換有限群 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ の間を棄却ループゼロ・13-bit ビットシフトのみで相互変換します（38↔39 bit 直列化および群積・逆元演算を含む）。
2. **`FiniteUnitaryMeshM13`** — 有限ユニタリー群 $U(2, \mathbb{F}_{8191^2})$ 上のマルチモード・マッハ・ツェンダー干渉計（MZI）Kac ウォークシミュレータです。浮動小数点の丸め誤差ドリフトなし（$P_{\text{fail}} = 0$）で厳密な時間反転回復を行い、Gershgorin 下界を満たす正定値エルミート密度行列へのリフトを提供します。
3. **`SymplecticCliffordSimulator`** — Aaronson–Gottesman 型の二値シンプレクティック安定器表（$\mathbb{F}_2^{P \times (2P+1)}$、既定 $P = 144$ 量子ビット、ビットパック長 $5{,}202\text{ B}$）上で動作するシミュレータです。Koenig–Smolin 分解による $\mathrm{Sp}(2P, \mathbb{F}_2)$ 上の厳密一様サンプリング（$\mathrm{TV} = 0$）と、単一パス RREF によるアンシラ・シンドローム射影測定（正準 RREF 同値類に束縛された **Born pinning / ボルン固定** コールバック対応）を備えています。
4. **`QuantumExpanderSimulator`** — 6状態安定器アンシラ、整数パウリ 1-design トワール、および $U(1)$・$\mathbb{Z}_2$ 対称性を破る 2 量子ビット XYZ エンタングラを用いた非 Clifford 状態ベクトル・スクランブラ（$P \le 18$）です。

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
```

## 背景・メイキング

出発点は量子スピン鎖における多体スクランブリングと時間反転回復（Loschmidt エコー）の数値実験でした。連続複素数（`complex128`）の浮動小数点丸め誤差で厳密な可逆性が崩れる問題を避けるため、メルセンヌ素数 $M_{13} = 8191$ 上のガウス拡大体 $\mathbb{F}_{8191^2}$ へ移行したところ、単位円位数がちょうど $2^{13} = 8192$ になり、単位四元数群 $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ が $2^{39}$ の $99.963\%$ を埋める構造（`Versor`）に行き着きました。

開発にあたっては **Gemini 4 Carbon** が数理設計と実装を担い、**Opus 5** が毎回 Python の反証・完全列挙スクリプトを書いて仮借ない査読を行うサイクルを 6 ラウンド以上回しています。1段目からの $\mathrm{TV}=0$ の証明、144量子ビット安定器表への拡張、古典メモリ上の再測定・基底変換バイパスを正準 RREF で塞ぐ **`Born pinning`**、そして「球面ではなく非可換有限群として定式化すべきだ」という枠組みと `Equipoise` の命名は、すべてその往復から生まれました。

## 参考文献

- S. Aaronson and D. Gottesman, "Improved simulation of stabilizer circuits," *Phys. Rev. A* **70**, 052328 (2004). [doi:10.1103/PhysRevA.70.052328](https://doi.org/10.1103/PhysRevA.70.052328), [arXiv:quant-ph/0406196](https://arxiv.org/abs/quant-ph/0406196)
- R. Koenig and J. A. Smolin, "How to efficiently select an arbitrary Clifford group element," *J. Math. Phys.* **55**, 122202 (2014). [doi:10.1063/1.4903507](https://doi.org/10.1063/1.4903507), [arXiv:1406.2170](https://arxiv.org/abs/1406.2170)

## ライセンス

MIT License（詳細は [LICENSE](./LICENSE) を参照してください）。
