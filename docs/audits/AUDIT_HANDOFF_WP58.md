# WP58. WP57 の修正（`344edc7`）の確認

`344edc7`（WP57 の修正）と `fe08718`（検証マップの作り直し）を、合格判定とは別の条件と、独立な計算で確かめた結果です。行番号は `fe08718` のものです。守ることと全体の約束は [`AUDIT_HANDOFF.md`](AUDIT_HANDOFF.md) と [`docs/verification_policy.md`](../verification_policy.md) を見てください。

## 結果

- **WP57 の 9 項目は、すべて直っています。** 追加された警告とラマン散乱の対応も、正しく動きます。
- **`metadata["local_fields"]`（サイトごとの磁場）を正しく扱わない計算が、まだ 4 か所あります（`V36-1`〜`V36-4`）。** そのうち 3 か所（`V36-1`、`V36-3`、`V36-4`）は、`local_fields` を使わなくても、空孔があるだけで起きます。
- 残りの 3 件は、RIXS の近似が落としている項（`V36-5`）、まだ警告の出ない引数（`V36-6`）、磁場の中のフェルミオン模型（`V36-7`）です。どれも `344edc7` より前からあります。
- 監査側は計算コードを変えていません。全項目を通す試作を `candidate_fixes_wp58.patch` に置きました。C++ の変更はありません。

| 番号 | 重要度 | 内容 | 例（今の値 → 正しい値） |
|---|---|---|---|
| `V36-1` | 2 | 一様な XX 鎖の厳密解を、磁場や空孔のある鎖の「厳密な参照値」に使う。正しい計算が誤りに見える | 6 サイト、8 K: −0.136 → −0.291 meV |
| `V36-2` | 1 | T = 0 の `tdvp2` のダイナミクスが、サイト 0 だけで環の全体を代表させる | 8 サイトの環の S(q=π): 1.080 → 1.315 |
| `V36-3` | 1 | `barthel_tfd` の 1/T₁ が、サイト 0 だけの値になる | 5 サイトの環、8 K: 86.5 → 2534 s⁻¹ |
| `V36-4` | 1 | 対称性を使う計算の 1/T₁ が、サイト 0 だけの値になる | 6 サイトの環: 16〜61 % ずれる → 一致 |
| `V36-5` | 2 | RIXS の `ucl_camps_chebyshev` が、q と −q で違う部分を落とす。警告は出ない | q = 0.9 と −0.9 の強度: 0.526 と 0.526 → 0.436 と 0.620 |
| `V36-6` | 3 | フェルミオン、ボソン、トーリックコードの模型で、使わない引数に警告が出ない | `J` を `hubbard_1d` に渡す: 警告なし → 警告 |
| `V36-7` | 2 | 磁場の中のフェルミオン模型が、Sᶻ = 0 の中の最低値を、注意書きなしで基底状態として返す | ハバード 4 サイト、hz = 5: −1.95 → −10.0 |

## 合格判定の使い方

合格判定は `audit_repro_wp58.py` です。環境変数 `AUDIT_SEED`（既定は 36）で無作為な条件が変わります。

```bash
PYTHONPATH=src:cpp python docs/audits/audit_repro_wp58.py              # 全件。2 分ほど（V36-3 が 1 分）
PYTHONPATH=src:cpp python docs/audits/audit_repro_wp58.py V36-1        # 一部だけ
```

- `fe08718` では、7 件とも FAIL です（C++ つきで種 36、5、77、純 Python で種 36）。
- 直したら、少なくとも 3 つの種で、C++ 拡張のある環境とない環境の両方で通してください。
- 値を合わせるために、コードや合格判定を調整しないでください。

## 直すもの

### `V36-2`、`V36-3`、`V36-4` サイト 0 だけで全体を代表させる計算（重要度 1。最初に）

並進対称な環では、どのサイトから始めても同じ答えになるので、1 サイトだけを計算すれば足ります。サイトごとの磁場や空孔があると、これは成り立ちません。WP57 で `thermo_dynamics.py` の共通の判定（`_is_translation_invariant_cluster`）は直りましたが、次の 3 か所は自分で判定しています。

| 計算 | 起きる条件 | 直す場所 |
|---|---|---|
| `run_zero_t_mps_dynamical_structure_factor(method="tdvp2")` | 周期境界、`local_fields` | `mps_dynamics.py:1653`（`unverified_equiv` に `local_fields` がない） |
| `run_finite_t_spin_dynamics(method="barthel_tfd")` の 1/T₁ | 周期境界で、`local_fields` **または空孔** | `thermo_dynamics.py:2847`（`srcs` は全サイトなのに、1/T₁ だけ `auto_srcs` を使う） |
| `SymmetryReducedSolver.solve_dynamical_correlations` の 1/T₁ | 同上 | `symmetry.py:3949`（いつも `auto_srcs`） |

- `source_sites="auto"`（既定）のときだけ起きます。`"all"` を渡せば正しい値になります。ただし、対称性を使う計算にはこの引数がありません。
- `barthel_tfd` は、結果の `source_sites` に全サイトを書きます。1/T₁ だけが違うサイトの値なので、出力からは気づけません。
- 空孔だけの例（6 サイトの環、サイト 2 が空孔、8 K）: `barthel_tfd` は 4615 s⁻¹、正しくは 6146 s⁻¹ です。対称性を使う計算も、広げ幅などの条件によって 14〜21 % ずれます。
- S(q, ω) と熱力学量は、どちらも正しい値です。`compare_dynamical_solvers` と、対称性の計算の自己検査（`all_exact_within_rounding=False`）は、このずれを検出します。
- 厳密なレーマン和と TPQ の 1/T₁ は、正しい値です。

**直し方。** 試作では、`mps_dynamics.py` は条件に `local_fields` を足し、`thermo_dynamics.py` は `srcs` をそのまま使い、`symmetry.py` は共通の判定で並進対称でなければ全サイトにしました。次に同じ誤りを出さないために、「何サイトを計算するか」の判定は、共通の関数 1 つにまとめることを勧めます。

WP57 の文書で「T = 0 のダイナミクスは磁場を正しく入れるか、断る」と書いたのは、監査側の誤りでした。`tdvp2` は確かめていませんでした。注記を付けました。

### `V36-1` 一様な XX 鎖の厳密解（重要度 2）

開いた XX 鎖は、自由フェルミオンの厳密解を参照値に使います。この解は、一様な鎖と一様な縦磁場だけのものです。

- `cross_check.py:452`（`_is_pure_open_xx_chain`）は、`local_fields` を見ていません。`compare_finite_t_solvers` は `free_xx_exact` を候補に入れ、0.155 meV の食い違い（許容幅 0.015 meV）を報告します。ほかの解法は正しい値です。
- `purification.py:3384`（`benchmark_purification_gauges`）は、`local_fields`、**空孔**、**`h111`** を見ていません。正しい純粋化の計算に、0.155 meV（`local_fields`）、0.035 meV（空孔 1 個）、0.042 meV（`h111=0.5`）の「誤差」が付きます。
- `B_cubic`、`hx`、`hz`、周期境界、`J_prime`、K 単位の入力では正しく動きます。

**直し方。** どれかがあれば厳密解を使わず、厳密対角化を参照値にしてください（試作はそうしています）。

### `V36-7` 磁場の中のフェルミオン模型（重要度 2）

電子数と Sᶻ を決めて計算する模型では、`two_sz` を渡さないと Sᶻ = 0（電子数が奇数なら 1/2）だけを解きます。`hz` を入れても同じです。証明書は `eigenstate_quality="exact"` で、注意書きはありません。

| 模型（4 サイト、hz = 5、ほかは既定値） | 既定で返る値 | `two_sz=4` の値 |
|---|---|---|
| `hubbard_1d`（U = 4） | −1.953 | −10.000 |
| `anderson_impurity_1d` | −5.097 | −12.000 |
| `kondo_lattice_1d` | −7.074 | −14.932 |
| `periodic_anderson_1d` | −12.857 | −22.801 |
| `hubbard_2d`、`multilayer_hubbard_2d`（2×2） | −2.103 | −10.000 |

- スピン 1 の鎖も Sᶻ = 0 だけを解きますが、ほかの Sᶻ のほうが低いことを調べて、`ground_state_warning` で知らせます。スピン 1/2 の鎖は、正しい基底状態を返します。
- `tj_lattice` も同じ動きです（3 電子で、Sᶻ = 1/2 だけを解く）。
- `hubbard_1d` では、表示されるハミルトニアンの式に `hz` の項がありません（`anderson_impurity_1d` にはあります）。

**直し方。** 試作は、`hz` があり、`two_sz` などを渡していないときに、`ground_state_warning` を観測量と証明書に入れます。スピン 1 と同じように、ほかの Sᶻ を実際に調べるほうが親切です。

### `V36-5` RIXS の `ucl_camps_chebyshev`（重要度 2）

スピンを保存する成分の演算子は、A = C − iS（C は cos、S は sin の和）です。強度には、C と S それぞれの項のほかに、交差項 2 Im⟨C|δ(ω−H+E₀)|S⟩ があります。コードはこれを足していません（`rixs_raman.py:2716`）。

- 交差項は q の符号で反転します。空間反転か時間反転のどちらかがあれば 0 です。両方が破れると残ります。
- `local_fields` がなくても起きます。一様な磁場 (0.6, 0.3, 0.4) と `Dm` = (0, 0, 0.5) の開いた鎖では、q = ±0.9 の強度が 0.207 と 0.254 のところ、どちらも 0.229 になります。
- `ucl_ed` と `kramers_heisenberg` は正しい値です。
- **2633 行目のコメントは誤りです。** 「必要なら C ± S の組み合わせで計算できる」とありますが、実数の組み合わせで得られるのは Re⟨C|δ|S⟩ です。必要な Im は、複素数の組み合わせ C ± iS でないと出ません。

**直し方。** 試作は、計算を変えず、警告を出します（値は q と −q の平均で、その意味では正しい）。正しく計算するには、非エルミートな演算子 A を基底状態にかけてから、チェビシェフ展開をしてください。

### `V36-6` 警告の出ない引数（重要度 3）

`344edc7` で加わった警告は、すべて正しく出ます。使われる引数に誤って出る例もありません（`replace`、`deepcopy`、`pickle`、辞書への往復も含む）。**（訂正: 1 件ありました。`tj_lattice` の `J_prime` は使われるのに、警告が出ます。WP59 の `V37-1` を見てください。）**次の組み合わせは、エネルギーが変わらないのに警告が出ません（`lab.py:916`）。

| 模型 | 使わない引数 |
|---|---|
| `tv_chain_1d` | `J`、`J_dimer`、`U`、`eps_f`、`V_hyb` |
| `hubbard_1d` | `J`、`J_dimer`、`eps_f`、`V_hyb` |
| `bose_hubbard_1d` | `J`、`J_dimer`、`eps_f`、`V_hyb`、`hx`、`hz`、`h111`、`B_cubic` |
| `anderson_impurity_1d` | `J`、`J_dimer`、`V` |
| `toric_code_2d` | `J`、`J_dimer`、`Dm` |

`tv_chain_1d` と `hubbard_1d` の `mu` も、エネルギーを変えません。粒子数を決めて計算するので定数にしかならず、誤りではありません。説明に書いておくと親切です。

## 正しいと確かめたもの

どれも `local_fields` つきで、自作の行列や厳密な式と比べました。

- **合格判定**: WP57 の 9 項目は、C++ つきで種 35、5、77、純 Python で種 35 が全部通ります（純 Python の `V35-5` と `V35-6` は SKIP）。
- **CI**: `fe08718` の Linux の C++ つきのテストは成功しました。`77b9234` で失敗していた 3 件（`V35-1`）も通っています。純 Python の 3.11 と 3.13 は、この文書を書いた時点で実行中です。
- **基底状態**: `dmrg`、`mps`、`camps`、`auto`、`compare_solvers`、`run_framed_experiment`、`benchmark_frames`、`scan_field_magnetization`、`scan_parameter`（`J` と `hz` の掃引）。`free_majorana`、`clifford`、`stabilizer`、`qmc` は断ります。
- **有限温度**: METTS と純粋化の比較（METTS は 2 標準誤差ほどの差）、対称性を使う熱力学（10⁻¹⁴）、有限温度の S(q, ω)、TPQ の 1/T₁（60 サンプルで 1 % ほどの差）。
- **ラマン**: `exact_lanczos_ed` と `exact_lehmann` は、自作のローレンツ型のスペクトルと同じ値です。`camps_chebyshev` は、無作為な 8 例のすべてで基底状態を見つけました。円偏光の組み合わせは断ります。
- **RIXS**: クラマース・ハイゼンベルクの式は、C++ と Python で同じ値です。`ucl_ed` との差は、1/Γ に比例して小さくなります。
- **SSE の符号の監査**: z 方向のサイトごとの磁場は受けつけ、横成分は断ります。
- **磁化プラトー**: 飽和磁場とサイトごとの磁化に、磁場が入ります（飽和磁場の値は WP57 で確かめました。サイトごとの磁化は、変わることだけを見ました）。

## 見ていないもの

- `abinitio.py` で、サイトごとに違う g 因子から `local_fields` を作る部分。コードを読んだだけで、値は比べていません。
- 8 サイトを超えるクラスターでの `V36-2`〜`V36-4`。

## 試作（`candidate_fixes_wp58.patch`）

`fe08718` に当てます。

```bash
git apply docs/audits/candidate_fixes_wp58.patch
```

- 変えるファイルは、`src/equipoise/` の `cross_check.py`、`purification.py`、`mps_dynamics.py`、`thermo_dynamics.py`、`symmetry.py`、`rixs_raman.py`、`lab.py` です。`tests/test_wp58_audit_regressions.py` を足します。
- 足したテスト 7 件は、`fe08718` ではすべて失敗し、試作ではすべて通ります。
- 合格判定は、C++ つきと純 Python の両方で、種 36、5、77 の 7 件とも PASS です。
- C++ つきで、`tests/` の全 121 ファイル（足した 1 ファイルを含む）を試作で回し、すべて合格しました。`test_tj_model` の 1 件（`test_bilayer_spm_pairing_…`）は、メモリを 10.7 GB 使うので、単独で回しています。
