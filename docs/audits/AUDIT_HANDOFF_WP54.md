# WP54. 残っていた全モジュールの監査と、WP53 の修正（`603be57`）の確認（作成中）

**この文書は途中のものです。まだ着手しないでください。** 監査を続けていて、番号と合格判定は増えます。「確認中」と書いた群は、結果がまだ出ていません。

対象は main の `e81e980` です。行番号もこのコミットのものです。

| 群 | モジュール | 状態 |
|---|---|---|
| 0 | WP53 の修正（`603be57`）、`units`、`fluctuation_filon` | 確認済み。`V32-1`、`V32-2` |
| A | `lswt`、`thermal_hall`、`bec_qcp` | 再現済み。`V32-3`〜`V32-11` |
| B | `boson`、`stm`、`disorder`、`metts` | 再現済み。`V32-12`〜`V32-16` |
| C | `pulsed_odmr`、`odmr_uncertainty`、`p1_bath`、`nv_stress`、`cef_superposition` | 再現済み。`V32-17`〜`V32-22` |
| D | `defect_candidates`、`defect_screening`、`charge_neutrality`、`charge_environment`、`dfpt`、`elasticity`、`property_tensors` | 再現済み。`V32-23`〜`V32-29` |
| E | `kitaev`、`kitaev3d`、`spin1` | 再現済み。合格判定は作成中 |
| F | `versor`、`clifford`、`statevector`、`frames`、`frame_benchmark`、`lattice_graph_components` | 再現済み。合格判定は作成中 |
| G | `plateaus`、`sectors` | 再現済み。合格判定は作成中 |
| J | `symmetry`、`single_ion` | 再現済み。合格判定は作成中 |
| H | C++ と Python の一致（`*_eigen.hpp`、`kame_concurrency.hpp`、`bindings.cpp`） | 確認中 |
| I | `verification`、`verification_map`、`cli`、`notebook_kernel`、`explorer_nav`、`mcp_server`、`provenance`、`spin_ice` の残留エントロピー、公開ページの埋め込みデータ | 確認中 |

```bash
PYTHONPATH=src:cpp python docs/audits/audit_repro_wp54.py              # 全件
PYTHONPATH=src:cpp python docs/audits/audit_repro_wp54.py V32-1        # 一部だけ
```
