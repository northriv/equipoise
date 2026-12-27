# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Quickstart: spin/charge-fluctuation pairing in the single-orbital bilayer Hubbard model
(static RPA + Fermi-surface-projected linearized gap equation, NumPy only).

    PYTHONPATH=src python3 examples/bilayer_hubbard_rpa_pairing_quickstart.py [--nk 64] [--nk-fs 32] [--json out.json]

For each t_perp / t the interaction is rescaled to the same Stoner factor alpha_S, so the leading
pairing channels are compared at equal distance from the magnetic instability. `lambda` ranks
channels inside one calculation; it is not a transition temperature.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tracemalloc

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from equipoise.fluctuation_pairing import layered_stack_wannier, run_fluctuation_pairing  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nk", type=int, default=64, help="k / q mesh for the susceptibility")
    ap.add_argument("--nk-fs", type=int, default=32, help="mesh used to trace the Fermi surface")
    ap.add_argument("--kT", type=float, default=0.06, help="temperature in units of t")
    ap.add_argument("--filling", type=float, default=0.9, help="electrons per site")
    ap.add_argument("--alpha", type=float, default=0.95, help="target spin Stoner factor")
    ap.add_argument("--t-perp", type=float, nargs="*", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5])
    ap.add_argument("--json", type=str, default="", help="write the full summaries to this file")
    args = ap.parse_args()

    tracemalloc.start()
    t_all = time.perf_counter()
    summaries = []
    print(f"bilayer Hubbard, n = {args.filling}/site, kT = {args.kT} t, alpha_S = {args.alpha}, nk = {args.nk}, nk_fs = {args.nk_fs}")
    print(f"{'t_perp':>6} {'U/t':>6} {'q_max(spin)':>16} {'n_FS':>5} {'lambda_1':>9} {'irrep_1':>8} {'lambda_2':>9} {'irrep_2':>8} {'resid':>8} {'time/s':>7}  note")
    for tp in args.t_perp:
        wtb = layered_stack_wannier(t=1.0, t_prime=0.0, n_layers=2, t_perp=tp)
        res = run_fluctuation_pairing(
            wtb,
            kT=args.kT,
            density=2.0 * args.filling,
            hubbard_u=1.0,
            alpha_stoner_target=args.alpha,
            nk=args.nk,
            nk_fs=args.nk_fs,
            energy_unit="t",
        )
        lev = res.classification
        name = lambda e: ("s+-" if e.get("is_s_plus_minus") else e["irrep"]) + (f" x{e['degeneracy']}" if e["degeneracy"] > 1 else "")
        q = res.rpa.spin_mode.q_frac
        note = "; ".join(w.split(":")[0] for w in res.certificate.warnings)
        print(
            f"{tp:6.2f} {res.interaction_scale:6.3f} {'(%.3f, %.3f)' % q:>16} {res.fermi_surface.size:5d} "
            f"{lev[0]['eigenvalues'][0]:9.4f} {name(lev[0]):>8} {lev[1]['eigenvalues'][0]:9.4f} {name(lev[1]):>8} "
            f"{res.certificate.max_eigen_residual:8.1e} {res.elapsed_s:7.2f}  {note}"
        )
        summaries.append({"t_perp": tp, **res.summary()})
    _cur, peak = tracemalloc.get_traced_memory()
    print(f"total {time.perf_counter() - t_all:.2f} s, peak traced memory {peak / 2**20:.1f} MiB")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(summaries, fh, indent=1, allow_nan=False)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
