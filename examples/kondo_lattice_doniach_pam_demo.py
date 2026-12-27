#!/usr/bin/env python3
# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Flagship Milestone 4 Benchmark & Interactive Explorer Generator:
  1. Half-filled 1D Kondo-Heisenberg Lattice (L = 6, P = 18): Doniach crossover (J_K vs J_H),
     spin gap Delta_s, Kondo-insulator charge gap Delta_c, and f-spin structure factor S_ff(q).
  2. Doped 1D Kondo Lattice (L = 6, N_c = 4): Tsunetsugu-Sigrist-Ueda kinetic ferromagnetism
     (<S_tot^2> = 0 -> 2.0, S_tot = (L - N_c)/2 = 1) vs AFM J_H suppression & <S_{tot,R}^2>.
  3. 1D Periodic Anderson Model (L = 4 & L = 5): orbital-resolved continued-fraction spectral
     functions A_c(omega), A_f(omega) (Kondo hybridization coherence gap + Hubbard bands) and
     quantitative Schrieffer-Wolff convergence (U_f = 6..48 at fixed J_K^SW = 8 V_hyb^2 / U_f)
     to KondoLatticeChain.
  4. Bond-selective (12, 4, 4) Z_2^F Hybrid Fermion-Spin CAMPS vs standard 2-site DMRG (MPS)
     on L = 6 (exact ED cross-check) and L = 10 (P = 30 qubits in 8^10 > 10^9 space).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "cpp") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "cpp"))

from equipoise.kondo import (  # noqa: E402
    HAS_CPP,
    KondoLatticeChain,
    PeriodicAndersonChain,
    render_kondo_doniach_pam_html,
    run_kondo_lattice_camps,
)


def run_benchmarks() -> dict:
    t0 = time.perf_counter()
    print(f"=== Equipoise Milestone 4: 1D Kondo Lattice & Periodic Anderson Benchmark (C++20={HAS_CPP}) ===\n")

    # 1. Half-filled Doniach crossover on L = 6 open chain (N_c = 6, 2*Sz = 0, fixed J_H = 0.50)
    print("[1] Half-Filled Doniach Competition (L = 6, N_c = 6, J_H = 0.50, t = 1.0):")
    doniach_scan = []
    for jk in (0.25, 0.75, 1.25, 1.75, 2.50, 3.50):
        m = KondoLatticeChain(n_sites=6, bc="open", t=1.0, J_K=jk, J_H=0.50, n_elec=6, two_sz=0)
        r = m.exact_sector_ed(compute_gap=True, compute_charge_gap=True)
        r["x_val"] = jk
        doniach_scan.append(r)
        print(
            f"  J_K={jk:4.2f} | E0/L={r['energy_per_cell']:+.6f} | <s_c.S_f>={r['mean_local_kondo_singlet']:+.4f} "
            f"| <S_f.S_f>={r['mean_nn_f_spin_corr']:+.4f} | S_ff(pi)={r['s_ff_qpi']:.4f} "
            f"| Delta_s={r['spin_gap']:.4f} | Delta_c={r['charge_gap']:.4f} | {r['phase_diagnosis']}"
        )

    # 2. Doped Kondo lattice (L = 6, N_c = 4 => S_max = 1, <S_tot^2>_FM = 2.0): J_H = 0 vs J_H = 0.40
    print("\n[2] Doped Kondo Lattice: Tsunetsugu-Sigrist-Ueda Kinetic Ferromagnetism (L = 6, N_c = 4):")
    doped_scan = []
    doped_jh_scan = []
    for jk in (0.50, 1.50, 2.50, 3.20, 4.00, 5.50):
        m0 = KondoLatticeChain(n_sites=6, bc="open", t=1.0, J_K=jk, J_H=0.0, n_elec=4, two_sz=0)
        r0 = m0.exact_sector_ed(compute_gap=True, compute_charge_gap=False)
        doped_scan.append(r0)

        m_jh = KondoLatticeChain(n_sites=6, bc="open", t=1.0, J_K=jk, J_H=0.40, n_elec=4, two_sz=0)
        r_jh = m_jh.exact_sector_ed(compute_gap=False, compute_charge_gap=False)
        doped_jh_scan.append(r_jh)
        print(
            f"  J_K={jk:4.2f} | J_H=0.0: <S_tot^2>={r0['total_spin_s2']:.4f} (S={r0['effective_total_spin_S']:.2f}), "
            f"S_ff(0)={r0['s_ff_q0']:.4f}, S_ff(pi)={r0['s_ff_qpi']:.4f} [{r0['phase_diagnosis']}] "
            f"| J_H=0.40: <S_tot^2>={r_jh['total_spin_s2']:.4f}"
        )

    # 3. Periodic Anderson Model A_c(omega), A_f(omega) hybridization gap (L = 4, U_f = 6.0) + L = 5 spot check
    print("\n[3] 1D Periodic Anderson Model Spectral Hybridization Gap (L = 4, U_f = 6.0, eps_f = -3.0, eta = 0.12):")
    pam_spectral = []
    for v_hyb in (0.00, 0.45, 0.80, 1.15):
        pm = PeriodicAndersonChain(n_sites=4, bc="open", t=1.0, V_hyb=v_hyb, U=6.0)
        rp = pm.exact_sector_ed(
            compute_gap=True,
            compute_spectral=True,
            omega_min=-6.0,
            omega_max=6.0,
            n_omega=241,
            eta=0.12,
        )
        rp["label"] = f"V_hyb = {v_hyb:.2f}"
        pam_spectral.append(rp)
        print(
            f"  V_hyb={v_hyb:4.2f} (J_K^SW={rp['schrieffer_wolff_J_K']:5.3f}) | E0/L={rp['energy_per_cell']:+.6f} "
            f"| <S_f^2>={rp['mean_f_local_moment_s2']:.4f} | <s_c.S_f>={rp['mean_local_kondo_singlet']:+.4f} "
            f"| Delta_s={rp['spin_gap']:.4f} | Delta_qp^c={rp['quasiparticle_pole_gap_c']:.4f} "
            f"| A_c(0)={rp['spectral_A_c_zero']:.4f}, A_f(0)={rp['spectral_A_f_zero']:.4f} "
            f"| sum_rules=({rp['spectral_sum_rule_c']:.5f}, {rp['spectral_sum_rule_f']:.5f})"
        )

    pm5 = PeriodicAndersonChain(n_sites=5, bc="open", t=1.0, V_hyb=0.80, U=6.0)
    rp5 = pm5.exact_sector_ed(compute_gap=True, compute_spectral=False)
    print(
        f"  [L=5 PAM spot check, dim={rp5['sector_dimension']:,d}] E0/L={rp5['energy_per_cell']:+.6f}, "
        f"<S_f^2>={rp5['mean_f_local_moment_s2']:.4f}, <s_c.S_f>={rp5['mean_local_kondo_singlet']:+.4f}, "
        f"Delta_s={rp5['spin_gap']:.4f} ({rp5['elapsed_s']:.3f} s)"
    )

    # 4. Schrieffer-Wolff PAM -> KLM convergence on L = 4 at fixed J_K^SW = 8 * V_hyb^2 / U_f = 1.60
    jk_sw_target = 1.60
    klm_sw_ref = KondoLatticeChain(n_sites=4, bc="open", t=1.0, J_K=jk_sw_target, n_elec=4, two_sz=0).exact_sector_ed(
        compute_gap=True, compute_charge_gap=False
    )
    print(f"\n[4] Schrieffer-Wolff Convergence (L = 4, fixed J_K^SW = {jk_sw_target:.2f}; KLM ref <s_c.S_f>={klm_sw_ref['mean_local_kondo_singlet']:+.5f}, Delta_s={klm_sw_ref['spin_gap']:.5f}):")
    sw_convergence = []
    for u_f in (6.0, 12.0, 24.0, 48.0):
        vh = math.sqrt(jk_sw_target * u_f / 8.0)
        rp_sw = PeriodicAndersonChain(n_sites=4, bc="open", t=1.0, V_hyb=vh, U=u_f).exact_sector_ed(
            compute_gap=True, compute_spectral=False
        )
        rec = {
            "U_f": u_f,
            "V_hyb": vh,
            "J_K_SW": jk_sw_target,
            "pam_sf2": rp_sw["mean_f_local_moment_s2"],
            "pam_double_occ_f": rp_sw["mean_f_double_occupancy"],
            "pam_kondo_singlet": rp_sw["mean_local_kondo_singlet"],
            "klm_kondo_singlet": klm_sw_ref["mean_local_kondo_singlet"],
            "pam_nn_ff": rp_sw["mean_nn_f_spin_corr"],
            "klm_nn_ff": klm_sw_ref["mean_nn_f_spin_corr"],
            "pam_spin_gap": rp_sw["spin_gap"],
            "klm_spin_gap": klm_sw_ref["spin_gap"],
        }
        sw_convergence.append(rec)
        print(
            f"  U_f={u_f:4.1f}, V_hyb={vh:.4f} | d_f={rec['pam_double_occ_f']:.5f}, <S_f^2>={rec['pam_sf2']:.5f} "
            f"| <s_c.S_f>={rec['pam_kondo_singlet']:+.5f} (err={abs(rec['pam_kondo_singlet']-rec['klm_kondo_singlet']):.5f}) "
            f"| Delta_s={rec['pam_spin_gap']:.5f}"
        )

    # 5. Bond-selective (12, 4, 4) Z_2^F Hybrid CAMPS vs 2-site DMRG (MPS) on L = 6 (P = 18) & L = 10 (P = 30)
    print("\n[5] Bond-Selective (12, 4, 4) Z_2^F Hybrid CAMPS vs 2-Site DMRG (MPS):")
    kl6 = KondoLatticeChain(n_sites=6, bc="open", t=1.0, J_K=2.8, J_H=0.15, n_elec=6, two_sz=0)
    ed6 = kl6.exact_sector_ed(compute_gap=True, compute_charge_gap=False)
    camps6 = run_kondo_lattice_camps(kl6, method="camps", chi_max=24, n_sweeps=8, seed=42)
    mps6 = run_kondo_lattice_camps(kl6, method="mps", chi_max=24, n_sweeps=8, seed=42)
    print(
        f"  L=6 (P=18) ED E0={ed6['energy']:.6f} | CAMPS E0={camps6['energy']:.6f} (|dE|={abs(camps6['energy']-ed6['energy']):.2e}, "
        f"max_S_EE={camps6['mps_max_entropy']:.4f}, FF/FS/SF={camps6['mean_intra_cell_ff_entropy']:.4f}/{camps6['mean_intra_cell_fs_entropy']:.4f}/{camps6['mean_inter_cell_sf_entropy']:.4f}, "
        f"<(-1)^Nc>={camps6['fermion_parity_expectation']:+.6f}) | MPS E0={mps6['energy']:.6f} (|dE|={abs(mps6['energy']-ed6['energy']):.2e}, "
        f"max_S_EE={mps6['mps_max_entropy']:.4f}, FF/FS/SF={mps6['mean_intra_cell_ff_entropy']:.4f}/{mps6['mean_intra_cell_fs_entropy']:.4f}/{mps6['mean_inter_cell_sf_entropy']:.4f})"
    )

    kl10 = KondoLatticeChain(n_sites=10, bc="open", t=1.0, J_K=2.8, J_H=0.15, n_elec=10, two_sz=0)
    camps10 = run_kondo_lattice_camps(kl10, method="camps", chi_max=24, n_sweeps=7, compute_variance=False, seed=42)
    mps10 = run_kondo_lattice_camps(kl10, method="mps", chi_max=24, n_sweeps=7, compute_variance=False, seed=42)
    print(
        f"  L=10 (P=30, 8^10={8**10:,d}) CAMPS E0/L={camps10['energy_per_cell']:.6f} (max_S_EE={camps10['mps_max_entropy']:.4f}, "
        f"<s_c.S_f>={camps10['mean_local_kondo_singlet']:+.5f}) vs MPS E0/L={mps10['energy_per_cell']:.6f} (max_S_EE={mps10['mps_max_entropy']:.4f})"
    )

    print(f"\nTotal benchmark elapsed: {time.perf_counter() - t0:.2f} s")
    return {
        "doniach_x_label": "J_K / t (at J_H = 0.50)",
        "doniach_scan": doniach_scan,
        "doped_scan": doped_scan,
        "doped_jh_scan": doped_jh_scan,
        "pam_spectral": pam_spectral,
        "pam_l5_spot_check": rp5,
        "sw_convergence": sw_convergence,
        "camps_benchmark": {"ed": ed6, "camps": camps6, "mps": mps6, "camps_l10": camps10, "mps_l10": mps10},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Equipoise 1D Kondo Lattice & Periodic Anderson benchmarks.")
    parser.add_argument(
        "--html-out",
        type=str,
        default=str(REPO_ROOT / "docs" / "kondo_doniach_pam_explorer.html"),
        help="Output path for standalone interactive HTML explorer",
    )
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    payload = run_benchmarks()
    payload = dict(payload)
    payload["software_provenance"] = __import__("equipoise").software_provenance()
    html = render_kondo_doniach_pam_html(payload)
    out_path = Path(args.html_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved interactive HTML explorer -> {out_path} ({len(html):,d} bytes)")

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"Saved JSON summary -> {jp}")


if __name__ == "__main__":
    main()
