# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Kitaev Toric Code (Abelian Z_2) & (Non-)Abelian Kitaev Honeycomb Spin Liquid Showcase:
  1. 144-spin Toric Code (`8x9` torus): closed-loop condensate Born pinning across all 4 homology
     sectors, Abelian `e`-`m` braiding (`+1 -> -1`), and boundary-deformed Kitaev-Preskill
     topological entanglement entropy (`S_topo = -1` bit across deformed disks vs `0` for `|+>^144`).
  2. Exact `2^12` Spin-Space vs `12x12` Majorana Cross-Check (`2x3` honeycomb torus).
  3. Static & Zero-Field Floquet Honeycomb Topological Phases (`12x12`, `P = 288` spins), including
     Rudner-Lindner-Berg-Levin 3-torus winding numbers `(W_0, W_pi)` for the anomalous chiral Floquet
     phase (`tau = 0.70`: band Chern `nu_F = 0` yet `W_0 = W_pi = +1` with both `0` and `pi` vortex MZMs).
  4. Microscopic Kato Adiabatic 4-Vortex Braiding (`12x12 -> 16x16` finite-size scaling, adiabatic
     gap protection, lattice path-deformation invariance, and Spin(4) lift to the physical
     Z_2-gauge-parity-projected `SU(2)` topological qubit).
"""

from __future__ import annotations

import math

import numpy as np

from equipoise import KitaevHoneycombModel, KitaevToricCode, spinor_fock_lift_so4


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. Abelian Z_2 Kitaev Toric Code on an 8x9 torus (P = 144 link spins)
    tc = KitaevToricCode(lx=8, ly=9)
    sectors_ok = True
    for sx in (0, 1):
        for sy in (0, 1):
            gs = tc.ground_state_tableau(logical_basis="Z", sector=(sx, sy))
            loop_bits = tc.sample_closed_loop_config(
                gs, perm=rng.permutation(tc.P), c_mask=rng.integers(0, 2, size=tc.P, dtype=np.uint8)
            )
            closed, winding = tc.verify_closed_loop_config(loop_bits)
            sectors_ok = sectors_ok and closed and (winding == (sx, sy))

    gs0 = tc.ground_state_tableau(logical_basis="Z", sector=(0, 0))
    s_kp_m1 = tc.kitaev_preskill_topological_entropy(gs0, margin=1.0)
    s_kp_m2 = tc.kitaev_preskill_topological_entropy(gs0, margin=2.0)
    # Trivial product paramagnet |+>^{x144} control (stabilized by single-site X_q = +1)
    triv_tab = np.zeros((tc.P, 2 * tc.P + 1), dtype=np.uint8)
    triv_tab[np.arange(tc.P), np.arange(tc.P)] = 1
    s_kp_triv = tc.kitaev_preskill_topological_entropy(triv_tab, margin=1.0)

    one_m = tc.apply_m_string(gs0, [tc.h_link(2, 3), tc.h_link(2, 4), tc.h_link(2, 5)])
    z_loop = np.zeros(tc.P, dtype=np.uint8)
    z_loop[tc.plaquette_links(2, 2)] = 1
    zeros = np.zeros(tc.P, dtype=np.uint8)
    braid_0m = tc.pauli_expectation(gs0, zeros, z_loop)
    braid_1m = tc.pauli_expectation(one_m, zeros, z_loop)

    print("1. Kitaev Toric Code (Abelian Z_2 Spin Liquid, 8x9 torus, P=144 link spins)")
    print(f"   Closed-loop Born pinning across all 4 homology sectors : {sectors_ok}")
    print(f"   Abelian e-around-m Wilson loop phase (0 vs 1 vortex)   : {braid_0m:+d} -> {braid_1m:+d}")
    print(
        f"   Kitaev-Preskill S_topo (margin=1.0 vs 2.0 vs |+>^144)  : "
        f"{s_kp_m1} bit, {s_kp_m2} bit vs trivial {s_kp_triv} bit"
    )

    # 2. Exact 2^12 Spin Hilbert Space vs 12x12 Majorana Cross-Check (2x3 honeycomb torus, P=12)
    hc_small = KitaevHoneycombModel(2, 3, jx=1.0, jy=0.85, jz=1.15, kappa=0.23)
    e_spin, e_maj, comm_err = hc_small.exact_spin_flux_free_check()
    print("\n2. Honeycomb 2^12 Spin-Space vs Majorana Gauge Reduction (2x3 torus, P=12)")
    print(f"   max_p ||[H_K + H_kappa, W_p]|| : {comm_err:.2e}")
    print(f"   Ground energy E_spin vs E_maj  : {e_spin:.12f} vs {e_maj:.12f} (|diff| = {abs(e_spin - e_maj):.2e})")

    # 3. Static & Anomalous Chiral Floquet Honeycomb Phases (12x12, P=288)
    hc_a = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=2.5, kappa=0.25)
    hc_b = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    u_vort_a = hc_a.insert_vortex_pair(hc_a.uniform_flux_bonds(), (2, 2), (2, 8))
    u_vort_b = hc_b.insert_vortex_pair(hc_b.uniform_flux_bonds(), (2, 2), (2, 8))
    eps_vort_a = float(np.min(np.abs(hc_a.majorana_spectrum(u_vort_a))))
    spec_vort_b = np.sort(np.abs(hc_b.majorana_spectrum(u_vort_b)))

    hc_floq = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
    u_vf = hc_floq.insert_vortex_pair(hc_floq.uniform_flux_bonds(), (2, 2), (2, 8))
    w0_35, wpi_35 = hc_floq.floquet_winding_numbers(0.35, nk=20, nt_seg=10)
    nu_35 = hc_floq.chern_number(nk=21, floquet_tau=0.35)
    q_35 = np.sort(np.abs(np.angle(np.linalg.eigvals(hc_floq.floquet_majorana_propagator(u_vf, 0.35)))))

    w0_70, wpi_70 = hc_floq.floquet_winding_numbers(0.70, nk=20, nt_seg=10)
    nu_70 = hc_floq.chern_number(nk=21, floquet_tau=0.70)
    q_70 = np.sort(np.abs(np.angle(np.linalg.eigvals(hc_floq.floquet_majorana_propagator(u_vf, 0.70)))))

    print("\n3. Static & Floquet Topological Invariants (Chern nu vs RLBL Winding W_0, W_pi)")
    print(f"   Static Abelian A-phase (Jz=2.5)   : Chern nu = {hc_a.chern_number():+d}, 2-vortex min |E| = {eps_vort_a:.4f}")
    print(
        f"   Static Non-Abelian B+kappa        : Chern nu = {hc_b.chern_number():+d}, "
        f"2-vortex MZM |E_0| = {spec_vort_b[0]:.2e} << bulk {spec_vort_b[2]:.4f}"
    )
    print(
        f"   Floquet Chiral (B=0, tau=0.35)    : (W_0, W_pi) = ({w0_35:+d}, {wpi_35:+d}), Chern nu_F = {nu_35:+d}, "
        f"0-MZM = {q_35[0]:.2e}"
    )
    print(
        f"   Anomalous Floquet (B=0, tau=0.70) : (W_0, W_pi) = ({w0_70:+d}, {wpi_70:+d}), Chern nu_F = {nu_70:+d}, "
        f"0-MZM = {q_70[0]:.2e}, pi-MZM |pi - q| = {abs(math.pi - q_70[-1]):.2e}"
    )

    # 4. Microscopic Kato Adiabatic Braiding: Distance Scaling, Path Deformation & Physical SU(2) Lift
    zm12, o12_12, o23_12, gap12 = hc_b.braid_four_vortices_kato(kappa=0.25, n_interp=6, return_min_gap=True)
    hc16 = KitaevHoneycombModel(16, 16, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    zm16, o12_a, o23_a, gap16 = hc16.braid_four_vortices_kato(
        kappa=0.25, n_interp=6, detour_offset=(3, 3), return_min_gap=True
    )
    _, o12_b, o23_b = hc16.braid_four_vortices_kato(kappa=0.25, n_interp=6, detour_offset=(4, 4))

    err12 = abs(float(np.linalg.norm(o12_12 @ o23_12 - o23_12 @ o12_12)) - math.sqrt(6.0))
    err16 = abs(float(np.linalg.norm(o12_a @ o23_a - o23_a @ o12_a)) - math.sqrt(6.0))
    path_diff = max(float(np.linalg.norm(o12_a - o12_b)), float(np.linalg.norm(o23_a - o23_b)))

    _, u12_phys, _ = spinor_fock_lift_so4(o12_a)
    _, u23_phys, _ = spinor_fock_lift_so4(o23_a)
    proj_comm = 0.5 * abs(complex(np.trace(u12_phys @ u23_phys @ u12_phys.conj().T @ u23_phys.conj().T)))
    artin_fid = 0.5 * abs(complex(np.trace((u12_phys @ u23_phys @ u12_phys).conj().T @ (u23_phys @ u12_phys @ u23_phys))))

    print("\n4. Microscopic Kato 4-Vortex Braiding & Physical Parity-Projected SU(2) Lift")
    print(
        f"   Distance scaling (12x12 -> 16x16) : max |MZM| {float(np.max(np.abs(zm12))):.2e} -> {float(np.max(np.abs(zm16))):.2e}, "
        f"|[O12,O23] - sqrt(6)| {err12:.4f} -> {err16:.4f}"
    )
    print(f"   Minimum instantaneous gap along braid: Delta_min = {gap16:.4f} (12x12: {gap12:.4f})")
    print(f"   Lattice path-deformation ||O - O'||_F: {path_diff:.4f} (detour (3,3) vs (4,4))")
    print(
        f"   Physical SU(2) 1/2|Tr(U12 U23 U12* U23*)|: {proj_comm:.4f} "
        f"(Ising theory 0.5000, Abelian 1.0000), Artin fidelity = {artin_fid:.5f}"
    )


if __name__ == "__main__":
    main()
