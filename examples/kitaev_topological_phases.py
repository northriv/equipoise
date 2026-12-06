# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Kitaev Toric Code (Abelian Z_2) & (Non-)Abelian Kitaev Honeycomb Spin Liquid Showcase:
  1. 144-spin Toric Code (`8x9` torus): closed-loop condensate Born pinning across all 4 topological
     homology sectors, Abelian `e`-`m` semionic mutual braiding (`-1`), and exact Kitaev-Preskill
     topological entanglement entropy `S_topo = -1` bit (`-ln 2`, quantum dimension `D = 2`).
  2. Exact `2^12` Spin-Space vs `12x12` Majorana Cross-Check (`2x3` honeycomb torus).
  3. Abelian `A`-phase (`nu = 0`) vs Non-Abelian Ising phase (`nu = +-1`): static `H_K + H_kappa`
     and pure zero-field (`B = 0`, `kappa = 0`) chiral 3-step 2-spin Floquet exchange (`U_z U_y U_x`),
     plus pi-flux vison Majorana zero modes.
  4. Microscopic real-space Kato adiabatic braiding of 4 pi-flux Ising vortices on a `16x16`
     honeycomb torus (`P = 512` spins): `SO(4)` holonomies `O_12, O_23` demonstrating Ivanov
     non-Abelian non-commutativity `||[O_12, O_23]||_F ~= sqrt(6)` and Artin braid group relation.
"""

from __future__ import annotations

import math

import numpy as np

from equipoise import KitaevHoneycombModel, KitaevToricCode


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. Abelian Z_2 Kitaev Toric Code on an 8x9 torus (P = 144 link spins)
    tc = KitaevToricCode(lx=8, ly=9)
    sectors_ok = True
    for sx in (0, 1):
        for sy in (0, 1):
            gs = tc.ground_state_tableau(logical_basis="Z", sector=(sx, sy))
            perm = rng.permutation(tc.P)
            c_mask = rng.integers(0, 2, size=tc.P, dtype=np.uint8)
            loop_bits = tc.sample_closed_loop_config(gs, perm=perm, c_mask=c_mask)
            closed, winding = tc.verify_closed_loop_config(loop_bits)
            sectors_ok = sectors_ok and closed and (winding == (sx, sy))

    gs0 = tc.ground_state_tableau(logical_basis="Z", sector=(0, 0))
    s_topo = tc.kitaev_preskill_topological_entropy(gs0)

    # Create an m-vortex pair on plaquettes (2, 2) and (2, 5) by applying X along vertical links v(3, 2), v(3, 3), v(3, 4)?
    # Better: crossing horizontal links h(2, 3), h(2, 4), h(2, 5) flips plaquettes (2, 2) and (2, 5)!
    one_m = tc.apply_m_string(gs0, [tc.h_link(2, 3), tc.h_link(2, 4), tc.h_link(2, 5)])
    # Closed direct Z-loop around plaquette (2, 2)
    z_loop = np.zeros(tc.P, dtype=np.uint8)
    z_loop[tc.plaquette_links(2, 2)] = 1
    zeros = np.zeros(tc.P, dtype=np.uint8)
    braid_0m = tc.pauli_expectation(gs0, zeros, z_loop)
    braid_1m = tc.pauli_expectation(one_m, zeros, z_loop)

    print("1. Kitaev Toric Code (Abelian Z_2 Spin Liquid, 8x9 torus, P=144 link spins)")
    print(f"   Closed-loop Born pinning across all 4 homology sectors : {sectors_ok}")
    print(f"   Abelian e-around-m Wilson loop phase (0 vs 1 vortex)   : {braid_0m:+d} -> {braid_1m:+d}")
    print(f"   Kitaev-Preskill topological entanglement entropy S_topo: {s_topo} bit (-ln 2, D = 2)")

    # 2. Exact 2^12 Spin Hilbert Space vs 12x12 Majorana Cross-Check (2x3 honeycomb torus, P=12)
    hc_small = KitaevHoneycombModel(2, 3, jx=1.0, jy=0.85, jz=1.15, kappa=0.23)
    e_spin, e_maj, comm_err = hc_small.exact_spin_flux_free_check()
    print("\n2. Honeycomb 2^12 Spin-Space vs Majorana Gauge Reduction (2x3 torus, P=12)")
    print(f"   max_p ||[H_K + H_kappa, W_p]|| : {comm_err:.2e}")
    print(f"   Ground energy E_spin vs E_maj  : {e_spin:.12f} vs {e_maj:.12f} (|diff| = {abs(e_spin - e_maj):.2e})")

    # 3. Abelian A-phase (nu=0) vs Non-Abelian Ising Phase (nu=+-1) & Zero-Field Chiral Floquet (12x12, P=288)
    hc_abelian = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=2.5, kappa=0.25)
    hc_nonabel = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    nu_a = hc_abelian.chern_number()
    nu_b_pos = hc_nonabel.chern_number()
    nu_b_neg = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=-0.25).chern_number()

    u_vort_a = hc_abelian.insert_vortex_pair(hc_abelian.uniform_flux_bonds(), (2, 2), (2, 8))
    u_vort_b = hc_nonabel.insert_vortex_pair(hc_nonabel.uniform_flux_bonds(), (2, 2), (2, 8))
    eps_vort_a = float(np.min(np.abs(hc_abelian.majorana_spectrum(u_vort_a))))
    spec_vort_b = np.sort(np.abs(hc_nonabel.majorana_spectrum(u_vort_b)))

    # Pure zero-field (B=0, kappa=0) 2-spin Floquet Honeycomb driving on 12x12
    hc_floq = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
    tau = 0.35
    nu_floq_xyz = hc_floq.chern_number(floquet_tau=tau, floquet_order="xyz")
    nu_floq_zyx = hc_floq.chern_number(floquet_tau=tau, floquet_order="zyx")
    u_unif = hc_floq.uniform_flux_bonds()
    gap_pal = float(np.min(np.abs(np.angle(np.linalg.eigvals(hc_floq.floquet_majorana_propagator(u_unif, tau, palindromic=True))))))
    gap_chi = float(np.min(np.abs(np.angle(np.linalg.eigvals(hc_floq.floquet_majorana_propagator(u_unif, tau, palindromic=False))))))
    u_vort_f = hc_floq.insert_vortex_pair(u_unif, (2, 2), (2, 8))
    floq_vort_q = np.sort(np.abs(np.angle(np.linalg.eigvals(hc_floq.floquet_majorana_propagator(u_vort_f, tau, palindromic=False)))))

    print("\n3. Honeycomb Topological Phases & Zero-Field Chiral Floquet Exchange (12x12, P=288)")
    print(f"   Static Abelian A-phase (Jz=2.5)   : Chern nu = {nu_a:+d}, 2-vortex min |E| = {eps_vort_a:.4f} (gapped, no MZM)")
    print(
        f"   Static Non-Abelian B+-kappa       : Chern nu = {nu_b_pos:+d} / {nu_b_neg:+d}, "
        f"2-vortex MZM |E_0| = {spec_vort_b[0]:.2e} << bulk {spec_vort_b[2]:.4f}"
    )
    print(
        f"   Floquet 2-spin (B=0, kappa=0)     : palindromic bulk gap = {gap_pal:.2e} vs chiral xyz gap = {gap_chi:.4f} "
        f"(Chern nu = {nu_floq_xyz:+d} / zyx {nu_floq_zyx:+d})"
    )
    print(f"   Floquet chiral 2-vortex MZM       : |quasienergy_0| = {floq_vort_q[0]:.2e} << bulk {floq_vort_q[2]:.4f}")

    # 4. Microscopic Kato Adiabatic Braiding of 4 pi-Flux Ising Vortices (16x16, P=512 spins)
    hc_braid = KitaevHoneycombModel(16, 16, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    zm4, o12, o23 = hc_braid.braid_four_vortices_kato(kappa=0.25, n_interp=6)
    comm_norm = float(np.linalg.norm(o12 @ o23 - o23 @ o12))
    artin_err = float(np.linalg.norm(o12 @ o23 @ o12 - o23 @ o12 @ o23))
    print("\n4. Microscopic Kato Adiabatic Braiding of 4 Ising Vortices (16x16, P=512 spins)")
    print(f"   Max |4-vortex MZM splitting|      : {float(np.max(np.abs(zm4))):.2e}")
    print(f"   Non-Abelian ||[O_12, O_23]||_F    : {comm_norm:.4f} (exact Ivanov Ising limit sqrt(6) = {math.sqrt(6):.4f})")
    print(f"   Artin braid ||O12 O23 O12 - ...|| : {artin_err:.4f}")


if __name__ == "__main__":
    main()
