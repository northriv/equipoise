# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
3D Kitaev Spin Liquids & Exact Real-Time Non-Equilibrium Dynamics Showcase:
  1. 3D Kitaev Toric Code (`4x4x3` 3-torus `T^3`, `P = 144` link spins): flat Z_2 gauge connection
     Born pinning across all `2^3 = 8` topological sectors, 6-face cube Bianchi law (`prod B_p = +1`,
     zero magnetic monopoles), and point-around-loop Hopf linking braiding phase (`+1 -> -1`).
  2. 3D Hyperhoneycomb `(10, 3)b` Spin Liquid (`beta-Li_2IrO_3` trivalent lattice): 10-gon elementary
     loop girth and quantized 2D slice Chern jumps `C(k_1) : 0 <-> +-1` across 3D Majorana Weyl nodes
     (both static `kappa != 0` and zero-field `B = 0` chiral 3-step 2-spin Floquet exchange).
  3. Knolle-Kovrizhin-Chalker-Moessner Exact Dynamical Spin Correlations `<sigma_a^z(t) sigma_b^z(0)>`:
     machine-precision (`~7e-15`) agreement with full `2^P` spin evolution, ultra-short-range vanishing
     beyond nearest neighbors, and scaling to `P = 288` (2D) and `P = 500` (3D hyperhoneycomb) spins.
  4. Real-Time Chiral Majorana Edge Wavepacket Bypass of a Boundary Site Vacancy (`20x8` cylinder,
     `P = 320` spins): `99.7%` boundary retention and unidirectional backscatter-free vacancy detour.
"""

from __future__ import annotations

import numpy as np

from equipoise import KitaevHoneycombModel, KitaevHyperhoneycomb3D, KitaevToricCode3D


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. 3D Kitaev Toric Code on T^3 (4x4x3 -> P = 144 link spins)
    tc3 = KitaevToricCode3D(lx=4, ly=4, lz=3)
    all_8_ok = True
    for sx in (0, 1):
        for sy in (0, 1):
            for sz in (0, 1):
                gs = tc3.ground_state_tableau(logical_basis="Z", sector=(sx, sy, sz))
                bits = tc3.sample_flat_z2_connection(
                    gs, perm=rng.permutation(tc3.P), c_mask=rng.integers(0, 2, size=tc3.P, dtype=np.uint8)
                )
                flat, hol = tc3.verify_flat_z2_connection(bits)
                all_8_ok = all_8_ok and flat and (hol == (sx, sy, sz))

    gs0 = tc3.ground_state_tableau(logical_basis="Z", sector=(0, 0, 0))
    # Nucleate a closed 8-plaquette 1D m-flux ring in the z=1.5 dual plane via a 2x2 membrane patch
    patch = [tc3.z_link(1, 1, 1), tc3.z_link(2, 1, 1), tc3.z_link(1, 2, 1), tc3.z_link(2, 2, 1)]
    m_ring = tc3.apply_m_membrane_patch(gs0, patch)
    bianchi_ok, n_flipped = tc3.verify_cube_bianchi_law(m_ring)

    # Closed 1D e-particle Wilson Z-loop in the xz-plane threading (1, 1, 1) once (Hopf linking Lk = 1)
    linked_z = np.zeros(tc3.P, dtype=np.uint8)
    for q in [tc3.z_link(1, 1, 1), tc3.x_link(1, 1, 2), tc3.x_link(2, 1, 2), tc3.z_link(3, 1, 1), tc3.x_link(2, 1, 1), tc3.x_link(1, 1, 1)]:
        linked_z[q] = 1
    zeros = np.zeros(tc3.P, dtype=np.uint8)
    lk_vac = tc3.pauli_expectation(gs0, zeros, linked_z)
    lk_ring = tc3.pauli_expectation(m_ring, zeros, linked_z)

    print("1. 3D Kitaev Toric Code on T^3 (4x4x3 torus, P=144 link spins)")
    print(f"   Flat Z_2 Born pinning across all 2^3=8 homology sectors: {all_8_ok}")
    print(f"   Cube Bianchi law prod_{{p in c}} B_p = +1 (monopole-free): {bianchi_ok} (closed m-loop length = {n_flipped})")
    print(f"   Point-around-loop Hopf linking phase (unlinked->linked): {lk_vac:+d} -> {lk_ring:+d}")

    # 2. 3D Hyperhoneycomb (10,3)b Kitaev Spin Liquid: 10-gon Girth & 3D Majorana Weyl Nodes
    hh_weyl = KitaevHyperhoneycomb3D(5, 5, 5, jx=1.0, jy=1.0, jz=1.0, kappa=0.25)
    hh_gapped = KitaevHyperhoneycomb3D(4, 4, 4, jx=1.0, jy=1.0, jz=3.0, kappa=0.25)
    hh_floq = KitaevHyperhoneycomb3D(4, 4, 4, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
    c_static = hh_weyl.slice_chern_profile(axis=0, nk=21)
    c_gapped = hh_gapped.slice_chern_profile(axis=0, nk=17)
    c_floq = hh_floq.slice_chern_profile(axis=0, nk=19, floquet_tau=0.32, floquet_order="xyz")

    print("\n2. 3D Hyperhoneycomb (10,3)b Spin Liquid & Weyl Node Slice Chern Jumps")
    print(f"   Elementary closed plaquette loop girth                 : {hh_weyl.shortest_loop_girth()} bonds")
    print(f"   Static Weyl phase (kappa=+0.25) slice Chern C(k_1)     : {c_static}")
    print(f"   Zero-field Chiral Floquet (B=0, tau=0.32) C_F(k_1)     : {c_floq}")
    print(f"   Gapped 3D Abelian loop-gas phase (Jz=3.0) C(k_1)       : {c_gapped}")

    # 3. Exact Real-Time Dynamical Spin Correlations (Knolle et al. Vison-Quench Loschmidt Echo)
    ts = np.linspace(0.0, 3.0, 25)
    hc8 = KitaevHoneycombModel(2, 2, jx=1.0, jy=0.85, jz=1.15, kappa=0.23)
    err_aa, err_ab, max_far = hc8.exact_spin_dynamical_correlation_check(ts, bond_type="z")

    hc288 = KitaevHoneycombModel(12, 12, jx=1.0, jy=1.0, jz=1.0, kappa=0.20)
    s_aa_2d, _, losch_2d = hc288.dynamical_spin_correlations(ts, bond_type="z")
    s_aa_3d, _, losch_3d = hh_weyl.dynamical_spin_correlations(ts, bond_type="z")

    print("\n3. Real-Time Dynamical Spin Correlations & Vison-Quench Loschmidt Echo")
    print(
        f"   2^8 Spin vs Majorana quench max |diff| (t in [0, 3])   : "
        f"S_aa {err_aa:.2e}, S_ab {err_ab:.2e}, non-NN |S_afar| {max_far:.2e}"
    )
    print(
        f"   2D Honeycomb (P=288, t=3.0)                            : "
        f"Re S_aa(t) = {s_aa_2d[-1].real:+.4f}, |Loschmidt| = {abs(losch_2d[-1]):.4f}"
    )
    print(
        f"   3D Hyperhoneycomb (P=500, t=3.0)                       : "
        f"Re S_aa(t) = {s_aa_3d[-1].real:+.4f}, |Loschmidt| = {abs(losch_3d[-1]):.4f}"
    )

    # 4. Real-Time Chiral Majorana Edge Wavepacket Bypass of a Boundary Site Vacancy (20x8 Cylinder)
    cyl_right = KitaevHoneycombModel(20, 8, jx=1.0, jy=1.0, jz=1.0, kappa=-0.25)
    cyl_left = KitaevHoneycombModel(20, 8, jx=1.0, jy=1.0, jz=1.0, kappa=+0.25)
    nrm_r, ret_r, shift_r = cyl_right.propagate_chiral_edge_packet(7.0, center_r1=4, vacancy_r1=7)
    nrm_l, ret_l, shift_l = cyl_left.propagate_chiral_edge_packet(7.0, center_r1=4, vacancy_r1=7)

    print("\n4. Real-Time Chiral Majorana Edge Bypass of Boundary Vacancy at r1=7 (20x8 Cylinder, P=320)")
    print(
        f"   Right-chiral (kappa=-0.25, launched at r1=4 -> past r1=7): "
        f"||v|| = {nrm_r:.12f}, edge retention = {ret_r:.4f}, shift = {shift_r:+.2f} cells"
    )
    print(
        f"   Left-chiral  (kappa=+0.25, opposite chirality)           : "
        f"||v|| = {nrm_l:.12f}, edge retention = {ret_l:.4f}, shift = {shift_l:+.2f} cells"
    )


if __name__ == "__main__":
    main()
