# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Pure 2-spin exchange physics (`B = 0`, zero external magnetic fields):
  1. Isotropic Heisenberg RVB singlet subspace (`S_tot = 0`): exact immunity to uniform SU(2)
     field rotations vs Delta S = +1 triplet excitation under a single-site spin perturbation.
  2. Dyson's Threefold Way (COE, CUE, Kramers-degenerate CSE) realized purely via zero-field
     2-spin exchange interactions (`XYZ` and Dzyaloshinskii-Moriya spin-orbit exchange).
"""

from __future__ import annotations

import math

import numpy as np

from equipoise import ExchangeSpinSimulator, adjacent_gap_ratio
from equipoise.statevector import apply_1q_gate


def _su2_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    nx, ny, nz = axis / np.linalg.norm(axis)
    c, s = math.cos(angle / 2.0), -1j * math.sin(angle / 2.0)
    return np.array(
        [[c + s * nz, s * (nx - 1j * ny)], [s * (nx + 1j * ny), c - s * nz]],
        dtype=np.complex128,
    )


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. Isotropic Heisenberg Exchange: RVB Singlet Subspace & Collective SU(2) Immunity
    heis = ExchangeSpinSimulator(num_data=4, num_ancillas=8, depth=12, interaction="heisenberg")
    psi_rvb_data = heis.singlet_dimer_state(4)  # S_tot = 0 singlet dimers
    circ_h = heis.sample_circuit(rng)
    psi_rvb_full = heis.forward_with_singlet_ancillas(psi_rvb_data, circ_h)

    # Apply an arbitrary uniform global SU(2) magnetic rotation R^{otimes P} across all 12 spins
    rot = _su2_rotation(np.array([0.37, -0.81, 0.45]), 1.93)
    psi_rotated = psi_rvb_full.copy()
    for site in range(heis.P):
        psi_rotated = apply_1q_gate(psi_rotated, heis.P, site, rot)
    p_rot, rec_rot = heis.project_singlet_ancillas(psi_rotated, circ_h)
    fid_rot = float(abs(np.vdot(psi_rvb_data, rec_rot)) ** 2)

    # Apply a single-site local Z perturbation (excites S_tot = 0 -> S_tot = 1 triplet spinon!)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    psi_local_err = apply_1q_gate(psi_rvb_full, heis.P, 0, sz)
    p_err, _ = heis.project_singlet_ancillas(psi_local_err, circ_h)

    print("1. Isotropic Heisenberg RVB Singlet Evolution (P=12 spins, B=0)")
    print(f"   Global SU(2) rotation R^{{x12}} : singlet prob = {p_rot:.12f}, fidelity = {fid_rot:.12f}")
    print(f"   Single-site Z_0 perturbation  : singlet prob = {p_err:.5f} (Delta S = +1 triplet leak)")

    # 2. Dyson's Threefold Way from Pure Zero-Field 2-Spin Exchange (<r> gap ratios)
    # Class AI (COE, <r> ~= 0.5295): Even P=10, palindromic time-reversal-symmetric XYZ exchange
    coe_sim = ExchangeSpinSimulator(num_data=10, num_ancillas=0, depth=6, interaction="xyz", palindromic=True)
    r_coe = np.mean([adjacent_gap_ratio(coe_sim.floquet_eigenphases(coe_sim.sample_circuit(rng))) for _ in range(4)])

    # Class A (CUE, <r> ~= 0.5996): Even P=10, chiral non-palindromic XYZ exchange
    cue_sim = ExchangeSpinSimulator(num_data=10, num_ancillas=0, depth=12, interaction="xyz", palindromic=False)
    r_cue = np.mean([adjacent_gap_ratio(cue_sim.floquet_eigenphases(cue_sim.sample_circuit(rng))) for _ in range(4)])

    # Class AII (CSE, <r> ~= 0.6744): Odd P=9 (Theta^2 = -1), palindromic XYZ + Dzyaloshinskii-Moriya exchange
    cse_sim = ExchangeSpinSimulator(num_data=9, num_ancillas=0, depth=7, interaction="xyz_dm", palindromic=True)
    r_cse_vals = []
    max_kramers_split = 0.0
    for _ in range(4):
        phases = cse_sim.floquet_eigenphases(cse_sim.sample_circuit(rng))
        max_kramers_split = max(max_kramers_split, float(np.max(np.abs(phases[0::2] - phases[1::2]))))
        r_cse_vals.append(adjacent_gap_ratio(phases, kramers_doublets=True))

    print("\n2. Dyson Threefold Way in Pure Zero-Field Exchange Floquet Spectra")
    print(f"   Class AI  (COE, P=10 palindromic XYZ)      : <r> = {r_coe:.4f} (theory 0.5295, Poisson 0.3863)")
    print(f"   Class A   (CUE, P=10 chiral XYZ)           : <r> = {r_cue:.4f} (theory 0.5996)")
    print(
        f"   Class AII (CSE, P=9  palindromic XYZ + DM) : <r> = {np.mean(r_cse_vals):.4f} (theory 0.6744), "
        f"Kramers split = {max_kramers_split:.2e}"
    )


if __name__ == "__main__":
    main()
