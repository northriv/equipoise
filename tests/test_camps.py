# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit tests for Clifford-Augmented MPS (CAMPS) & Kitaev flux-syndrome disentangling."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from equipoise import (
    CL2_ENTANGLING_COSETS,
    CliffordAugmentedMPS,
    KitaevHoneycombModel,
    KitaevMagneticHoneycomb,
    PauliSumTable,
    apply_clifford_gates_statevector,
)


class TestKitaevMagneticCAMPS(unittest.TestCase):
    def test_cl2_entangling_cosets_and_heisenberg_conjugation(self):
        self.assertEqual(len(CL2_ENTANGLING_COSETS), 20)
        self.assertEqual(len(CL2_ENTANGLING_COSETS[0].gates), 0)
        eye4 = np.eye(4, dtype=np.complex128)
        for coset in CL2_ENTANGLING_COSETS:
            self.assertLess(np.linalg.norm(coset.unitary.conj().T @ coset.unitary - eye4), 1e-13)
            # Check gate decomposition unitary matches stored 4x4 unitary up to global phase
            for basis_idx in range(4):
                e_vec = np.zeros(4, dtype=np.complex128)
                e_vec[basis_idx] = 1.0
                gv = apply_clifford_gates_statevector(e_vec, 2, coset.gates, inverse=False)
                self.assertLess(np.linalg.norm(gv - coset.unitary[:, basis_idx]), 1e-13)

        # Verify Heisenberg Pauli-table conjugation <C phi | H | C phi> == <phi | C^dag H C | phi>
        rng = np.random.default_rng(2026)
        model = KitaevMagneticHoneycomb(
            3, 2, jx=-1.0, jy=-1.1, jz=-0.9, h_field=(0.13, -0.09, 0.21), bc_x="periodic", bc_y="periodic"
        )
        psi = rng.normal(size=1 << model.P) + 1j * rng.normal(size=1 << model.P)
        psi /= np.linalg.norm(psi)
        f_gates, f_qubits, _ = model.build_flux_disentangler()
        self.assertEqual(len(f_qubits), 5)  # 6 plaquettes on T^2 with prod W_p = +I -> 5 independent

        h_orig = model.hamiltonian_pauli_table()
        h_conj = h_orig.copy()
        h_conj.conjugate_gates_in_place(f_gates, adjoint=True)
        c_psi = apply_clifford_gates_statevector(psi, model.P, f_gates, inverse=False)
        inv_psi = apply_clifford_gates_statevector(c_psi, model.P, f_gates, inverse=True)
        self.assertLess(np.linalg.norm(inv_psi - psi), 1e-13)

        e_schrod = float(np.real(np.vdot(c_psi, h_orig.apply_to_statevector(c_psi))))
        e_heis = float(np.real(np.vdot(psi, h_conj.apply_to_statevector(psi))))
        self.assertAlmostEqual(e_schrod, e_heis, places=13)

    def test_flux_disentangler_decouples_plaquettes_and_majorana_zero_field(self):
        # Cross-check torus zero-field energy against KitaevHoneycombModel & exact ED
        ref_torus = KitaevHoneycombModel(3, 2, jx=1.0, jy=1.0, jz=1.0, kappa=0.0)
        e_spin_ref, e_maj_ref, max_comm = ref_torus.exact_spin_flux_free_check()
        self.assertLess(max_comm, 1e-13)

        for j_sign in (1.0, -1.0):
            m_tor = KitaevMagneticHoneycomb(
                3, 2, jx=j_sign, jy=j_sign, jz=j_sign, h_field=(0.0, 0.0, 0.0), bc_x="periodic", bc_y="periodic"
            )
            self.assertAlmostEqual(m_tor.zero_field_majorana_ground_energy(), e_maj_ref, places=11)
            ed_tor = m_tor.exact_ground_state_ed()
            self.assertAlmostEqual(float(ed_tor["energy"]), e_spin_ref, places=10)

            f_gates, f_qubits, indep = m_tor.build_flux_disentangler()
            self.assertEqual(len(f_qubits), 5)
            self.assertEqual(len(indep), 5)
            w_tab = m_tor.plaquette_pauli_table()
            w_tab.conjugate_gates_in_place(f_gates, adjoint=True)
            for k, r_idx in enumerate(indep):
                q_p = f_qubits[k]
                self.assertEqual(int(w_tab.signs[r_idx]), 0)
                self.assertEqual(int(np.sum(w_tab.x_bits[r_idx])), 0)
                self.assertEqual(int(np.sum(w_tab.z_bits[r_idx])), 1)
                self.assertEqual(int(w_tab.z_bits[r_idx, q_p]), 1)

            # At h = 0, C_flux^dag H_K C_flux has zero X/Y terms on all flux qubits
            h0 = m_tor.hamiltonian_pauli_table()
            h0.conjugate_gates_in_place(f_gates, adjoint=True)
            self.assertFalse(bool(np.any(h0.x_bits[:, f_qubits] != 0)))

    def test_camps_entanglement_reduction_and_magnetic_field_ed_parity(self):
        # 1. Zero-field 4x2 cylinder (P = 16): CAMPS(chi=8) hits machine precision and removes >75% entanglement
        m_cyl0 = KitaevMagneticHoneycomb(
            4, 2, jx=-1.0, jy=-1.0, jz=-1.0, h_field=(0.0, 0.0, 0.0), bc_x="open", bc_y="periodic"
        )
        e_maj0 = m_cyl0.zero_field_majorana_ground_energy()
        ed0 = m_cyl0.exact_ground_state_ed()
        self.assertAlmostEqual(float(ed0["energy"]), e_maj0, places=9)

        res_mps0 = CliffordAugmentedMPS(m_cyl0, chi_max=8, mode="mps", seed=7).run(n_sweeps=8)
        res_cam0 = CliffordAugmentedMPS(m_cyl0, chi_max=8, mode="camps", seed=7).run(n_sweeps=8)
        self.assertLess(abs(float(res_cam0["energy"]) - e_maj0), 1e-10)
        self.assertAlmostEqual(float(res_cam0["mean_flux"]), 1.0, places=10)
        self.assertLess(float(res_cam0["mps_max_entropy"]), 0.35 * float(res_mps0["mps_max_entropy"]))

        # Verify reconstructed 2^16 physical wavefunction |psi> = C |phi_MPS> is an exact ground eigenstate
        psi_rec = CliffordAugmentedMPS(m_cyl0, chi_max=8, mode="camps", seed=7)
        psi_rec.run(n_sweeps=8)
        vec_rec = psi_rec.to_statevector()
        self.assertAlmostEqual(float(np.linalg.norm(vec_rec)), 1.0, places=12)
        h_vec = m_cyl0.hamiltonian_pauli_table().apply_to_statevector(vec_rec)
        e_rec = float(np.real(np.vdot(vec_rec, h_vec)))
        self.assertAlmostEqual(e_rec, e_maj0, places=10)

        # 2. Nonzero [111] magnetic field on 3x2 torus (P = 12): CAMPS matches exact ED and beats raw MPS
        m_field = KitaevMagneticHoneycomb(
            3,
            2,
            jx=-1.0,
            jy=-1.0,
            jz=-1.0,
            h_field=KitaevMagneticHoneycomb.field_111(0.18),
            bc_x="periodic",
            bc_y="periodic",
        )
        ed_f = m_field.exact_ground_state_ed()
        res_mps_f = CliffordAugmentedMPS(m_field, chi_max=10, mode="mps", seed=11).run(n_sweeps=10)
        res_cam_f = CliffordAugmentedMPS(m_field, chi_max=10, mode="camps", seed=11).run(n_sweeps=10)
        err_mps = abs(float(res_mps_f["energy"]) - float(ed_f["energy"]))
        err_cam = abs(float(res_cam_f["energy"]) - float(ed_f["energy"]))
        self.assertLess(err_cam, 2e-2)
        self.assertLess(err_cam, 0.25 * err_mps)
        self.assertLess(float(res_cam_f["mps_max_entropy"]), 0.50 * float(res_mps_f["mps_max_entropy"]))


class TestPauliSumTableReadableOutput(unittest.TestCase):
    def test_to_terms_and_format_show_a_dimer_before_and_after_a_clifford_frame(self) -> None:
        from equipoise.camps import PauliSumTable
        from equipoise.frames import CliffordFrame

        # J S1.S2 with S = sigma / 2 and J = 1
        h = PauliSumTable.from_terms(
            2, [(0.25, [(0, "x"), (1, "x")]), (0.25, [(0, "y"), (1, "y")]), (0.25, [(0, "z"), (1, "z")])]
        )
        self.assertEqual(h.format(), "+0.250000  X0 X1\n+0.250000  Y0 Y1\n+0.250000  Z0 Z1")
        # Round trip through the readable form
        self.assertEqual(PauliSumTable.from_terms(2, h.to_terms()).to_terms(), h.to_terms())

        # CNOT then Hadamard maps the dimer exchange to a diagonal operator: (Z0 + Z1 - Z0 Z1) / 4
        _, h_t = CliffordFrame(2, [("CX", 0, 1), ("H", 0, -1)]).transform_pauli_table(h)
        self.assertEqual(
            h_t.to_terms(),
            [(0.25, ((0, "Z"),)), (0.25, ((1, "Z"),)), (-0.25, ((0, "Z"), (1, "Z")))],
        )
        self.assertEqual(h_t.format(one_based=True).splitlines()[-1], "-0.250000  Z1 Z2")

        # Truncated output says how many terms were left out
        txt = h.format(max_terms=2)
        self.assertIn("1 more terms", txt)
        self.assertEqual(len(txt.splitlines()), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
