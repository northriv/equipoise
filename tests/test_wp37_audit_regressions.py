# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for all 12 WP37 audit findings (RE-8, RE-22, RE-40..RE-49)."""

from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.lab import SpinModelSpec, run_experiment
from equipoise.lattice_graph import FermionGraphModel
from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor
from equipoise.purification import run_purification_thermodynamics
from equipoise.spin1 import Spin1HaldaneChain
from equipoise.symmetry import SymmetryReducedSolver, build_irrep_decomposition
from equipoise.thermo_dynamics import run_finite_t_spin_dynamics
from equipoise.tpq import run_tpq_dynamical_correlations, run_tpq_thermodynamics


class TestWP37AuditRegressions(unittest.TestCase):
    """Direct regression checks for WP37 findings RE-8, RE-22, RE-40..RE-49."""

    def test_re8_spin1_wrong_sector_flags_ground_state_missed(self) -> None:
        # Spin-1 AFM chain in strong field hz = 3.0 meV has polarized S^z = +L ground state,
        # so solving in sz_target = 0 must detect a lower-energy sector and set ground_state_missed.
        spec = SpinModelSpec(
            family="spin1_haldane_chain",
            num_spins=4,
            boundary="open",
            J=1.0,
            hz=3.0,
            sz_target=0,
        )
        chain = Spin1HaldaneChain(n_sites=4, J=1.0, hz=3.0, bc="open", sz_target=0)
        ed = chain.exact_sector_ed()
        self.assertTrue(ed["ground_state_missed"])
        self.assertIsNotNone(ed["ground_state_warning"])
        # At hz = 3.0, J = 1.0 (below saturation 4J), the ground state lies in S^z = 3 != 0.
        self.assertEqual(ed["lowest_sz_sector"], 3)

        res = run_experiment(spec, solver="ed", use_cpp=False)
        self.assertTrue(res["observables"]["ground_state_missed"])
        self.assertTrue(res["certificate"]["ground_state_missed"])
        self.assertIsNotNone(res["certificate"]["ground_state_warning"])
        self.assertEqual(
            res["certificate"]["eigenstate_quality"],
            "wrong_sector_ground_state_missed",
        )

        res_mps = run_experiment(spec, solver="mps", n_sweeps=8, chi_max=16, use_cpp=False)
        self.assertTrue(res_mps["observables"]["ground_state_missed"])
        self.assertTrue(res_mps["certificate"]["ground_state_missed"])

    def test_re22_kondo_sz_target_overrides_stale_two_sz(self) -> None:
        base = SpinModelSpec(
            family="kondo_lattice_1d",
            num_spins=2,
            t=1.0,
            J_K=0.5,
            n_elec=2,
            sz_target=0.0,
        )
        # Constructor populates two_sz=0 from sz_target=0.0; updating sz_target must not leave stale two_sz.
        for updated in (
            base.with_param("sz_target", 1.0),
            dataclasses.replace(base, sz_target=1.0),
            SpinModelSpec.from_dict({**base.to_dict(), "sz_target": 1.0}),
        ):
            klm = updated.to_kondo_lattice_model()
            self.assertEqual(klm.two_sz, 2)

        # Explicitly constructed spec with sz_target=1.0 should also map to two_sz=2.
        direct = SpinModelSpec(
            family="kondo_lattice_1d",
            num_spins=2,
            t=1.0,
            J_K=0.5,
            n_elec=2,
            sz_target=1.0,
        )
        self.assertEqual(direct.to_kondo_lattice_model().two_sz, 2)

    def test_re40_lswt_temperature_and_grid_refusal(self) -> None:
        spec = SpinModelSpec(family="heisenberg_xyz_chain", num_spins=4, boundary="periodic", J=-1.0, hz=0.5)
        r_t0 = run_experiment(spec, solver="lswt", temperature=0.0, use_cpp=False)
        r_t10 = run_experiment(spec, solver="lswt", temperature=10.0, use_cpp=False)
        # Thermal magnons at T=10 K must reduce the ordered moment strictly below T=0 K.
        m0 = float(np.mean(r_t0["observables"]["lswt_spectrum"]["ordered_spin_length_T"]))
        m10 = float(np.mean(r_t10["observables"]["lswt_spectrum"]["ordered_spin_length_T"]))
        self.assertLess(m10, m0 - 0.05)
        with self.assertRaises(ValueError):
            run_experiment(spec, solver="lswt", temperatures=[5.0, 10.0], use_cpp=False)

    def test_re41_majorana_qmc_scalar_temperature_matches_single_element_list(self) -> None:
        spec = SpinModelSpec(
            family="kitaev_honeycomb",
            l1=2,
            l2=2,
            bc_x="periodic",
            bc_y="periodic",
            Kx=-1.0,
            Ky=-1.0,
            Kz=-1.0,
        )
        r_scalar = run_experiment(spec, solver="majorana_qmc", temperature=5.0, n_sweeps=4, seed=7)
        r_list = run_experiment(spec, solver="majorana_qmc", temperatures=[5.0], n_sweeps=4, seed=7)
        t_scalar = np.asarray(r_scalar["observables"]["temperatures"], dtype=np.float64)
        t_list = np.asarray(r_list["observables"]["temperatures"], dtype=np.float64)
        # Single scalar temperature must evaluate at exactly [5.0] K, matching temperatures=[5.0].
        self.assertEqual(t_scalar.shape, (1,))
        self.assertTrue(np.allclose(t_scalar, t_list, atol=1.0e-12, rtol=0.0))

    def test_re42_fermion_graph_spin_gap_hz_guard_and_no_zero_clamp(self) -> None:
        # With hz != 0, spin_gap is undefined (None) because S^z=0 and S^z=1 are Zeeman-split.
        m_hz = FermionGraphModel(
            n_orbitals=2,
            hoppings=[(0, 1, 1.0)],
            U=2.0,
            n_up=1,
            n_down=1,
            hz=1.5,
        )
        res_hz = m_hz.exact_sector_ed(use_cpp=False)
        self.assertIsNone(res_hz["spin_gap"])

        # With hz = 0 and ferromagnetic exchange, both S=1,Sz=0 and S=1,Sz=1 are degenerate -> spin_gap == 0.0.
        m_fm = FermionGraphModel(
            n_orbitals=2,
            hoppings=[(0, 1, 0.0)],
            U=0.0,
            exchange_bonds=[(0, 1, -2.0)],
            n_up=1,
            n_down=1,
            hz=0.0,
        )
        res_fm = m_fm.exact_sector_ed(use_cpp=False)
        self.assertIsNotNone(res_fm["spin_gap"])
        self.assertAlmostEqual(float(res_fm["spin_gap"]), 0.0, places=10)

    def test_re43_symmetry_irrep_fermion_constant_shift(self) -> None:
        spec = SpinModelSpec(
            family="hubbard_1d",
            num_spins=2,
            boundary="open",
            t=1.0,
            U=4.0,
            n_elec=2,
            sz_target=0,
        )
        dec = build_irrep_decomposition(spec)
        e_min_irrep = min(float(np.min(np.linalg.eigvalsh(b.h_dense_meV))) for b in dec.blocks)
        # Full Fock-space ground state for 2-site Hubbard (t=1, U=4, mu=0) is in N=1 with exact E = -t = -1.0 meV
        # (omitting the Jordan-Wigner constant +2.0 would falsely yield -3.0 meV).
        self.assertAlmostEqual(e_min_irrep, -1.0, places=9)

    def test_re44_fermion_graph_diagonal_pair_connected(self) -> None:
        m = FermionGraphModel(
            n_orbitals=3,
            hoppings=[(0, 1, 1.0), (1, 2, 1.0)],
            U=-2.0,
            n_up=1,
            n_down=1,
        )
        res = m.exact_sector_ed(use_cpp=True, compute_pair_corr=True)
        if "pair_onsite_swave_conn_matrix" not in res:
            self.skipTest("pair_onsite_swave_conn_matrix requires C++ backend")
        p_mat = np.asarray(res["pair_onsite_swave_conn_matrix"], dtype=np.float64)
        dbl = np.asarray(res["orbital_double_occupancies"], dtype=np.float64)
        n_tot = np.asarray(res["orbital_occupancies"], dtype=np.float64)
        sz_orb = np.asarray(res["orbital_spin_z"], dtype=np.float64)
        n_up = 0.5 * n_tot + sz_orb
        n_dn = 0.5 * n_tot - sz_orb
        # Diagonal must equal <n_{i,up} n_{i,dn}> - <n_{i,up}><n_{i,dn}> (non-zero for U = -2).
        expected_diag = dbl - n_up * n_dn
        self.assertTrue(np.allclose(np.diag(p_mat), expected_diag, atol=1.0e-10, rtol=0.0))
        self.assertGreater(float(np.min(np.diag(p_mat))), 0.05)

    def test_re45_tj_dynamical_response_docstring_connected_spin_z(self) -> None:
        doc = eq.compute_tj_dynamical_response.__doc__ or ""
        self.assertIn("S_r^z - <S_r^z>", doc)

    def test_re46_scale_invariance_ghz_and_zero_hamiltonian(self) -> None:
        # Compare J = 1.0 meV at T = 10.0 K against J = 1e-4 meV (GHz scale) at T = 1e-3 K:
        # dimensionless entropy S / R must match tightly.
        s_mev = SpinModelSpec(family="heisenberg_xyz_chain", num_spins=4, boundary="open", J=1.0)
        s_ghz = SpinModelSpec(family="heisenberg_xyz_chain", num_spins=4, boundary="open", J=1.0e-4)
        p_mev = run_purification_thermodynamics(s_mev, temperatures_K=[10.0], chi_max=16, use_cpp=False)
        p_ghz = run_purification_thermodynamics(s_ghz, temperatures_K=[1.0e-3], chi_max=16, use_cpp=False)
        # Entropy is dimensionless; scaling both H and T by 1e-4 must preserve S to < 1e-4 J/(mol K).
        self.assertAlmostEqual(
            float(p_mev.entropy_J_per_mol_K[0]),
            float(p_ghz.entropy_J_per_mol_K[0]),
            places=4,
        )

        # TPQ thermodynamics on GHz scale must also match meV scale.
        t_mev = run_tpq_thermodynamics(s_mev, temperatures_K=[10.0], n_samples=4, seed=11, use_cpp=False)
        t_ghz = run_tpq_thermodynamics(s_ghz, temperatures_K=[1.0e-3], n_samples=4, seed=11, use_cpp=False)
        # Identical seed + dimensionless beta*H -> exact match within 1e-6 J/(mol K).
        self.assertAlmostEqual(
            float(t_mev.entropy_J_per_mol_K[0]),
            float(t_ghz.entropy_J_per_mol_K[0]),
            places=6,
        )

        # H = 0 edge case must not divide by zero or produce NaN.
        s_zero = SpinModelSpec(family="heisenberg_xyz_chain", num_spins=2, boundary="open", J=0.0)
        p_zero = run_purification_thermodynamics(s_zero, temperatures_K=[10.0], chi_max=4, use_cpp=False)
        self.assertTrue(math.isfinite(float(p_zero.entropy_J_per_mol_K[0])))

    def test_re47_mps_dynamics_g_tensor_override_none_uses_g_factor(self) -> None:
        sp_none = SpinModelSpec(
            family="heisenberg_xyz_chain",
            num_spins=2,
            boundary="open",
            J=1.0,
            metadata={"g_tensor_override": None},
        )
        r_spin = run_zero_t_mps_dynamical_structure_factor(
            sp_none, method="exact_ed", observable="spin", omegas_meV=[0.5, 1.0], use_cpp=False
        )
        r_mag = run_zero_t_mps_dynamical_structure_factor(
            sp_none, method="exact_ed", observable="magnetic_moment", omegas_meV=[0.5, 1.0], use_cpp=False
        )
        # With default g = 2.0 and g_tensor_override=None, magnetic_moment S(q,w) = g^2 * spin S(q,w) = 4 * spin.
        self.assertTrue(
            np.allclose(r_mag.sqw_total, 4.0 * r_spin.sqw_total, atol=1.0e-12, rtol=1.0e-12)
        )

    def test_re48_compute_nmr_t1_uses_exact_local_correlator_on_partial_q(self) -> None:
        spec = SpinModelSpec(family="heisenberg_xyz_chain", num_spins=4, boundary="periodic", J=1.0)
        q_full = np.array([[2.0 * np.pi * m / 4.0] for m in range(4)], dtype=np.float64)
        q_one = np.array([[0.0]], dtype=np.float64)
        common = dict(
            temperatures_K=[15.0],
            t_max_meV_inv=2.0,
            dt_meV_inv=0.5,
            omegas_meV=[0.0, 0.5],
            eta_broadening_meV=0.5,
        )

        # exact_lehmann: post-hoc compute_nmr_t1 on single-q result must match full-BZ result.
        r_full = run_finite_t_spin_dynamics(spec, method="exact_lehmann", q_vectors=q_full, **common)
        r_one = run_finite_t_spin_dynamics(spec, method="exact_lehmann", q_vectors=q_one, **common)
        t1_full = r_full.compute_nmr_t1(isotope="63Cu", hyperfine_T_per_muB=1.0)["inv_t1_s_inv"]
        t1_one = r_one.compute_nmr_t1(isotope="63Cu", hyperfine_T_per_muB=1.0)["inv_t1_s_inv"]
        # Both use the exact on-site local correlator tensor, so they agree to machine precision (1e-10 rel).
        self.assertTrue(np.allclose(t1_one, t1_full, rtol=1.0e-10, atol=1.0e-12))

        # barthel_tfd, tpq_realtime, and symmetry builders must all populate _wightman_loc_tensor33.
        r_tfd = run_finite_t_spin_dynamics(
            spec, method="barthel_tfd", q_vectors=q_one, chi_cool=8, chi_dyn=8, use_cpp=False, **common
        )
        self.assertIsNotNone(r_tfd._wightman_loc_tensor33)
        r_tpq = run_tpq_dynamical_correlations(spec, q_vectors=q_one, n_samples=2, seed=5, use_cpp=False, **common)
        self.assertIsNotNone(r_tpq._wightman_loc_tensor33)
        r_sym = SymmetryReducedSolver(spec).solve_dynamical_correlations(q_vectors=q_one, **common)
        self.assertIsNotNone(r_sym._wightman_loc_tensor33)

        # Refusal check when _wightman_loc_tensor33 is stripped on an incomplete q-grid.
        r_stripped = dataclasses.replace(r_one, _wightman_loc_tensor33=None)
        with self.assertRaises(ValueError):
            r_stripped.compute_nmr_t1(
                isotope="63Cu",
                hyperfine_T_per_muB=1.0,
                use_off_diagonal_correlations=True,
            )

    def test_re49_from_dict_rejects_unknown_keys_and_forwards_layer_fields(self) -> None:
        with self.assertRaises(ValueError):
            SpinModelSpec.from_dict({"family": "heisenberg_xyz_chain", "num_spins": 4, "bogus_field": 1.23})

        # Round-trip of to_dict() must succeed cleanly.
        spec = SpinModelSpec(
            family="multilayer_hubbard_2d",
            num_spins=4,
            l1=2,
            l2=1,
            t=1.0,
            U=2.0,
            metadata={"layer_fields": [0.0, 0.5]},
        )
        rt = SpinModelSpec.from_dict(spec.to_dict())
        self.assertEqual(rt.metadata.get("layer_fields"), [0.0, 0.5])


if __name__ == "__main__":
    unittest.main()
