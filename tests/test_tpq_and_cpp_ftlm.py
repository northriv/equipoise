# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Cross-validation tests for C++20/Python FTLM and Thermal Pure Quantum (`cTPQ` / `mTPQ`) engines."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "cpp", _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import equipoise as eq
from equipoise.cross_check import compare_finite_t_solvers
from equipoise.sectors import SectorDecomposition, SectorResolvedThermalSolver


class TestTpqAndCppFtlm(unittest.TestCase):
    def test_cpp20_ftlm_noncommuting_van_vleck_spin1_and_thread_invariance(self) -> None:
        # 1. Non-commuting `[H, M_a] != 0` tilted-field 2D J-K-Gamma-J3 (2x2 torus, P = 8)
        sp_jkg = eq.SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            bc_x="periodic",
            bc_y="periodic",
            J=-0.3,
            K=1.2,
            Gamma=0.45,
            J3=0.15,
            B_cubic=(0.25, -0.18, 0.30),
        )
        temps = [0.8, 3.0, 12.0, 45.0]
        ex_cpp = eq.run_ftlm_thermodynamics(sp_jkg, temps, method="exact_full", use_cpp=True)
        ex_py = eq.run_ftlm_thermodynamics(sp_jkg, temps, method="exact_full", use_cpp=False)
        np.testing.assert_allclose(ex_cpp.internal_energy_per_site_meV, ex_py.internal_energy_per_site_meV, atol=1.0e-12)
        np.testing.assert_allclose(ex_cpp.specific_heat_J_per_mol_K, ex_py.specific_heat_J_per_mol_K, atol=1.0e-11)
        np.testing.assert_allclose(ex_cpp.entropy_J_per_mol_K, ex_py.entropy_J_per_mol_K, atol=1.0e-11)
        np.testing.assert_allclose(ex_cpp.chi_kubo_tensor_emu_per_mol, ex_py.chi_kubo_tensor_emu_per_mol, atol=1.0e-11)

        ft_cpp = eq.run_ftlm_thermodynamics(
            sp_jkg, temps, method="ftlm", n_samples=20, n_krylov=36, n_deflate=6, seed=101, use_cpp=True
        )
        np.testing.assert_allclose(ft_cpp.internal_energy_per_site_meV, ex_py.internal_energy_per_site_meV, atol=1.5e-2)
        np.testing.assert_allclose(ft_cpp.chi_iso_emu_per_mol, ex_py.chi_iso_emu_per_mol, rtol=3.0e-2, atol=2.0e-3)

        # 2. Spin-1 Haldane chain with single-ion D and transverse hx (`[H, M_z] != 0`, d = 3)
        sp_s1 = eq.SpinModelSpec(
            family="spin1_haldane_chain",
            n_sites=5,
            bc_x="open",
            J=1.0,
            beta_bq=0.12,
            D=0.8,
            hx=0.35,
            hz=0.20,
        )
        ex_s1_cpp = eq.run_ftlm_thermodynamics(sp_s1, temps, method="exact_full", use_cpp=True)
        ex_s1_py = eq.run_ftlm_thermodynamics(sp_s1, temps, method="exact_full", use_cpp=False)
        np.testing.assert_allclose(ex_s1_cpp.chi_kubo_tensor_emu_per_mol, ex_s1_py.chi_kubo_tensor_emu_per_mol, atol=1.0e-11)
        ft_s1 = eq.run_ftlm_thermodynamics(
            sp_s1, temps, method="ftlm", n_samples=18, n_krylov=32, n_deflate=6, seed=77, use_cpp=True
        )
        np.testing.assert_allclose(ft_s1.chi_iso_emu_per_mol, ex_s1_py.chi_iso_emu_per_mol, rtol=3.0e-2, atol=2.0e-3)

        # 3. Exact 0-ULP thread-count invariance when C++20 backend is active
        try:
            import equipoise_cpp as _ecpp
        except Exception:
            _ecpp = None
        if _ecpp is not None:
            try:
                _ecpp.set_max_threads(1)
                r1 = eq.run_ftlm_thermodynamics(sp_jkg, temps, method="ftlm", n_samples=12, n_krylov=24, seed=55, use_cpp=True)
                _ecpp.set_max_threads(4)
                r4 = eq.run_ftlm_thermodynamics(sp_jkg, temps, method="ftlm", n_samples=12, n_krylov=24, seed=55, use_cpp=True)
                self.assertEqual(r1.backend_used, "cpp20_kamestm")
                np.testing.assert_array_equal(r1.internal_energy_per_site_meV, r4.internal_energy_per_site_meV)
                np.testing.assert_array_equal(r1.chi_kubo_tensor_emu_per_mol, r4.chi_kubo_tensor_emu_per_mol)
            finally:
                _ecpp.set_max_threads(0)

    def test_tpq_ctpq_mtpq_tangent_kubo_custom_obs_and_5way_cross_check(self) -> None:
        # 1. Forward-mode tangent-Chebyshev cTPQ + 2-vector mTPQ vs exact Lehmann on non-commuting Kitaev + field
        sp_kit = eq.SpinModelSpec(
            family="kitaev_honeycomb",
            l1=2,
            l2=2,
            bc_x="periodic",
            bc_y="periodic",
            K=-1.4,
            B_cubic=(0.22, 0.15, 0.28),
        )
        _, plaq_tab, _ = eq.lab.build_pauli_hamiltonian(sp_kit)
        temps = [1.2, 4.0, 14.0, 50.0]

        ex = eq.run_ftlm_thermodynamics(sp_kit, temps, method="exact_full")
        tpq_cpp = eq.run_tpq_thermodynamics(
            sp_kit,
            temps,
            ensemble="both",
            custom_observables={"plaquette_sum": plaq_tab},
            n_samples=20,
            n_deflate=6,
            seed=2026,
            use_cpp=True,
        )
        tpq_py = eq.run_tpq_thermodynamics(
            sp_kit,
            temps,
            ensemble="both",
            custom_observables={"plaquette_sum": plaq_tab},
            n_samples=16,
            n_deflate=6,
            seed=2026,
            use_cpp=False,
        )

        self.assertTrue(tpq_cpp.ensemble_equivalence_audit["audited"])
        self.assertTrue(tpq_cpp.ensemble_equivalence_audit["ctpq_vs_mtpq_legendre_consistent"])
        np.testing.assert_allclose(tpq_cpp.internal_energy_per_site_meV, ex.internal_energy_per_site_meV, atol=1.5e-2)
        np.testing.assert_allclose(tpq_py.internal_energy_per_site_meV, ex.internal_energy_per_site_meV, atol=2.0e-2)
        np.testing.assert_allclose(tpq_cpp.specific_heat_J_per_mol_K, ex.specific_heat_J_per_mol_K, atol=0.35)
        np.testing.assert_allclose(tpq_cpp.entropy_J_per_mol_K, ex.entropy_J_per_mol_K, atol=0.20)
        # Forward-mode tangent-Chebyshev Kubo susceptibility agrees across full 3x3 tensor including T = 1.2 K Van Vleck limit
        np.testing.assert_allclose(tpq_cpp.chi_kubo_tensor_emu_per_mol, ex.chi_kubo_tensor_emu_per_mol, rtol=4.0e-2, atol=3.0e-3)
        np.testing.assert_allclose(tpq_py.chi_kubo_tensor_emu_per_mol, ex.chi_kubo_tensor_emu_per_mol, rtol=5.0e-2, atol=4.0e-3)
        # Plaquette expectation decreases toward 0 at high T = 50 K and grows positive at low T = 1.2 K (FM Kitaev K < 0)
        p_vals = tpq_cpp.custom_observables_mean["plaquette_sum"]
        self.assertGreater(float(p_vals[0]), float(p_vals[-1]) + 0.3)

        # 2. 5-way finite-temperature cross-check (`exact_full`, `sector_exact`, `purification`, `ftlm`, `tpq`)
        sp_chain = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, bc_x="open", J=1.2, Jz=1.5, hz=0.25)
        rep = compare_finite_t_solvers(
            sp_chain,
            temperatures_K=(6.0, 18.0, 55.0),
            solvers=("exact_full", "sector_exact", "purification", "ftlm", "tpq"),
            chi_max=20,
            tpq_samples=20,
            seed=42,
        )
        self.assertTrue(rep.all_consistent, rep.to_dict())
        self.assertTrue(rep.runs["tpq"]["eligible"])

    def test_tpq_u1_sz_frustrated_triangular_sectors(self) -> None:
        sp_tri = eq.SpinModelSpec(
            family="triangular_2d",
            cluster_preset="bernu_12",
            J=1.0,
            Jz=1.2,
            B_cubic=(0.0, 0.0, 0.3),
        )
        temps = [4.0, 12.0, 35.0]
        # Reference exact U(1) sector decomposition (`n_down = 0..12`, max dim = 924)
        ref_exact = eq.run_tpq_thermodynamics(
            sp_tri, temps, use_u1_sectors=True, exact_sector_cutoff=2000, use_cpp=True
        )
        # Hybrid exact + cTPQ (`exact_sector_cutoff = 40`, so interior sectors dim = 66..924 use cTPQ!)
        hyb_tpq = eq.run_tpq_thermodynamics(
            sp_tri, temps, use_u1_sectors=True, exact_sector_cutoff=40, n_samples=16, seed=99, use_cpp=True
        )
        if hyb_tpq.backend_used == "cpp20_kamestm":
            self.assertEqual(ref_exact.method_used, "u1_sector_exact")
            self.assertEqual(hyb_tpq.method_used, "u1_sector_ctpq")
            np.testing.assert_allclose(
                hyb_tpq.internal_energy_per_site_meV, ref_exact.internal_energy_per_site_meV, atol=2.0e-2
            )
            np.testing.assert_allclose(
                hyb_tpq.chi_kubo_tensor_emu_per_mol[:, 2, 2],
                ref_exact.chi_kubo_tensor_emu_per_mol[:, 2, 2],
                rtol=5.0e-2,
                atol=3.0e-3,
            )

    def test_fermion_tpq_wick_zero_guardrail_and_doped_ladder_pairing(self) -> None:
        temps = [1.8, 6.0, 22.0]

        # 1. Non-interacting U = V = 0 canonical (N_up = 2, N_dn = 2) 3x2 ladder:
        #    Ensemble-1RDM-Wick-subtracted pair correlations must vanish identically at ALL T > 0!
        lad_free = eq.FermionicLatticeModel(
            "hubbard_2d", l1=3, l2=2, bc_x="open", bc_y="open", t=1.0, t_perp=1.2, U=0.0, V=0.0, n_up=2, n_down=2
        )
        ex_free = eq.run_fermion_tpq_thermodynamics(lad_free, temps, method="exact_sector", use_cpp=True)
        self.assertGreater(float(np.max(np.abs(ex_free.pair_singlet_raw))), 1.0e-2)
        np.testing.assert_allclose(ex_free.pair_singlet_conn, 0.0, atol=1.0e-13)
        np.testing.assert_allclose(ex_free.pair_onsite_swave_nonlocal_sum, 0.0, atol=1.0e-13)

        # 2. Repulsive doped 3x2 ladder (`U = 5.0, t_perp = 1.3, N = (2, 2), dim = 225`):
        #    exact_sector vs C++20 cTPQ/mTPQ vs pure-Python cTPQ
        lad_int = eq.FermionicLatticeModel(
            "hubbard_2d", l1=3, l2=2, bc_x="open", bc_y="open", t=1.0, t_perp=1.3, U=5.0, V=0.0, n_up=2, n_down=2
        )
        ex_int = eq.run_fermion_tpq_thermodynamics(lad_int, temps, method="exact_sector", use_cpp=True)
        tpq_f_cpp = eq.run_fermion_tpq_thermodynamics(
            lad_int, temps, method="tpq", ensemble="both", n_samples=20, n_deflate=6, seed=123, use_cpp=True
        )
        tpq_f_py = eq.run_fermion_tpq_thermodynamics(
            lad_int, temps, method="tpq", ensemble="ctpq", n_samples=16, n_deflate=6, seed=123, use_cpp=False
        )
        np.testing.assert_allclose(
            tpq_f_cpp.internal_energy_per_orbital_meV, ex_int.internal_energy_per_orbital_meV, atol=1.5e-2
        )
        np.testing.assert_allclose(
            tpq_f_py.internal_energy_per_orbital_meV, ex_int.internal_energy_per_orbital_meV, atol=2.0e-2
        )
        np.testing.assert_allclose(tpq_f_cpp.double_occupancy, ex_int.double_occupancy, atol=6.0e-3)
        np.testing.assert_allclose(tpq_f_cpp.spin_bond_corr, ex_int.spin_bond_corr, atol=1.5e-2)
        np.testing.assert_allclose(tpq_f_cpp.pair_singlet_conn, ex_int.pair_singlet_conn, atol=1.2e-2)
        # Rung antiferromagnetic correlation `<S_rung,0 . S_rung,1>_T < -0.25` and positive connected rung-rung pairing at low T
        self.assertLess(float(tpq_f_cpp.spin_bond_corr[0, 0]), -0.25)
        self.assertGreater(float(tpq_f_cpp.pair_singlet_conn[0, 0]), 0.005)

    def test_tpq_realtime_wightman_dynamics_kms_and_moriya_nmr_t1(self) -> None:
        sp_dyn = eq.SpinModelSpec(
            family="heisenberg_xyz_chain",
            n_sites=5,
            bc_x="open",
            Jx=1.3,
            Jy=0.9,
            Jz=1.5,
            Dm=(0.0, 0.0, 0.30),
            hz=0.25,
        )
        temps = [12.0, 35.0]
        w_grid = np.linspace(-8.0, 8.0, 121)
        ex_d = eq.exact_lehmann_dynamical_spin_correlations(
            sp_dyn,
            temps,
            omegas_meV=w_grid,
            t_max_meV_inv=3.2,
            dt_meV_inv=0.08,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=2.0,
        )
        tpq_d_cpp = eq.run_tpq_dynamical_correlations(
            sp_dyn,
            temps,
            omegas_meV=w_grid,
            t_max_meV_inv=3.2,
            dt_meV_inv=0.08,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=2.0,
            n_samples=28,
            seed=314,
            use_cpp=True,
        )
        tpq_d_py = eq.run_tpq_dynamical_correlations(
            sp_dyn,
            temps,
            omegas_meV=w_grid,
            t_max_meV_inv=3.2,
            dt_meV_inv=0.08,
            source_sites="all",
            nmr_isotope="63Cu",
            hyperfine_T_per_muB=2.0,
            n_samples=16,
            seed=314,
            use_cpp=False,
        )
        self.assertEqual(tpq_d_cpp.method_used, "tpq_realtime")
        # Detailed balance on the raw spectra relative to the exact correlator with the same (truncated) window;
        # TPQ sampling noise enters directly, so the tolerance follows the 3.5e-2 correlator tolerance below.
        self.assertLess(abs(tpq_d_cpp.detailed_balance_max_rel_error - ex_d.detailed_balance_max_rel_error), 7.0e-2)
        np.testing.assert_allclose(tpq_d_cpp.wightman_local_t, ex_d.wightman_local_t, atol=3.5e-2)
        np.testing.assert_allclose(tpq_d_py.wightman_local_t, ex_d.wightman_local_t, atol=5.5e-2)
        assert tpq_d_cpp.nmr_inv_t1_s_inv is not None and ex_d.nmr_inv_t1_s_inv is not None
        np.testing.assert_allclose(tpq_d_cpp.nmr_inv_t1_s_inv, ex_d.nmr_inv_t1_s_inv, rtol=8.0e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
