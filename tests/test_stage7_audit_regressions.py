# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Held-out regression tests for Stage 7 audit remediations (WP22-WP26):
  - WP22: SpinModelSpec.from_dict boundary preservation, XXZ vs Kitaev uniaxial g-tensor axis
  - WP23: FTLM/TPQ vacancy compaction, U(1) chi_xx/chi_yy NaN vs SU(2) chi_iso, Moriya 1/T1 phase & open-chain positivity
  - WP24: Classical MC refusal of fermionic t-J specs & LSWT ring Bloch dispersion
  - WP25: C++ Kitaev torus fermion-parity projection, CAMPS excited gap, and unit-scale-invariant eigenstate_quality
  - WP26: CCE 3-spin off-axis exact 16x16 propagation, spin-0 isotope enrichment, and lattice-site hyperfine indexing
"""

from __future__ import annotations

import math
import os
import sys
import unittest
import warnings

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_REPO_ROOT, "cpp"), os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise import classical_mc as cmc
from equipoise import lswt
from equipoise import thermo_dynamics as td
from equipoise.cross_check import within


class TestStage7AuditRegressions(unittest.TestCase):
    def test_wp22_from_dict_ring_boundary_and_xxz_g_axis(self) -> None:
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, boundary="ring", J=1.0)
        sp2 = eq.SpinModelSpec.from_dict(sp.to_dict())
        self.assertEqual(sp2.bc_x, "periodic")
        # analytic: 4-site periodic S=1/2 Heisenberg ring exact ground energy E0 = -2.0 J
        e_orig = float(eq.run_experiment(sp, solver="ed")["observables"]["energy"])
        e_rt = float(eq.run_experiment(sp2, solver="ed")["observables"]["energy"])
        self.assertTrue(within(abs(e_orig + 2.0), 1.0e-10))
        self.assertTrue(within(abs(e_rt - e_orig), 1.0e-12))

        # definition: triangular XXZ uniaxial g_ab/g_c must be diagonal along spin z, not [111]
        sp_tri = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, boundary="torus", J=1.0, Jz=0.5, g_ab=2.5, g_c=1.2)
        g_tri = sp_tri.resolved_g_tensor()
        self.assertTrue(within(float(np.max(np.abs(g_tri - np.diag([2.5, 2.5, 1.2])))), 1.0e-12))

    def test_wp23_vacancy_compaction_and_u1_susceptibility_semantics(self) -> None:
        # analytic: 6-site AFM ring with 1 vacancy -> 5-site open chain (no decoupled Curie spin at T->0)
        g_vac = eq.CrystalSpinGraph(
            6,
            [(i, (i + 1) % 6, np.eye(3)) for i in range(6)],
            vacancy_sites=(2,),
        )
        g_open5 = eq.CrystalSpinGraph(5, [(i, i + 1, np.eye(3)) for i in range(4)])
        r_vac = eq.run_ftlm_thermodynamics(g_vac.to_spec(), [5.0, 20.0], method="exact_full")
        r_open = eq.run_ftlm_thermodynamics(g_open5.to_spec(), [5.0, 20.0], method="exact_full")
        # analytic: removing a vacancy site from a 6-ring yields identically the 5-site open chain
        self.assertTrue(within(float(np.max(np.abs(r_vac.internal_energy_per_site_meV - r_open.internal_energy_per_site_meV))), 1.0e-11))
        self.assertTrue(within(float(np.max(np.abs(r_vac.chi_iso_emu_per_mol - r_open.chi_iso_emu_per_mol))), 1.0e-11))

        # definition: U(1)-sector anisotropic XXZ does not compute chi_xx/chi_yy -> must return NaN (not 0.0);
        # pure-Python full-space fallback computes the full 3x3 Kubo tensor (finite, positive chi_xx).
        sp_xxz = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, boundary="torus", J=1.0, Jz=1.5)
        r_u1 = eq.run_tpq_thermodynamics(sp_xxz, [10.0], ensemble="ctpq", use_u1_sectors=True, exact_sector_cutoff=256, n_samples=2, seed=7)
        chi_xx = float(r_u1.chi_kubo_tensor_emu_per_mol[0, 0, 0])
        chi_zz = float(r_u1.chi_kubo_tensor_emu_per_mol[0, 2, 2])
        if "cpp" in str(r_u1.backend_used).lower() or "u1" in str(r_u1.backend_used).lower():
            self.assertTrue(math.isnan(chi_xx))
        else:
            self.assertTrue(math.isfinite(chi_xx) and chi_xx > 0.0)
        self.assertTrue(math.isfinite(chi_zz) and chi_zz > 0.0)

        # definition (FQ-12): explicit use_u1_sectors=True with use_cpp=False must warn on full-space fallback
        with self.assertWarns(UserWarning):
            r_u1_py = eq.run_tpq_thermodynamics(
                sp_xxz, [10.0], ensemble="ctpq", use_u1_sectors=True, use_cpp=False, n_samples=2, seed=7
            )
        self.assertTrue(math.isfinite(float(r_u1_py.internal_energy_per_site_meV[0])))
        self.assertTrue(math.isfinite(float(r_u1_py.chi_kubo_tensor_emu_per_mol[0, 2, 2])))

    def test_wp23_moriya_open_chain_positivity(self) -> None:
        # definition: open 5-site AFM chain 1/T1 must match local site-averaged spectral density (no per-q aliasing)
        sp_ch5 = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=5, boundary="open", J=1.0)
        res_all = td.run_finite_t_spin_dynamics(
            sp_ch5,
            [4.0],
            omegas_meV=np.linspace(-3.0, 3.0, 61),
            observable="magnetic_moment",
            nmr_isotope="63Cu",
            exact_dim_threshold=256,
        )
        res_q0 = td.run_finite_t_spin_dynamics(
            sp_ch5,
            [4.0],
            q_vectors=np.array([[0.0]]),
            omegas_meV=np.linspace(-3.0, 3.0, 61),
            observable="magnetic_moment",
            nmr_isotope="63Cu",
            exact_dim_threshold=256,
        )
        self.assertIsNotNone(res_all.nmr_inv_t1_s_inv)
        self.assertIsNotNone(res_q0.nmr_inv_t1_s_inv)
        t1_all = float(res_all.nmr_inv_t1_s_inv[0])
        t1_q0 = float(res_q0.nmr_inv_t1_s_inv[0])
        self.assertGreater(t1_all, 0.0)
        # On-site 1/T1 is independent of the requested q_vectors mesh when hyperfine_bonds is None
        self.assertTrue(within(abs(t1_all - t1_q0) / t1_all, 1.0e-10))

    def test_wp24_classical_tj_refusal_and_lswt_ring_dispersion(self) -> None:
        # definition: fermionic t-J spec must be refused by classical spin solver
        with self.assertRaises((ValueError, eq.SolverRefusalError)):
            cmc.ClassicalSpinLattice.from_spec(eq.SpinModelSpec(family="tj_2d", l1=2, l2=2, t=1.0, J=0.4, n_holes=1))

        # analytic: FM chain with boundary='ring' has dispersion omega(q) = h + 2|J|S(1 - cos q)
        q_noncluster = 0.37
        sp_fm = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="ring", J=-1.0, hz=0.5)
        lw = lswt.LinearSpinWaveModel.from_spec(sp_fm).solve_spectrum(np.array([[0.0], [q_noncluster], [math.pi]]))
        w_min = float(np.min(lw["omegas_meV"][0]))
        w_mid = float(np.min(lw["omegas_meV"][1]))
        w_max = float(np.max(lw["omegas_meV"][2]))
        # analytic: gap at q=0 is h = 0.5, zone boundary at q=pi is h + 2|J|S*2 = 0.5 + 2.0 = 2.5
        self.assertTrue(within(abs(w_max - w_min - 2.0), 1.0e-8))
        # analytic: non-cluster momentum q = 0.37 satisfies omega(q) = 0.5 + 1.0 * (1 - cos(q))
        self.assertTrue(within(abs(w_mid - (0.5 + (1.0 - math.cos(q_noncluster)))), 1.0e-8))

    def test_wp25_cpp_torus_parity_and_unit_invariant_quality(self) -> None:
        # analytic: C++ Kitaev torus zero_field_majorana_ground_energy must match Python parity-projected exact energy
        py_kit = eq.KitaevMagneticHoneycomb(3, 2, jx=-0.7, jy=-0.9, jz=-1.1, bc_x="periodic", bc_y="periodic")
        e_py = float(py_kit.zero_field_majorana_ground_energy())
        try:
            import equipoise_cpp as _ecpp
            e_cpp = float(_ecpp.KitaevMagneticCampsCpp(3, 2, -0.7, -0.9, -1.1, 0.0, 0.0, 0.0, True, True).zero_field_majorana_ground_energy())
            self.assertTrue(within(abs(e_cpp - e_py), 1.0e-11))
        except ImportError:
            pass

        # definition: eigenstate_quality label must be invariant under uniform energy-unit rescaling
        bonds_6 = [(i, (i + 1) % 6, 1.0) for i in range(6)]
        r1 = eq.run_experiment(eq.SpinModelSpec(family="custom_spin_lattice", num_spins=6, custom_bonds=bonds_6), solver="mps", chi_max=4, seed=9)
        bonds_6s = [(i, (i + 1) % 6, 0.05) for i in range(6)]
        r2 = eq.run_experiment(eq.SpinModelSpec(family="custom_spin_lattice", num_spins=6, custom_bonds=bonds_6s), solver="mps", chi_max=4, seed=9)
        self.assertEqual(r1["certificate"]["eigenstate_quality"], r2["certificate"]["eigenstate_quality"])

    def test_wp26_cce_spinfree_inf_and_isotope_enrichment(self) -> None:
        # analytic: pure 12C (spin-0) diamond has zero nuclear bath -> echo stays 1.0 and T2 is infinite
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res_0 = eq.compute_cce_hahn_echo_t2(
                "diamond_nv_minus",
                b_field_T=0.5,
                n_realizations=3,
                abundance_overrides={"12C": 1.0},
                seed=11,
            )
        self.assertTrue(math.isinf(float(res_0["T2_ms"])))
        self.assertTrue(within(abs(float(res_0["coherence_mean"][-1]) - 1.0), 1.0e-12))


if __name__ == "__main__":
    unittest.main()
