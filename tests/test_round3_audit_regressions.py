# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Round 3 Cross-Module Audit Regression Tests
===========================================
Covers all open findings remediated from the Round 3 module audit:
  - P1: `I2` (2D/3D Kitaev phase branch tracking), `I5` (square XXZ spin-flop LSWT),
    `E3` (rotation-covariant uniaxial compression), `R4` (diagonal-only INS at q=0 & off-axis warning),
    `U1` (ODMR quadrature sample_weights), `Q1` (Fortran-order convolve_sweep),
    `Q3` (scalar -inf in verification.worst), `L5`/`L6` (METTS block-count invariance & bias diagnostics).
  - P2 / Scope: `K3` (LASSO < 3 structures), `D1` (duplicate defect names), `D2` (fractional delta_atoms),
    `E2` (1D character validation), `I3` (Kitaev vortexful ground state check), `I4` (Kramers seam sorting),
    `I6` (Kitaev zero-mode parity without slogdet warnings), `R2` (large-norm matrix_expm),
    `U3` (constant recovery R^2=NaN), `L4` (GaussianOrbitalFrame orbital_unitary consistency),
    `B3` (Chebyshev PSD pre-/post-clip audit), `N2` (Pick norm_m0 lower bound),
    `G2` (substitutional lattice fixed-count hypergeometric reference).
All tests use inputs distinct from the audit scripts and obey `docs/verification_policy.md` (V1-V3).
"""

from __future__ import annotations

from dataclasses import replace
import math
import unittest
import warnings

import numpy as np

from equipoise import (
    SpinModelSpec,
    abinitio as ab,
    analytic_continuation as ac,
    charge_neutrality as cn,
    cluster_expansion as ce,
    defect_candidates as dc,
    disorder as dis,
    distribution_average as davg,
    downfolding as dfold,
    frames,
    kitaev as ki,
    kitaev3d as k3d,
    lswt,
    metts,
    mps_dynamics as md,
    odmr_uncertainty as odmr_u,
    open_system as osys,
    property_tensors as pt,
    statevector as sv,
    substitutional_lattice as sl,
    symmetry as sy,
    thermo_dynamics as td,
)
from equipoise.verification import assert_falsifiable, within, worst


def _simple_cell(el: str = "O", dims: tuple[float, float, float] = (3.2, 3.2, 9.5)) -> ab.CrystalStructure:
    z = (0.0, 0.0, 0.0)
    return ab.CrystalStructure(
        np.diag(np.array(dims, dtype=float)),
        [ab.CrystalSite(0, el, el, z, z)],
        el,
    )


class TestRound3AuditRegressions(unittest.TestCase):
    def test_i2_i3_i6_kitaev_phase_tracking_sector_match_and_zero_mode_parity(self) -> None:
        # definition (I2): dynamical_spin_correlations at fixed t must not depend on intermediate output spacing
        m2d = ki.KitaevHoneycombModel(3, 3, jx=0.9, jy=1.0, jz=1.1)
        s_coarse, _, _ = m2d.dynamical_spin_correlations(np.array([0.0, 7.5]))
        s_fine, _, _ = m2d.dynamical_spin_correlations(np.linspace(0.0, 7.5, 151))
        assert_falsifiable(
            lambda d: within(d, 1.0e-12),
            abs(s_coarse[-1] - s_fine[-1]),
            abs(s_fine[-1]),
            what="I2 2D Kitaev coarse vs fine time grid",
        )

        m3d = k3d.KitaevHyperhoneycomb3D(2, 2, 2, jx=0.95, jy=1.0, jz=1.05)
        s3_coarse, _, _ = m3d.dynamical_spin_correlations(np.array([0.0, 3.5]))
        s3_fine, _, _ = m3d.dynamical_spin_correlations(np.linspace(0.0, 3.5, 71))
        assert_falsifiable(
            lambda d: within(d, 1.0e-12),
            abs(s3_coarse[-1] - s3_fine[-1]),
            abs(s3_fine[-1]),
            what="I2 3D Kitaev coarse vs fine time grid",
        )

        # definition (I3): isotropic 2x2 torus has vortexful spin ground state -> exact check must refuse mismatch
        m2x2 = ki.KitaevHoneycombModel(2, 2)
        with self.assertRaises(ValueError):
            m2x2.exact_spin_dynamical_correlation_check([0.0])

        # definition (I6): 6x6 isotropic torus twist (1, 1) has exact Dirac zero mode -> parity sign 0.0, no warnings
        m6 = ki.KitaevHoneycombModel(6, 6)
        u_pp = m6.uniform_flux_bonds(twist=(1, 1))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            sgn_zero = m6._sector_parity_sign(u_pp)
            sgn_ns = m6._sector_parity_sign(m6.uniform_flux_bonds(twist=(1, -1)))
        self.assertEqual(sgn_zero, 0.0)
        self.assertIn(sgn_ns, (-1.0, 1.0))
        self.assertEqual(len(caught), 0)

    def test_i4_kramers_seam_sorting(self) -> None:
        # exact (I4): doublet crossing +-pi seam has width 0.12 rad centered at -pi+0.02; inner doublet has width 0.04 at 0.2
        levels = np.array([-math.pi + 0.08, 0.18, 0.22, math.pi - 0.04], dtype=np.float64)
        centers, splits = sv.kramers_doublet_splittings(levels, periodic_2pi=True)
        # analytic: centers sorted ascending -> [-pi + 0.02, 0.20], corresponding splits -> [0.12, 0.04]
        assert_falsifiable(
            lambda d: within(d, 1.0e-12),
            float(np.max(np.abs(centers - np.array([-math.pi + 0.02, 0.20])))),
            1.0,
            what="I4 Kramers doublet centers",
        )
        assert_falsifiable(
            lambda d: within(d, 1.0e-12),
            float(np.max(np.abs(splits - np.array([0.12, 0.04])))),
            0.08,
            what="I4 Kramers doublet splits paired with sorted centers",
        )

    def test_i5_square_xxz_spin_flop_lswt(self) -> None:
        # analytic (I5): S=1/2, J_xy=1.0, J_z=1.3 -> h_sf = 2*sqrt(1.3^2 - 1^2) = 1.6613 meV, h_sat = 4.6 meV.
        # Below h_sf (h=1.0): axial Neel E = -1.30; above h_sf (h=3.0): canted E = -1.0 - 9/(4*2.3) = -1.97826.
        m_lo, d_lo = lswt.build_square_neel_crystal_lswt(J_meV=1.0, Jz_meV=1.3, field_z_meV=1.0, spin_s=0.5)
        e_lo = float(m_lo.coherent_state_energy_and_molecular_field(d_lo)[0])
        assert_falsifiable(lambda v: within(abs(v - (-1.3)), 1.0e-12), e_lo, -1.0, what="I5 axial below h_sf")

        m_sf, d_sf = lswt.build_square_neel_crystal_lswt(J_meV=1.0, Jz_meV=1.3, field_z_meV=3.0, spin_s=0.5)
        e_sf = float(m_sf.coherent_state_energy_and_molecular_field(d_sf)[0])
        e_sf_ref = -1.0 - (3.0 ** 2) / (4.0 * 2.3)
        assert_falsifiable(lambda v: within(abs(v - e_sf_ref), 1.0e-12), e_sf, -1.3, what="I5 spin-flop above h_sf")

    def test_e2_e3_property_tensors_and_rotated_hydrostatic_compression(self) -> None:
        # definition (E2): zero or non-unit-modulus characters must be refused
        ops = [np.eye(3), -np.eye(3)]
        with self.assertRaises(ValueError):
            pt.property_tensor_projector(ops, ["polar"], characters=[0.0, 0.0])
        with self.assertRaises(ValueError):
            pt.property_tensor_projector(ops, ["polar"], characters=[-1.0, 1.0])

        # analytic (E3): rigid rotation R in SO(3) must preserve compressed lattice vector lengths
        ang = 0.73
        rot = np.array(
            [
                [math.cos(ang), 0.0, math.sin(ang)],
                [0.0, 1.0, 0.0],
                [-math.sin(ang), 0.0, math.cos(ang)],
            ],
            dtype=np.float64,
        )
        c0 = _simple_cell("Ti", (4.0, 4.0, 12.0))
        c1 = _simple_cell("Ti", (4.0, 4.0, 12.0))
        c1.lattice_vectors_angstrom[:] = c0.lattice_vectors_angstrom @ rot
        p0 = dfold.apply_hydrostatic_pressure_to_structure(
            c0, 8.0, linear_compressibility_ab_per_GPa=0.008, linear_compressibility_c_per_GPa=0.018
        )
        p1 = dfold.apply_hydrostatic_pressure_to_structure(
            c1, 8.0, linear_compressibility_ab_per_GPa=0.008, linear_compressibility_c_per_GPa=0.018
        )
        l0 = np.linalg.norm(p0.lattice_vectors_angstrom, axis=1)
        l1 = np.linalg.norm(p1.lattice_vectors_angstrom, axis=1)
        assert_falsifiable(
            lambda d: within(d, 1.0e-12),
            float(np.max(np.abs(l0 - l1))),
            0.5,
            what="E3 rotation covariance of uniaxial compression",
        )
        # analytic (V22-1): rotated monoclinic cell (beta = 108.8 deg) shrinks a, b by s_ab and layer spacing by s_c
        beta_rad = math.radians(108.8)
        lat_mono = np.array(
            [[5.96, 0.0, 0.0], [0.0, 10.32, 0.0], [6.01 * math.cos(beta_rad), 0.0, 6.01 * math.sin(beta_rad)]],
            dtype=np.float64,
        ) @ rot
        c_mono = ab.CrystalStructure(lat_mono, [ab.CrystalSite(0, "Ru0", "Ru", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))], "Ru")
        p_mono = dfold.apply_hydrostatic_pressure_to_structure(
            c_mono, 5.0, linear_compressibility_ab_per_GPa=0.004, linear_compressibility_c_per_GPa=0.020
        )
        s_ab_ref = (1.0 + 3.0 * 0.004 * 5.0) ** (-1.0 / 3.0)
        s_c_ref = (1.0 + 3.0 * 0.020 * 5.0) ** (-1.0 / 3.0)
        n0 = np.cross(lat_mono[0], lat_mono[1])
        n1 = np.cross(p_mono.lattice_vectors_angstrom[0], p_mono.lattice_vectors_angstrom[1])
        d0 = abs(float(lat_mono[2] @ n0)) / float(np.linalg.norm(n0))
        d1 = abs(float(p_mono.lattice_vectors_angstrom[2] @ n1)) / float(np.linalg.norm(n1))
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),
            max(
                abs(float(np.linalg.norm(p_mono.lattice_vectors_angstrom[0]) / np.linalg.norm(lat_mono[0])) - s_ab_ref),
                abs(d1 / d0 - s_c_ref),
            ),
            5.0e-3,
            what="E3/V22-1 rotated monoclinic in-plane and layer-spacing compression",
        )

    def test_r2_r4_u1_u3_open_system_ins_odmr_and_disorder(self) -> None:
        # analytic (R2): 2-state Markov generator exp(t M) = Pi + exp(-5t)(I - Pi) stays accurate at t = 1e11
        m_gen = np.array([[-2.0, 3.0], [2.0, -3.0]], dtype=np.float64)
        pi_stat = np.array([[0.6, 0.6], [0.4, 0.4]], dtype=np.float64)
        ex = osys.matrix_expm(m_gen * 1.0e11)
        assert_falsifiable(
            lambda d: within(d, 1.0e-12),
            float(np.max(np.abs(ex - pi_stat))),
            1.0e-2,
            what="R2 large-time matrix_expm stationary limit",
        )

        # analytic (R4): INS at q = 0 is (2/3) Tr S even when sqw_tensor is omitted
        sp = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=2, J=1.0, hz=0.0, boundary="open")
        dy = td.exact_lehmann_dynamical_spin_correlations(
            sp, [8.0], omegas_meV=np.linspace(-2.0, 2.0, 41), source_sites="all", q_vectors=[[0.0], [math.pi]]
        )
        ins_full = sy.compute_ins_unpolarized_cross_section(dy)
        ins_diag = sy.compute_ins_unpolarized_cross_section(replace(dy, sqw_tensor=None))
        assert_falsifiable(
            lambda d: within(d, 1.0e-12),
            float(np.max(np.abs(ins_full - ins_diag))),
            0.1,
            what="R4 diagonal-only INS matches full tensor at q=0 and axis q",
        )

        # analytic (U1): 3-point Gauss-Hermite quadrature weights are [1/6, 4/6, 1/6];
        # setting min_viable_contrast between node 2 and node 3 must give probability 1/6 (not 1/3).
        grid = np.linspace(2850.0, 2890.0, 21)
        nodes = 2.0 + 0.5 * np.array([-math.sqrt(3.0), 0.0, math.sqrt(3.0)])
        peaks = np.array(
            [
                odmr_u.evaluate_odmr_parameter_uncertainty(
                    freqs_MHz=grid,
                    base_params={"mw_rabi_MHz": float(p)},
                    sensitivity_parameters=["mw_rabi_MHz"],
                )["nominal_evaluation"]["peak_contrast"]
                for p in nodes
            ]
        )
        mid_thresh = 0.5 * (float(peaks[1]) + float(peaks[2]))
        res_u1 = odmr_u.evaluate_odmr_parameter_uncertainty(
            freqs_MHz=grid,
            distributions={"mw_rabi_MHz": {"kind": "normal", "mean": 2.0, "sigma": 0.5}},
            sensitivity_parameters=["mw_rabi_MHz"],
            method="gauss_hermite",
            n_quadrature=3,
            min_viable_contrast=mid_thresh,
        )
        prob_obs = float(res_u1["distribution_summary"]["prob_contrast_above_threshold"])
        assert_falsifiable(
            lambda v: within(abs(v - (1.0 / 6.0)), 1.0e-12),
            prob_obs,
            1.0 / 3.0,
            what="U1 Gauss-Hermite weighted threshold probability",
        )
        # Also verify sample_weights in no-distribution and Monte Carlo branches of average_callable_over_distributions
        av_empty = osys.average_callable_over_distributions(lambda p: {"v": float(p["x"])}, {"x": 1.0}, {})
        assert_falsifiable(
            lambda err: within(err, 1.0e-14),
            abs(float(np.asarray(av_empty["sample_weights"]).reshape(-1)[0]) - 1.0),
            1.0,
            what="U1 empty-distribution unit sample_weights",
        )
        av_mc = osys.average_callable_over_distributions(
            lambda p: {"v": float(p["x"]) ** 2},
            {"x": 0.0},
            {"x": {"kind": "gaussian", "mean": 0.0, "sigma": 1.0}},
            method="monte_carlo",
            n_samples=16,
            seed=7,
        )
        w_mc = np.asarray(av_mc["sample_weights"], dtype=np.float64)
        assert_falsifiable(
            lambda err: within(err, 1.0e-14),
            float(np.max(np.abs(w_mc - (1.0 / 16.0)))),
            1.0 / 16.0,
            what="U1 Monte Carlo uniform normalized sample_weights",
        )

        # definition (U3): constant recovery curve with nonzero residual must report NaN r_squared
        t_grid = np.geomspace(1.0e-3, 10.0, 30)
        fit_const = dis.fit_stretched_exponential_recovery(t_grid, np.full_like(t_grid, 0.4))
        self.assertGreater(fit_const.rms_residual, 1.0e-3)
        self.assertTrue(math.isnan(fit_const.r_squared))

    def test_q1_q3_l4_l5_l6_k3_d1_d2_b3_n2_g2(self) -> None:
        # definition (Q1): Fortran-order array in convolve_sweep matches C-order to machine precision
        xg = np.linspace(0.0, 1.0, 41)
        arr_c = np.arange(41 * 4, dtype=np.float64).reshape(41, 2, 2) + 50.0
        arr_f = np.asfortranarray(arr_c)
        yc = davg.convolve_sweep(xg, arr_c, sigma=0.12).y
        yf = davg.convolve_sweep(xg, arr_f, sigma=0.12).y
        assert_falsifiable(
            lambda d: within(d, 1.0e-12),
            float(np.max(np.abs(yc - yf))),
            1.0,
            what="Q1 Fortran-order convolve_sweep parity",
        )

        # definition (Q3): scalar -inf must never pass within(worst(...), tol), and NaN wins regardless of order
        self.assertFalse(within(worst(0.001, -math.inf), 0.01))
        self.assertFalse(within(worst(-math.inf, 0.001), 0.01))
        self.assertFalse(within(worst(np.array([0.001, -math.inf])), 0.01))
        self.assertTrue(math.isnan(worst(-math.inf, math.nan)))
        self.assertTrue(math.isnan(worst(math.nan, -math.inf)))

        # definition (L4): GaussianOrbitalFrame refuses non-unitary or inconsistent orbital_unitary
        swap = np.array([[0.0, 1.0], [1.0, 0.0]])
        with self.assertRaises(ValueError):
            frames.GaussianOrbitalFrame(2, np.eye(4), orbital_unitary=swap)
        with self.assertRaises(ValueError):
            frames.GaussianOrbitalFrame(2, np.eye(4), orbital_unitary=np.diag([1.0, 2.0]))

        # definition (L5/L6): METTS point estimates (u, C) are invariant under n_jackknife_blocks for prime n_samples=13
        sp2 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=2, J=1.0, boundary="open")
        r_b4 = metts.run_metts_thermodynamics(
            sp2, [10.0], n_samples=13, n_warmup=6, n_jackknife_blocks=4, compute_susceptibility=False, seed=17
        )
        r_b5 = metts.run_metts_thermodynamics(
            sp2, [10.0], n_samples=13, n_warmup=6, n_jackknife_blocks=5, compute_susceptibility=False, seed=17
        )
        assert_falsifiable(
            lambda d: within(d, 1.0e-14),
            abs(float(r_b4.internal_energy_per_site_meV[0]) - float(r_b5.internal_energy_per_site_meV[0])),
            1.0e-3,
            what="L5 METTS energy invariance across unequal jackknife blocks",
        )
        assert_falsifiable(
            lambda d: within(d, 1.0e-14),
            abs(float(r_b4.specific_heat_J_per_mol_K[0]) - float(r_b5.specific_heat_J_per_mol_K[0])),
            1.0e-3,
            what="L5 METTS specific heat invariance across unequal jackknife blocks",
        )
        self.assertIsNotNone(r_b4.specific_heat_bias_corrected_J_per_mol_K)
        self.assertIsNotNone(r_b4.specific_heat_jackknife_bias_J_per_mol_K)
        assert_falsifiable(
            lambda err: within(err, 1.0e-12),  # definition: C_bias_corrected == C_raw - C_jackknife_bias
            abs(
                float(r_b4.specific_heat_bias_corrected_J_per_mol_K[0])
                - (float(r_b4.specific_heat_J_per_mol_K[0]) - float(r_b4.specific_heat_jackknife_bias_J_per_mol_K[0]))
            ),
            abs(float(r_b4.specific_heat_jackknife_bias_J_per_mol_K[0])) + 1.0e-3,
            what="L6 METTS jackknife bias-corrected specific heat identity",
        )

        # definition (K3): LASSO alpha='auto' with 2 structures raises ValueError (no ZeroDivisionError)
        cs = ce.build_cluster_space(_simple_cell("O", (3.0, 3.0, 9.0)), {0: ("O", "F")}, pair_cutoff_angstrom=1.0)
        with self.assertRaises(ValueError):
            ce.fit_cluster_expansion(
                cs, [(_simple_cell("O", (3.0, 3.0, 9.0)), 1.0), (_simple_cell("F", (3.0, 3.0, 9.0)), 2.0)], method="lasso"
            )

        # definition (D1): duplicate defect names must be refused
        with self.assertRaises(ValueError):
            cn.solve_charge_neutrality(
                [cn.ChargeStateDefect("X", 1e15, {0: 0.0, 1: -0.5}), cn.ChargeStateDefect("X", 1e15, {0: 0.0, -1: 0.5})],
                band_gap_eV=2.0,
            )

        # analytic (D2): fractional delta_atoms=0.5 subtracts 0.5 * mu_A = 1.0 eV from E_f (4.0 -> 3.0 eV)
        ef_res = dc.compute_defect_formation_energies(
            bulk_energy_eV=0.0,
            vbm_eV=0.0,
            band_gap_eV=3.0,
            chemical_potentials_eV={"A": 2.0},
            charge_state_runs={0: {"total_energy_eV": 4.0, "delta_atoms": {"A": 0.5}}},
        )
        assert_falsifiable(
            lambda v: within(abs(v - 3.0), 1.0e-12),
            float(ef_res["charge_state_summary"][0]["E_f_at_vbm_eV"]),
            4.0,
            what="D2 fractional delta_atoms chemical potential term",
        )

        # analytic (N2): Pick causality audit checks norm_m0 positivity and reports spectral_mass_lower_bound
        with self.assertRaises(ValueError):
            ac.compute_pick_causality_audit(np.array([1.0, 3.0]), 1.0 / (1j * np.array([1.0, 3.0])), norm_m0=0.0)
        aud_ok = ac.compute_pick_causality_audit(np.array([1.0, 3.0]), 1.0 / (1j * np.array([1.0, 3.0])), norm_m0=1.0)
        aud_hi = ac.compute_pick_causality_audit(np.array([1.0, 3.0]), 2.0 / (1j * np.array([1.0, 3.0])), norm_m0=1.0)
        self.assertTrue(aud_ok["consistent_with_norm_m0"])
        self.assertFalse(aud_hi["consistent_with_norm_m0"])
        assert_falsifiable(
            lambda v: within(abs(v - 2.0), 1.0e-12),
            float(aud_hi["spectral_mass_lower_bound"]),
            1.0,
            what="N2 spectral mass lower bound",
        )

        # analytic (G2): exact_dopant_count=True with M=1 dopant in 3x3x3 simple cubic has fixed-count isolated frac 1.0
        lat = sl.generate_substitutional_lattice(
            _simple_cell("Al", (3.0, 3.0, 3.0)),
            (3, 3, 3),
            anion_element=None,
            concentration=1.0 / 27.0,
            exact_dopant_count=True,
            max_shell_distance_A=3.2,
            max_cluster_shell=1,
        )
        self.assertEqual(lat["fractions"]["analytical_ensemble"], "iid_bernoulli_grand_canonical")
        assert_falsifiable(
            lambda v: within(abs(v - 1.0), 1.0e-12),
            float(lat["fractions"]["single_analytical_fixed_count"]),
            float(lat["fractions"]["single_analytical"]),
            what="G2 fixed-count hypergeometric isolated fraction for M=1",
        )
        assert_falsifiable(
            lambda v: within(abs(v - 0.0), 1.0e-12),
            float(lat["shell_pair_audit"][1]["analytical_zn_fixed_count"]),
            float(lat["shell_pair_audit"][1]["analytical_zn_x"]),
            what="G2 fixed-count hypergeometric neighbor count for M=1",
        )

        # definition (B3): ZeroTMPSDynamicsResult.audit exposes raw_unclipped_sum_rule & psd_projection_weight_shift
        dyn0 = md.run_zero_t_mps_dynamical_structure_factor(
            sp2,
            q_vectors=[[0.0]],
            omegas_meV=np.linspace(-0.5, 2.5, 41),
            method="chebyshev_mps",
            n_cheb=16,
            chi_gs=8,
            chi_dyn=8,
        )
        self.assertIn("raw_unclipped_sum_rule_window_max_rel_error", dyn0.audit)
        self.assertIn("psd_projection_weight_shift_max_rel", dyn0.audit)


if __name__ == "__main__":
    unittest.main()
