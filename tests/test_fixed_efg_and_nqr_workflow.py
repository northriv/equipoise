# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq


class TestFixedEFGAndNQRWorkflow(unittest.TestCase):
    def test_fixed_frame_efg_smoothness_and_canonical_relabeling_invariance(self) -> None:
        """
        Verifies:
          1. Keeping `(x, y, z)` locked to a symmetry mirror plane (`x || [1, 0, 0]`, `z` near `[0, 0, 1]`)
             yields a smooth, continuous `eta_fixed = (V_xx - V_yy) / V_zz` across `eta = 0` without
             eigenvector discontinuities, while `canonical` relabels `V_xx <-> V_yy` cleanly at the end.
          2. For ANY real `eta_fixed in (-inf, +inf)` (including negative values and `|eta_fixed| > 1`),
             `H_Q + H_Zeeman(B)` in an arbitrary 3D magnetic field has identical eigenvalues (`< 1e-11 MHz`)
             before and after `canonicalize_quadrupole_frame`.
        """
        # Mirror-symmetric tilted EFG tensor sweeping smoothly across |V_xx| == |V_yy|
        tilt_rad = math.radians(-24.0)
        c_t, s_t = math.cos(tilt_rad), math.sin(tilt_rad)
        r_bc = np.array([[1.0, 0.0, 0.0], [0.0, c_t, -s_t], [0.0, s_t, c_t]], dtype=np.float64)

        etas_fixed = []
        r_mats = []
        vyy_axes = []
        for delta_v in (-0.04, -0.01, 0.0, +0.01, +0.04):
            v_zz = -1.60
            v_aa = 0.80 + delta_v
            v_perp = 0.80 - delta_v
            v_diag = np.diag([v_aa, v_perp, v_zz])
            v_cryst = r_bc @ v_diag @ r_bc.T
            rep = eq.analyze_efg_in_fixed_frame(
                v_cryst,
                "139La",
                unit="hartree_au",
                symmetry_axis=(1.0, 0.0, 0.0),
                z_reference_axis=(0.0, 0.0, 1.0),
                symmetry_slot="x",
                axis_labels=("a", "bc_perp", "bc_zz"),
            )
            etas_fixed.append(rep["eta_fixed"])
            r_mats.append(rep["R_fixed_so3"])
            vyy_axes.append(rep["canonical"]["canonical_to_fixed_axis_map"]["V_yy"])
            self.assertAlmostEqual(rep["tilt_from_z_ref_deg"], 24.0, places=5)
            self.assertLess(rep["off_diagonal_frobenius_norm_au"], 1.0e-12)
            self.assertGreaterEqual(rep["canonical"]["eta_Q"], 0.0)
            self.assertLessEqual(rep["canonical"]["eta_Q"], 1.0)

        # Fixed frame basis R_fixed_so3 is constant across the crossing while eta_fixed changes sign linearly!
        for r_cur in r_mats[1:]:
            self.assertLess(float(np.max(np.abs(r_cur - r_mats[0]))), 1.0e-12)
        self.assertGreater(etas_fixed[0], 0.0)
        self.assertLess(etas_fixed[-1], 0.0)
        self.assertEqual(vyy_axes[0], "bc_perp")
        self.assertEqual(vyy_axes[-1], "a")

        # Exact H_Q + H_Z spectrum invariance for arbitrary eta_fixed in (-inf, +inf)
        r_arb = eq._rodrigues_rotation_so3 if hasattr(eq, "_rodrigues_rotation_so3") else None
        ang1, ang2 = 0.43, -0.71
        r1 = np.array(
            [[math.cos(ang1), -math.sin(ang1), 0.0], [math.sin(ang1), math.cos(ang1), 0.0], [0.0, 0.0, 1.0]]
        )
        r2 = np.array(
            [[1.0, 0.0, 0.0], [0.0, math.cos(ang2), -math.sin(ang2)], [0.0, math.sin(ang2), math.cos(ang2)]]
        )
        r_fix = r1 @ r2
        b_test = (1.75, -2.30, 4.15)
        for nu_q_in in (+5.8, -4.6):
            for eta_in in (-2.4, -0.35, -0.02, 0.0, 0.02, 0.45, 1.85):
                can = eq.canonicalize_quadrupole_frame(
                    nu_q_in,
                    eta_in,
                    frame_so3=r_fix,
                    axis_labels=("u", "v", "w"),
                )
                self.assertGreaterEqual(can["eta_Q"], 0.0)
                self.assertLessEqual(can["eta_Q"], 1.0 + 1.0e-12)
                p_fixed = eq.NMRProbe("139La", nu_Q_MHz=nu_q_in, eta=eta_in, efg_rotation=r_fix)
                p_can = eq.NMRProbe(
                    "139La",
                    nu_Q_MHz=can["nu_Q_signed_MHz"],
                    eta=can["eta_Q"],
                    efg_rotation=can["R_pas_so3"],
                )
                p_ten = eq.NMRProbe("139La", nu_Q_tensor_MHz=can["nu_Q_tensor_MHz"])
                w_fix = np.linalg.eigvalsh(p_fixed.system.hamiltonian_MHz(b_ext_T=b_test))
                w_can = np.linalg.eigvalsh(p_can.system.hamiltonian_MHz(b_ext_T=b_test))
                w_ten = np.linalg.eigvalsh(p_ten.system.hamiltonian_MHz(b_ext_T=b_test))
                self.assertLess(float(np.max(np.abs(w_fix - w_can))), 1.0e-11)
                self.assertLess(float(np.max(np.abs(w_fix - w_ten))), 1.0e-11)

    def test_nmr_probe_from_efg_rescaling_and_fit_nqr_internal_field(self) -> None:
        """
        Tests `NMRProbe.from_efg(..., rescale_to_obs_freq_MHz=...)` and `fit_nqr_internal_field`
        on both `35Cl` (`I = 3/2`, matching the published `YbCl3` 4-line Zeeman-split NQR benchmark)
        and `139La` (`I = 7/2`) 3D internal-field vector recovery.
        """
        # 1. 35Cl (I = 3/2) YbCl3 Cl2 benchmark from previousNMR/sim_nqr.py (not in this repository).
        # The tensor is in arbitrary units (name `_arb`; its unaltered nu_Q would be 28.4 MHz vs the observed
        # 4.85 MHz), so only its shape (eta, axes) matters: the line position below is the rescaling itself
        # (definition check), and the fitted field / RMS values are snapshots of this code's output. The
        # independent content is the 4-line pattern and the > 5.5x discrimination of the wrong phi.
        v_cl2_arb = np.array([[16.1144, 0.0, -15.0341], [0.0, -22.2109, 0.0], [-15.0341, 0.0, 6.0965]])
        probe_cl2 = eq.NMRProbe.from_efg(
            v_cl2_arb,
            "35Cl",
            unit="1e21_V_per_m2",
            rescale_to_obs_freq_MHz=4.8455,
        )
        zf_cl2 = probe_cl2.transitions(min_freq_MHz=0.5)
        self.assertAlmostEqual(zf_cl2[0]["freq_MHz"], 4.8455, places=6)  # definition: rescaled to 4.8455 MHz

        lines_obs_cl2 = [4.70042, 4.74608, 4.95652, 4.99771]
        fit_1d = eq.fit_nqr_internal_field(
            lines_obs_cl2,
            isotope="35Cl",
            efg_or_v_tensor=v_cl2_arb,
            efg_unit="1e21_V_per_m2",
            rescale_to_obs_freq_MHz=4.8455,
            fixed_angles_deg=(90.0, 90.0),
        )
        fit_wrong_phi = eq.fit_nqr_internal_field(
            lines_obs_cl2,
            isotope="35Cl",
            efg_or_v_tensor=v_cl2_arb,
            efg_unit="1e21_V_per_m2",
            rescale_to_obs_freq_MHz=4.8455,
            fixed_angles_deg=(90.0, 0.0),
        )
        # Experimental 0.44 K centroid (4.8502 MHz) is +4.7 kHz above the higher-T 4.8455 MHz reference,
        # giving exact minimum RMS = 0.00619 MHz at phi = 90 deg vs 0.03837 MHz (> 6x worse) at phi = 0 deg
        self.assertLess(fit_1d["rms_freq_error_MHz"], 0.007)  # snapshot: 0.00619 MHz
        self.assertGreater(fit_wrong_phi["rms_freq_error_MHz"], 5.5 * fit_1d["rms_freq_error_MHz"])
        self.assertAlmostEqual(fit_1d["field_T"], 0.02374, delta=1.5e-3)  # snapshot: this code's fit, 0.023736 T

        # 2. Exact synthetic 3D (B, theta, phi) inversion on I = 3/2 with finite asymmetry eta = 0.42
        probe_syn = eq.NMRProbe("35Cl", nu_Q_MHz=5.20, eta=0.42)
        b_true_pas = 0.085 * np.array(
            [
                math.sin(math.radians(62.0)) * math.cos(math.radians(35.0)),
                math.sin(math.radians(62.0)) * math.sin(math.radians(35.0)),
                math.cos(math.radians(62.0)),
            ]
        )
        trs_syn = [
            tr["freq_MHz"]
            for tr in probe_syn.transitions(b_int_T=b_true_pas, min_freq_MHz=2.0)
            if tr["intensity"] > 0.05
        ]
        self.assertEqual(len(trs_syn), 4)
        inv_3d = eq.fit_nqr_internal_field(
            trs_syn,
            isotope="35Cl",
            nu_Q_MHz=5.20,
            eta_fixed=0.42,
            field_bounds_T=(0.0, 0.4),
            n_angle_starts=36,
        )
        self.assertAlmostEqual(inv_3d["field_T"], 0.085, delta=1.5e-3)
        self.assertLess(inv_3d["rms_freq_error_MHz"], 5.0e-4)

    def test_empirical_kernel_extraction_and_distributed_nqr_spectrum_projection(self) -> None:
        """
        Tests `extract_empirical_lineshape_kernel`, `simulate_nqr_internal_field_spectrum` (with
        multi-component bimodal fields, field spread, fixed-frame `eta` spread across 0, and `f^2`
        branch weighting), and `fit_spectrum_scale_and_baseline`.
        """
        f_ref = np.linspace(17.2, 18.4, 1201)
        f0 = 17.842
        gamma_hwhm = 0.035
        raw_ref = 1.25 + (8.0 * (gamma_hwhm / math.pi) / ((f_ref - f0) ** 2 + gamma_hwhm ** 2))
        kern = eq.extract_empirical_lineshape_kernel(
            f_ref,
            raw_ref,
            peak_window_MHz=(17.5, 18.2),
            baseline_half_offset_MHz=(0.35, 0.55),
            width_stretch=1.1,
            grid_step_MHz=0.001,
        )
        self.assertAlmostEqual(kern["peak_center_MHz"], f0, delta=1.0e-3)
        area_k = float(np.sum(kern["kernel_density_per_MHz"]) * kern["grid_step_MHz"])
        self.assertAlmostEqual(area_k, 1.0, places=6)

        f_2nuq = np.linspace(10.6, 12.1, 601)
        sim = eq.simulate_nqr_internal_field_spectrum(
            f_2nuq,
            isotope="139La",
            gamma_MHz_per_T=6.0146,
            nu_Q_MHz=5.953,
            eta_fixed=-0.03,  # negative fixed-frame eta => V_yy = x!
            components=[(0.5, (0.0, 0.0, 0.0)), (0.5, (0.195, 0.0, 0.0))],
            field_spread_sigma=0.05,
            n_field_quadrature=11,
            eta_sigma=0.015,
            n_eta_quadrature=7,
            frequency_exponent=2.0,
            empirical_kernel=kern,
        )
        self.assertEqual(sim["canonical_efg"]["canonical_to_fixed_axis_map"]["V_yy"], "x")
        self.assertAlmostEqual(sim["canonical_efg"]["eta_Q"], 0.03, places=6)

        y_target = 3.4 * sim["intensity"] + 0.42
        proj = eq.fit_spectrum_scale_and_baseline(
            f_2nuq,
            y_target,
            sim["intensity"],
            fit_window_MHz=(10.7, 12.05),
            baseline_order=0,
        )
        self.assertAlmostEqual(proj["scale"], 3.4, places=8)
        self.assertAlmostEqual(proj["baseline_coeffs"][0], 0.42, places=8)
        self.assertLess(proj["rms_over_peak_height"], 1.0e-10)

        # Broad Lorentzian wing > 2.5 MHz outside the evaluation grid is retained without stick truncation
        f_wing = np.linspace(22.0, 23.0, 11)
        sim_wing = eq.simulate_nqr_internal_field_spectrum(
            f_wing,
            isotope="139La",
            nu_Q_MHz=6.0,
            eta_fixed=0.0,
            fwhm_MHz=2.0,
        )
        self.assertGreaterEqual(sim_wing["stick_freqs_MHz"].size, 3)
        self.assertTrue(np.all(sim_wing["intensity"] > 0.0))

    def test_fit_nmr_t1_lognormal_distribution_and_t2_birge_stretched_decay(self) -> None:
        """
        Tests `fit_nmr_t1_recovery` (16-point Gauss-Hermite log-normal `1/T_1` rate distribution on
        exact `I = 7/2` `3 nu_Q` Redfield normal modes) and `fit_nmr_t2_decay` (stretched exponential
        and multi-repeat Birge-ratio error inflation).
        """
        # Zero-field I = 7/2 NQR has 4 Kramers doublets => 3 non-zero normal modes (3, 10, 21)/T_1;
        # High-field I = 7/2 central NMR has 8 non-degenerate levels => 4 odd modes (1, 6, 15, 28)/T_1.
        sys_la_zf = eq.LocalSpinResonanceSystem(3.5, mode="nmr", nu_Q_MHz=6.0, eta=0.0)
        modes_3nuq = sys_la_zf.spin_lattice_relaxation_modes(target_freq_MHz=18.0)["modes"]
        self.assertEqual(len(modes_3nuq), 3)
        np.testing.assert_allclose(
            [m["rate_multiplier"] for m in modes_3nuq],
            [3.0, 10.0, 21.0],
            atol=1.0e-8,
        )
        sys_la_hf = eq.LocalSpinResonanceSystem(3.5, mode="nmr", gamma_MHz_per_T=6.0146, nu_Q_MHz=0.5, eta=0.0)
        modes_hf = sys_la_hf.spin_lattice_relaxation_modes(
            b_ext_T=(0.0, 0.0, 10.0), level_low=3, level_high=4
        )["modes"]
        self.assertEqual(len(modes_hf), 4)
        np.testing.assert_allclose(
            [m["rate_multiplier"] for m in modes_hf],
            [1.0, 6.0, 15.0, 28.0],
            atol=1.0e-3,
        )

        delays = np.geomspace(1.0e-4, 2.0, 42)
        true_w0 = 12.5  # T_1 = 0.080 s
        true_sigma = 0.45
        g_true = eq.evaluate_t1_recovery_master_curve(
            delays * true_w0,
            modes_3nuq,
            lognormal_sigma=true_sigma,
        )
        y_rec = 100.0 - 92.0 * g_true

        fit_t1 = eq.fit_nmr_t1_recovery(
            delays,
            y_rec,
            isotope="139La",
            resonance_type="nqr_3nuQ",
            fit_lognormal_sigma=True,
        )
        self.assertAlmostEqual(fit_t1["rate_1_over_T1_s_inv"], true_w0, delta=0.25)
        self.assertAlmostEqual(fit_t1["lognormal_sigma"], true_sigma, delta=0.04)
        self.assertAlmostEqual(fit_t1["M_inf"], 100.0, delta=0.1)

        # T2 stretched exponential + multi-repeat Birge ratio check
        tau2 = np.linspace(0.08, 8.0, 40)
        y_t2_a = 50.0 * np.exp(-((tau2 / 2.4) ** 1.35))
        fit_t2_single = eq.fit_nmr_t2_decay(tau2, y_t2_a)
        self.assertAlmostEqual(fit_t2_single["stretched_T2"], 2.4, delta=0.05)
        self.assertAlmostEqual(fit_t2_single["stretched_beta"], 1.35, delta=0.03)

        # Two disagreeing single-exp repeats => Birge ratio > 1.0
        r1 = (tau2, 40.0 * np.exp(-tau2 / 1.5))
        r2 = (tau2, 45.0 * np.exp(-tau2 / 3.0))
        fit_t2_comb = eq.fit_nmr_t2_decay([r1, r2])
        self.assertEqual(fit_t2_comb["n_repeats"], 2)
        self.assertGreater(fit_t2_comb["birge_ratio"], 2.0)

    def test_mcif_axial_vector_expansion_and_neutral_cell_dipole_convergence(self) -> None:
        """
        Tests Shubnikov `.mcif` axial-vector symmetry expansion (`m' = theta * det(R) * R m`),
        neutral-cell lattice point-dipole field convergence, and two-pathway hyperfine separation.
        """
        mcif_txt = """
data_synthetic_afm
_cell_length_a    5.0000
_cell_length_b    5.2000
_cell_length_c    10.0000
_cell_angle_alpha 90
_cell_angle_beta  90
_cell_angle_gamma 90

loop_
_space_group_symop_magn_operation.id
_space_group_symop_magn_operation.xyz
1 x,y,z,+1
2 -x,y,z,+1

loop_
_space_group_symop_magn_centering.id
_space_group_symop_magn_centering.xyz
1 x,y,z,+1
2 x,y+1/2,z+1/2,-1

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
M1 Mn 0.0000 0.1000 0.2000
L1 La 0.0000 0.1000 0.4500

loop_
_atom_site_moment.label
_atom_site_moment.crystalaxis_x
_atom_site_moment.crystalaxis_y
_atom_site_moment.crystalaxis_z
M1 1.20 0.35 0.00
"""
        parsed = eq.parse_mcif_magnetic_structure(mcif_txt)
        # Note: M1 lies on x = 0 mirror plane `-x, y, z, +1`!
        # Under mirror m_x (det = -1, theta = +1): axial vector m_x is PRESERVED (+1.20), while m_y FLIPS (+0.35 -> -0.35 => averages to 0 on mirror plane!)
        self.assertEqual(len(parsed["structure"].sites), 4)
        self.assertTrue(parsed["is_antiferromagnetic_compensated"])
        self.assertGreater(parsed["max_symmetry_moment_inconsistency_muB"], 0.3)
        m_cart = parsed["site_moments_cart_muB"]
        # The two M1 sites have m = (+1.20, 0, 0) and (-1.20, 0, 0)
        self.assertAlmostEqual(abs(float(m_cart[0, 0])), 1.20, places=6)
        self.assertAlmostEqual(float(m_cart[0, 0] + m_cart[1, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(m_cart[0, 1]), 0.0, places=6)

        dip_cell = eq.compute_lattice_point_dipole_field(
            parsed["structure"],
            m_cart,
            target_site_indices=[2, 3],
            cutoff_radius_angstrom=50.0,
            summation_mode="magnetic_cell",
            verify_half_cutoff=True,
        )
        dip_sph = eq.compute_lattice_point_dipole_field(
            parsed["structure"],
            m_cart,
            target_site_indices=[2, 3],
            cutoff_radius_angstrom=50.0,
            summation_mode="spherical_site",
            verify_half_cutoff=True,
        )
        self.assertLess(dip_cell["max_half_cutoff_diff_T"], 1.0e-3)
        self.assertLess(dip_sph["max_half_cutoff_diff_T"], 1.0e-3)
        self.assertGreater(float(dip_sph["dipole_field_magnitudes_T"][0]), 0.01)
        # Euclidean site-centered sphere preserves Shubnikov anti-translation B(site 0) == -B(site 1) to machine precision
        np.testing.assert_allclose(
            dip_sph["dipole_fields_cart_T"][0],
            -dip_sph["dipole_fields_cart_T"][1],
            atol=1.0e-12,
        )
        # Neutral magnetic-cell summation and pointwise spherical summation converge to the same limit
        # (differing only by the O(1/R_cut) broken-cell boundary layer ~9e-5 T at R_cut = 50 A)
        np.testing.assert_allclose(
            dip_cell["dipole_fields_cart_T"],
            dip_sph["dipole_fields_cart_T"],
            atol=1.5e-4,
        )

        # Two-pathway hyperfine decomposition round-trip
        a1_true = np.diag([-0.40, -0.38, -0.42])
        a2_true = np.array([[2.80, 0.0, 0.0], [0.0, 2.82, -0.07], [0.0, -0.07, 3.10]])
        m1, m2 = 1.40, 1.25
        b_pp = m1 * a1_true + m2 * a2_true
        b_pm = m1 * a1_true - m2 * a2_true
        dec = eq.decompose_two_pathway_hyperfine_tensors(
            b_pp,
            b_pm,
            moment_pathway_1_muB=m1,
            moment_pathway_2_muB=m2,
        )
        np.testing.assert_allclose(dec["pathway_1"]["A_total_tensor_T_per_muB"], a1_true, atol=1.0e-12)
        np.testing.assert_allclose(dec["pathway_2"]["A_total_tensor_T_per_muB"], a2_true, atol=1.0e-12)

    def test_parse_qe_pw_output_bfgs_end_line_is_not_convergence(self) -> None:
        """
        QE prints `End of BFGS Geometry Optimization` after a converged, a failed and an `nstep`-exhausted BFGS
        (`Modules/bfgs_module.f90`, `terminate_bfgs`); only `bfgs converged in ...` marks convergence.
        """
        head = """
     Total force =     0.015000
     number of bfgs steps    =   1
ATOMIC_POSITIONS (crystal)
La   0.00000000   0.00000000   0.00000000
O    0.50000000   0.50000000   0.25000000
"""
        endings = {
            "converged": (
                "\n     bfgs converged in   2 scf cycles and   1 bfgs steps\n"
                "     (criteria: energy <  1.0E-04 Ry, force <  1.0E-03 Ry/Bohr)\n\n"
                "     End of BFGS Geometry Optimization\n"
            ),
            "failed": (
                "\n     bfgs failed after  12 scf cycles and  11 bfgs steps, convergence not achieved\n"
                "     (criteria: energy <  1.0E-04 Ry, force <  1.0E-03 Ry/Bohr)\n\n"
                "     End of BFGS Geometry Optimization\n"
            ),
            "max_steps": (
                "\n     The maximum number of steps has been reached.\n\n"
                "     End of BFGS Geometry Optimization\n"
            ),
        }
        expected = {
            "converged": (True, False, False),
            "failed": (False, True, False),
            "max_steps": (False, False, True),
        }
        for name, tail in endings.items():
            with self.subTest(name):
                p = eq.parse_qe_pw_output(head + tail)
                self.assertEqual(
                    (p["bfgs_converged"], p["bfgs_failed"], p["bfgs_max_steps_reached"]),
                    expected[name],
                )
        scf_only = eq.parse_qe_pw_output("     convergence has been achieved in  19 iterations\n")
        self.assertFalse(scf_only["bfgs_converged"])
        self.assertFalse(scf_only["bfgs_failed"])
        self.assertFalse(scf_only["bfgs_max_steps_reached"])

    def test_export_qe_gipaw_input_pw_output_parser_and_empty_f_nbnd_preflight(self) -> None:
        """
        Tests `export_qe_gipaw_input` (with split magnetic sublattice tags), `parse_qe_pw_output`
        (SCF + HUBBARD + BFGS relaxed coordinates), and `preflight_qe_gipaw_calculation` empty-`4f`
        `nbnd` warning detection.
        """
        pw_sample = """&CONTROL
  calculation = 'scf'
/
ATOMIC_SPECIES
  La   138.905  La.UPF
  TM1   58.693  Ni.UPF
  TM2   58.693  Ni.UPF
  O     15.999  O.UPF
CELL_PARAMETERS (angstrom)
  4.0 0.0 0.0
  0.0 4.0 0.0
  0.0 0.0 8.0
"""
        gip_efg = eq.export_qe_gipaw_input(
            "test_run",
            job="efg",
            pw_input_text=pw_sample,
            isotope_overrides={"TM1": "61Ni", "TM2": "61Ni"},
            quadrupole_barn_overrides={"La": 0.200},
        )
        self.assertIn("q_efg(1) = 20.000000", gip_efg)
        self.assertIn("q_efg(2) = 16.200000", gip_efg)
        self.assertIn("q_efg(3) = 16.200000", gip_efg)
        self.assertIn("q_efg(4) = -2.558000", gip_efg)

        gip_hfi = eq.export_qe_gipaw_input(
            "test_run",
            job="hyperfine",
            pw_input_text=pw_sample,
            isotope_overrides={"TM1": "61Ni", "TM2": "61Ni"},
        )
        self.assertIn("hfi_nuclear_g_factor(1)", gip_hfi)
        self.assertIn("hfi_nuclear_g_factor(4)", gip_hfi)

        base_s = eq.CrystalStructure(
            np.diag([4.0, 4.0, 8.0]),
            [
                eq.CrystalSite(0, "La1", "La", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                eq.CrystalSite(1, "O1", "O", (0.5, 0.5, 0.24), (2.0, 2.0, 1.92)),
            ],
            formula="LaO",
        )
        pw_out_sample = """
     number of k points=    24
     negative rho (up, down):  0.000E+00 0.000E+00
     atom:    1    charge:   10.5000    magn:    0.0120
     atom:    2    charge:    5.8000    magn:   -0.0120
     atom    1   Tr[ns(na)] (up, down, total) =   4.50000  3.10000  7.60000
     convergence has been achieved in  19 iterations
!    total energy              =    -214.55012000 Ry
     estimated scf accuracy    <       6.2E-08 Ry
     the Fermi energy is    11.4250 ev
     total magnetization       =     0.00 Bohr mag/cell
     absolute magnetization    =     1.40 Bohr mag/cell
     Total force =     0.015000
     number of bfgs steps    =   1
ATOMIC_POSITIONS (crystal)
La   0.00000000   0.00000000   0.00000000
O    0.50000000   0.50000000   0.25000000

     Total force =     0.000420

     bfgs converged in   2 scf cycles and   1 bfgs steps
     (criteria: energy <  1.0E-04 Ry, force <  1.0E-03 Ry/Bohr)

     End of BFGS Geometry Optimization
"""
        parsed_pw = eq.parse_qe_pw_output(pw_out_sample, base_structure=base_s)
        self.assertTrue(parsed_pw["scf_converged"])
        self.assertEqual(parsed_pw["scf_iterations"], 19)
        self.assertAlmostEqual(parsed_pw["total_energy_ry"], -214.55012, places=5)
        self.assertAlmostEqual(parsed_pw["hubbard_occupations"][1]["moment_muB"], 1.40, places=4)
        self.assertTrue(parsed_pw["bfgs_converged"])
        self.assertAlmostEqual(parsed_pw["max_displacement_angstrom"], 0.08, places=5)

        # Synthetic UPF v2 PAW with empty 4F orbital on La
        upf_la_4f = """<UPF version="2.0.1">
<PP_HEADER element="La" pseudo_type="PAW" is_paw="T" has_gipaw="T" z_valence="11.0" wfc_cutoff="45.0" rho_cutoff="360.0" mesh_size="4"/>
<PP_R>0.5 1.0 1.5 2.0</PP_R>
<PP_CHI.1 label="5D" l="2" cutoff_radius="1.9"/>
<PP_CHI.2 label="4F" l="3" cutoff_radius="1.8"/>
<PP_GIPAW><PP_GIPAW_CORE_ORBITAL/><PP_GIPAW_ORBITAL.1 label="4F" cutoff_radius="1.8"/></PP_GIPAW>
</UPF>"""
        upf_o = """<UPF version="2.0.1">
<PP_HEADER element="O" pseudo_type="PAW" is_paw="T" has_gipaw="T" z_valence="6.0" wfc_cutoff="48.0" rho_cutoff="384.0" mesh_size="4"/>
<PP_R>0.5 1.0 1.5 2.0</PP_R>
<PP_CHI.1 label="2P" l="1" cutoff_radius="1.4"/>
<PP_GIPAW><PP_GIPAW_CORE_ORBITAL/><PP_GIPAW_ORBITAL.1 label="2P" cutoff_radius="1.4"/></PP_GIPAW>
</UPF>"""
        pf = eq.preflight_qe_gipaw_calculation(
            base_s,
            upf_files={"La": upf_la_4f, "O": upf_o},
            ecutwfc_ry=60.0,
            ecutrho_ry=480.0,
            nbnd=11,  # 17 electrons -> 9 occupied + 7 empty 4f = 16 => nbnd=11 cuts inside 4f!
        )
        self.assertTrue(pf["passed"])
        self.assertTrue(pf["upf_reports"]["La"]["has_f_channel"])
        self.assertGreaterEqual(pf["recommended_nbnd"], 9 + 7 + 4)
        self.assertTrue(any("nbnd_cuts_empty_f_resonance_manifold" in w for w in pf["warnings"]))

    def test_nqr_gaussian_spread_remains_smooth_without_comb_oscillation(self) -> None:
        freqs = np.linspace(5.0, 9.0, 401)
        ref = eq.simulate_nqr_internal_field_spectrum(
            freqs,
            nu_Q_MHz=6.25,
            eta_fixed=0.22,
            b_int_T=(0.0, 0.0, 0.12),
            isotope="63Cu",
            fwhm_MHz=0.12,
            field_spread_sigma=0.18,
            n_field_quadrature=201,
            eta_sigma=0.08,
            n_eta_quadrature=201,
        )
        default_q = eq.simulate_nqr_internal_field_spectrum(
            freqs,
            nu_Q_MHz=6.25,
            eta_fixed=0.22,
            b_int_T=(0.0, 0.0, 0.12),
            isotope="63Cu",
            fwhm_MHz=0.12,
            field_spread_sigma=0.18,
            eta_sigma=0.08,
        )
        self.assertGreater(float(np.linalg.norm(ref["intensity"])), 0.0)
        rel_l2 = float(np.linalg.norm(default_q["intensity"] - ref["intensity"])) / float(np.linalg.norm(ref["intensity"]))
        self.assertLess(rel_l2, 0.02)


if __name__ == "__main__":
    unittest.main()
