# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification suite for Stage-5 experimental forward probes:
  - Kubo Finite-Temperature Lanczos Method (`equipoise.ftlm`) with exact low-eigenstate deflation
    and Leave-One-Out Jackknife 1-sigma uncertainties,
  - Generalized local-spin magnetic resonance (`equipoise.resonance`: `NMRProbe`, `ESRProbe`,
    `ODMRProbe`, Redfield `T_1` normal modes, Moriya & NV evanescent `1 / T_1` form factors),
  - End-to-end 5-stage `single_ion -> project -> exchange -> lattice -> observe` pipeline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

if "equipoise" in sys.modules and getattr(sys.modules["equipoise"], "__file__", None) is None:
    del sys.modules["equipoise"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import equipoise as eq
from equipoise.units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL,
    KB_MEV_PER_K,
    MUB_GHZ_PER_T,
    R_GAS_J_PER_MOL_K,
)


class TestFTLMAndResonanceProbes(unittest.TestCase):
    def test_kubo_ftlm_vs_exact_full_on_noncommuting_jkgamma_and_spin1(self) -> None:
        """
        Verifies:
          1. On frustrated `[H, M_a] != 0` `jkgamma_j3` (2x2 torus, P=8) and Spin-1 large-D
             (`L=6`, `D_aniso = 2.5 meV`), low-T Kubo `chi_{ab}(T)` stays finite (no false `1/T`
             equal-time variance divergence) and Haar-deflated `method='ftlm'` matches
             `method='exact_full'` to machine/Krylov precision at low T and within Jackknife
             error bars across intermediate & high T.
          2. High-T magnetic entropy approaches `R ln(2)` and `R ln(3)`, and high-T `T * chi_iso`
             matches the anisotropic Curie constant.
        """
        temps = [0.4, 2.0, 15.0, 60.0, 600.0]

        # (A) Frustrated anisotropic J-K-Gamma honeycomb (2x2 torus, P = 8, dim = 256)
        sp_jkg = eq.SpinModelSpec(
            family="jkgamma_j3",
            l1=2,
            l2=2,
            boundary="torus",
            J=-1.0,
            K=6.0,
            Gamma=2.5,
            g_ab=2.3,
            g_c=1.4,
        )
        ex_jkg = eq.run_ftlm_thermodynamics(sp_jkg, temps, method="exact_full")
        ft_jkg = eq.run_ftlm_thermodynamics(
            sp_jkg, temps, method="ftlm", n_samples=24, n_krylov=45, n_deflate=8, seed=42
        )

        # Low-T deflated regime (0.4 K, 2.0 K): deterministic 6-digit agreement
        self.assertAlmostEqual(
            float(ft_jkg.chi_iso_emu_per_mol[0]),
            float(ex_jkg.chi_iso_emu_per_mol[0]),
            places=5,
        )
        self.assertAlmostEqual(
            float(ft_jkg.chi_iso_emu_per_mol[1]),
            float(ex_jkg.chi_iso_emu_per_mol[1]),
            places=5,
        )

        # Intermediate & high-T statistical consistency within 3.5 Jackknife sigma + tiny floor
        for idx in (2, 3, 4):
            diff_chi = abs(float(ft_jkg.chi_iso_emu_per_mol[idx] - ex_jkg.chi_iso_emu_per_mol[idx]))
            tol_chi = 3.5 * float(ft_jkg.chi_iso_err_emu_per_mol[idx]) + 2.0e-5
            self.assertLessEqual(diff_chi, tol_chi)

            diff_c = abs(
                float(ft_jkg.specific_heat_J_per_mol_K[idx] - ex_jkg.specific_heat_J_per_mol_K[idx])
            )
            tol_c = 3.5 * float(ft_jkg.specific_heat_err_J_per_mol_K[idx]) + 1.0e-3
            self.assertLessEqual(diff_c, tol_c)

        # High-T entropy -> R ln(2) and Curie constant -> C_iso
        self.assertAlmostEqual(
            float(ex_jkg.entropy_J_per_mol_K[-1]),
            R_GAS_J_PER_MOL_K * math.log(2.0),
            delta=0.02,
        )
        g2_mean = (2.0 * (2.3 ** 2) + (1.4 ** 2)) / 3.0
        c_curie_expected = CURIE_CONSTANT_FACTOR_EMU_K_PER_MOL * g2_mean * 0.75
        self.assertAlmostEqual(
            float(temps[-1] * ex_jkg.chi_iso_emu_per_mol[-1]),
            c_curie_expected,
            delta=0.015,
        )

        # (B) Gapped Spin-1 chain with large easy-plane D_aniso = 2.5 meV (L = 6, dim = 729)
        # Note: [H, M_x] != 0! Naive equal-time beta * <M_x^2> / L at T = 0.4 K (beta ~ 29 meV^-1)
        # diverges falsely as ~ beta * g^2 * 1 ~ 116 * 0.0323 ~ 3.7 emu/mol, whereas true Kubo
        # transverse Van Vleck susceptibility saturates to O(g^2 * 2 / D) ~ 0.1 emu/mol!
        sp_s1 = eq.SpinModelSpec(
            family="spin1_haldane_chain",
            n_sites=6,
            boundary="periodic",
            J=1.0,
            D_aniso=2.5,
        )
        ex_s1 = eq.run_ftlm_thermodynamics(sp_s1, temps, method="exact_full")
        ft_s1 = eq.run_ftlm_thermodynamics(
            sp_s1, temps, method="ftlm", n_samples=20, n_krylov=45, n_deflate=8, seed=19
        )

        # Gapped singlet: chi_zz(0.4 K) -> 0 while chi_xx(0.4 K) saturates to finite O(0.08) Van Vleck value
        self.assertLess(float(ex_s1.chi_kubo_tensor_emu_per_mol[0, 2, 2]), 1.0e-5)
        chi_xx_0 = float(ex_s1.chi_kubo_tensor_emu_per_mol[0, 0, 0])
        self.assertGreater(chi_xx_0, 0.02)
        self.assertLess(chi_xx_0, 0.25)  # strictly free of false 1/T equal-time divergence (~3.7)!
        self.assertAlmostEqual(
            float(ft_s1.chi_kubo_tensor_emu_per_mol[0, 0, 0]),
            chi_xx_0,
            places=5,
        )
        self.assertAlmostEqual(
            float(ex_s1.entropy_J_per_mol_K[-1]),
            R_GAS_J_PER_MOL_K * math.log(3.0),
            delta=0.03,
        )

    def test_ftlm_auto_mode_on_12_qubit_kitaev_cylinder(self) -> None:
        """Verifies automatic stochastic FTLM dispatch (`dim = 4,096 > 1,024`) on a 12-spin Kitaev cluster."""
        sp12 = eq.SpinModelSpec(
            family="kitaev_honeycomb",
            l1=3,
            l2=2,
            boundary="cylinder",
            Kx=4.0,
            Ky=4.0,
            Kz=4.0,
        )
        res = eq.run_ftlm_thermodynamics(
            sp12, [1.0, 20.0, 200.0], method="auto", n_samples=10, n_krylov=32, n_deflate=6, seed=5
        )
        self.assertEqual(res.method_used, "ftlm")
        self.assertEqual(res.hilbert_dim, 4096)
        self.assertEqual(res.num_sites, 12)
        self.assertTrue(np.all(res.chi_iso_emu_per_mol > 0.0))
        self.assertGreater(float(res.chi_iso_err_emu_per_mol[1]), 0.0)
        # Zero-norm-variance Haar vectors guarantee exact infinite-T limit stability
        self.assertAlmostEqual(
            float(res.entropy_J_per_mol_K[-1]),
            R_GAS_J_PER_MOL_K * math.log(2.0),
            delta=0.05,
        )

    def test_nmr_isotopes_quadrupolar_2nd_order_and_sdw_nqr(self) -> None:
        """
        Verifies:
          1. Chlorine isotope natural abundances (`35Cl` 0.7578 + `37Cl` 0.2422 = 1.0000) and `55Mn` (1.0).
          2. Exact `(2I+1)x(2I+1)` `NMRProbe` diagonalization agrees with analytical
             `second_order_quadrupolar_shift` to `O((nu_Q / nu_L)^4)` (`< 2e-7` at 80 T) across
             arbitrary orientations `(theta, phi)` with nonzero `eta` and anisotropic Knight shift.
          3. Zero-field NQR (`35Cl` `nu_Q sqrt(1 + eta^2 / 3)` and `139La` `1, 2, 3 nu_Q`) and
             internal-field-split `139La` NQR (`B_int = 0.18 T` at `88.3 deg`).
        """
        cl35 = eq.get_nuclear_isotope("35Cl")
        cl37 = eq.get_nuclear_isotope("37Cl")
        mn55 = eq.get_nuclear_isotope("55Mn")
        self.assertEqual(len(eq.NUCLEAR_ISOTOPES), 118)
        self.assertAlmostEqual(cl35.natural_abundance, 0.7578, places=4)
        self.assertAlmostEqual(cl35.natural_abundance + cl37.natural_abundance, 1.0, places=4)
        self.assertAlmostEqual(mn55.natural_abundance, 1.0, places=4)
        # Spot-check newly added IUPAC 2001 / CODATA 2002 / Ohama table nuclei
        cs133 = eq.get_nuclear_isotope("133Cs")
        ga69 = eq.get_nuclear_isotope("69Ga")
        ga71 = eq.get_nuclear_isotope("71Ga")
        rb87 = eq.get_nuclear_isotope("87Rb")
        sn119 = eq.get_nuclear_isotope("119Sn")
        u235 = eq.get_nuclear_isotope("235U")
        self.assertEqual(cs133.spin, 3.5)
        self.assertAlmostEqual(cs133.gamma_MHz_per_T, 5.5843794, places=6)
        self.assertAlmostEqual(ga69.natural_abundance + ga71.natural_abundance, 1.0, places=4)
        self.assertAlmostEqual(rb87.gamma_MHz_per_T, 13.9311873, places=6)
        self.assertEqual(sn119.spin, 0.5)
        self.assertAlmostEqual(sn119.gamma_MHz_per_T, -15.8770040, places=6)
        self.assertEqual(u235.spin, 3.5)

        # High-field 2nd-order quadrupolar + anisotropic Knight shift benchmark on 139La (I = 7/2)
        la_probe = eq.NMRProbe(
            "139La",
            nu_Q_MHz=5.952,
            eta=0.35,
            K_iso=0.0020,
            K_ax=0.0008,
            K_aniso=0.0004,
        )
        b0 = 80.0
        nu_ref = la_probe.isotope.gamma_MHz_per_T * b0
        for th, ph in [
            (0.0, 0.0),
            (0.45, 0.30),
            (1.10, 0.80),
            (math.pi / 2.0, 0.0),
            (math.pi / 2.0, math.pi / 4.0),
            (math.pi / 2.0, math.pi / 2.0),
        ]:
            b_vec = b0 * np.array(
                [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
            )
            trs = la_probe.system.transitions(b_ext_T=b_vec)
            central = [
                t for t in trs if int(t["level_low"]) == 3 and int(t["level_high"]) == 4
            ][0]
            exact_k = (central["freq_MHz"] - nu_ref) / nu_ref
            pert_k = eq.second_order_quadrupolar_shift(
                3.5,
                0.5,
                nu_Q_MHz=5.952,
                eta=0.35,
                nu_ref_MHz=nu_ref,
                theta_rad=th,
                phi_rad=ph,
                K_iso=0.0020,
                K_ax=0.0008,
                K_aniso=0.0004,
            )
            self.assertAlmostEqual(exact_k, pert_k, delta=2.0e-6)

        # Zero-field NQR: I = 3/2 exact nu_Q * sqrt(1 + eta^2 / 3)
        nqr_cl = eq.NMRProbe("35Cl", nu_Q_MHz=4.50, eta=0.42)
        lines_cl = nqr_cl.system.transitions()
        freqs_cl = sorted({round(ln["freq_MHz"], 9) for ln in lines_cl})
        self.assertEqual(len(freqs_cl), 1)
        self.assertAlmostEqual(freqs_cl[0], 4.50 * math.sqrt(1.0 + (0.42 ** 2) / 3.0), places=8)

        # Zero-field NQR: 139La (I = 7/2, eta = 0) -> 1*nu_Q, 2*nu_Q, 3*nu_Q
        nqr_la = eq.NMRProbe("139La", nu_Q_MHz=5.952, eta=0.0)
        freqs_la0 = sorted({round(ln["freq_MHz"], 6) for ln in nqr_la.system.transitions() if ln["intensity"] > 1e-4})
        self.assertEqual(len(freqs_la0), 3)
        for mult, f_obs in zip((1.0, 2.0, 3.0), freqs_la0):
            self.assertAlmostEqual(f_obs, mult * 5.952, places=5)

        # Internal-field-split 139La NQR (La3Ni2O7 SDW scenario: B_int = 0.18 T at theta = 88.3 deg)
        th_sdw = math.radians(88.3)
        b_sdw = 0.18 * np.array([math.sin(th_sdw), 0.0, math.cos(th_sdw)])
        lines_sdw = [
            ln for ln in nqr_la.system.transitions(b_int_T=b_sdw) if ln["intensity"] > 0.05
        ]
        # Pure 1*nu_Q = 5.952 MHz line splits into multiple Zeeman-mixed NQR lines
        low_band = [ln["freq_MHz"] for ln in lines_sdw if ln["freq_MHz"] < 10.0]
        self.assertGreaterEqual(len(low_band), 4)
        self.assertGreater(max(low_band) - min(low_band), 2.0)

    def test_redfield_t1_relaxation_modes_and_moriya_form_factor_cancellation(self) -> None:
        """
        Verifies exact magnetic-dipole Redfield master-equation `T_1` normal modes:
          - `I = 3/2` high-field central transition: `(1, 6)` with weights `(1/10, 9/10)`
          - `I = 3/2` zero-field NQR at arbitrary `eta = 0.4`: single rate `3 / T_1` (`weight = 1`)
          - `I = 7/2` high-field central transition: `(1, 6, 15, 28)` with weights
            `(1/84, 3/44, 75/364, 1225/1716)`
        and verifies exact antiferromagnetic form-factor filtering `F_perp(pi, pi) == 0` in
        `moriya_t1_form_factor_rate`.
        """
        p35 = eq.NMRProbe("35Cl", nu_Q_MHz=1.2, eta=0.0)
        m_32_nmr = p35.system.spin_lattice_relaxation_modes(b_ext_T=(0.0, 0.0, 14.0))["modes"]
        self.assertEqual(len(m_32_nmr), 2)
        self.assertAlmostEqual(m_32_nmr[0]["rate_multiplier"], 1.0, places=4)
        self.assertAlmostEqual(m_32_nmr[0]["weight"], 0.1, places=4)
        self.assertAlmostEqual(m_32_nmr[1]["rate_multiplier"], 6.0, places=4)
        self.assertAlmostEqual(m_32_nmr[1]["weight"], 0.9, places=4)

        p35_eta = eq.NMRProbe("35Cl", nu_Q_MHz=4.0, eta=0.4)
        m_32_nqr = p35_eta.system.spin_lattice_relaxation_modes()["modes"]
        self.assertEqual(len(m_32_nqr), 1)
        self.assertAlmostEqual(m_32_nqr[0]["rate_multiplier"], 3.0, places=9)
        self.assertAlmostEqual(m_32_nqr[0]["weight"], 1.0, places=9)

        p139 = eq.NMRProbe("139La", nu_Q_MHz=1.0, eta=0.0)
        m_72 = p139.system.spin_lattice_relaxation_modes(b_ext_T=(0.0, 0.0, 20.0))["modes"]
        self.assertEqual(len(m_72), 4)
        expected_72 = [
            (1.0, 1.0 / 84.0),
            (6.0, 3.0 / 44.0),
            (15.0, 75.0 / 364.0),
            (28.0, 1225.0 / 1716.0),
        ]
        for obs, (r_exp, w_exp) in zip(m_72, expected_72):
            self.assertAlmostEqual(obs["rate_multiplier"], r_exp, places=3)
            self.assertAlmostEqual(obs["weight"], w_exp, places=4)

        # Moriya q-space form factor: symmetric plaquette center (4 neighbors at (+-1/2, +-1/2)) cancels Q = (pi, pi)
        q_afm = np.array([[math.pi, math.pi]], dtype=np.float64)
        sqw_peak = np.array([100.0], dtype=np.float64)
        sym_bonds = [
            ((0.5, 0.5), 1.5),
            ((0.5, -0.5), 1.5),
            ((-0.5, 0.5), 1.5),
            ((-0.5, -0.5), 1.5),
        ]
        onsite_bond = [((0.0, 0.0), 1.5)]
        res_sym = eq.moriya_t1_form_factor_rate(q_afm, sqw_peak, sym_bonds, gamma_MHz_per_T=6.0146)
        res_on = eq.moriya_t1_form_factor_rate(q_afm, sqw_peak, onsite_bond, gamma_MHz_per_T=6.0146)
        self.assertAlmostEqual(float(res_sym["filtered_relaxation_rate"]), 0.0, places=12)
        self.assertGreater(float(res_on["filtered_relaxation_rate"]), 1.0e5)

    def test_esr_and_odmr_nv_hyperfine_contrast_and_stray_field_t1(self) -> None:
        """
        Verifies:
          1. `ESRProbe.from_projected_multiplet` on `Ni2+` (`S = 1`, `D != 0`) reproduces exact CW
             resonant fields `h nu = g_z mu_B B_res +- |D|`.
          2. `ESRProbe.from_full_single_ion` on `Yb3+` (`4f^13`, `J = 7/2`) resolves intra- and
             inter-doublet CEF transitions.
          3. `ODMRProbe.diamond_nv_minus(host_nitrogen='14N')` (`dim = 9`) resolves two `14N`
             hyperfine triplets split by `|A_parallel| = 2.16 MHz` and exhibits transverse-field
             optical contrast quenching.
          4. `nv_stray_field_t1_rate` decays monotonically with nanoscale standoff distance `d`.
        """
        # 1. CW-ESR on tetragonal Ni2+ (d^8, S = 1)
        ion_ni = eq.solve_single_ion(
            {
                "shell": "d8",
                "crystal_field": {"10Dq": 1100.0, "tetragonal": -80.0},
                "soc": 40.0,
                "U": 5000.0,
                "hund": 800.0,
            }
        )
        proj_ni = eq.project_low_energy_multiplet(ion_ni, keep="triplet")
        esr_ni = eq.ESRProbe.from_projected_multiplet(proj_ni)
        gz = abs(float(proj_ni.g_tensor_signed[2, 2]))
        d_ghz = abs(float(proj_ni.operator_dictionary.zfs_D_meV) * 241.7989242)
        f_irrad_ghz = d_ghz + 12.0  # guarantee both |0> <-> |+-1> lines appear at B > 0
        cw = esr_ni.system.field_swept_spectrum(
            f_irrad_ghz * 1.0e3,
            np.linspace(0.02, 2.50, 200),
            direction=(0.0, 0.0, 1.0),
            temperature_K=10.0,
        )
        b_res_found = sorted(r["field_T"] for r in cw["resonances"])
        self.assertEqual(len(b_res_found), 2)
        b_low_exp = (f_irrad_ghz - d_ghz) / (MUB_GHZ_PER_T * gz)
        b_high_exp = (f_irrad_ghz + d_ghz) / (MUB_GHZ_PER_T * gz)
        self.assertAlmostEqual(b_res_found[0], b_low_exp, places=3)
        self.assertAlmostEqual(b_res_found[1], b_high_exp, places=3)

        # 2. Full 4f^13 Yb3+ multi-level THz/GHz ESR
        ion_yb = eq.solve_single_ion({"shell": "Yb3+", "crystal_field": {"B20": -1.2, "B40": 0.02}})
        esr_yb = eq.ESRProbe.from_full_single_ion(ion_yb)
        trs_yb = esr_yb.system.transitions(b_ext_T=(0.0, 0.0, 2.0), temperature_K=20.0)
        self.assertGreaterEqual(len(trs_yb), 4)

        # 3. Diamond NV^- ODMR with 14N (S = 1 x I = 1, dim = 9)
        nv = eq.ODMRProbe.diamond_nv_minus(host_nitrogen="14N")
        self.assertEqual(nv.system.dim, 9)
        trs_axial = [
            t
            for t in nv.system.transitions(b_ext_T=(0.0, 0.0, 0.010))
            if t["intensity"] > 0.02 and 2400.0 < t["freq_MHz"] < 3400.0
        ]
        # 2 electronic branches (m_S = 0 <-> -1 and 0 <-> +1) x 3 conserved m_I = {-1, 0, +1} lines = 6 lines!
        self.assertEqual(len(trs_axial), 6)
        freqs_ax = sorted(t["freq_MHz"] for t in trs_axial)
        # Hyperfine triplet spacings on lower and upper branch match |A_zz| = 2.16 MHz
        self.assertAlmostEqual(freqs_ax[1] - freqs_ax[0], 2.16, delta=0.05)
        self.assertAlmostEqual(freqs_ax[2] - freqs_ax[1], 2.16, delta=0.05)
        self.assertAlmostEqual(freqs_ax[4] - freqs_ax[3], 2.16, delta=0.05)
        self.assertAlmostEqual(freqs_ax[5] - freqs_ax[4], 2.16, delta=0.05)
        total_contrast_axial = sum(abs(t["odmr_pl_contrast"]) for t in trs_axial)

        # Off-axis transverse magnetic field B_x = 0.095 T mixes m_S = 0 with m_S = +-1, quenching PL contrast!
        trs_trans = [
            t
            for t in nv.system.transitions(b_ext_T=(0.095, 0.0, 0.0))
            if 1000.0 < t["freq_MHz"] < 6000.0
        ]
        max_single_contrast_ax = max(abs(t["odmr_pl_contrast"]) for t in trs_axial)
        max_single_contrast_tr = max(abs(t["odmr_pl_contrast"]) for t in trs_trans)
        self.assertGreater(total_contrast_axial, 0.1)
        self.assertLess(max_single_contrast_tr, 0.65 * max_single_contrast_ax)

        # 4. NV evanescent stray-field relaxometry decays strictly with standoff distance d
        qs = np.array([[0.05, 0.0], [0.10, 0.10], [0.25, 0.0]], dtype=np.float64)
        sqw = np.array([1.0, 2.5, 4.0], dtype=np.float64)
        r15 = eq.nv_stray_field_t1_rate(qs, sqw, standoff_distance_angstrom=15.0)["nv_relaxation_rate_index"]
        r40 = eq.nv_stray_field_t1_rate(qs, sqw, standoff_distance_angstrom=40.0)["nv_relaxation_rate_index"]
        r90 = eq.nv_stray_field_t1_rate(qs, sqw, standoff_distance_angstrom=90.0)["nv_relaxation_rate_index"]
        self.assertGreater(r15, r40)
        self.assertGreater(r40, r90)
        self.assertGreater(r90, 0.0)

    def test_five_stage_downfolding_to_observe_pipeline(self) -> None:
        """
        End-to-end declarative 5-stage pipeline test:
        `single_ion -> project -> exchange -> lattice -> observe`
        verifying Van Vleck susceptibility pullback, Clogston-Jaccarino Knight shift `K(T)`,
        internal hyperfine NMR shift, CW-ESR, NV-ODMR stray-field sensing, and JSON serialization.
        """
        pipe = eq.run_downfolding_pipeline(
            [
                {
                    "stage": "single_ion",
                    "shell": "t2g5",
                    "crystal_field": {"trigonal": -35.0},
                    "soc": 140.0,
                    "U": 2200.0,
                    "hund": 300.0,
                },
                {"stage": "project", "keep": "lowest_kramers_doublet"},
                {
                    "stage": "exchange",
                    "bonds": {
                        "x": {"angle": 90, "t2": 140.0, "t1": 20.0, "t3": -30.0},
                        "y": {"angle": 90, "t2": 140.0, "t1": 20.0, "t3": -30.0},
                        "z": {"angle": 90, "t2": 140.0, "t1": 20.0, "t3": -30.0},
                    },
                },
                {
                    "stage": "lattice",
                    "family": "jkgamma_j3",
                    "l1": 2,
                    "l2": 2,
                    "boundary": "torus",
                    "B_cryst_T": (0.0, 0.0, 4.0),
                    "solver": "ed",
                },
                {
                    "stage": "observe",
                    "temperatures_K": [4.0, 20.0, 100.0],
                    "fields_T": [0.0, 2.0, 6.0],
                    "field_temperature_K": 4.0,
                    "field_direction": (0.0, 0.0, 1.0),
                    "field_frame": "cryst",
                    "nmr": {
                        "isotope": "35Cl",
                        "nu_Q_MHz": 4.2,
                        "eta": 0.12,
                        "hyperfine_T_per_muB": 1.5,
                        "K_orbital": 0.0004,
                        "freqs_MHz": np.linspace(12.0, 24.0, 121),
                    },
                    "esr": {
                        "freq_GHz": 35.0,
                        "fields_T": np.linspace(0.2, 3.0, 140),
                    },
                    "odmr": {
                        "defect": "diamond_nv_minus",
                        "host_nitrogen": "15N",
                        "b_ext_T": (0.0, 0.0, 0.012),
                        "dipole_displacement_angstrom": (0.0, 0.0, 8.0),
                    },
                },
            ]
        )

        self.assertTrue(pipe.all_certificates_valid)
        self.assertEqual(
            [s["stage"] for s in pipe.stage_ledger],
            ["single_ion", "project", "exchange", "lattice", "observe"],
        )
        self.assertEqual(pipe.stage_ledger[-1]["stage_kind"], "observable_forward")
        self.assertTrue(pipe.stage_ledger[-1]["is_exact"])

        thermo = pipe.observations["thermodynamics"]
        self.assertEqual(thermo["method_used"], "exact_full")
        self.assertGreater(thermo["van_vleck_chi_iso_added_emu_per_mol"], 1.0e-4)

        mh = pipe.observations["magnetization_vs_field"]
        self.assertAlmostEqual(mh["M_parallel_muB_per_site"][0], 0.0, places=7)
        self.assertGreater(mh["M_parallel_muB_per_site"][2], mh["M_parallel_muB_per_site"][1])

        nmr_obs = pipe.observations["nmr"]
        self.assertEqual(nmr_obs["isotope"], "35Cl")
        # Verify Clogston-Jaccarino K_iso(T) = 1.5 * chi_iso(T) / 0.558494 + 0.0004
        expected_k0 = 1.5 * thermo["chi_iso_emu_per_mol"][0] / 0.55849398 + 0.0004
        self.assertAlmostEqual(nmr_obs["knight_shift_iso_vs_T"][0], expected_k0, places=6)
        # definition: K(T) already holds the field A chi(T) B, so no second internal field may be added (V18-82)
        self.assertEqual(float(np.linalg.norm(nmr_obs["b_int_T"])), 0.0)
        self.assertGreater(abs(nmr_obs["knight_shift_iso_vs_T"][0] - 0.0004), 1.0e-3)

        esr_obs = pipe.observations["esr"]
        self.assertGreaterEqual(len(esr_obs["field_swept"]["resonances"]), 1)

        odmr_obs = pipe.observations["odmr"]
        self.assertGreater(np.linalg.norm(odmr_obs["b_stray_int_T"]), 1.0e-4)
        self.assertGreaterEqual(len(odmr_obs["transitions"]), 4)  # 15N doublet on both branches

        # Full pipeline summary must serialize cleanly to JSON for MCP / artifact transport
        encoded = json.dumps(pipe.to_summary_dict())
        self.assertIn('"stage": "observe"', encoded)


if __name__ == "__main__":
    unittest.main()
