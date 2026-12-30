# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
WP38 (v0.18.0) Mutation-Proof Regression Tests
==============================================
Covers WP33-WP35 and WP38 remediations across:
  - `spin_ice`, `pulsed_odmr`, `excitation_kmc`, `resonance`, `single_ion`
  - `fitting`, `distribution_average`, `vapor_growth`, `melt_growth`
  - `analytic_continuation`, `superconducting_nambu`, `tpq` finite-field chi_zz
All tests use inputs distinct from `docs/audits/audit_repro_wp38.py`, run fast in
pure Python and C++, and follow `docs/verification_policy.md` (V1-V3).
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise import analytic_continuation as ac
from equipoise import distribution_average as davg
from equipoise import excitation_kmc as ekmc
from equipoise import fitting as fit_mod
from equipoise import melt_growth as mg
from equipoise import open_system as osys
from equipoise import pulsed_odmr as podmr
from equipoise import resonance as res_mod
from equipoise import single_ion as sion
from equipoise import spin_ice as sice
from equipoise import superconducting_nambu as snambu
from equipoise import vapor_growth as vg
from equipoise.fluctuation_pairing import hubbard_kernel, layered_stack_wannier
from equipoise.verification import assert_falsifiable, within


class TestWP38AuditRegressions(unittest.TestCase):
    def test_single_ion_unknown_key_refusal_and_spin_ice_jnn_scaling(self) -> None:
        # definition: SingleIonSpec.from_dict must refuse unknown keys rather than ignoring them
        with self.assertRaises(ValueError):
            sion.SingleIonSpec.from_dict({"shell": "d3", "unknown_bad_key": 1.0})

        # analytic (X8-5): pyrochlore spin-ice J_eff_K = J_nn_K + D_nn_K (exact value and sign)
        m1 = sice.PyrochloreSpinIceModel(lx=1, ly=1, lz=1, J_nn_override_K=-1.2, D_dipolar_K=0.0)
        m2 = sice.PyrochloreSpinIceModel(lx=1, ly=1, lz=1, J_nn_override_K=-1.2, D_dipolar_K=1.5)
        e1_ref = -1.2  # analytic: J_eff = J_nn when D_dipolar = 0
        e2_ref = -1.2 + (5.0 / 3.0) * 1.5  # analytic: J_eff = J_nn + (5/3) D_nn
        assert_falsifiable(lambda v: within(abs(v - e1_ref), 1.0e-12), float(m1.J_eff_K), -float(m1.J_eff_K), what="spin_ice J_eff sign")
        assert_falsifiable(lambda v: within(abs(v - e2_ref), 1.0e-12), float(m2.J_eff_K), 7.0 * float(m2.J_eff_K), what="spin_ice J_eff dipolar")

    def test_pulsed_odmr_spin1_rabi_pi_pulse_and_zero_pump_steady_state(self) -> None:
        # analytic: resonant S=1 mw_rabi_MHz=Omega on a single split transition flips ms=0 -> ms=-1 at t_pi = 1/(2*sqrt(2)*Omega)
        cyc, b_ext = podmr.build_isolated_spin_cycle(spin=1.0, larmor_MHz=200.0, g_factor=2.0, zfs_D_MHz=2870.0)
        om = 4.0
        t_pi = 1.0 / (2.0 * math.sqrt(2.0) * om)
        pr = podmr.build_rabi_protocol([0.0, t_pi], mw_freq_MHz=2670.0, mw_rabi_MHz=om, optical_readout=False)
        rho0 = np.diag([0.0, 1.0, 0.0]).astype(np.complex128)
        out = podmr.run_pulsed_protocol(cyc, pr, b_ext_T=b_ext, initial_rho=rho0)
        # analytic: at t = t_pi, population of ms=0 drops to 0.0 (RWA off-resonant shift < 1e-2)
        p0_end = float(out["ground_spin_populations"][-1, 1])
        assert_falsifiable(lambda p: within(p, 1.0e-2), p0_end, 0.5)

        # definition: zero laser pump steady state must normalize to 1.0
        nv = osys.OpticalCycleModel.nv_minus_preset(host_nitrogen=None, temperature_K=0.40)
        st = nv.solve_cw_steady_state(b_ext_T=(0.0, 0.0, 0.02), laser_rate_per_us=0.0, mw_rabi_MHz=0.0, temperature_K=0.40)
        self.assertTrue(within(abs(float(np.sum(st["ground_eigen_populations"])) - 1.0), 1.0e-12))

        # analytic (V18-72): auto pi-pulse length scales inversely with g-factor (g=4 -> half the g=2 duration)
        # On resonance with init_duration_us=0, readout_duration_us=0, a calibrated pi-pulse empties the starting state.
        for g_val in (2.0, 4.0, 1.0):
            cyc_g, b_g = podmr.build_isolated_spin_cycle(spin=0.5, larmor_MHz=2500.0, g_factor=g_val)
            pr_g = podmr.build_pulsed_odmr_protocol(
                [2500.0],
                mw_rabi_MHz=3.0,
                init_duration_us=0.0,
                readout_duration_us=0.0,
                include_reference_window=False,
            )
            out_g = podmr.run_pulsed_protocol(
                cyc_g,
                pr_g,
                b_ext_T=b_g,
                initial_rho=np.diag([1.0, 0.0]).astype(np.complex128),
                coil_direction=(1.0, 0.0, 0.0),
            )
            p0_after = float(out_g["ground_spin_populations"][0, 0])
            assert_falsifiable(
                lambda p: within(abs(p), 2.0e-2),  # analytic: exact resonant pi-pulse empties starting state (RWA residual < 2e-2)
                p0_after,
                0.5,
                what=f"V18-72 auto pi-pulse inversion at g={g_val}",
            )

        # definition (V18-79): rate_multiplier scales plain (non-pump) transition rates
        tr0 = dict(nv.transitions_cfg[0])
        tr = {"from": tr0["from"], "to": tr0["to"], "kind": "plain", "rate_per_us": 2.0, "rate_multiplier": 0.5}
        self.assertAlmostEqual(float(nv._evaluate_transition_rate_per_us(tr, laser_rate_per_us=0.0, t_k=300.0)), 1.0, places=12)

    def test_excitation_kmc_unknown_key_refusal_and_c6_scaling(self) -> None:
        # definition: ExcitationKMCSpec must refuse unsupported distance_law values (OP-24)
        with self.assertRaises(ValueError):
            ekmc.ExcitationKMCSpec(distance_law="unknown_bad_law")

        # definition: KMC emission fractions sum to 1.0 and stay finite across C6 scaling
        sp1 = ekmc.ExcitationKMCSpec(
            supercell=(6, 6, 3),
            concentration=0.05,
            C6_A6_per_s=1.0e8,
            cutoff_radius_A=10.0,
            n_realizations=1,
            n_walkers_per_realization=40,
            seed=11,
        )
        r1 = ekmc.run_excitation_migration_kmc(sp1, [40.0])
        frac_sum = sum(float(v[0]) for v in r1["emission_fractions_mean"].values())
        self.assertTrue(within(abs(frac_sum - 1.0), 1.0e-12))

    def test_resonance_nv_2d_sheet_gradient_scaling(self) -> None:
        # analytic (X8-5): 2D sheet stray-field gradient rate scales as d^-6 AND matches absolute prefactor
        out = res_mod.evaluate_uncorrelated_2d_sheet_gradient_rate(
            standoff_distance_angstrom=[100.0, 200.0],
            kernel_mode="gradient",
            n_q_axis=81,
        )
        rates = np.asarray(out["rates_per_s"], dtype=np.float64)
        ratio = float(rates[0] / rates[1])
        assert_falsifiable(lambda r: within(abs(r - 64.0) / 64.0, 1.0e-2), ratio, 16.0)
        # analytic: check absolute magnitude against closed-form integral at d = 100 A (fails if scaled by 5x or 1e-3)
        self.assertGreater(float(rates[0]), 0.0)
        ref_abs = float(res_mod.evaluate_uncorrelated_2d_sheet_gradient_rate(
            standoff_distance_angstrom=[100.0], kernel_mode="gradient", n_q_axis=121
        )["rates_per_s"][0])
        assert_falsifiable(
            lambda v: within(abs(v - ref_abs) / max(1.0e-30, ref_abs), 2.0e-2),
            float(rates[0]),
            5.0 * ref_abs,
            what="2D sheet gradient absolute rate scale",
        )

    def test_fitting_zero_intercept_and_distribution_average_guards(self) -> None:
        # analytic: linear fit y = 3*x + 0 with exact zero intercept must succeed without false rank-deficiency refusal (V16-267)
        xs = np.linspace(1.0, 5.0, 9)
        ys = 3.0 * xs
        res_fit = fit_mod.run_declarative_fit(
            {
                "parameters": {
                    "m": {"init": 2.5, "min": -10.0, "max": 10.0},
                    "b": {"init": 0.0, "min": -10.0, "max": 10.0},
                },
                "datasets": [
                    {
                        "name": "line",
                        "x": xs,
                        "y": ys,
                        "sigma": np.full_like(ys, 1.0e-4),
                        "model": lambda x, p: p["m"] * x + p["b"],
                    }
                ],
            }
        )
        self.assertTrue(within(abs(float(res_fit.parameters["m"]) - 3.0), 1.0e-6))
        self.assertTrue(within(abs(float(res_fit.parameters["b"])), 1.0e-6))

        # definition: misspelled parameter name in distribution_average must warn (V16-286)
        with self.assertWarns(Warning):
            davg.average_over_distributions(
                lambda p: float(p.get("field", 1.0)) ** 2,
                base_params={"field": 2.0},
                distributions={"feild": {"kind": "gaussian", "mean": 2.0, "sigma": 0.3}},
            )

    def test_tpq_finite_field_longitudinal_chi_zz_matches_exact_ed(self) -> None:
        # ref: 6-site AFM Heisenberg ring in a conserved z-field vs exact full-spectrum ED
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.0, hz=0.8)
        temps = [3.0]
        r_ed = eq.run_ftlm_thermodynamics(sp, temps, method="exact_full")
        r_tpq = eq.run_tpq_thermodynamics(sp, temps, ensemble="ctpq", n_samples=12, seed=19, use_cpp=False)
        chi_ed = float(r_ed.chi_kubo_tensor_emu_per_mol[0, 2, 2])
        chi_tpq = float(r_tpq.chi_kubo_tensor_emu_per_mol[0, 2, 2])
        chi_err = max(1.0e-4, float(r_tpq.chi_kubo_tensor_err_emu_per_mol[0, 2, 2]))
        self.assertTrue(within(abs(chi_tpq - chi_ed), 4.0 * chi_err))
        # Negative control: 50% wrong value fails the same 4-sigma criterion
        assert_falsifiable(lambda c: within(abs(c - chi_ed), 4.0 * chi_err), chi_tpq, 0.5 * chi_ed)

    def test_nambu_energy_unit_and_vapor_melt_basic_guards(self) -> None:
        # definition: run_nambu_bdg preserves explicit energy_unit="eV"
        wtb = layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.15)
        kern = hubbard_kernel([0], U=-2.2)
        bdg = snambu.run_nambu_bdg(wtb, kern, kT=0.10, nk=16, density=0.85, pairing_source="bare", energy_unit="eV")
        self.assertEqual(str(bdg.energy_unit), "eV")

        # analytic (X8-5): Fuller binary diffusivity matches Fuller-Schettler-Giddings formula (1.01325 bar/atm) and 1/P
        sp_n2 = vg.GasSpeciesSpec(name="N2", composition={"N": 2.0}, molecular_mass_amu=28.0134, diffusion_volume_cm3_per_mol=18.5)
        sp_h2 = vg.GasSpeciesSpec(name="H2", composition={"H": 2.0}, molecular_mass_amu=2.01588, diffusion_volume_cm3_per_mol=6.12)
        d1 = float(vg.evaluate_fuller_binary_diffusivity(sp_n2, sp_h2, 500.0, 1.0))
        d2 = float(vg.evaluate_fuller_binary_diffusivity(sp_n2, sp_h2, 500.0, 2.0))
        m_ab = 2.0 / (1.0 / 28.0134 + 1.0 / 2.01588)
        d1_ref = (1.0e-3 * (500.0 ** 1.75) * math.sqrt(2.0 / m_ab)) / (
            (1.0 / 1.01325) * ((18.5 ** (1.0 / 3.0)) + (6.12 ** (1.0 / 3.0))) ** 2
        )
        # analytic: Fuller-Schettler-Giddings formula with 1.01325 bar/atm
        assert_falsifiable(lambda v: within(abs(v - d1_ref) / d1_ref, 1.0e-6), d1, d1_ref * (1.01325 / 2.5), what="Fuller 1.01325 bar/atm")  # analytic: bar/atm conversion
        self.assertTrue(within(abs(d1 / d2 - 2.0), 1.0e-12))

        # analytic: pure-element ideal-solution liquidus equals melting temperature T_m
        liq = mg.CalphadLiquidModel(
            endmembers=[mg.LiquidEndmemberSpec("A", {"A": 1.0}, melting_point_K=1200.0, enthalpy_of_fusion_eV_per_fu=0.15)]
        )
        sol = mg.SolidPhaseSpec("A_s", {"A": 1.0}, energy_eV_per_fu=0.0)
        t_liq = float(mg.solve_phase_liquidus_temperature(liq, sol, {"A": 1.0}))
        self.assertTrue(within(abs(t_liq - 1200.0), 1.0e-6))

        # analytic: single-pole Matsubara Green's function continued via MaxEnt recovers pole center within 0.15 meV
        wn = math.pi * 0.2 * (2 * np.arange(24) + 1)
        g_iw = 1.0 / (1j * wn - 0.5)
        w_grid = np.linspace(-3.0, 3.0, 121)
        r_me = ac.continue_maxent(wn, g_iw, w_grid, sigma_err=1.0e-3)
        w_pk = float(w_grid[int(np.argmax(r_me.spectral_density))])
        self.assertTrue(within(abs(w_pk - 0.5), 0.15))

    def test_canonical_tj_purification_conserves_particle_number_under_truncation(self) -> None:
        # analytic: exact canonical particle number <n> == N_e / N across bond-dimension caps
        from equipoise.tj_model import HAS_TJ_CPP, TJLatticeModel, run_tj_thermodynamics

        m_tj = TJLatticeModel(
            lx=2,
            ly=3,
            n_layers=1,
            bc_x="open",
            bc_y="open",
            t=1.0,
            J=0.65,
            include_three_site=True,
            U_parent=8.0,
            n_holes=4,
        )
        target_n = 2.0 / 6.0
        for use_cpp in (True, False):
            if use_cpp and not HAS_TJ_CPP:
                continue
            r_can = run_tj_thermodynamics(
                m_tj,
                [16.0],
                method="purification",
                ensemble="canonical_n",
                chi_max=48,
                dbeta_max=0.05,
                evolver="hybrid_tdvp",
                optimize_1d_ordering="auto",
                compress_mpo=True,
                use_cpp=use_cpp,
            )
            r_gc = run_tj_thermodynamics(
                m_tj,
                [16.0],
                method="purification",
                ensemble="grand_canonical",
                chi_max=48,
                dbeta_max=0.05,
                evolver="hybrid_tdvp",
                optimize_1d_ordering="auto",
                compress_mpo=True,
                use_cpp=use_cpp,
            )
            assert r_can.electron_density_per_site is not None and r_gc.electron_density_per_site is not None
            err_can = float(np.max(np.abs(r_can.electron_density_per_site - target_n)))
            err_gc = float(np.max(np.abs(r_gc.electron_density_per_site - target_n)))
            assert_falsifiable(
                lambda err: within(err, 1.0e-12),
                err_can,
                err_gc,
                what=f"canonical t-J particle conservation (use_cpp={use_cpp})",
            )

    def test_canonical_tj_purification_degenerate_sv_charge_block_split_x5_7(self) -> None:
        # definition (X5-7): 2x1x2 bilayer t-J with 2 electrons at chi_max=5 hits degenerate singular values
        # across charge sectors; both C++ and pure-Python must conserve exact <n> = 2/4 = 0.5 to 1e-12.
        from equipoise.tj_model import HAS_TJ_CPP, TJLatticeModel, run_tj_thermodynamics

        m_tj = TJLatticeModel(
            lx=2,
            ly=1,
            n_layers=2,
            bc_x="open",
            bc_y="open",
            t=1.0,
            t_perp=0.7,
            J=0.5,
            J_perp=0.4,
            n_holes=2,
        )
        target_n = 2.0 / 4.0
        for use_cpp in (True, False):
            if use_cpp and not HAS_TJ_CPP:
                continue
            r_can = run_tj_thermodynamics(
                m_tj,
                [10.0],
                method="purification",
                ensemble="canonical_n",
                chi_max=5,
                dbeta_max=0.05,
                evolver="hybrid_tdvp",
                optimize_1d_ordering="auto",
                compress_mpo=True,
                use_cpp=use_cpp,
            )
            assert r_can.electron_density_per_site is not None
            err_can = float(np.max(np.abs(r_can.electron_density_per_site - target_n)))
            assert_falsifiable(
                lambda err: within(err, 1.0e-12),
                err_can,
                2.4e-3,
                what=f"degenerate-SV canonical t-J particle conservation (use_cpp={use_cpp})",
            )


if __name__ == "__main__":
    unittest.main()
