# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Self-Contained 1-CPU Stage P1–P2 Acceptance Test Suite (`F4, F5, F10, F11, F17, F18, F19, F20`)
===============================================================================================
"""

from __future__ import annotations

import unittest

import numpy as np

import equipoise as eq
from equipoise.verification import assert_falsifiable


# ============================================================================
# 1. F4 & F5: Multiplet Selection / Two-Sided Isolation & Transition Table / k
# ============================================================================


def _build_ruby_single_ion(orbital_reduction_k: float = 0.85) -> eq.SingleIonResult:
    spec = eq.SingleIonSpec(
        shell="d3",
        energy_unit="cm-1",
        crystal_field={
            "ten_Dq": 18000.0,
            "racah_B": 650.0,
            "racah_C": 3120.0,
            "trigonal_v": 800.0,
            "trigonal_v_prime": 420.0,
        },
        soc=170.0,
        orbital_reduction_k=orbital_reduction_k,
    )
    return eq.solve_single_ion(spec)


class TestP1P2LatticeKmcCceAndScreening(unittest.TestCase):
    def test_f4_multiplet_selection_modes_kramers_g_and_two_sided_isolation(self) -> None:
        res = _build_ruby_single_ion(orbital_reduction_k=0.85)

        p_label = eq.project_low_energy_multiplet(res, keep={"label": "2E"})
        p_win = eq.project_low_energy_multiplet(res, keep={"window": [14000.0, 14600.0], "unit": "cm-1"})
        p_lvl = eq.project_low_energy_multiplet(res, keep={"levels": [4, 5, 6, 7]})

        assert p_label.certificate.target_dim == 4
        assert p_label.certificate.selected_indices == (4, 5, 6, 7)
        assert p_win.certificate.selected_indices == (4, 5, 6, 7)
        assert p_lvl.certificate.selected_indices == (4, 5, 6, 7)
        assert p_label.certificate.gap_below_meV > 500.0
        assert p_label.certificate.gap_above_meV > 30.0

        # Two Kramers doublets of ^2E: Ebar (R1) and 2Abar (R2, C3 selection rule g_perp == 0)
        kds = p_label.kramers_doublets
        assert len(kds) == 2
        kd_ebar, kd_2abar = kds[0], kds[1]
        assert kd_ebar["g_c3_parallel"] > 1.8 and kd_ebar["g_c3_perp"] > 0.01
        assert kd_2abar["g_c3_parallel"] > 1.0 and abs(kd_2abar["g_c3_perp"]) < 1.0e-5

        # Two-sided isolation refusal when cutting inside ^2E either from below or above
        with self.assertRaises(eq.ProjectionRefusalError):
            eq.project_low_energy_multiplet(res, keep={"levels": [5, 6, 7]})
        with self.assertRaises(eq.ProjectionRefusalError):
            eq.project_low_energy_multiplet(res, keep={"levels": [4, 5, 6]})


    def test_f5_orbital_reduction_k_and_transition_table_edlen(self) -> None:
        res_k1 = _build_ruby_single_ion(orbital_reduction_k=1.0)
        res_k08 = _build_ruby_single_ion(orbital_reduction_k=0.80)
        # Orbital reduction k scales SOC splitting of ^2E(Ebar - 2Abar)
        e_k1 = res_k1.energies_meV[6] - res_k1.energies_meV[4]
        e_k08 = res_k08.energies_meV[6] - res_k08.energies_meV[4]
        assert e_k08 < e_k1

        # Edlen 694.3 nm (air) <-> vacuum cm^-1 round-trip within < 0.01 nm & standard 14399.0 cm^-1
        wn_r1 = eq.wavelength_nm_to_vacuum_cm_inv(694.3, medium="air")
        assert abs(wn_r1 - 14398.99) < 0.15  # < 0.007 nm equivalent
        lam_back = eq.vacuum_cm_inv_to_wavelength_nm(wn_r1, medium="air")
        assert abs(lam_back - 694.3) < 1.0e-6

        # Refuses unspecified medium
        with self.assertRaisesRegex(ValueError, "medium"):
            eq.wavelength_nm_to_vacuum_cm_inv(694.3)
        with self.assertRaisesRegex(ValueError, "medium"):
            eq.transition_table(res_k08, initial={"label": "4A2"}, final={"label": "2E"}, medium=None)  # type: ignore[arg-type]

        tbl = eq.transition_table(res_k08, initial={"label": "4A2"}, final={"label": "2E"}, medium="air")
        assert len(tbl) > 0
        row0 = tbl[0]
        for key in (
            "energy_cm_inv",
            "energy_meV",
            "energy_K",
            "wavelength_nm",
            "wavelength_medium",
            "initial_label",
            "final_label",
            "m1_strength_muB2",
            "electric_dipole_status",
        ):
            assert key in row0
        assert row0["wavelength_medium"] == "air"
        assert row0["m1_strength_muB2"] >= 0.0


    # ============================================================================
    # 2. F11: CIF Neighbor Shells, Substitutional Lattice & Nuclear Spin Bath
    # ============================================================================


    def test_f11_corundum_shells_binomial_pairs_and_nuclear_bath(self) -> None:
        sh = eq.enumerate_neighbor_shells("corundum", "Al", anion_element="O", max_distance_A=3.8, max_shells=4)
        shells = sh["shells"]
        assert len(shells) == 4
        assert shells[0].sharing_topology == "face_sharing" and shells[0].coordination_number == 1
        assert abs(shells[0].distance_A - 2.654) < 0.02 and shells[0].min_c_axis_angle_deg < 0.1
        assert shells[1].sharing_topology == "edge_sharing" and shells[1].coordination_number == 3
        assert abs(shells[1].distance_A - 2.791) < 0.02
        assert shells[2].sharing_topology == "corner_sharing" and shells[2].coordination_number == 3
        assert shells[3].sharing_topology == "corner_sharing" and shells[3].coordination_number == 6

        lat = eq.generate_substitutional_lattice(
            "corundum",
            supercell=(26, 26, 8),
            concentration=0.015,
            max_cluster_shell=4,
            seed=2026,
        )
        assert abs(lat["fractions"]["single_measured"] - lat["fractions"]["single_analytical"]) < 3.5 * lat["fractions"]["single_1sigma"]
        for s_idx, aud in lat["shell_pair_audit"].items():
            assert abs(aud["measured_partners_per_dopant"] - aud["analytical_zn_x"]) < 3.5 * aud["partners_1sigma"], f"shell {s_idx}"
            assert abs(aud["measured_isolated_pair_fraction"] - aud["analytical_isolated_pair_fraction"]) < 3.5 * aud["isolated_pair_1sigma"]

        bath = eq.generate_nuclear_spin_bath(
            "diamond",
            center_cart_A=(0.0, 0.0, 0.0),
            cutoff_radius_A=18.0,
            exclude_positions_A=[(0.0, 0.0, 0.0), (0.25 * 3.5668, 0.25 * 3.5668, 0.25 * 3.5668)],
            seed=42,
        )
        assert bath["n_nuclear_spins"] > 10
        assert set(bath["isotopes"]) == {"13C"}


    # ============================================================================
    # 3. F10: Disordered-Lattice Excitation Migration KMC & Master Equation
    # ============================================================================


    def test_f10_kmc_all_five_acceptance_criteria(self) -> None:
        # (5) Upfront resource estimation via unified estimate_resources
        sp_est = eq.ExcitationKMCSpec(supercell=(40, 40, 40), concentration=0.01)
        est = eq.estimate_resources(sp_est, solver="kmc", n_temperatures=16)
        assert est["eligible"] is True and est["estimated_memory_mib"] > 0.0 and est["estimated_wall_time_s"] > 0.0

        # (1) Fast-migration sigma -> 0 limit matches F9 RateEquationEngine
        sp_fast = eq.ExcitationKMCSpec(
            supercell=(9, 9, 3),
            concentration=0.03,
            strain_sigma_K=0.0,
            phonon_exponent_p=1.0,
            distance_law="exchange",
            W0_exchange_per_s=8.0e5,
            bohr_radius_A=5.5,
            single_to_trap_prefactor=0.003,
            cutoff_radius_A=13.0,
            n_realizations=1,
            n_walkers_per_realization=7000,
            max_steps_per_walker=14000,
            normalize_at_K=None,
            seed=2026,
        )
        temps = [30.0, 70.0, 150.0]
        res_fast = eq.run_excitation_migration_kmc(sp_fast, temps, include_master_equation_check=True)
        f9_eng, f9_prm = eq.build_matched_mean_field_f9_engine(res_fast["networks"])
        f9_obs = f9_eng.solve_steady_state(temps, f9_prm)["observables"]
        assert np.allclose(res_fast["master_equation_comparison"]["ratios_mean"]["N1/R"], f9_obs["N1/R"], rtol=0.03)
        assert np.allclose(res_fast["ratios_mean"]["N1/R"], f9_obs["N1/R"], rtol=0.10)

        # (2) & (4) Disordered lattice with F7 gating: KMC matches direct Master Equation & is bit-for-bit reproducible
        sp_dis = eq.ExcitationKMCSpec(
            supercell=(8, 8, 3),
            concentration=0.025,
            strain_sigma_K=22.0,
            strain_corr_length_A=3.5,
            C6_A6_per_s=1.2e8,
            cutoff_radius_A=12.0,
            f7_acceptor_models={"N1": "3nn", "N2": "4nn"},
            n_realizations=3,
            n_walkers_per_realization=2000,
            max_steps_per_walker=15000,
            seed=777,
        )
        t_grid = np.linspace(0.0, 0.004, 31)
        res_dis1 = eq.run_excitation_migration_kmc(sp_dis, [25.0, 80.0, 160.0], pulsed_time_grid_s=t_grid, include_master_equation_check=True)
        res_dis2 = eq.run_excitation_migration_kmc(sp_dis, [25.0, 80.0, 160.0], pulsed_time_grid_s=t_grid)
        assert np.array_equal(res_dis1["ratios_mean"]["N1/R"], res_dis2["ratios_mean"]["N1/R"])
        assert res_dis1["certificate"]["max_detailed_balance_rel_error"] < 1.0e-12

        diff_n1 = np.abs(res_dis1["ratios_mean"]["N1/R"] - res_dis1["master_equation_comparison"]["ratios_mean"]["N1/R"])
        tol_n1 = np.maximum(3.5 * res_dis1["ratios_se"]["N1/R"], 0.05 * np.maximum(0.1, res_dis1["master_equation_comparison"]["ratios_mean"]["N1/R"]))
        assert np.all(diff_n1 <= tol_n1)

        # Effective JI rates: 6 free parameters on 6 ratios interpolate the KMC data exactly (no residual
        # dof), so the fit itself validates nothing. Validate on held-out temperatures instead, with a
        # negative control (a KMC run with 0.25x the C6 transfer rate must NOT be predicted).
        ho_temps = [50.0, 120.0]
        res_ho = eq.run_excitation_migration_kmc(sp_dis, ho_temps, pulsed_time_grid_s=t_grid)
        eff = eq.extract_effective_ji_rates_from_kmc(res_dis1, holdout_kmc_result=res_ho)
        assert eff["residual_dof"] == 0 and "not validated" in eff["validation_note"]
        sp_wrong = eq.ExcitationKMCSpec(
            supercell=(8, 8, 3),
            concentration=0.025,
            strain_sigma_K=22.0,
            strain_corr_length_A=3.5,
            C6_A6_per_s=3.0e7,
            cutoff_radius_A=12.0,
            f7_acceptor_models={"N1": "3nn", "N2": "4nn"},
            n_realizations=3,
            n_walkers_per_realization=2000,
            max_steps_per_walker=15000,
            seed=777,
        )
        res_wrong = eq.run_excitation_migration_kmc(sp_wrong, ho_temps, pulsed_time_grid_s=t_grid)
        eff_wrong = eq.extract_effective_ji_rates_from_kmc(res_dis1, holdout_kmc_result=res_wrong)
        # tuned: measured max z ~ 2.20 (same spec) vs 8.17 (C6 x 0.25)
        assert_falsifiable(
            lambda e: e["holdout_validation"]["max_z"] <= 3.0, eff, eff_wrong, what="KMC effective-rate hold-out"
        )

        # (3) Closed system relaxes to site-energy Boltzmann distribution
        sp_closed = eq.ExcitationKMCSpec(
            supercell=(5, 5, 2),
            concentration=0.04,
            strain_sigma_K=30.0,
            C6_A6_per_s=5.0e8,
            cutoff_radius_A=12.0,
            closed_system=True,
            n_realizations=1,
            n_walkers_per_realization=3000,
            max_steps_per_walker=6000,
            max_time_s=0.02,
            seed=99,
        )
        net_c = eq.build_excitation_network(sp_closed)
        me_c = eq.solve_excitation_network_master_equation(net_c, 40.0)
        kmc_c = eq.run_excitation_migration_kmc(sp_closed, [40.0])
        assert me_c["boltzmann_tv_distance"] < 1.0e-11
        assert kmc_c["closed_system_boltzmann_tv_mean"][0] < 0.03

    def test_f10_kmc_separate_phonon_exponents_trap_cutoffs_and_excited_manifold(self) -> None:
        sp_base = eq.ExcitationKMCSpec(
            supercell=(7, 7, 3),
            concentration=0.025,
            strain_sigma_K=12.0,
            C6_A6_per_s=1.5e8,
            cutoff_radius_A=12.0,
            trap_min_distance_A=4.2,
            max_trap_base_rate_per_s=5.0e5,
            donor_phonon_exponent_p=0.0,
            trap_phonon_exponent_p=1.0,
            f7_acceptor_models={"N1": "3nn", "N2": "4nn"},
            f7_excited_models={"N2": "4nn"},
            f7_zpl_window_cm_inv=None,
            n_realizations=3,
            n_walkers_per_realization=2500,
            max_steps_per_walker=15000,
            normalize_at_K=None,
            seed=2027,
        )
        sp_zpl = eq.ExcitationKMCSpec(
            supercell=(7, 7, 3),
            concentration=0.025,
            strain_sigma_K=12.0,
            C6_A6_per_s=1.5e8,
            cutoff_radius_A=12.0,
            trap_min_distance_A=4.2,
            max_trap_base_rate_per_s=5.0e5,
            donor_phonon_exponent_p=0.0,
            trap_phonon_exponent_p=1.0,
            f7_acceptor_models={"N1": "3nn", "N2": "4nn"},
            f7_excited_models={"N2": "4nn"},
            f7_zpl_window_cm_inv=2.0,
            n_realizations=3,
            n_walkers_per_realization=2500,
            max_steps_per_walker=15000,
            normalize_at_K=None,
            seed=2027,
        )
        res_base = eq.run_excitation_migration_kmc(sp_base, [20.0, 80.0], include_master_equation_check=True)
        res_zpl = eq.run_excitation_migration_kmc(sp_zpl, [20.0, 80.0], include_master_equation_check=True)
        assert res_zpl["certificate"]["max_detailed_balance_rel_error"] < 1.0e-12
        # definition: total photon emission fractions sum to unity even when ZPL branching is applied to ratios
        tot_em_zpl = sum(res_zpl["emission_fractions_mean"][ch][1] for ch in ("R", "N1", "N2", "cluster"))
        assert abs(tot_em_zpl - 1.0) < 1.0e-12
        # analytic: KMC N2/R agrees with paired exact Master Equation under ZPL branching
        diff_n2 = np.abs(res_zpl["ratios_mean"]["N2/R"] - res_zpl["master_equation_comparison"]["ratios_mean"]["N2/R"])
        tol_n2 = np.maximum(
            3.5 * res_zpl["ratios_se"]["N2/R"],
            0.05 * np.maximum(0.05, res_zpl["master_equation_comparison"]["ratios_mean"]["N2/R"]),
        )
        assert np.all(diff_n2 <= tol_n2)
        # analytic: thermally populated upper 4nn excited states reduce 80 K narrow-ZPL N2/R relative to total-band N2/R
        assert res_zpl["zpl_branching_factors"]["N2"][1] < 0.8
        assert res_zpl["master_equation_comparison"]["ratios_mean"]["N2/R"][1] < res_base["master_equation_comparison"]["ratios_mean"]["N2/R"][1]

        # Closed-system Master Equation relaxes to exact Boltzmann distribution including z_exc(T)
        sp_cl = eq.ExcitationKMCSpec(
            supercell=(5, 5, 2),
            concentration=0.04,
            strain_sigma_K=20.0,
            C6_A6_per_s=5.0e8,
            cutoff_radius_A=12.0,
            trap_min_distance_A=4.2,
            max_trap_base_rate_per_s=5.0e5,
            donor_phonon_exponent_p=0.0,
            trap_phonon_exponent_p=1.0,
            f7_acceptor_models={"N1": "3nn", "N2": "4nn"},
            f7_excited_models={"N2": "4nn"},
            closed_system=True,
            seed=101,
        )
        net_cl = eq.build_excitation_network(sp_cl)
        me_cl = eq.solve_excitation_network_master_equation(net_cl, 50.0)
        assert me_cl["max_detailed_balance_rel_error"] < 1.0e-12
        assert me_cl["boltzmann_tv_distance"] < 1.0e-11


    # ============================================================================
    # 4. F19 Primary Gate: CCE Hahn-Echo T2 (Diamond NV^- pyCCE & Kanai PNAS 2022)
    # ============================================================================


    def test_f19_cce_diamond_nv_pycce_and_kanai2022_hosts(self) -> None:
        # ref: Kanai et al., PNAS 119, e2121808119 (2022) & Onizhuk et al., PRX Quantum 2, 010311 (2021) (diamond NV^- T2 ~ 0.89 ms)
        res_nv = eq.compute_cce_hahn_echo_t2("diamond_nv_minus", b_field_T=0.05, n_realizations=14, order=2, seed=2026)
        assert 0.72 <= res_nv["T2_ms"] <= 1.08
        assert res_nv["T2_se_ms"] > 0.0
        assert 1.5 <= res_nv["stretch_exponent"] <= 3.2

        # ref: Kanai et al., PNAS 119, e2121808119 (2022) Fig. 1b (S=1/2 at 5 T: 4H-SiC 1.35 ms > Si 1.24 ms > diamond 0.97 ms >> hBN ~30 us)
        # Note: silicon_defect with B || [001] & S=1 gives ~2.0 ms, while B || [111] drops below 4H-SiC (~1.1 ms).
        kanai = eq.compare_host_coherence_kanai2022(n_realizations=8, b_field_T=5.0, seed=2026)
        t2_by_host = {r["host_preset"]: r["T2_ms"] for r in kanai["summary_table"]}
        assert t2_by_host["silicon_defect"] > t2_by_host["4h_sic_divacancy"] > t2_by_host["diamond_nv_minus"] > 5.0 * t2_by_host["hbn_vb_minus"]
        assert 0.015 <= t2_by_host["hbn_vb_minus"] <= 0.060

        inv_s3 = float(1.0 / np.sqrt(3.0))
        res_si_111 = eq.compute_cce_hahn_echo_t2(
            "silicon_defect", b_field_T=(5.0 * inv_s3, 5.0 * inv_s3, 5.0 * inv_s3), n_realizations=8, order=2, seed=2026
        )
        assert res_si_111["T2_ms"] < t2_by_host["4h_sic_divacancy"]


    # ============================================================================
    # 5. F18, F17 & F20: Symmetry Screening, d^-4 Relaxometry & ODMR Uncertainty
    # ============================================================================


    def test_f18_nv_c3v_symmetry_screening_and_exclusions(self) -> None:
        nv = eq.screen_known_defect_preset("nv_minus")
        assert nv["verdict"] == "candidate_possible"
        opt = next(t for t in nv["optical_transitions"] if {t["initial"], t["final"]} == {"3A2", "3E"})
        assert opt["E1_allowed"] is True and opt["allowed_polarizations"] == ["sigma_xy"]

        isc_up = next(p for p in nv["isc_pathways"] if p["from"] == "3E" and p["to"] == "1A1")
        assert isc_up["spin_selective_first_order_soc"] is True
        assert isc_up["high_spin_sublevel_allowability"] == {"ms=0": False, "ms=+-1": True}

        assert eq.screen_known_defect_preset("td_unstrained_triplet")["verdict"] == "excluded"


    def test_f17_uncorrelated_2d_sheet_d_minus_4_and_nmr_bridge(self) -> None:
        sheet = eq.evaluate_uncorrelated_2d_sheet_t1_rate([15.0, 25.0, 45.0, 80.0], nv_axis=(0.0, 0.0, 1.0), n_q_axis=101)
        assert abs(sheet["fitted_log_log_exponent"] + 4.0) < 1.0e-3
        assert sheet["max_relative_error"] < 1.0e-3

        spec_mb = eq.SpinModelSpec(family="heisenberg_xyz_chain", l1=4, bc_x="periodic", J=1.0)
        bridge = eq.evaluate_defect_relaxometry_and_nmr_bridge(spec_mb, standoff_distance_angstrom=8.0, temperatures_K=(15.0,))
        assert bridge["sensor_stray_field_t1_rate_per_s"][0] > 0.0
        assert bridge["nmr_inv_t1_per_s"][0] > 0.0
        assert bridge["cw_odmr_comparison"]["peak_contrast_with_sample"] < bridge["cw_odmr_comparison"]["peak_contrast_baseline"]


    def test_f20_odmr_uncertainty_zero_width_and_finite_differences(self) -> None:
        base_nv = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=None)
        f_grid = np.linspace(2805.0, 2935.0, 81)
        cw_ref = eq.ODMRProbe.from_optical_cycle(base_nv).cw_spectrum(f_grid, laser_rate_per_us=1.5, mw_rabi_MHz=2.0)
        c_ref = float(np.max(np.abs(cw_ref["contrast"])))

        res_z = eq.evaluate_odmr_parameter_uncertainty(
            base_nv,
            distributions={"isc_upper_ms1_per_us": {"kind": "gaussian", "mean": 80.0, "sigma": 0.0}},
            freqs_MHz=f_grid,
            laser_rate_per_us=1.5,
            mw_rabi_MHz=2.0,
        )
        assert abs(res_z["distribution_summary"]["peak_contrast_mean"] - c_ref) < 1.0e-13
        assert res_z["scope_boundary"] == "candidate_exclusion_and_sensitivity_analysis_only"

        h = 1.0e-3
        cp = float(
            np.max(
                np.abs(
                    eq.ODMRProbe.from_optical_cycle(
                        eq.apply_optical_cycle_parameter_overrides(base_nv, {"isc_upper_ms1_per_us": 80.0 + h})
                    ).cw_spectrum(f_grid, laser_rate_per_us=1.5, mw_rabi_MHz=2.0)["contrast"]
                )
            )
        )
        cm = float(
            np.max(
                np.abs(
                    eq.ODMRProbe.from_optical_cycle(
                        eq.apply_optical_cycle_parameter_overrides(base_nv, {"isc_upper_ms1_per_us": 80.0 - h})
                    ).cw_spectrum(f_grid, laser_rate_per_us=1.5, mw_rabi_MHz=2.0)["contrast"]
                )
            )
        )
        fd_manual = (cp - cm) / (2.0 * h)
        fd_reported = res_z["sensitivity_analysis"]["parameters"]["isc_upper_ms1_per_us"]["d_contrast_d_param"]
        assert abs(fd_reported - fd_manual) / abs(fd_manual) < 1.0e-4


if __name__ == "__main__":
    unittest.main()
