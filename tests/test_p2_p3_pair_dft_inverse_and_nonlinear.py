# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Stage P2–P3 acceptance gate tests (`F8`, `F21`, `F22`, `F13`) executed strictly on 1 CPU with
zero external runtime dependencies:

  1. `F8` (Microscopic two-site pair exchange):
     - `estimate_resources` predicts runtime and memory upfront for the `38,760`-dimensional
       5-orbital `d^3 - d^3` (`Cr^3+ - Cr^3+`) two-site Fock space.
     - Exact `SO(3)` rotational covariance of `slater_koster_dp_matrix` and `slater_koster_dd_matrix`,
       corundum CIF `1nn` (face-sharing) & `2nn` (edge-sharing) non-ideal geometry hopping,
       Wannier90 `*_hr.dat` pair hopping extraction, and `0 GPa -> 2 GPa` hydrostatic compression trends.
     - Consistency between `exact_lowdin` (`38,760`-dim sector-factored Block Krylov) and
       `second_order_sw` on the 16-state `^4A_2 x ^4A_2` ground manifold.
     - 32-dimensional resonant excited-pair `(^2E x ^4A_2) (+) (^4A_2 x ^2E)` effective Hamiltonian
       (`downfold_excited_pair_exchange`), bridging directly to `RubyPairSpec` / `RubyPairModel` (`F7`).
  2. `F21` (External DFT-linked defect candidate enumeration & mandatory provenance):
     - `DefectStructureBuilder` / `enumerate_defect_candidates` across diamond (`V_C`, `N_C`,
       `N_C-V_C` in `C3v`, `Si_split-2V_C` in `D3d`), `4H-SiC` (`V_Si-V_C` axial `C3v` vs basal `Cs`),
       and `hBN` (`C_B-V_N` in `C2v`).
     - Zero-dependency `QE pw.x`, `QE-GIPAW`, `PyZFS`, `WEST`, and `doped`/`pymatgen` exporters.
     - `parse_pyzfs_output` and `ingest_defect_dft_results` enforcing mandatory provenance tags
       (refusing untagged parameters) and bridging into `F18`, `F19`, `F14`/`F20`, and `F22`.
  3. `F22` (Inverse problems on `F6`):
     - Version 1: Single-crystal NMR rotation inversion (`fit_rotation_pattern_tensors`) recovering
       identifiable `K` and `nu_Q` components, auditing unidentifiable directions, and supporting
       first-principles Gaussian priors on unmeasured components.
     - Version 2: `invert_odmr_parameters` recovering `(zfs_D_GHz, zfs_E_GHz, g_iso, dephasing, ISC)`
       from CW ODMR spectra regularized by `F21` first-principles `PyZFS` / `GIPAW` priors while
       distinguishing data-identified vs prior-stabilized rate combinations.
  4. `F13` (Nonlinear pair-pair Auger & excitation-density-dependent quenching):
     - `F9` `RateEquationEngine.solve_nonlinear_steady_state` & `solve_nonlinear_transient`
       converging to linear `F9` as pump power `-> 0` and reproducing pump-power suppression of
       `N1/R` and `N2/R`.
     - `F10` `run_interacting_excitation_kmc` multi-excitation BKL dynamics converging to the exact
       linear master equation at low pump power and exhibiting pair-pair Auger quenching at high
       excitation density.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise.downfolding import _d_orbital_rotation_matrix


class TestP2P3PairDftInverseAndNonlinear(unittest.TestCase):
    def test_f8_resource_estimate_38760_lowdin_vs_sw_and_corundum_2gpa_trend(self) -> None:
        # 1. Upfront resource prediction for 38,760-dimensional d^3 - d^3 pair calculation
        est_ex = eq.estimate_resources(
            {
                "family": "two_site_downfolding",
                "shell": "Cr3+",
                "method": "exact_lowdin",
                "max_exact_2site_dim": 40000,
            }
        )
        est_sw = eq.estimate_resources(
            {"family": "two_site_downfolding", "shell": "Cr3+", "method": "second_order_sw"}
        )
        assert est_ex["cluster_hilbert_dim"] == 38760
        assert est_ex["single_site_dims"] == (120, 120)
        assert est_ex["target_subspace_dim"] == 16
        assert est_ex["eligible"] is True
        assert est_ex["estimated_memory_mib"] > 50.0
        assert est_ex["estimated_wall_time_s"] > est_sw["estimated_wall_time_s"] > 0.0

        # 2. Exact SO(3) rotational covariance of Slater-Koster d-p and d-d tables
        ang = 0.73
        rot = np.array(
            [
                [math.cos(ang), -math.sin(ang), 0.0],
                [math.sin(ang) * 0.8, math.cos(ang) * 0.8, -0.6],
                [math.sin(ang) * 0.6, math.cos(ang) * 0.6, 0.8],
            ],
            dtype=np.float64,
        )
        d_rot = _d_orbital_rotation_matrix(rot)
        r_vec = np.array([0.85, -1.15, 1.32], dtype=np.float64)
        t_dp_0 = eq.slater_koster_dp_matrix(r_vec, V_pds_meV=-1850.0, V_pdp_meV=950.0)
        t_dp_r = eq.slater_koster_dp_matrix(rot @ r_vec, V_pds_meV=-1850.0, V_pdp_meV=950.0)
        assert np.allclose(d_rot.T @ t_dp_r @ rot, t_dp_0, atol=1.0e-11)

        t_dd_0 = eq.slater_koster_dd_matrix(r_vec, V_dds_meV=-550.0, V_ddp_meV=300.0, V_ddd_meV=-60.0)
        t_dd_r = eq.slater_koster_dd_matrix(rot @ r_vec, V_dds_meV=-550.0, V_ddp_meV=300.0, V_ddd_meV=-60.0)
        assert np.allclose(d_rot.T @ t_dd_r @ d_rot, t_dd_0, atol=1.0e-11)

        # 3. Corundum non-ideal face-sharing (1nn) & edge-sharing (2nn) geometry + Wannier90 hr.dat input
        sk_1nn = eq.build_corundum_pair_hopping_matrix("corundum", shell_index=1)
        sk_2nn = eq.build_corundum_pair_hopping_matrix("corundum", shell_index=2)
        assert sk_1nn["hopping_matrix_meV"].dtype == np.float64
        assert sk_1nn["direct_dd_matrix_meV"].dtype == np.float64
        assert sk_1nn["oxygen_dpd_matrix_meV"].dtype == np.float64
        assert sk_1nn["sharing_topology"] == "face_sharing"
        assert sk_1nn["shared_anion_count"] == 3
        assert 80.0 < sk_1nn["bridging_angles_deg"][0] < 89.0  # away from 90 deg
        assert sk_2nn["sharing_topology"] == "edge_sharing"
        assert sk_2nn["shared_anion_count"] == 2
        assert 90.5 < sk_2nn["bridging_angles_deg"][0] < 98.0  # away from 90/180 deg

        hr_lines = ["test wannier90 two-site d-block", "10", "1", "1"]
        t_ref_5 = np.real(sk_1nn["hopping_matrix_meV"])
        for m_i in range(10):
            for n_i in range(10):
                val_ev = 0.0
                if m_i < 5 and n_i >= 5:
                    val_ev = -float(t_ref_5[m_i, n_i - 5]) * 1.0e-3
                elif m_i >= 5 and n_i < 5:
                    val_ev = -float(t_ref_5[n_i, m_i - 5]) * 1.0e-3
                hr_lines.append(f"0 0 0 {m_i + 1} {n_i + 1} {val_ev:.10f} 0.0")
        t_from_w90 = eq.extract_wannier_pair_hopping_matrix(
            {"wannier_hr_text": "\n".join(hr_lines), "R": (0, 0, 0)}, n_orb=5
        )
        assert np.allclose(t_from_w90, sk_1nn["hopping_matrix_meV"], atol=1.0e-6)

        # 4. 38,760-dimensional d^3 - d^3 (^4A_2 x ^4A_2, 16 states): exact_lowdin vs second_order_sw
        cr = eq.solve_single_ion(
            {
                "shell": "Cr3+",
                "U": 4500.0,
                "soc": 21.0,
                "crystal_field": {
                    "ten_Dq": 2230.0,
                    "racah_B": 80.0,
                    "racah_C": 390.0,
                    "trigonal_v": 99.0,
                    "trigonal_v_prime": 55.0,
                },
            }
        )
        b_sw = eq.downfold_two_site_exchange(
            cr,
            {"geometry": "corundum_sk", "shell_index": 1, "pressure_GPa": 0.0},
            keep={"label": "4A2"},
            method="second_order_sw",
        )
        b_ex = eq.downfold_two_site_exchange(
            cr,
            {"geometry": "corundum_sk", "shell_index": 1, "pressure_GPa": 0.0},
            keep={"label": "4A2"},
            method="exact_lowdin",
            max_exact_2site_dim=40000,
        )
        assert b_ex.cluster_hilbert_dim == 38760
        assert b_ex.certificate.target_dim == 16
        assert b_ex.certificate.passed_guardrail
        assert b_ex.J_meV > 20.0 and b_sw.J_meV > 20.0
        # definition: in_unit("cm-1") matches convert_energy(..., "meV", "cm-1")
        assert abs(b_sw.in_unit("cm-1")["J"] - eq.convert_energy(b_sw.J_meV, "meV", "cm-1")) < 1.0e-12
        rel_diff = abs(b_ex.J_meV - b_sw.J_meV) / abs(b_ex.J_meV)
        assert rel_diff < 0.06  # exact_lowdin and second_order_sw agree to ~3% O(t^4/U^3)

        # 5. Hydrostatic 2 GPa pressure trend on 1nn and 2nn exchange
        b_1nn_2gpa = eq.downfold_two_site_exchange(
            cr,
            {"geometry": "corundum_sk", "shell_index": 1, "pressure_GPa": 2.0},
            keep={"label": "4A2"},
            method="second_order_sw",
        )
        b_2nn_0gpa = eq.downfold_two_site_exchange(
            cr,
            {"geometry": "corundum_sk", "shell_index": 2, "pressure_GPa": 0.0},
            keep={"label": "4A2"},
            method="second_order_sw",
        )
        b_2nn_2gpa = eq.downfold_two_site_exchange(
            cr,
            {"geometry": "corundum_sk", "shell_index": 2, "pressure_GPa": 2.0},
            keep={"label": "4A2"},
            method="second_order_sw",
        )
        assert b_1nn_2gpa.J_meV > b_sw.J_meV
        assert b_2nn_2gpa.J_meV > b_2nn_0gpa.J_meV


    def test_f8_excited_pair_32dim_subspace_and_ruby_pair_bridge(self) -> None:
        cr = eq.solve_single_ion(
            {
                "shell": "Cr3+",
                "U": 4500.0,
                "soc": 21.0,
                "crystal_field": {
                    "ten_Dq": 2230.0,
                    "racah_B": 80.0,
                    "racah_C": 390.0,
                    "trigonal_v": 99.0,
                    "trigonal_v_prime": 55.0,
                },
            }
        )
        gnd_1nn = eq.downfold_two_site_exchange(
            cr, {"geometry": "corundum_sk", "shell_index": 1}, keep={"label": "4A2"}, method="second_order_sw"
        )
        exc_1nn = eq.downfold_excited_pair_exchange(
            cr,
            {"geometry": "corundum_sk", "shell_index": 1},
            ground_keep={"label": "4A2"},
            excited_keep={"label": "2E"},
            method="second_order_sw",
        )
        assert exc_1nn.cluster_hilbert_dim == 38760
        assert exc_1nn.sector_dim == 16
        assert exc_1nn.total_target_dim == 32
        assert exc_1nn.effective_hamiltonian_meV.shape == (32, 32)
        assert np.allclose(
            exc_1nn.effective_hamiltonian_meV,
            exc_1nn.effective_hamiltonian_meV.conj().T,
            atol=1.0e-12,
        )
        assert exc_1nn.V_res_rms_meV > 1.0
        assert 2.0 < exc_1nn.delta_2E_meV < 5.0
        # definition: ExcitedPairExchangeResult.in_unit("cm-1") matches convert_energy(..., "meV", "cm-1")
        assert abs(exc_1nn.in_unit("cm-1")["delta_2E"] - eq.convert_energy(exc_1nn.delta_2E_meV, "meV", "cm-1")) < 1.0e-12

        # Bridge directly to F7 RubyPairSpec / RubyPairModel
        rp_spec = exc_1nn.to_ruby_pair_spec(gnd_1nn, pair_type="1nn")
        rp_mod = eq.RubyPairModel(rp_spec)
        assert rp_spec.source == "downfolded_f8"
        assert rp_mod.excited_hamiltonian_cm_inv().shape == (32, 32)

        # Non-perturbative exact_lowdin vs second_order_sw cross-check on full 10-state first excited t2g^3 shell (dim_2site = 924)
        t2g3 = eq.solve_single_ion({"shell": "t2g3", "U": 5000.0, "hund": 600.0, "soc": 10.0})
        exc_sw_t2g = eq.downfold_excited_pair_exchange(
            t2g3,
            {"angle": 180, "t_pi": 35.0},
            ground_keep=4,
            excited_keep={"levels": list(range(4, 14))},
            method="second_order_sw",
        )
        exc_ex_t2g = eq.downfold_excited_pair_exchange(
            t2g3,
            {"angle": 180, "t_pi": 35.0},
            ground_keep=4,
            excited_keep={"levels": list(range(4, 14))},
            method="exact_lowdin",
        )
        assert np.allclose(exc_sw_t2g.eigenvalues_rel_meV, exc_ex_t2g.eigenvalues_rel_meV, atol=0.05)


    def test_f21_defect_candidate_enumeration_exporters_and_provenance_guardrail(self) -> None:
        builder = eq.DefectStructureBuilder("diamond", supercell=(2, 2, 2))
        cands = builder.enumerate(
            vacancies=["C"],
            substitutions={"C": ["N"]},
            pair_complexes=[
                {
                    "host_element_1": "C",
                    "defect_1": "N",
                    "host_element_2": "C",
                    "defect_2": "vacancy",
                    "max_distance_A": 1.8,
                }
            ],
            split_vacancies=[{"host_element": "C", "dopant": "Si", "max_distance_A": 1.8}],
        )
        by_kind = {c.defect_kind: c for c in cands}
        assert by_kind["vacancy"].candidate_point_group == "Td"
        assert len(by_kind["vacancy"].defect_supercell.sites) == 63
        assert by_kind["substituent_vacancy_pair"].candidate_point_group == "C3v"
        assert by_kind["split_vacancy"].candidate_point_group == "D3d"

        # 4H-SiC axial (C3v) vs basal (Cs) divacancies and hBN in-plane C2v complex
        sic_vv = eq.enumerate_defect_candidates(
            "4h-sic",
            supercell=(2, 2, 1),
            pair_complexes=[
                {
                    "host_element_1": "Si",
                    "defect_1": "vacancy",
                    "host_element_2": "C",
                    "defect_2": "vacancy",
                    "max_distance_A": 2.1,
                }
            ],
        )
        pgs_sic = {c.candidate_point_group for c in sic_vv}
        assert "C3v" in pgs_sic and "Cs" in pgs_sic

        # External DFT exporters (zero external dependencies)
        nv_cand = by_kind["substituent_vacancy_pair"]
        qe_bundle = eq.export_defect_qe_inputs(nv_cand, charge_state=-1, spin_multiplicity=3)
        assert "tot_charge = -1.0" in qe_bundle["qe_pw_input"]
        assert "CELL_PARAMETERS (angstrom)" in qe_bundle["qe_pw_input"]
        assert "&INPUTGIPAW" in qe_bundle["qe_gipaw_hyperfine_input"]
        doped_spec = eq.export_doped_defect_spec(nv_cand, charge_states=(-1, 0, 1))
        assert doped_spec["finite_size_correction"] == "external_FNV_eFNV"

        # Mandatory provenance guardrail: untagged floats or dicts missing 'source' MUST be refused!
        with self.assertRaisesRegex(ValueError, "provenance guardrail"):
            eq.ingest_defect_dft_results(nv_cand, g_iso=2.0028)
        with self.assertRaisesRegex(ValueError, "provenance guardrail"):
            eq.ingest_defect_dft_results(nv_cand, extra_parameters={"k_rad_per_us": {"value": 65.0}})

        pyzfs_log = (
            "PyZFS summary\n"
            "D tensor (MHz):\n"
            "  -958.0   0.0    0.0\n"
            "    0.0  -954.0   0.0\n"
            "    0.0    0.0  1912.0\n"
        )
        pkg = eq.ingest_defect_dft_results(
            nv_cand,
            charge_state=-1,
            ground_spin=1.0,
            pyzfs_ground=pyzfs_log,
            g_iso={"value": 2.0028, "source": "qe_gipaw", "reference": "Gali PRB 79, 235210 (2009)"},
            zpl_eV={"value": 1.945, "source": "west_tddft", "reference": "Jin et al. PRMaterials 2021"},
            extra_parameters={
                "k_rad_per_us": {"value": 65.0, "source": "literature", "reference": "Robledo NJP 2011"},
                "k_isc_ms0_per_us": {"value": 8.0, "source": "literature", "reference": "Robledo NJP 2011"},
                "k_isc_ms1_per_us": {"value": 53.0, "source": "literature", "reference": "Robledo NJP 2011"},
                "k_shelf_to_ms0_per_us": {"value": 3.3, "source": "literature", "reference": "Robledo NJP 2011"},
                "k_shelf_to_ms1_per_us": {"value": 0.7, "source": "literature", "reference": "Robledo NJP 2011"},
            },
        )
        pkg.assert_complete_provenance()
        assert pkg.ground_zfs is not None and pkg.ground_zfs.source == "pyzfs"
        assert abs(pkg.ground_zfs.D_GHz - 2.868) < 1.0e-3

        # Verify F18, F19, F14/F20, and F22 bridges
        scr = pkg.to_symmetry_screening_result(electronic_states=["3A2", "3E", "1A1"])
        assert scr["verdict"] == "candidate_possible"
        cce_sp = pkg.to_cce_spec(bath_radius_A=16.0)
        assert cce_sp.order == 2 and len(cce_sp.exclude_positions_A) == 2  # definition: both vacancy and substituted N host sites excluded from 13C bath
        ocm = pkg.to_optical_cycle_model()
        cw = ocm.cw_spectrum([2868.0], mw_rabi_MHz=1.0, laser_rate_per_us=1.0)
        assert float(cw["contrast"][0]) > 0.02
        priors_f22 = pkg.to_prior_dict_for_odmr_inversion()
        assert priors_f22["zfs_D_GHz"]["provenance"]["source"] == "pyzfs"


    def test_f22_nmr_rotation_inversion_and_odmr_inversion_with_dft_priors(self) -> None:
        # 1. Version 1 (NMR single-crystal rotation tensor inversion + optional GIPAW prior stabilization)
        k_true = np.array([[0.012, 0.003, 0.0], [0.003, -0.004, 0.0], [0.0, 0.0, 0.021]], dtype=np.float64)
        q_true = np.array([[-0.18, 0.04, 0.0], [0.04, -0.12, 0.0], [0.0, 0.0, 0.30]], dtype=np.float64)
        probe_true = eq.NMRProbe("27Al", knight_shift_tensor=k_true, nu_Q_tensor_MHz=q_true)
        angs = np.linspace(0.0, 165.0, 12)
        rp_z = probe_true.rotation_pattern(angs, rotation_axis=(0.0, 0.0, 1.0), initial_direction=(1.0, 0.0, 0.0), b_ext_T=9.0)
        f_z = np.array(
            [sorted(float(t["freq_MHz"]) for t in sorted(trs, key=lambda d: -d["intensity"])[:5]) for trs in rp_z["transitions_per_angle"]],
            dtype=np.float64,
        )

        # Single-axis rotation leaves K_zz unidentifiable from data alone
        inv_1ax = eq.fit_rotation_pattern_tensors(
            "27Al",
            [{"angles_deg": angs, "rotation_axis": (0.0, 0.0, 1.0), "initial_direction": (1.0, 0.0, 0.0), "b_ext_T": 9.0, "frequencies_MHz": f_z}],
        )
        assert np.allclose(inv_1ax["K_tensor"][:2, :2], k_true[:2, :2], atol=1.0e-4)
        assert "K_zz" in inv_1ax["inactive_parameters"] or any("K_zz" in c for c in inv_1ax["unidentifiable_combinations"])

        # Supplying a first-principles GIPAW prior on K_zz stabilizes K_zz while recording that K_zz was data-inactive!
        inv_1ax_prior = eq.fit_rotation_pattern_tensors(
            "27Al",
            [{"angles_deg": angs, "rotation_axis": (0.0, 0.0, 1.0), "initial_direction": (1.0, 0.0, 0.0), "b_ext_T": 9.0, "frequencies_MHz": f_z, "sigma_MHz": 1.0e-3}],
            priors={"K_zz": {"mean": 0.021, "sigma": 0.002, "provenance": {"source": "qe_gipaw_magres", "convention": "Knight"}}},
        )
        assert abs(float(inv_1ax_prior["K_tensor"][2, 2]) - 0.021) < 1.0e-4
        assert "K_zz" in inv_1ax_prior["certificate"].data_only_inactive_parameters

        # 2. Version 2 (Prior-regularized CW ODMR Hamiltonian & rate inversion)
        base_nv = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=None)
        true_odmr_p = {
            "zfs_D_GHz": 2.870,
            "zfs_E_GHz": 0.008,
            "g_iso": 2.003,
            "dephasing_rate_per_us": 25.0,
            "isc_upper_ms1_per_us": 65.0,
        }
        true_cyc = eq.apply_optical_cycle_parameter_overrides(base_nv, true_odmr_p)
        f1 = np.linspace(2760.0, 2980.0, 45)
        f2 = np.linspace(2600.0, 3140.0, 45)
        sw1 = true_cyc.cw_spectrum(f1, b_ext_T=(0.0, 0.0, 0.0025), mw_rabi_MHz=1.5, laser_rate_per_us=1.0)
        sw2 = true_cyc.cw_spectrum(f2, b_ext_T=(0.0, 0.0, 0.0075), mw_rabi_MHz=1.5, laser_rate_per_us=1.0)

        dft_priors = {
            "zfs_D_GHz": {"mean": 2.915, "sigma": 0.15, "provenance": {"source": "pyzfs", "convention": "H=S.D.S"}},
            "zfs_E_GHz": {"mean": 0.000, "sigma": 0.05, "provenance": {"source": "pyzfs", "convention": "H=S.D.S"}},
            "g_iso": {"mean": 2.000, "sigma": 0.015, "provenance": {"source": "qe_gipaw", "convention": "Zeeman"}},
            "dephasing_rate_per_us": {"mean": 30.0, "sigma": 12.0, "provenance": {"source": "assumed", "convention": "Lindblad"}},
            "isc_upper_ms1_per_us": {"mean": 55.0, "sigma": 25.0, "provenance": {"source": "literature", "convention": "rate"}},
            "t1_rate_per_us": {"mean": 2.0e-4, "sigma": 1.0e-4, "provenance": {"source": "literature", "convention": "rate"}},
        }
        inv_odmr = eq.invert_odmr_parameters(
            base_nv,
            [
                {"frequencies_MHz": f1, "contrast": sw1["contrast"], "b_ext_T": (0.0, 0.0, 0.0025), "mw_rabi_MHz": 1.5, "laser_rate_per_us": 1.0, "sigma": 5.0e-4},
                {"frequencies_MHz": f2, "contrast": sw2["contrast"], "b_ext_T": (0.0, 0.0, 0.0075), "mw_rabi_MHz": 1.5, "laser_rate_per_us": 1.0, "sigma": 5.0e-4},
            ],
            free_parameters=("zfs_D_GHz", "zfs_E_GHz", "g_iso", "dephasing_rate_per_us", "isc_upper_ms1_per_us"),
            priors=dft_priors,
            max_iter=30,
        )
        assert abs(inv_odmr["parameters"]["zfs_D_GHz"] - 2.870) < 1.0e-3
        assert abs(inv_odmr["parameters"]["zfs_E_GHz"] - 0.008) < 1.0e-3
        assert abs(inv_odmr["parameters"]["g_iso"] - 2.003) < 5.0e-3
        assert abs(inv_odmr["parameters"]["isc_upper_ms1_per_us"] - 65.0) < 1.5
        assert inv_odmr["prior_provenance"]["zfs_D_GHz"]["source"] == "pyzfs"
        assert abs(inv_odmr["prior_pulls"]["zfs_D_GHz"] - ((2.870 - 2.915) / 0.15)) < 0.05


    def test_f13_nonlinear_auger_quenching_in_f9_and_f10(self) -> None:
        # 1. F9 nonlinear Auger steady-state & stiff transient ODE
        prm = {"D2": 80.0, "D3": 110.0, "f12": 400.0, "f13": 350.0, "g2": 20.0, "g3": 15.0, "k_aug": 5000.0}
        spec = {
            "unit": "K",
            "levels": {
                "S": {"manifold": {"Ebar": 0.0, "2Abar": 42.0}, "A_rad": 300.0, "emits": "R"},
                "pair2nn": {"E": "-D2", "A_rad": 770.0, "emits": "N1"},
                "pair4nn": {"E": "-D3", "A_rad": 900.0, "emits": "N2"},
            },
            "pump": {"S": 1000.0},
            "transfers": [
                {"from": "S", "to": "pair2nn", "law": "constant", "f0": "f12", "reverse": {"detailed_balance": True, "degeneracy_ratio": "g2"}},
                {"from": "S", "to": "pair4nn", "law": "constant", "f0": "f13", "reverse": {"detailed_balance": True, "degeneracy_ratio": "g3"}},
            ],
            "nonlinear_terms": [
                {"kind": "auger", "species_a": "pair2nn", "species_b": "pair2nn", "rate": "k_aug"},
                {"kind": "auger", "species_a": "pair4nn", "species_b": "pair4nn", "rate": "k_aug"},
            ],
            "observables": {"N1/R": "I(N1)/I(R)", "N2/R": "I(N2)/I(R)"},
            "parameters": prm,
        }
        eng = eq.RateEquationEngine(spec)
        lin = eng.solve_steady_state([45.0, 90.0], prm)
        nl_low = eng.solve_nonlinear_steady_state([45.0, 90.0], prm, pump_power_scale=1.0e-7)
        assert np.allclose(lin["observables"]["N1/R"], nl_low["observables"]["N1/R"], rtol=1.0e-5)
        assert np.allclose(lin["observables"]["N2/R"], nl_low["observables"]["N2/R"], rtol=1.0e-5)

        p_sweep = eng.solve_nonlinear_steady_state([50.0], prm, pump_power_grid=[1.0e-4, 0.1, 1.0, 10.0])
        n1_vs_p = p_sweep["observables_vs_power_and_T"]["N1/R"][:, 0]
        aug_vs_p = p_sweep["auger_quenched_fraction_vs_power_and_T"][:, 0]
        assert np.all(np.diff(n1_vs_p) < 0.0)
        assert np.all(np.diff(aug_vs_p) > 0.0)

        t_grid = np.linspace(0.0, 4.0e-3, 25)
        prm_no_aug = dict(prm, k_aug=0.0)
        tr_lin = eng.solve_pulse_response(60.0, t_grid, prm_no_aug)
        tr_nl0 = eng.solve_nonlinear_transient(60.0, t_grid, prm_no_aug, substeps_per_interval=12)
        assert np.allclose(tr_lin["intensities"]["N1"], tr_nl0["intensities"]["N1"], rtol=1.0e-3, atol=1.0e-3)

        # 2. F10 multi-excitation interacting BKL KMC
        kmc_sp = eq.ExcitationKMCSpec(supercell=(6, 6, 2), concentration=0.03, n_realizations=3, seed=42)
        root_ss = np.random.SeedSequence(42)
        me_n1, me_r = [], []
        for r_ss in root_ss.spawn(3):
            sub_net_ss, _ = r_ss.spawn(2)
            ns = int(sub_net_ss.generate_state(1, dtype=np.uint32)[0])
            net = eq.build_excitation_network(kmc_sp, realization_seed=ns)
            me = eq.solve_excitation_network_master_equation(net, 50.0)
            me_n1.append(float(me["emission_fractions"]["N1"]))
            me_r.append(float(me["emission_fractions"]["R"]))
        exact_lin_n1_r = sum(me_n1) / sum(me_r)

        int_kmc = eq.run_interacting_excitation_kmc(
            kmc_sp,
            [50.0],
            pump_rates_per_s=[0.5, 8.0e4],
            on_site_auger_rate_per_s=2.0e6,
            remote_auger_rate_per_s=5.0e5,
            auger_radius_A=12.0,
            n_events=18000,
            burn_in_events=2000,
        )
        r_low = float(int_kmc["ratios_vs_power_and_T"]["N1/R"][0, 0])
        r_high = float(int_kmc["ratios_vs_power_and_T"]["N1/R"][1, 0])
        assert abs(r_low - exact_lin_n1_r) < 0.08
        assert r_high < 0.6 * r_low
        assert float(int_kmc["auger_quenched_fraction"][0, 0]) < 5.0e-3
        assert float(int_kmc["auger_quenched_fraction"][1, 0]) > 0.25

    def test_f21_native_spacegroup_spin_dipolar_zfs_qe_wfc_and_fnv_thermodynamics(self) -> None:
        import struct

        # 1. Native crystal space-group symmetry discovery resolves h vs k Wyckoff sites and all 4 PL1-PL4 4H-SiC divacancies
        sic_all = eq.enumerate_defect_candidates(
            "4h-sic",
            supercell=(2, 2, 1),
            vacancies=["Si"],
            pair_complexes=[
                {
                    "host_element_1": "Si",
                    "defect_1": "vacancy",
                    "host_element_2": "C",
                    "defect_2": "vacancy",
                    "max_distance_A": 2.1,
                }
            ],
        )
        v_si = [c for c in sic_all if c.defect_kind == "vacancy"]
        vv_4h = [c for c in sic_all if c.defect_kind == "divacancy"]
        assert len(v_si) == 2  # h and k inequivalent Si vacancies
        assert len(vv_4h) == 4  # hh, kk (C3v axial) + hk, kh (Cs basal)
        assert sum(1 for c in vv_4h if c.candidate_point_group == "C3v") == 2
        assert sum(1 for c in vv_4h if c.candidate_point_group == "Cs") == 2

        # 2. Native pure-NumPy McWeeny-Mizuno spin-spin dipolar ZFS vs analytical point-dipole formula (-1.5 * 52041.0315 / R^3 MHz)
        box_L = 15.0
        lat = np.diag([box_L, box_L, box_L])
        n_g = 36
        coords = (np.arange(n_g, dtype=np.float64) / float(n_g)) * box_L
        x_g, y_g, z_g = np.meshgrid(coords, coords, coords, indexing="ij")
        sep_R = 3.6
        sig_orb = 0.55  # 6.5 sigma separation (Newton shell theorem exact) + smooth G-space decay
        psi1 = np.exp(
            -((x_g - 7.5) ** 2 + (y_g - 7.5) ** 2 + (z_g - (7.5 - 0.5 * sep_R)) ** 2)
            / (2.0 * sig_orb ** 2)
        )
        psi2 = np.exp(
            -((x_g - 7.5) ** 2 + (y_g - 7.5) ** 2 + (z_g - (7.5 + 0.5 * sep_R)) ** 2)
            / (2.0 * sig_orb ** 2)
        )

        zfs_orb = eq.compute_spin_dipolar_zfs_from_orbitals(
            lat, [psi1, psi2], g_electron=2.00231930436256
        )
        d_exact_mhz = -1.5 * 52041.0315 / (sep_R ** 3)
        assert zfs_orb.source == "equipoise_abinitio_ss_zfs"
        assert abs(zfs_orb.D_MHz - d_exact_mhz) / abs(d_exact_mhz) < 5.0e-3
        assert abs(zfs_orb.E_MHz) < 1.0e-3

        # Direct QE 7.x Fortran unformatted binary wfc1.dat (gamma_only = .TRUE.) round-trip -> spin-dipolar ZFS
        c1_fft = np.fft.fftn(psi1) / float(n_g ** 3)
        c2_fft = np.fft.fftn(psi2) / float(n_g ** 3)
        mills, ev1, ev2 = [], [], []
        freq_i = np.round(np.fft.fftfreq(n_g) * n_g).astype(int)
        for ix, hx in enumerate(freq_i):
            if abs(hx) >= n_g // 2:
                continue
            for iy, hy in enumerate(freq_i):
                if abs(hy) >= n_g // 2:
                    continue
                for iz, hz in enumerate(freq_i):
                    if abs(hz) >= n_g // 2:
                        continue
                    if (hx > 0) or (hx == 0 and hy > 0) or (hx == 0 and hy == 0 and hz >= 0):
                        mills.append((hx, hy, hz))
                        ev1.append(c1_fft[ix, iy, iz])
                        ev2.append(c2_fft[ix, iy, iz])
        igwx = len(mills)

        def _f_rec(payload: bytes) -> bytes:
            return struct.pack("<I", len(payload)) + payload + struct.pack("<I", len(payload))

        b_bohr_inv = (2.0 * math.pi * np.linalg.inv(lat / 0.529177210903).T).astype("<f8")
        wfc_bin = b"".join(
            [
                _f_rec(struct.pack("<i3diid", 1, 0.0, 0.0, 0.0, 1, 1, 1.0)),
                _f_rec(struct.pack("<4i", igwx, igwx, 1, 2)),
                _f_rec(b_bohr_inv.tobytes()),
                _f_rec(np.asarray(mills, dtype="<i4").tobytes()),
                _f_rec(np.asarray(ev1, dtype="<c16").tobytes()),
                _f_rec(np.asarray(ev2, dtype="<c16").tobytes()),
            ]
        )
        wfc_parsed = eq.parse_qe_wfc_dat(wfc_bin, fft_grid=(n_g, n_g, n_g))
        zfs_wfc = eq.compute_spin_dipolar_zfs_from_orbitals(
            wfc_parsed["lattice_vectors_angstrom"],
            [wfc_parsed["orbitals_by_band"][0], wfc_parsed["orbitals_by_band"][1]],
        )
        assert abs(zfs_wfc.D_MHz - zfs_orb.D_MHz) < 0.25

        # Gaussian .cube volumetric parser check
        cube_txt = (
            "QE pp.x cube test\n"
            "electrostatic potential\n"
            "   1   0.000000   0.000000   0.000000\n"
            "  -2   5.000000   0.000000   0.000000\n"
            "  -2   0.000000   5.000000   0.000000\n"
            "  -2   0.000000   0.000000   5.000000\n"
            "   6   6.000000   0.000000   0.000000   0.000000\n"
            " 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8\n"
        )
        cb = eq.parse_gaussian_cube(cube_txt)
        assert cb["grid_shape"] == (2, 2, 2)
        assert np.allclose(cb["lattice_vectors_angstrom"], np.diag([10.0, 10.0, 10.0]))

        # 3. Native anisotropic FNV / Kumagai-Oba eFNV vs 9-digit simple-cubic Madelung constant alpha_SC = 2.837297479
        l_sc = 10.0
        eps_dia = 5.7
        fnv_08 = eq.compute_fnv_charge_correction(np.diag([l_sc] * 3), -1, eps_dia, gaussian_width_A=0.8)
        fnv_11 = eq.compute_fnv_charge_correction(np.diag([l_sc] * 3), -1, eps_dia, gaussian_width_A=1.1)
        e_mad_exact = 2.837297479 * 14.39964547842567 / (2.0 * eps_dia * l_sc)
        assert abs(fnv_08["total_correction_eV"] - e_mad_exact) < 1.0e-6
        assert abs(fnv_11["total_correction_eV"] - e_mad_exact) < 1.0e-6

        fnv_aniso = eq.compute_fnv_charge_correction(
            np.diag([10.0, 10.0, 12.0]),
            -2,
            (9.34, 9.34, 11.54),
            gaussian_width_A=0.9,
        )
        assert fnv_aniso["total_correction_eV"] > 0.5
        assert 9.34 < fnv_aniso["effective_isotropic_dielectric"] < 11.54

        # 4. Native charged-defect formation energies E^f[X^q](E_F) and thermodynamic transition levels epsilon(q1/q2)
        form = eq.compute_defect_formation_energies(
            bulk_energy_eV=-1000.0,
            vbm_eV=10.0,
            band_gap_eV=5.47,
            chemical_potentials_eV={"C": -155.0, "N": -270.0},
            charge_state_runs={
                1: {
                    "qe_pw_output": "!    total energy              =     -82.30000000 Ry\n",
                    "delta_atoms": {"C": -2, "N": 1},
                    "fnv_correction_eV": 0.35,
                },
                0: {"total_energy_eV": -1107.2, "delta_atoms": {"C": -2, "N": 1}, "fnv_correction_eV": 0.0},
                -1: {"total_energy_eV": -1094.8, "delta_atoms": {"C": -2, "N": 1}, "fnv_correction_eV": fnv_08},
            },
        )
        assert len(form["in_gap_transition_levels"]) >= 1
        tr_0_m1 = [t for t in form["transition_levels"] if t["label"] == "(+0/-1)"][0]
        assert 2.5 < tr_0_m1["level_above_vbm_eV"] < 3.0


if __name__ == "__main__":
    unittest.main()
