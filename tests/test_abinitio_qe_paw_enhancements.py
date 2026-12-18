# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import pathlib
import tempfile
import unittest
import warnings

import numpy as np

from equipoise.abinitio import (
    CrystalSite,
    CrystalStructure,
    HFI_FC_SPIN_COUPLING_T_PER_AU,
    decompose_paw_fermi_contact_shells,
    export_qe_pw_input,
    generate_wyckoff_jacobian_structures,
    inspect_upf_pseudopotential,
    parse_cif_structure,
    parse_qe_gipaw_output,
    parse_qe_pw_output,
    patch_upf_hubbard_empty_manifold,
    preflight_qe_gipaw_calculation,
    recommend_qe_mpi_pool_layout,
    solve_constrained_wyckoff_distortion,
    stage_qe_scf_seed_bundle,
)
from equipoise.lab import SolverRefusalError


_SYNTHETIC_PAW_UPF_EMPTY_4F = """<UPF version="2.0.1">
  <PP_HEADER element="Ce" pseudo_type="PAW" is_paw="T" is_ultrasoft="T" has_gipaw="T"
             z_valence="12.0" wfc_cutoff="64.0" rho_cutoff="512.0" mesh_size="4"/>
  <PP_MESH>
    <PP_R type="real" size="4">1.0e-4 2.0e-4 4.0e-4 8.0e-4</PP_R>
    <PP_RAB type="real" size="4">1.0e-4 1.5e-4 3.0e-4 6.0e-4</PP_RAB>
  </PP_MESH>
  <PP_NONLOCAL>
    <PP_BETA.1 index="1" label="5S" angular_momentum="0">0.1 0.1 0.1 0.1</PP_BETA.1>
    <PP_BETA.2 index="2" label="6S" angular_momentum="0">0.1 0.1 0.1 0.1</PP_BETA.2>
    <PP_BETA.3 index="3" label="5P" angular_momentum="1">0.1 0.1 0.1 0.1</PP_BETA.3>
    <PP_AUGMENTATION cutoff_r="1.20" nqf="0"/>
  </PP_NONLOCAL>
  <PP_PSWFC>
    <PP_CHI.1 index="1" label="5S" l="0" occupation="2.0000000000">0.0 0.0 0.0 0.0</PP_CHI.1>
    <PP_CHI.2 index="2" label="6S" l="0" occupation="2.0000000000">0.0 0.0 0.0 0.0</PP_CHI.2>
    <PP_CHI.3 index="3" label="4F" l="3" occupation="0.0000000000">0.0 0.0 0.0 0.0</PP_CHI.3>
  </PP_PSWFC>
  <PP_FULL_WFC>
    <PP_AEWFC.1 index="1" label="5S" l="0">5.0e-3 1.0e-2 2.0e-2 4.0e-2</PP_AEWFC.1>
    <PP_AEWFC.2 index="2" label="6S" l="0">2.0e-3 4.0e-3 8.0e-3 1.6e-2</PP_AEWFC.2>
    <PP_AEWFC.3 index="3" label="5P" l="1">1.0e-5 4.0e-5 1.6e-4 6.4e-4</PP_AEWFC.3>
    <PP_PSWFC.1 index="1" label="5S" l="0">1.0e-4 2.0e-4 4.0e-4 8.0e-4</PP_PSWFC.1>
    <PP_PSWFC.2 index="2" label="6S" l="0">0.5e-4 1.0e-4 2.0e-4 4.0e-4</PP_PSWFC.2>
    <PP_PSWFC.3 index="3" label="5P" l="1">1.0e-5 4.0e-5 1.6e-4 6.4e-4</PP_PSWFC.3>
  </PP_FULL_WFC>
  <PP_GIPAW gipaw_data_format="2">
    <PP_GIPAW_CORE_ORBITALS number_of_core_orbitals="1">
      <PP_GIPAW_CORE_ORBITAL.1 index="1" label="1S" n="1" l="0">0.0 0.0 0.0 0.0</PP_GIPAW_CORE_ORBITAL.1>
    </PP_GIPAW_CORE_ORBITALS>
    <PP_GIPAW_ORBITALS number_of_valence_orbitals="1">
      <PP_GIPAW_ORBITAL.1 index="1" label="5S" l="0" cutoff_radius="1.80"/>
    </PP_GIPAW_ORBITALS>
  </PP_GIPAW>
</UPF>
"""

_RUTILE_TIO2_CIF = """data_rutile_TiO2
_space_group_name_H-M_alt 'P 42/m n m'
_cell_length_a 4.5937
_cell_length_b 4.5937
_cell_length_c 2.9587
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
'x, y, z'
'-x, -y, z'
'-y+1/2, x+1/2, z+1/2'
'y+1/2, -x+1/2, z+1/2'
'-x+1/2, y+1/2, -z+1/2'
'x+1/2, -y+1/2, -z+1/2'
'y, x, -z'
'-y, -x, -z'
'-x, -y, -z'
'x, y, -z'
'y+1/2, -x+1/2, -z+1/2'
'-y+1/2, x+1/2, -z+1/2'
'x+1/2, -y+1/2, z+1/2'
'-x+1/2, y+1/2, z+1/2'
'-y, -x, z'
'y, x, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ti1 Ti 0.000000 0.000000 0.000000
O1  O  0.304800 0.304800 0.000000
"""


class TestAbInitioQePawEnhancements(unittest.TestCase):
    def test_ruby_pair_import_emits_zero_runtime_warnings(self) -> None:
        import importlib
        import equipoise as eq
        import equipoise.ruby_pair as rp

        for sym in (
            "HFI_FC_SPIN_COUPLING_T_PER_AU",
            "decompose_paw_fermi_contact_shells",
            "generate_wyckoff_jacobian_structures",
            "patch_upf_hubbard_empty_manifold",
            "recommend_qe_mpi_pool_layout",
            "solve_constrained_wyckoff_distortion",
            "stage_qe_scf_seed_bundle",
        ):
            self.assertTrue(hasattr(eq, sym), f"Missing top-level equipoise export: {sym}")

        # Execute the module source again under a private name. `importlib.reload` would redefine the
        # classes of the live module, and objects created by later tests through names bound before the
        # reload (`eq.RubyPairRegistry`) would then fail their `isinstance` checks.
        import importlib.util
        import sys

        probe_name = "equipoise._ruby_pair_import_probe"
        spec = importlib.util.spec_from_file_location(probe_name, rp.__file__)
        probe = importlib.util.module_from_spec(spec)
        sys.modules[probe_name] = probe
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                spec.loader.exec_module(probe)
        finally:
            sys.modules.pop(probe_name, None)
        self.assertIsNot(probe.RubyPairSpec, rp.RubyPairSpec)
        self.assertIs(eq.RubyPairRegistry, rp.RubyPairRegistry)
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(len(runtime_warns), 0)

    def test_export_and_parse_qe_pw_relax_paw_moments_and_hubbard_5x5_7x7(self) -> None:
        parsed_cif = parse_cif_structure(_RUTILE_TIO2_CIF)
        st = parsed_cif["structure"]
        pw_in = export_qe_pw_input(
            st,
            calculation="relax",
            tot_magnetization=1.25,
            forc_conv_thr=1.0e-3,
            etot_conv_thr=1.0e-4,
            nstep=40,
            electron_maxstep=120,
            mixing_ndim=8,
            startingpot="atomic",
            hubbard_u_eV={"Ti-3d": 3.0},
        )
        self.assertIn("calculation = 'relax'", pw_in)
        self.assertIn("tot_magnetization = 1.250000", pw_in)
        self.assertIn("forc_conv_thr = 1.00e-03", pw_in)
        self.assertIn("&IONS", pw_in)
        self.assertNotIn("starting_magnetization", pw_in)

        # Synthetic QE 7.4 PAW + DFT+U relax output with PAW `(R=...)` moments, 5x5 3d matrix, and per-atom forces
        pw_out = """
     number of k points=    18
     negative rho (up, down):  2.500E-02 0.000E+00
!    total energy              =   -1200.10000000 Ry
     Total force =     0.025000     Total SCF correction =     0.000100
     number of bfgs steps    =   1
     negative rho (up, down):  0.000E+00 0.000E+00
     convergence has been achieved in  14 iterations
!    total energy              =   -1200.12500000 Ry
     the Fermi energy is     8.4200 ev
     total magnetization       =     1.25 Bohr mag/cell
     absolute magnetization    =     1.31 Bohr mag/cell
     atom   1 (R=0.144)  charge=  7.3100  magn=  0.6215
     atom   2 (R=0.144)  charge=  7.3100  magn=  0.6215
     =================== HUBBARD OCCUPATIONS ===================
     ------------------------ ATOM    1 ------------------------
     Tr[ns(  1)] (up, down, total) =   1.45000  0.65000  2.10000
     Atomic magnetic moment for atom   1 =   0.80000
     SPIN  1
     occupation matrix ns (before diag.):
       0.750  0.000  0.000  0.000  0.000
       0.000  0.100  0.000  0.000  0.000
       0.000  0.000  0.100  0.000  0.000
       0.000  0.000  0.000  0.350  0.000
       0.000  0.000  0.000  0.000  0.150
     SPIN  2
     occupation matrix ns (before diag.):
       0.150  0.000  0.000  0.000  0.000
       0.000  0.100  0.000  0.000  0.000
       0.000  0.000  0.100  0.000  0.000
       0.000  0.000  0.000  0.150  0.000
       0.000  0.000  0.000  0.000  0.150
     ===========================================================
     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =     0.00000000    0.00000000    0.00000000
     atom    3 type  2   force =     0.00062000   -0.00081000    0.00000000

     Total force =     0.002100     Total SCF correction =     0.000010
     bfgs converged in   2 scf cycles and   1 bfgs steps
     End of BFGS Geometry Optimization
"""
        rep = parse_qe_pw_output(pw_out)
        self.assertTrue(rep["scf_converged"])
        self.assertTrue(rep["bfgs_converged"])
        self.assertAlmostEqual(rep["initial_energy_ry"], -1200.10000000)
        self.assertAlmostEqual(rep["total_energy_ry"], -1200.12500000)
        self.assertAlmostEqual(rep["site_moments_muB"][1], 0.6215)
        self.assertAlmostEqual(rep["site_moments_muB"][2], 0.6215)
        self.assertAlmostEqual(rep["max_negative_rho"], 0.025)
        self.assertAlmostEqual(rep["max_force_component_ry_bohr"], 0.00081)
        h1 = rep["hubbard_occupations"][1]
        self.assertEqual(h1["shell"], "d")
        self.assertAlmostEqual(h1["moment_muB"], 0.80)
        self.assertAlmostEqual(h1["d_z2_mag_muB"], 0.60)
        self.assertAlmostEqual(h1["orbital_moments_by_name_muB"]["d_x2_y2"], 0.20)
        self.assertAlmostEqual(h1["orbital_moments_by_name_muB"]["d_xy"], 0.00)

    def test_empty_hubbard_manifold_preflight_and_upf_patch(self) -> None:
        st = CrystalStructure(
            np.diag([4.0, 4.0, 4.0]),
            [CrystalSite(0, "Ce1", "Ce", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), is_magnetic=True)],
            formula="Ce",
        )
        pf_bad = preflight_qe_gipaw_calculation(
            st,
            upf_files={"Ce": _SYNTHETIC_PAW_UPF_EMPTY_4F},
            ecutwfc_ry=68.0,
            ecutrho_ry=544.0,
            nspin=2,
            hubbard_u_eV={"Ce-4f": 5.0},
            gipaw_jobs=("efg",),
        )
        self.assertFalse(pf_bad["passed"])
        self.assertTrue(any("qe_hubbard_zero_chi_occupation" in e for e in pf_bad["errors"]))
        self.assertTrue(any("paw_nspin2_short_rc_zero_nqf_negative_rho_risk" in w for w in pf_bad["warnings"]))

        patched = patch_upf_hubbard_empty_manifold(_SYNTHETIC_PAW_UPF_EMPTY_4F, "4F", eps_occupation=1.0e-4)
        self.assertTrue(patched["patched"])
        self.assertEqual(patched["donor_label"], "6S")
        info_p = inspect_upf_pseudopotential(patched["patched_upf_text"])
        chi_sum = sum(c["occupation"] for c in info_p["chi_orbitals"])
        self.assertAlmostEqual(chi_sum, 4.0, places=9)

        pf_ok = preflight_qe_gipaw_calculation(
            st,
            upf_files={"Ce": patched["patched_upf_text"]},
            ecutwfc_ry=68.0,
            ecutrho_ry=544.0,
            nspin=2,
            hubbard_u_eV={"Ce-4f": 5.0},
            gipaw_jobs=("efg",),
        )
        self.assertTrue(pf_ok["passed"])

    def test_gipaw_select_spin_sign_restore_and_paw_fermi_contact_decomposition(self) -> None:
        gipaw_txt = """
     select_spin: s_maj=2 s_min=1 rho_diff=   -2.000000
     ----- total dipolar (symmetrized) -----
     O    1        1.000000       0.000000       0.000000
     O    1        0.000000      -0.500000       0.000000
     O    1        0.000000       0.000000      -0.500000
     ----- Fermi contact in MHz -----
                  bare          GIPAW     core-relax          total
     O    1       -2.000000     -20.000000      -1.000000     -23.000000
"""
        raw_res = parse_qe_gipaw_output(gipaw_txt, site_isotopes={0: "17O"}, include_core_relax=False)
        restored_res = parse_qe_gipaw_output(
            gipaw_txt,
            site_isotopes={0: "17O"},
            include_core_relax=False,
            auto_restore_select_spin_sign=True,
        )
        self.assertEqual(raw_res["meta"]["select_spin_sign_factor"], -1.0)
        np.testing.assert_allclose(
            restored_res["hyperfine_entries"][0].A_total_T_per_muB,
            -raw_res["hyperfine_entries"][0].A_total_T_per_muB,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            raw_res["meta"]["fermi_contact_columns_T"][0]["B_valence_bare_plus_gipaw_T"],
            restored_res["meta"]["fermi_contact_columns_T"][0]["B_valence_bare_plus_gipaw_T"],
            rtol=1e-12,
        )

        # Synthetic 2-atom `paw.txt` for `_SYNTHETIC_PAW_UPF_EMPTY_4F` (nh = 1 + 1 + 3 = 5 -> n_tri = 15)
        n_tri = 15
        bec = np.zeros((2, 2, n_tri), dtype=np.float64)
        # Spin difference on (0,0)=5S-5S -> idx 0, (0,1)=2*(5S-6S) -> idx 1, (1,1)=6S-6S -> idx 5 (since nh=5!)
        bec[0, 0, 0] = 0.02
        bec[0, 0, 1] = -0.01
        bec[0, 0, 5] = 0.25
        # Site 1: different shell mixture, so it is not a rescaled copy of site 0
        bec[0, 1, 0] = -0.03
        bec[0, 1, 1] = 0.04
        bec[0, 1, 5] = 0.05
        paw_str = " ".join(f"{x:.12e}" for x in bec.ravel())

        # Independent hand evaluation of the origin contact kernel from the UPF arrays at r_0 = 1e-4 bohr:
        # K_ij = [phi_i(r0) phi_j(r0) - tilde_phi_i(r0) tilde_phi_j(r0)] / (4 pi r0^2)
        r0 = 1.0e-4
        ae = {"5S": 5.0e-3, "6S": 2.0e-3}
        ps = {"5S": 1.0e-4, "6S": 0.5e-4}

        def k_ij(a: str, b: str) -> float:
            return (ae[a] * ae[b] - ps[a] * ps[b]) / (4.0 * math.pi * r0 ** 2)

        gamma_17o = -5.7718497  # ref: 17O gamma/2pi in MHz/T (NIST CODATA nuclear data)

        def hand_mhz(site: int) -> float:
            d = bec[0, site] - bec[1, site]
            drho = d[0] * k_ij("5S", "5S") + d[1] * k_ij("5S", "6S") + d[5] * k_ij("6S", "6S")
            return gamma_17o * HFI_FC_SPIN_COUPLING_T_PER_AU * drho

        raw0, raw1 = hand_mhz(0), hand_mhz(1)
        dec_raw = decompose_paw_fermi_contact_shells(
            paw_str,
            _SYNTHETIC_PAW_UPF_EMPTY_4F,
            total_atoms=2,
            atom_indices=[0, 1],
            isotope_or_element="17O",
            contact_kernel="origin",
        )
        self.assertEqual(dec_raw["nh_projectors"], 5)
        self.assertEqual(dec_raw["s_wave_channels"], ["5S", "6S"])
        self.assertAlmostEqual(dec_raw["gamma_MHz_per_T"], gamma_17o, places=6)
        self.assertIsNone(dec_raw["calibration_site"])
        self.assertFalse(dec_raw["calibration_validated"])
        # Uncalibrated totals vs the independent hand evaluation (kernel + becsum indexing are tested here)
        self.assertAlmostEqual(dec_raw["sites"][0]["total_one_center_MHz"] / raw0, 1.0, places=12)
        self.assertAlmostEqual(dec_raw["sites"][1]["total_one_center_MHz"] / raw1, 1.0, places=12)
        self.assertAlmostEqual(
            dec_raw["sites"][0]["pair_contributions_MHz"]["2*(5S-6S)"] / (gamma_17o * HFI_FC_SPIN_COUPLING_T_PER_AU),
            -0.01 * k_ij("5S", "6S"),
            places=9,
        )

        # Calibration on site 0 only: the calibrated site matches its reference by construction (definition
        # check, flagged `calibrated_on`), and there is no held-out site, so the calibration is not validated.
        dec_one = decompose_paw_fermi_contact_shells(
            paw_str,
            _SYNTHETIC_PAW_UPF_EMPTY_4F,
            total_atoms=2,
            atom_indices=[0, 1],
            isotope_or_element="17O",
            contact_kernel="origin",
            reference_gipaw_MHz={0: -48.0},
        )
        self.assertEqual(dec_one["calibration_site"], 0)
        self.assertTrue(dec_one["sites"][0]["calibrated_on"])
        self.assertFalse(dec_one["sites"][1]["calibrated_on"])
        self.assertFalse(dec_one["calibration_validated"])
        self.assertIn("not validated", dec_one["calibration_note"])
        self.assertAlmostEqual(dec_one["calibration_factor"], -48.0 / raw0, places=9)
        self.assertAlmostEqual(dec_one["sites"][1]["total_one_center_MHz"] / (-48.0 * raw1 / raw0), 1.0, places=12)

        # Held-out validation: site 1 consistent with the same radial scale -> residual ~ 0; an inconsistent
        # site-1 reference (negative control) must show up as a large held-out residual.
        ref1_consistent = -48.0 * raw1 / raw0
        dec_ok = decompose_paw_fermi_contact_shells(
            paw_str,
            _SYNTHETIC_PAW_UPF_EMPTY_4F,
            total_atoms=2,
            atom_indices=[0, 1],
            isotope_or_element="17O",
            contact_kernel="origin",
            reference_gipaw_MHz={0: -48.0, 1: ref1_consistent},
        )
        self.assertTrue(dec_ok["calibration_validated"])
        self.assertLess(dec_ok["calibration_validation"][1]["rel_residual"], 1.0e-12)
        dec_bad = decompose_paw_fermi_contact_shells(
            paw_str,
            _SYNTHETIC_PAW_UPF_EMPTY_4F,
            total_atoms=2,
            atom_indices=[0, 1],
            isotope_or_element="17O",
            contact_kernel="origin",
            reference_gipaw_MHz={0: -48.0, 1: 0.5 * ref1_consistent},
        )
        self.assertAlmostEqual(dec_bad["calibration_validation"][1]["rel_residual"], 1.0, places=9)

    def test_stage_qe_scf_seed_guard_and_mpi_pool_planner(self) -> None:
        st_a = CrystalStructure(
            np.diag([4.0, 4.0, 4.0]),
            [CrystalSite(0, "Ti1", "Ti", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))],
        )
        st_b = CrystalStructure(
            np.diag([4.0, 4.0, 4.0]),
            [CrystalSite(0, "Ti1", "Ti", (0.005, 0.0, 0.0), (0.020, 0.0, 0.0))],
        )
        with tempfile.TemporaryDirectory() as td:
            src_d = pathlib.Path(td) / "src_save"
            dst_d = pathlib.Path(td) / "dst_save"
            src_d.mkdir()
            (src_d / "charge-density.dat").write_bytes(b"rho")
            (src_d / "paw.txt").write_text("0.0\n", encoding="utf-8")
            (src_d / "occup.txt").write_text("0.0\n", encoding="utf-8")

            ok = stage_qe_scf_seed_bundle(src_d, dst_d, src_structure=st_a, dst_structure=st_a)
            self.assertEqual(set(ok["copied_files"]), {"charge-density.dat", "paw.txt", "occup.txt"})

            with self.assertRaises(SolverRefusalError):
                stage_qe_scf_seed_bundle(src_d, dst_d, src_structure=st_a, dst_structure=st_b)

            unconv_pw = "     convergence NOT achieved after 100 iterations: stopping\n"
            with self.assertRaises(SolverRefusalError):
                stage_qe_scf_seed_bundle(src_d, dst_d, require_converged_pw_out=unconv_pw)

        plan = recommend_qe_mpi_pool_layout(21, nspin=1, total_batch_jobs=18, perf_cores=6, eff_cores=12)
        self.assertEqual(plan["single_job"]["np_procs"], 6)
        self.assertEqual(plan["batch_throughput"]["concurrent_workers"], 3)
        self.assertEqual(plan["batch_throughput"]["np_per_worker"], 6)
        self.assertEqual(plan["recommended_env"]["OMP_NUM_THREADS"], "1")

    def test_wyckoff_jacobian_generator_and_constrained_min_norm_solver(self) -> None:
        # In Rutile TiO2 (P 42/m n m), Ti1 at (0,0,0) has 0 free parameters, while O1 at (u, u, 0)
        # has stabilizer y <-> x (`y, x, -z` and `y, x, z`), wait: along independent single axes x or y alone,
        # moving ONLY x without y breaks `y, x, z`, whereas moving z breaks `x, y, -z`!
        # Let's test an orthorhombic P m m 2 structure with mirror x -> -x and free z (plus O at general x, z):
        orth_cif = """data_orth_polar
_space_group_name_H-M_alt 'P m m 2'
_cell_length_a 4.0000
_cell_length_b 4.2000
_cell_length_c 8.0000
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
'x, y, z'
'-x, -y, z'
'-x, y, z'
'x, -y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ti1 Ti 0.000000 0.000000 0.100000
O1  O  0.260000 0.000000 0.350000
"""
        jac_rutile = generate_wyckoff_jacobian_structures(_RUTILE_TIO2_CIF, step_angstrom=0.01)
        self.assertEqual(jac_rutile["free_coordinates"], ["O1_xy"])
        self.assertEqual(len(jac_rutile["modes"][0]["plus_structure"].sites), 6)

        jac_gen = generate_wyckoff_jacobian_structures(orth_cif, step_angstrom=0.01)
        # Ti1 at (0, 0, z) has stabilizer x->-x, y->-y => only Ti1_z is free!
        # O1 at (0.26, 0, z) has stabilizer y->-y => O1_x and O1_z are free (and partner at -0.26 moves oppositely)!
        self.assertEqual(jac_gen["free_coordinates"], ["Ti1_z", "O1_x", "O1_z"])
        m_o1x = [m for m in jac_gen["modes"] if m["coord"] == "O1_x"][0]
        self.assertEqual(len(m_o1x["plus_structure"].sites), 3)

        # Verify analytical minimum-norm solution J @ du = dy
        j_mat = np.array([[2.0, -1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float64)
        dy = np.array([0.20, 0.0], dtype=np.float64)
        sol = solve_constrained_wyckoff_distortion(j_mat, dy, coordinate_names=["Ti1_z", "O1_x", "O1_z"])
        self.assertTrue(sol["feasible"])
        np.testing.assert_allclose(j_mat @ sol["displacement_vector_angstrom"], dy, atol=1e-12)
        # Exact Lagrange analytical minimum-norm solution:
        du_exact = j_mat.T @ np.linalg.solve(j_mat @ j_mat.T, dy)
        np.testing.assert_allclose(sol["displacement_vector_angstrom"], du_exact, atol=1e-12)

    def test_parse_qe_projwfc_output_unpolarized_and_spin_polarized(self) -> None:
        """
        Verify QE `projwfc.x` state-table, Lowdin charge (s/p/d sub-orbitals & spin-polarized),
        spilling parameter, and exact PDOS E_F interpolation & occupied-centroid integrals.
        """
        import pathlib
        import tempfile
        from equipoise.abinitio import parse_qe_projwfc_output

        synthetic_projwfc_out = """
     Program PROJWFC v.7.4.1 starts

  Problem Sizes
  natomwfc =           10
  nbnd     =           12
  nkstot   =           16

     Atomic states used for projection
     (read from pseudopotential files):

     state #   1: atom   1 (Ti ), wfc  1 (l=0 m= 1)
     state #   2: atom   1 (Ti ), wfc  2 (l=2 m= 1)
     state #   3: atom   1 (Ti ), wfc  2 (l=2 m= 2)
     state #   4: atom   2 (O  ), wfc  1 (l=1 m= 1)

Lowdin Charges:

     Atom #   1: total charge =   3.8000, s =  0.4000,
     Atom #   1: total charge =   3.8000, d =  3.4000, dz2=  0.8000, dxz=  0.6000, dyz=  0.6000, dx2-y2=  0.7000, dxy=  0.7000,
     Atom #   2: total charge =   6.2000, s =  1.6000,
     Atom #   2: total charge =   6.2000, p =  4.6000, pz=  1.5000, px=  1.5500, py=  1.5500,
     Spilling Parameter:   0.0042

   JOB DONE.
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            pdir = pathlib.Path(tmpdir)
            # Energy grid E in [6.0, 14.0] eV with E_F = 10.0 eV -> e_rel in [-4.0, +4.0] eV
            e_grid = np.linspace(6.0, 14.0, 81)
            # Ti 3d: constant 2.0 states/eV on [-4, +4] -> at E_F = 2.0, occ weight = 8.0, occ centroid = -2.0 eV
            ti_d = np.full_like(e_grid, 2.0)
            # O 2p: constant 1.0 states/eV on [-4, -2], 0.5 on [-2, +4] -> at E_F = 0.5
            # Analytic occupied weight on [-4, 0]: 1.0 * 2.0 + 0.5 * 2.0 = 3.0
            # Analytic occupied moment on [-4, 0]: 1.0 * (2.0 * (-3.0)) + 0.5 * (2.0 * (-1.0)) = -7.0 -> centroid = -7/3 eV
            o_p = np.where(e_grid <= 8.0, 1.0, 0.5)
            # Construct exact sharp step via piecewise-grid-aligned values: use smooth linear ramp for exact trapezoid!
            # Linear O 2p: ldos(e_rel) = 0.5 - 0.25 * e_rel on [-4, 0], 0.5 on (0, +4]
            # Analytic on [-4, 0]:
            #   weight = int_{-4}^{0} (0.5 - 0.25*x) dx = [0.5x - 0.125 x^2]_{-4}^{0} = 2.0 + 2.0 = 4.0
            #   moment = int_{-4}^{0} (0.5x - 0.25*x^2) dx = [0.25 x^2 - (1/12) x^3]_{-4}^{0} = -4.0 - 64/12 = -28/3
            #   centroid = (-28/3) / 4.0 = -7/3 eV
            e_rel = e_grid - 10.0
            o_p = np.where(e_rel <= 0.0, 0.5 - 0.25 * e_rel, 0.5)
            tot_dos = ti_d + o_p

            np.savetxt(
                pdir / "srtio3.pdos_tot",
                np.column_stack([e_grid, tot_dos, tot_dos]),
                header="E (eV)  dos(E)  pdos(E)",
            )
            np.savetxt(
                pdir / "srtio3.pdos_atm#1(Ti)_wfc#2(d)",
                np.column_stack([e_grid, ti_d, ti_d]),
                header="E (eV)  ldos(E)  pdos(E)",
            )
            np.savetxt(
                pdir / "srtio3.pdos_atm#2(O)_wfc#1(p)",
                np.column_stack([e_grid, o_p, o_p]),
                header="E (eV)  ldos(E)  pdos(E)",
            )

            res = parse_qe_projwfc_output(synthetic_projwfc_out, pdos_dir=pdir, fermi_energy_eV=10.0)
            self.assertTrue(res["job_done"])
            self.assertEqual(res["problem_sizes"]["natomwfc"], 10)
            # definition: synthetic fixture sets Spilling Parameter = 0.0042
            self.assertAlmostEqual(res["spilling_parameter"], 0.0042, places=6)
            self.assertEqual(res["atom_elements"][1], "Ti")
            self.assertEqual(res["atom_elements"][2], "O")
            self.assertAlmostEqual(res["lowdin_charges"][1]["shells"]["d"], 3.4, places=6)
            self.assertAlmostEqual(res["lowdin_charges"][1]["orbitals"]["dx2-y2"], 0.7, places=6)
            self.assertAlmostEqual(res["lowdin_charges"][2]["shells"]["p"], 4.6, places=6)

            # analytic: total DOS at E_F = 2.0 + 0.5 = 2.5 states/eV
            self.assertAlmostEqual(res["total_dos_at_ef"], 2.5, places=9)
            ti_info = res["pdos_by_element_shell"]["Ti_d"]
            o_info = res["pdos_by_element_shell"]["O_p"]
            self.assertAlmostEqual(ti_info["ldos_at_ef"], 2.0, places=9)
            self.assertAlmostEqual(ti_info["fraction_at_ef"], 0.8, places=9)
            self.assertAlmostEqual(ti_info["occupied_weight"], 8.0, places=8)
            self.assertAlmostEqual(ti_info["occupied_centroid_rel_ef_eV"], -2.0, places=8)
            self.assertAlmostEqual(o_info["ldos_at_ef"], 0.5, places=9)
            self.assertAlmostEqual(o_info["fraction_at_ef"], 0.2, places=9)
            self.assertAlmostEqual(o_info["occupied_weight"], 4.0, places=8)
            # analytic: int_{-4}^{0} x (0.5 - 0.25 x) dx / 4 = -7/3 eV (trapezoid O(h^2) on h=0.1 eV)
            self.assertAlmostEqual(o_info["occupied_centroid_rel_ef_eV"], -7.0 / 3.0, places=3)
            self.assertAlmostEqual(res["pdos_by_atom_shell"][(1, "d")]["occupied_centroid_rel_ef_eV"], -2.0, places=8)

        # Spin-polarized Lowdin & 5-column pdos_tot/pdos_atm test
        spin_projwfc_out = """
     state #   1: atom   1 (Fe ), wfc  1 (l=2 m= 1)
Lowdin Charges:
     Atom #   1: total charge =   7.5000, d =  6.5000,
                 spin up      =   4.8000, d =  4.3000,
                 spin down    =   2.7000, d =  2.2000,
                 polarization =   2.1000, d =  2.1000,
   JOB DONE.
"""
        with tempfile.TemporaryDirectory() as tmpdir2:
            pdir2 = pathlib.Path(tmpdir2)
            e_grid = np.linspace(-2.0, 2.0, 41)
            np.savetxt(
                pdir2 / "fe.pdos_tot",
                np.column_stack([e_grid, np.full_like(e_grid, 1.2), np.full_like(e_grid, 0.8), np.full_like(e_grid, 1.2), np.full_like(e_grid, 0.8)]),
                header="E (eV)  dosup(E)  dosdw(E)  pdosup(E)  pdosdw(E)",
            )
            np.savetxt(
                pdir2 / "fe.pdos_atm#1(Fe)_wfc#1(d)",
                np.column_stack([e_grid, np.full_like(e_grid, 1.2), np.full_like(e_grid, 0.8)]),
                header="E (eV)  ldosup(E)  ldosdw(E)",
            )
            res_sp = parse_qe_projwfc_output(spin_projwfc_out, pdos_dir=pdir2, fermi_energy_eV=0.0)
            self.assertAlmostEqual(res_sp["lowdin_charges"][1]["polarization"]["total"], 2.1, places=6)
            self.assertAlmostEqual(res_sp["lowdin_charges"][1]["spin_up"]["shells"]["d"], 4.3, places=6)
            self.assertAlmostEqual(res_sp["total_dos_at_ef"], 2.0, places=9)
            self.assertAlmostEqual(res_sp["pdos_by_element_shell"]["Fe_d"]["fraction_at_ef"], 1.0, places=9)

    def test_wannier_tight_binding_with_perturbation_and_harrison_scale(self) -> None:
        """
        Verify `WannierTightBinding.with_perturbation` preserves Hermiticity, handles
        `ndegen[idx0] > 1` on-site shifts cleanly, separates on-site crystal-field from
        inter-site hopping scaling, and scales in-plane vs out-of-plane bonds via both
        site-pair overrides and 3D Cartesian geometry.
        """
        from equipoise.abinitio import WannierTightBinding, harrison_distance_hopping_scale

        # analytic: Harrison power-law (4.0 / 3.8)**3.5
        self.assertAlmostEqual(
            harrison_distance_hopping_scale(4.0, 3.8, exponent=3.5),
            (4.0 / 3.8) ** 3.5,
            places=12,
        )

        # Generic 2-site stacked bilayer (site 0 at z=0, site 1 at z=3.8 A), 1 orbital per site
        # Include ndegen[idx0] = 2 to verify physical meV scaling of on-site shifts!
        t_par = 250.0  # meV in-plane NN hopping
        t_perp = 180.0  # meV intracell interlayer hopping (R=(0,0,0), site 0 <-> site 1)
        eps0 = 50.0
        r_vecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
        ndeg = np.array([2, 1, 1, 1, 1], dtype=np.int64)
        h_r = np.zeros((5, 2, 2), dtype=np.complex128)
        # Physical H(0) = [[eps0, -t_perp], [-t_perp, eps0]], stored multiplied by ndeg[0]=2
        h_r[0] = ndeg[0] * np.array([[eps0, -t_perp], [-t_perp, eps0]], dtype=np.complex128)
        for idx in (1, 2, 3, 4):
            h_r[idx] = np.array([[-t_par, 0.0], [0.0, -t_par]], dtype=np.complex128)

        wtb = WannierTightBinding(
            num_wann=2,
            r_vectors=r_vecs,
            ndegen=ndeg,
            h_r_meV=h_r,
            orbital_site_indices=[0, 1],
            orbital_labels=["s0_d", "s1_d"],
            fermi_energy_meV=0.0,
        )

        # 1. On-site shift + site_pair_hopping_scales on (0, 1)
        wtb_p1 = wtb.with_perturbation(
            site_onsite_shifts_meV={0: 20.0, 1: 20.0},
            site_pair_hopping_scales={(0, 1): 1.25},
        )
        # At Gamma k=(0,0,0): E_+/- = (eps0 + 20) - 4*t_par +/- 1.25*t_perp
        e_gamma = wtb_p1.band_energies_meV([[0.0, 0.0, 0.0]])[0]
        e_expected = np.sort([(eps0 + 20.0) - 4.0 * t_par - 1.25 * t_perp, (eps0 + 20.0) - 4.0 * t_par + 1.25 * t_perp])
        np.testing.assert_allclose(e_gamma, e_expected, atol=1.0e-11)

        # 2. 3D Cartesian geometry classification (in-plane vs intracell out-of-plane)
        wtb_p2 = wtb.with_perturbation(
            inplane_hopping_scale=1.10,
            out_of_plane_hopping_scale=1.30,
            site_positions_cart_angstrom={0: [0.0, 0.0, 0.0], 1: [0.0, 0.0, 3.8]},
            lattice_vectors_angstrom=np.diag([3.9, 3.9, 12.0]),
        )
        e_gamma2 = wtb_p2.band_energies_meV([[0.0, 0.0, 0.0]])[0]
        e_exp2 = np.sort([eps0 - 4.0 * 1.10 * t_par - 1.30 * t_perp, eps0 - 4.0 * 1.10 * t_par + 1.30 * t_perp])
        np.testing.assert_allclose(e_gamma2, e_exp2, atol=1.0e-11)

        # Verify exact Bloch Hermiticity across random k points
        rng = np.random.default_rng(7)
        for kv in rng.uniform(-0.5, 0.5, size=(12, 3)):
            hk = wtb_p2.bloch_hamiltonian_meV(kv)
            self.assertLess(float(np.max(np.abs(hk - hk.conj().T))), 1.0e-13)

        # Verify original WannierTightBinding was not mutated
        self.assertAlmostEqual(float(wtb.onsite_block_meV(0)[0, 0].real), eps0, places=12)


if __name__ == "__main__":
    unittest.main()
