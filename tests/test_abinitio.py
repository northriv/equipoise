# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit, parser, covariance, and many-body NMR bridge tests for `equipoise.abinitio`."""

from __future__ import annotations

import unittest

import numpy as np

import equipoise as eq
from equipoise.verification import assert_falsifiable


def _build_honeycomb_t2g_material() -> eq.AbInitioMaterialModel:
    qe_txt = """
CELL_PARAMETERS (angstrom)
  5.980000  0.000000  0.000000
 -2.990000  5.178832  0.000000
  0.000000  0.000000 15.000000
ATOMIC_POSITIONS (crystal)
  Ru  0.33333333  0.66666667  0.00000000
  Ru  0.66666667  0.33333333  0.00000000
  Cl  0.50000000  0.50000000  0.11000000
  Cl  0.50000000  0.50000000 -0.11000000
the Fermi energy is     6.4250 ev
"""
    pw = eq.parse_qe_pw_structure(qe_txt, magnetic_elements=["Ru"])
    struct = pw["structure"]

    t_z_mev = np.array([[5.0, 15.0, 0.0], [15.0, 5.0, 0.0], [0.0, 0.0, -4.0]], dtype=np.float64)
    t_x_mev = np.array([[-4.0, 0.0, 0.0], [0.0, 5.0, 15.0], [0.0, 15.0, 5.0]], dtype=np.float64)
    hr_lines = [" written by wannier90", " 6", " 3", " 1 1 1"]
    for rx in (-1, 0, 1):
        h_blk_ev = np.zeros((6, 6), dtype=np.float64)
        if rx == 0:
            np.fill_diagonal(h_blk_ev, 6.425)
            h_blk_ev[0:3, 3:6] = -t_z_mev * 1.0e-3
            h_blk_ev[3:6, 0:3] = -t_z_mev.T * 1.0e-3
        elif rx == 1:
            h_blk_ev[0:3, 3:6] = -t_x_mev * 1.0e-3
        elif rx == -1:
            h_blk_ev[3:6, 0:3] = -t_x_mev.T * 1.0e-3
        for m in range(6):
            for n in range(6):
                hr_lines.append(f" {rx:3d}   0   0 {m+1:3d} {n+1:3d} {h_blk_ev[m, n]:14.9f} {0.0:14.9f}")

    # Test automatic Wannier-center -> nearest CrystalSite assignment via _centres.xyz!
    c0 = struct.sites[0].cart_coords_angstrom
    c1 = struct.sites[1].cart_coords_angstrom
    xyz_lines = [
        "8",
        "Wannier centres",
        f"X  {c0[0]+0.01:.6f} {c0[1]:.6f} {c0[2]:.6f}",
        f"X  {c0[0]:.6f} {c0[1]+0.01:.6f} {c0[2]:.6f}",
        f"X  {c0[0]:.6f} {c0[1]:.6f} {c0[2]+0.01:.6f}",
        f"X  {c1[0]+0.01:.6f} {c1[1]:.6f} {c1[2]:.6f}",
        f"X  {c1[0]:.6f} {c1[1]+0.01:.6f} {c1[2]:.6f}",
        f"X  {c1[0]:.6f} {c1[1]:.6f} {c1[2]+0.01:.6f}",
        f"Ru {c0[0]:.6f} {c0[1]:.6f} {c0[2]:.6f}",
        f"Ru {c1[0]:.6f} {c1[1]:.6f} {c1[2]:.6f}",
    ]
    w_tb = eq.parse_wannier90_hr(
        "\n".join(hr_lines),
        centres_xyz_text_or_path="\n".join(xyz_lines),
        structure=struct,
        orbital_labels=["Ru0_yz", "Ru0_zx", "Ru0_xy", "Ru1_yz", "Ru1_zx", "Ru1_xy"],
        fermi_energy_eV=pw["fermi_energy_eV"],
    )

    gipaw_txt = """
Atom: 3 Cl   total EFG tensor (a.u.):
   0.180000   0.045000   0.000000
   0.045000   0.120000   0.000000
   0.000000   0.000000  -0.300000
Atom: 3 Cl   Total sigma (ppm):
  920.000   15.000    0.000
   15.000  950.000    0.000
    0.000    0.000 1080.000
Atom: 3 Cl   Hyperfine tensor (MHz):
  Fermi contact = 12.500
   14.200    1.100    0.000
    1.100   13.800    0.000
    0.000    0.000    9.500
Delta_g total (ppm)
  -12500.0     400.0       0.0
     400.0  -12500.0       0.0
       0.0       0.0   18200.0
"""
    gip = eq.parse_qe_gipaw_output(gipaw_txt, site_isotopes={2: "35Cl"})
    return eq.AbInitioMaterialModel(
        name="Ru2Cl6_honeycomb",
        structure=struct,
        wannier=w_tb,
        interactions_meV={"U_meV": 8000.0, "J_hund_meV": 800.0, "soc_meV": 20.0},
        efg_sites=gip["efg_sites"],
        shielding_sites=gip["shielding_sites"],
        hyperfine_couplings=gip["hyperfine_entries"],
    )


class TestAbInitioMaterialBridge(unittest.TestCase):
    def test_efg_constants_cq_vs_nuq_and_pas_so3_equivalence(self) -> None:
        # CODATA exact prefactor: 234.96478 MHz / (barn * Hartree-a.u.)
        self.assertAlmostEqual(eq.CQ_MHZ_PER_BARN_PER_HARTREE_AU, 234.964778, places=4)

        rng = np.random.default_rng(123)
        q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if float(np.linalg.det(q_rot)) < 0.0:
            q_rot[:, 0] *= -1.0

        # Rotated traceless EFG with V_ZZ = -0.45 a.u., eta_Q = 0.4 -> V_PAS = (-(-0.45)*(1-0.4)/2, -(-0.45)*(1+0.4)/2, -0.45)
        v_pas = np.diag([0.135, 0.315, -0.450])
        v_cart = q_rot @ v_pas @ q_rot.T

        # 17O (I = 5/2, Q = -0.02558 barn): 2I(2I-1) = 20 => nu_Q = (3 / 20) |C_Q|
        efg_o = eq.EFGSiteData.from_efg_tensor(0, "17O", v_cart, unit="hartree_au")
        self.assertAlmostEqual(efg_o.eta_Q, 0.4, places=12)
        self.assertAlmostEqual(efg_o.V_zz_hartree_au, -0.45, places=12)
        self.assertAlmostEqual(efg_o.nu_Q_MHz, 0.15 * abs(efg_o.C_Q_MHz), places=12)
        self.assertGreater(efg_o.C_Q_MHz, 0.0)  # Q < 0 and V_ZZ < 0 => C_Q > 0!
        self.assertAlmostEqual(float(np.linalg.det(efg_o.R_pas_so3)), 1.0, places=12)

        # True Rydberg a.u. (q_0 = e / sqrt(2), E_0 = 1 Ry) is 1 / sqrt(2) of Hartree a.u.;
        # mixed Ry / (e * Bohr^2) is 1 / 2 of Hartree a.u.
        efg_ry = eq.EFGSiteData.from_efg_tensor(0, "17O", np.sqrt(2.0) * v_cart, unit="rydberg_au")
        self.assertAlmostEqual(efg_o.C_Q_MHz, efg_ry.C_Q_MHz, places=12)
        efg_ry_e = eq.EFGSiteData.from_efg_tensor(0, "17O", 2.0 * v_cart, unit="ry_per_e_bohr2")
        self.assertAlmostEqual(efg_o.C_Q_MHz, efg_ry_e.C_Q_MHz, places=12)

        # Exact Hamiltonian spectrum match between Cartesian nu_Q_tensor_MHz and (nu_Q_signed_MHz, eta_Q, R_pas_so3)
        p_cart = eq.NMRProbe("17O", nu_Q_tensor_MHz=efg_o.nu_Q_tensor_MHz)
        p_pas = eq.NMRProbe("17O", nu_Q_MHz=efg_o.nu_Q_signed_MHz, eta=efg_o.eta_Q, efg_rotation=efg_o.R_pas_so3)
        b_tilted = (4.2, -2.7, 8.5)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(p_cart.system.hamiltonian_MHz(b_ext_T=b_tilted)),
            np.linalg.eigvalsh(p_pas.system.hamiltonian_MHz(b_ext_T=b_tilted)),
            atol=1.0e-11,
        )

        # Spin-1/2 nucleus (19F) has Q = 0 => C_Q = 0, nu_Q = 0
        efg_f = eq.EFGSiteData.from_efg_tensor(1, "19F", v_cart, unit="hartree_au")
        self.assertEqual(efg_f.C_Q_MHz, 0.0)
        self.assertEqual(efg_f.nu_Q_MHz, 0.0)

    def test_nmr_shielding_sign_inversion_and_unreferenced_warning(self) -> None:
        sh = eq.NMRShieldingSiteData(
            site_index=0,
            element="Cl",
            sigma_tensor_ppm=np.diag([900.0, 950.0, 1150.0]),
        )
        # Unreferenced: warns and removes isotropic shift while preserving sign-inverted anisotropy
        k_unref, warns = sh.chemical_shift_tensor_fractional(sigma_ref_ppm=None)
        self.assertEqual(len(warns), 1)
        self.assertIn("unreferenced_shielding_origin", warns[0])
        self.assertAlmostEqual(float(np.trace(k_unref)), 0.0, places=14)
        self.assertGreater(k_unref[0, 0], k_unref[2, 2])  # lower shielding = higher positive shift!

        # Referenced to sigma_ref = 1000 ppm: K_chem_xx ~ +100 ppm, K_chem_zz ~ -150 ppm
        k_ref, warns2 = sh.chemical_shift_tensor_fractional(sigma_ref_ppm=1000.0)
        self.assertEqual(len(warns2), 0)
        self.assertAlmostEqual(k_ref[0, 0], 100.0e-6 / (1.0 - 1.0e-3), places=12)
        self.assertAlmostEqual(k_ref[2, 2], -150.0e-6 / (1.0 - 1.0e-3), places=12)

    def test_exchange_tensor_9_1_5_3_decomposition_and_tb2j_conventions(self) -> None:
        j_mat = np.array(
            [
                [1.8, 0.65, -0.20],
                [0.15, 2.2, 0.45],
                [0.30, -0.05, -0.9],
            ],
            dtype=np.float64,
        )
        dec = eq.decompose_exchange_tensor_3x3(j_mat, convention="kitaev", bond_axis="z")
        self.assertLess(dec["reconstruction_error_meV"], 1.0e-14)
        self.assertAlmostEqual(float(np.trace(dec["Gamma_sym_traceless_meV"])), 0.0, places=14)
        # D = (A_yz, A_zx, A_xy) = 0.5 * (0.45 - (-0.05), 0.30 - (-0.20), 0.65 - 0.15) = (0.25, 0.25, 0.25)
        np.testing.assert_allclose(dec["dm_vector_meV"], (0.25, 0.25, 0.25), atol=1.0e-14)

        # TB2J -sum e_i J e_j on S=1/2 scales by -1 / S^2 = -4
        b_tb = eq.parse_tb2j_exchange(
            {"double_counted": False, "bonds": [{"u": 0, "v": 1, "R": [1, 0, 0], "J_iso": -1.25, "DMI": [0.1, -0.2, 0.3]}]},
            spin_s=0.5,
            convention="tb2j_neg_unit_e",
        )
        d_tb = b_tb[0].decompose()
        self.assertAlmostEqual(d_tb["J_iso_meV"], 5.0, places=12)
        np.testing.assert_allclose(d_tb["dm_vector_meV"], (-0.4, 0.8, -1.2), atol=1.0e-12)

    def test_wannier_to_lowdin_exchange_local_so3_covariance_and_lswt(self) -> None:
        mat = _build_honeycomb_t2g_material()
        self.assertEqual(mat.wannier.orbital_site_indices, [0, 0, 0, 1, 1, 1])

        mat.derive_exchange_from_wannier([(0, 1, (0, 0, 0), "z"), (0, 1, (1, 0, 0), "x")], shell="t2g5")
        dec_z = mat.decompose_exchange((0, 1, (0, 0, 0)), convention="kitaev", bond_axis="z")
        rlk = eq.rau_lee_kee_perturbative_jkgamma(t1=5.0, t2=15.0, t3=-4.0, U=8000.0, J_hund=800.0)
        self.assertAlmostEqual(dec_z["kitaev_projection"]["J_meV"], rlk["J_meV"], delta=5.0e-4)
        self.assertAlmostEqual(dec_z["kitaev_projection"]["K_meV"], rlk["K_meV"], delta=5.0e-4)
        self.assertAlmostEqual(dec_z["kitaev_projection"]["Gamma_meV"], rlk["Gamma_meV"], delta=5.0e-4)

        # Automated SO(3)^N local spin-frame covariance + Wannier orbital-gauge invariance + EFG PAS audit
        aud = eq.audit_abinitio_consistency(mat, supercell=(2, 1, 1), bc=("open", "open", "open"), test_temperature_K=15.0)
        self.assertTrue(aud["all_passed"])
        self.assertLess(aud["checks"]["local_so3_frame_covariance"]["ground_energy_infield_diff_meV"], 1.0e-12)
        self.assertLess(aud["checks"]["local_so3_frame_covariance"]["kubo_chi_tensor_max_diff_emu_per_mol"], 1.0e-12)
        self.assertLess(aud["checks"]["wannier_orbital_gauge_invariance"]["max_band_dispersion_diff_meV"], 1.0e-11)

        # High-field field-polarized LSWT magnon spectrum invariance under site-dependent local SO(3) rotations
        rng = np.random.default_rng(99)
        r0, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        r1, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if float(np.linalg.det(r0)) < 0.0:
            r0[:, 0] *= -1.0
        if float(np.linalg.det(r1)) < 0.0:
            r1[:, 0] *= -1.0
        mat_rot = mat.transform_local_spin_frames({0: r0, 1: r1})
        b_high = (0.0, 0.0, 8.0)
        w_global = mat.to_lswt(supercell=(1, 1, 1), B_field_T=b_high).solve_spectrum([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])["omegas_meV"]
        w_local = mat_rot.to_lswt(supercell=(1, 1, 1), B_field_T=b_high).solve_spectrum([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])["omegas_meV"]
        np.testing.assert_allclose(w_global, w_local, atol=1.0e-9)

        # Magnetoelastic derivative dJ / dQ across strained structure
        mat_disp = _build_honeycomb_t2g_material()
        mat_disp.exchange_bonds = [
            eq.ExchangeBond3D(b.site_u, b.site_v, b.cell_shift, 1.04 * b.J_tensor_meV, bond_label=b.bond_label)
            for b in mat.exchange_bonds
        ]
        me = mat.compute_magnetoelastic_derivative(mat_disp, 0.02)
        self.assertEqual(len(me["exchange_derivatives"]), 2)
        np.testing.assert_allclose(
            me["exchange_derivatives"][0]["dJ_dQ_tensor_meV_per_angstrom"],
            2.0 * mat.exchange_bonds[0].J_tensor_meV,
            atol=1.0e-12,
        )

    def test_multi_config_hyperfine_fitting_and_many_body_nmr_guardrails(self) -> None:
        mat = _build_honeycomb_t2g_material()
        mat.derive_exchange_from_wannier([(0, 1, (0, 0, 0), "z"), (0, 1, (1, 0, 0), "x")], shell="t2g5")

        # 1. Single-config site_summed GIPAW succeeds for uniform q = 0 Knight shift K(T) + NMR spectrum
        nmr_k = mat.simulate_many_body_nmr(
            2, [6.0, 24.0], supercell=(2, 1, 1), bc=("open", "open", "open"), sigma_ref_ppm=1000.0
        )
        self.assertEqual(len(nmr_k["knight_shift_along_field"]), 2)
        self.assertEqual(len(nmr_k["spectra"][0]["transitions"]), 6)

        # 2. Refuses q-dependent Moriya 1/T1 on site_summed hyperfine
        with self.assertRaises(eq.SolverRefusalError):
            mat.simulate_many_body_nmr(
                2, [10.0], supercell=(2, 1, 1), bc=("open", "open", "open"), compute_moriya_t1=True
            )
        with self.assertRaises(eq.SolverRefusalError):
            mat.hyperfine_tensor(2, spin_site=0)

        # 3. Underdetermined multi-config fit raises ValueError; full-rank fit recovers 3x3 A_{ni} to < 1e-11
        r_cl = mat.structure.sites[2].cart_coords_angstrom
        r_ru = [mat.structure.sites[0].cart_coords_angstrom, mat.structure.sites[1].cart_coords_angstrom]
        with self.assertRaises(ValueError):
            eq.fit_transferred_hyperfine_from_configurations(r_cl, r_ru, np.ones((2, 2, 3)), np.ones((2, 3)))

        rng = np.random.default_rng(17)
        a0 = np.array([[1.3, 0.25, -0.1], [0.25, 1.1, 0.0], [-0.1, 0.0, 0.75]])
        a1 = np.array([[1.1, -0.25, 0.1], [-0.25, 1.3, 0.0], [0.1, 0.0, 0.75]])
        m_cfgs = rng.normal(size=(9, 2, 3))
        b_cfgs = np.einsum("ab,cb->ca", a0, m_cfgs[:, 0]) + np.einsum("ab,cb->ca", a1, m_cfgs[:, 1])
        hf_fit, meta_fit = eq.fit_transferred_hyperfine_from_configurations(
            r_cl, r_ru, m_cfgs, b_cfgs, nucleus_index=2, magnetic_site_indices=[0, 1]
        )
        self.assertLess(meta_fit["rms_residual_T"], 1.0e-12)
        np.testing.assert_allclose(hf_fit[0].A_total_T_per_muB, a0, atol=1.0e-11)
        np.testing.assert_allclose(hf_fit[1].A_total_T_per_muB, a1, atol=1.0e-11)

        mat.hyperfine_couplings = hf_fit
        nmr_t1 = mat.simulate_many_body_nmr(
            2, [12.0, 30.0], supercell=(2, 1, 1), bc=("open", "open", "open"), sigma_ref_ppm=1000.0, compute_moriya_t1=True
        )
        self.assertIsNotNone(nmr_t1["moriya_t1"])
        self.assertTrue(all(r > 0.0 for r in nmr_t1["moriya_t1"]["inv_t1_s_inv"]))

    def test_wannier_to_fermion_graph_multiorbital_kanamori_parity(self) -> None:
        # 2-orbital e_g Wannier90 _hr.dat on 2-cell open chain vs FermionGraphModel.two_orbital_chain_or_ladder
        struct = eq.CrystalStructure(
            np.diag([3.9, 10.0, 10.0]),
            [eq.CrystalSite(0, "Ni1", "Ni", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), is_magnetic=True)],
            formula="NiO2",
        )
        hr_lines = [" wannier90 2-orb", " 2", " 3", " 1 1 1"]
        for rx in (-1, 0, 1):
            h_ev = np.zeros((2, 2), dtype=np.float64)
            if rx == 0:
                h_ev[0, 0], h_ev[1, 1] = 0.0, 0.25e-3 * 1000.0 * 1e-3  # 0.25 eV = 250 meV
            elif rx == 1:
                h_ev = -np.array([[1.0, 0.3], [0.3, 0.5]]) * 1.0e-3  # t_a=1.0, t_b=0.5, t_ab=0.3 meV
            elif rx == -1:
                h_ev = -np.array([[1.0, 0.3], [0.3, 0.5]]).T * 1.0e-3
            for m in range(2):
                for n in range(2):
                    hr_lines.append(f" {rx:3d}   0   0 {m+1:3d} {n+1:3d} {h_ev[m, n]:14.9f} {0.0:14.9f}")

        w2 = eq.parse_wannier90_hr("\n".join(hr_lines), orbital_site_indices=[0, 0], orbital_labels=["x2y2", "z2"])
        mat2 = eq.AbInitioMaterialModel("Ni_2orb", struct, wannier=w2)
        fg_w = mat2.to_fermion_graph(
            supercell=(2, 1, 1),
            bc=("open", "open", "open"),
            U_meV=4.5,
            kanamori_J_H_meV=0.5,
            n_up=2,
            n_down=2,
        )
        fg_ref = eq.FermionGraphModel.two_orbital_chain_or_ladder(
            n_cells=2,
            t_a=1.0,
            t_b=0.5,
            t_ab=0.3,
            U_a=4.5,
            U_b=4.5,
            U_interorb=None,
            kanamori_J_H=0.5,
            delta_cf=0.25,
            n_up=2,
            n_down=2,
        )
        e_w = fg_w.exact_sector_ed()["energy"]
        e_ref = fg_ref.exact_sector_ed()["energy"]
        self.assertAlmostEqual(e_w, e_ref, places=11)

    @staticmethod
    def _qe_relax_stdout(cycles) -> str:
        """`pw.x` relax stdout for a two-atom cell; each cycle is (outcome, iterations, energy_Ry, E_F_eV, moment_muB).

        ref: line layout from the QE 7.6 sources, `PW/src/electrons.f90` (formats 9002, 9010, 9101, 9110, 9120) and
        `PW/src/report_mag.f90` (format 1021). As in QE, the Fermi energy, the `!` energy and the site moments are
        printed only by a converged cycle.
        """
        out = [
            "     Program PWSCF v.7.6 starts on  1Jan2027",
            "     lattice parameter (alat)  =       7.8800  a.u.",
            "     crystal axes: (cart. coord. in units of alat)",
            "               a(1) = (   1.000000   0.000000   0.000000 )",
            "               a(2) = (   0.000000   1.000000   0.000000 )",
            "               a(3) = (   0.000000   0.000000   1.000000 )",
            "     Starting magnetic structure",
        ]
        for step, (outcome, n_it, e_ry, ef, mom) in enumerate(cycles):
            out += ["ATOMIC_POSITIONS (crystal)", "Ni 0.0 0.0 0.0", f"O 0.5 0.5 {0.5 + 0.01 * step:.4f}", ""]
            out += ["", "     Self-consistent Calculation"]
            for it in range(1, n_it + 1):
                out += ["", f"     iteration #{it:3d}     ecut=    60.00 Ry     beta= 0.25"]
                if it < n_it or outcome != "achieved":
                    out += [f"     total energy              =  {e_ry + 0.5:15.8f} Ry"]
                    out += [f"     total magnetization       = {mom + 0.5:9.2f} Bohr mag/cell"]
            if outcome == "achieved":
                out += [
                    "",
                    "     Magnetic moment per site  (integrated on atomic sphere of radius R)",
                    f"     atom   1 (R=0.103)  charge={7.2:8.4f}  magn={mom:8.4f}",
                    f"     atom   2 (R=0.076)  charge={3.9:8.4f}  magn={-0.02:8.4f}",
                    "",
                    "     End of self-consistent calculation",
                    "",
                    f"     the Fermi energy is {ef:9.4f} ev",
                    "",
                    f"!    total energy              =  {e_ry:15.8f} Ry",
                    f"     total magnetization       = {mom:9.2f} Bohr mag/cell",
                    "",
                    f"     convergence has been achieved in {n_it:3d} iterations",
                ]
            elif outcome == "failed":
                out += ["", "     End of self-consistent calculation", ""]
                out += [f"     convergence NOT achieved after {n_it:3d} iterations: stopping"]
        return "\n".join(out) + "\n"

    def test_qe_relax_scf_status_is_that_of_the_last_cycle(self) -> None:
        steps = [("achieved", 12, -100.0, 5.0, 1.10), ("achieved", 7, -100.2, 5.2, 1.30)]
        for name, last, n_last in (("failed", ("failed", 9, -99.0, 0.0, 0.2), 9), ("killed", ("killed", 4, -99.0, 0.0, 0.2), 4)):
            with self.subTest(name):
                txt = self._qe_relax_stdout(steps + [last])
                rep, pw = eq.parse_qe_pw_output(txt), eq.parse_qe_pw_structure(txt)
                self.assertIs(rep["scf_converged"], False)
                self.assertIs(pw["scf_converged"], False)
                self.assertEqual((rep["scf_iterations"], rep["n_scf_cycles"], rep["n_scf_cycles_converged"]), (n_last, 3, 2))
                # Everything electronic comes from step 2, the last converged one, not from a mixture of steps 2 and 3.
                self.assertEqual((rep["total_energy_ry"], rep["fermi_energy_eV"]), (-100.2, 5.2))  # definition: value written into the input text above
                self.assertEqual((rep["total_magnetization_muB_cell"], rep["site_moments_muB"][1]), (1.30, 1.30))
                self.assertEqual((pw["fermi_energy_eV"], pw["total_magnetization_muB"], pw["site_moments_muB"][0]), (5.2, 1.30, 1.30))
                self.assertAlmostEqual(pw["structure"].sites[1].frac_coords[2], 0.52, places=9)
                for w in (rep["warnings"], pw["warnings"]):
                    self.assertTrue(any("scf_not_converged" in x and "2 of 3 cycles converged" in x for x in w), w)

        # Negative control: the same run with a converged last cycle must not be flagged.
        txt = self._qe_relax_stdout(steps + [("achieved", 5, -100.3, 5.3, 1.40)])
        rep, pw = eq.parse_qe_pw_output(txt), eq.parse_qe_pw_structure(txt)
        self.assertIs(rep["scf_converged"], True)
        self.assertIs(pw["scf_converged"], True)
        self.assertEqual((rep["scf_iterations"], rep["total_energy_ry"], rep["total_magnetization_muB_cell"]), (5, -100.3, 1.40))  # definition: value written into the input text above
        self.assertEqual((rep["warnings"], pw["warnings"]), ([], []))

        # An input file has no SCF cycle; a run whose only cycle failed keeps its last iteration.
        self.assertIsNone(eq.parse_qe_pw_structure(self._qe_relax_stdout([]) + "ATOMIC_POSITIONS (crystal)\nNi 0 0 0\n")["scf_converged"])
        only = eq.parse_qe_pw_output(self._qe_relax_stdout([("failed", 9, -99.0, 0.0, 0.2)]))
        self.assertEqual((only["scf_converged"], only["scf_iterations"], only["total_energy_ry"]), (False, 9, -98.5))

    def test_unconverged_last_relax_cycle_is_refused_as_scf_seed(self) -> None:
        import pathlib
        import tempfile

        good = [("achieved", 12, -100.0, 5.0, 1.1)]
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "a.save"
            src.mkdir()
            (src / "charge-density.dat").write_bytes(b"rho")
            eq.stage_qe_scf_seed_bundle(src, pathlib.Path(tmp) / "b.save", require_converged_pw_out=self._qe_relax_stdout(good))
            with self.assertRaisesRegex(Exception, "unconverged_scf_seed_source"):
                eq.stage_qe_scf_seed_bundle(
                    src,
                    pathlib.Path(tmp) / "c.save",
                    require_converged_pw_out=self._qe_relax_stdout(good + [("failed", 9, -99.0, 0.0, 0.2)]),
                )

    def test_pw_structure_reads_qe7_site_moments(self) -> None:
        txt = self._qe_relax_stdout([("achieved", 12, -100.0, 5.0, 1.0604)])
        pw = eq.parse_qe_pw_structure(txt)
        self.assertEqual(pw["site_moments_muB"], {0: 1.0604, 1: -0.02})  # definition: value written into the input text above; 0-based
        self.assertEqual(eq.parse_qe_pw_output(txt)["site_moments_muB"], {1: 1.0604, 2: -0.02})  # definition: value written into the input text above; 1-based
        self.assertEqual([s.is_magnetic for s in pw["structure"].sites], [True, False])
        self.assertFalse(any("missing_site_moments" in w for w in pw["warnings"]))
        # Negative control: without the moment lines the warning must still appear.
        bare = "\n".join(ln for ln in txt.splitlines() if "magn=" not in ln)
        self.assertTrue(any("missing_site_moments" in w for w in eq.parse_qe_pw_structure(bare)["warnings"]))

    def test_real_fortran_qe_pw_and_gipaw_stdout_formats(self) -> None:
        pw_stdout = """
     Program PWSCF v.7.3 starts on 10Dec2026
     lattice parameter (alat)  =      11.30056214  a.u.
     crystal axes: (cart. coord. in units of alat)
               a(1) = (   1.000000   0.000000   0.000000 )
               a(2) = (  -0.500000   0.866025   0.000000 )
               a(3) = (   0.000000   0.000000   2.500000 )

     Cartesian axes
     site n.     atom                  positions (alat units)
         1           Ru  tau(   1) = (   0.0000000   0.5773503   0.0000000  )
         2           Cl  tau(   2) = (   0.5000000   0.2886751   0.2500000  )
         3           Ce  tau(   3) = (   0.0000000   0.0000000   0.5000000  )

     the Fermi energy is     5.8124 ev
     atom:    1    charge:   14.2105    magn:    0.9142    constr:    0.0000
     atom:    2    charge:    6.8947    magn:    0.0429    constr:    0.0000
"""
        pw_res = eq.parse_qe_pw_structure(pw_stdout)
        self.assertEqual(len(pw_res["structure"].sites), 3)
        self.assertTrue(pw_res["structure"].sites[0].is_magnetic)
        self.assertAlmostEqual(pw_res["fermi_energy_eV"], 5.8124, places=6)
        self.assertAlmostEqual(pw_res["site_moments_muB"][0], 0.9142, places=6)

        # Authentic Fortran stdout layout from qe-gipaw: efg.f90, nmr_shift.f90, hyperfine.f90, g_tensor_crystal.f90
        gipaw_fortran_stdout = """
     Program QE-GIPAW v.7.3 starts on 10Dec2026

     ----- total EFG -----
     Cl  2        0.180000        0.045000        0.000000
     Cl  2        0.045000        0.120000        0.000000
     Cl  2        0.000000        0.000000       -0.300000

     Cl  2    Vxx=    0.0983    axis=( -0.435162  0.900352  0.000000)
     Cl  2    Vyy=    0.2017    axis=(  0.900352  0.435162  0.000000)
     Cl  2    Vzz=   -0.3000    axis=(  0.000000  0.000000  1.000000)
     Cl  2    Q  =   -8.1650 1e-30 m^2
     Cl  2    Cq =    5.7555 MHz
     Cl  2    eta=    0.34469

     Total NMR chemical shifts in ppm:
     Atom  2  Cl   pos: (  0.500000  0.288675  0.250000)  Total sigma:     983.33
          920.0000       15.0000        0.0000
           15.0000      950.0000        0.0000
            0.0000        0.0000     1080.0000

     ----- dipolar in MHz -----
     ----- total dipolar (symmetrized) -----
     Ru  1        4.200000        0.000000        0.000000
     Ru  1        0.000000        4.200000        0.000000
     Ru  1        0.000000        0.000000       -8.400000

     Cl  2        1.700000        1.100000        0.000000
     Cl  2        1.100000        1.300000        0.000000
     Cl  2        0.000000        0.000000       -3.000000

     Ce  3        0.000000        0.000000        0.000000
     Ce  3        0.000000        0.000000        0.000000
     Ce  3        0.000000        0.000000        0.000000

     Cl  2    Axx=    0.3819    axis=( -0.633989  0.773342  0.000000)
     Cl  2    Ayy=    2.6181    axis=(  0.773342  0.633989  0.000000)
     Cl  2    Azz=   -3.0000    axis=(  0.000000  0.000000  1.000000)

     ----- Fermi contact in MHz -----
                  bare            GIPAW        core-relax         total
     Ru  1      -18.500000       -4.200000      -12.300000      -35.000000
     Cl  2        9.100000        4.200000       -0.800000       12.500000
     Ce  3        0.000000        0.000000        0.000000        0.000000

     Delta g - relativistic-mass-correction
     -181.8418

     Delta g - spin-orbit-bare
       58.4845    0.0000    0.0000
        0.0000 -528.6593    0.0000
        0.0000    0.0000 1030.3405

     Delta g - total
      -12500.0     400.0       0.0
         400.0  -12500.0       0.0
           0.0       0.0   18200.0
"""
        parsed = eq.parse_qe_gipaw_output(gipaw_fortran_stdout, site_isotopes={1: "35Cl"})
        # 1. EFG on Atom 2 (0-based index 1) did NOT leak into dipolar block
        self.assertEqual(list(parsed["efg_sites"].keys()), [1])
        self.assertAlmostEqual(parsed["efg_sites"][1].C_Q_MHz, 5.7555, places=3)

        # 2. NMR chemical shielding on Atom 2 (0-based index 1)
        self.assertIn(1, parsed["shielding_sites"])
        self.assertAlmostEqual(float(np.mean(np.diag(parsed["shielding_sites"][1].sigma_tensor_ppm))), 983.333333, places=4)

        # 3. Hyperfine from `total dipolar (symmetrized)` + `Fermi contact in MHz` (4-column total);
        # spinless Ce (index 2, I=0, zero coupling) is skipped cleanly while Ru (0) and 35Cl (1) are parsed!
        hf_by_site = {h.nucleus_index: h for h in parsed["hyperfine_entries"]}
        self.assertEqual(sorted(hf_by_site.keys()), [0, 1])
        cl_hf = hf_by_site[1]
        expected_tot_mhz = np.array(
            [
                [14.2, 1.1, 0.0],
                [1.1, 13.8, 0.0],
                [0.0, 0.0, 9.5],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(
            cl_hf.spin_hyperfine_matrix_MHz("35Cl", g_tensor=2.0),
            expected_tot_mhz,
            atol=1.0e-11,
        )
        self.assertIsNotNone(cl_hf.A_fermi_contact_T_per_muB)
        self.assertIsNotNone(cl_hf.A_dipolar_T_per_muB)
        self.assertAlmostEqual(float(np.trace(cl_hf.A_dipolar_T_per_muB)), 0.0, places=12)

        # 4. EPR `Delta g - total` (ignoring intermediate `Delta g - spin-orbit-bare`)
        self.assertIsNotNone(parsed["epr_g_tensor"])
        self.assertAlmostEqual(float(parsed["epr_g_tensor"][2, 2]), eq.FREE_ELECTRON_G + 0.0182, places=9)
        self.assertAlmostEqual(float(parsed["epr_g_tensor"][0, 1]), 0.0004, places=9)

        # 5. Gauss output unit conversion check
        gipaw_gauss = """
     ----- total dipolar (symmetrized) -----
     Cl  1        2.000000        0.000000        0.000000
     Cl  1        0.000000       -1.000000        0.000000
     Cl  1        0.000000        0.000000       -1.000000
     ----- Fermi contact in Gauss -----
                  bare            GIPAW        core-relax         total
     Cl  1        3.000000        1.000000        0.000000        4.000000
"""
        p_g = eq.parse_qe_gipaw_output(gipaw_gauss, site_isotopes={0: "35Cl"})
        a_mhz_g = p_g["hyperfine_entries"][0].spin_hyperfine_matrix_MHz("35Cl", g_tensor=2.0)
        self.assertAlmostEqual(float(a_mhz_g[0, 0]), 6.0 * (eq.FREE_ELECTRON_G * 13.996244936 * 1.0e-4 * 1.0e3), delta=1.0e-3)

        # 6. `include_core_relax=False` excludes fixed-5-Bohr core-relax overlap column (`bare + GIPAW` only)
        # and `spin_projection_factor` rescales rare-earth Lande `(g_J - 1) / (g_J * S_DFT)` cleanly
        p_nocr = eq.parse_qe_gipaw_output(
            gipaw_fortran_stdout,
            site_isotopes={1: "35Cl"},
            include_core_relax=False,
            spin_projection_factor=0.25,
        )
        cl_nocr = {h.nucleus_index: h for h in p_nocr["hyperfine_entries"]}[1]
        # For Cl 2 above: bare (9.1) + GIPAW (4.2) = 13.3 MHz (vs total 12.5 MHz with core-relax -0.8), scaled by 0.25
        expected_nocr_mhz = 0.25 * (
            13.3 * np.eye(3)
            + np.array([[1.7, 1.1, 0.0], [1.1, 1.3, 0.0], [0.0, 0.0, -3.0]], dtype=np.float64)
        )
        np.testing.assert_allclose(
            cl_nocr.spin_hyperfine_matrix_MHz("35Cl", g_tensor=2.0),
            expected_nocr_mhz,
            atol=1.0e-11,
        )

    def test_cif_importer_zero_and_mixed_occupancy(self) -> None:
        """
        Reference kind: analytic (atoms counted by hand). Refinement programs list both elements of an ordered
        site, one of them with occupancy 0. The empty entry must not take the place of the atom, whatever the
        order of the rows. Two elements that really share a position cannot be represented; that is reported.
        """
        head = """
data_ordered_test_cell
_cell_length_a 4.0
_cell_length_b 4.0
_cell_length_c 8.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
  'x, y, z'
  '-x, -y, -z'
loop_
_atom_site_label
_atom_site_occupancy
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_type_symbol
"""
        def rows(occ_la_at_half: float) -> list[str]:
            return [
                "La1 1.0 0 0 0 La",
                "Ba1 0.0000 0 0 0 Ba",
                f"La2 {occ_la_at_half} 0 0 0.5 La",
                f"Ba2 {1.0 - occ_la_at_half} 0 0 0.5 Ba",
                "O1 1.0 0.5 0.5 0.25 O",
            ]

        def composition(atom_rows: list[str]) -> dict[str, int]:
            sites = eq.parse_cif_structure(head + "\n".join(atom_rows) + "\n")["structure"].sites
            return {el: sum(s.element == el for s in sites) for el in ("La", "Ba", "O")}

        want = {"La": 1, "Ba": 1, "O": 2}
        # negative control: a really mixed site, where keeping one atom does change the composition
        assert_falsifiable(lambda occ: composition(rows(occ)) == want, 0.0, 0.5, what="CIF composition")
        self.assertEqual(composition(rows(0.0)[::-1]), want)

        ordered = eq.parse_cif_structure(head + "\n".join(rows(0.0)) + "\n")
        self.assertEqual(ordered["skipped_zero_occupancy_sites"], ["Ba1", "La2"])
        self.assertEqual(ordered["shared_position_conflicts"], [])
        self.assertEqual([o["wyckoff_label"] for o in ordered["wyckoff_orbits"]], ["La1", "Ba2", "O1"])

        mixed = eq.parse_cif_structure(head + "\n".join(rows(0.5)) + "\n")
        self.assertEqual(
            mixed["shared_position_conflicts"],
            [{"kept": "La2", "kept_element": "La", "dropped": "Ba2", "dropped_element": "Ba"}],
        )
        self.assertTrue(any("Ba2" in w and "La2" in w for w in mixed["warnings"]))

    def test_cif_importer_centering_primitive_reduction_and_qe_pw_exporter(self) -> None:
        # 1. Polar orthorhombic A-centered (A m 2 m) synthetic bilayer oxide CIF (conventional Z=2 -> primitive Z=1)
        cif_am2m = """
data_synthetic_bilayer_am2m
_cell_length_a    5.4000(3)
_cell_length_b    5.4500(3)
_cell_length_c    20.5000(8)
_cell_angle_alpha 90
_cell_angle_beta  90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'A m 2 m'
loop_
_space_group_symop_operation_xyz
  'x, y, z'
  '-x, y, -z'
  '-x, y, z'
  'x, y, -z'
  'x, y+1/2, z+1/2'
  '-x, y+1/2, -z+1/2'
  '-x, y+1/2, z+1/2'
  'x, y+1/2, -z+1/2'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
  La1  La3+  0.00000  0.25000  0.50000  1.0
  M1   Ni2+  0.00000  0.25100  0.09600  1.0
  M2   Ni2+  0.50000  0.24900  0.40400  1.0
  O1   O2-   0.25000  0.00200  0.09500  1.0
  O2   O2-   0.00000  0.24500  0.00000  0.98
"""
        conv = eq.parse_cif_structure(cif_am2m, magnetic_elements=["Ni"], reduce_to_primitive=False)
        prim = eq.parse_cif_structure(cif_am2m, magnetic_elements=["Ni"], reduce_to_primitive=True)
        self.assertEqual(conv["detected_centering"], "A")
        self.assertFalse(conv["reduced_to_primitive"])
        self.assertTrue(prim["reduced_to_primitive"])
        # Conventional volume is 2x primitive volume, and global x || a axis is preserved unrotated!
        self.assertEqual(len(conv["structure"].sites), 2 * len(prim["structure"].sites))
        self.assertAlmostEqual(
            conv["structure"].volume_angstrom3,
            2.0 * prim["structure"].volume_angstrom3,
            places=8,
        )
        np.testing.assert_allclose(prim["structure"].lattice_vectors_angstrom[0], [5.4, 0.0, 0.0], atol=1.0e-12)
        self.assertEqual(len(prim["warnings"]), 1)  # O2 occupancy 0.98 warning

        # Export QE pw.x input with sublattice-split starting magnetization + Hubbard U and round-trip parse
        qe_in = eq.export_qe_pw_input(
            prim["structure"],
            prefix="am2m_test",
            pseudopotentials={"La": "La.UPF", "Ni": "Ni.UPF", "O": "O.UPF"},
            site_starting_magnetization={"M1": 0.5, "M2": -0.5},
            hubbard_u_eV={"Ni-3d": 3.5},
            kgrid=(6, 6, 2),
        )
        self.assertIn("nspin = 2", qe_in)
        self.assertIn("U Ni1-3d 3.5000", qe_in)
        self.assertIn("U Ni2-3d 3.5000", qe_in)
        rt = eq.parse_qe_pw_structure(qe_in, magnetic_elements=["Ni"])
        self.assertEqual(len(rt["structure"].sites), len(prim["structure"].sites))
        np.testing.assert_allclose(
            rt["structure"].lattice_vectors_angstrom,
            prim["structure"].lattice_vectors_angstrom,
            atol=1.0e-8,
        )

        # 2. Monoclinic C-centered (C 2/m) halide CIF reduction check
        cif_c2m = """
data_monoclinic_c2m
_cell_length_a    6.530
_cell_length_b    11.330
_cell_length_c    6.530
_cell_angle_alpha 90
_cell_angle_beta  110.4
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'C 2/m'
loop_
_symmetry_equiv_pos_as_xyz
  'x, y, z'
  '-x, y, -z'
  '-x, -y, -z'
  'x, -y, z'
  'x+1/2, y+1/2, z'
  '-x+1/2, y+1/2, -z'
  '-x+1/2, -y+1/2, -z'
  'x+1/2, -y+1/2, z'
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
  Yb1  0.0000  0.1667  0.0000
  Cl1  0.2520  0.3240  0.2360
  Cl2  0.2380  0.0000  0.2280
"""
        c2m_conv = eq.parse_cif_structure(cif_c2m, magnetic_elements=["Yb"], reduce_to_primitive=False)
        c2m_prim = eq.parse_cif_structure(cif_c2m, magnetic_elements=["Yb"], reduce_to_primitive=True)
        self.assertEqual(c2m_prim["detected_centering"], "C")
        self.assertEqual(len(c2m_conv["structure"].sites), 16)
        self.assertEqual(len(c2m_prim["structure"].sites), 8)
        self.assertEqual(c2m_prim["structure"].formula, "YbCl3")

    def test_four_index_wannier_coulomb_gauge_invariance_and_lande_projection(self) -> None:
        u4 = eq.build_kanamori_four_index_tensor(3, 3200.0, 480.0)
        h1 = np.diag([0.0, 95.0, 210.0]).astype(np.complex128)
        rng = np.random.default_rng(31)

        # Complex U(3) Wannier gauge change preserves exact 2-particle Fock spectrum when (H_1, U_{mnpq}) co-rotate,
        # while breaking restricted 3-parameter real Kanamori closure!
        q_u, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        q_o, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        u4_u = eq.rotate_four_index_coulomb_tensor(u4, q_u)
        u4_o = eq.rotate_four_index_coulomb_tensor(u4, q_o)

        spec_orig = eq.two_particle_coulomb_spectrum_meV(h1, u4)
        spec_rot_u = eq.two_particle_coulomb_spectrum_meV(q_u.conj().T @ h1 @ q_u, u4_u)
        np.testing.assert_allclose(spec_orig, spec_rot_u, atol=1.0e-10)

        proj_o = eq.project_four_index_to_kanamori(u4_o)
        proj_u = eq.project_four_index_to_kanamori(u4_u)
        self.assertTrue(proj_o["exact_kanamori_closed"])
        self.assertLess(proj_o["non_kanamori_residual_meV"], 1.0e-10)
        self.assertFalse(proj_u["exact_kanamori_closed"])
        self.assertGreater(proj_u["non_kanamori_residual_meV"], 100.0)

        # Yb3+ (^2F_{7/2}: L=3, S=1/2, J=7/2) Lande g_J = 8/7 and spin projection (g_J - 1)/g_J = +1/8
        yb_proj = eq.lande_spin_projection_factor(3, 0.5, 3.5)
        self.assertAlmostEqual(yb_proj["g_J"], 8.0 / 7.0, places=12)
        self.assertAlmostEqual(yb_proj["spin_per_muB_J_factor"], 0.125, places=12)
        self.assertAlmostEqual(yb_proj["dft_spin_to_J_moment_scale"], 0.25, places=12)

    def test_139la_iaea_quadrupole_moment_and_deterministic_paw_gipaw_safeguards(self) -> None:
        # (A) IAEA Stone (2016/2021) / Itkin-Eliav-Kaldor (2011) Q(139La) = +0.206(4) barn & override scaling
        la_iso = eq.get_nuclear_isotope("139La")
        self.assertAlmostEqual(la_iso.quadrupole_barn, 0.206, places=9)
        efg_sample = """
     ----- total EFG -----
     La  1        0.750000        0.000000        0.000000
     La  1        0.000000        0.750000        0.000000
     La  1        0.000000        0.000000       -1.500000
"""
        p_iaea = eq.parse_qe_gipaw_output(efg_sample)
        p_legacy = eq.parse_qe_gipaw_output(efg_sample, site_quadrupole_barn_overrides={"139La": 0.200})
        self.assertAlmostEqual(
            p_legacy["efg_sites"][0].nu_Q_MHz / p_iaea["efg_sites"][0].nu_Q_MHz,
            0.200 / 0.206,
            places=12,
        )

        # (B1) UPF v2 + legacy UPF v1 inspection & fallback warning on missing orbital cutoff labels
        upf_no_gipaw = '<UPF version="2.0.1"><PP_HEADER element="O" pseudo_type="PAW" is_paw="true" has_gipaw="false" z_valence="6.0" wfc_cutoff="48.0" rho_cutoff="380.0" mesh_size="4"/></UPF>'
        rep_no = eq.inspect_upf_pseudopotential(upf_no_gipaw)
        self.assertFalse(rep_no["has_gipaw_reconstruction_data"])
        self.assertTrue(any("upf_missing_gipaw_reconstruction" in w for w in rep_no["warnings"]))

        # Legacy UPF v1 norm-conserving GIPAW file (contains empty <PP_PAW> wrapper; must NOT be misread as PAW!)
        upf_v1_nc = """<PP_INFO>Generated by atomic</PP_INFO>
<PP_HEADER>
   0                   Version Number
   C                   Element
   NC                  Norm - Conserving pseudopotential
    F                  Nonlinear Core Correction
 SLA  PW   PBX  PBC    PBE  Exchange-Correlation functional
    4.00000000000      Z valence
  -10.72742784341      Total energy
      0.000      0.000 Suggested cutoff for wfc and rho
    1                  Max angular momentum component
 1073                  Number of points in mesh
    2    1             Number of Wavefunctions, Number of Projectors
</PP_HEADER>
<PP_PAW><PP_PAW_FORMAT_VERSION>0.1</PP_PAW_FORMAT_VERSION></PP_PAW>
<PP_GIPAW_RECONSTRUCTION_DATA>
<PP_GIPAW_CORE_ORBITALS><PP_GIPAW_CORE_ORBITAL>0.0</PP_GIPAW_CORE_ORBITAL></PP_GIPAW_CORE_ORBITALS>
<PP_GIPAW_ORBITALS><PP_GIPAW_AE_ORBITAL>0.0</PP_GIPAW_AE_ORBITAL></PP_GIPAW_ORBITALS>
</PP_GIPAW_RECONSTRUCTION_DATA>"""
        rep_v1 = eq.inspect_upf_pseudopotential(upf_v1_nc)
        self.assertEqual(rep_v1["upf_format_version"], 1)
        self.assertEqual(rep_v1["element"], "C")
        self.assertEqual(rep_v1["pseudo_type"], "NC")
        self.assertFalse(rep_v1["is_paw"])
        self.assertFalse(rep_v1["is_ultrasoft"])
        self.assertAlmostEqual(rep_v1["z_valence"], 4.0, places=9)
        self.assertTrue(rep_v1["has_gipaw_reconstruction_data"])
        self.assertTrue(any("upf_v1_zero_suggested_cutoffs" in w for w in rep_v1["warnings"]))

        upf_missing_attrs = """<UPF version="2.0.1">
  <PP_HEADER element="La" pseudo_type="PAW" is_paw="true" has_gipaw="true" paw_as_gipaw="false" z_valence="11.0" wfc_cutoff="45.0" rho_cutoff="360.0" mesh_size="4"/>
  <PP_MESH mesh="4"><PP_R>0.50 1.20 1.65 2.40</PP_R></PP_MESH>
  <PP_PSWFC>
    <PP_CHI.1 index="1" label="5P" l="1" cutoff_radius="1.50" ultrasoft_cutoff_radius="1.65"></PP_CHI.1>
  </PP_PSWFC>
  <PP_PAW>
    <PP_AUGMENTATION cutoff_r="-1.0" cutoff_r_index="3"></PP_AUGMENTATION>
  </PP_PAW>
  <PP_GIPAW gipaw_data_format="2">
    <PP_GIPAW_CORE_ORBITALS number_of_core_orbitals="1">
      <PP_GIPAW_CORE_ORBITAL.1 index="1" label="1S"></PP_GIPAW_CORE_ORBITAL.1>
    </PP_GIPAW_CORE_ORBITALS>
    <PP_GIPAW_ORBITALS number_of_valence_orbitals="2">
      <PP_GIPAW_ORBITAL.1 index="1" label="5P" l="1"></PP_GIPAW_ORBITAL.1>
      <PP_GIPAW_ORBITAL.2 index="2" label="4F" l="3"></PP_GIPAW_ORBITAL.2>
    </PP_GIPAW_ORBITALS>
  </PP_GIPAW>
</UPF>"""
        rep_fix = eq.inspect_upf_pseudopotential(upf_missing_attrs, fix_missing_gipaw_orbital_cutoffs=True)
        self.assertTrue(rep_fix["has_gipaw_reconstruction_data"])
        self.assertEqual(rep_fix["missing_gipaw_cutoff_attributes"], 2)
        self.assertTrue(rep_fix["augmentation_negative_cutoff_r"])
        self.assertEqual(rep_fix["num_patched_tags"], 3)
        self.assertEqual(rep_fix["fallback_orbital_labels"], ["4F"])
        self.assertTrue(any("upf_default_cutoff_fallback" in w for w in rep_fix["warnings"]))
        rep_recheck = eq.inspect_upf_pseudopotential(rep_fix["patched_upf_text"])
        self.assertEqual(rep_recheck["missing_gipaw_cutoff_attributes"], 0)
        self.assertFalse(rep_recheck["augmentation_negative_cutoff_r"])

        # (B2) Bulk PAW `local-TF` refusal (`nspin=1` and `nspin=2`) & `two_fermi_energies` preflight audit
        struct_ox = eq.CrystalStructure(
            np.diag([3.90, 3.90, 12.00]),
            [
                eq.CrystalSite(0, "M1", "Ni", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), is_magnetic=True),
                eq.CrystalSite(1, "O1", "O", (0.5, 0.0, 0.0), (1.95, 0.0, 0.0), is_magnetic=False),
                eq.CrystalSite(2, "La1", "La", (0.5, 0.5, 0.25), (1.95, 1.95, 3.00), is_magnetic=False),
            ],
            formula="LaNiO",
        )
        with self.assertRaises(eq.SolverRefusalError):
            eq.export_qe_pw_input(struct_ox, mixing_mode="local-TF")
        pw_safe = eq.export_qe_pw_input(struct_ox, site_starting_magnetization={"M1": 0.4})
        self.assertIn("verbosity = 'high'", pw_safe)
        self.assertIn("mixing_mode = 'plain'", pw_safe)
        self.assertIn("mixing_beta = 0.25", pw_safe)

        upf_ni = '<UPF version="2.0.1"><PP_HEADER element="Ni" pseudo_type="PAW" is_paw="true" has_gipaw="true" paw_as_gipaw="true" z_valence="10.0" wfc_cutoff="52.0" rho_cutoff="416.0" mesh_size="4"/><PP_GIPAW gipaw_data_format="2"><PP_GIPAW_CORE_ORBITALS number_of_core_orbitals="1"><PP_GIPAW_CORE_ORBITAL.1/></PP_GIPAW_CORE_ORBITALS></PP_GIPAW></UPF>'
        upf_o = '<UPF version="2.0.1"><PP_HEADER element="O" pseudo_type="PAW" is_paw="true" has_gipaw="true" paw_as_gipaw="true" z_valence="6.0" wfc_cutoff="48.0" rho_cutoff="384.0" mesh_size="4"/><PP_GIPAW gipaw_data_format="2"><PP_GIPAW_CORE_ORBITALS number_of_core_orbitals="1"><PP_GIPAW_CORE_ORBITAL.1/></PP_GIPAW_CORE_ORBITALS></PP_GIPAW></UPF>'
        upfs = {"Ni": upf_ni, "O": upf_o, "La": rep_fix["patched_upf_text"]}

        pf_bad = eq.preflight_qe_gipaw_calculation(
            struct_ox,
            upf_files=upfs,
            ecutwfc_ry=40.0,
            ecutrho_ry=240.0,
            nbnd=10,
            nspin=2,
            tot_magnetization=1.0,
            occupations="smearing",
            mixing_mode="local-TF",
            gipaw_jobs=("efg", "hyperfine"),
            include_core_relax=True,
        )
        self.assertFalse(pf_bad["passed"])
        err_joined = "\n".join(pf_bad["errors"])
        warn_joined = "\n".join(pf_bad["warnings"])
        self.assertIn("unsafe_local_tf_paw_mixing", err_joined)
        self.assertIn("qe_gipaw_two_fermi_energies_smearing_bug", err_joined)
        self.assertIn("nbnd_below_occupied_electrons", err_joined)
        self.assertIn("insufficient_ecutwfc", warn_joined)
        self.assertIn("low_paw_ecutrho_ratio", warn_joined)
        self.assertIn("core_relax_neighbor_overlap", warn_joined)

        # Unconstrained nspin=2 (starting_magnetization without tot_magnetization) is valid for EFG!
        pf_good_nspin2_efg = eq.preflight_qe_gipaw_calculation(
            struct_ox, upf_files=upfs, ecutwfc_ry=56.0, ecutrho_ry=448.0, nspin=2, gipaw_jobs=("efg",)
        )
        self.assertTrue(pf_good_nspin2_efg["passed"])
        self.assertEqual(pf_good_nspin2_efg["errors"], [])

        # (B3) Post-flight `pw.out` (including Noncollinear 3-vector M) and `gipaw.out` safeguards
        pw_nc_out = """
     Noncollinear calculation with spin-orbit
     CELL_PARAMETERS (angstrom)
       3.90 0.00 0.00
       0.00 3.90 0.00
       0.00 0.00 12.0
     ATOMIC_POSITIONS (crystal)
       Ni 0.0 0.0 0.0
       O  0.5 0.0 0.0
     negative rho (up, down):  0.420E+00  0.180E+00
     total magnetization       =     0.30     0.40     1.20 Bohr mag/cell
     convergence NOT achieved after 100 iterations: stopping
"""
        pw_diag = eq.parse_qe_pw_structure(pw_nc_out)
        self.assertEqual(pw_diag["nspin"], 4)
        self.assertEqual(pw_diag["total_magnetization_vector_muB"], (0.30, 0.40, 1.20))
        self.assertAlmostEqual(pw_diag["total_magnetization_muB"], 1.30, places=9)
        self.assertFalse(pw_diag["scf_converged"])
        self.assertTrue(any("scf_not_converged" in w for w in pw_diag["warnings"]))
        self.assertTrue(any("residual_negative_rho" in w for w in pw_diag["warnings"]))

        gipaw_two_fermi_out = """
     SPIN  1
     SPIN  2
     smearing ngauss=   0  degauss=  0.0150 Ry
     select_spin: s_maj=2 s_min=1 rho_diff=   -1.850000
     ----- total EFG -----
     O   2        0.200000        0.000000        0.000000
     O   2        0.000000        0.200000        0.000000
     O   2        0.000000        0.000000       -0.400000
     ----- total dipolar (symmetrized) -----
     O   2        1.000000        0.000000        0.000000
     O   2        0.000000        1.000000        0.000000
     O   2        0.000000        0.000000       -2.000000
     ----- Fermi contact in MHz -----
                  bare            GIPAW        core-relax         total
     O   2       -8.000000       -4.000000       25.000000       13.000000
"""
        g_diag = eq.parse_qe_gipaw_output(
            gipaw_two_fermi_out,
            structure=struct_ox,
            pw_two_fermi_energies=True,
            include_core_relax=True,
        )
        gw = "\n".join(g_diag["warnings"])
        self.assertIn("qe_gipaw_two_fermi_energies_smearing_bug", gw)
        self.assertIn("gipaw_select_spin_sign_flipped", gw)
        self.assertIn("gipaw_unnormalized_spin_density", gw)
        self.assertIn("core_relax_neighbor_overlap", gw)
        self.assertTrue(g_diag["meta"]["select_spin"]["global_sign_flipped"])
        with self.assertRaises(eq.SolverRefusalError):
            eq.parse_qe_gipaw_output(
                gipaw_two_fermi_out,
                pw_two_fermi_energies=True,
                strict_two_fermi_check=True,
            )


if __name__ == "__main__":
    unittest.main()
