# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Unit, parser, covariance, and many-body NMR bridge tests for `equipoise.abinitio`."""

from __future__ import annotations

import unittest

import numpy as np

import equipoise as eq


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

        # Rydberg a.u. is exactly 1/2 of Hartree a.u.
        efg_ry = eq.EFGSiteData.from_efg_tensor(0, "17O", 2.0 * v_cart, unit="rydberg_au")
        self.assertAlmostEqual(efg_o.C_Q_MHz, efg_ry.C_Q_MHz, places=12)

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


if __name__ == "__main__":
    unittest.main()
