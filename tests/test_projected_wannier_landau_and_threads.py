# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Tests for:
  1. One-shot SVD projected-Wannier H(R) reconstruction from QE `atomic_proj.xml`
     with automatic sublattice Bloch-phase removal and Nyquist-weighted Hermiticity;
  2. Public C++20 thread-control API (`set_max_threads`, `get_effective_threads`,
     `max_threads_context`) and multi-thread / multi-orbital FLEX+HF reproducibility;
  3. Crystallographic `.cif` round-trip export (`export_cif_structure`), symmetry-decomposed
     Landau soft-mode curvature fitting (`extract_landau_distortion_mode`,
     `build_landau_probe_structure`, `fit_landau_soft_mode_pressure`), and the
     `preflight_qe_gipaw_calculation` DFT+U non-monotonic smearing warning.
"""

from __future__ import annotations

import math
import pathlib
import tempfile
import unittest

import numpy as np

import equipoise as eq
from equipoise.abinitio import RYDBERG_TO_EV


def _build_synthetic_atomic_proj_xml(
    kgrid: tuple[int, int, int],
    h_cell_fn,
    f_home_orb: np.ndarray,
    *,
    qe_phase_sign: float = -1.0,
    fermi_eV: float = 10.0,
) -> str:
    """Synthesizes a valid QE 7.x `atomic_proj.xml` from an analytic multi-sublattice Bloch H(k)."""
    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    n_orb = f_home_orb.shape[0]
    n_aux = 2
    nbnd = n_orb + n_aux
    nwfc = n_orb + 1  # 1 extra unused spectator orbital at index 1

    df = f_home_orb[:, None, :] - f_home_orb[None, :, :]
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<PROJECTIONS>",
        (
            f'  <HEADER NUMBER_OF_BANDS="{nbnd}" NUMBER_OF_K-POINTS="{nk}" '
            f'NUMBER_OF_SPIN_COMPONENTS="1" NUMBER_OF_ATOMIC_WFC="{nwfc}" '
            f'FERMI_ENERGY="{fermi_eV / RYDBERG_TO_EV:.12f}"/>'
        ),
        "  <EIGENSTATES>",
    ]

    for ix in range(nkx):
        for iy in range(nky):
            for iz in range(nkz):
                k_cryst = np.array([ix / nkx, iy / nky, iz / nkz], dtype=np.float64)
                h_cell = h_cell_fn(k_cryst)
                # Apply QE's continuous-position sublattice Bloch phase
                phase = np.exp(qe_phase_sign * 2.0j * math.pi * np.einsum("c,abc->ab", k_cryst, df))
                h_qe = h_cell * phase
                h_qe = 0.5 * (h_qe + h_qe.conj().T)
                evals, evecs = np.linalg.eigh(h_qe)

                # Embed into a larger (n_orb + n_aux) band manifold with spectator bands outside window
                e_all = np.concatenate([np.array([-6.0]), evals, np.array([7.5])])
                # QE overlap A[band, orb] = <psi_band | Phi_orb> = evecs.conj().T
                ovp = np.zeros((nbnd, nwfc), dtype=np.complex128)
                ovp[0, 0] = 0.95
                ovp[-1, 0] = 0.30
                ovp[1 : 1 + n_orb, 1:] = 0.85 * evecs.conj().T

                lines.append(f"    <K-POINT>{k_cryst[0]:.8f} {k_cryst[1]:.8f} {k_cryst[2]:.8f}</K-POINT>")
                e_ry_str = " ".join(f"{(ev + fermi_eV) / RYDBERG_TO_EV:.15f}" for ev in e_all)
                lines.append(f"    <E>{e_ry_str}</E>")
                lines.append("    <PROJS>")
                for w_i in range(nwfc):
                    pairs = " ".join(f"{ovp[b, w_i].real:.15f} {ovp[b, w_i].imag:.15f}" for b in range(nbnd))
                    lines.append(f'      <ATOMIC_WFC index="{w_i + 1}" spin="1">{pairs}</ATOMIC_WFC>')
                lines.append("    </PROJS>")

    lines.extend(["  </EIGENSTATES>", "</PROJECTIONS>"])
    return "\n".join(lines) + "\n"


def _make_generic_bct_structure() -> eq.CrystalStructure:
    a, c = 3.90, 22.0
    lat = np.array([[a, 0.0, 0.0], [0.0, a, 0.0], [0.5 * a, 0.5 * a, 0.5 * c]], dtype=np.float64)
    # Two vertically stacked B-site atoms wrapped into [0, 1)^3 in BCT coordinates
    fracs = [
        ("Ti1", "Ti", (0.91, 0.91, 0.18)),
        ("Ti2", "Ti", (0.09, 0.09, 0.82)),
        ("Sr1", "Sr", (0.50, 0.50, 0.00)),
        ("O1", "O", (0.00, 0.00, 0.00)),
    ]
    sites = []
    for idx, (lbl, el, fc) in enumerate(fracs):
        cc = np.array(fc, dtype=np.float64) @ lat
        sites.append(eq.CrystalSite(idx, lbl, el, fc, (float(cc[0]), float(cc[1]), float(cc[2])), is_magnetic=(el == "Ti")))
    return eq.CrystalStructure(lat, sites, formula="SrTi2O")


class TestProjectedWannierLandauAndThreads(unittest.TestCase):
    def test_atomic_proj_wannier_sublattice_gauge_and_nyquist_hermiticity(self) -> None:
        st = _make_generic_bct_structure()
        # Home-cell unwrapped coordinates of Ti1 and Ti2: (-0.09,-0.09,+0.18) and (+0.09,+0.09,-0.18)
        f_home_orb = np.array(
            [
                [-0.09, -0.09, 0.18],
                [-0.09, -0.09, 0.18],
                [0.09, 0.09, -0.18],
                [0.09, 0.09, -0.18],
            ],
            dtype=np.float64,
        )
        t_par = -0.45
        t_prime = 0.08
        t_hyb = 0.18
        t_perp = -0.55

        def h_cell_true(k: np.ndarray) -> np.ndarray:
            cx, cy = math.cos(2.0 * math.pi * k[0]), math.cos(2.0 * math.pi * k[1])
            cxy = math.cos(2.0 * math.pi * (k[0] + k[1])) + math.cos(2.0 * math.pi * (k[0] - k[1]))
            h = np.zeros((4, 4), dtype=np.complex128)
            for s in (0, 2):
                h[s, s] = 0.70 + 2.0 * t_par * (cx + cy) + 2.0 * t_prime * cxy
                h[s + 1, s + 1] = 0.10 - 0.06 * (cx + cy)
                hyb = 2.0 * t_hyb * (cx - cy)
                h[s, s + 1] = hyb
                h[s + 1, s] = hyb
            h[1, 3] = t_perp
            h[3, 1] = t_perp
            return h

        kgrid = (4, 4, 2)
        xml_txt = _build_synthetic_atomic_proj_xml(kgrid, h_cell_true, f_home_orb, qe_phase_sign=-1.0)
        res = eq.parse_qe_atomic_proj_wannier(
            xml_txt,
            state_indices=[2, 3, 4, 5],
            kgrid=kgrid,
            orbital_site_indices=[0, 0, 1, 1],
            orbital_labels=["Ti0_x2y2", "Ti0_z2", "Ti1_x2y2", "Ti1_z2"],
            structure=st,
            atom_indices_1based=[1, 1, 2, 2],
            energy_unit="eV",
            sublattice_gauge="auto",
            hopping_cutoff=1.0e-12,
        )
        wtb = res["wtb"]
        self.assertLess(res["max_band_projection_eigenvalue_error_eV"], 1.0e-12)
        self.assertLess(res["max_grid_fourier_eigenvalue_error_eV"], 1.0e-12)
        self.assertAlmostEqual(res["sublattice_gauge_sign"], 1.0, places=12)

        # Recover exact vertical inter-sublattice hopping t_perp = -H_{01}(0) = +0.55 eV at R=(0,0,0)
        t_block = wtb.hopping_block_meV(0, 1, (0, 0, 0))
        self.assertAlmostEqual(float(t_block[1, 1].real), 0.55, places=10)  # analytic: -t_perp = 0.55 eV
        # Recover exact in-plane NN hopping t_par = -H_{00}(1,0,0) = +0.45 eV
        t_nn = -float(wtb.h_r_meV[wtb._find_r_index((1, 0, 0))][0, 0].real / wtb.ndegen[wtb._find_r_index((1, 0, 0))])
        self.assertAlmostEqual(t_nn, 0.45, places=10)  # analytic: -t_par = 0.45 eV

        # Off-grid continuous k Hermiticity (including Nyquist-split R vectors on even 4x4x2 grid)
        hk_off = wtb.bloch_hamiltonian_meV((0.17, 0.31, 0.29), shift_fermi=False)
        self.assertLess(float(np.max(np.abs(hk_off - hk_off.conj().T))), 1.0e-13)
        np.testing.assert_allclose(hk_off, h_cell_true(np.array([0.17, 0.31, 0.29])), atol=1.0e-10)

        # Negative control: singular projection subspace must raise SolverRefusalError
        bad_xml = xml_txt.replace("0.85", "0.00")
        with self.assertRaises(eq.SolverRefusalError):
            eq.parse_qe_atomic_proj_wannier(
                bad_xml,
                state_indices=[2, 3, 4, 5],
                kgrid=kgrid,
                energy_unit="eV",
            )

    def test_cpp_thread_control_api_and_multithread_flex_parity(self) -> None:
        with self.assertRaises(ValueError):
            eq.set_max_threads(-1)

        eff_before = eq.get_effective_threads()
        with eq.max_threads_context(1) as eff1:
            self.assertEqual(eff1, 1)
            self.assertEqual(eq.get_effective_threads(), 1)
        self.assertEqual(eq.get_effective_threads(), eff_before)

        # Restoration on exception
        try:
            with eq.max_threads_context(2):
                raise RuntimeError("sentinel")
        except RuntimeError:
            pass
        self.assertEqual(eq.get_effective_threads(), eff_before)

        # Multi-thread reproducibility on generic 2-orbital bilayer square-lattice FLEX+HF + gap
        r_vecs = np.array(
            [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0]],
            dtype=np.int64,
        )
        h_r = np.zeros((len(r_vecs), 2, 2), dtype=np.complex128)
        h_r[0] = np.array([[0.0, -0.45], [-0.45, 0.0]], dtype=np.complex128)
        for idx in (1, 2, 3, 4):
            h_r[idx] = np.array([[-1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        for idx in (5, 6, 7, 8):
            h_r[idx] = np.array([[0.25, 0.0], [0.0, 0.25]], dtype=np.complex128)
        wtb = eq.WannierTightBinding(
            num_wann=2,
            r_vectors=r_vecs,
            ndegen=np.ones(len(r_vecs), dtype=np.int64),
            h_r_meV=h_r,
            orbital_site_indices=[0, 1],
            orbital_labels=["L0", "L1"],
            fermi_energy_meV=0.0,
        )
        kern = eq.hubbard_kernel(wtb.orbital_site_indices, U=2.0)

        results = {}
        for nth in (1, 2, 4):
            with eq.max_threads_context(nth):
                out = eq.run_flex_hartree_fock(
                    wtb,
                    kern,
                    kT=0.10,
                    density=1.70,
                    mode="relative",
                    hf_tol=1.0e-6,
                    nk=12,
                    n_freq=32,
                    tol=1.0e-7,
                    max_iter=120,
                    use_cpp=True,
                )
                sol = eq.solve_flex_gap(out.flex, n_eig=2, max_iter=50, tol=1.0e-7, use_cpp=True)
                results[nth] = (
                    out.converged,
                    out.flex.iterations,
                    float(out.flex.alpha_spin),
                    float(out.flex.alpha_charge),
                    float(sol.eigenvalues[0]),
                )

        ref_conv, ref_it, ref_as, ref_ac, ref_lam = results[1]
        self.assertTrue(ref_conv)
        for nth in (2, 4):
            conv, it, a_s, a_c, lam = results[nth]
            self.assertTrue(conv)
            self.assertEqual(it, ref_it)
            self.assertLess(abs(a_s - ref_as), 1.0e-12)
            self.assertLess(abs(a_c - ref_ac), 1.0e-12)
            self.assertLess(abs(lam - ref_lam), 1.0e-12)

    def test_cif_export_round_trip_and_landau_soft_mode_fitter(self) -> None:
        # Generic A-centered orthorhombic SrTiO3-type cell (Q=0 untilted vs Q=1 rotated)
        a_o, c_h = 5.50, 7.80
        cell0 = np.array([[a_o, 0.0, 0.0], [0.0, 0.5 * a_o, c_h], [0.0, -0.5 * a_o, c_h]], dtype=np.float64)
        base_sites_spec = [
            ("Sr1", "Sr", (0.25, 0.25, 0.25)),
            ("Sr2", "Sr", (0.75, 0.75, 0.75)),
            ("Ti1", "Ti", (0.00, 0.25, 0.25)),
            ("Ti2", "Ti", (0.50, 0.75, 0.75)),
            ("O1", "O", (0.00, 0.00, 0.00)),
            ("O2", "O", (0.50, 0.50, 0.50)),
            ("O3", "O", (0.25, 0.00, 0.50)),
            ("O4", "O", (0.25, 0.50, 0.00)),
        ]

        def _mk_struct(cell: np.ndarray, spec: list[tuple[str, str, tuple[float, float, float]]]) -> eq.CrystalStructure:
            sites = []
            for idx, (lbl, el, fc) in enumerate(spec):
                cc = np.array(fc, dtype=np.float64) @ cell
                sites.append(eq.CrystalSite(idx, lbl, el, fc, (float(cc[0]), float(cc[1]), float(cc[2]))))
            return eq.CrystalStructure(cell, sites, formula="Sr2Ti2O4")

        st0 = _mk_struct(cell0, base_sites_spec)

        # Round-trip CIF export & parse
        with tempfile.TemporaryDirectory() as tmp:
            cif_path = pathlib.Path(tmp) / "sto_test.cif"
            cif_txt = eq.export_cif_structure(st0, output_path=cif_path, data_block_name="SrTiO3_test")
            self.assertTrue(cif_path.exists())
            parsed = eq.parse_cif_structure(cif_txt)
            st_rt = parsed["structure"]
            self.assertEqual(len(st_rt.sites), len(st0.sites))
            self.assertAlmostEqual(st_rt.volume_angstrom3, st0.volume_angstrom3, places=6)

        # Construct Q=1 distorted cell with primary odd y-mirror tilt + tiny even z-breathing + orthorhombic strain
        cell1 = cell0.copy()
        cell1[0, 0] *= 1.002
        cell1[1:, 1] *= 0.998
        spec1 = []
        for lbl, el, (fx, fy, fz) in base_sites_spec:
            if lbl == "O1":
                spec1.append((lbl, el, (fx, (fy + 0.03) % 1.0, (fz - 0.03) % 1.0)))
            elif lbl == "O2":
                spec1.append((lbl, el, (fx, (fy - 0.03) % 1.0, (fz + 0.03) % 1.0)))
            elif lbl == "O3":
                spec1.append((lbl, el, (fx, (fy + 0.004) % 1.0, (fz + 0.004) % 1.0)))
            elif lbl == "O4":
                spec1.append((lbl, el, (fx, (fy + 0.004) % 1.0, (fz + 0.004) % 1.0)))
            else:
                spec1.append((lbl, el, (fx, fy, fz)))
        st1 = _mk_struct(cell1, spec1)

        # Mirror sigma_y swaps (f2, f3) in A-centered fractional coordinates
        parity_rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        mode = eq.extract_landau_distortion_mode(st0, st1, parity_frac_rotation=parity_rot)
        self.assertGreater(mode.rms_odd_angstrom, 3.0 * mode.rms_even_angstrom)

        probe_q0 = eq.build_landau_probe_structure(mode, 0.0)
        probe_q1 = eq.build_landau_probe_structure(mode, 1.0)
        np.testing.assert_allclose(probe_q0.lattice_vectors_angstrom, st0.lattice_vectors_angstrom, atol=1.0e-12)
        np.testing.assert_allclose(probe_q1.lattice_vectors_angstrom, st1.lattice_vectors_angstrom, atol=1.0e-12)

        # Analytic quartic Landau potential: A(P) = 1.6 * (P - 6.25), B(P) = 8.0 meV/atom
        pc_true = 6.25
        alpha_p = 1.6
        b_true = 8.0

        def dh_exact(p: float, q: float) -> float:
            a_p = alpha_p * (p - pc_true)
            return 0.5 * a_p * (q ** 2) + 0.25 * b_true * (q ** 4)

        probes = {
            0.0: {0.35: dh_exact(0.0, 0.35), 0.75: dh_exact(0.0, 0.75)},
            3.0: {0.35: dh_exact(3.0, 0.35), 0.75: dh_exact(3.0, 0.75)},
            6.0: {0.35: dh_exact(6.0, 0.35), 0.75: dh_exact(6.0, 0.75)},
            10.0: {0.35: dh_exact(10.0, 0.35)},
            15.0: {0.35: dh_exact(15.0, 0.35)},
        }
        rep = eq.fit_landau_soft_mode_pressure(probes)
        self.assertFalse(rep.extrapolated)
        self.assertAlmostEqual(rep.critical_pressure_GPa, 6.25, places=10)  # analytic: P_c = 6.25 GPa
        self.assertFalse(rep.points[2].is_high_symmetry)
        self.assertTrue(rep.points[3].is_high_symmetry)

    def test_preflight_dftu_nonmonotonic_smearing_warning(self) -> None:
        st = _make_generic_bct_structure()
        pf_mv = eq.preflight_qe_gipaw_calculation(
            st,
            nspin=2,
            hubbard_u_eV={"Ti-3d": 3.0},
            occupations="smearing",
            smearing="mv",
            gipaw_jobs=(),
        )
        self.assertTrue(pf_mv["passed"])
        self.assertTrue(any("dftu_nonmonotonic_smearing_oscillation_risk" in w for w in pf_mv["warnings"]))

        pf_gauss = eq.preflight_qe_gipaw_calculation(
            st,
            nspin=2,
            hubbard_u_eV={"Ti-3d": 3.0},
            occupations="smearing",
            smearing="gaussian",
            gipaw_jobs=(),
        )
        self.assertTrue(pf_gauss["passed"])
        self.assertFalse(any("dftu_nonmonotonic_smearing_oscillation_risk" in w for w in pf_gauss["warnings"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
