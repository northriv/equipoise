# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Tests for:
  1. One-shot SVD projected-Wannier H(R) reconstruction from QE `atomic_proj.xml`: the phase and
     bra-ket conventions against a real QE 7.6 output, gauge selection, the 2D projection, and
     Nyquist-weighted Hermiticity;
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
from equipoise.verification import assert_falsifiable, within

_DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"


def _build_synthetic_atomic_proj_xml(
    kgrid: tuple[int, int, int],
    h_cell_fn,
    f_home_orb: np.ndarray,
    *,
    position_phase_sign: float = 0.0,
    overlap_scale: float = 0.85,
    fermi_eV: float = 10.0,
) -> str:
    """
    Synthesizes an `atomic_proj.xml` from an analytic cell-periodic Bloch `H(k)`, in the conventions
    of QE (checked against a real QE output in `test_real_qe_output_phase_and_braket_convention`):
    cell-periodic gauge, overlaps stored as `A[band, orb] = <Phi_orb|psi_band>`.

    `position_phase_sign != 0` multiplies `H_ab(k)` by `exp(sign 2 pi i k . (f_a - f_b))` first. That
    is NOT what QE writes; it imitates a code whose Bloch sums carry the atomic position.
    """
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
                phase = np.exp(position_phase_sign * 2.0j * math.pi * np.einsum("c,abc->ab", k_cryst, df))
                h_qe = h_cell * phase
                h_qe = 0.5 * (h_qe + h_qe.conj().T)
                evals, evecs = np.linalg.eigh(h_qe)

                # Embed into a larger (n_orb + n_aux) band manifold with spectator bands outside window
                e_all = np.concatenate([np.array([-6.0]), evals, np.array([7.5])])
                # QE overlap A[band, orb] = <Phi_orb|psi_band> = evecs[orb, band]
                ovp = np.zeros((nbnd, nwfc), dtype=np.complex128)
                ovp[0, 0] = 0.95
                ovp[-1, 0] = 0.30
                ovp[1 : 1 + n_orb, 1:] = overlap_scale * evecs.T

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


def _home_cell_coords(st: eq.CrystalStructure, site_of_orbital: list[int]) -> np.ndarray:
    """Fractional coordinates of each orbital's site, moved to the periodic image nearest the origin."""
    cell = st.lattice_vectors_angstrom
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)
    out = []
    for s_i in site_of_orbital:
        cand = np.asarray(st.sites[s_i].frac_coords, dtype=np.float64)[None, :] + shifts
        out.append(cand[int(np.argmin(np.linalg.norm(cand @ cell, axis=1)))])
    return np.array(out, dtype=np.float64)


class TestProjectedWannierLandauAndThreads(unittest.TestCase):
    def test_real_qe_output_phase_and_braket_convention(self) -> None:
        """
        Reference kind: independent implementation (a real QE 7.6 `projwfc.x` output) checked against
        two analytic properties. Fixture: two O atoms at x = 0 and 0.35 a on a chain (a = 3.4 A),
        8 x 1 x 1 k points, input in `tests/data/qe76_o2_chain_scf.in`. The four pi orbitals
        (p_z, p_y on each atom; states 2, 4, 6, 8) are decoupled from the sigma bands by symmetry.
        """
        xml_path = _DATA_DIR / "qe76_o2_chain_atomic_proj.xml"
        f_orb = np.array([[0.0, 0.0, 0.0]] * 2 + [[0.35, 0.0, 0.0]] * 2, dtype=np.float64)

        def run(gauge: str) -> dict:
            return eq.parse_qe_atomic_proj_wannier(
                xml_path,
                state_indices=[2, 4, 6, 8],
                kgrid=(8, 1, 1),
                orbital_site_indices=[0, 0, 1, 1],
                orbital_frac_coords=f_orb,
                energy_window_eV=(-9.0, 2.0),
                energy_unit="eV",
                sublattice_gauge=gauge,
                hopping_cutoff=1.0e-12,
            )

        def h_ab(res: dict, r_x: int) -> complex:
            wtb = res["wtb"]
            idx = wtb._find_r_index((r_x, 0, 0))
            return complex(wtb.h_r_meV[idx][0, 2] / wtb.ndegen[idx])

        res = run("none")
        self.assertLess(res["max_band_projection_eigenvalue_error_eV"], 1.0e-12)
        self.assertLess(res["max_grid_fourier_eigenvalue_error_eV"], 1.0e-12)
        signal = abs(h_ab(res, 0))  # intra-cell pi hopping, the scale of the inter-site H(R)
        self.assertGreater(signal, 1.0)

        # 1. Gauge. Analytic: without spin-orbit coupling H(R) is real in a real orbital basis.
        #    The tolerance is 1e-6 of the signal; the two "strip" gauges are the negative controls.
        imag_by_gauge = {g: run(g)["max_imag_hr_eV"] for g in ("none", "strip_plus", "strip_minus")}
        assert_falsifiable(
            lambda g: within(imag_by_gauge[g] / signal, 1.0e-6),
            "none",
            "strip_plus",
            what="real H(R) in the QE gauge",
        )
        self.assertGreater(imag_by_gauge["strip_minus"] / signal, 0.1)
        res_auto = run("auto")
        self.assertEqual(res_auto["sublattice_gauge_chosen"], "none")
        self.assertEqual(res_auto["sublattice_gauge_sign"], 0.0)
        self.assertEqual(eq.parse_qe_atomic_proj_wannier(
            xml_path, state_indices=[2, 4, 6, 8], kgrid=(8, 1, 1), energy_window_eV=(-9.0, 2.0)
        )["sublattice_gauge_chosen"], "none")  # the default

        # 2. Bra-ket order (direction of R). Analytic: H_AB(R) = <A, 0|H|B, R> decays with the
        #    distance |R + 0.35| a, so the hop to the B atom at -0.65 a (R = -1, 2.21 A) is larger
        #    than the hop to the one at +1.35 a (R = +1, 4.59 A). Swapping bra and ket exchanges
        #    the two. Negative control: the transposed model.
        def near_hop_is_larger(hop) -> bool:
            return abs(hop(-1)) > 3.0 * abs(hop(1))

        assert_falsifiable(
            near_hop_is_larger,
            lambda r_x: h_ab(res, r_x),
            lambda r_x: h_ab(res, -r_x),
            what="direction of R in H_AB(R)",
        )

    def test_atomic_proj_wannier_reconstruction_and_nyquist_hermiticity(self) -> None:
        """Reference kind: analytic H(k), written in the convention fixed by the real-QE test above."""
        st = _make_generic_bct_structure()
        f_orb = np.array([st.sites[0].frac_coords] * 2 + [st.sites[1].frac_coords] * 2, dtype=np.float64)
        t_par, t_prime, t_hyb, t_perp, t_skew = -0.45, 0.08, 0.18, -0.55, 0.07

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
            # The bilayer pair is split across the cell boundary (z: 0.18 -> 0.82 - 1 = -0.18): <1, 0|H|3, R = (0, 0, -1)> = t_perp.
            h[1, 3] = t_perp * np.exp(-2.0j * math.pi * k[2])
            # A hop with no mirror partner: <0, 0|H|2, R = (1, 0, 0)> = t_skew, none at R = (-1, 0, 0).
            h[0, 2] = t_skew * np.exp(2.0j * math.pi * k[0])
            h[3, 1] = np.conj(h[1, 3])
            h[2, 0] = np.conj(h[0, 2])
            return h

        kgrid = (4, 4, 3)
        xml_txt = _build_synthetic_atomic_proj_xml(kgrid, h_cell_true, f_orb)
        kwargs = dict(
            state_indices=[2, 3, 4, 5],
            kgrid=kgrid,
            orbital_site_indices=[0, 0, 1, 1],
            orbital_labels=["Ti0_x2y2", "Ti0_z2", "Ti1_x2y2", "Ti1_z2"],
            structure=st,
            atom_indices_1based=[1, 1, 2, 2],
            energy_unit="eV",
            hopping_cutoff=1.0e-12,
        )
        res = eq.parse_qe_atomic_proj_wannier(xml_txt, **kwargs)
        wtb = res["wtb"]
        self.assertLess(res["max_band_projection_eigenvalue_error_eV"], 1.0e-12)
        self.assertLess(res["max_grid_fourier_eigenvalue_error_eV"], 1.0e-12)
        self.assertEqual(res["sublattice_gauge_chosen"], "none")
        self.assertLess(res["max_imag_hr_eV"], 1.0e-12)

        def h_r(wtb_x, r_vec, a: int, b: int) -> complex:
            if not any(tuple(int(x) for x in rv) == tuple(r_vec) for rv in wtb_x.r_vectors):
                return 0.0j
            idx = wtb_x._find_r_index(r_vec)
            return complex(wtb_x.h_r_meV[idx][a, b] / wtb_x.ndegen[idx])

        # analytic: t_perp sits at R = (0, 0, -1), t_skew at R = (1, 0, 0) and not at (-1, 0, 0)
        self.assertAlmostEqual(h_r(wtb, (0, 0, -1), 1, 3).real, t_perp, places=10)
        self.assertAlmostEqual(abs(h_r(wtb, (0, 0, 0), 1, 3)), 0.0, places=10)
        self.assertAlmostEqual(h_r(wtb, (1, 0, 0), 0, 2).real, t_skew, places=10)
        self.assertAlmostEqual(abs(h_r(wtb, (-1, 0, 0), 0, 2)), 0.0, places=10)
        self.assertAlmostEqual(h_r(wtb, (1, 0, 0), 0, 0).real, t_par, places=10)

        # Off-grid continuous k Hermiticity (including Nyquist-split R vectors on the even axes)
        k_off = np.array([0.17, 0.31, 0.29])
        hk_off = wtb.bloch_hamiltonian_meV(tuple(k_off), shift_fermi=False)
        self.assertLess(float(np.max(np.abs(hk_off - hk_off.conj().T))), 1.0e-13)
        np.testing.assert_allclose(hk_off, h_cell_true(k_off), atol=1.0e-10)

        # A file from a code whose Bloch sums carry the atomic position: "auto" has to find the
        # strip gauge from max |Im H(R)| and recover the same model; "none" leaves it complex.
        xml_pos = _build_synthetic_atomic_proj_xml(kgrid, h_cell_true, f_orb,
                                                   position_phase_sign=-1.0)
        res_pos = eq.parse_qe_atomic_proj_wannier(xml_pos, sublattice_gauge="auto", **kwargs)
        self.assertEqual(res_pos["sublattice_gauge_chosen"], "strip_plus")
        self.assertAlmostEqual(h_r(res_pos["wtb"], (0, 0, -1), 1, 3).real, t_perp, places=10)
        self.assertLess(res_pos["max_imag_hr_eV"], 1.0e-12)
        self.assertGreater(eq.parse_qe_atomic_proj_wannier(xml_pos, **kwargs)["max_imag_hr_eV"], 0.05)
        with self.assertRaises(ValueError):  # a strip gauge without orbital positions
            eq.parse_qe_atomic_proj_wannier(xml_txt, state_indices=[2, 3, 4, 5], kgrid=kgrid, sublattice_gauge="auto")

        # 2D projection. Analytic: H_2D(kx, ky) = H(kx, ky, kz = 0) = sum_Rz H(R), so the pair hop at
        # R = (0, 0, 1) has to appear at R = (0, 0, 0). Negative control: the Rz = 0 slice alone
        # ("kz_average") loses it.
        def keeps_t_perp(method: str) -> bool:
            res_2d = eq.parse_qe_atomic_proj_wannier(
                xml_txt, project_2d_kz_average=True, project_2d_method=method, **kwargs
            )
            wtb_2d = res_2d["wtb"]
            if any(int(rv[2]) != 0 for rv in wtb_2d.r_vectors):
                return False
            return within(abs(h_r(wtb_2d, (0, 0, 0), 1, 3).real - t_perp), 1.0e-10)

        assert_falsifiable(keeps_t_perp, "kz0_slice", "kz_average", what="2D projection keeps t_perp at Rz != 0")
        res_2d = eq.parse_qe_atomic_proj_wannier(xml_txt, project_2d_kz_average=True, **kwargs)  # default method
        self.assertLess(res_2d["max_grid_fourier_eigenvalue_error_eV"], 1.0e-12)
        np.testing.assert_allclose(
            res_2d["wtb"].bloch_hamiltonian_meV((0.17, 0.31, 0.0), shift_fermi=False),
            h_cell_true(np.array([0.17, 0.31, 0.0])),
            atol=1.0e-10,
        )

        # Negative control: singular projection subspace must raise SolverRefusalError
        bad_xml = _build_synthetic_atomic_proj_xml(kgrid, h_cell_true, f_orb, overlap_scale=0.0)
        with self.assertRaises(eq.SolverRefusalError):
            eq.parse_qe_atomic_proj_wannier(
                bad_xml,
                state_indices=[2, 3, 4, 5],
                kgrid=kgrid,
                energy_unit="eV",
            )

    def test_smooth_window_band_selection_for_entangled_bands(self) -> None:
        """
        Reference kind: analytic. Two target orbitals hybridize with a third band that crosses them.
        With all three bands at full weight the closest isometry to the 3 x 2 overlap block is that
        block itself, so the projected Hamiltonian is exactly the target-target block of the 3 x 3
        model. Picking the two bands of largest weight cannot give this (negative control).
        """
        kgrid = (6, 6, 1)

        def h3(k: np.ndarray) -> np.ndarray:
            cx, cy = math.cos(2.0 * math.pi * k[0]), math.cos(2.0 * math.pi * k[1])
            h = np.zeros((3, 3), dtype=np.complex128)
            h[0, 0] = 0.6 - 0.9 * (cx + cy)
            h[1, 1] = -0.2 - 0.3 * (cx + cy)
            h[2, 2] = -0.4 + 0.8 * (cx + cy)  # the crossing band
            h[0, 1] = h[1, 0] = 0.25 * (cx - cy)
            h[0, 2] = h[2, 0] = 0.5
            h[1, 2] = h[2, 1] = 0.35 * (cx + cy)
            return h

        nk = kgrid[0] * kgrid[1]
        lines = [
            "<PROJECTIONS>",
            f'  <HEADER NUMBER_OF_BANDS="3" NUMBER_OF_K-POINTS="{nk}" NUMBER_OF_SPIN_COMPONENTS="1" '
            'NUMBER_OF_ATOMIC_WFC="2" FERMI_ENERGY="0.0"/>',
            "  <EIGENSTATES>",
        ]
        for ix in range(kgrid[0]):
            for iy in range(kgrid[1]):
                k = np.array([ix / kgrid[0], iy / kgrid[1], 0.0])
                evals, evecs = np.linalg.eigh(h3(k))
                lines.append(f"    <K-POINT>{k[0]:.8f} {k[1]:.8f} 0.0</K-POINT>")
                lines.append("    <E>" + " ".join(f"{e / RYDBERG_TO_EV:.15f}" for e in evals) + "</E>")
                lines.append("    <PROJS>")
                for orb in range(2):  # A[band, orb] = <Phi_orb|psi_band> = evecs[orb, band]
                    pairs = " ".join(f"{evecs[orb, b].real:.15f} {evecs[orb, b].imag:.15f}" for b in range(3))
                    lines.append(f'      <ATOMIC_WFC index="{orb + 1}" spin="1">{pairs}</ATOMIC_WFC>')
                lines.append("    </PROJS>")
        xml_txt = "\n".join(lines + ["  </EIGENSTATES>", "</PROJECTIONS>"]) + "\n"

        def block_error(selection: str) -> float:
            res = eq.parse_qe_atomic_proj_wannier(
                xml_txt, state_indices=[1, 2], kgrid=kgrid, energy_window_eV=(-50.0, 50.0), energy_unit="eV",
                band_selection=selection, hopping_cutoff=1.0e-14, min_svd_singular_value=1.0e-6,
            )
            err = 0.0
            for ix in range(kgrid[0]):
                for iy in range(kgrid[1]):
                    k = (ix / kgrid[0], iy / kgrid[1], 0.0)
                    err = max(err, float(np.max(np.abs(res["wtb"].bloch_hamiltonian_meV(k, shift_fermi=False) - h3(np.array(k))[:2, :2]))))
            return err

        signal = 0.9  # the largest hopping of the target block
        assert_falsifiable(
            lambda selection: within(block_error(selection) / signal, 1.0e-9),
            "smooth_window",
            "top_weight",
            what="target block from the smooth window",
        )
        with self.assertRaises(ValueError):
            eq.parse_qe_atomic_proj_wannier(xml_txt, state_indices=[1, 2], kgrid=kgrid, band_selection="smooth_window",
                                            window_smearing_eV=(0.0, 0.2))

    def test_weak_projection_warning_when_a_ligand_band_replaces_a_target_band(self) -> None:
        """
        Reference kind: analytic model. Target orbital 0 splits evenly into two bands (bonding and antibonding
        with one ligand level); target orbital 1 is spread over three. Over a wide window the two bands of
        largest weight are then both of orbital 0, and orbital 1 is hardly described. The eigenvalue error of the
        selected bands stays at rounding level in this case too, so it cannot serve as the check.
        """
        kgrid = (4, 1, 1)

        def h5(kx: float) -> np.ndarray:
            c = math.cos(2.0 * math.pi * kx)
            h = np.diag([-1.0, -1.0, -1.0 + 0.05 * c, -1.6, -0.4])
            h[0, 2] = 1.4  # orbital 0 with its ligand level: bands near -2.4 and 0.4, about half the weight each
            h[1, 3] = h[1, 4] = 0.40 + 0.15 * c  # orbital 1 over three bands; the middle one near -1
            h[0, 1] = 0.03
            return np.triu(h) + np.triu(h, 1).T

        lines = [
            "<PROJECTIONS>",
            f'  <HEADER NUMBER_OF_BANDS="5" NUMBER_OF_K-POINTS="{kgrid[0]}" NUMBER_OF_SPIN_COMPONENTS="1" '
            'NUMBER_OF_ATOMIC_WFC="2" FERMI_ENERGY="0.0"/>',
            "  <EIGENSTATES>",
        ]
        eig = [np.linalg.eigh(h5(ix / kgrid[0])) for ix in range(kgrid[0])]
        for evals, evecs in eig:
            lines += ["    <E>" + " ".join(f"{e / RYDBERG_TO_EV:.15f}" for e in evals) + "</E>", "    <PROJS>"]
            for orb in range(2):
                pairs = " ".join(f"{v:.15f} 0.0" for v in evecs[orb])
                lines.append(f'      <ATOMIC_WFC index="{orb + 1}" spin="1">{pairs}</ATOMIC_WFC>')
            lines.append("    </PROJS>")
        xml_txt = "\n".join(lines + ["  </EIGENSTATES>", "</PROJECTIONS>"]) + "\n"

        def run(e_min: float) -> dict:
            return eq.parse_qe_atomic_proj_wannier(
                xml_txt, state_indices=[1, 2], kgrid=kgrid, energy_window_eV=(e_min, 4.5), energy_unit="eV"
            )

        wide, narrow = run(-3.5), run(-1.3)
        assert_falsifiable(lambda e_min: not run(e_min)["warnings"], -1.3, -3.5, what="weak-projection warning")
        for res in (wide, narrow):  # not a test of the selection: small for the wrong bands as well
            self.assertLess(res["max_band_projection_eigenvalue_error_eV"], 1.0e-12)
        self.assertEqual(narrow["weak_projection_k_indices"], [])

        # The flagged k points are those where orbital 1 has less weight in every band than orbital 0 has in
        # each of its two bands, read off the eigenvectors of the model.
        expected = []
        for ik, (_, evecs) in enumerate(eig):
            top2 = np.argsort(np.sum(evecs[:2] ** 2, axis=0))[-2:]
            if np.sum(evecs[1, top2] ** 2) < 0.01:
                expected.append(ik)
        self.assertEqual(wide["weak_projection_k_indices"], expected)
        self.assertTrue(0 < len(expected) < kgrid[0])  # the model has both kinds of k point
        self.assertIn(wide["min_svd_k_index"], expected)
        self.assertIn(f"at {len(expected)} of {kgrid[0]} k points", wide["warnings"][0])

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
