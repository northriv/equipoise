# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Regression tests for WP53 (V31-1 to V31-3): spinful BdG state selection, weak spin-flops, soft-mode classical GS.

Every expected value is a closed formula, a definition or an independent calculation written in this file.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from equipoise import spin_orbit_pairing as sop
from equipoise import vdw_magnetism as vdw
from equipoise.abinitio import WannierTightBinding
from equipoise.units import MUB_MEV_PER_T

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SY = np.array([[0.0, -1j], [1j, 0.0]])
SZ = np.diag([1.0, -1.0]).astype(complex)


def _stb(hop: dict[tuple[int, int], np.ndarray]) -> sop.SpinorTightBinding:
    n = len(hop[0, 0])
    wtb = WannierTightBinding(
        num_wann=n,
        r_vectors=np.array([(*r, 0) for r in hop]),
        ndegen=np.ones(len(hop), dtype=int),
        h_r_meV=np.array(list(hop.values()), dtype=complex),
        orbital_site_indices=[i // 2 for i in range(n)],
        orbital_labels=[f"o{i}" for i in range(n)],
        spinor=True,
    )
    return sop.SpinorTightBinding(
        wtb=wtb,
        num_spatial_orbitals=n // 2,
        spatial_site_indices=tuple(range(n // 2)),
        spatial_orbital_labels=tuple(f"p{i}" for i in range(n // 2)),
    )


def _square(h0: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> sop.SpinorTightBinding:
    return _stb({(0, 0): h0, (1, 0): t1, (-1, 0): t1.conj().T, (0, 1): t2, (0, -1): t2.conj().T})


def _omega(res: sop.SpinfulBdGResult, gaps: np.ndarray, u: float) -> float:
    """Free energy per cell of the given orbital gaps in the normal state `h_k` of `res` (own BdG matrix)."""
    m, h = 2 * len(gaps), res.h_k
    hole = -np.swapaxes(np.roll(h[::-1, ::-1], (1, 1), (0, 1)), -1, -2)  # odd or even mesh with k = 0 on it
    bdg = np.zeros((*h.shape[:2], 2 * m, 2 * m), dtype=complex)
    bdg[..., :m, :m], bdg[..., m:, m:] = h, hole
    bdg[..., :m, m:] = np.kron(np.diag(gaps), 1j * SY)
    bdg[..., m:, :m] = np.kron(np.diag(gaps), 1j * SY).conj().T
    e = np.linalg.eigvalsh(bdg)
    pair = float(np.sum(np.abs(gaps) ** 2)) / u
    return float(-0.5 * res.kT * np.logaddexp(0.0, -e / res.kT).sum(-1).mean()) + pair


class TestWP53BdGState(unittest.TestCase):
    def test_layers_with_opposite_rashba_coupling_get_opposite_gaps(self) -> None:
        a, t, al, u_attr = np.diag([1.0, -1.0]), 100.0, 60.0, 217.5
        t1 = -t * np.eye(4) + 0.5j * al * np.kron(a, SY)
        t2 = -t * np.eye(4) - 0.5j * al * np.kron(a, SX)
        stb = _square(30.0 * np.kron(SX, np.eye(2)) - 43.9 * np.kron(np.eye(2), SZ), t1, t2)
        res = sop.run_spinful_nambu_bdg(stb, pairing_u_attr_meV=u_attr, nk=16, kT=6.0, mu=-60.0, max_iter=400)
        g = np.array([res.delta_k[0, 0][0, 1], res.delta_k[0, 0][2, 3]])
        # definition: inversion exchanges the layers, so the sign-changing state has gaps (D, -D)
        # ref: Yoshida, Sigrist, Yanase, Phys. Rev. B 86, 134514 (2012)
        self.assertLess(abs(g[0] + g[1]), 1.0e-5 * abs(g[0]))
        self.assertGreater(abs(g[0]), 5.0)
        # definition: condensation energy matches own BdG grand potential relative to the normal state
        e = [_omega(res, x * g, u_attr) - _omega(res, 0.0 * g, u_attr) for x in (0.9, 1.0, 1.1)]
        self.assertAlmostEqual(res.condensation_energy_meV, e[1], places=8)
        self.assertLess(e[1], min(0.0, e[0], e[2]))

    def test_opposite_ising_bilayer_and_decoupled_metastable_orbital_select_lowest_free_energy(self) -> None:
        # (a) 2H bilayer with opposite Ising SOC in an in-plane field prefers sign-changing gaps (D, -D)
        # ref: Yoshida, Sigrist, Yanase, Phys. Rev. B 86, 134514 (2012)
        t, beta, t_perp, u_is, h_is = 100.0, 40.0, 15.0, 200.0, 25.0
        a = np.diag([1.0, -1.0])
        tx = -t * np.eye(4) + 0.5j * beta * np.kron(a, SZ)
        ty = -t * np.eye(4) + 0.0j
        stb_is = _square(t_perp * np.kron(SX, np.eye(2)) - h_is * np.kron(np.eye(2), SX), tx, ty)
        res_is = sop.run_spinful_nambu_bdg(stb_is, pairing_u_attr_meV=u_is, nk=16, kT=3.0, mu=-60.0, max_iter=400)
        g_is = np.array([res_is.delta_k[0, 0][0, 1], res_is.delta_k[0, 0][2, 3]])
        self.assertLess(abs(g_is[0] + g_is[1]), 1.0e-5 * abs(g_is[0]))
        self.assertGreater(abs(g_is[0]), 5.0)
        e_opp = _omega(res_is, g_is, u_is) - _omega(res_is, np.zeros(2), u_is)
        e_eq = _omega(res_is, np.array([abs(g_is[0]), abs(g_is[0])]), u_is) - _omega(res_is, np.zeros(2), u_is)
        self.assertAlmostEqual(res_is.condensation_energy_meV, e_opp, places=8)
        self.assertLess(e_opp, e_eq)

        # (b) Decoupled 2-orbital model: orbital A (Ising SOC, superconducting) + orbital B (no SOC, metastable at h=22)
        # Orbital-selective state (Delta_A, 0) has lower free energy than (Delta_A, Delta_B_meta)
        u_dec, h_dec, kt_dec, mu_dec = 200.0, 22.0, 3.0, -60.0
        t1_d = -100.0 * np.eye(4, dtype=complex) + 0.5j * 60.0 * np.kron(np.diag([1.0, 0.0]), SZ)
        t2_d = -100.0 * np.eye(4, dtype=complex)
        stb_dec = _square(-h_dec * np.kron(np.eye(2), SX), t1_d, t2_d)
        res_dec = sop.run_spinful_nambu_bdg(stb_dec, pairing_u_attr_meV=u_dec, nk=16, kT=kt_dec, mu=mu_dec, max_iter=400)
        g_dec = np.array([res_dec.delta_k[0, 0][0, 1], res_dec.delta_k[0, 0][2, 3]])
        # definition: orbital A stays superconducting while orbital B collapses to the normal state
        self.assertGreater(abs(g_dec[0]), 5.0)
        self.assertLess(abs(g_dec[1]), 1.0e-5)  # stopped at relative tol * max(1, |g_dec[0]|)
        self.assertTrue(res_dec.converged)
        e_dec = _omega(res_dec, g_dec, u_dec) - _omega(res_dec, np.zeros(2), u_dec)
        self.assertAlmostEqual(res_dec.condensation_energy_meV, e_dec, places=8)
        self.assertLess(e_dec, 0.0)

    def test_normal_state_beyond_the_first_order_critical_field(self) -> None:
        t1 = -100.0 * np.eye(2, dtype=complex)
        u_attr = 200.0
        for h, normal in ((18.0, False), (22.0, True)):
            stb = _square(-h * SZ, t1, t1)
            res = sop.run_spinful_nambu_bdg(stb, pairing_u_attr_meV=u_attr, nk=32, kT=3.0, mu=-60.0, max_iter=400)
            grid = np.linspace(0.0, 45.0, 46)
            best = grid[int(np.argmin([_omega(res, np.array([d]), u_attr) for d in grid]))]
            # analytic: global minimum of the single-orbital grand potential Omega(Delta)
            self.assertEqual(best == 0.0, normal)
            self.assertLessEqual(abs(res.max_gap_meV - best), 0.75)  # half a grid step and the curvature
            if normal:
                self.assertEqual(res.max_gap_meV, 0.0)
                self.assertEqual(res.condensation_energy_meV, 0.0)
                self.assertTrue(res.converged)

        # Unconverged run below T_c with max_iter=1 must report converged=False even if e_cond > 0
        stb_sc = _square(0.0 * SZ, t1, t1)
        res_unc = sop.run_spinful_nambu_bdg(stb_sc, pairing_u_attr_meV=u_attr, nk=16, kT=3.0, mu=-60.0, max_iter=1)
        self.assertFalse(res_unc.converged)


class TestWP53SpinFlop(unittest.TestCase):
    def _scan(
        self,
        k: float,
        fields: list[float],
        tilt: float = 0.0,
        *,
        axis: tuple[float, float, float] | None = None,
        n_layers: int = 1,
        j1: float = 2.0,
        j_perp: float = 0.0,
        sia_d: float | None = None,
    ) -> list[float]:
        s = 1.0
        d_val = -k / (1.0 - 0.5 / s) if sia_d is None else sia_d
        layer = vdw.VdWLayerSpec(lattice="square", spin_s=s, j1_iso_meV=j1, sia_D_meV=d_val)
        f_axis = (math.sin(tilt), 0.0, math.cos(tilt)) if axis is None else axis
        return vdw.scan_vdw_metamagnetic_field(
            layer,
            n_layers=n_layers,
            interlayer_spec=vdw.VdWInterlayerSpec(j_perp_iso_meV=j_perp),
            fields_T=fields,
            field_axis=f_axis,
        )["transition_fields_T"]

    def test_spin_flop_with_a_small_jump_of_the_magnetization(self) -> None:
        k = 0.002
        # analytic: g mu_B B = 2 S sqrt(K (z J - K)); M jumps by 1.6 % of the saturation only
        b_sf = math.sqrt(k * (8.0 - k)) / MUB_MEV_PER_T
        got = self._scan(k, [1.5, 3.0])
        self.assertEqual(len(got), 1)
        self.assertLessEqual(abs(got[0] - b_sf), 1.5 / 64.0)

    def test_no_transition_without_a_jump(self) -> None:
        # analytic: tilted field >> K/(zJ) rotates continuously; isotropic, easy-plane, perp-field and FM have no jump
        self.assertEqual(self._scan(0.016, [4.0, 9.0], tilt=0.03), [])
        self.assertEqual(self._scan(0.0, [0.0, 1.0, 2.0]), [])
        self.assertEqual(self._scan(0.0, [0.0, 1.0, 2.0], n_layers=2, j_perp=0.5), [])
        self.assertEqual(self._scan(0.0, [0.0, 1.0, 2.0], sia_d=0.4), [])
        self.assertEqual(self._scan(0.02, [0.0, 1.0, 2.0], axis=(1.0, 0.0, 0.0)), [])
        self.assertEqual(self._scan(0.02, [0.0, 1.0, 2.0], j1=-1.0), [])


class TestWP53ClassicalGroundState(unittest.TestCase):
    def test_canted_antiferromagnet_in_a_weak_field(self) -> None:
        for lattice, z, s, j, b in (("square", 4, 1.0, 1.0, 1.0), ("honeycomb", 3, 2.5, 1.5, 2.0)):
            axis = np.array([0.48, -0.6, 0.64])
            layer, inter = (
                vdw.VdWLayerSpec(lattice=lattice, spin_s=s, j1_iso_meV=j),
                vdw.VdWInterlayerSpec(j_perp_iso_meV=0.0),
            )
            mod = vdw.build_vdw_multilayer_lswt(
                layer, n_layers=1, interlayer_spec=inter, periodic_c=False, field_T=b * axis
            )
            gs = mod.find_classical_ground_state(n_restarts=4)
            # analytic: the component along the field is g mu_B B / (2 z J S) on both sublattices
            np.testing.assert_allclose(gs["spin_dirs"] @ axis, MUB_MEV_PER_T * b / (z * j * s), rtol=1.0e-9)
            self.assertLess(gs["max_torque_norm_meV"], 1.0e-11)
            scan = vdw.scan_vdw_metamagnetic_field(
                layer, n_layers=1, interlayer_spec=inter, fields_T=[b], field_axis=axis
            )
            # analytic: Goldstone mode of the rotation about the field
            self.assertLess(abs(scan["magnon_gap_gamma_meV"][0]), 1.0e-4 * 2.0 * MUB_MEV_PER_T * b)

    def test_torque_vanishes_near_a_spin_flop_in_a_tilted_field(self) -> None:
        s, zj, k, b = 2.5, 4.5, 0.01, 9.0
        axis = np.array([math.sin(0.02), 0.0, math.cos(0.02)])
        layer = vdw.VdWLayerSpec(
            lattice="honeycomb", spin_s=s, j1_iso_meV=zj / 3.0, sia_D_meV=-k / (1.0 - 0.5 / s)
        )
        inter = vdw.VdWInterlayerSpec(j_perp_iso_meV=0.0)
        mod = vdw.build_vdw_multilayer_lswt(
            layer, n_layers=1, interlayer_spec=inter, periodic_c=False, field_T=b * axis
        )
        n = mod.find_classical_ground_state(n_restarts=4)["spin_dirs"]
        # definition: molecular field of E = z J S^2 n1.n2 - K S^2 (n1z^2 + n2z^2) - 2 mu_B S B.(n1 + n2)
        field = 2.0 * MUB_MEV_PER_T * b * axis - zj * s * n[::-1] + 2.0 * k * s * n[:, 2:] * np.array([0.0, 0.0, 1.0])
        self.assertLess(float(np.max(np.abs(np.cross(s * n, field)))), 1.0e-10)
        self.assertGreater(abs(float(n[0, 2] - n[1, 2])), 1.0)  # not yet flopped


if __name__ == "__main__":
    unittest.main()
