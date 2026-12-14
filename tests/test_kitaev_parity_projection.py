"""
Free-Majorana ground states of the Kitaev honeycomb model on finite tori must apply the fermion-parity
projection in every gauge sector and search all flux sectors. Without either, the energy is wrong:

  - 2 x 2 isotropic torus: the unprojected flux-free minimum is 0.0143 |K| per spin ABOVE exact ED;
  - 3 x 3 torus, jx = jy = 0.5, jz = 2: the ground state carries flux (mean W_p = 1/9), and the
    unprojected all-sector minimum falls BELOW the exact ground state (a variational violation).

Every reference below is an exact diagonalization in spin space, a separate implementation from the
Majorana code. Each test also checks that the old (unprojected or flux-free-only) recipe misses the
reference, so the comparison can fail.
"""

from __future__ import annotations

import unittest

import numpy as np

from equipoise.camps import KitaevMagneticHoneycomb
from equipoise.jkgamma import JKGammaJ3Honeycomb
from equipoise.kitaev import KitaevHoneycombModel
from equipoise.lab import SpinModelSpec, run_experiment


def _unprojected_min(kh: KitaevHoneycombModel, *, all_sectors: bool) -> float:
    """The recipe the projection replaces: minimum BCS energy, no parity constraint."""
    if not all_sectors:
        return min(
            -float(np.sum(kh.majorana_spectrum(kh.uniform_flux_bonds(twist=(wx, wy)))[kh.P // 2 :]))
            for wx in (1, -1)
            for wy in (1, -1)
        )
    cot = kh.co_tree_bond_indices()
    best = np.inf
    for mask in range(1 << len(cot)):
        u = np.ones(len(kh.bonds))
        for k, b_idx in enumerate(cot):
            if (mask >> k) & 1:
                u[int(b_idx)] = -1.0
        best = min(best, -float(np.sum(kh.majorana_spectrum(u)[kh.P // 2 :])))
    return float(best)


class TestKitaevParityProjection(unittest.TestCase):
    def test_pfaffian_sign_matches_det_m_and_congruence_rule(self) -> None:
        rng = np.random.default_rng(3)
        for n in (1, 2, 3, 5, 8):
            m_blk = rng.normal(size=(n, n))
            k_mat = np.zeros((2 * n, 2 * n))
            k_mat[0::2, 1::2] = m_blk
            k_mat[1::2, 0::2] = -m_blk.T
            self.assertEqual(KitaevHoneycombModel._pfaffian_sign(k_mat), float(np.sign(np.linalg.det(m_blk))))
        # Non-bipartite skew matrices: Pf(B A B^T) = det(B) Pf(A) fixes the sign relation independently.
        for _ in range(20):
            a_mat = rng.normal(size=(6, 6))
            a_mat = a_mat - a_mat.T
            b_mat = rng.normal(size=(6, 6))
            lhs = KitaevHoneycombModel._pfaffian_sign(b_mat @ a_mat @ b_mat.T)
            rhs = float(np.sign(np.linalg.det(b_mat))) * KitaevHoneycombModel._pfaffian_sign(a_mat)
            self.assertEqual(lhs, rhs)
        self.assertEqual(KitaevHoneycombModel._pfaffian_sign(np.zeros((4, 4))), 0.0)

    def test_2x2_isotropic_torus_matches_ed_and_unprojected_does_not(self) -> None:
        jg = JKGammaJ3Honeycomb(2, 2, J=0.0, K=1.0, Gamma=0.0, J3=0.0, bc_x="periodic", bc_y="periodic")
        e_ed = float(jg.exact_lanczos_ed(compute_gap=False, compute_magic=False, max_iter=250, tol=1e-12)["energy"])
        self.assertAlmostEqual(jg.zero_field_majorana_ground_energy(), e_ed, places=9)
        kmh = KitaevMagneticHoneycomb(2, 2, jx=-0.25, jy=-0.25, jz=-0.25, h_field=(0.0, 0.0, 0.0), bc_x="periodic", bc_y="periodic")
        self.assertAlmostEqual(kmh.zero_field_majorana_ground_energy(), e_ed, places=9)
        e_old = _unprojected_min(KitaevHoneycombModel(2, 2, jx=-0.25, jy=-0.25, jz=-0.25), all_sectors=False)
        self.assertGreater((e_old - e_ed) / 8.0, 1.0e-2)

    def test_lab_free_majorana_equals_ed_on_tori_with_and_without_kappa(self) -> None:
        for kwargs in (
            dict(l1=2, l2=3, Kx=-1.0, Ky=-1.6, Kz=-2.6),
            dict(l1=3, l2=2, Kx=-2.0, Ky=-3.0, Kz=-5.0, kappa=-0.2),
            dict(l1=2, l2=2, K=-4.0, kappa=0.1),
        ):
            sp = SpinModelSpec(family="kitaev_honeycomb", boundary="torus", **kwargs)
            fm = run_experiment(sp, solver="free_majorana")["observables"]
            ed = run_experiment(sp, solver="ed")["observables"]
            self.assertTrue(fm["parity_projected"], msg=str(kwargs))
            self.assertEqual(fm["sectors_searched"], "all_flux_and_homology")
            self.assertAlmostEqual(float(fm["energy"]), float(ed["energy"]), delta=1.0e-8, msg=str(kwargs))
            self.assertAlmostEqual(float(fm["mean_flux"]), float(ed["mean_flux"]), delta=1.0e-6, msg=str(kwargs))

    def test_3x3_torus_ground_state_carries_flux(self) -> None:
        # ref: independent spin-space Lanczos ED, P = 18 (KitaevMagneticHoneycomb(3, 3, jx=0.5, jy=0.5, jz=2.0)
        #      .exact_ground_state_ed(max_iter=200, tol=1e-11) for kappa = 0; run_experiment(..., solver="ed") with
        #      Kx = Ky = -2, Kz = -8, kappa = 0.05). Lanczos convergence limits agreement to ~3e-8 per spin.
        refs = {0.0: (-1.0338482623, 1.0 / 9.0), 0.05: (-1.0358529887, 5.0 / 9.0)}
        for kap, (e_ref, flux_ref) in refs.items():
            kh = KitaevHoneycombModel(3, 3, jx=0.5, jy=0.5, jz=2.0, kappa=kap)
            res = kh.physical_ground_state_energy()
            self.assertEqual(res["sectors_searched"], "all_flux_and_homology")
            self.assertAlmostEqual(res["energy_per_spin"], e_ref, delta=1.0e-7)
            self.assertAlmostEqual(res["mean_flux"], flux_ref, places=12)
            # Negative controls: the flux-free-only answer is too high, the unprojected one too low.
            ff = kh.physical_ground_state_energy(all_flux_sectors=False)
            self.assertGreater(ff["energy_per_spin"] - e_ref, 1.0e-3)
            self.assertLess(_unprojected_min(kh, all_sectors=True) / 18.0 - e_ref, -1.0e-3)

    def test_open_boundaries_need_no_projection_and_kappa_is_refused_there(self) -> None:
        sp = SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=3, boundary="cylinder", Kx=-1.0, Ky=-1.6, Kz=-2.6)
        fm = run_experiment(sp, solver="free_majorana")["observables"]
        ed = run_experiment(sp, solver="ed")["observables"]
        self.assertFalse(fm["parity_projected"])
        self.assertAlmostEqual(float(fm["energy"]), float(ed["energy"]), delta=1.0e-8)
        sp_k = SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=3, boundary="cylinder", K=-4.0, kappa=0.1)
        with self.assertRaises(ValueError):
            run_experiment(sp_k, solver="free_majorana")


if __name__ == "__main__":
    unittest.main()
