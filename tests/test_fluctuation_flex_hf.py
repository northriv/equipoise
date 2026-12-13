"""Static (Hartree-Fock) self-energy around the FLEX normal state."""

import unittest

import numpy as np

import equipoise as eq
from equipoise import fluctuation_flex as ff
from equipoise import fluctuation_flex_gap as fg
from equipoise import fluctuation_flex_hf as fh
from equipoise import fluctuation_pairing as fp


def _wtb(blocks, sites, labels):
    keys = sorted(blocks)
    return eq.WannierTightBinding(
        num_wann=len(labels), r_vectors=np.array(keys, dtype=np.int64), ndegen=np.ones(len(keys), dtype=np.int64),
        h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128), orbital_site_indices=list(sites), orbital_labels=list(labels),
    )


def _two_orbital_site(field=None):
    """Two orbitals on one site with an on-site hybridization, so the local density matrix has an off-diagonal part."""
    on = np.array([[0.2, 0.15], [0.15, -0.3]])
    if field is not None:
        on = on + field
    hop_x = np.array([[-1.0, 0.1], [0.1, -0.6]])
    hop_y = np.array([[-0.8, -0.1], [-0.1, -0.5]])
    return _wtb({(0, 0, 0): on, (1, 0, 0): hop_x, (-1, 0, 0): hop_x.T, (0, 1, 0): hop_y, (0, -1, 0): hop_y.T}, [0, 0], ["a", "b"])


def _bilayer(pot):
    eye = np.eye(2)
    blocks = {(0, 0, 0): np.array([[pot, -0.5], [-0.5, -pot]])}
    for r in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        blocks[r] = -1.0 * eye
    return _wtb(blocks, [0, 1], ["top", "bottom"])


class TestStaticSelfEnergy(unittest.TestCase):
    def test_kanamori_orbital_diagonal_formula(self):
        u, j = 1.3, 0.2
        u_p = u - 2.0 * j
        kern = fp.kanamori_kernel([0, 0], u, j)
        dmat = np.diag([0.31, 0.44]).astype(complex)
        sig = fh.static_self_energy(kern, dmat)
        self.assertAlmostEqual(sig[0, 0].real, u * 0.31 + (2.0 * u_p - j) * 0.44, places=12)
        self.assertAlmostEqual(sig[1, 1].real, u * 0.44 + (2.0 * u_p - j) * 0.31, places=12)
        self.assertLess(abs(sig[0, 1]), 1e-14)
        hub = fh.static_self_energy(fp.hubbard_kernel([0, 1], [1.5, 0.7]), dmat)
        self.assertLess(float(np.max(np.abs(hub - np.diag([1.5 * 0.31, 0.7 * 0.44])))), 1e-14)

    def test_density_matrix_diagonal_is_the_occupation(self):
        kern = fp.kanamori_kernel([0, 0], 1.0, 0.15)
        res = ff.run_flex(_two_orbital_site(), kern, kT=0.25, density=1.6, nk=6, n_freq=32, use_cpp=False)
        dm = fh.density_matrix(res)
        self.assertLess(float(np.max(np.abs(np.diagonal(dm).real - res.orbital_occupations_per_spin))), 1e-12)
        self.assertLess(float(np.max(np.abs(dm - np.conj(dm.T)))), 1e-14)
        self.assertGreater(abs(dm[0, 1]), 1e-3)


class TestHartreeFockState(unittest.TestCase):
    KW = dict(kT=0.25, density=1.6, nk=8, n_freq=48)

    def test_uniform_charge_response_is_the_rpa_susceptibility(self):
        """d n / d h of the Hartree-Fock state at fixed density against `chi_c = (1 + chi0 U^c)^{-1} chi0` at `q = 0`."""
        kern = fp.kanamori_kernel([0, 0], 0.9, 0.2)
        pb = kern.pairs
        first, second = np.asarray(pb.first), np.asarray(pb.second)
        base = fh.run_flex_hartree_fock(_two_orbital_site(), kern, mode="full", dynamic=False, hf_tol=1e-12, hf_max_iter=400, **self.KW, use_cpp=False)
        self.assertTrue(base.converged)
        x0 = base.flex.x0[0][0, 0]
        chi_c = np.linalg.solve(np.eye(pb.size) + x0 @ kern.u_charge, x0)
        one = np.array([1.0 if first[p] == second[p] else 0.0 for p in range(pb.size)])
        step = 1.0e-4
        for field in (np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.3, 0.2], [0.2, -0.7]])):
            dms = [fh.run_flex_hartree_fock(_two_orbital_site(sign * step * field), kern, mode="full", dynamic=False, hf_tol=1e-12, hf_max_iter=400, **self.KW, use_cpp=False).density_matrix for sign in (1.0, -1.0)]
            dn = ((dms[0] - dms[1]) / (2.0 * step))[second, first]
            h = field[second, first].astype(complex)
            lam = -(one @ chi_c @ h) / (one @ chi_c @ one)  # shift of the chemical potential that keeps the density fixed
            expect = -chi_c @ (h + lam * one)
            self.assertLess(float(np.max(np.abs(dn - expect))), 2e-6 + 1e-4 * float(np.max(np.abs(expect))))
            self.assertGreater(float(np.max(np.abs(expect))), 1e-2)

    def test_relative_mode_vanishes_without_dynamics_and_full_mode_reduces_layer_polarization(self):
        kern = fp.hubbard_kernel([0, 1], 2.0)
        kw = dict(kT=0.2, density=1.7, nk=8, n_freq=32)
        rel = fh.run_flex_hartree_fock(_bilayer(0.4), kern, mode="relative", dynamic=False, **kw, use_cpp=False)
        self.assertTrue(rel.converged)
        self.assertEqual(rel.iterations, 1)
        self.assertLess(float(np.max(np.abs(rel.sigma_static))), 1e-14)
        full = fh.run_flex_hartree_fock(_bilayer(0.4), kern, mode="full", dynamic=False, hf_tol=1e-10, hf_max_iter=200, **kw, use_cpp=False)
        self.assertTrue(full.converged)
        free = np.diagonal(rel.density_matrix).real
        hf = np.diagonal(full.density_matrix).real
        self.assertGreater(free[1] - free[0], 0.02)
        self.assertLess(hf[1] - hf[0], 0.8 * (free[1] - free[0]))
        self.assertGreater(hf[1] - hf[0], 0.0)
        # the static self-energy is U n of the converged occupations
        self.assertLess(float(np.max(np.abs(np.diagonal(full.sigma_static).real - 2.0 * hf))), 1e-8)

    def test_with_dynamics_converges_and_is_self_consistent(self):
        kern = fp.hubbard_kernel([0, 1], 1.6)
        kw = dict(kT=0.2, density=1.7, nk=8, n_freq=32, tol=1e-8)
        out = fh.run_flex_hartree_fock(_bilayer(0.4), kern, mode="relative", hf_tol=1e-7, **kw, use_cpp=False)
        self.assertTrue(out.converged)
        self.assertTrue(ff.audit_flex(out.flex)["passed"])
        again = fh.static_self_energy(kern, out.density_matrix - out.reference_density_matrix)
        self.assertLess(float(np.max(np.abs(again - out.sigma_static))), 1e-6)
        plain = ff.run_flex(_bilayer(0.4), kern, **kw, use_cpp=False)
        d_plain = plain.orbital_occupations_per_spin
        d_hf = np.diagonal(out.density_matrix).real
        free = np.diagonal(fh.density_matrix(fg.noninteracting_reference(_bilayer(0.4), kern, kT=0.2, density=1.7, nk=8, n_freq=32))).real
        # the dynamical self-energy moves charge; the static part of that change opposes it
        self.assertGreater(abs(d_plain[1] - d_plain[0] - (free[1] - free[0])), 1e-4)
        self.assertLess(abs(d_hf[1] - d_hf[0] - (free[1] - free[0])), abs(d_plain[1] - d_plain[0] - (free[1] - free[0])))
        self.assertLess(float(np.max(np.abs(out.occupation_change_per_spin() - (d_hf - free)))), 1e-12)

    def test_cpp_backend_matches_python_static_and_joint_dynamic_hf(self):
        if ff._get_flex_cpp() is None:
            self.skipTest("equipoise_cpp extension is not built")
        kern = fp.with_intersite_terms(
            fp.kanamori_kernel([0, 0], 1.1, 0.18),
            density_bonds=[(0, 0, (1, 0), 0.10), (1, 1, (0, 1), 0.06)],
        )
        wtb = _two_orbital_site()
        kw = dict(kT=0.25, density=1.6, nk=6, n_freq=28)

        # 1. Pure static HF (`dynamic=False`, linear mixing and DIIS)
        st_py = fh.run_flex_hartree_fock(wtb, kern, mode="full", dynamic=False, hf_tol=1e-11, hf_max_iter=200, use_cpp=False, **kw)
        st_cpp = fh.run_flex_hartree_fock(wtb, kern, mode="full", dynamic=False, hf_tol=1e-11, hf_max_iter=200, use_cpp=True, **kw)
        st_diis = fh.run_flex_hartree_fock(wtb, kern, mode="full", dynamic=False, hf_tol=1e-11, hf_max_iter=80, diis_history=5, use_cpp=True, **kw)
        self.assertEqual(st_cpp.backend_used, "cpp20_kamestm")
        self.assertEqual(st_cpp.iterations, st_py.iterations)
        self.assertLess(st_diis.iterations, st_cpp.iterations)
        self.assertTrue(np.allclose(st_cpp.sigma_static, st_py.sigma_static, atol=1e-10))
        self.assertTrue(np.allclose(st_diis.sigma_static, st_py.sigma_static, atol=1e-9))
        self.assertTrue(np.allclose(st_cpp.density_matrix, st_py.density_matrix, atol=1e-10))
        self.assertTrue(np.allclose(st_cpp.flex.x0, st_py.flex.x0, atol=1e-10))

        # 2. Joint dynamical FLEX + static HF (`dynamic=True`, off-diagonal + intersite)
        dyn_py = fh.run_flex_hartree_fock(wtb, kern, mode="relative", dynamic=True, hf_tol=1e-9, tol=1e-9, use_cpp=False, **kw)
        dyn_cpp = fh.run_flex_hartree_fock(wtb, kern, mode="relative", dynamic=True, hf_tol=1e-9, tol=1e-9, diis_history=5, use_cpp=True, **kw)
        self.assertTrue(dyn_py.converged and dyn_cpp.converged)
        self.assertTrue(ff.audit_flex(dyn_cpp.flex)["passed"])
        self.assertTrue(np.allclose(dyn_cpp.sigma_static, dyn_py.sigma_static, atol=5e-8))
        self.assertTrue(np.allclose(dyn_cpp.density_matrix, dyn_py.density_matrix, atol=5e-8))
        self.assertTrue(np.allclose(dyn_cpp.flex.sigma, dyn_py.flex.sigma, atol=5e-8))
        self.assertAlmostEqual(dyn_cpp.flex.mu, dyn_py.flex.mu, places=7)
        self.assertAlmostEqual(dyn_cpp.flex.mu_noninteracting, dyn_py.flex.mu_noninteracting, places=7)
        self.assertAlmostEqual(dyn_cpp.flex.alpha_spin_bare, dyn_py.flex.alpha_spin_bare, places=7)


if __name__ == "__main__":
    unittest.main()
