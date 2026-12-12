"""Self-consistent FLEX normal state: transforms, dressed bubble, self-energy, self-consistency."""

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise import fluctuation_dynamic as fd
from equipoise import fluctuation_flex as ff
from equipoise import fluctuation_pairing as fp
from equipoise.abinitio import rotate_four_index_coulomb_tensor


def _single(t_prime=-0.2):
    return fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=t_prime, t_perp=0.0)


def _two_orbital_site():
    blocks = {(0, 0, 0): [[0.3, 0.15], [0.15, -0.4]], (1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]], (-1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]],
              (0, 1, 0): [[-0.8, -0.2], [-0.2, -0.5]], (0, -1, 0): [[-0.8, -0.2], [-0.2, -0.5]]}
    keys = sorted(blocks)
    return eq.WannierTightBinding(num_wann=2, r_vectors=np.array(keys), ndegen=np.ones(len(keys), dtype=np.int64),
                                  h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128), orbital_site_indices=[0, 0], orbital_labels=["a", "b"])


class TestNonInteractingLimit(unittest.TestCase):
    def test_green_function_density_and_bubble_at_zero_interaction(self):
        kT = 0.2
        w = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=1.0)
        ns = fp.normal_state(w, nk=8, kT=kT, density=1.8)
        ref = fd.matsubara_bare_susceptibility(ns, n_matsubara=6, method="direct")
        errs = []
        for n in (64, 128):
            r = ff.run_flex(w, fp.hubbard_kernel(ns.orbital_site_indices, 0.0), kT=kT, density=1.8, nk=8, n_freq=n)
            self.assertEqual(float(np.max(np.abs(r.sigma))), 0.0)
            self.assertAlmostEqual(r.mu, ns.mu, delta=5e-5)
            st = r.state
            g_tau = ff._g_tau(st, r.green, r.mu)
            f = fp._fermi(ns.xi / kT)
            exact = -np.einsum("ijan,tijn,ijbn->tijab", ns.evecs, (1 - f)[None] * np.exp(-st.grid.taus[:, None, None, None] * ns.xi[None]), np.conj(ns.evecs))
            self.assertLess(float(np.max(np.abs(g_tau - exact))), 5e-4)
            self.assertTrue(np.allclose(r.orbital_occupations_per_spin, ns.orbital_occupations() / 2, atol=1e-8))
            errs.append(max(float(np.max(np.abs(r.x0[m] - ref.x0[m])) / np.max(np.abs(ref.x0[m]))) for m in range(6)))
        self.assertLess(errs[1], 1.5e-3)
        self.assertAlmostEqual(errs[0] / errs[1], 4.0, delta=0.8)  # second order in 1 / n_freq

    def test_dressed_bubble_index_structure_in_a_complex_orbital_gauge(self):
        th = 0.4
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1.0, np.exp(0.7j)])
        w = _two_orbital_site().apply_local_orbital_gauge({0: rot})
        ns = fp.normal_state(w, nk=6, kT=0.25, density=1.6)
        kern = fp.local_interaction_kernel(ns.orbital_site_indices, {0: 0.0 * eq.build_kanamori_four_index_tensor(2, 1.0, 0.2)})
        ref = fd.matsubara_bare_susceptibility(ns, kern.pairs, n_matsubara=3, method="direct")
        r = ff.run_flex(w, kern, kT=0.25, density=1.6, nk=6, n_freq=128)
        self.assertGreater(float(np.max(np.abs(np.imag(ref.x0[0])))), 1e-3)  # genuinely complex pair-space matrix
        for m in range(3):
            # discretization error only (a wrong index contraction would be of order one)
            self.assertLess(float(np.max(np.abs(r.x0[m] - ref.x0[m])) / np.max(np.abs(ref.x0[m]))), 5e-3)


class TestSelfEnergy(unittest.TestCase):
    def test_one_shot_self_energy_against_direct_matsubara_sum(self):
        kT, u, n, m_cut = 0.5, 2.0, 4, 300
        ns = fp.normal_state(_single(), nk=n, kT=kT, density=0.9)
        kern = fp.hubbard_kernel(ns.orbital_site_indices, u)
        x = fd.matsubara_bare_susceptibility(ns, n_matsubara=m_cut + 1, method="direct").x0[:, :, :, 0, 0].real
        vn = u * u * (1.5 * x / (1 - u * x) + 0.5 * x / (1 + u * x) - x)
        xi = ns.xi[:, :, 0]
        brute = np.zeros((n, n), dtype=complex)
        for m in range(-m_cut, m_cut + 1):  # Sigma(k, i w_0) = (kT / N) sum_{q, m} V(q, i W_m) G0(k - q, i w_0 - i W_m)
            g0 = 1.0 / (1j * (math.pi * kT - 2 * math.pi * kT * m) - xi)
            brute += np.fft.ifft2(np.fft.fft2(vn[abs(m)]) * np.fft.fft2(g0))
        brute *= kT / (n * n)
        n_freq = 256
        st = ff.FlexState(h_k=ns.hamiltonian_on_mesh(), nk=(n, n), grid=ff._Grid(kT=kT, n_freq=n_freq), pairs=kern.pairs, density=0.9, orbital_labels=["s"])
        g0 = ff._green(st, ns.mu, None)
        g_tau = ff._g_tau(st, g0, ns.mu)
        _chi, x0 = ff.dressed_bubble(st, g_tau)
        sig = ff.flex_self_energy(st, g_tau, x0, kern)[n_freq, :, :, 0, 0]
        self.assertLess(float(np.max(np.abs(sig - brute))) / float(np.max(np.abs(brute))), 1e-3)
        self.assertLess(float(np.max(np.imag(sig))), 0.0)


class TestSelfConsistency(unittest.TestCase):
    def test_converged_solution_passes_the_audit_and_reduces_the_stoner_factor(self):
        res = ff.run_flex(_single(), fp.hubbard_kernel([0], 2.0), kT=0.2, density=0.88, nk=8, n_freq=64)
        audit = ff.audit_flex(res)
        self.assertTrue(res.converged)
        self.assertTrue(audit["passed"], audit)
        self.assertLess(audit["self_consistency_residual"], 5e-6)
        self.assertLess(audit["density_error"], 1e-8)
        self.assertLess(res.alpha_spin, res.alpha_spin_bare)
        z = res.quasiparticle_weight_inverse()
        self.assertGreater(float(z.min()), 1.0)
        self.assertNotAlmostEqual(res.mu, res.mu_noninteracting, places=3)
        fine = ff.run_flex(_single(), fp.hubbard_kernel([0], 2.0), kT=0.2, density=0.88, nk=8, n_freq=128)
        self.assertAlmostEqual(fine.alpha_spin / res.alpha_spin, 1.0, delta=0.01)
        self.assertAlmostEqual(float(fine.quasiparticle_weight_inverse().max()) / float(z.max()), 1.0, delta=0.01)

    def test_paramagnetic_solution_where_rpa_with_the_bare_bubble_is_unstable(self):
        res = ff.run_flex(_single(), fp.hubbard_kernel([0], 4.0), kT=0.2, density=0.88, nk=8, n_freq=64)
        self.assertGreater(res.alpha_spin_bare, 1.0)
        self.assertTrue(res.converged)
        self.assertLess(res.alpha_spin, 1.0)
        self.assertTrue(ff.audit_flex(res)["passed"])
        self.assertGreater(len({h["fraction"] for h in res.history}), 2)  # the ramp was refined on the way

    def test_invariance_under_complex_orbital_rotation(self):
        th = 0.4
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1.0, np.exp(0.7j)])
        tensor = eq.build_kanamori_four_index_tensor(2, 1.5, 0.25)
        out = []
        for w, t4 in ((_two_orbital_site(), tensor), (_two_orbital_site().apply_local_orbital_gauge({0: rot}), rotate_four_index_coulomb_tensor(tensor, rot))):
            kern = fp.local_interaction_kernel([0, 0], {0: t4})
            res = ff.run_flex(w, kern, kT=0.25, density=1.6, nk=6, n_freq=48, tol=1e-8)
            self.assertTrue(res.converged)
            out.append((res.alpha_spin, res.mu, np.sort(res.quasiparticle_weight_inverse().reshape(-1)), np.sort(np.linalg.eigvalsh(res.sigma[48] @ np.conj(np.swapaxes(res.sigma[48], -1, -2))).reshape(-1))))
            audit = ff.audit_flex(res)
            self.assertTrue(audit["passed"], audit)  # several orbitals per site
            self.assertLess(audit["matsubara_symmetry_error"], audit["matsubara_symmetry_error_at_cutoff"] + 1e-15)
        self.assertAlmostEqual(out[0][0], out[1][0], places=7)
        self.assertAlmostEqual(out[0][1], out[1][1], places=7)
        self.assertLess(float(np.max(np.abs(out[0][2] - out[1][2]))), 1e-6)
        self.assertLess(float(np.max(np.abs(out[0][3] - out[1][3]))), 1e-6)

    def test_size_guard(self):
        with self.assertRaises(fp.FluctuationPairingRefusal) as ctx:
            ff.run_flex(_single(), fp.hubbard_kernel([0], 1.0), kT=0.1, density=0.9, nk=64, n_freq=4096)
        self.assertEqual(ctx.exception.structured["reason"], "flex_too_large")


if __name__ == "__main__":
    unittest.main()
