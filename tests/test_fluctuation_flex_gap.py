"""Gap equation with the dressed Green's function: exact limits, index structure, symmetry labels."""

import math
import unittest

import numpy as np

import equipoise as eq
from equipoise import fluctuation_dynamic as fd
from equipoise import fluctuation_flex as ff
from equipoise import fluctuation_flex_gap as fg
from equipoise import fluctuation_pairing as fp
from equipoise.abinitio import rotate_four_index_coulomb_tensor


def _stack(n_layers, t_perp):
    return fp.layered_stack_wannier(n_layers=n_layers, t=1.0, t_prime=-0.2, t_perp=t_perp)


def _two_orbital_site():
    blocks = {(0, 0, 0): [[0.3, 0.15], [0.15, -0.4]], (1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]], (-1, 0, 0): [[-1.0, 0.25], [0.25, -0.35]],
              (0, 1, 0): [[-0.8, -0.2], [-0.2, -0.5]], (0, -1, 0): [[-0.8, -0.2], [-0.2, -0.5]]}
    keys = sorted(blocks)
    return eq.WannierTightBinding(num_wann=2, r_vectors=np.array(keys), ndegen=np.ones(len(keys), dtype=np.int64),
                                  h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128), orbital_site_indices=[0, 0], orbital_labels=["a", "b"])


class TestBareVertexLimit(unittest.TestCase):
    def test_attractive_hubbard_model_reproduces_the_pair_susceptibility(self):
        """`M = U < 0`, bare `G`: `lambda` = largest eigenvalue of `-U Pi`, `Pi` the exact pair bubble from the bands."""
        kT = 0.3
        for w, dens in ((_stack(1, 0.0), 0.9), (_stack(2, 0.8), 1.7)):
            ns = fp.normal_state(w, nk=8, kT=kT, density=dens)
            n1, n2 = ns.nk
            i1, i2 = (-np.arange(n1)) % n1, (-np.arange(n2)) % n2
            v, e = ns.evecs, ns.xi
            vm, em = v[i1][:, i2], e[i1][:, i2]
            x, y = e[..., :, None], em[..., None, :]
            lind = (1.0 - fp._fermi(x / kT) - fp._fermi(y / kT)) / (x + y)  # kT sum_w 1 / ((i w - x)(-i w - y))
            pi = np.einsum("ijan,ijcn,ijam,ijcm,ijnm->ac", v, np.conj(v), vm, np.conj(vm), lind) / (n1 * n2)
            exact = np.sort(np.linalg.eigvals(pi).real)[::-1]
            kern = fp.hubbard_kernel(ns.orbital_site_indices, -1.0)
            errs = []
            for n in (32, 64):
                ref = fg.noninteracting_reference(w, kern, kT=kT, density=dens, nk=8, n_freq=n)
                sol = fg.solve_flex_gap(ref, vertex="bare", n_eig=1, max_iter=20, use_cpp=False)
                self.assertTrue(sol.converged)
                errs.append(abs(sol.eigenvalues[0] - exact[0]))
            self.assertLess(errs[1], 1e-6)
            self.assertLess(errs[1], 0.4 * errs[0])  # frequency cutoff error decreases

    def test_refused_when_the_paramagnetic_state_is_unstable(self):
        ref = fg.noninteracting_reference(_stack(1, 0.0), fp.hubbard_kernel([0], 4.0), kT=0.2, density=0.88, nk=8, n_freq=32)
        self.assertGreater(ref.alpha_spin, 1.0)
        with self.assertRaises(fp.FluctuationPairingRefusal) as ctx:
            fg.solve_flex_gap(ref, use_cpp=False)
        self.assertEqual(ctx.exception.structured["reason"], "stoner_unstable")


class TestDynamicVertex(unittest.TestCase):
    def test_one_application_against_direct_matsubara_sum(self):
        kT, u, n, m_cut = 0.5, 2.0, 4, 300
        ns = fp.normal_state(_stack(1, 0.0), nk=n, kT=kT, density=0.9)
        kern = fp.hubbard_kernel(ns.orbital_site_indices, u)
        x = fd.matsubara_bare_susceptibility(ns, n_matsubara=m_cut + 2, method="direct").x0[:, :, :, 0, 0].real
        vert = u + u * u * (1.5 * x / (1 - u * x) - 0.5 * x / (1 + u * x))
        xi = ns.xi[:, :, 0]
        k = 2 * math.pi * np.arange(n) / n
        d0 = np.cos(k)[:, None] - np.cos(k)[None, :] + 0.3
        brute = np.zeros((n, n), dtype=complex)
        tail = 0.25 / kT  # kT sum_n 1 / w_n^2 over all n
        for npr in range(-m_cut, m_cut):  # Delta(k, i w_0) = -(kT / N) sum M(k - k', i w_0 - i w') F(k', i w')
            wn = (2 * npr + 1) * math.pi * kT
            brute -= kT * np.fft.ifft2(np.fft.fft2(vert[abs(npr)]) * np.fft.fft2(d0 / (wn**2 + xi**2))) / (n * n)
            tail -= kT / wn**2
        brute -= u * tail * np.mean(d0)  # frequencies beyond the cutoff: M -> U, F -> Delta / w^2
        n_freq = 128
        ref = fg.noninteracting_reference(_stack(1, 0.0), kern, kT=kT, density=0.9, nk=n, n_freq=n_freq)
        op = fg.FlexGapOperator(ref, vertex="dynamic")
        a, b = op.apply(d0[:, :, None, None].astype(complex), None)
        got = (a + b[n_freq])[:, :, 0, 0]
        self.assertLess(float(np.max(np.abs(got - brute))) / float(np.max(np.abs(brute))), 1e-4)

    def test_static_vertex_is_the_zero_frequency_limit_and_retardation_lowers_the_eigenvalue(self):
        w = _stack(1, 0.0)
        ref = fg.noninteracting_reference(w, fp.hubbard_kernel([0], 1.6), kT=0.15, density=0.88, nk=8, n_freq=32)
        dyn = fg.solve_flex_gap(ref, vertex="dynamic", n_eig=1, use_cpp=False)
        stat = fg.solve_flex_gap(ref, vertex="static", n_eig=1, use_cpp=False)
        self.assertIsNone(stat.d_dyn)
        self.assertGreater(stat.eigenvalues[0], dyn.eigenvalues[0])
        self.assertGreater(dyn.eigenvalues[0], 0.0)
        self.assertLess(float(np.max(np.abs(dyn.eigenvalue_imaginary_parts))), 1e-9)

    def test_invariance_under_complex_orbital_rotation_and_pauli_symmetry(self):
        th = 0.4
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1.0, np.exp(0.7j)])
        tensor = eq.build_kanamori_four_index_tensor(2, 1.5, 0.25)
        for channel in ("singlet", "triplet"):
            vals = []
            for w, t4 in ((_two_orbital_site(), tensor), (_two_orbital_site().apply_local_orbital_gauge({0: rot}), rotate_four_index_coulomb_tensor(tensor, rot))):
                kern = fp.local_interaction_kernel([0, 0], {0: t4})
                res = ff.run_flex(w, kern, kT=0.25, density=1.6, nk=6, n_freq=32, tol=1e-9, use_cpp=False)
                sol = fg.solve_flex_gap(res, channel=channel, n_eig=3, tol=1e-9, use_cpp=False)
                self.assertTrue(sol.converged)
                self.assertLess(float(np.max(np.abs(sol.eigenvalue_imaginary_parts))), 1e-6)
                vals.append(sol.eigenvalues)
                # the vertex maps Pauli-symmetric gaps to Pauli-symmetric gaps (up to the tau discretization)
                op = fg.FlexGapOperator(res, channel=channel)
                out = op.apply(sol.d_inf[0], sol.d_dyn[0])
                proj = op.pauli_project(*out)
                self.assertLess(max(float(np.max(np.abs(out[0] - proj[0]))), float(np.max(np.abs(out[1] - proj[1])))) / float(np.max(np.abs(out[0]))), 2e-2)
            self.assertLess(float(np.max(np.abs(vals[0] - vals[1]))), 1e-6)


class TestSymmetryAndSelfConsistency(unittest.TestCase):
    def test_single_layer_d_wave_and_reduction_by_the_self_energy(self):
        w = _stack(1, 0.0)
        kern = fp.hubbard_kernel([0], 1.6)
        ns = fp.normal_state(w, nk=12, kT=0.12, density=0.88)
        bare = fg.run_flex_gap(fg.noninteracting_reference(w, kern, kT=0.12, density=0.88, nk=12, n_freq=32), ns=ns, n_eig=2, nk_fs=12, use_cpp=False)
        res = ff.run_flex(w, kern, kT=0.12, density=0.88, nk=12, n_freq=32, use_cpp=False)
        full = fg.run_flex_gap(res, ns=ns, n_eig=2, nk_fs=12, use_cpp=False)
        self.assertFalse(bare["self_consistent"])
        self.assertTrue(full["self_consistent"])
        for out in (bare, full):
            lead = out["solutions"]["dynamic"]["classification"][0]
            self.assertEqual(lead["irrep"], "B1g")
            self.assertGreater(lead["frequency_parity"], 0.9)
            self.assertLess(lead["imaginary_fraction"], 1e-6)
            self.assertGreater(lead["fermi_surface_weight"], 0.1)
            self.assertEqual(out["solutions"]["dynamic"]["leading_fermi_surface_even"]["irrep"], "B1g")
            self.assertTrue(out["tc_claim_refused"])
        self.assertLess(full["solutions"]["dynamic"]["eigenvalues"][0], bare["solutions"]["dynamic"]["eigenvalues"][0])
        self.assertLess(full["alpha_spin"], bare["alpha_spin"])

    def test_start_vector_restricts_the_symmetry(self):
        w = _stack(2, 1.0)
        kern = fp.hubbard_kernel([0, 1], 1.6)
        ns = fp.normal_state(w, nk=8, kT=0.15, density=1.8)
        ref = fg.noninteracting_reference(w, kern, kT=0.15, density=1.8, nk=8, n_freq=24)
        k = 2 * math.pi * np.arange(8) / 8
        d = (np.cos(k)[:, None] - np.cos(k)[None, :])[:, :, None, None] * np.eye(2)[None, None]
        sol = fg.solve_flex_gap(ref, n_eig=1, start=(d.astype(complex), None), use_cpp=False)
        fs = fp.fermi_surface(ns, nk_fs=12)
        g, _lost, fsw = fg.fermi_surface_gap(sol, fs, 24)
        self.assertGreater(float(fsw[0]), 0.1)
        for a in range(1):
            one = fp.GapSolution(channel="singlet", eigenvalues=sol.eigenvalues[a : a + 1], gaps=g[:, a : a + 1], residuals=np.zeros(1), parity_errors=np.zeros(1))
            self.assertEqual(fp.classify_pairing_symmetry(ns, fs, one)[0]["irrep"], "B1g")
        free = fg.run_flex_gap(ref, ns=ns, n_eig=3, nk_fs=12, use_cpp=False)
        labels = [c["irrep"] for c in free["solutions"]["dynamic"]["classification"]]
        self.assertEqual(labels[0], "A1g")  # interlayer-odd s wave leads at t_perp = t
        self.assertIn("B1g", labels)
        b1g = [c["eigenvalue"] for c in free["solutions"]["dynamic"]["classification"] if c["irrep"] == "B1g"][0]
        self.assertAlmostEqual(b1g, float(sol.eigenvalues[0]), places=5)

    def test_single_vector_from_two_dimensional_irrep_and_odd_frequency_seed(self):
        ns = fp.normal_state(_stack(1, 0.0), nk=12, kT=0.12, density=0.88)
        fs = fp.fermi_surface(ns, nk_fs=12)
        g_px = np.sin(2.0 * math.pi * fs.k[:, 0])
        g_px = g_px / math.sqrt(float(np.sum(fs.weight * g_px ** 2)))
        one = fp.GapSolution(channel="triplet", eigenvalues=np.array([0.2]), gaps=g_px[:, None], residuals=np.zeros(1), parity_errors=np.zeros(1))
        lev = fp.classify_pairing_symmetry(ns, fs, one)[0]
        self.assertEqual(lev["irrep"], "Eu")
        self.assertAlmostEqual(lev["irrep_purity"], 1.0, places=6)
        # Single-orbital nk = 1 triplet allows only odd-frequency states under Pauli projection
        ref_odd = fg.noninteracting_reference(_stack(1, 0.0), fp.hubbard_kernel([0], 0.5), kT=0.5, density=0.9, nk=1, n_freq=16)
        sol_odd = fg.solve_flex_gap(ref_odd, channel="triplet", vertex="dynamic", n_eig=1, use_cpp=False)
        self.assertTrue(sol_odd.converged)
        self.assertAlmostEqual(float(sol_odd.frequency_parity[0]), -1.0, places=12)
        # Multi-orbital bare reference keeps exact Pauli symmetry on dynamic vertex application
        ref_mo = fg.noninteracting_reference(_two_orbital_site(), fp.kanamori_kernel([0, 0], 1.2, 0.2), kT=0.25, density=1.6, nk=6, n_freq=32)
        op_mo = fg.FlexGapOperator(ref_mo, channel="singlet", vertex="dynamic")
        k6 = 2.0 * math.pi * np.arange(6) / 6.0
        raw_d0 = (0.8 + 0.4 * np.cos(k6)[:, None] - 0.3 * np.cos(k6)[None, :])[:, :, None, None] * np.array([[1.0, 0.25], [0.25, -0.7]], dtype=complex)[None, None]
        d0 = op_mo.pauli_project(raw_d0, None)[0]
        out = op_mo.apply(d0, None)
        proj = op_mo.pauli_project(*out)
        self.assertLess(max(float(np.max(np.abs(out[0] - proj[0]))), float(np.max(np.abs(out[1] - proj[1])))) / float(np.max(np.abs(out[0]))), 1e-10)


if __name__ == "__main__":
    unittest.main()
