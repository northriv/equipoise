# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""Exact limits, independent checks and falsification tests for `equipoise.fluctuation_pairing` (stage P0)."""

from __future__ import annotations

import json
import unittest

import numpy as np

import equipoise as eq
import equipoise.fluctuation_pairing as fp
from equipoise.multilayer_hubbard import MultilayerHubbardModel

KT = 0.08


def _single_layer(t_prime: float = -0.2) -> eq.WannierTightBinding:
    return fp.layered_stack_wannier(t=1.0, t_prime=t_prime, n_layers=1)


def _bilayer(t_perp: float, t_prime: float = -0.2, pots=None) -> eq.WannierTightBinding:
    return fp.layered_stack_wannier(t=1.0, t_prime=t_prime, n_layers=2, t_perp=t_perp, layer_potentials=pots)


def _two_orbital_site() -> eq.WannierTightBinding:
    """One site, two inequivalent hybridized orbitals (real hoppings)."""
    blocks = {
        (0, 0, 0): np.array([[0.3, 0.15], [0.15, -0.4]]),
        (1, 0, 0): np.array([[-1.0, 0.25], [0.25, -0.35]]),
        (-1, 0, 0): np.array([[-1.0, 0.25], [0.25, -0.35]]),
        (0, 1, 0): np.array([[-0.8, -0.2], [-0.2, -0.5]]),
        (0, -1, 0): np.array([[-0.8, -0.2], [-0.2, -0.5]]),
    }
    r_list = sorted(blocks)
    return eq.WannierTightBinding(
        num_wann=2,
        r_vectors=np.array(r_list),
        ndegen=np.ones(len(r_list), dtype=np.int64),
        h_r_meV=np.array([blocks[r] for r in r_list], dtype=np.complex128),
        orbital_site_indices=[0, 0],
        orbital_labels=["a", "b"],
    )


class TestPeriodicHamiltonian(unittest.TestCase):
    def test_bloch_matches_wannier_and_analytic_bands(self) -> None:
        t, tp, tperp = 1.0, -0.25, 0.7
        wtb = fp.layered_stack_wannier(t=t, t_prime=tp, n_layers=2, t_perp=tperp)
        tb = fp._TightBindingData.from_wannier(wtb)
        rng = np.random.default_rng(1)
        ks = rng.random((7, 2))
        hk = tb.bloch(ks)
        for i in range(ks.shape[0]):
            ref = wtb.bloch_hamiltonian_meV([ks[i, 0], ks[i, 1], 0.0])
            self.assertLess(np.max(np.abs(hk[i] - ref)), 1e-13)
            kx, ky = 2 * np.pi * ks[i]
            base = -2 * t * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky)
            self.assertLess(np.max(np.abs(np.linalg.eigvalsh(hk[i]) - np.array([base - tperp, base + tperp]))), 1e-12)

    def test_cluster_levels_match_band_energies(self) -> None:
        model = MultilayerHubbardModel(4, 4, 2, bc_x="periodic", bc_y="periodic", t=1.0, t_prime=-0.3, t_perp=0.6, U=0.0)
        levels = np.linalg.eigvalsh(fp.multilayer_hubbard_one_body_matrix(model))
        ns = fp.normal_state(fp.multilayer_hubbard_wannier(model), nk=4, kT=KT, mu=0.0)
        self.assertLess(np.max(np.abs(np.sort(ns.xi.reshape(-1)) - levels)), 1e-12)

    def test_mu_density_roundtrip_and_layer_occupations(self) -> None:
        wtb = fp.layered_stack_wannier(t=1.0, t_prime=-0.2, n_layers=3, t_perp=0.8, layer_potentials=(0.0, 0.3, 0.0))
        ns = fp.normal_state(wtb, nk=24, kT=KT, density=2.55)
        self.assertLess(abs(ns.density - 2.55), 1e-10)
        again = fp.normal_state(wtb, nk=24, kT=KT, mu=ns.mu)
        self.assertLess(abs(again.density - 2.55), 1e-10)
        occ = ns.orbital_occupations()
        self.assertLess(abs(float(np.sum(occ)) - 2.55), 1e-10)
        self.assertTrue(fp.audit_layer_mirror(occ, (2, 1, 0))["passed"])
        self.assertGreater(abs(occ[1] - occ[0]), 1e-3)  # inner and outer planes differ (self-doping)

    def test_out_of_scope_inputs_are_refused(self) -> None:
        wtb = _single_layer()
        wtb.spinor = True
        with self.assertRaises(fp.FluctuationPairingRefusal):
            fp.normal_state(wtb, nk=8, kT=KT, mu=0.0)
        kz = eq.WannierTightBinding(
            num_wann=1,
            r_vectors=np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]]),
            ndegen=np.ones(4, dtype=np.int64),
            h_r_meV=-np.ones((4, 1, 1), dtype=np.complex128),
            orbital_site_indices=[0],
            orbital_labels=["s"],
        )
        with self.assertRaises(fp.FluctuationPairingRefusal):
            fp.normal_state(kz, nk=8, kT=KT, mu=0.0)


class TestSusceptibilityLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ns1 = fp.normal_state(_single_layer(), nk=16, kT=KT, density=0.9)
        cls.x1 = fp.bare_susceptibility(cls.ns1)
        cls.ns2 = fp.normal_state(_bilayer(0.7), nk=16, kT=KT, density=1.8)
        cls.x2 = fp.bare_susceptibility(cls.ns2)

    def test_u_zero_returns_bare_susceptibility(self) -> None:
        kern = fp.hubbard_kernel(self.ns2.orbital_site_indices, 0.0)
        rpa = fp.rpa_susceptibility(self.x2, kern)
        self.assertLess(np.max(np.abs(rpa.chi_spin - self.x2.x0)), 1e-12)
        self.assertLess(np.max(np.abs(rpa.chi_charge - self.x2.x0)), 1e-12)

    def test_single_orbital_scalar_formula(self) -> None:
        u = 1.3
        rpa = fp.rpa_susceptibility(self.x1, fp.hubbard_kernel(self.ns1.orbital_site_indices, u))
        x0 = np.real(self.x1.x0[:, :, 0, 0])
        self.assertLess(np.max(np.abs(rpa.chi_spin[:, :, 0, 0] - x0 / (1 - u * x0))), 1e-10)
        self.assertLess(np.max(np.abs(rpa.chi_charge[:, :, 0, 0] - x0 / (1 + u * x0))), 1e-10)
        self.assertAlmostEqual(rpa.alpha_spin, u * float(np.max(x0)), places=10)
        self.assertTrue(fp.audit_rpa_equations(self.x1.x0, fp.hubbard_kernel([0], u), rpa.chi_spin, rpa.chi_charge)["passed"])

    def test_compressibility_sum_rule(self) -> None:
        wtb = _bilayer(0.7)
        h = 1e-4
        n_p = fp.normal_state(wtb, nk=16, kT=KT, mu=self.ns2.mu + h).density
        n_m = fp.normal_state(wtb, nk=16, kT=KT, mu=self.ns2.mu - h).density
        dn_dmu = (n_p - n_m) / (2 * h)
        total = 2.0 * float(np.real(np.sum(self.x2.x0[0, 0])))  # charge = 2 X0, summed over layers
        self.assertLess(abs(total - dn_dmu) / dn_dmu, 1e-6)

    def test_decoupled_layers_reduce_to_single_layer(self) -> None:
        ns = fp.normal_state(_bilayer(0.0), nk=16, kT=KT, mu=self.ns1.mu)
        x = fp.bare_susceptibility(ns).x0
        self.assertLess(np.max(np.abs(x[:, :, 0, 1])), 1e-12)
        self.assertLess(np.max(np.abs(x[:, :, 0, 0] - self.x1.x0[:, :, 0, 0])), 1e-10)
        self.assertLess(np.max(np.abs(x[:, :, 1, 1] - self.x1.x0[:, :, 0, 0])), 1e-10)

    def test_layer_exchange_splits_even_and_odd_channels(self) -> None:
        rpa = fp.rpa_susceptibility(self.x2, fp.hubbard_kernel(self.ns2.orbital_site_indices, 1.2))
        phys = fp.physical_susceptibilities(rpa.chi_spin, rpa.chi_charge, self.x2.pairs)
        for key in ("spin_zz", "charge"):
            blocks = fp.permutation_parity_blocks(phys[key], (1, 0))
            self.assertLess(blocks["mixing_rel"], 1e-10)
        odd = np.real(fp.permutation_parity_blocks(phys["spin_zz"], (1, 0))["odd"][..., 0, 0])
        even = np.real(fp.permutation_parity_blocks(phys["spin_zz"], (1, 0))["even"][..., 0, 0])
        self.assertGreater(float(np.max(odd)), float(np.max(even)))  # interlayer-antiferromagnetic channel dominates

    def test_point_group_and_q_mesh_reduction(self) -> None:
        self.assertEqual(len(fp.detect_point_group(self.ns2, elementwise=True)), 8)
        full = fp.bare_susceptibility(self.ns2, reduce_symmetry=False)
        self.assertEqual(full.n_q_computed, full.n_q_total)
        self.assertLess(self.x2.reduction_ratio, 0.25)
        self.assertLess(np.max(np.abs(full.x0 - self.x2.x0)), 1e-12)
        self.assertTrue(fp.audit_bare_susceptibility(full.x0, full.pairs)["passed"])
        n = self.ns2.nk[0]
        rot = np.transpose(full.x0, (1, 0, 2, 3))[(-np.arange(n)) % n]  # q -> C4 q
        self.assertLess(np.max(np.abs(rot - full.x0)), 1e-12)

    def test_stoner_instability_is_refused_and_reported(self) -> None:
        kern, scale = fp.scale_kernel_to_stoner(self.x2.x0, fp.hubbard_kernel(self.ns2.orbital_site_indices, 1.0), 1.05)
        rpa = fp.rpa_susceptibility(self.x2, kern, orbital_labels=self.ns2.orbital_labels)
        self.assertFalse(rpa.stable)
        self.assertIsNone(rpa.chi_spin)
        self.assertAlmostEqual(rpa.alpha_spin, 1.05, places=10)
        (inst,) = rpa.instabilities
        self.assertEqual(inst.channel, "spin")
        self.assertLess(abs(inst.density_amplitudes["L0"] + inst.density_amplitudes["L1"]), 1e-8)  # layer-odd mode
        res = fp.run_fluctuation_pairing(_bilayer(0.7), kT=KT, density=1.8, hubbard_u=scale, nk=16, nk_fs=8, energy_unit="t")
        self.assertFalse(res.stable)
        self.assertIsNone(res.solution)
        self.assertFalse(res.certificate.passed)
        self.assertEqual(res.summary()["instabilities"][0]["channel"], "spin")
        with self.assertRaises(fp.FluctuationPairingRefusal):  # open shell at T = 0
            fp.real_space_bare_susceptibility(np.zeros((4, 4)), n_occ=2)

    def test_real_space_rpa_equals_k_space_rpa(self) -> None:
        n, u = 4, 1.1
        model = MultilayerHubbardModel(n, n, 2, bc_x="periodic", bc_y="periodic", t=1.0, t_prime=-0.2, t_perp=0.7, U=u)
        h1 = fp.multilayer_hubbard_one_body_matrix(model)
        ns = fp.normal_state(fp.multilayer_hubbard_wannier(model), nk=n, kT=0.3, density=1.7)
        ks = fp.rpa_susceptibility(fp.bare_susceptibility(ns), fp.hubbard_kernel(ns.orbital_site_indices, u))
        rs = fp.real_space_rpa(h1, u * np.eye(h1.shape[0]), u * np.eye(h1.shape[0]), kT=0.3, mu=ns.mu)
        worst = 0.0
        for name, grid in (("chi_spin", ks.chi_spin), ("chi_charge", ks.chi_charge)):
            mat = rs[name]
            for i in range(n):
                for j in range(n):
                    ft = np.zeros((2, 2), dtype=np.complex128)
                    for x in range(n):
                        for y in range(n):
                            ph = np.exp(2j * np.pi * (i * x + j * y) / n)
                            for a in range(2):
                                for b in range(2):
                                    ft[a, b] += mat[model.site_index(0, 0, a), model.site_index(x, y, b)] * ph
                    worst = max(worst, float(np.max(np.abs(ft - grid[i, j]))))
        self.assertLess(worst, 1e-10)

    def test_same_site_pair_reduction_equals_full_pair_space(self) -> None:
        u = 1.2
        full_pairs = fp.all_pairs(2)
        x_full = fp.bare_susceptibility(self.ns2, full_pairs)
        kern_full = fp.hubbard_kernel(self.ns2.orbital_site_indices, u, pairs=full_pairs)
        rpa_full = fp.rpa_susceptibility(x_full, kern_full)
        rpa = fp.rpa_susceptibility(self.x2, fp.hubbard_kernel(self.ns2.orbital_site_indices, u))
        d = full_pairs.density_indices()
        self.assertLess(np.max(np.abs(rpa_full.chi_spin[:, :, d][:, :, :, d] - rpa.chi_spin)), 1e-10)
        self.assertLess(np.max(np.abs(rpa_full.chi_charge[:, :, d][:, :, :, d] - rpa.chi_charge)), 1e-10)
        self.assertAlmostEqual(rpa_full.alpha_spin, rpa.alpha_spin, places=10)

    def test_exact_x0_at_arbitrary_q_and_interpolation_error(self) -> None:
        on_mesh = fp.bare_susceptibility_at(self.ns2, self.x2.pairs, (3 / 16, 5 / 16))
        self.assertLess(np.max(np.abs(on_mesh - self.x2.x0[3, 5])), 1e-12)
        q = np.array([0.21, 0.37])
        exact = fp.bare_susceptibility_at(self.ns2, self.x2.pairs, q)
        interp = fp._bilinear(self.x2.x0, q)
        self.assertLess(np.max(np.abs(exact - interp)) / np.max(np.abs(exact)), 0.05)

    def test_kanamori_spin_and_charge_matrices(self) -> None:
        u, j = 2.0, 0.3
        up = u - 2 * j
        kern = fp.local_interaction_kernel([0, 0], {0: eq.build_kanamori_four_index_tensor(2, u, j)})
        pb = kern.pairs
        aa, bb, ab, ba = pb.index(0, 0), pb.index(1, 1), pb.index(0, 1), pb.index(1, 0)
        for mat, vals in ((kern.u_spin, (u, j, up, j)), (kern.u_charge, (u, 2 * up - j, 2 * j - up, j))):
            self.assertAlmostEqual(mat[aa, aa].real, vals[0])
            self.assertAlmostEqual(mat[aa, bb].real, vals[1])
            self.assertAlmostEqual(mat[ab, ab].real, vals[2])
            self.assertAlmostEqual(mat[ab, ba].real, vals[3])
        dens = np.real(kern.u_charge[[aa, bb]][:, [aa, bb]])
        self.assertTrue(np.allclose(np.linalg.eigvalsh(dens), sorted([u + 2 * up - j, u - 2 * up + j])))
        self.assertLess(np.max(np.abs(kern.u_bare - 0.5 * (kern.u_spin + kern.u_charge))), 1e-12)


class TestExactDiagonalizationCrossCheck(unittest.TestCase):
    def test_layer_odd_charge_response_agrees_with_ed_to_first_order_in_u(self) -> None:
        """RPA is exact to O(U) for the charge response, so |ED - RPA| must scale as U^2."""
        delta = 0.02
        signs = None
        diffs = []
        for u in (0.0, 0.2, 0.4):
            def energy(d: float) -> float:
                mod = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=u, layer_potentials=(d, -d), n_up=3, n_down=3)
                return float(mod.exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=False)["energy"])

            e0 = energy(0.0)
            c1 = (energy(delta) + energy(-delta) - 2 * e0) / delta**2
            c2 = (energy(2 * delta) + energy(-2 * delta) - 2 * e0) / (2 * delta) ** 2
            chi_ed = -(4 * c1 - c2) / 3  # Richardson-extrapolated -d^2 E / d delta^2
            base = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=u, n_up=3, n_down=3)
            h1 = fp.multilayer_hubbard_one_body_matrix(base)
            if signs is None:
                signs = np.array([1.0 if base.site_coords(s)[2] == 0 else -1.0 for s in range(base.n_sites)])
            rs = fp.real_space_rpa(h1, u * np.eye(8), u * np.eye(8), n_occ=3)
            chi_rpa = 2.0 * float(np.real(signs @ rs["chi_charge"] @ signs))
            diffs.append(abs(chi_ed - chi_rpa))
        self.assertLess(diffs[0], 2e-6)  # U = 0: identical up to finite differences
        self.assertGreater(diffs[2], 20 * diffs[0])
        ratio = diffs[2] / diffs[1]
        self.assertGreater(ratio, 3.2)
        self.assertLess(ratio, 5.0)


class TestPairing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.single = fp.run_fluctuation_pairing(
            _single_layer(), kT=KT, density=0.88, hubbard_u=1.0, alpha_stoner_target=0.95, nk=32, nk_fs=16, energy_unit="t"
        )

    def test_single_layer_leading_channel_is_d_wave(self) -> None:
        res = self.single
        self.assertTrue(res.stable)
        self.assertAlmostEqual(res.rpa.alpha_spin, 0.95, places=10)
        self.assertLess(res.rpa.alpha_charge, 0.0)
        q = np.array(res.rpa.spin_mode.q_frac)
        self.assertLess(float(np.max(np.abs(q - 0.5))), 0.1)  # peak near (pi, pi)
        lead = res.leading
        self.assertEqual(lead["point_group"], "C4v")
        self.assertEqual(lead["irrep"], "B1g")
        self.assertGreater(lead["irrep_purity"], 0.999)
        self.assertFalse(lead["is_s_plus_minus"])
        self.assertGreater(lead["eigenvalues"][0], 0.0)
        self.assertTrue(res.certificate.passed)
        self.assertTrue(res.certificate.tc_claim_refused)
        self.assertLess(res.certificate.max_eigen_residual, 1e-10)
        json.dumps(res.summary())

    def test_vertex_audit_and_single_orbital_formula(self) -> None:
        res = self.single
        self.assertTrue(fp.audit_pairing_vertex(res.fermi_surface, res.vertex, res.solution)["passed"])
        fs, u = res.fermi_surface, res.interaction_scale
        bare = fp.bare_susceptibility(res.normal_state)
        x0 = np.real(fp._bilinear(bare.x0, fs.k[:, None, :] - fs.k[None, :, :])[..., 0, 0])
        g1 = u + 1.5 * u**2 * x0 / (1 - u * x0) - 0.5 * u**2 * x0 / (1 + u * x0)
        ref = 0.5 * (g1 + g1[:, fs.partner])
        self.assertLess(np.max(np.abs(res.vertex.total - ref)), 1e-10)

    def test_gauge_invariance_under_random_eigenvector_phases(self) -> None:
        res = fp.run_fluctuation_pairing(_bilayer(0.9), kT=KT, density=1.8, hubbard_u=1.0, alpha_stoner_target=0.9, nk=16, nk_fs=8, energy_unit="t")
        fs = res.fermi_surface
        bare = fp.bare_susceptibility(res.normal_state)
        rng = np.random.default_rng(7)
        fs.evec = fs.evec * np.exp(2j * np.pi * rng.random(fs.size))[:, None]
        vert = fp.pairing_vertex(fs, bare, res.kernel)
        self.assertLess(np.max(np.abs(vert.total - res.vertex.total)), 1e-10)
        sol = fp.solve_linearized_gap(fs, vert.total)
        self.assertLess(np.max(np.abs(sol.eigenvalues - res.solution.eigenvalues)), 1e-10)

    def test_decoupled_bilayer_is_two_copies_of_the_single_layer(self) -> None:
        one = fp.run_fluctuation_pairing(_single_layer(), kT=KT, density=0.88, hubbard_u=1.6, nk=16, nk_fs=8, energy_unit="t")
        two = fp.run_fluctuation_pairing(_bilayer(0.0), kT=KT, mu=one.normal_state.mu, hubbard_u=1.6, nk=16, nk_fs=8, energy_unit="t")
        self.assertAlmostEqual(two.rpa.alpha_spin, one.rpa.alpha_spin, places=10)
        lam1 = one.solution.eigenvalues[:3]
        lam2 = two.solution.eigenvalues[:6]
        self.assertLess(np.max(np.abs(lam2[0::2] - lam1)), 1e-9)
        self.assertLess(np.max(np.abs(lam2[1::2] - lam1)), 1e-9)
        self.assertEqual(two.classification[0]["degeneracy"], 2)
        self.assertEqual(two.classification[0]["irrep"], one.classification[0]["irrep"])
        self.assertTrue(any("Degenerate bands" in w for w in two.certificate.warnings))

    def test_triplet_solutions_are_odd_and_singlets_even(self) -> None:
        tri = fp.run_fluctuation_pairing(
            _single_layer(), kT=KT, density=0.88, hubbard_u=self.single.interaction_scale, channel="triplet", nk=32, nk_fs=16, energy_unit="t"
        )
        fs = tri.fermi_surface
        g = tri.solution.gaps[:, 0]
        self.assertLess(np.max(np.abs(g[fs.partner] + g)), 1e-10)
        self.assertEqual(tri.classification[0]["irrep"], "Eu")
        self.assertEqual(tri.classification[0]["degeneracy"], 2)
        gs = self.single.solution.gaps[:, 0]
        self.assertLess(np.max(np.abs(gs[self.single.fermi_surface.partner] - gs)), 1e-10)
        self.assertGreater(self.single.solution.eigenvalues[0], tri.solution.eigenvalues[0])

    def test_classification_of_analytic_gap_functions(self) -> None:
        ns = fp.normal_state(_bilayer(1.0), nk=16, kT=KT, density=1.8)
        fs = fp.fermi_surface(ns, nk_fs=16)
        kx, ky = 2 * np.pi * fs.k[:, 0], 2 * np.pi * fs.k[:, 1]
        self.assertEqual(sorted(set(fs.band.tolist())), [0, 1])
        gaps = np.stack(
            [np.cos(kx) - np.cos(ky), np.cos(kx) + np.cos(ky) + 3.0, np.where(fs.band == 0, 1.0, -1.0), np.sin(kx) * np.sin(ky)], axis=1
        )
        gaps = gaps / np.sqrt(np.sum(fs.weight[:, None] * gaps**2, axis=0))[None, :]
        sol = fp.GapSolution("singlet", np.array([4.0, 3.0, 2.0, 1.0]), gaps, np.zeros(4), np.zeros(4))
        levels = fp.classify_pairing_symmetry(ns, fs, sol)
        self.assertEqual([lev["irrep"] for lev in levels], ["B1g", "A1g", "A1g", "B2g"])
        self.assertEqual([lev["is_s_plus_minus"] for lev in levels], [False, False, True, False])
        self.assertGreater(levels[2]["inter_site_pair_weight"], 0.7)  # band-sign-reversing gap = interlayer pairing
        self.assertLess(levels[0]["inter_site_pair_weight"], 0.3)  # d wave = in-plane pairing

    def test_bilayer_crossover_from_d_wave_to_s_plus_minus(self) -> None:
        rows = fp.scan_fluctuation_pairing(
            lambda tp: _bilayer(tp, t_prime=0.0), [0.3, 2.0], kT=KT, density=1.8, hubbard_u=1.0, alpha_stoner_target=0.95, nk=24, nk_fs=12, energy_unit="t"
        )
        self.assertEqual(rows[0]["levels"][0]["irrep"], "B1g")
        self.assertEqual(rows[1]["levels"][0]["irrep"], "A1g")
        self.assertTrue(rows[1]["levels"][0]["is_s_plus_minus"])

    def test_fermi_surface_topology_audit_flags_lifshitz_and_van_hove(self) -> None:
        rows = fp.scan_fluctuation_pairing(
            lambda tp: _bilayer(tp, t_prime=0.0), [1.0, 3.2], kT=KT, density=0.9, hubbard_u=1.0, alpha_stoner_target=0.8, nk=16, nk_fs=12, energy_unit="t"
        )
        self.assertEqual(rows[0]["fs_sheets_per_band"], [1, 1])
        self.assertEqual(rows[1]["fs_sheets_per_band"][1], 0)  # antibonding band emptied: Lifshitz transition
        self.assertTrue(rows[1]["fs_topology_changed"])
        emptied = fp.run_fluctuation_pairing(_bilayer(3.2, t_prime=0.0), kT=KT, density=0.9, hubbard_u=1.0, alpha_stoner_target=0.8, nk=16, nk_fs=12, energy_unit="t")
        self.assertEqual(emptied.certificate.fs_topology["bands_without_fermi_surface"], [1])
        self.assertTrue(any("no Fermi surface" in w for w in emptied.certificate.warnings))
        ns = fp.normal_state(_single_layer(t_prime=0.0), nk=32, kT=KT, mu=0.02)  # van Hove points at (pi, 0) next to the Fermi surface
        topo = fp.fermi_surface_topology(ns, fp.fermi_surface(ns, nk_fs=32))
        self.assertTrue(topo["near_van_hove"])
        away = fp.normal_state(_single_layer(t_prime=0.0), nk=32, kT=KT, mu=-1.5)
        self.assertFalse(fp.fermi_surface_topology(away, fp.fermi_surface(away, nk_fs=32))["near_van_hove"])
        self.assertAlmostEqual(sum(topo["band_fillings"]), ns.density, places=10)

    def test_mesh_convergence_is_reported_separately_from_instability(self) -> None:
        res = fp.run_fluctuation_pairing(
            _single_layer(), kT=0.15, density=0.88, hubbard_u=1.0, alpha_stoner_target=0.8, nk=32, nk_fs=16, energy_unit="t", check_convergence=True
        )
        conv = res.certificate.mesh_convergence
        self.assertIn("relative_change", conv)
        self.assertTrue(conv["same_leading_irrep"])
        self.assertEqual(res.certificate.passed, conv["converged"])


class TestFalsification(unittest.TestCase):
    """Deliberately wrong intermediates must be caught by the audits."""

    def test_wrong_index_contraction_breaks_orbital_rotation_invariance(self) -> None:
        wtb = _two_orbital_site()
        tensors = {0: eq.build_kanamori_four_index_tensor(2, 2.0, 0.35)}
        th = 0.4
        real_rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        complex_rot = real_rot @ np.diag([1.0, np.exp(0.7j)])
        for rot in (real_rot, complex_rot):
            ok = fp.audit_orbital_rotation_invariance(wtb, tensors, {0: rot}, kT=0.2, density=1.6)
            self.assertTrue(ok["passed"], ok)

        def swapped_builder(sites, site_tensors):  # U_{mnpq} read as U_{mpnq}
            return fp.local_interaction_kernel(sites, {s: np.transpose(u4, (0, 2, 1, 3)) for s, u4 in site_tensors.items()})

        bad = fp.audit_orbital_rotation_invariance(wtb, tensors, {0: complex_rot}, kT=0.2, density=1.6, kernel_builder=swapped_builder)
        self.assertFalse(bad["passed"])
        self.assertGreater(bad["max_deviation"], 1e-4)

    def test_complex_gauge_is_refused_for_pairing(self) -> None:
        wtb = _two_orbital_site().apply_local_orbital_gauge({0: np.diag([1.0, np.exp(0.7j)])})
        ns = fp.normal_state(wtb, nk=8, kT=0.2, density=1.6)
        self.assertGreater(ns.real_gauge_violation(), 1e-3)
        with self.assertRaises(fp.FluctuationPairingRefusal):
            fp.fermi_surface(ns, nk_fs=8)

    def test_sign_flipped_vertex_loses_the_d_wave(self) -> None:
        res = fp.run_fluctuation_pairing(
            _single_layer(), kT=KT, density=0.88, hubbard_u=1.0, alpha_stoner_target=0.95, nk=32, nk_fs=16, energy_unit="t"
        )
        flipped = fp.solve_linearized_gap(res.fermi_surface, -res.vertex.total)
        levels = fp.classify_pairing_symmetry(res.normal_state, res.fermi_surface, flipped)
        self.assertEqual(res.leading["irrep"], "B1g")
        self.assertNotEqual(levels[0]["irrep"], "B1g")

    def test_swapped_spin_and_charge_channels_fail_the_rpa_audit(self) -> None:
        ns = fp.normal_state(_bilayer(0.7), nk=12, kT=KT, density=1.8)
        bare = fp.bare_susceptibility(ns)
        kern = fp.hubbard_kernel(ns.orbital_site_indices, 1.2)
        rpa = fp.rpa_susceptibility(bare, kern)
        self.assertTrue(fp.audit_rpa_equations(bare.x0, kern, rpa.chi_spin, rpa.chi_charge)["passed"])
        self.assertFalse(fp.audit_rpa_equations(bare.x0, kern, rpa.chi_charge, rpa.chi_spin)["passed"])
        self.assertGreater(rpa.alpha_spin, 0.0)
        self.assertLess(rpa.alpha_charge, 0.0)

    def test_misplaced_inner_layer_potential_fails_the_mirror_audit(self) -> None:
        def occupations(pots):
            wtb = fp.layered_stack_wannier(t=1.0, n_layers=3, t_perp=0.8, layer_potentials=pots)
            return fp.normal_state(wtb, nk=16, kT=KT, density=2.6).orbital_occupations()

        self.assertTrue(fp.audit_layer_mirror(occupations((0.0, 0.4, 0.0)), (2, 1, 0))["passed"])
        self.assertFalse(fp.audit_layer_mirror(occupations((0.4, 0.0, 0.0)), (2, 1, 0))["passed"])


class TestMultiOrbitalAndIntersite(unittest.TestCase):
    """Stage P1: multi-orbital pairing (S7), interlayer exchange (S8), inter-site V (S16)."""

    def test_pairing_eigenvalues_invariant_under_real_orbital_rotation(self) -> None:
        wtb = _two_orbital_site()
        th = 0.37
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        kw = dict(kT=0.15, density=1.6, alpha_stoner_target=0.85, nk=16, nk_fs=12, energy_unit="t")
        a = fp.run_fluctuation_pairing(wtb, kernel=fp.kanamori_kernel([0, 0], 2.0, 0.3), **kw)
        b = fp.run_fluctuation_pairing(wtb.apply_local_orbital_gauge({0: rot}), kernel=fp.kanamori_kernel([0, 0], 2.0, 0.3), **kw)
        self.assertLess(abs(a.interaction_scale - b.interaction_scale), 1e-9)
        self.assertLess(abs(a.rpa.alpha_charge - b.rpa.alpha_charge), 1e-9)
        self.assertLess(np.max(np.abs(a.solution.eigenvalues - b.solution.eigenvalues)), 1e-9)
        self.assertTrue(a.certificate.passed)

    def test_decoupled_orbitals_reduce_to_single_orbital_results(self) -> None:
        def band(t: float, e0: float) -> dict:
            return {(0, 0, 0): e0, (1, 0, 0): -t, (-1, 0, 0): -t, (0, 1, 0): -t, (0, -1, 0): -t}

        b0, b1 = band(1.0, 0.0), band(0.6, 0.35)
        r_list = sorted(b0)

        def wtb_of(blocks: list, sites: list) -> eq.WannierTightBinding:
            m = len(blocks)
            h = np.zeros((len(r_list), m, m), dtype=np.complex128)
            for i, r in enumerate(r_list):
                for a, blk in enumerate(blocks):
                    h[i, a, a] = blk[r]
            return eq.WannierTightBinding(
                num_wann=m, r_vectors=np.array(r_list), ndegen=np.ones(len(r_list), dtype=np.int64), h_r_meV=h,
                orbital_site_indices=sites, orbital_labels=[f"o{a}" for a in range(m)],
            )

        u, mu = 1.4, -0.4
        kw = dict(kT=0.1, mu=mu, nk=16, nk_fs=12, energy_unit="t")
        both = fp.run_fluctuation_pairing(wtb_of([b0, b1], [0, 0]), kernel=fp.kanamori_kernel([0, 0], u, 0.0, U_prime=0.0), **kw)
        singles = [fp.run_fluctuation_pairing(wtb_of([b], [0]), hubbard_u=u, **kw) for b in (b0, b1)]
        union = np.sort(np.concatenate([r.solution.eigenvalues for r in singles]))[::-1][:4]
        self.assertLess(np.max(np.abs(both.solution.eigenvalues[:4] - union)), 1e-9)
        self.assertAlmostEqual(both.rpa.alpha_spin, max(r.rpa.alpha_spin for r in singles), places=10)

    def test_trilayer_inner_and_outer_planes(self) -> None:
        wtb = fp.layered_stack_wannier(n_layers=3, t_prime=-0.2, t_perp=0.8, layer_potentials=(0.0, 0.25, 0.0))
        res = fp.run_fluctuation_pairing(wtb, kT=KT, density=2.6, hubbard_u=1.0, alpha_stoner_target=0.9, nk=16, nk_fs=12, energy_unit="t")
        occ = res.normal_state.orbital_occupations()
        self.assertTrue(fp.audit_layer_mirror(occ, (2, 1, 0))["passed"])
        self.assertGreater(occ[0], occ[1])  # inner plane raised in energy -> fewer electrons
        weights = res.leading["pair_weight_by_orbitals"]
        self.assertAlmostEqual(weights["L0|L0"], weights["L2|L2"], places=8)
        self.assertAlmostEqual(weights["L0|L1"], weights["L1|L2"], places=8)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=10)

    def test_zero_intersite_terms_change_nothing(self) -> None:
        wtb = _bilayer(0.9)
        base = fp.hubbard_kernel([0, 1], 1.5)
        extra = fp.with_intersite_terms(base, density_bonds=[(0, 1, (0, 0), 0.0)], exchange_bonds=[(0, 1, (0, 0), 0.0)], exchange_origin="independent_exchange")
        kw = dict(kT=KT, density=1.8, nk=12, nk_fs=8, energy_unit="t")
        a = fp.run_fluctuation_pairing(wtb, kernel=base, **kw)
        b = fp.run_fluctuation_pairing(wtb, kernel=extra, **kw)
        self.assertLess(np.max(np.abs(a.solution.eigenvalues - b.solution.eigenvalues)), 1e-12)
        self.assertLess(np.max(np.abs(b.vertex.intersite)), 1e-14)

    def test_interlayer_exchange_bare_vertex_and_parity_channels(self) -> None:
        j = 0.4
        wtb = _bilayer(1.0)
        kern = fp.with_intersite_terms(fp.hubbard_kernel([0, 1], 0.0), exchange_bonds=[(0, 1, (0, 0), j)], exchange_origin="independent_exchange")
        d_s, d_c = kern.q_dependent(np.array([[0.13, 0.4]]))
        self.assertAlmostEqual(d_s[0, 0, 1].real, -j / 2)  # even / odd spin kernels U -/+ J/2
        self.assertEqual(float(np.max(np.abs(d_c))), 0.0)
        ns = fp.normal_state(wtb, nk=12, kT=KT, density=1.8)
        fs = fp.fermi_surface(ns, nk_fs=8)
        bare = fp.bare_susceptibility(ns)
        vert = fp.pairing_vertex(fs, bare, kern)
        same = fs.band[:, None] == fs.band[None, :]
        # interlayer singlet = (Delta_bonding, Delta_antibonding) ~ (1, -1): -(3/8) J [[1, -1], [-1, 1]] has eigenvalue -(3/4) J
        self.assertLess(np.max(np.abs(vert.intersite[same] + 3 * j / 8)), 1e-12)
        self.assertLess(np.max(np.abs(vert.intersite[~same] - 3 * j / 8)), 1e-12)
        tri = fp.pairing_vertex(fs, bare, kern, channel="triplet")
        self.assertLess(np.max(np.abs(tri.intersite)), 1e-12)  # k-independent interlayer triplet has no intraband component
        # J_perp > 0 enhances the layer-odd spin response and suppresses the layer-even one
        u = 1.2
        plain = fp.rpa_susceptibility(bare, fp.hubbard_kernel([0, 1], u))
        with_j = fp.rpa_susceptibility(bare, fp.with_intersite_terms(fp.hubbard_kernel([0, 1], u), exchange_bonds=[(0, 1, (0, 0), j)], exchange_origin="independent_exchange"))
        for sign, key in ((1, "odd"), (-1, "even")):
            before = np.real(fp.permutation_parity_blocks(plain.chi_spin, (1, 0))[key][..., 0, 0])
            after = np.real(fp.permutation_parity_blocks(with_j.chi_spin, (1, 0))[key][..., 0, 0])
            self.assertTrue(np.all(sign * (after - before) > 0))
        res = fp.run_fluctuation_pairing(wtb, kT=KT, density=1.8, kernel=fp.with_intersite_terms(fp.hubbard_kernel([0, 1], u), exchange_bonds=[(0, 1, (0, 0), j)], exchange_origin="independent_exchange"), nk=12, nk_fs=8, energy_unit="t")
        self.assertIn("fluctuation_mediated_without_intersite_bare", res.contribution_eigenvalues)
        self.assertIn("intersite_bare_plus_local_bare", res.contribution_eigenvalues)
        self.assertEqual(res.certificate.interaction_metadata["exchange_origin"], "independent_exchange")
        self.assertTrue(res.leading["is_s_plus_minus"])
        self.assertTrue(fp.audit_pairing_vertex(res.fermi_surface, res.vertex, res.solution)["passed"])

    def test_exchange_origin_decides_double_counting(self) -> None:
        base = fp.hubbard_kernel([0, 1], 1.5)
        bond = [(0, 1, (0, 0), 0.3)]
        with self.assertRaises(ValueError):
            fp.with_intersite_terms(base, exchange_bonds=bond)
        with self.assertRaises(fp.FluctuationPairingRefusal):
            fp.with_intersite_terms(base, exchange_bonds=bond, exchange_origin="derived_from_included_hopping")
        with self.assertRaises(fp.FluctuationPairingRefusal):
            fp.with_intersite_terms(base, exchange_bonds=bond, exchange_origin="downfolded_from_excluded_orbitals", excluded_orbitals=["dz2"], orbital_labels=["dx2", "dz2"])
        ok = fp.with_intersite_terms(base, exchange_bonds=bond, exchange_origin="downfolded_from_excluded_orbitals", excluded_orbitals=["dz2"], orbital_labels=["L0", "L1"])
        self.assertEqual(ok.metadata["exchange_excluded_orbitals"], ["dz2"])
        diag = fp.with_intersite_terms(base, exchange_bonds=bond, exchange_origin="derived_from_included_hopping", allow_double_counting_diagnostic=True)
        res = fp.run_fluctuation_pairing(_bilayer(0.9), kT=KT, density=1.8, kernel=diag, alpha_stoner_target=0.8, nk=12, nk_fs=8, energy_unit="t")
        self.assertTrue(res.certificate.diagnostic_only)
        self.assertFalse(res.certificate.passed)
        # falsification: adding the exchange twice changes the two-site bare vertex and is visible in the audit value
        twice = fp.with_intersite_terms(ok, exchange_bonds=bond, exchange_origin="independent_exchange")
        self.assertAlmostEqual(twice.q_dependent(np.zeros((1, 2)))[0][0, 0, 1].real, -0.3)
        self.assertAlmostEqual(ok.q_dependent(np.zeros((1, 2)))[0][0, 0, 1].real, -0.15)

    def test_intersite_repulsion_charge_kernel_and_instability(self) -> None:
        u, v = 2.0, 0.5
        bonds = [(0, 0, (1, 0), v), (0, 0, (0, 1), v)]
        kern = fp.with_intersite_terms(fp.hubbard_kernel([0], u), density_bonds=bonds)
        _us, uc = kern.matrices_at(np.array([[0.5, 0.5], [0.0, 0.0]]))
        self.assertAlmostEqual(uc[0, 0, 0].real, u - 8 * v)
        self.assertAlmostEqual(uc[1, 0, 0].real, u + 8 * v)
        ns = fp.normal_state(_single_layer(t_prime=0.0), nk=16, kT=0.2, density=1.0)  # half filling, both maxima at (pi, pi)
        bare = fp.bare_susceptibility(ns)
        a_s, a_c = fp.stoner_factors(bare.x0, fp.with_intersite_terms(fp.hubbard_kernel([0], u), density_bonds=bonds))  # U = 4 V
        self.assertAlmostEqual(a_s, a_c, places=10)
        strong = fp.with_intersite_terms(fp.hubbard_kernel([0], 0.5), density_bonds=[(0, 0, (1, 0), 1.2), (0, 0, (0, 1), 1.2)])
        rpa = fp.rpa_susceptibility(bare, strong, orbital_labels=["s"])
        self.assertFalse(rpa.stable)
        self.assertEqual([m.channel for m in rpa.instabilities], ["charge"])
        self.assertEqual(rpa.charge_mode.q_frac, (0.5, 0.5))
        self.assertGreater(rpa.alpha_charge, rpa.alpha_spin)
        doped = fp.run_fluctuation_pairing(_single_layer(), kT=KT, density=0.88, kernel=kern.scaled(0.5), nk=16, nk_fs=12, energy_unit="t")
        plain = fp.run_fluctuation_pairing(_single_layer(), kT=KT, density=0.88, hubbard_u=0.5 * u, nk=16, nk_fs=12, energy_unit="t")
        def lam(res, irrep):
            return max(lev["eigenvalues"][0] for lev in res.classification if lev["irrep"] == irrep)

        self.assertEqual(plain.leading["irrep"], "B1g")
        # nearest-neighbour repulsion acts directly in the d_{x^2-y^2} channel, lowering it by ~ V N(0);
        # the g-wave (A2g) form factor has no nearest-neighbour component and is left almost untouched
        self.assertLess(lam(doped, "B1g"), lam(plain, "B1g") - 0.02)
        self.assertLess(abs(lam(doped, "A2g") - lam(plain, "A2g")), 0.5 * (lam(plain, "B1g") - lam(doped, "B1g")))

    def test_intersite_direct_term_error_is_first_order_in_v(self) -> None:
        """Unlike on-site U, a direct-only treatment of V misses the exchange terms already at O(V)."""
        delta = 0.02
        diffs = []
        for v in (0.1, 0.2):
            def energy(d: float) -> float:
                mod = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=0.0, V_perp=v, layer_potentials=(d, -d), n_up=3, n_down=3)
                return float(mod.exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=False)["energy"])

            e0 = energy(0.0)
            c1 = (energy(delta) + energy(-delta) - 2 * e0) / delta**2
            c2 = (energy(2 * delta) + energy(-2 * delta) - 2 * e0) / (2 * delta) ** 2
            chi_ed = -(4 * c1 - c2) / 3
            base = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=0.0, n_up=3, n_down=3)
            h1 = fp.multilayer_hubbard_one_body_matrix(base)
            u_c = np.zeros((8, 8))
            for a, b, _x, _y, _l in base.interlayer_vertical_rungs():
                u_c[a, b] = u_c[b, a] = 2 * v
            signs = np.array([1.0 if base.site_coords(s)[2] == 0 else -1.0 for s in range(8)])
            rs = fp.real_space_rpa(h1, np.zeros((8, 8)), u_c, n_occ=3)
            diffs.append(abs(chi_ed - 2.0 * float(np.real(signs @ rs["chi_charge"] @ signs))))
        self.assertGreater(diffs[0], 1e-4)
        self.assertGreater(diffs[1] / diffs[0], 1.6)
        self.assertLess(diffs[1] / diffs[0], 2.6)


class TestSensitivityAndClusterComparison(unittest.TestCase):
    """Stage P1: sensitivity maps (S9) and comparison with exact diagonalization (S10)."""

    def test_sensitivity_map_is_reproducible_and_separates_statuses(self) -> None:
        def build(t_perp: float, u: float) -> dict:
            return {"wtb": _bilayer(t_perp, t_prime=0.0), "hubbard_u": u, "density": 1.8}

        kw = dict(alpha_stoner_target=0.9, kT=KT, nk=16, nk_fs=8, energy_unit="t")
        axes = {"t_perp": [0.3, 2.0], "u": [1.0, 6.0]}
        a = fp.pairing_sensitivity_map(build, axes, **kw)
        b = fp.pairing_sensitivity_map(build, axes, **kw)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertEqual(len(a["points"]), 8)
        rob = a["robustness"]
        self.assertEqual(rob["fixed_stoner"]["n_ok"], 4)
        self.assertTrue(rob["fixed_stoner"]["leading_channel_changes"])  # d-wave at small t_perp, s+- at large
        self.assertEqual(set(rob["fixed_stoner"]["leading_counts"]), {"B1g", "s+-"})
        self.assertAlmostEqual(sum(rob["fixed_stoner"]["leading_fractions"].values()), 1.0)
        self.assertEqual(rob["fixed_interaction"]["n_stoner_unstable"], 2)  # U = 6 t is beyond the RPA paramagnet
        for p in a["points"]:
            if p["mode"] == "fixed_stoner":  # same alpha_S, different U: the interaction scale is what changes
                self.assertAlmostEqual(p["alpha_spin"], 0.9, places=9)
        html = fp.render_pairing_sensitivity_html(a, "t_perp", "u")
        self.assertIn("s+-", html)
        self.assertIn("B1g", html)

    def test_layer_fields_default_changes_nothing_and_spin_response_matches_ed_to_first_order(self) -> None:
        plain = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=0.4, n_up=3, n_down=3)
        zero = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=0.4, n_up=3, n_down=3, layer_fields=(0.0, 0.0))
        e_a = plain.exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=False)["energy"]
        e_b = zero.exact_sector_ed(compute_gap=False, tol=1e-13, use_cpp=False)["energy"]
        self.assertLess(abs(e_a - e_b), 1e-12)
        delta = 0.02
        diffs = []
        for u in (0.0, 0.2, 0.4):
            def energy(d: float) -> float:
                mod = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=u, layer_fields=(d, -d), n_up=3, n_down=3)
                return float(mod.exact_sector_ed(compute_gap=False, tol=1e-13)["energy"])

            e0 = energy(0.0)
            c1 = (energy(delta) + energy(-delta) - 2 * e0) / delta**2
            c2 = (energy(2 * delta) + energy(-2 * delta) - 2 * e0) / (2 * delta) ** 2
            chi_ed = -(4 * c1 - c2) / 3
            base = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.2, U=u, n_up=3, n_down=3)
            signs = np.array([1.0 if base.site_coords(s)[2] == 0 else -1.0 for s in range(8)])
            rs = fp.real_space_rpa(fp.multilayer_hubbard_one_body_matrix(base), u * np.eye(8), u * np.eye(8), n_occ=3)
            diffs.append(abs(chi_ed - 0.5 * float(np.real(signs @ rs["chi_spin"] @ signs))))
        self.assertLess(diffs[0], 2e-6)
        self.assertGreater(diffs[2] / diffs[1], 3.2)
        self.assertLess(diffs[2] / diffs[1], 5.0)

    def test_comparison_with_cluster_ed(self) -> None:
        model = MultilayerHubbardModel(2, 2, 2, t=1.0, t_perp=1.5, U=6.0, n_up=3, n_down=3)
        rep = fp.compare_rpa_with_cluster_ed(model, kT=KT, alpha_stoner_target=0.9, nk=16, nk_fs=8)
        self.assertFalse(rep["rpa_paramagnet_stable_at_model_interaction"])  # U = 6 t: weak coupling refuses
        self.assertTrue(rep["rpa_fixed_stoner"]["stable"])
        self.assertEqual([r["quantity"] for r in rep["comparison"]][0], "pairing symmetry")
        spin_rows = rep["comparison"][1:]
        self.assertTrue(all(r["agree"] for r in spin_rows))  # antiferromagnetic on rungs and in plane in both
        self.assertEqual(spin_rows[0]["rpa"], -1)
        self.assertEqual(len(rep["caveats"]), 3)
        json.dumps(rep)
        with self.assertRaises(ValueError):  # J_perp needs a declared origin
            fp.compare_rpa_with_cluster_ed(MultilayerHubbardModel(2, 2, 2, U=2.0, J_perp=0.3, n_up=3, n_down=3), kT=KT, nk=8, nk_fs=8, ed_result={})


def _folded_supercell(wtb: eq.WannierTightBinding, l: int) -> eq.WannierTightBinding:
    """Exact `l x l` enlargement of the unit cell: the same model with folded, crossing bands."""
    m = wtb.num_wann
    blocks = {}
    for r, h in zip(wtb.r_vectors, wtb.h_r_meV):
        for i in range(l):
            for j in range(l):
                ti, tj = i + int(r[0]), j + int(r[1])
                key = (ti // l, tj // l, 0)
                blk = blocks.setdefault(key, np.zeros((l * l * m, l * l * m), dtype=np.complex128))
                c0, c1 = (i * l + j) * m, ((ti % l) * l + (tj % l)) * m
                blk[c0 : c0 + m, c1 : c1 + m] += h
    keys = sorted(blocks)
    return eq.WannierTightBinding(
        num_wann=l * l * m,
        r_vectors=np.array(keys),
        ndegen=np.ones(len(keys), dtype=np.int64),
        h_r_meV=np.array([blocks[k] for k in keys]),
        orbital_site_indices=list(range(l * l * m)),
        orbital_labels=[f"o{a}" for a in range(l * l * m)],
    )


class TestDensityOfStatesCheck(unittest.TestCase):
    """The Fermi-surface DOS must agree with the thermal DOS; a gross mismatch fails the certificate."""

    def test_ordinary_runs_are_consistent(self) -> None:
        res = fp.run_fluctuation_pairing(_bilayer(1.0, t_prime=0.0), kT=KT, density=1.8, hubbard_u=2.0, nk=32, nk_fs=16, energy_unit="t")
        cert = res.certificate
        self.assertLess(cert.dos_relative_mismatch, 0.1)
        self.assertTrue(cert.dos_consistent)
        self.assertTrue(cert.passed)
        self.assertIn("dos_consistent", cert.to_dict())
        self.assertGreater(cert.dos_thermal_per_spin, 0.0)

    def test_unresolved_band_crossings_fail_the_certificate(self) -> None:
        sup = _folded_supercell(_bilayer(1.0, t_prime=0.0), 2)
        clean = fp.run_fluctuation_pairing(_bilayer(1.0, t_prime=0.0), kT=KT, density=1.8, hubbard_u=2.0, nk=32, nk_fs=16, energy_unit="t")
        coarse = fp.run_fluctuation_pairing(sup, kT=KT, density=4 * 1.8, hubbard_u=2.0, nk=16, nk_fs=8, energy_unit="t")
        fine = fp.run_fluctuation_pairing(sup, kT=KT, density=4 * 1.8, hubbard_u=2.0, nk=16, nk_fs=16, energy_unit="t")
        # same model, so the Stoner factor is identical; only the Fermi-surface discretization differs
        self.assertAlmostEqual(coarse.rpa.alpha_spin, clean.rpa.alpha_spin, places=9)
        self.assertGreater(coarse.certificate.dos_relative_mismatch, 0.5)
        self.assertFalse(coarse.certificate.passed)
        self.assertTrue(any("certificate fails" in w for w in coarse.certificate.warnings))
        self.assertGreater(coarse.solution.eigenvalues[0] / clean.solution.eigenvalues[0], 1.5)  # the wrong answer it guards against
        self.assertLess(fine.certificate.dos_relative_mismatch, 0.05)
        self.assertTrue(fine.certificate.passed)
        self.assertAlmostEqual(fine.solution.eigenvalues[0] / clean.solution.eigenvalues[0], 1.0, delta=0.03)

    def test_thresholds_are_adjustable(self) -> None:
        sup = _folded_supercell(_bilayer(1.0, t_prime=0.0), 2)
        loose = fp.run_fluctuation_pairing(sup, kT=KT, density=4 * 1.8, hubbard_u=2.0, nk=16, nk_fs=8, energy_unit="t", dos_tolerance=5.0, dos_failure_tolerance=5.0)
        self.assertTrue(loose.certificate.dos_consistent)
        self.assertFalse(any("thermal DOS" in w for w in loose.certificate.warnings))


class TestCrossCheckRegistration(unittest.TestCase):
    def test_suite_is_registered_and_passes(self) -> None:
        names = [s["suite"] for s in eq.list_cross_check_suites()]
        # The total suite count is pinned in tests/test_cross_check.py; here only check this suite is registered once.
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("fluctuation_pairing_rpa", names)
        report = eq.verify_cross_methods("rpa")
        self.assertTrue(report.all_passed, report.format_table())


if __name__ == "__main__":
    unittest.main()
