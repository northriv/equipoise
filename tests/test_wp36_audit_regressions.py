# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
WP36 (v0.15.0) & WP16-19 Regression Tests
=========================================
Generalized, multi-parameter and pure-Python-compatible regression tests for:
  - WP16-19 (`rixs_raman`, `mps_dynamics`): Fleury-Loudon circular polarization conjugation & FDT,
    RIXS UCL intermediate-bandwidth warning, zero-T dynamics energy-scale invariance & vacancy compaction,
    anisotropic Kitaev/g-tensor model handoff.
  - WP36 (`cce`, `sse_qmc`, `tj_model`, `vapor_growth`, `melt_growth`, `analytic_continuation`, `lab`):
    CCE 2-spin off-axis pair-factor division, SSE classical staggered signs & entropy uncertainty,
    degenerate t-J ground-state averaging, and Padé adaptive convergence.
"""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

import equipoise as eq
from equipoise import analytic_continuation as ac
from equipoise import cce as cce_mod
from equipoise import mps_dynamics as mdyn
from equipoise import rixs_raman as rr
from equipoise import resonance as res_mod
from equipoise import sse_qmc as sse
from equipoise.abinitio import CrystalSite, CrystalStructure
from equipoise.cross_check import within
from equipoise.verification import worst
from equipoise.jkgamma import JKGammaJ3Honeycomb
from equipoise.plateaus import FrustratedSpin2DModel
from equipoise.tj_model import TJLatticeModel, compute_tj_dynamical_response


class TestWP36AuditRegressions(unittest.TestCase):
    def test_wp16_raman_circular_polarization_fdt_and_ucl_warning(self) -> None:
        # definition: circular RL/LR Raman in a magnetic field satisfies chi''_R(w) >= 0 for w > 0 at T -> 0
        sp_tri = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, boundary="torus", J=1.0, hz=0.4)
        w = np.linspace(0.2, 4.0, 39)
        r_rl = rr.compute_magnetic_raman(sp_tri, omegas_meV=w, polarization="RL", method="exact_lehmann", temperature_K=0.05)
        r_lr = rr.compute_magnetic_raman(sp_tri, omegas_meV=w, polarization="LR", method="exact_lehmann", temperature_K=0.05)
        self.assertTrue(np.all(np.asarray(r_rl.raman_susceptibility_imag_per_meV) >= -1.0e-10))
        self.assertTrue(np.all(np.asarray(r_lr.raman_susceptibility_imag_per_meV) >= -1.0e-10))

        # definition: [111]-field J-K-Gamma cluster breaks time-reversal -> circular RL != LR
        sp_jkg = eq.SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, boundary="torus", J=0.3, K=-1.5, Gamma=0.4, h111=0.6)
        w_jkg = np.linspace(0.2, 5.0, 25)
        jkg_rl = rr.compute_magnetic_raman(sp_jkg, omegas_meV=w_jkg, polarization="RL", method="exact_lehmann", temperature_K=0.05)
        jkg_lr = rr.compute_magnetic_raman(sp_jkg, omegas_meV=w_jkg, polarization="LR", method="exact_lehmann", temperature_K=0.05)
        diff_rl_lr = float(worst(np.abs(np.asarray(jkg_rl.intensity_per_site) - np.asarray(jkg_lr.intensity_per_site))))
        self.assertGreater(diff_rl_lr, 1.0e-3)

        # analytic: uniform 1000x energy-unit rescaling leaves dimensionless intensity*scale invariant in chebyshev_mps
        # The Fleury-Loudon operator does not commute with H on this cluster (X2-11) and its ground state is unique:
        # on the 2x2 torus the ground state is a doublet, and the intensity depends on the member that the solver finds.
        scale = 1000.0
        w_ch = np.linspace(0.2, 3.0, 29)
        sp_c1 = eq.SpinModelSpec(family="triangular_2d", l1=3, l2=2, boundary="cylinder", J=1.0)
        sp_c2 = eq.SpinModelSpec(family="triangular_2d", l1=3, l2=2, boundary="cylinder", J=scale)
        rc1 = rr.compute_magnetic_raman(
            sp_c1, omegas_meV=w_ch, polarization="xx", method="camps_chebyshev",
            eta_broadening_meV=0.25, chi_gs=12, chi_dyn=16, n_cheb=40,
        )
        rc2 = rr.compute_magnetic_raman(
            sp_c2, omegas_meV=scale * w_ch, polarization="xx", method="camps_chebyshev",
            eta_broadening_meV=scale * 0.25, chi_gs=12, chi_dyn=16, n_cheb=40,
        )
        # analytic: Fleury-Loudon R ~ J S_i.S_j so I(w) = |<n|R|0>|^2 delta(w - E_n) scales as J^2 / J = J
        i1 = np.asarray(rc1.intensity_per_site, dtype=np.float64)
        i2 = np.asarray(rc2.intensity_per_site, dtype=np.float64) / scale
        self.assertGreater(float(worst(np.abs(i1))), 1.0e-3)
        self.assertTrue(within(float(worst(np.abs(i1 - i2))) / float(worst(np.abs(i1))), 1.0e-2))

        # definition: UCL outside fast-collision regime (gamma_core < 3 * W_int) must emit UserWarning
        sp_ring = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=2.0)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            res_ucl = rr.compute_rixs_spectrum(
                sp_ring,
                q_vectors=np.array([[math.pi]]),
                omega_loss_meV=np.linspace(0.0, 5.0, 21),
                gamma_core_meV=1.0,
                method="ucl_ed",
            )
        self.assertTrue(any(issubclass(x.category, UserWarning) for x in wl))
        self.assertFalse(bool(res_ucl.audit.get("ucl_asymptotic_regime", True)))

    def test_wp18_mps_dynamics_scale_invariance_and_model_handoff(self) -> None:
        # scaling invariance: multiplying J by 100x scales mean spectral frequency by 100x
        means = []
        for j_val in (0.05, 5.0):
            sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=j_val)
            res = mdyn.run_zero_t_mps_dynamical_structure_factor(
                sp, q_vectors=np.array([[math.pi]]), method="exact_lanczos_ed"
            )
            w = np.asarray(res.omegas_meV, dtype=np.float64)
            s = np.asarray(res.sqw_total[0], dtype=np.float64)
            m0 = float(np.trapezoid(s, w))
            m1 = float(np.trapezoid(w * s, w)) / m0
            means.append(m1 / j_val)
        self.assertTrue(within(abs(means[0] - means[1]) / means[0], 2.0e-2))

        # model handoff: JKGammaJ3Honeycomb anisotropic Kx,Ky,Kz and FrustratedSpin2DModel g_tensor preserved
        m_hc = JKGammaJ3Honeycomb(2, 2, J=0.0, Kx=-1.0, Ky=-2.0, Kz=-3.5, bc_x="periodic", bc_y="periodic")
        sp_hc = mdyn._coerce_spin_half_spec(m_hc)
        self.assertAlmostEqual(float(sp_hc.Kx), -1.0)
        self.assertAlmostEqual(float(sp_hc.Ky), -2.0)
        self.assertAlmostEqual(float(sp_hc.Kz), -3.5)

        m_tri = FrustratedSpin2DModel("triangular_2d", l1=2, l2=2, J=1.0, B_field=(0.0, 0.0, 0.5), g_tensor=np.diag([2.0, 2.0, 2.5]))
        sp_tri = mdyn._coerce_spin_half_spec(m_tri)
        self.assertTrue(np.allclose(sp_tri.resolved_g_tensor(), np.diag([2.0, 2.0, 2.5])))
        self.assertTrue(np.allclose(sp_tri.resolved_b_cubic(), (0.0, 0.0, 0.5)))

    def test_wp36_cce2_offaxis_pair_division_python(self) -> None:
        # exact 2-spin off-axis CCE-2 must match full 8D Hahn echo and differ from L_CCE2 * L_CCE1
        lat = np.diag([40.0, 40.0, 40.0])
        pts = [(2.1, 1.3, 1.7), (-1.4, 2.2, -1.1)]
        sites = [CrystalSite(i, f"C{i}", "C", tuple(np.array(p) / 40.0), p) for i, p in enumerate(pts)]
        sp = cce_mod.CCESpec(
            structure_or_cif=CrystalStructure(lat, sites),
            center_cart_A=(0.0, 0.0, 0.0),
            bath_radius_A=10.0,
            pair_cutoff_A=10.0,
            triple_cutoff_A=0.0,
            order=2,
            qubit_ms=(0.0, -1.0),
            g_electron=2.0028,
            quantization_axis=(0.0, 0.0, 1.0),
            b_ext_T=(0.0, 0.0, 0.05),
            abundance_overrides={"13C": 1.0},
        )
        t = np.linspace(0.0, 1.5, 9)
        r = cce_mod.evaluate_cce_realization(sp, t, realization_seed=1, use_cpp=False)
        l1 = np.asarray(r["coherence_cce1"])
        l2 = np.asarray(r["coherence_cce2"])

        # ref: independent exact 8D coupled qubit + 2-off-axis-13C density-matrix Hahn echo (0.05 T)
        mu0_4pi = 1.0e-7
        mu_b_si = 9.2740100783e-24
        h_si = 6.62607015e-34
        gam_13c = res_mod.NUCLEAR_ISOTOPES["13C"].gamma_MHz_per_T
        b_z = 0.05
        sx = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.complex128)
        sy = np.array([[0.0, -0.5j], [0.5j, 0.0]], dtype=np.complex128)
        sz = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
        id2 = np.eye(2, dtype=np.complex128)
        sz_q = np.diag([0.0, -1.0]).astype(np.complex128)
        def _k3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
            return np.kron(np.kron(a, b), c)
        h_8d = np.zeros((8, 8), dtype=np.complex128)
        r_vecs = [np.asarray(p, dtype=np.float64) * 1.0e-10 for p in pts]
        for idx_n, rv in enumerate(r_vecs):
            rn = float(np.linalg.norm(rv))
            uh = rv / rn
            pref = mu0_4pi * 2.0028 * mu_b_si * (gam_13c * 1.0e6) / (rn ** 3)
            a_vec = pref * (3.0 * uh[2] * uh - np.array([0.0, 0.0, 1.0]))
            ops_n = [id2, id2, id2]
            ops_n[1 + idx_n] = a_vec[0] * sx + a_vec[1] * sy + a_vec[2] * sz
            h_8d += _k3(sz_q, ops_n[1], ops_n[2])
            ops_z = [id2, id2, id2]
            ops_z[1 + idx_n] = -(gam_13c * 1.0e6 * b_z) * sz
            h_8d += _k3(id2, ops_z[1], ops_z[2])
        d_vec = r_vecs[1] - r_vecs[0]
        dn = float(np.linalg.norm(d_vec))
        ud = d_vec / dn
        pref_nn = mu0_4pi * h_si * ((gam_13c * 1.0e6) ** 2) / (dn ** 3)
        for ia, sa in enumerate((sx, sy, sz)):
            for ib, sb in enumerate((sx, sy, sz)):
                c_ab = pref_nn * ((1.0 if ia == ib else 0.0) - 3.0 * ud[ia] * ud[ib])
                if abs(c_ab) > 0.0:
                    h_8d += c_ab * _k3(id2, sa, sb)
        rho_coh = _k3(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128), id2 / 2.0, id2 / 2.0)
        pi_x = _k3(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), id2, id2)
        sig_rd = _k3(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128), id2, id2)
        ev_8, vec_8 = np.linalg.eigh(h_8d)
        l_8d = np.empty(t.size, dtype=np.complex128)
        for it, tm in enumerate(t):
            u_t = (vec_8 * np.exp(-1.0j * math.pi * ev_8 * (tm * 1.0e-3))) @ vec_8.conj().T
            u_ec = pi_x @ u_t @ pi_x @ u_t
            l_8d[it] = np.conj(np.trace(sig_rd @ (u_ec @ rho_coh @ u_ec.conj().T)))

        # ref: exact 8D coupled density-matrix Hahn echo
        self.assertTrue(within(float(worst(np.abs(l2 - l_8d))), 1.0e-9))
        # Negative control: dropping L1 division (multiplying back by L1) must fail cleanly
        self.assertGreater(float(worst(np.abs(1.0 - l1))), 0.05)
        self.assertGreater(float(worst(np.abs(l2 * l1 - l_8d))), 0.05)

    def test_wp36_pade_auto_open_chain_and_tj_degeneracy(self) -> None:
        # analytic: 8-site open tight-binding chain end Green's function via default adaptive Pade
        L = 8
        w = np.linspace(-4.0, 4.0, 401)
        wn = math.pi * 0.05 * (2 * np.arange(64) + 1)
        k = math.pi * np.arange(1, L + 1) / (L + 1)
        g_fn = lambda z: (2.0 / (L + 1) * np.sin(k) ** 2 / (z[:, None] + 2.0 * np.cos(k))).sum(1)
        r_p = ac.continue_pade(wn, g_fn(1j * wn), w, eta_meV=0.1)
        y_ex = -g_fn(w + 0.1j).imag
        rel_l1 = float(np.sum(np.abs(math.pi * r_p.spectral_density - y_ex)) / np.sum(y_ex))
        self.assertLess(rel_l1, 0.03)

        # symmetry: 2x2 open t-J cluster with 1 hole has 2 degenerate ground states -> q=(pi,0) == q=(0,pi)
        m_tj = TJLatticeModel(2, 2, bc_x="open", bc_y="open", t=1.0, J=0.7, n_up=2, n_down=1)
        w_tj = np.linspace(-5.0, 3.0, 161)
        r_x = compute_tj_dynamical_response(m_tj, [(math.pi, 0.0)], w_tj, channel="electron_removal", eta_meV=0.15, seed=42)
        r_y = compute_tj_dynamical_response(m_tj, [(0.0, math.pi)], w_tj, channel="electron_removal", eta_meV=0.15, seed=42)
        self.assertEqual(int(r_x["gs_degeneracy"]), 2)
        self.assertTrue(np.allclose(r_x["spectral_function"], r_y["spectral_function"], atol=1.0e-6))

    def test_wp36_sse_staggered_signs_and_dw16_relative_kitaev_tol(self) -> None:
        # ref: pure-Python SSE staggered S_zz on 8-site alternating FM/AFM ring (-1, +0.8) vs exact dense ED
        n_ring = 8
        bonds = [(i, (i + 1) % n_ring, (-1.0 if i % 2 == 0 else 0.8) * np.eye(3)) for i in range(n_ring)]
        g = eq.CrystalSpinGraph(n_ring, bonds)
        r_sse = sse.run_sse_thermodynamics(g.to_spec(), [3.0], use_cpp=False, n_therm=400, n_sweeps=2400, n_bins=12, seed=7)
        # Independent exact dense ED for the 8-site alternating FM/AFM ring at T = 3.0 K (dim = 256)
        kb_mev_per_k = 8.617333262e-2
        beta = 1.0 / (kb_mev_per_k * 3.0)
        dim = 1 << n_ring
        h_ed = np.zeros((dim, dim), dtype=np.float64)
        sz_site = np.array([[(0.5 if ((st >> s) & 1) == 0 else -0.5) for st in range(dim)] for s in range(n_ring)], dtype=np.float64)
        for i, j, jmat in bonds:
            jv = float(jmat[0, 0])
            h_ed[np.arange(dim), np.arange(dim)] += jv * sz_site[i] * sz_site[j]
            mask = (1 << i) | (1 << j)
            for st in range(dim):
                if ((st >> i) & 1) != ((st >> j) & 1):
                    h_ed[st ^ mask, st] += 0.5 * jv
        ev, vec = np.linalg.eigh(h_ed)
        w_boltz = np.exp(-beta * (ev - ev[0]))
        w_boltz /= np.sum(w_boltz)
        # analytic: unfrustrated classical Ising ground-state signs for (-1, +0.8) alternating 8-ring
        signs_true = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0], dtype=np.float64)
        m_stag_diag = np.sum(signs_true[:, None] * sz_site, axis=0)
        s_stag_ed = float(np.sum(w_boltz * np.sum((vec ** 2) * (m_stag_diag[:, None] ** 2), axis=0)) / n_ring)
        # Negative control: naive alternating [+1, -1, +1, -1, ...] gives a different structure factor
        signs_alt = np.array([1.0 if (k % 2 == 0) else -1.0 for k in range(n_ring)], dtype=np.float64)
        m_alt_diag = np.sum(signs_alt[:, None] * sz_site, axis=0)
        s_alt_ed = float(np.sum(w_boltz * np.sum((vec ** 2) * (m_alt_diag[:, None] ** 2), axis=0)) / n_ring)
        val_sse = float(r_sse.staggered_structure_factor_zz[0])
        err_sse = max(1.0e-4, float(r_sse.staggered_structure_factor_err[0]))
        self.assertTrue(within(abs(val_sse - s_stag_ed), 4.0 * err_sse))
        self.assertGreater(abs(s_stag_ed - s_alt_ed), 4.0 * err_sse)

        # DW-16: 2e-15 floating-point J roundoff on a pure Kitaev torus must not disqualify free_majorana
        m_k = JKGammaJ3Honeycomb(2, 2, J=2.0e-15, K=-1.0, bc_x="periodic", bc_y="periodic")
        res_m = m_k.zero_field_majorana_ground_state()
        self.assertTrue(math.isfinite(float(res_m["energy"])))


if __name__ == "__main__":
    unittest.main()
