# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification tests for:
  1. Gap eigenvector warm-starting (`initial_gap`) & cross-temperature Matsubara interpolation
     in `solve_flex_gap`, `solve_linearized_eliashberg`, and `scan_flex_parameter_stm` (C++20 & Python),
     including symmetry-crossover immunity (`s_+- <-> d_{x^2-y^2}`);
  2. Bosonic-frequency chunked streaming (`streamed_dynamic_vertices` & `run_linearized_eliashberg`),
     0-ULP C++20 `tau`-ring-buffer GEMM thread invariance, and 8-orbital 4-layer two-orbital stack (`32x32, M=48`)
     bounded-memory execution;
  3. Fixed-energy-cutoff (`Omega_cut` constant, `n_freq(T) ~ 1/T`) pairing instability root-finding
     (`find_pairing_instability_temperature`) across both `"eliashberg"` and `"flex"` with causality-
     preserving `Sigma(k, i w_n)` interpolation and Stoner-first guardrail detection.
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_REPO_ROOT, "cpp"), os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise import (
    fluctuation_dynamic as fd,
    fluctuation_eliashberg as fe,
    fluctuation_flex as ff,
    fluctuation_flex_gap as fg,
    fluctuation_flex_hf as fh,
    fluctuation_instability as fi,
    fluctuation_pairing as fp,
    verification,
)

try:
    import equipoise_cpp as _cpp  # type: ignore[import-not-found]
except Exception:
    _cpp = None


def _make_toy_multiorbital_stack(
    n_layers: int, U: float = 1.15, J_hund: float = 0.184
) -> tuple[eq.WannierTightBinding, fp.InteractionKernel]:
    m = 2 * n_layers
    h0 = np.zeros((m, m))
    hx = np.zeros((m, m))
    hy = np.zeros((m, m))
    for l in range(n_layers):
        ix, iz = 2 * l, 2 * l + 1
        h0[ix, ix], h0[iz, iz] = 0.60, 0.30
        hx[ix, ix], hy[ix, ix] = -0.50, -0.50
        hx[iz, iz], hy[iz, iz] = -0.15, -0.15
        hx[ix, iz] = hx[iz, ix] = 0.20
        hy[ix, iz] = hy[iz, ix] = -0.20
    for l in range(n_layers - 1):
        v_perp = -0.45
        h0[2 * l + 1, 2 * (l + 1) + 1] = h0[2 * (l + 1) + 1, 2 * l + 1] = v_perp
    blocks = {(0, 0, 0): h0, (1, 0, 0): hx, (-1, 0, 0): hx.T, (0, 1, 0): hy, (0, -1, 0): hy.T}
    r_list = sorted(blocks)
    sites = [l for l in range(n_layers) for _ in range(2)]
    labels = [f"L{l}_{o}" for l in range(n_layers) for o in ("a", "b")]
    wtb = eq.WannierTightBinding(
        num_wann=m,
        r_vectors=np.array(r_list),
        ndegen=np.ones(len(r_list), dtype=np.int64),
        h_r_meV=np.array([blocks[r] for r in r_list], dtype=np.complex128),
        orbital_site_indices=sites,
        orbital_labels=labels,
    )
    return wtb, fp.kanamori_kernel(sites, U=U, J_hund=J_hund)


class TestFluctuationStreamingWarmStartAndInstability(unittest.TestCase):
    def test_gap_warm_start_speedup_cross_grid_interpolation_and_symmetry_crossover(self) -> None:
        # 1. FLEX gap warm-start across different (kT, n_freq) grids (C++20 & Python)
        wtb = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=0.85)
        kern = fp.hubbard_kernel([0, 1], 2.4)
        fr_hi = ff.run_flex(wtb, kern, kT=0.09, density=1.7, nk=16, n_freq=24, tol=1.0e-5)
        g_hi = fg.solve_flex_gap(fr_hi, channel="singlet", vertex="dynamic", n_eig=2, tol=1.0e-6)

        fr_lo = ff.run_flex(
            wtb,
            kern,
            kT=0.06,
            density=1.7,
            nk=16,
            n_freq=36,
            tol=1.0e-5,
            initial_sigma=fi.interpolate_flex_sigma_matsubara(fr_hi, target_kT=0.06, target_n_freq=36),
            initial_mu=fr_hi.mu,
        )
        for use_cpp in (True, False):
            g_cold = fg.solve_flex_gap(fr_lo, channel="singlet", vertex="dynamic", n_eig=1, tol=1.0e-6, seed=7, use_cpp=use_cpp)
            g_warm = fg.solve_flex_gap(
                fr_lo,
                channel="singlet",
                vertex="dynamic",
                n_eig=1,
                tol=1.0e-6,
                seed=7,
                initial_gap=g_hi,
                initial_gap_kT=0.09,
                use_cpp=use_cpp,
            )
            self.assertFalse(g_cold.warm_started)
            self.assertTrue(g_warm.warm_started)
            self.assertLess(g_warm.iterations, g_cold.iterations)
            self.assertAlmostEqual(float(g_warm.eigenvalues[0]), float(g_cold.eigenvalues[0]), places=4)

        # 2. Symmetry-crossover immunity: warm-starting a d-wave (t_perp=0.1) bilayer from an s_+- (t_perp=1.2) gap
        #    still recovers the true leading d-wave eigenvalue thanks to `warm_start_noise`!
        wtb_spm = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=1.2)
        wtb_dw = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=0.1)
        fr_spm = ff.run_flex(wtb_spm, kern, kT=0.08, density=1.7, nk=16, n_freq=24, tol=1.0e-5)
        g_spm = fg.solve_flex_gap(fr_spm, n_eig=1, tol=1.0e-6)
        fr_dw = ff.run_flex(wtb_dw, kern, kT=0.08, density=1.7, nk=16, n_freq=24, tol=1.0e-5)
        g_dw_ref = fg.solve_flex_gap(fr_dw, n_eig=1, tol=1.0e-6, seed=11)
        g_dw_cross = fg.solve_flex_gap(fr_dw, n_eig=1, tol=1.0e-6, seed=11, initial_gap=g_spm, warm_start_noise=0.05)
        self.assertAlmostEqual(float(g_dw_cross.eigenvalues[0]), float(g_dw_ref.eigenvalues[0]), places=4)

        # 3. Eliashberg Lanczos warm-start across shifted `(kT, n_matsubara)` grids
        ns1 = fp.normal_state(wtb, nk=20, kT=0.08, density=1.7)
        el1 = fe.run_linearized_eliashberg(ns1, fp.hubbard_kernel([0, 1], 1.9), n_matsubara=16, nk_fs=16, solve_comparison_variants=False)
        ns2 = fp.normal_state(wtb, nk=20, kT=0.055, density=1.7)
        for use_cpp in (True, False):
            el_cold = fe.run_linearized_eliashberg(
                ns2, fp.hubbard_kernel([0, 1], 1.9), n_matsubara=24, nk_fs=16, solve_comparison_variants=False, use_cpp=use_cpp
            )
            el_warm = fe.run_linearized_eliashberg(
                ns2,
                fp.hubbard_kernel([0, 1], 1.9),
                n_matsubara=24,
                nk_fs=16,
                initial_gap=el1["solution"],
                initial_gap_kT=0.08,
                solve_comparison_variants=False,
                use_cpp=use_cpp,
            )
            self.assertTrue(el_warm["solution"].warm_started)
            self.assertLess(el_warm["solution"].iterations, el_cold["solution"].iterations)
            self.assertAlmostEqual(el_warm["eigenvalues"][0], el_cold["eigenvalues"][0], places=7)

        # 4. `scan_flex_parameter_stm` neighbor gap warm-starting (C++20 & Python)
        sc_cpp = ff.scan_flex_parameter_stm(
            wtb, kern, "interaction_scale", [0.85, 0.92, 1.0], kT=0.08, density=1.7, nk=12, n_freq=16, solve_gap=True, gap_n_eig=1, use_cpp=True
        )
        sc_py = ff.scan_flex_parameter_stm(
            wtb, kern, "interaction_scale", [0.85, 0.92, 1.0], kT=0.08, density=1.7, nk=12, n_freq=16, solve_gap=True, gap_n_eig=1, use_cpp=False
        )
        self.assertTrue(any(bool(p.get("gap_warm_started")) for p in sc_py["points"]))
        for pc, pp in zip(sc_cpp["points"], sc_py["points"]):
            self.assertIn("gap_iterations", pc)
            self.assertAlmostEqual(float(pc["gap_eigenvalues"][0]), float(pp["gap_eigenvalues"][0]), places=3)

    def test_bosonic_frequency_chunked_streaming_exactness_zero_ulp_and_8orb_stack(self) -> None:
        # 1. Exact parity between 1-chunk (unstreamed) and 5-chunk streamed dynamic Eliashberg (C++ & Py)
        wtb4, kern4 = _make_toy_multiorbital_stack(2, U=1.15, J_hund=0.184)
        ns4 = fp.normal_state(wtb4, nk=16, kT=0.05, density=3.0)
        # Without the C++ kernels use_cpp=True falls back to the same Python path, so run that once.
        for use_cpp in (True, False) if fp._try_load_rpa_cpp() is not None else (False,):
            ref_1 = fe.run_linearized_eliashberg(
                ns4, kern4, n_matsubara=10, nk_fs=12, force_chunk_size=20, solve_comparison_variants=False, use_cpp=use_cpp
            )
            chk_5 = fe.run_linearized_eliashberg(
                ns4, kern4, n_matsubara=10, nk_fs=12, force_chunk_size=4, solve_comparison_variants=False, use_cpp=use_cpp
            )
            self.assertEqual(ref_1["dynamic_audit"]["n_chunks"], 1)
            self.assertEqual(chk_5["dynamic_audit"]["n_chunks"], 5)
            self.assertTrue(chk_5["dynamic_audit"]["streamed"])
            np.testing.assert_allclose(chk_5["eigenvalues"], ref_1["eigenvalues"], atol=1.0e-12, rtol=1.0e-12)
            np.testing.assert_allclose(chk_5["solution"].z, ref_1["solution"].z, atol=1.0e-12, rtol=1.0e-12)
            self.assertAlmostEqual(
                chk_5["dynamic_audit"]["sum_rule_rel"], ref_1["dynamic_audit"]["sum_rule_rel"], places=12
            )
            self.assertAlmostEqual(
                chk_5["dynamic_audit"]["tail_rel"], ref_1["dynamic_audit"]["tail_rel"], places=12
            )
            self.assertAlmostEqual(
                chk_5["critical_spin_mode"]["gamma"], ref_1["critical_spin_mode"]["gamma"], places=12
            )

        # 2. 0-ULP thread-count invariance of C++20 `tau`-ring-buffer BLAS3 GEMM `matsubara_bare_susceptibility`
        if _cpp is not None and hasattr(_cpp, "set_max_threads"):
            prev_th = int(_cpp.get_max_threads()) if hasattr(_cpp, "get_max_threads") else 0
            try:
                _cpp.set_max_threads(1)
                d1 = fd.matsubara_bare_susceptibility(ns4, kern4.pairs, n_matsubara=12, method="fft", use_cpp=True)
                _cpp.set_max_threads(4)
                d4 = fd.matsubara_bare_susceptibility(ns4, kern4.pairs, n_matsubara=12, method="fft", use_cpp=True)
                np.testing.assert_array_equal(d1.x0, d4.x0)
            finally:
                _cpp.set_max_threads(prev_th)

        # 3. 8-orbital 4-layer two-orbital stack (`P = 16`, `32x32`, `M = 48` -> `n_boson = 96`, unstreamed X0 = 402.7 MB):
        #    Stoner-unstable U=1.30 aborts immediately (`stoner_unstable`) without OOM or higher-frequency chunks.
        #    The paramagnetic stream of the same stack is the next test.
        wtb8_u, kern8_u = _make_toy_multiorbital_stack(4, U=1.30, J_hund=0.208)
        ns8 = fp.normal_state(wtb8_u, nk=32, kT=0.05, density=6.0)
        with self.assertRaises(fp.FluctuationPairingRefusal) as ctx8:
            fe.run_linearized_eliashberg(ns8, kern8_u, n_matsubara=48, nk_fs=20, max_chunk_bytes=64.0e6, solve_comparison_variants=False)
        self.assertEqual(ctx8.exception.structured["reason"], "stoner_unstable")

    # The paramagnetic stream of the 8-orbital stack takes 48-83 min in the pure-Python CI jobs and about
    # 30 s in the Linux C++ one. Streaming parity against the unstreamed path is checked in pure Python by
    # part 1 of the test above, on the 4-orbital stack.
    @unittest.skipUnless(fp._try_load_rpa_cpp() is not None, "needs the C++ RPA kernels: about an hour in pure Python")
    def test_8orb_paramagnetic_stack_streams_in_bounded_memory_chunks(self) -> None:
        # 8-orbital 4-layer two-orbital stack at U=0.80 (paramagnetic) streams cleanly across `>= 6`
        # bounded-memory chunks (`max_chunk_bytes = 64 MB`, unstreamed X0 = 402.7 MB).
        wtb8, kern8_p = _make_toy_multiorbital_stack(4, U=0.80, J_hund=0.128)
        ns8 = fp.normal_state(wtb8, nk=32, kT=0.05, density=6.0)
        el8 = fe.run_linearized_eliashberg(
            ns8,
            kern8_p,
            n_matsubara=48,
            nk_fs=20,
            max_chunk_bytes=64.0e6,
            solve_comparison_variants=False,
        )
        self.assertGreaterEqual(el8["dynamic_audit"]["n_chunks"], 6)
        self.assertTrue(el8["dynamic_audit"]["passed"])
        self.assertGreater(el8["eigenvalues"][0], 0.0)
        self.assertTrue(el8["tc_claim_refused"])

    def test_filon_route_chunk_parity_thread_invariance_and_eliashberg_agreement(self) -> None:
        wtb4, kern4 = _make_toy_multiorbital_stack(2, U=1.15, J_hund=0.184)
        ns4 = fp.normal_state(wtb4, nk=16, kT=0.05, density=3.0)
        cpp_filon = _cpp is not None and "filon" in getattr(_cpp, "MATSUBARA_BARE_METHODS", ())
        common = dict(n_matsubara=10, nk_fs=12, solve_comparison_variants=False)

        # 1. 1-chunk vs 5-chunk streaming with the global filon nodes (C++ & Py)
        for use_cpp in (True, False) if cpp_filon else (False,):
            ref_1 = fe.run_linearized_eliashberg(ns4, kern4, dynamic_method="filon", force_chunk_size=20, use_cpp=use_cpp, **common)
            chk_5 = fe.run_linearized_eliashberg(ns4, kern4, dynamic_method="filon", force_chunk_size=4, use_cpp=use_cpp, **common)
            self.assertEqual(ref_1["dynamic_audit"]["n_chunks"], 1)
            self.assertEqual(chk_5["dynamic_audit"]["n_chunks"], 5)
            np.testing.assert_allclose(chk_5["eigenvalues"], ref_1["eigenvalues"], atol=1.0e-12, rtol=1.0e-12)
            np.testing.assert_allclose(chk_5["solution"].z, ref_1["solution"].z, atol=1.0e-12, rtol=1.0e-12)
            self.assertAlmostEqual(chk_5["dynamic_audit"]["sum_rule_rel"], ref_1["dynamic_audit"]["sum_rule_rel"], places=12)
            self.assertAlmostEqual(chk_5["dynamic_audit"]["tail_rel"], ref_1["dynamic_audit"]["tail_rel"], places=12)
            self.assertAlmostEqual(chk_5["critical_spin_mode"]["gamma"], ref_1["critical_spin_mode"]["gamma"], places=12)

        # 2. 0-ULP thread-count invariance of the C++20 filon contraction
        if cpp_filon and hasattr(_cpp, "set_max_threads"):
            prev_th = int(_cpp.get_max_threads()) if hasattr(_cpp, "get_max_threads") else 0
            try:
                _cpp.set_max_threads(1)
                d1 = fd.matsubara_bare_susceptibility(ns4, kern4.pairs, n_matsubara=12, method="filon", use_cpp=True)
                _cpp.set_max_threads(4)
                d4 = fd.matsubara_bare_susceptibility(ns4, kern4.pairs, n_matsubara=12, method="filon", use_cpp=True)
                self.assertEqual(d1.tau_quadrature["backend"], "cpp")
                np.testing.assert_array_equal(d1.x0, d4.x0)
            finally:
                _cpp.set_max_threads(prev_th)

        # 3. Eliashberg eigenvalues: filon reproduces the exact band sum; fft differs by its own tau error
        el = {m: fe.run_linearized_eliashberg(ns4, kern4, dynamic_method=m, **common) for m in ("direct", "filon", "fft")}
        lam_d, lam_f, lam_t = (np.asarray(el[m]["eigenvalues"][:2]) for m in ("direct", "filon", "fft"))
        # independent implementation (band sum); rtol 1e-9 leaves 10x for the 1e-10 X0 error carried
        # through the RPA vertices and the eigen-solve
        np.testing.assert_allclose(lam_f, lam_d, rtol=1.0e-9)
        self.assertLess(float(np.max(np.abs(lam_t - lam_f) / np.abs(lam_f))), 1.0e-2)
        self.assertLess(float(np.max(np.abs(lam_f - lam_d))), float(np.max(np.abs(lam_t - lam_d))))
        # negative control: the fft eigenvalues (second-order tau error) must fail the same comparison
        verification.assert_falsifiable(
            lambda lam: bool(np.all(np.abs(lam - lam_d) <= 1.0e-9 * np.abs(lam_d))),
            lam_f,
            lam_t,
            what="filon Eliashberg eigenvalues against the band sum at rtol 1e-9",
        )

    def test_fixed_cutoff_sigma_interpolation_and_pairing_instability_root_finder(self) -> None:
        # 1. Causality & exact Matsubara conjugate symmetry of `interpolate_flex_sigma_matsubara`
        wtb2 = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=0.85)
        kern2 = fp.hubbard_kernel([0, 1], 2.5)
        fr0 = ff.run_flex(wtb2, kern2, kT=0.08, density=1.7, nk=12, n_freq=20, tol=1.0e-5)
        sig_interp = fi.interpolate_flex_sigma_matsubara(fr0, target_kT=0.035, target_n_freq=48)
        self.assertEqual(sig_interp.shape, (96, 12, 12, 2, 2))
        # Exact conjugate symmetry Sigma(-i w_n) == Sigma(+i w_n)^dagger
        herm_err = float(np.max(np.abs(sig_interp[::-1] - np.conj(np.swapaxes(sig_interp, -1, -2)))))
        self.assertLessEqual(herm_err, 1.0e-15)
        # Causality Im Sigma_{nu nu}(i w_n > 0) <= 0 in band basis
        _, vec = np.linalg.eigh(fr0.state.h_k)
        band_pos = np.einsum("...an,w...ab,...bn->w...n", np.conj(vec), sig_interp[48:], vec)
        self.assertLessEqual(float(np.max(np.imag(band_pos))), 1.0e-12)

        # 2. Fixed-cutoff Eliashberg instability search (`status == "instability_found"`)
        #    Use a calibrated target_eigenvalue bracketed inside `[0.035, 0.12]` and verify independent root residual!
        ns_hi = fp.normal_state(wtb2, nk=24, kT=0.12, density=1.7)
        ns_lo = fp.normal_state(wtb2, nk=24, kT=0.04, density=1.7)
        kern_el = fp.hubbard_kernel([0, 1], 2.15)
        om_cut = 16.0
        lam_hi = fe.run_linearized_eliashberg(
            ns_hi, kern_el, n_matsubara=fi.matsubara_count_for_cutoff(0.12, om_cut), nk_fs=16, solve_comparison_variants=False
        )["eigenvalues"][0]
        lam_lo = fe.run_linearized_eliashberg(
            ns_lo, kern_el, n_matsubara=fi.matsubara_count_for_cutoff(0.04, om_cut), nk_fs=16, solve_comparison_variants=False
        )["eigenvalues"][0]
        self.assertGreater(lam_lo, lam_hi)
        targ_el = 0.5 * (lam_hi + lam_lo)

        res_el = fi.find_pairing_instability_temperature(
            wtb2,
            kern_el,
            kT_min=0.04,
            kT_max=0.12,
            density=1.7,
            solver="eliashberg",
            nk=24,
            nk_fs=16,
            target_eigenvalue=targ_el,
            omega_cutoff=om_cut,
            n_coarse_steps=4,
            kt_rel_tol=1.0e-2,
            lambda_abs_tol=1.5e-3,
            energy_unit="eV",
        )
        self.assertEqual(res_el.status, "instability_found")
        self.assertTrue(res_el.tc_claim_refused)
        assert res_el.approximation_instability_kT is not None
        assert res_el.approximation_instability_temperature_K is not None
        self.assertGreater(res_el.approximation_instability_kT, 0.04)
        self.assertLess(res_el.approximation_instability_kT, 0.12)
        # Verify n_freq scaled up as T decreased while keeping omega_cutoff >= om_cut
        stable_pts = [p for p in res_el.points if p.stable]
        self.assertGreater(stable_pts[-1].n_freq, stable_pts[0].n_freq)
        for pt in stable_pts:
            self.assertGreaterEqual(pt.omega_cutoff, om_cut - 1.0e-9)
        # Direct independent check at `approximation_instability_kT`
        kt_star = res_el.approximation_instability_kT
        ns_star = fp.normal_state(wtb2, nk=24, kT=kt_star, density=1.7)
        nf_star = fi.matsubara_count_for_cutoff(kt_star, om_cut)
        lam_star = fe.run_linearized_eliashberg(ns_star, kern_el, n_matsubara=nf_star, nk_fs=16, solve_comparison_variants=False)[
            "eigenvalues"
        ][0]
        self.assertLess(abs(lam_star - targ_el), 3.0e-3)

        # 3. Stoner-instability-first detection when bare RPA hits alpha_S >= 1 before target_eigenvalue
        res_st = fi.find_pairing_instability_temperature(
            wtb2,
            fp.hubbard_kernel([0, 1], 3.1),
            kT_min=0.04,
            kT_max=0.25,
            density=1.85,
            solver="eliashberg",
            nk=20,
            nk_fs=16,
            target_eigenvalue=5.0,
            omega_cutoff=14.0,
            n_coarse_steps=4,
            stoner_probe_steps=2,
        )
        self.assertEqual(res_st.status, "stoner_instability_first")
        self.assertIsNone(res_st.approximation_instability_kT)
        self.assertIsNotNone(res_st.stoner_boundary_bracket_kT)

        # 4. Self-consistent FLEX fixed-cutoff root-finding (`solver="flex"`) with Sigma + Gap warm-starting
        fr_a = ff.run_flex(wtb2, kern2, kT=0.14, density=1.7, nk=12, n_freq=fi.matsubara_count_for_cutoff(0.14, 14.0), tol=1.0e-4)
        fr_b = ff.run_flex(wtb2, kern2, kT=0.05, density=1.7, nk=12, n_freq=fi.matsubara_count_for_cutoff(0.05, 14.0), tol=1.0e-4)
        la = fg.run_flex_gap(fr_a, ns=fp.normal_state(wtb2, nk=12, kT=0.14, density=1.7), nk_fs=12)["solutions"]["dynamic"][
            "leading_fermi_surface_even"
        ]["eigenvalue"]
        lb = fg.run_flex_gap(fr_b, ns=fp.normal_state(wtb2, nk=12, kT=0.05, density=1.7), nk_fs=12)["solutions"]["dynamic"][
            "leading_fermi_surface_even"
        ]["eigenvalue"]
        self.assertGreater(lb, la)
        targ_fl = 0.5 * (la + lb)

        res_fl = fi.find_pairing_instability_temperature(
            wtb2,
            kern2,
            kT_min=0.05,
            kT_max=0.14,
            density=1.7,
            solver="flex",
            nk=12,
            nk_fs=12,
            target_eigenvalue=targ_fl,
            omega_cutoff=14.0,
            n_coarse_steps=3,
            kt_rel_tol=1.5e-2,
            lambda_abs_tol=2.0e-3,
            energy_unit="eV",
        )
        self.assertEqual(res_fl.status, "instability_found")
        self.assertTrue(res_fl.tc_claim_refused)
        self.assertTrue(any(p.warm_started_sigma for p in res_fl.points))
        self.assertTrue(any(p.warm_started_gap for p in res_fl.points))
        assert res_fl.approximation_instability_kT is not None
        self.assertGreater(res_fl.approximation_instability_kT, 0.05)
        self.assertLess(res_fl.approximation_instability_kT, 0.14)

    def test_flex_hf_cross_grid_warm_from_and_temperature_sweep(self) -> None:
        # Generic asymmetric 2-layer 4-orbital stack so Sigma^HF is non-zero in mode="relative"
        wtb_base, kern = _make_toy_multiorbital_stack(2, U=1.05, J_hund=0.16)
        h_r = np.array(wtb_base.h_r_meV, dtype=np.complex128, copy=True)
        idx0 = int(np.nonzero(np.all(np.asarray(wtb_base.r_vectors) == 0, axis=1))[0][0])
        h_r[idx0, 2, 2] += 0.12
        h_r[idx0, 3, 3] += 0.08
        wtb = eq.WannierTightBinding(
            num_wann=wtb_base.num_wann,
            r_vectors=wtb_base.r_vectors,
            ndegen=wtb_base.ndegen,
            h_r_meV=h_r,
            orbital_site_indices=wtb_base.orbital_site_indices,
            orbital_labels=wtb_base.orbital_labels,
        )
        dens = 3.0

        # 1. Cross-grid warm_from on run_flex_hartree_fock: (kT=0.10, n_freq=20) -> (kT=0.065, n_freq=32)
        backends = (True, False) if _cpp is not None else (False,)
        for use_cpp in backends:
            hf_hi = fh.run_flex_hartree_fock(
                wtb, kern, kT=0.10, density=dens, mode="relative", nk=8, n_freq=20,
                tol=1.0e-5, hf_tol=1.0e-5, diis_history=5, use_cpp=use_cpp,
            )
            self.assertTrue(hf_hi.converged)
            self.assertGreater(float(np.max(np.abs(hf_hi.sigma_static))), 1.0e-4)
            hf_cold = fh.run_flex_hartree_fock(
                wtb, kern, kT=0.065, density=dens, mode="relative", nk=8, n_freq=32,
                tol=1.0e-5, hf_tol=1.0e-5, diis_history=5, use_cpp=use_cpp,
            )
            hf_warm = fh.run_flex_hartree_fock(
                wtb, kern, kT=0.065, density=dens, mode="relative", nk=8, n_freq=32,
                tol=1.0e-5, hf_tol=1.0e-5, diis_history=5, warm_from=hf_hi, use_cpp=use_cpp,
            )
            self.assertTrue(hf_cold.converged)
            self.assertTrue(hf_warm.converged)
            self.assertTrue(hf_warm.warm_started)
            self.assertLess(hf_warm.iterations, hf_cold.iterations)
            self.assertLess(abs(hf_warm.flex.alpha_spin - hf_cold.flex.alpha_spin), 5.0e-5)
            self.assertLess(float(np.max(np.abs(hf_warm.sigma_static - hf_cold.sigma_static))), 1.0e-4)

        # 2. Fixed-cutoff warm-started FLEX+HF temperature sweep (`run_flex_temperature_sweep`)
        sweep_warm = eq.run_flex_temperature_sweep(
            wtb,
            kern,
            [0.06, 0.12, 0.085],
            density=dens,
            nk=8,
            n_freq_ref=20,
            hf_mode="relative",
            solve_gap=True,
            gap_n_eig=2,
            gap_max_iter=40,
            gap_tol=1.0e-5,
            nk_fs=12,
            warm_start=True,
            sort_descending=True,
            flex_tol=1.0e-5,
            hf_tol=1.0e-5,
            energy_unit="eV",
            use_cpp=(_cpp is not None),
        )
        self.assertTrue(sweep_warm.tc_claim_refused)
        self.assertEqual(len(sweep_warm.points), 3)
        self.assertEqual([p.kT for p in sweep_warm.points], [0.12, 0.085, 0.06])
        self.assertLess(sweep_warm.points[0].n_freq, sweep_warm.points[-1].n_freq)
        self.assertTrue(all(p.stable and p.converged and p.gap_converged for p in sweep_warm.points))
        self.assertTrue(sweep_warm.points[1].warm_started_sigma and sweep_warm.points[2].warm_started_sigma)
        self.assertTrue(sweep_warm.points[1].warm_started_gap and sweep_warm.points[2].warm_started_gap)
        self.assertIsNotNone(sweep_warm.neg_dlambda_dln_kT)
        assert sweep_warm.neg_dlambda_dln_kT is not None
        self.assertGreater(sweep_warm.neg_dlambda_dln_kT, 0.0)

        sweep_cold = eq.run_flex_temperature_sweep(
            wtb,
            kern,
            [0.12, 0.085, 0.06],
            density=dens,
            nk=8,
            n_freq_ref=20,
            hf_mode="relative",
            solve_gap=True,
            gap_n_eig=2,
            gap_max_iter=40,
            gap_tol=1.0e-5,
            nk_fs=12,
            warm_start=False,
            sort_descending=True,
            flex_tol=1.0e-5,
            hf_tol=1.0e-5,
            energy_unit="eV",
            use_cpp=(_cpp is not None),
        )
        self.assertLess(
            sweep_warm.total_flex_iterations + sweep_warm.total_gap_iterations,
            sweep_cold.total_flex_iterations + sweep_cold.total_gap_iterations,
        )
        lam_warm_lo = sweep_warm.points[-1].leading_eigenvalue
        lam_cold_lo = sweep_cold.points[-1].leading_eigenvalue
        assert lam_warm_lo is not None and lam_cold_lo is not None
        self.assertLess(abs(lam_warm_lo - lam_cold_lo), 5.0e-4)

        # 3. `find_pairing_instability_temperature` with `solver="flex"` and `hf_mode="relative"`
        lam_hi = sweep_warm.points[0].leading_eigenvalue
        assert lam_hi is not None
        res_hf_root = eq.find_pairing_instability_temperature(
            wtb,
            kern,
            kT_min=0.06,
            kT_max=0.12,
            density=dens,
            solver="flex",
            hf_mode="relative",
            nk=8,
            nk_fs=12,
            target_eigenvalue=0.5 * (lam_hi + lam_warm_lo),
            n_freq_ref=20,
            n_coarse_steps=3,
            kt_rel_tol=2.0e-2,
            lambda_abs_tol=3.0e-3,
            flex_tol=1.0e-5,
            hf_tol=1.0e-5,
            energy_unit="eV",
            use_cpp=(_cpp is not None),
        )
        self.assertEqual(res_hf_root.status, "instability_found")
        self.assertTrue(res_hf_root.tc_claim_refused)
        self.assertTrue(any(p.warm_started_sigma for p in res_hf_root.points))
        assert res_hf_root.approximation_instability_kT is not None
        self.assertGreater(res_hf_root.approximation_instability_kT, 0.06)
        self.assertLess(res_hf_root.approximation_instability_kT, 0.12)


if __name__ == "__main__":
    unittest.main()
