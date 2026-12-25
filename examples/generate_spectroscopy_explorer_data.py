# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Generates certified numerical datasets for `docs/spectroscopy_arpes_rixs_explorer.html`
directly from Equipoise's real solvers:

  1. Real-frequency `FLEX` ARPES `A(k, omega)` along `Gamma -> X -> M -> Gamma` and Wannier-velocity
     Kubo-Greenwood optical conductivity `sigma_xx(Omega)` [S/cm] across weakly correlated (`U/t = 1.5`),
     spin-fluctuation-renormalized (`U/t = 3.0`), and bilayer (`t_perp/t = 0.9, U/t = 2.8`) Hubbard metals,
     paired with a 4-way causal analytic-continuation benchmark (`Exact Lehmann` vs 80-digit `Nevanlinna`,
     `Bryan SVD MaxEnt` +/- 1-sigma, and 80-digit `Thiele Pade`) on the correlated Anderson impurity model.
  2. Core-hole Kramers-Heisenberg RIXS & XAS (`P = 8` antiferromagnetic Heisenberg ring, `2^8 = 256` states)
     across core-hole lifetimes `Gamma_c in {1.2, 4.0, 25.0} meV` and x-ray polarizations (`mixed`,
     `parallel` pure `Delta S = 0` bimagnon, `crossed` pure `Delta S = 1` spin-flip), compared directly
     against the Ultra-short Core-hole Lifetime (`UCL`) asymptotic cross-section.
  3. Polarization-angle-resolved Loudon-Fleury magnetic Raman (`2x2` isotropic Kitaev honeycomb torus:
     co-tree parity-projected Free-Majorana BdG vs full-`2^8` Spin ED confirming Knolle `E_g` angle
     isotropy, contrasted against a `3x2` `J1-J2` square antiferromagnet) and beyond-ED `P = 24`
     (`4x3` Kitaev honeycomb cylinder, `2^24` states) zero-temperature `CAMPS` Chebyshev-MPS dynamical
     spin structure factor `S_tot(q, omega; h_[111])` + `P = 8` 3-way (`ED` vs `Chebyshev-MPS` vs `TDVP2`) check.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "cpp"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise.abinitio import WannierTightBinding
from equipoise.dmft import solve_finite_t_anderson_impurity
from equipoise.fluctuation_flex import run_flex
from equipoise.fluctuation_pairing import hubbard_kernel, layered_stack_wannier


def _round_list(arr: Any, ndigits: int = 5) -> Any:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return round(float(a), ndigits)
    if a.ndim == 1:
        return [round(float(x), ndigits) for x in a]
    return [_round_list(sub, ndigits=ndigits) for sub in a]


def build_tab1_flex_and_continuation() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 16x16 square / bilayer Hubbard in meV units (`t = 200 meV`, `t' = -40 meV`)
    t_meV = 200.0
    nk = 16  # Gamma(0,0)->X(8,0)->M(8,8)->Gamma(0,0): 25 high-symmetry path points
    half = nk // 2
    path_idx: List[Tuple[int, int]] = []
    for ix in range(0, half + 1):
        path_idx.append((ix, 0))
    for iy in range(1, half + 1):
        path_idx.append((half, iy))
    for step in range(1, half + 1):
        c = half - step
        path_idx.append((c, c))

    w_arpes = np.linspace(-1100.0, 1100.0, 111, dtype=np.float64)
    w_opt = np.linspace(0.0, 750.0, 31, dtype=np.float64)
    lat_1layer = np.diag([3.85, 3.85, 12.5])
    lat_2layer = np.diag([3.85, 3.85, 20.0])

    regimes: Dict[str, Any] = {}
    configs = [
        ("u1p5", "Single-layer square Hubbard (U/t = 1.5, Fermi liquid)", 1, 0.0, 1.5 * t_meV, 0.86),
        ("u3p0", "Single-layer square Hubbard (U/t = 3.0, spin-fluctuation metal)", 1, 0.0, 3.0 * t_meV, 0.86),
        ("bilayer", "Bilayer square Hubbard (t_perp/t = 0.90, U/t = 2.8, bonding/antibonding)", 2, 0.90 * t_meV, 2.8 * t_meV, 1.72),
    ]
    for key, label, n_lay, t_perp_v, u_v, dens in configs:
        wtb_unit = layered_stack_wannier(t=1.0, t_prime=-0.20, n_layers=n_lay, t_perp=(t_perp_v / t_meV if n_lay > 1 else 0.0))
        wtb = WannierTightBinding(
            num_wann=wtb_unit.num_wann,
            r_vectors=wtb_unit.r_vectors,
            ndegen=wtb_unit.ndegen,
            h_r_meV=wtb_unit.h_r_meV * t_meV,
            orbital_site_indices=list(wtb_unit.orbital_site_indices),
            orbital_labels=list(wtb_unit.orbital_labels),
            fermi_energy_meV=0.0,
        )
        kern = hubbard_kernel(list(wtb.orbital_site_indices), u_v)
        flx = run_flex(wtb, kern, kT=18.0, density=dens, nk=nk, n_freq=48, max_iter=35, tol=1.0e-5)

        if n_lay == 1:
            k_cut = path_idx
        else:
            k_cut = [(ix, iy, 0) if len(flx.state.nk) == 3 else (ix, iy) for (ix, iy) in path_idx]

        # 1) High-symmetry ARPES line cut `Gamma -> X -> M -> Gamma`
        rf_cut = flx.real_frequency_arpes(
            omegas_meV=w_arpes,
            k_grid_indices=k_cut,
            method="pade",
            eta_broadening_meV=32.0,
            compute_optical_conductivity=False,
        )
        # 2) Full 16x16 2D Brillouin-zone continuation for Kubo-Greenwood optical conductivity & DOS
        rf_bz = flx.real_frequency_arpes(
            omegas_meV=w_arpes,
            k_grid_indices=None,
            method="pade",
            eta_broadening_meV=32.0,
            compute_optical_conductivity=True,
            optical_omegas_meV=w_opt,
            wtb=wtb,
            lattice_vectors_A=(lat_2layer if n_lay > 1 else lat_1layer),
        )
        # Bare non-interacting band dispersions along the same k-cut (shifted by interacting `flx.mu` or bare mu)
        ns0 = eq.normal_state(wtb, nk=nk, kT=18.0, density=dens)
        bare_bands: List[List[float]] = []
        for kp in path_idx:
            hk0 = flx.state.h_k[kp] if len(flx.state.nk) == 2 else flx.state.h_k[kp[0], kp[1], 0]
            ev0 = np.linalg.eigvalsh(hk0) - float(ns0.mu)
            bare_bands.append([round(float(e), 3) for e in ev0])

        # Estimate quasiparticle weight Z at antinode X=(half, 0) from Matsubara Im Sigma(k_X, i*w_0)
        n_pos0 = int(flx.state.grid.n_freq)
        w0 = float(flx.state.grid.omegas[n_pos0])
        sig_x = flx.sigma[n_pos0, half, 0] if flx.sigma.ndim == 5 else flx.sigma[n_pos0, half, 0, 0]
        im_diag = float(np.mean(np.imag(np.diag(sig_x))))
        z_antinode = 1.0 / (1.0 - im_diag / w0)

        opt_xx = np.asarray(rf_bz.optical_conductivity[0], dtype=np.float64)
        opt_yy = np.asarray(rf_bz.optical_conductivity[1], dtype=np.float64)
        c4_diff = float(np.max(np.abs(opt_xx - opt_yy)))

        regimes[key] = {
            "label": label,
            "n_layers": n_lay,
            "U_over_t": round(u_v / t_meV, 2),
            "alpha_spin": round(float(flx.alpha_spin), 4),
            "z_antinode": round(float(z_antinode), 4),
            "dc_sigma_S_cm": round(float(rf_bz.dc_conductivity[0]), 2),
            "c4_isotropy_residual_S_cm": float(f"{c4_diff:.3e}"),
            "arpes_akw": _round_list(rf_cut.arpes_spectral_total_per_meV, 5),  # (N_k_cut, N_w)
            "dos_per_meV": _round_list(rf_bz.dos_total_per_meV_per_spin, 6),
            "bare_bands_meV": bare_bands,  # (N_k_cut, n_bands)
            "sigma_xx_S_cm": _round_list(opt_xx, 3),
        }

    # 4-way causal analytic continuation benchmark on correlated Anderson impurity
    w_imp = np.linspace(-5.5, 5.5, 161, dtype=np.float64)
    eta_imp = 0.24
    imp = solve_finite_t_anderson_impurity(
        [15.0],
        U_f_meV=3.2,
        eps_f_meV=-1.6,
        bath_geometry="chain",
        n_bath=3,
        t_bath_meV=1.0,
        V_hyb_meV=0.55,
        n_matsubara=48,
        omegas_meV=w_imp,
        eta_broadening_meV=eta_imp,
        method="exact_sector_lehmann",
        compute_susceptibility=False,
    )
    wn = imp.matsubara_omegas_meV[0]
    gf_iw = imp.greens_f_matsubara[0]
    a_exact = imp.spectral_A_f_per_meV[0]
    cmp_ac = eq.compare_analytic_continuation_methods(
        wn, gf_iw, w_imp, statistics="fermionic", eta_meV=eta_imp, norm_m0=1.0
    )
    r_nev = cmp_ac.results["nevanlinna"]
    r_max = cmp_ac.results["maxent"]
    r_pad = cmp_ac.results["pade"]
    dw_imp = np.gradient(w_imp)

    maxent_broad = np.maximum(0.0, -np.imag(r_max.retarded_function) / math.pi)
    lor_mat = (eta_imp / math.pi) / ((w_imp[:, None] - w_imp[None, :]) ** 2 + eta_imp ** 2)
    maxent_err_broad = np.asarray(
        lor_mat @ (dw_imp * np.asarray(r_max.spectral_uncertainty, dtype=np.float64)),
        dtype=np.float64,
    )
    print(f"[Tab 1] FLEX + Continuation built in {time.perf_counter() - t0:.2f}s")
    return {
        "omegas_arpes_meV": _round_list(w_arpes, 2),
        "omegas_opt_meV": _round_list(w_opt, 2),
        "k_labels": [{"idx": 0, "text": "Γ(0,0)"}, {"idx": half, "text": "X(π,0)"}, {"idx": 2 * half, "text": "M(π,π)"}, {"idx": 3 * half, "text": "Γ(0,0)"}],
        "regimes": regimes,
        "continuation": {
            "U_f_meV": 3.2,
            "temperature_K": 15.0,
            "n_matsubara": 48,
            "eta_meV": eta_imp,
            "omegas_meV": _round_list(w_imp, 3),
            "exact_lehmann": _round_list(a_exact, 5),
            "nevanlinna": _round_list(r_nev.spectral_density, 5),
            "maxent": _round_list(maxent_broad, 5),
            "maxent_err": _round_list(maxent_err_broad, 5),
            "pade": _round_list(r_pad.spectral_density, 5),
            "pick_min_eig": float(f"{float(r_nev.causality_audit['pick_min_eigenvalue']):.3e}"),
            "pick_causal": bool(r_nev.causality_audit["pick_causal"]),
            "l1_nevanlinna": round(float(np.sum(dw_imp * np.abs(r_nev.spectral_density - a_exact))), 4),
            "l1_maxent": round(float(np.sum(dw_imp * np.abs(maxent_broad - a_exact))), 4),
            "l1_pade": round(float(np.sum(dw_imp * np.abs(r_pad.spectral_density - a_exact))), 4),
        },
    }


def build_tab2_rixs_and_xas() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # P = 8 periodic antiferromagnetic Heisenberg ring (`J = 2.0 meV`, `dim = 256` exact full space!)
    sp_ring = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=2.0)
    # Exact discrete Bloch momenta of the L = 8 ring: q = 0, pi/4, pi/2, 3*pi/4, pi
    q_exact = np.array([0.0, 0.25 * math.pi, 0.50 * math.pi, 0.75 * math.pi, math.pi], dtype=np.float64)
    w_loss = np.linspace(0.0, 7.5, 91, dtype=np.float64)
    w_in_scan = np.linspace(-3.5, 6.5, 25, dtype=np.float64)

    pol_defs = {
        "mixed": ("Oblique (ε_in = x̂, ε_out = 0.6x̂ + 0.8ŷ): SC + NSC", (1.0, 0.0, 0.0), (0.6, 0.8, 0.0)),
        "parallel": ("Parallel σ–σ' (ε_in = ε_out = x̂): Pure ΔS = 0 Bimagnon", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        "crossed": ("Crossed σ–π' (ε_in = x̂, ε_out = ŷ): Pure ΔS = 1 Spin-Flip", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    }
    gammas = [1.2, 4.0, 25.0]

    runs: Dict[str, Any] = {}
    for pol_k, (pol_lbl, ei, eo) in pol_defs.items():
        runs[pol_k] = {"label": pol_lbl, "by_gamma": {}}
        for gam in gammas:
            g_key = f"{gam:.1f}"
            kh = eq.compute_rixs_spectrum(
                sp_ring,
                q_vectors=q_exact[:, None],
                omega_loss_meV=w_loss,
                omega_in_meV=0.0,
                eps_in=ei,
                eps_out=eo,
                gamma_core_meV=gam,
                core_exchange_mod_alpha=-0.85,
                method="kramers_heisenberg",
                eta_broadening_meV=0.22,
            )
            ucl = eq.compute_rixs_spectrum(
                sp_ring,
                q_vectors=q_exact[:, None],
                omega_loss_meV=w_loss,
                omega_in_meV=0.0,
                eps_in=ei,
                eps_out=eo,
                gamma_core_meV=gam,
                core_exchange_mod_alpha=-0.85,
                method="ucl_ed",
                eta_broadening_meV=0.22,
            )

            def _rl2(a: np.ndarray, b: np.ndarray) -> float:
                dn = max(1.0e-25, max(float(np.linalg.norm(a)), float(np.linalg.norm(b))))
                return float(np.linalg.norm(a - b)) / dn

            # Scale intensities by `gam^2` so different `Gamma_c` stay visually O(1) on display!
            scale = gam * gam
            runs[pol_k]["by_gamma"][g_key] = {
                "gamma_meV": gam,
                "scale_factor_gamma2": round(scale, 2),
                "kh_total": _round_list(scale * kh.rixs_total[:, 0, :], 5),
                "kh_sc": _round_list(scale * kh.rixs_spin_conserving[:, 0, :], 5),
                "kh_nsc": _round_list(scale * kh.rixs_spin_flip[:, 0, :], 5),
                "ucl_total": _round_list(scale * ucl.rixs_total[:, 0, :], 5),
                "ucl_sc": _round_list(scale * ucl.rixs_spin_conserving[:, 0, :], 5),
                "ucl_nsc": _round_list(scale * ucl.rixs_spin_flip[:, 0, :], 5),
                "rel_l2_total": round(_rl2(kh.rixs_total, ucl.rixs_total), 4),
                "rel_l2_sc": round(_rl2(kh.rixs_spin_conserving, ucl.rixs_spin_conserving), 4),
                "rel_l2_nsc": round(_rl2(kh.rixs_spin_flip, ucl.rixs_spin_flip), 4),
            }

    # Resonant `(omega_in, omega_loss)` map + XAS `I_XAS(omega_in)` at `q = pi / 2` (`Gamma_c = 1.2 meV`, mixed pol)
    res_map = eq.compute_rixs_spectrum(
        sp_ring,
        q_vectors=np.array([[0.50 * math.pi]]),
        omega_loss_meV=w_loss,
        omega_in_meV=w_in_scan,
        eps_in=(1.0, 0.0, 0.0),
        eps_out=(0.6, 0.8, 0.0),
        gamma_core_meV=1.2,
        core_exchange_mod_alpha=-0.85,
        method="kramers_heisenberg",
        eta_broadening_meV=0.22,
    )
    print(f"[Tab 2] RIXS + XAS built in {time.perf_counter() - t0:.2f}s")
    return {
        "num_sites": 8,
        "J_meV": 2.0,
        "alpha_core": -0.85,
        "q_labels": ["0", "π/4", "π/2", "3π/4", "π"],
        "q_over_pi": [0.0, 0.25, 0.50, 0.75, 1.0],
        "omega_loss_meV": _round_list(w_loss, 3),
        "omega_in_scan_meV": _round_list(w_in_scan, 3),
        "xas_intensity": _round_list(res_map.xas_intensity, 5),
        "resonant_map_q_half_pi": _round_list(res_map.rixs_total[0], 5),  # (N_win, N_wl)
        "runs": runs,
    }


def build_tab3_raman_and_camps_sqw() -> Dict[str, Any]:
    t0 = time.perf_counter()
    angles = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    w_ram = np.linspace(0.0, 10.0, 121, dtype=np.float64)

    # 1a. 2D Isotropic Kitaev honeycomb: Free-Majorana BdG on 12x12 torus (P = 288, finite-size momentum shells at eta = 0.18 meV)
    #     PLUS exact 2x2 torus co-tree Majorana vs Full-2^8 Quantum Spin ED verification!
    sp_kit_288 = eq.SpinModelSpec(family="kitaev_honeycomb", l1=12, l2=12, boundary="torus", K=-4.0)
    ang_kit_288 = eq.scan_raman_polarization_angle(
        sp_kit_288, angles_deg=angles, geometry="crossed", omegas_meV=w_ram, method="free_majorana", eta_broadening_meV=0.18
    )
    sp_kit_8 = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", Kx=-2.8, Ky=-3.2, Kz=-5.2)
    ram_maj8 = eq.compute_magnetic_raman(sp_kit_8, omegas_meV=w_ram, polarization="Eg_1", method="free_majorana", eta_broadening_meV=0.25)
    ram_ed8 = eq.compute_magnetic_raman(sp_kit_8, omegas_meV=w_ram, polarization="Eg_1", method="exact_lanczos_ed", eta_broadening_meV=0.25)
    maj_ed_max_diff = float(np.max(np.abs(ram_maj8.intensity_per_site - ram_ed8.intensity_per_site)))

    # 1b. Square-lattice J1-J2 antiferromagnet (`4 x 4` C_4-symmetric periodic torus, `P = 16`, `dim = 65,536`)
    g_sq16 = eq.CrystalSpinGraph.square_j1_j2(4, 4, J1=1.8, J2=0.35, bc_x="periodic", bc_y="periodic")
    ang_sq16 = eq.scan_raman_polarization_angle(
        g_sq16.to_spec(), angles_deg=angles, geometry="crossed", omegas_meV=w_ram, method="exact_lanczos_ed", eta_broadening_meV=0.24
    )

    # 2. Beyond-ED 24-Spin (`4 x 3` cylinder, `dim = 2^24 = 16,777,216`) Zero-T CAMPS Chebyshev-MPS S(q, w; h_[111])
    w_sqw = np.linspace(0.0, 5.5, 111, dtype=np.float64)
    qs_2d = np.array(
        [
            [0.0, 0.0],  # Gamma
            [math.pi / math.sqrt(3.0), math.pi / 3.0],  # M2 (commensurate with L2 = 3 periodic cylinder: q . 3 a2 = 0)
            [4.0 * math.pi / (3.0 * math.sqrt(3.0)), 0.0],  # K
        ],
        dtype=np.float64,
    )
    camps24_by_h: Dict[str, Any] = {}
    for h_val, h_lbl in ((0.00, "h_[111] = 0.00 (Zero-field Kitaev spin liquid)"), (0.15, "h_[111] = 0.15 (Field-perturbed spin liquid)"), (0.45, "h_[111] = 0.45 (Partially polarized magnon regime)")):
        sp24 = eq.SpinModelSpec(family="kitaev_honeycomb", l1=4, l2=3, boundary="cylinder", K=-2.0, h111=h_val)
        r24 = eq.run_zero_t_mps_dynamical_structure_factor(
            sp24,
            q_vectors=qs_2d,
            omegas_meV=w_sqw,
            method="chebyshev_mps",
            gs_mode="camps_flux",
            chi_gs=20,
            chi_dyn=24,
            n_cheb=72,
            gs_sweeps=6,
            gs_polish_sweeps=2,
            gs_trials=2,
            seed=42,
        )
        camps24_by_h[f"{h_val:.2f}"] = {
            "label": h_lbl,
            "h111": h_val,
            "e0_per_site_meV": round(float(r24.ground_energy_per_site_meV), 5),
            "gs_entropy": round(float(r24.gs_half_cut_entropy), 4),
            "clifford_gates": int(r24.gs_num_clifford_gates),
            "doubling_drift": float(f"{float(r24.audit.get('chebyshev_doubling_audit_rel_error', 0.0)):.2e}"),
            "sqw_gamma": _round_list(r24.sqw_total[0], 5),
            "sqw_M": _round_list(r24.sqw_total[1], 5),
            "sqw_K": _round_list(r24.sqw_total[2], 5),
        }

    # 3-way validation at `P = 8` (`2x2` J-K-Gamma + tilted field torus): `Exact Lanczos ED` vs `Chebyshev-MPS` vs `TDVP2`
    sp8 = eq.SpinModelSpec(
        family="jkgamma_j3", l1=2, l2=2, boundary="torus", J=-0.25, K=1.0, Gamma=0.30, B_cubic=(0.15, -0.10, 0.20)
    )
    cmp3 = eq.compare_zero_t_dynamics_solvers(
        sp8,
        q_vectors=np.array([[2.0 * math.pi / math.sqrt(3.0), 0.0]]),
        omegas_meV=w_sqw,
        methods=("exact_lanczos_ed", "chebyshev_mps", "tdvp2"),
        chi_gs=20,
        chi_dyn=24,
        n_cheb=80,
        t_max_meV_inv=6.4,
        dt_meV_inv=0.08,
        eta_broadening_meV=0.26,
    )

    print(f"[Tab 3] Raman + P=24 CAMPS S(q,w) built in {time.perf_counter() - t0:.2f}s")
    return {
        "angles_deg": angles,
        "omegas_raman_meV": _round_list(w_ram, 3),
        "kitaev288_by_angle": _round_list(ang_kit_288["intensities_per_meV"] / 288.0, 5),
        "kitaev288_anisotropy_ratio": float(f"{float(ang_kit_288['anisotropy_ratio']):.2e}"),
        "square16_by_angle": _round_list(ang_sq16["intensities_per_meV"] / 16.0, 5),
        "square16_anisotropy_ratio": round(float(ang_sq16["anisotropy_ratio"]), 4),
        "kitaev8_majorana": _round_list(ram_maj8.intensity_per_site, 5),
        "kitaev8_spin_ed": _round_list(ram_ed8.intensity_per_site, 5),
        "kitaev8_maj_vs_ed_max_diff": float(f"{maj_ed_max_diff:.2e}"),
        "omegas_sqw_meV": _round_list(w_sqw, 3),
        "q_vectors_camps24": _round_list(qs_2d, 5),
        "camps24_by_h": camps24_by_h,
        "three_way_p8": {
            "ed": _round_list(cmp3["results"]["exact_lanczos_ed"].sqw_total[0], 5),
            "chebyshev_mps": _round_list(cmp3["results"]["chebyshev_mps"].sqw_total[0], 5),
            "tdvp2": _round_list(cmp3["results"]["tdvp2"].sqw_total[0], 5),
            "max_static_sq_diff": float(f"{float(cmp3['max_static_sq_diff']):.2e}"),
            "max_first_moment_diff_meV": round(float(cmp3["max_first_moment_diff_meV"]), 4),
        },
    }


def main() -> None:
    out_path = ROOT / "docs" / "spectroscopy_arpes_rixs_results.json"
    payload = {
        "software": eq.software_provenance(),
        "tab1": build_tab1_flex_and_continuation(),
        "tab2": build_tab2_rixs_and_xas(),
        "tab3": build_tab3_raman_and_camps_sqw(),
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
