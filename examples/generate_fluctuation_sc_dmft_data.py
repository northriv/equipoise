# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Generates certified numerical datasets for `docs/fluctuation_sc_dmft_explorer.html`
from Equipoise's momentum-space spin-fluctuation superconductivity, NMR, and
dynamical mean-field (`ED-DMFT` / `Bilayer-Rung CDMFT`) solvers:

  1. 2D Brillouin-zone Fermi-surface pairing symmetry competition across three diagram levels:
       - Static Random-Phase Approximation (`run_fluctuation_pairing`),
       - Frequency-dependent Linearized Eliashberg with `Z(i*omega_n)` mass renormalization (`run_linearized_eliashberg`),
       - Self-consistent conserving `FLEX` + linearized `FLEX` gap equation (`run_flex` + `run_flex_gap`),
     comparing single-layer nodal `d_{x^2-y^2}` (`B_1g`) pairing, bilayer sign-reversing `s_+-` (`A_1g`) pairing,
     and a 6-point interlayer hopping crossover scan `t_perp / t in [0.35, 1.45]` tracking `B_1g -> A_1g`.
  2. Spin-fluctuation NMR (`fluctuation_nmr.nmr_observables`) across temperature and `U / t`, demonstrating
     antiferromagnetic `(T_1 T)^-1` enhancement and Korringa-ratio growth at the on-site transition-metal
     nucleus versus exact `Q = (pi, pi)` geometric form-factor filtering at the symmetric bridging oxygen site.
  3. Half-filled Mott metal-insulator crossover via `ED-DMFT` (`dmft.run_ed_dmft` + bath-pole-free Dyson
     analytic continuation `dmft_real_frequency_spectrum`) paired with two-site `Bilayer-Rung CDMFT`
     (`dmft.run_bilayer_rung_cdmft`), contrasting single-site Kondo-resonance collapse (`Z -> 0`) against
     interlayer rung-singlet formation (`<S_0 . S_1> < 0`).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "cpp"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equipoise as eq
from equipoise.analytic_continuation import dmft_real_frequency_spectrum
from equipoise.dmft import run_bilayer_rung_cdmft, run_ed_dmft
from equipoise.fluctuation_eliashberg import run_linearized_eliashberg
from equipoise.fluctuation_flex import run_flex
from equipoise.fluctuation_flex_gap import fermi_surface_gap, run_flex_gap
from equipoise.fluctuation_nmr import NuclearSite, nmr_observables
from equipoise.fluctuation_pairing import (
    hubbard_kernel,
    layered_stack_wannier,
    normal_state,
    run_fluctuation_pairing,
    with_intersite_terms,
)
from equipoise.superconducting_nambu import (
    _resize_delta_fourier,
    calibrate_nambu_coupling_to_instability,
    compute_superconducting_electronic_raman,
    compute_superconducting_spectroscopy,
    estimate_bkt_temperature,
    run_nambu_bdg,
    scan_superconducting_temperature_evolution,
    superconducting_nmr_observables,
)


def _round_list(arr: Any, ndigits: int = 5) -> Any:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return round(float(a), ndigits)
    if a.ndim == 1:
        return [round(float(x), ndigits) for x in a]
    return [_round_list(sub, ndigits=ndigits) for sub in a]


def _align_gap_sign(g: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Normalizes `g` to max `|g| = 1` and aligns its overall gauge sign with `ref`."""
    arr = np.real(np.asarray(g, dtype=np.complex128)).reshape(-1)
    mx = max(1.0e-12, float(np.max(np.abs(arr))))
    arr = arr / mx
    if ref.size == arr.size and float(np.dot(arr, ref)) < 0.0:
        arr = -arr
    return arr


def build_tab1_fluctuation_pairing() -> Dict[str, Any]:
    t0 = time.perf_counter()
    presets_cfg = [
        ("single_dwave", "Single-Layer Square Hubbard (n = 0.85, t'/t = −0.22, U/t = 1.80 → Nodal d_{x²−y²})", 1, -0.22, 0.0, 0.85, 1.80),
        ("bilayer_dwave", "Weakly Coupled Bilayer (t_⊥/t = 0.45, n = 1.76, U/t = 1.85 → Intralayer d_{x²−y²})", 2, -0.18, 0.45, 1.76, 1.85),
        ("bilayer_spm", "Strongly Coupled Bilayer (t_⊥/t = 1.25, n = 1.80, U/t = 1.95 → Interlayer Sign-Reversing s_±)", 2, -0.15, 1.25, 1.80, 1.95),
    ]
    kT = 0.08
    nk = 32
    nk_fs = 48

    presets_out: Dict[str, Any] = {}
    for key, label, n_lay, tp, t_perp, dens, u_val in presets_cfg:
        wtb = layered_stack_wannier(t=1.0, t_prime=tp, n_layers=n_lay, t_perp=t_perp)
        kern = hubbard_kernel(list(wtb.orbital_site_indices), u_val)
        ns = normal_state(wtb, nk=nk, kT=kT, density=dens)

        fp = run_fluctuation_pairing(wtb, kT=kT, density=dens, kernel=kern, nk=nk, nk_fs=nk_fs, n_eig=6)
        el = run_linearized_eliashberg(ns, kern, n_matsubara=12, nk_fs=nk_fs, n_eig=4)
        flx = run_flex(wtb, kern, kT=kT, density=dens, nk=16, n_freq=24, max_iter=35, tol=1.0e-5)
        ns_flx = normal_state(wtb, nk=16, kT=kT, density=dens)
        fg = run_flex_gap(flx, ns=ns_flx, nk_fs=nk_fs, n_eig=4)

        fs = fp.fermi_surface
        # Fold fractional `[0, 1)` -> `k / pi in [-1, +1)` centered at Gamma
        k_over_pi = ((np.asarray(fs.k, dtype=np.float64) + 0.5) % 1.0 - 0.5) * 2.0
        g_rpa_raw = np.real(fp.solution.gaps[:, 0])
        # Fix canonical gauge: positive at max-|gap| point near `(+pi, 0)` (`kx > 0.5, |ky| < 0.5`) or max element
        i_anchor = int(np.argmax(np.abs(g_rpa_raw)))
        sgn0 = 1.0 if float(g_rpa_raw[i_anchor]) >= 0.0 else -1.0
        g_rpa = (sgn0 * g_rpa_raw) / max(1.0e-12, float(np.max(np.abs(g_rpa_raw))))

        # Eliashberg lowest positive Matsubara frequency `i * pi * kT` (index 0)
        phi_arr = np.asarray(el["solution"].phi, dtype=np.complex128)
        iw0 = 0
        g_eli = _align_gap_sign(phi_arr[0, iw0, :], g_rpa)

        # Project `FLEX` gap onto the identical `fp.fermi_surface` contour!
        fg_sol = fg["solutions"]["dynamic"]["solution"]
        fg_proj = fermi_surface_gap(fg_sol, fs, int(flx.state.grid.n_freq))
        fg_vec = fg_proj[0][:, 0] if isinstance(fg_proj, tuple) else fg_proj[:, 0]
        g_flex = _align_gap_sign(fg_vec, g_rpa)

        c_rpa = fp.classification[0]
        c_eli = el["classification"][0]
        c_flx = fg["solutions"]["dynamic"]["classification"][0]

        z_mass_max = float(np.max(np.real(el["solution"].z[iw0])))
        z_qp_min = 1.0 / max(1.0, z_mass_max)

        presets_out[key] = {
            "label": label,
            "n_layers": n_lay,
            "U_over_t": u_val,
            "t_perp_over_t": t_perp,
            "alpha_spin_rpa": round(float(el["alpha_spin"]), 4),
            "alpha_spin_flex": round(float(flx.alpha_spin), 4),
            "z_eliashberg_min": round(z_qp_min, 4),
            "kx_over_pi": _round_list(k_over_pi[:, 0], 4),
            "ky_over_pi": _round_list(k_over_pi[:, 1], 4),
            "band": [int(b) for b in fs.band],
            "solvers": {
                "rpa": {
                    "lambda": round(float(fp.solution.eigenvalues[0]), 4),
                    "irrep": str(c_rpa["irrep"]),
                    "hint": str(c_rpa["hint"]),
                    "purity": round(float(c_rpa["irrep_purity"]), 4),
                    "is_spm": bool(c_rpa.get("is_s_plus_minus", False)),
                    "gap_fs": _round_list(g_rpa, 4),
                },
                "eliashberg": {
                    "lambda": round(float(el["eigenvalues"][0]), 4),
                    "lambda_no_z": round(float(el["eigenvalues_dynamic_without_z"][0]), 4),
                    "irrep": str(c_eli["irrep"]),
                    "hint": str(c_eli["hint"]),
                    "purity": round(float(c_eli.get("irrep_purity", 1.0)), 4),
                    "is_spm": bool(c_eli.get("is_s_plus_minus", False)),
                    "gap_fs": _round_list(g_eli, 4),
                },
                "flex": {
                    "lambda": round(float(fg["solutions"]["dynamic"]["eigenvalues"][0]), 4),
                    "irrep": str(c_flx["irrep"]),
                    "hint": str(c_flx["hint"]),
                    "purity": round(float(c_flx["irrep_purity"]), 4),
                    "is_spm": bool(c_flx.get("is_s_plus_minus", False)),
                    "gap_fs": _round_list(g_flex, 4),
                },
            },
        }

    # Bilayer `t_perp / t` symmetry crossover scan (`B_1g d_{x^2-y^2}` vs `A_1g s_+-`) across RPA, Eliashberg, and FLEX
    tperp_grid = [0.35, 0.55, 0.75, 0.95, 1.15, 1.35]
    rpa_b1g, rpa_a1g = [], []
    eli_lead, flex_lead, lead_irreps_flex = [], [], []
    for tpv in tperp_grid:
        wtb_c = layered_stack_wannier(t=1.0, t_prime=-0.16, n_layers=2, t_perp=tpv)
        kern_c = hubbard_kernel(list(wtb_c.orbital_site_indices), 1.85)
        ns_c = normal_state(wtb_c, nk=nk, kT=kT, density=1.78)
        fp_c = run_fluctuation_pairing(wtb_c, kT=kT, density=1.78, kernel=kern_c, nk=nk, nk_fs=32, n_eig=6)
        b1_v, a1_v = 0.0, 0.0
        for cl_item in fp_c.classification:
            ev_v = float(cl_item["eigenvalues"][0])
            if cl_item["irrep"] == "B1g" and ev_v > b1_v:
                b1_v = ev_v
            if cl_item["irrep"] == "A1g" and ev_v > a1_v:
                a1_v = ev_v
        rpa_b1g.append(b1_v)
        rpa_a1g.append(a1_v)

        el_c = run_linearized_eliashberg(ns_c, kern_c, n_matsubara=12, nk_fs=32, n_eig=3)
        eli_lead.append(float(el_c["eigenvalues"][0]))

        flx_c = run_flex(wtb_c, kern_c, kT=kT, density=1.78, nk=16, n_freq=24, max_iter=35, tol=1.0e-5)
        ns_cf = normal_state(wtb_c, nk=16, kT=kT, density=1.78)
        fg_c = run_flex_gap(flx_c, ns=ns_cf, nk_fs=24, n_eig=3)
        flex_lead.append(float(fg_c["solutions"]["dynamic"]["eigenvalues"][0]))
        lead_irreps_flex.append(str(fg_c["solutions"]["dynamic"]["classification"][0]["irrep"]))

    print(f"[Tab 1] Fluctuation pairing (RPA / Eliashberg / FLEX) built in {time.perf_counter() - t0:.2f}s")
    return {
        "kT_over_t": kT,
        "presets": presets_out,
        "crossover_scan": {
            "t_perp_over_t": tperp_grid,
            "rpa_lambda_B1g": _round_list(rpa_b1g, 4),
            "rpa_lambda_A1g": _round_list(rpa_a1g, 4),
            "eliashberg_leading": _round_list(eli_lead, 4),
            "flex_leading": _round_list(flex_lead, 4),
            "flex_leading_irreps": lead_irreps_flex,
        },
    }


def build_tab2_spin_fluctuation_nmr() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # `t = 250 meV` (`energy_unit_eV = 0.25`), `t'/t = -0.20`, `n = 0.86`, `nk = 24`
    t_eV = 0.25
    wtb = layered_stack_wannier(t=1.0, t_prime=-0.20, n_layers=1)
    temps_K = [85.0, 105.0, 130.0, 165.0, 210.0, 270.0, 350.0, 460.0]
    kb_eV_per_K = 8.617333262e-5

    # Two contrasting nuclear sites on the same 2D square lattice:
    #   1) On-site transition-metal nucleus (`M63`): `A(0,0) = -11.5`, 4 NN `A(+-1,0)=A(0,+-1) = +3.2 T/mu_B`
    #      -> `A(q=0) = +1.3 T/mu_B`, `A(Q=(pi,pi)) = -24.3 T/mu_B` (strongly coupled to AF fluctuations!)
    #   2) Planar bridging oxygen nucleus (`O17`): `A(0,0) = +3.4`, `A(1,0) = +3.4 T/mu_B`
    #      -> `|F(q)|^2 = 4 A^2 cos^2(q_x / 2)` vanishes at `Q = (pi, pi)` (geometrically filters out AF peak!)
    nuc_M = NuclearSite(
        "M_site",
        11.285,
        [(0, (0, 0), -11.5), (0, (1, 0), 3.2), (0, (-1, 0), 3.2), (0, (0, 1), 3.2), (0, (0, -1), 3.2)],
        note="On-site metal nucleus: F(π,π) = −24.3 T/μ_B (antiferromagnetic peak active)",
    )
    nuc_O = NuclearSite(
        "O_bridge",
        5.7719,
        [(0, (0, 0), 3.4), (0, (1, 0), 3.4)],
        note="Symmetric bridging oxygen: F(π,π) = 0 (antiferromagnetic peak geometrically filtered)",
    )

    u_regimes: Dict[str, Any] = {}
    for u_key, u_lbl, u_val in (
        ("u0p0", "Non-Interacting Fermi Gas (U/t = 0.00 · Korringa Baseline)", 0.00),
        ("u1p3", "Moderately Correlated Metal (U/t = 1.30)", 1.30),
        ("u1p60", "Near-Antiferromagnetic Spin-Fluctuation Metal (U/t = 1.60)", 1.60),
    ):
        kern = hubbard_kernel([0], u_val)
        alpha_s_list = []
        m_t1t, o_t1t = [], []
        m_k_pct, o_k_pct = [], []
        m_korr, o_korr = [], []
        for tk in temps_K:
            kt_dimless = (kb_eV_per_K * tk) / t_eV
            ns = normal_state(wtb, nk=128, kT=kt_dimless, density=0.86)
            eta_nmr = max(0.20 * kt_dimless, 0.008)
            res = nmr_observables(ns, kern, [nuc_M, nuc_O], energy_unit_eV=t_eV, eta=eta_nmr, check_broadening=True)
            alpha_s_list.append(float(res["alpha_spin"]))
            rm, ro = res["nuclei"][0], res["nuclei"][1]
            m_t1t.append(float(rm["inv_T1T_s_inv_K_inv"]))
            o_t1t.append(float(ro["inv_T1T_s_inv_K_inv"]))
            m_k_pct.append(100.0 * float(rm["K_spin"]))
            o_k_pct.append(100.0 * float(ro["K_spin"]))
            m_korr.append(float(rm["korringa_ratio"]))
            o_korr.append(float(ro["korringa_ratio"]))

        u_regimes[u_key] = {
            "label": u_lbl,
            "U_over_t": u_val,
            "alpha_spin": _round_list(alpha_s_list, 4),
            "M_inv_T1T": _round_list(m_t1t, 4),
            "O_inv_T1T": _round_list(o_t1t, 4),
            "M_K_spin_pct": _round_list(m_k_pct, 4),
            "O_K_spin_pct": _round_list(o_k_pct, 4),
            "M_korringa_ratio": _round_list(m_korr, 3),
            "O_korringa_ratio": _round_list(o_korr, 3),
        }

    print(f"[Tab 2] Spin-fluctuation NMR built in {time.perf_counter() - t0:.2f}s")
    return {
        "temperatures_K": temps_K,
        "t_meV": 250.0,
        "regimes": u_regimes,
    }


def build_tab3_mott_dmft() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Bethe lattice with `t_meV = 250.0` (`half_bandwidth D = 2 * t = 500 meV`, full bandwidth `W = 1000 meV`)
    t_meV = 250.0
    d_half = 500.0
    temp_K = 45.0
    u_over_d_grid = [0.4, 1.0, 1.6, 2.2, 2.8, 3.4]
    w_grid = np.linspace(-1350.0, 1350.0, 181, dtype=np.float64)

    ed_z, ed_docc, ed_s2 = [], [], []
    spectra_by_u: Dict[str, Any] = {}
    prev_bath = None
    for ud in u_over_d_grid:
        u_meV = ud * d_half
        dm = run_ed_dmft(
            U_meV=u_meV,
            t_meV=t_meV,
            temperature_K=temp_K,
            lattice="bethe",
            n_bath=4,
            n_matsubara=64,
            n_fit_matsubara=32,
            initial_bath=prev_bath,
            max_iter=35,
            tol_meV=2.0e-4,
            n_multistart=6,
            seed=42,
        )
        prev_bath = (dm.bath_energies_meV, dm.bath_hybridizations_meV)
        rf = dmft_real_frequency_spectrum(dm, omegas_meV=w_grid, method="pade", eta_broadening_meV=32.0)
        ed_z.append(float(dm.quasiparticle_weight_z))
        ed_docc.append(float(dm.double_occupancy))
        ed_s2.append(float(dm.local_moment_s2))
        u_key = f"{ud:.1f}"
        spectra_by_u[u_key] = {
            "U_over_D": ud,
            "U_meV": u_meV,
            "z_matsubara": round(float(dm.quasiparticle_weight_z), 4),
            "double_occupancy": round(float(dm.double_occupancy), 4),
            "local_moment_s2": round(float(dm.local_moment_s2), 4),
            "phase_diagnosis": str(dm.phase_diagnosis),
            "sum_rule_dyson": round(float(rf.sum_rule_dyson), 4),
            "a_loc_per_meV": _round_list(rf.spectral_A_loc_dyson_per_meV, 6),
        }

    # Two-site Bilayer-Rung Cellular DMFT (`t_perp = 180 meV`, `J_perp = 85 meV`) across the same `U / D` grid
    cdm_z_bond, cdm_docc, cdm_rung_ss = [], [], []
    for ud in u_over_d_grid:
        u_meV = ud * d_half
        cdm = run_bilayer_rung_cdmft(
            U_meV=u_meV,
            t_meV=t_meV,
            t_perp_meV=180.0,
            J_perp_meV=85.0,
            temperature_K=temp_K,
            lattice="bethe",
            n_bath=4,
            n_matsubara=64,
            n_fit_matsubara=32,
            max_iter=30,
            tol_meV=3.0e-4,
            n_multistart=4,
            seed=42,
        )
        cdm_z_bond.append(0.5 * (float(cdm.z_bonding) + float(cdm.z_antibonding)))
        cdm_docc.append(float(cdm.double_occupancy))
        cdm_rung_ss.append(float(cdm.rung_spin_corr_s0_dot_s1))

    print(f"[Tab 3] ED-DMFT + Bilayer-Rung CDMFT built in {time.perf_counter() - t0:.2f}s")
    return {
        "half_bandwidth_D_meV": d_half,
        "temperature_K": temp_K,
        "u_over_d_grid": u_over_d_grid,
        "omegas_meV": _round_list(w_grid, 2),
        "ed_dmft": {
            "z": _round_list(ed_z, 4),
            "double_occupancy": _round_list(ed_docc, 4),
            "local_moment_s2": _round_list(ed_s2, 4),
            "spectra_by_u": spectra_by_u,
        },
        "bilayer_cdmft": {
            "t_perp_meV": 180.0,
            "J_perp_meV": 85.0,
            "z_avg": _round_list(cdm_z_bond, 4),
            "double_occupancy": _round_list(cdm_docc, 4),
            "rung_s0_dot_s1": _round_list(cdm_rung_ss, 4),
        },
    }


def build_tab4_nambu_sc() -> Dict[str, Any]:
    t0 = time.perf_counter()
    kT_inst = 0.20
    t_ratios = [0.16, 0.25, 0.38, 0.52, 0.66, 0.78, 0.88, 0.95, 1.02, 1.12]
    kT_values = [kT_inst * r for r in t_ratios]
    nk_scf = 32
    nk_fine = 256

    configs = [
        (
            "bilayer_spm",
            "Bilayer Interlayer A₁g s_± (Sign-Reversing Full Gap)",
            layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.20, t_perp=1.20),
            with_intersite_terms(
                hubbard_kernel([0, 1], U=0.0),
                exchange_bonds=[(0, 1, (0, 0), 2.0)],
                exchange_origin="independent_exchange",
            ),
            1.70,
            NuclearSite("X", 10.0, [(0, (0, 0), 5.0)]),
        ),
        (
            "single_dwave",
            "Unconventional Nodal B₁g d_{x²−y²} (Antiferromagnetic Exchange)",
            layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.20),
            with_intersite_terms(
                hubbard_kernel([0], U=0.0),
                exchange_bonds=[(0, 0, (1, 0), 1.5), (0, 0, (0, 1), 1.5)],
                exchange_origin="independent_exchange",
            ),
            0.85,
            NuclearSite("X", 10.0, [(0, (0, 0), 5.0)]),
        ),
        (
            "single_spp",
            "Conventional Isotropic A₁g s_++ (Attractive-U BCS Reference)",
            layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.20),
            hubbard_kernel([0], U=-2.5),
            0.85,
            NuclearSite("X", 10.0, [(0, (0, 0), 5.0)]),
        ),
    ]

    def _yosida_ratio_fine(wtb_m: Any, delta_coarse: np.ndarray, kt_val: float, dens: float, channel: str = "singlet") -> float:
        d_fine = _resize_delta_fourier(delta_coarse, (nk_fine, nk_fine))
        bdg_f = run_nambu_bdg(
            wtb_m,
            None,
            kT=kt_val,
            nk=nk_fine,
            density=dens,
            channel=channel,
            pairing_source="fixed_gap",
            fixed_delta_k=d_fine,
            energy_unit="eV",
        )
        m_orb = int(bdg_f.h_k.shape[-1])
        ev_sc = bdg_f.evals
        ev_n = np.linalg.eigvalsh(bdg_f.h_k - bdg_f.mu_normal * np.eye(m_orb, dtype=np.complex128)[None, None, :, :])
        # Exact q = 0 Pauli spin susceptibility chi_s(q=0) = (1/Nk) sum_k sum_n (-df(E_n)/dE_n)
        # Note: Nambu spectrum has both +E and -E, so 0.5 * sum_{2M} (-df/dE) = sum_{M} (-df/dE)
        def _mdf_mean(e_arr: np.ndarray) -> float:
            x = np.clip(e_arr / (2.0 * kt_val), -300.0, 300.0)
            return float(np.mean(np.sum(1.0 / (4.0 * kt_val * (np.cosh(x) ** 2)), axis=-1)))

        chi_sc = 0.5 * _mdf_mean(ev_sc)
        chi_n = _mdf_mean(ev_n)
        return chi_sc / max(chi_n, 1.0e-300)

    states_out: Dict[str, Any] = {}
    nk_nmr = 96
    for key, label, wtb_m, kern_m, dens, nuc in configs:
        cal = calibrate_nambu_coupling_to_instability(
            wtb_m, kern_m, kT_inst=kT_inst, nk=nk_scf, density=dens, pairing_source="bare", energy_unit="eV"
        )
        v_scale = float(cal["vertex_scale"])

        # Solve converged order parameter on nk=32 across T, then evaluate fine-mesh Yosida Knight ratio (256x256)
        # and coherence-factor NMR 1/T1 (96x96) so Hebel-Slichter physics is converged in k-space.
        gaps_over_kt = []
        yosida_fine = []
        inv_t1_vals = []
        inv_t1t_vals = []
        inv_t1_ratio_same = []
        prev_b = None
        bdg_by_r: Dict[float, Any] = {}
        for r_val in sorted(t_ratios, reverse=True):
            kt_i = kT_inst * r_val
            b_i = run_nambu_bdg(
                wtb_m,
                kern_m,
                kT=kt_i,
                nk=nk_scf,
                density=dens,
                pairing_source="bare",
                vertex_scale=v_scale,
                initial_delta=(prev_b if (prev_b is not None and prev_b.superconducting and prev_b.converged) else None),
                energy_unit="eV",
            )
            if b_i.superconducting and b_i.converged:
                prev_b = b_i
            bdg_by_r[r_val] = b_i

        for r_val in t_ratios:
            kt_i = kT_inst * r_val
            b_i = bdg_by_r[r_val]
            gaps_over_kt.append(float(b_i.max_gap) / kT_inst)
            if b_i.superconducting:
                yosida_fine.append(_yosida_ratio_fine(wtb_m, b_i.delta_k, kt_i, dens))
            else:
                yosida_fine.append(1.0)
            d_nmr = _resize_delta_fourier(b_i.delta_k, (nk_nmr, nk_nmr))
            b_nmr = run_nambu_bdg(
                wtb_m,
                None,
                kT=kt_i,
                nk=nk_nmr,
                density=dens,
                pairing_source="fixed_gap",
                fixed_delta_k=d_nmr,
                energy_unit="eV",
            )
            nmr_res = superconducting_nmr_observables(
                b_nmr, [nuc], energy_unit_eV=1.0, eta=0.04, check_broadening=False
            )
            nmr_0 = nmr_res["nuclei"][0]
            inv_t1_vals.append(float(nmr_0["inv_T1_s_inv"]))
            inv_t1t_vals.append(float(nmr_0["inv_T1T_s_inv_K_inv"]))
            inv_t1_ratio_same.append(float(nmr_0["inv_T1_ratio_vs_normal_same_T"]))

        # Normalize 1/T1 and 1/(T1T) to T_inst (first normal-state point above T_inst, T/T_inst = 1.02)
        i_ref = t_ratios.index(1.02)
        t1_ref = max(inv_t1_vals[i_ref], 1.0e-300)
        t1t_ref = max(inv_t1t_vals[i_ref], 1.0e-300)
        inv_t1_norm = [v / t1_ref for v in inv_t1_vals]
        inv_t1t_norm = [v / t1t_ref for v in inv_t1t_vals]
        sc_ratios = [
            inv_t1_ratio_same[i]
            for i, r_val in enumerate(t_ratios)
            if r_val < 1.0 and bdg_by_r[r_val].superconducting
        ]
        hs_peak_ratio = max(sc_ratios) if sc_ratios else 1.0
        # Low-T spectroscopy at T / T_inst = 0.18 (kT = 0.036) on fine 256x256 mesh
        kT_low = 0.18 * kT_inst
        bdg_low_32 = run_nambu_bdg(
            wtb_m,
            kern_m,
            kT=kT_low,
            nk=nk_scf,
            density=dens,
            pairing_source="bare",
            vertex_scale=v_scale,
            initial_delta=bdg_by_r[0.16],
            energy_unit="eV",
        )
        d0_low = float(bdg_low_32.max_gap)
        d_low_fine = _resize_delta_fourier(bdg_low_32.delta_k, (nk_fine, nk_fine))
        bdg_low_fine = run_nambu_bdg(
            wtb_m,
            None,
            kT=kT_low,
            nk=nk_fine,
            density=dens,
            pairing_source="fixed_gap",
            fixed_delta_k=d_low_fine,
            energy_unit="eV",
        )
        spec = compute_superconducting_spectroscopy(
            bdg_low_fine,
            omega_max=2.6 * d0_low,
            n_omega=241,
            eta=0.055,
            kernel_type="gaussian",
        )
        i_w0 = int(np.argmin(np.abs(spec.omegas)))
        n0_norm = max(float(spec.dos_normal_per_spin[i_w0]), 1.0e-300)
        dos_over_n0 = spec.dos_per_spin / n0_norm

        # Electronic Raman on 96x96 mesh for clean sub-gap curves
        d_ram = _resize_delta_fourier(bdg_low_32.delta_k, (96, 96))
        bdg_ram = run_nambu_bdg(
            wtb_m,
            None,
            kT=kT_low,
            nk=96,
            density=dens,
            pairing_source="fixed_gap",
            fixed_delta_k=d_ram,
            energy_unit="eV",
        )
        ram = compute_superconducting_electronic_raman(
            bdg_ram,
            channels=("A1g", "B1g", "B2g"),
            omega_max=3.2 * d0_low,
            n_omega=141,
            eta=0.04,
        )

        # 2D BKT phase-stiffness estimate
        bkt = estimate_bkt_temperature(
            wtb_m,
            kern_m,
            kT_inst=kT_inst,
            nk=nk_scf,
            density=dens,
            pairing_source="bare",
            vertex_scale=v_scale,
            n_grid=10,
            energy_unit="eV",
        )
        bkt_pts = bkt["points"]
        cls = bdg_low_32.symmetry_classification or {}
        coherence_sign_preserving = bool(
            not bool(cls.get("is_s_plus_minus", False))
            and str(cls.get("irrep", "A1g")) in ("A1g", "Ag", "A")
            and str(spec.gap_morphology) != "nodal_v_shaped"
        )
        has_hs_peak = bool(coherence_sign_preserving and hs_peak_ratio > 1.15)
        states_out[key] = {
            "key": key,
            "label": label,
            "kT_inst": kT_inst,
            "two_delta0_over_kBTinst": round(2.0 * d0_low / kT_inst, 4),
            "max_gap_lowT": round(d0_low, 5),
            "condensation_energy_lowT": round(float(bdg_low_32.condensation_energy), 5),
            "irrep": str(cls.get("irrep", "A1g")),
            "is_s_plus_minus": bool(cls.get("is_s_plus_minus", False)),
            "gap_morphology": str(spec.gap_morphology),
            "zero_bias_dos_ratio": round(float(spec.zero_bias_dos_ratio), 5),
            "hebel_slichter_peak_ratio": round(float(hs_peak_ratio), 4),
            "has_hebel_slichter_peak": bool(has_hs_peak),
            "T_over_Tinst": t_ratios,
            "max_gap_over_kBTinst": _round_list(gaps_over_kt, 5),
            "inv_T1_over_T1_Tc": _round_list(inv_t1_norm, 5),
            "inv_T1T_over_T1T_Tc": _round_list(inv_t1t_norm, 5),
            "inv_T1_ratio_same_T": _round_list(inv_t1_ratio_same, 5),
            "yosida_knight_ratio": _round_list(yosida_fine, 5),
            "omegas_over_Delta0": _round_list(spec.omegas / d0_low, 5),
            "dos_over_N0": _round_list(dos_over_n0, 5),
            "didv_normalized": _round_list(spec.didv_normalized, 5),
            "T_BKT_over_Tinst": round(float(bkt["bkt_to_mean_field_ratio"]), 4),
            "phase_fluctuation_suppression": round(float(bkt["phase_fluctuation_suppression"]), 4),
            "bkt_T_over_Tinst": _round_list([p["T_over_Tinst"] for p in bkt_pts], 4),
            "phase_stiffness_over_kBTinst": _round_list([p["phase_stiffness_iso"] / kT_inst for p in bkt_pts], 5),
            "nk_line_over_kBTinst": _round_list([p["nk_line_2_over_pi_kT"] / kT_inst for p in bkt_pts], 5),
            "raman_omegas_over_Delta0": _round_list(ram.omegas / d0_low, 5),
            "raman_A1g_screened": _round_list(ram.chi_imag_screened["A1g"], 5),
            "raman_B1g_screened": _round_list(ram.chi_imag_screened["B1g"], 5),
            "raman_B2g_screened": _round_list(ram.chi_imag_screened["B2g"], 5),
            "raman_A1g_backflow_ratio": round(float(ram.backflow_suppression_ratio["A1g"]), 4),
        }

    print(f"[Tab 4] Ordered SC Nambu-BdG built in {time.perf_counter() - t0:.2f}s")
    return {
        "kT_inst": kT_inst,
        "states": states_out,
    }


def main() -> None:
    out_path = ROOT / "docs" / "fluctuation_sc_dmft_results.json"
    prov = eq.software_provenance()
    tab1 = build_tab1_fluctuation_pairing()
    tab1["software"] = prov
    tab2 = build_tab2_spin_fluctuation_nmr()
    tab2["software"] = prov
    tab3 = build_tab3_mott_dmft()
    tab3["software"] = prov
    tab4 = build_tab4_nambu_sc()
    tab4["software"] = prov
    payload = {
        "software": prov,
        "tab1": tab1,
        "tab2": tab2,
        "tab3": tab3,
        "tab4_nambu_sc": tab4,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
