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
    nk = 16
    nk_fs = 20

    presets_out: Dict[str, Any] = {}
    for key, label, n_lay, tp, t_perp, dens, u_val in presets_cfg:
        wtb = layered_stack_wannier(t=1.0, t_prime=tp, n_layers=n_lay, t_perp=t_perp)
        kern = hubbard_kernel(list(wtb.orbital_site_indices), u_val)
        ns = normal_state(wtb, nk=nk, kT=kT, density=dens)

        fp = run_fluctuation_pairing(wtb, kT=kT, density=dens, kernel=kern, nk=nk, nk_fs=nk_fs, n_eig=6)
        el = run_linearized_eliashberg(ns, kern, n_matsubara=12, nk_fs=nk_fs, n_eig=4)
        flx = run_flex(wtb, kern, kT=kT, density=dens, nk=nk, n_freq=24, max_iter=35, tol=1.0e-5)
        fg = run_flex_gap(flx, ns=ns, nk_fs=nk_fs, n_eig=4)

        fs = fp.fermi_surface
        # Fold fractional `[0, 1)` -> `k / pi in [-1, +1)` centered at Gamma
        k_over_pi = ((np.asarray(fs.k, dtype=np.float64) + 0.5) % 1.0 - 0.5) * 2.0
        g_rpa_raw = np.real(fp.solution.gaps[:, 0])
        # Fix canonical gauge: positive at max-|gap| point near `(+pi, 0)` (`kx > 0.5, |ky| < 0.5`) or max element
        i_anchor = int(np.argmax(np.abs(g_rpa_raw)))
        sgn0 = 1.0 if float(g_rpa_raw[i_anchor]) >= 0.0 else -1.0
        g_rpa = (sgn0 * g_rpa_raw) / max(1.0e-12, float(np.max(np.abs(g_rpa_raw))))

        # Eliashberg lowest positive Matsubara frequency `n_matsubara // 2`
        phi_arr = np.asarray(el["solution"].phi, dtype=np.complex128)
        iw0 = phi_arr.shape[1] // 2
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
        fp_c = run_fluctuation_pairing(wtb_c, kT=kT, density=1.78, kernel=kern_c, nk=nk, nk_fs=16, n_eig=6)
        b1_v, a1_v = 0.0, 0.0
        for cl_item in fp_c.classification:
            ev_v = float(cl_item["eigenvalues"][0])
            if cl_item["irrep"] == "B1g" and ev_v > b1_v:
                b1_v = ev_v
            if cl_item["irrep"] == "A1g" and ev_v > a1_v:
                a1_v = ev_v
        rpa_b1g.append(b1_v)
        rpa_a1g.append(a1_v)

        el_c = run_linearized_eliashberg(ns_c, kern_c, n_matsubara=12, nk_fs=16, n_eig=3)
        eli_lead.append(float(el_c["eigenvalues"][0]))

        flx_c = run_flex(wtb_c, kern_c, kT=kT, density=1.78, nk=nk, n_freq=24, max_iter=35, tol=1.0e-5)
        fg_c = run_flex_gap(flx_c, ns=ns_c, nk_fs=16, n_eig=3)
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
            ns = normal_state(wtb, nk=24, kT=kt_dimless, density=0.86)
            res = nmr_observables(ns, kern, [nuc_M, nuc_O], energy_unit_eV=t_eV, check_broadening=False)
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


def main() -> None:
    out_path = ROOT / "docs" / "fluctuation_sc_dmft_results.json"
    existing_tab4 = None
    if out_path.exists():
        existing_tab4 = json.loads(out_path.read_text(encoding="utf-8")).get("tab4_nambu_sc")
    payload = {
        "software": eq.software_provenance(),
        "tab1": build_tab1_fluctuation_pairing(),
        "tab2": build_tab2_spin_fluctuation_nmr(),
        "tab3": build_tab3_mott_dmft(),
    }
    if existing_tab4 is not None:
        payload["tab4_nambu_sc"] = existing_tab4
    out_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
