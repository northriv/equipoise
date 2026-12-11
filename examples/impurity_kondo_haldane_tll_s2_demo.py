# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
impurity_kondo_haldane_tll_s2_demo.py — Single-Impurity Anderson / Kondo Model,
Non-Magnetic Lattice Vacancies, Continued-Fraction Impurity Spectral Function A_f(omega),
and <S^2>(R) Distance-Dependence Benchmark Across Haldane SPT, 1D TLL, and Kondo Regimes.

Demonstrates:
  1. Multi-Regime <S^2>(R) Bipartite Spin Fluctuations & Lattice Vacancies:
     - Gapped S = 1 AKLT (beta_bq = 1/3) & Heisenberg Haldane chains (L = 12 PBC, 3^12 = 531,441):
       area-law saturation <S_R^2> -> 3/2 + (1/2)(-1/3)^{R-1} = 1.50000 (two boundary S = 1/2 moments),
       and non-magnetic site vacancy on an L = 13 periodic ring nucleating exponentially localized
       fractionalized S = 1/2 edge moments (<S_0^2> = 0, half-chain sum +0.50000 on each side).
     - Gapless 1D Tomonaga-Luttinger Liquids (S = 1/2 XX & Heisenberg L = 16 PBC, plus 1D repulsive
       Hubbard L = 10 PBC): unbounded CFT chord-logarithm growth ~ ln[(L/pi) sin(pi R / L)]
       [Song et al., Phys. Rev. B 85, 035409 (2012)], 2-cut PBC vs 1-cut vacancy slope halving,
       and repulsive Hubbard site-vacancy depletion (V_imp = 50.0).
  2. 1D Single-Impurity Anderson / Kondo Model (L = 10, P = 20 modes, sector dim = 63,504):
     - Reorthogonalized tridiagonal Lanczos retarded Green's function G_f^R(omega + i*eta) and
       spectral density A_f(omega) = -(1/pi) Im G_f^R(omega + i*eta): machine-precision non-interacting
       resolvent parity at U_f = 0, exact 0th-moment (int A(omega) d_omega = 1) and 1st-moment Hartree
       sum rules, Hubbard charge satellites near +-U_f/2 + central low-energy resonance, and real-space
       Kondo singlet screening cloud <S_cloud(R)^2> = <(S_f + sum_{r=1}^R s_r)^2>: <S_f^2> -> 0.
     - Head-to-head Canonical Sector ED vs 12-Coset Parity-Even (Z_2^F) Fermionic CAMPS on L = 8.
  3. 24-Qubit (L = 12, 4^12 = 16,777,216 Hilbert space) Symmetric Anderson-Kondo Sweep via C++20
     kamestm Cooperative 12-Coset Fermionic CAMPS, Algebraic Guardrails, and Zero-CDN HTML Explorers.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "cpp") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "cpp"))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from equipoise.fermion import FermionicLatticeModel  # noqa: E402
from equipoise.impurity import (  # noqa: E402
    SpinHalfXXZChain,
    compare_haldane_tll_kondo_s2_profiles,
    render_haldane_tll_kondo_s2_html,
)
from equipoise.lab import (  # noqa: E402
    HAS_CPP,
    QuantumLatticeModelSpec,
    SolverRefusalError,
    compare_solvers,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Equipoise Milestone 3: Impurity/Kondo & Haldane/TLL <S^2>(R) Demo")
    ap.add_argument(
        "--s2-html-out",
        type=str,
        default=str(pathlib.Path(REPO_ROOT) / "haldane_tll_kondo_s2_explorer.html"),
        help="Output path for standalone zero-CDN Haldane vs TLL vs Kondo <S^2>(R) HTML explorer",
    )
    ap.add_argument(
        "--scan-html-out",
        type=str,
        default="",
        help="Optional output path for standalone Anderson-Kondo U_f scan HTML report",
    )
    args = ap.parse_args()

    t_start = time.perf_counter()
    print("=" * 104)
    print("Equipoise Quantum Materials Lab — Impurity / Kondo Effects & Haldane vs TLL <S^2>(R) Distance Demo")
    print(f"C++20 Eigen + kamestm backend active: {HAS_CPP}")
    print("=" * 104)

    l_haldane = 10
    l_tll = 16
    l_hub = 10 if HAS_CPP else 8
    l_siam = 10 if HAS_CPP else 8

    # 1. Multi-regime <S^2>(R) benchmark across Haldane, TLL, and Kondo
    print(
        f"\n[1] <S^2>(R) Bipartite Spin-Fluctuation Profiles: Haldane (L={l_haldane}) vs TLL (L={l_tll}) vs Hubbard (L={l_hub})"
    )
    t1 = time.perf_counter()
    s2_payload = compare_haldane_tll_kondo_s2_profiles(
        l_haldane=l_haldane,
        l_tll_spin=l_tll,
        l_hubbard=l_hub,
        l_siam=l_siam,
        u_kondo=6.0,
        v_hyb=0.45,
        use_cpp=HAS_CPP,
    )
    dt_s2 = time.perf_counter() - t1

    ak = s2_payload["haldane"]["aklt_pbc"]
    heis_s1 = s2_payload["haldane"]["heisenberg_pbc"]
    vac_sz1 = s2_payload["haldane"]["heisenberg_vacancy_sz1"]
    print(
        f"  S=1 AKLT (L={l_haldane} PBC)     <S_R^2>[R=1..6] = "
        + ", ".join(f"{v:.5f}" for v in ak["block_s2_profile"][:6])
        + "  (analytic -> 1.50000)"
    )
    print(
        f"  S=1 Heisenberg (L={l_haldane} PBC) <S_R^2>[R=1..6] = "
        + ", ".join(f"{v:.5f}" for v in heis_s1["block_s2_profile"][:6])
        + "  (gapped area-law saturation)"
    )
    sz_prof = vac_sz1["local_sz"]
    half_act = (len(sz_prof) - 1) // 2
    left_edge_sum = sum(sz_prof[1 : 1 + half_act])
    right_edge_sum = sum(sz_prof[1 + half_act :])
    print(
        f"  S=1 Ring + Vacancy@0 (L={len(sz_prof)}, S_tot^z=+1): <S_0^2> = {vac_sz1['local_s2_profile'][0]:.4f}, "
        f"<S_1^z..S_4^z> = [{', '.join(f'{x:+.4f}' for x in sz_prof[1:5])}], "
        f"edge half-sums = ({left_edge_sum:+.5f}, {right_edge_sum:+.5f})"
    )

    xx_pbc = s2_payload["tll"]["spin_half_xx_pbc"]
    xx_vac = SpinHalfXXZChain(n_sites=l_tll + 1, bc="periodic", delta=0.0, vacancy_sites=[0]).exact_sector_ed()
    h_half_pbc = s2_payload["tll"]["spin_half_heisenberg_pbc"]
    h_half_vac = s2_payload["tll"]["spin_half_heisenberg_vacancy"]
    hub_pbc = s2_payload["tll"]["hubbard_1d_pbc"]
    print(
        f"  S=1/2 XX TLL (Delta=0, K=1, L={l_tll} PBC): <(S_R^z)^2> CFT slope = {xx_pbc['tll_cft_sz2_slope_fitted']:.5f} "
        f"(analytic 1/pi^2 = {xx_pbc['tll_cft_sz2_slope_analytic']:.5f}); "
        f"with 1 vacancy (1-cut OBC): {xx_vac['tll_cft_sz2_slope_fitted']:.5f} "
        f"(analytic 1/(2*pi^2) = {xx_vac['tll_cft_sz2_slope_analytic']:.5f})"
    )
    print(
        f"  S=1/2 Heisenberg TLL (Delta=1, K=1/2, L={l_tll} PBC): <S_R^2>[R=1..8] = "
        + ", ".join(f"{v:.4f}" for v in h_half_pbc["block_s2_profile"][:8])
    )
    print(
        f"    SU(2)_1 CFT asymptotic slope 3/(2*pi^2) = {h_half_pbc['tll_cft_s2_slope_analytic']:.5f}, "
        f"finite-L fitted slope = {h_half_pbc['tll_cft_s2_slope_fitted']:.5f} (marginal umklapp log enhancement); "
        f"1-vacancy slope = {h_half_vac['tll_cft_s2_slope_fitted']:.5f} (analytic 3/(4*pi^2) = {h_half_vac['tll_cft_s2_slope_analytic']:.5f})"
    )
    hub_vac = FermionicLatticeModel(
        "hubbard_1d", n_sites=8, bc="periodic", t=1.0, U=4.0, impurity_site=0, V_imp=50.0
    ).exact_sector_ed(compute_gap=False)
    print(
        f"  1D Hubbard TLL (L={l_hub} PBC, U/t=4.0): <S_R^2>[R=1..{l_hub // 2}] = "
        + ", ".join(f"{v:.4f}" for v in hub_pbc["block_s2_profile"][: l_hub // 2])
        + f" | V_imp=50@0 site depletion: <n_0>={hub_vac['local_density'][0]:.5f}, <S_0^2>={hub_vac['local_s2_profile'][0]:.5f}"
    )

    # 2. Single-Impurity Anderson / Kondo Spectral Function & Screening Cloud + ED vs 12-Coset CAMPS
    print(
        f"\n[2] 1D Single-Impurity Anderson / Kondo Model (L={l_siam}, P={2 * l_siam} modes, dim={s2_payload['siam']['u6_kondo_singlet']['sector_dimension']:,})"
    )
    sf = s2_payload["siam"]["u0_resonant_level"]
    sk = s2_payload["siam"]["u6_kondo_singlet"]
    print(
        f"  Free Resonant Level (U_f=0.0, V_hyb=0.45): E_0 = {sf['energy']:+.6f}, <S_f^2> = {sf['impurity_s2']:.5f}, "
        f"int A_f(w)dw = {sf['spectral_weight_sum']:.8f}, max |G_Lanczos - G_0| = {sf['noninteracting_gf_max_error']:.2e}"
    )
    print(
        f"  Symmetric Kondo Regime (U_f=6.0, eps_f=-3.0, V_hyb=0.45, Gamma_0={sk['hybridization_gamma0']:.4f}):\n"
        f"    E_0 = {sk['energy']:+.6f}, <n_f> = {sk['impurity_occupancy']:.5f}, <n_f,up n_f,dn> = {sk['impurity_double_occupancy']:.5f}, "
        f"<S_f^2> = {sk['impurity_s2']:.5f}, sum_{{r>=1}} <S_f.s_r> = {sk['impurity_bath_singlet_sum']:+.5f}, R_{{1/2}} = {sk['kondo_screening_half_radius']:.3f}\n"
        f"    <S_cloud(R)^2>[R=0..{l_siam - 1}] = [{', '.join(f'{v:.4f}' for v in sk['cumulative_screening_s2'])}]\n"
        f"    Spectral sum = {sk['spectral_weight_sum']:.10f}, |Delta mu_1| = {sk['spectral_first_moment_error']:.2e}, "
        f"A_f(0) = {sk['kondo_peak_A0']:.4f}, Hubbard satellite omega_+ = +{sk['hubbard_satellite_omega_pos']:.3f} "
        f"(A_max = {sk['hubbard_satellite_A_max']:.4f}), regime = {sk['regime_diagnosis']}  (elapsed {dt_s2:.2f} s)"
    )

    sp_cmp = QuantumLatticeModelSpec(family="anderson_impurity_1d", n_sites=8, bc_x="open", t=1.0, V_hyb=0.5, U=6.0)
    cmp8 = compare_solvers(sp_cmp, solvers=["ed", "camps"], chi_max=28, n_sweeps=10, n_trials=2, seed=42)
    ed8 = cmp8["runs"]["ed"]["observables"]
    cm8 = cmp8["runs"]["camps"]["observables"]
    err8 = cmp8["comparison"]["per_solver"]["camps"]["abs_energy_error_per_spin"]
    var8 = cmp8["runs"]["camps"]["certificate"]["energy_variance_per_spin2"]
    print(
        f"\n  Head-to-Head Sector ED vs 12-Coset Z_2^F Fermionic CAMPS (L=8, P=16 modes, U_f=6.0, V_hyb=0.5, chi=28):\n"
        f"    ED    : E_0/P = {ed8['energy_per_spin']:+.8f}, <S_f^2> = {ed8['impurity_s2']:.5f}, "
        f"sum <S_f.s_r> = {ed8['impurity_bath_singlet_sum']:+.5f}, <S_cloud(L-1)^2> = {ed8['total_spin_s2']:.5f}\n"
        f"    CAMPS : E_0/P = {cm8['energy_per_spin']:+.8f} (|dE|/P = {err8:.2e}, sigma_H^2/P^2 = {var8:.2e}), "
        f"<(-1)^N> = {cm8['fermion_parity']:+.6f}, <S_f^2> = {cm8['impurity_s2']:.5f}, "
        f"sum <S_f.s_r> = {cm8['impurity_bath_singlet_sum']:+.5f}, <S_cloud(L-1)^2> = {cm8['total_spin_s2']:.5f}"
    )

    # 3. 24-qubit (L = 12) kamestm symmetric U_f sweep + guardrails + HTML export
    l_scan = 12 if HAS_CPP else 8
    print(
        f"\n[3] Symmetric Anderson-Kondo Crossover Sweep (L={l_scan}, P={2 * l_scan} spin-orbitals, 4^{l_scan}={4 ** l_scan:,} Hilbert space, eps_f=-U_f/2)"
    )
    sp_scan = QuantumLatticeModelSpec(family="anderson_impurity_1d", n_sites=l_scan, bc_x="open", t=1.0, V_hyb=0.5)
    sc = scan_parameter(
        sp_scan,
        param_name="U",
        values=[0.0, 2.0, 4.0, 6.0, 8.0],
        solvers=["camps"],
        chi_max=28,
        n_sweeps=9,
        n_trials=2,
        seed=42,
    )
    for pt in sc["points"]:
        u_v = pt["param_value"]
        run_c = pt["runs"]["camps"]
        ob_c = run_c["observables"]
        var_c = run_c.get("energy_variance_per_spin2") or run_c["certificate"]["energy_variance_per_spin2"]
        print(
            f"  U_f = {u_v:4.1f} (eps_f = {ob_c['eps_f']:+4.1f}): E_0/P = {ob_c['energy_per_spin']:+.6f}, "
            f"sigma_H^2/P^2 = {var_c:.2e}, <S_f^2> = {ob_c['impurity_s2']:.4f}, "
            f"sum <S_f.s_r> = {ob_c['impurity_bath_singlet_sum']:+.4f}, <n_f,up n_f,dn> = {ob_c['impurity_double_occupancy']:.4f}, "
            f"regime = {ob_c['regime_diagnosis']}"
        )
    print(f"  Sweep wall time: {sc['wall_time_s']:.3f} s")

    # Guardrail verification
    for bad_s in ("majorana_qmc", "aklt_exact"):
        try:
            run_experiment(sp_cmp, solver=bad_s)
            raise AssertionError(f"Expected SolverRefusalError for {bad_s}")
        except SolverRefusalError as exc:
            print(f"  [Guardrail OK] Refused '{bad_s}': {str(exc).splitlines()[0][:96]}...")

    s2_payload = dict(s2_payload)
    s2_payload["software_provenance"] = __import__("equipoise").software_provenance()
    s2_html = render_haldane_tll_kondo_s2_html(s2_payload)
    out_p = pathlib.Path(args.s2_html_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(s2_html, encoding="utf-8")
    print(f"\n  Exported standalone zero-CDN <S^2>(R) & A_f(omega) HTML explorer -> {out_p} ({len(s2_html):,} bytes)")

    if args.scan_html_out:
        sc_html = render_experiment_html(sc)
        sc_p = pathlib.Path(args.scan_html_out)
        sc_p.parent.mkdir(parents=True, exist_ok=True)
        sc_p.write_text(sc_html, encoding="utf-8")
        print(f"  Exported standalone Anderson-Kondo U_f scan HTML report -> {sc_p} ({len(sc_html):,} bytes)")

    print(f"\nTotal demo elapsed time: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
