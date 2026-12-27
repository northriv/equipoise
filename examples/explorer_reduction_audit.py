# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Audit of the Hilbert-space reductions behind the interactive explorers in `docs/`.

Writes `docs/explorer_reduction_audit.json`:

  - `software`: version / git commit that produced this file (`equipoise.software_provenance`).
  - `pages`: for every explorer page, how its data gets in (generated vs static HTML) and, for each
    exact-diagonalization calculation, which reduction the producing code uses.
  - `checks`: reduced-vs-unreduced comparisons that were actually executed here. The reference is an
    unreduced dense diagonalization of the full `2^N` space built in this script (no sector code
    from the library), so a residual is evidence only for the model and size named in that entry.

Calculations whose full Hilbert space does not fit a dense diagonalization are listed with
`"unreduced_comparison": "not performed"` and the reason; no agreement is claimed for them.

    PYTHONPATH=src python examples/explorer_reduction_audit.py
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

import equipoise as eq
from equipoise.bec_qcp import exact_honeycomb_cluster_thermodynamics
from equipoise.dmft import solve_finite_t_anderson_impurity
from equipoise.impurity import SpinHalfXXZChain
from equipoise.plateaus import FrustratedSpin2DModel

ROOT = pathlib.Path(__file__).resolve().parents[1]

# CODATA 2018, written out here so the reference does not share constants with the library.
KB_MEV_PER_K = 8.617333262e-2
MUB_MEV_PER_T = 5.7883818060e-2
R_GAS = 8.314462618


def unreduced_xxz_levels(n_sites: int, bonds: Sequence[Tuple[int, int, float, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    All `2^N` levels of `H = sum_b [J_xy (Sx Sx + Sy Sy) + J_z Sz Sz]` from one dense diagonalization of
    the full space, with the total `S^z` of each level read from its eigenvector. A generic small
    `-eps * S^z_tot` term lifts degeneracies between different `S^z` so the labels are sharp; it is
    removed from the returned energies. Returns `(energies, sz_total)`.
    """
    dim = 1 << n_sites
    states = np.arange(dim, dtype=np.int64)
    bits = ((states[:, None] >> np.arange(n_sites)[None, :]) & 1).astype(np.float64)  # 1 = down
    sz_site = 0.5 - bits
    sz_tot = sz_site.sum(axis=1)
    h = np.zeros((dim, dim), dtype=np.float64)
    diag = np.zeros(dim, dtype=np.float64)
    for u, v, j_xy, j_z in bonds:
        diag += float(j_z) * sz_site[:, u] * sz_site[:, v]
        anti = np.nonzero(bits[:, u] != bits[:, v])[0]
        np.add.at(h, (anti, anti ^ ((1 << u) | (1 << v))), 0.5 * float(j_xy))
    eps = 1.0e-3 * math.pi
    h[np.arange(dim), np.arange(dim)] += diag - eps * sz_tot
    w, vec = np.linalg.eigh(h)
    sz_lab = (vec * vec).T @ sz_tot
    sz_round = np.round(2.0 * sz_lab) / 2.0
    if float(np.max(np.abs(sz_lab - sz_round))) > 1.0e-8:
        raise RuntimeError("unreduced reference: eigenvectors are not S^z eigenstates; change eps")
    return w + eps * sz_round, sz_round


def check_triangular_plateau_sectors() -> Dict[str, Any]:
    """`frustrated_plateaus_nmr_explorer`: triangular `bernu_12` XXZ (Jz = 1.2), ground energy per S^z sector."""
    t0 = time.perf_counter()
    model = FrustratedSpin2DModel("triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.2)
    n = int(model.n_sites)
    lib = np.array(
        [
            model.exact_u1_sector_ed(
                nd, use_cpp=False, compute_correlations=False, compute_local_sz=False, compute_variance=False
            )["energy"]
            for nd in range(n + 1)
        ]
    )
    e_ref, sz_ref = unreduced_xxz_levels(n, [(b.u, b.v, b.j_xy, b.j_z) for b in model.bonds])
    ref = np.array([float(np.min(e_ref[sz_ref == 0.5 * n - nd])) for nd in range(n + 1)])
    return {
        "page": "frustrated_plateaus_nmr_explorer.html",
        "calculation": "triangular bernu_12 XXZ (J = 1, Jz = 1.2): ground energy of each S^z sector",
        "num_sites": n,
        "hilbert_dim": 1 << n,
        "reduction_checked": "U(1) S^z sectors (FrustratedSpin2DModel.exact_u1_sector_ed, pure-Python path)",
        "reference": "dense diagonalization of the full 2^12 space; S^z read from eigenvectors",
        "quantity": "E0(n_down), n_down = 0..12 [units of J]",
        "max_abs_residual": float(np.max(np.abs(lib - ref))),
        "same_size_as_page": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def check_honeycomb_xxz_thermodynamics() -> Dict[str, Any]:
    """`ybcl3_saturation_qcp_explorer` (`ed12_*`): 3x2 periodic honeycomb XXZ, M / S / C over a (T, H) grid."""
    t0 = time.perf_counter()
    l1, l2, j_xy, j_z, g = 3, 2, 0.42, 0.42 * 0.97, 3.6
    temps = [0.3, 1.0, 4.0]
    fields = [0.0, 2.0, 5.5, 7.0]
    lib = exact_honeycomb_cluster_thermodynamics(temps, fields, l1=l1, l2=l2, J_xy_meV=j_xy, J_z_meV=j_z, g_field=g)
    n = 2 * l1 * l2

    def site(r1: int, r2: int, sub: int) -> int:
        return 2 * ((r1 % l1) * l2 + (r2 % l2)) + sub

    bonds = []
    for r1 in range(l1):
        for r2 in range(l2):
            for d1, d2 in ((0, 0), (0, -1), (1, -1)):
                bonds.append((site(r1, r2, 0), site(r1 + d1, r2 + d2, 1), j_xy, j_z))
    e0, sz = unreduced_xxz_levels(n, bonds)
    m_ref = np.zeros((len(temps), len(fields)))
    s_ref = np.zeros_like(m_ref)
    c_ref = np.zeros_like(m_ref)
    for it, tk in enumerate(temps):
        beta = 1.0 / (KB_MEV_PER_K * tk)
        for ih, ht in enumerate(fields):
            e = e0 - g * MUB_MEV_PER_T * ht * sz
            de = e - e.min()
            p = np.exp(-beta * de)
            z = p.sum()
            p /= z
            e_mean = float(np.sum(p * de))
            m_ref[it, ih] = g * float(np.sum(p * sz)) / n
            s_ref[it, ih] = (R_GAS / n) * (math.log(z) + beta * e_mean)
            c_ref[it, ih] = (R_GAS / n) * beta * beta * float(np.sum(p * (de - e_mean) ** 2))
    return {
        "page": "ybcl3_saturation_qcp_explorer.html",
        "calculation": "3x2 periodic honeycomb spin-1/2 XXZ cluster thermodynamics (ed12)",
        "num_sites": n,
        "hilbert_dim": 1 << n,
        "parameters": {"J_xy_meV": j_xy, "J_z_meV": j_z, "g": g, "temperatures_K": temps, "fields_T": fields},
        "reduction_checked": (
            "U(1) S^z sectors with S^z -> -S^z reuse of sector spectra "
            "(bec_qcp.exact_honeycomb_cluster_thermodynamics)"
        ),
        "reference": "dense diagonalization of the full 2^12 space; S^z read from eigenvectors; own constants",
        "max_abs_residual_magnetization_muB_per_ion": float(np.max(np.abs(lib["magnetization_muB_per_ion"] - m_ref))),
        "max_abs_residual_entropy_J_per_mol_K": float(np.max(np.abs(lib["entropy_J_per_mol_K"] - s_ref))),
        "max_abs_residual_specific_heat_J_per_mol_K": float(np.max(np.abs(lib["specific_heat_J_per_mol_K"] - c_ref))),
        "same_size_as_page": True,
        "parameters_note": "parameters chosen here, not read from the page",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def check_xxz_chain_sector(n_sites: int = 12) -> Dict[str, Any]:
    """`haldane_tll_kondo_s2_explorer`: spin-1/2 chain sector ED, at a smaller size than the page (L = 16)."""
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    worst = 0.0
    for delta, two_sz in ((1.0, 0), (0.0, 0), (1.0, 2)):
        chain = SpinHalfXXZChain(n_sites, bc="periodic", J=1.0, delta=delta, sz_twice_target=two_sz)
        e_lib = float(chain.exact_sector_ed(compute_gap=False)["energy"])
        e_ref, sz_ref = unreduced_xxz_levels(
            n_sites, [(i, (i + 1) % n_sites, 1.0, delta) for i in range(n_sites)]
        )
        e_un = float(np.min(e_ref[sz_ref == 0.5 * two_sz]))
        worst = max(worst, abs(e_lib - e_un))
        rows.append({"delta": delta, "two_sz": two_sz, "E0_sector": e_lib, "E0_unreduced": e_un})
    return {
        "page": "haldane_tll_kondo_s2_explorer.html",
        "calculation": f"periodic spin-1/2 XXZ chain, L = {n_sites}: ground energy in a fixed S^z sector",
        "num_sites": n_sites,
        "hilbert_dim": 1 << n_sites,
        "reduction_checked": "U(1) S^z sector (impurity.SpinHalfXXZChain.exact_sector_ed)",
        "reference": f"dense diagonalization of the full 2^{n_sites} space; S^z read from eigenvectors",
        "cases": rows,
        "max_abs_residual": worst,
        "same_size_as_page": False,
        "size_note": "the page shows L = 16 (sector dim 12870, full dim 65536); checked here at L = 12 with the same code",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def check_anderson_impurity_lehmann_vs_unreduced() -> Dict[str, Any]:
    """`spectroscopy_arpes_rixs_explorer`: 4-orbital (n_bath = 3) Anderson impurity G_f(i*w_n) & A_f(w) at T = 15 K."""
    t0 = time.perf_counter()
    u_f, eps_f, v_hyb, t_b, temp_K = 3.2, -1.6, 0.55, 1.0, 15.0
    w_grid = np.linspace(-5.5, 5.5, 161, dtype=np.float64)
    eta = 0.24
    lib = solve_finite_t_anderson_impurity(
        [temp_K],
        U_f_meV=u_f,
        eps_f_meV=eps_f,
        bath_geometry="chain",
        n_bath=3,
        t_bath_meV=t_b,
        V_hyb_meV=v_hyb,
        n_matsubara=16,
        omegas_meV=w_grid,
        eta_broadening_meV=eta,
        method="exact_sector_lehmann",
        compute_susceptibility=False,
    )

    # Independent unreduced 2^8 = 256-state Jordan-Wigner Fock space (modes 0..3 = spin-up sites 0..3; 4..7 = spin-down sites 0..3)
    n_modes = 8
    dim = 1 << n_modes

    def cdag_mat(m: int) -> np.ndarray:
        out = np.zeros((dim, dim), dtype=np.float64)
        bit = 1 << m
        low_mask = bit - 1
        for st in range(dim):
            if (st & bit) == 0:
                sgn = -1.0 if ((st & low_mask).bit_count() & 1) else 1.0
                out[st | bit, st] = sgn
        return out

    cdags = [cdag_mat(m) for m in range(n_modes)]
    cs = [op.T for op in cdags]
    ns = [cdags[m] @ cs[m] for m in range(n_modes)]

    h_full = eps_f * (ns[0] + ns[4]) + u_f * (ns[0] @ ns[4])
    bonds_1b = [(0, 1, v_hyb), (1, 2, -t_b), (2, 3, -t_b)]
    for u, v, amp in bonds_1b:
        for sp_off in (0, 4):
            h_full += amp * (cdags[sp_off + u] @ cs[sp_off + v] + cdags[sp_off + v] @ cs[sp_off + u])

    ew, ev = np.linalg.eigh(h_full)
    beta = 1.0 / (KB_MEV_PER_K * temp_K)
    bw = np.exp(-beta * (ew - ew[0]))
    bw /= float(np.sum(bw))

    c_eig = ev.T @ cs[0] @ ev  # `<m | c_{f,up} | n>`
    c2 = c_eig * c_eig
    de_nm = ew[None, :] - ew[:, None]  # `E_n - E_m`
    weights_leh = (bw[:, None] + bw[None, :]) * c2
    wn = lib.matsubara_omegas_meV[0]
    gf_ref = np.sum(weights_leh[:, :, None] / (1j * wn[None, None, :] - de_nm[:, :, None]), axis=(0, 1))
    a_ref = np.sum(
        weights_leh[:, :, None] * (eta / math.pi) / (((w_grid[None, None, :] - de_nm[:, :, None]) ** 2) + eta * eta),
        axis=(0, 1),
    )

    return {
        "page": "spectroscopy_arpes_rixs_explorer.html",
        "calculation": "finite-T Anderson impurity (n_bath = 3 chain, U_f = 3.2 meV, T = 15 K): G_f(i*w_n) and A_f(w)",
        "num_sites": 4,
        "hilbert_dim": dim,
        "reduction_checked": "(N_up, N_down) canonical Fock sectors (dmft.solve_finite_t_anderson_impurity)",
        "reference": "unreduced 256x256 Jordan-Wigner dense diagonalization; own Boltzmann & Lehmann sum",
        "max_abs_residual_matsubara_greens": float(np.max(np.abs(lib.greens_f_matsubara[0] - gf_ref))),
        "max_abs_residual_spectral_A_per_meV": float(np.max(np.abs(lib.spectral_A_f_per_meV[0] - a_ref))),
        "same_size_as_page": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# Which reduction each page's exact-diagonalization data relies on (read from the producing code).
PAGES: List[Dict[str, Any]] = [
    {
        "page": "frustrated_plateaus_nmr_explorer.html",
        "data_entry": "static HTML with embedded constants",
        "exact_diagonalization": [
            {
                "calculation": "triangular bernu_12 (N = 12), kagome 3x3 torus (N = 27), kagome_36 (N = 36) sector ground energies",
                "code": "plateaus.FrustratedSpin2DModel.exact_u1_sector_ed",
                "reduction_used": "U(1) S^z sectors; translations and point group not used",
                "unreduced_comparison": "N = 12: see checks. N = 27, 36: not performed (full space 2^27, 2^36)",
            }
        ],
    },
    {
        "page": "haldane_tll_kondo_s2_explorer.html",
        "data_entry": "generated (impurity.render_haldane_tll_kondo_s2_html)",
        "exact_diagonalization": [
            {
                "calculation": "spin-1/2 chains L = 16; spin-1 chains L = 10, 11; Hubbard and Anderson-impurity chains L = 10",
                "code": "impurity.SpinHalfXXZChain / spin1.Spin1HaldaneChain / fermion.FermionicLatticeModel / impurity.SingleImpurityAndersonChain .exact_sector_ed",
                "reduction_used": "S^z sector (spins); (N_up, N_down) sector (fermions); momentum and reflection not used",
                "unreduced_comparison": "spin-1/2 chain at L = 12: see checks. Sizes shown on the page: not performed (full space 2^16, 3^10, 4^10)",
            }
        ],
    },
    {
        "page": "kitaev_jkh_3d_explorer.html",
        "data_entry": "static HTML; arrays from docs/kitaev_jkh_3d_phase_diagram_results.json",
        "exact_diagonalization": [
            {
                "calculation": "Kitaev-Heisenberg model in a [111] field, 3x3 cylinder (P = 18) and 4x2 torus (P = 16)",
                "code": "cpp JKGammaJ3CampsCpp.scan_jkh_grid_ed (full-space Lanczos)",
                "reduction_used": "none (full 2^P space)",
                "unreduced_comparison": "not applicable: the calculation is already unreduced",
            }
        ],
    },
    {
        "page": "kondo_doniach_pam_explorer.html",
        "data_entry": "generated (kondo.render_kondo_doniach_pam_html)",
        "exact_diagonalization": [
            {
                "calculation": "Kondo lattice chain L = 6; periodic Anderson chain L = 4, 5 (open boundaries)",
                "code": "kondo.KondoLatticeChain / kondo.PeriodicAndersonChain .exact_sector_ed",
                "reduction_used": "(N_c, 2 S^z) sector; (N_up, N_down) sector",
                "unreduced_comparison": "not performed (full space 2^16 .. 2^20; no unreduced reference written)",
            }
        ],
    },
    {
        "page": "multilayer_hubbard_sc_explorer.html",
        "data_entry": "generated (multilayer_hubbard.render_multilayer_hubbard_html)",
        "exact_diagonalization": [
            {
                "calculation": "bilayer 3x2x2 and trilayer 2x2x3 Hubbard clusters (12 sites, open boundaries)",
                "code": "multilayer_hubbard.MultilayerHubbardModel.exact_sector_ed",
                "reduction_used": "(N_up, N_down) sector; layer mirror symmetry measured but not used",
                "unreduced_comparison": "not performed (full space 4^12)",
            }
        ],
    },
    {
        "page": "random_singlet_nmr_explorer.html",
        "data_entry": "static HTML with embedded data",
        "exact_diagonalization": [
            {
                "calculation": "disordered chains L = 10 and kagome / honeycomb clusters P = 12, full spectrum per sample",
                "code": "disorder.run_disordered_spin_ensemble",
                "reduction_used": "U(1) S^z sectors, each diagonalized in full",
                "unreduced_comparison": "not performed in this script",
            }
        ],
    },
    {
        "page": "thermal_hall_explorer.html",
        "data_entry": "static HTML with embedded data",
        "exact_diagonalization": [
            {
                "calculation": "open kagome flake Kubo thermal Hall (P = 6)",
                "code": "thermal_hall.compute_open_cluster_kubo_thermal_hall",
                "reduction_used": "none (full 2^6 space)",
                "unreduced_comparison": "not applicable: the calculation is already unreduced",
            },
        ],
    },
    {
        "page": "ybcl3_saturation_qcp_explorer.html",
        "data_entry": (
            "static HTML with embedded data (generated by examples/generate_ybcl3_qcp_explorer_data.py "
            "and examples/build_ybcl3_qcp_explorer_html.py from docs/ybcl3_saturation_qcp_results.json; "
            "combines P = 12 sector ED, dilute magnon Bose-gas analytics, 2D Directed-Loop SSE QMC on "
            "N = 12, 72, 288 periodic honeycomb tori with worm chi_perp + interlayer RPA T_N(H), and "
            "direct 3D AA-stacked honeycomb SSE QMC on N = 128, 432 tori)"
        ),
        "exact_diagonalization": [
            {
                "calculation": "3x2 periodic honeycomb XXZ thermodynamics (P = 12, cross-checked against SSE QMC too)",
                "code": "bec_qcp.exact_honeycomb_cluster_thermodynamics",
                "reduction_used": "U(1) S^z sectors with S^z -> -S^z reuse",
                "unreduced_comparison": "see checks",
            },
        ],
    },
    {
        "page": "spin_wave_explorer.html",
        "data_entry": "static HTML with embedded data",
        "exact_diagonalization": [
            {
                "calculation": "1-magnon sector of bernu_12 (dim 12) used as a spin-wave cross-check",
                "code": "plateaus.FrustratedSpin2DModel.exact_u1_sector_ed",
                "reduction_used": "U(1) S^z sector",
                "unreduced_comparison": "covered by the N = 12 sector check (n_down = 1)",
            }
        ],
    },
    {
        "page": "spectroscopy_arpes_rixs_explorer.html",
        "data_entry": "static HTML with embedded data (generated by examples/generate_spectroscopy_explorer_data.py)",
        "exact_diagonalization": [
            {
                "calculation": "4-orbital (n_bath = 3) finite-T Anderson impurity reference spectrum A_f(w) at T = 15 K",
                "code": "dmft.solve_finite_t_anderson_impurity (exact_sector_lehmann)",
                "reduction_used": "(N_up, N_down) canonical Fock sectors",
                "unreduced_comparison": "see checks (full 4^4 = 256 space)",
            },
            {
                "calculation": "8-site Heisenberg ring Kramers-Heisenberg & UCL RIXS, 2x2 Kitaev torus & 4x4 J1-J2 square Raman, and 2x2 JKGamma S(q, w)",
                "code": "rixs_raman.compute_rixs_spectrum / rixs_raman.compute_magnetic_raman / mps_dynamics.run_zero_t_mps_dynamical_structure_factor",
                "reduction_used": "none (full 2^P space, P = 8 and P = 16)",
                "unreduced_comparison": "not applicable: the calculations are already unreduced",
            },
        ],
    },
    {
        "page": "quadrupolar_nqr_cef_explorer.html",
        "data_entry": "static HTML with embedded data (generated by examples/generate_quadrupolar_nqr_cef_data.py)",
        "exact_diagonalization": [
            {
                "calculation": "quadrupolar NQR / 10 T NMR nuclear-spin spectra (I = 3/2, 5/2, 7/2) and single-ion CEF + SOC multiplets (Co2+ dim 120, Ru3+ dim 6, Yb3+ dim 8)",
                "code": "resonance.simulate_nqr_internal_field_spectrum / single_ion.solve_single_ion",
                "reduction_used": "none for nuclear (2I+1) and rare-earth/t2g spaces; fixed electron-number Fock sector C(10, 7) = 120 for Co2+ 3d^7",
                "unreduced_comparison": "not applicable for single-nucleus / single-ion spaces",
            },
        ],
    },
    {
        "page": "fluctuation_sc_dmft_explorer.html",
        "data_entry": "static HTML with embedded data (generated by examples/generate_fluctuation_sc_dmft_data.py)",
        "exact_diagonalization": [
            {
                "calculation": "5-orbital (n_bath = 4) finite-T Anderson impurity inside ED-DMFT and Bilayer-Rung CDMFT self-consistency loops",
                "code": "dmft.run_ed_dmft / dmft.run_bilayer_rung_cdmft (exact_sector_lehmann)",
                "reduction_used": "(N_up, N_down) canonical Fock sectors (dim <= 100 within 4^5 = 1024)",
                "unreduced_comparison": "sector code checked at n_bath = 3 (4^4 = 256) in checks",
            },
        ],
    },
    {
        "page": "finite_t_symmetry_crossover_explorer.html",
        "data_entry": "static HTML with embedded data (generated by examples/generate_finite_t_symmetry_data.py)",
        "exact_diagonalization": [
            {
                "calculation": "2x2 J-K-Gamma + tilted B 5-solver benchmark (P = 8) and Symmetries Tab reduced vs unreduced S(q, w; T) (P = 8)",
                "code": "compare_finite_t_solvers (exact_full) / symmetry.SymmetryReducedSolver",
                "reduction_used": "Tab 1 reference is unreduced full 2^8; Tab 2 uses SymmetryReducedSolver irreps and verifies directly against unreduced full 2^8 (< 1e-13)",
                "unreduced_comparison": "performed inside generate_finite_t_symmetry_data.py (Tab 2 max |dS| < 1e-13)",
            },
            {
                "calculation": "bernu_12 triangular T = 0 magnetization staircase and N = 12 triangular / 2x2 kagome quantum C_v(T) in Tab 3",
                "code": "plateaus.FrustratedSpin2DModel.exact_u1_sector_ed / tpq.run_tpq_thermodynamics (exact_sector_cutoff=1024)",
                "reduction_used": "U(1) S^z sectors",
                "unreduced_comparison": "covered by the bernu_12 N = 12 sector check in checks",
            },
        ],
    },
    {"page": "honeycomb_2d_qmc_explorer.html", "data_entry": "static HTML; docs/honeycomb_2d_qmc_results.json", "exact_diagonalization": []},
    {"page": "hyperhoneycomb_3d_explorer.html", "data_entry": "static HTML; docs/hyperhoneycomb_3d_qmc_results.json", "exact_diagonalization": []},
    {"page": "spin_ice_explorer.html", "data_entry": "static HTML with embedded data", "exact_diagonalization": []},
    {"page": "kitaev_explorer.html", "data_entry": "static HTML with embedded data", "exact_diagonalization": []},
    {"page": "kitaev_thermo_sqw.html", "data_entry": "static HTML with embedded data", "exact_diagonalization": []},
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", default=str(ROOT / "docs" / "explorer_reduction_audit.json"))
    args = parser.parse_args()

    checks = [
        check_triangular_plateau_sectors(),
        check_honeycomb_xxz_thermodynamics(),
        check_xxz_chain_sector(),
        check_anderson_impurity_lehmann_vs_unreduced(),
    ]
    payload = {
        "software": eq.software_provenance(),
        "symmetry_reduced_solver_note": (
            "Only finite_t_symmetry_crossover_explorer.html (Tab 2) invokes equipoise.SymmetryReducedSolver "
            "(and compares it directly against an unreduced full-2^8 solver in the dataset itself). "
            "All other explorer pages use the conserved-quantum-number sectors of each page's own exact-diagonalization code."
        ),
        "pages": PAGES,
        "checks": checks,
    }
    out = pathlib.Path(args.output)
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for c in checks:
        res = {k: v for k, v in c.items() if k.startswith("max_abs_residual")}
        print(f"{c['page']}: {c['calculation']}\n    {res}  ({c['elapsed_s']} s)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
