# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Generates certified numerical datasets for `docs/finite_t_symmetry_crossover_explorer.html`
from Equipoise's finite-temperature solver hierarchy, automatic symmetry-reduction engine,
and classical `O(3)` parallel-tempering Monte Carlo engine:

  1. Multi-solver finite-temperature cross-verification (`compare_finite_t_solvers` + `run_tpq_thermodynamics`)
     on a non-integrable `2x2` `J-K-Gamma` honeycomb torus in a tilted magnetic field where `[H, M_z] != 0`:
       - Exact Full `2^8`, Two-Krylov `FTLM`, Forward-Tangent Bessel-Chebyshev `cTPQ`, Microcanonical `mTPQ`,
         `Purification` MPS, and `METTS`,
       - Direct demonstration of why forward-tangent Kubo susceptibility `chi_zz^Kubo(T)` is required when
         `[H, M_z] != 0` by comparing against the naive equal-time Curie variance `beta (<M_z^2> - <M_z>^2)`,
       - Large-cluster `O(D)`-memory `N = 18` (`3x3` Kagome antiferromagnet, `dim = 2^18 = 262,144`)
         `cTPQ` vs `mTPQ` canonical Legendre ensemble-equivalence benchmark.
  2. Automatic symmetry discovery & Wigner-Eckart / spin-space-group irrep block reduction
     (`discover_symmetries`, `build_irrep_decomposition`, `SymmetryReducedSolver`,
     `verify_symmetry_reduction_against_unreduced`) across four symmetry regimes:
       - `SU(2) x T_12 x D_2` isotropic 12-site Heisenberg ring (`dim = 4,096 -> largest block = 25`),
       - `U(1)_Sz x T x D_6` `bernu_12` triangular XXZ cluster (`dim = 4,096`),
       - Hidden tilted `U(1)_n` (`n || [111]`) rotated spin-exchange ring (`L = 10`, `dim = 1,024`),
       - Coupled spin-space group (`J_{g(i)g(j)} = R_g J_ij R_g^T`, no continuous spin symmetry) `2x2` `J-K-Gamma` torus,
     including selection-rule `3x3` `S(q, omega; T)` overlaid against unreduced full-space dynamics.
  3. Quantum (`S = 1/2` `cTPQ` & `U(1)_Sz` ED) vs Classical `O(3)` vector-spin Parallel-Tempering Monte Carlo
     (`compare_quantum_and_classical_plateaus` & `run_classical_spin_mc`) on frustrated 2D triangular and kagome
     antiferromagnets: zero-point vs thermal order-by-disorder `1/3` `uud` magnetization plateau and Third-Law
     quantum `C_v(T) -> 0` vs classical equipartition (`C_v / k_B -> 1` on triangular vs `11/12` quartic
     weathervane zero modes on kagome).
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
from equipoise.classical_mc import (
    compare_quantum_and_classical_plateaus,
    run_classical_spin_mc,
)
from equipoise.plateaus import FrustratedSpin2DModel
from equipoise.symmetry import (
    SymmetryReducedSolver,
    build_irrep_decomposition,
    verify_symmetry_reduction_against_unreduced,
)
from equipoise.thermo_dynamics import run_finite_t_spin_dynamics
from equipoise.metts import run_metts_thermodynamics
from equipoise.tpq import run_tpq_thermodynamics

KB_MEV_PER_K = 8.617333262e-2
MUB2_PER_MEV_TO_EMU_MOL = 0.03232776158


def _round_list(arr: Any, ndigits: int = 5) -> Any:
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return None if not math.isfinite(float(a)) else round(float(a), ndigits)
    if a.ndim == 1:
        return [None if not math.isfinite(float(x)) else round(float(x), ndigits) for x in a]
    return [_round_list(sub, ndigits=ndigits) for sub in a]


def _exact_naive_curie_vs_kubo_chi_zz(spec: eq.SpinModelSpec, temps_K: np.ndarray) -> np.ndarray:
    """
    Computes the naive equal-time Curie variance estimator `(1 / N) * beta * (<M_z^2>_T - <M_z>_T^2)`
    in `emu / mol` from exact `2^8` diagonalization (`M_z = g * sum_i S_i^z`, `g = 2`), illustrating
    its `1 / T` failure when `[H, M_z] != 0` compared with the true Kubo susceptibility!
    """
    from equipoise.mps_dynamics import build_pauli_hamiltonian

    h_tab, _, _ = build_pauli_hamiltonian(spec)
    p = int(h_tab.num_qubits)
    dim = 1 << p
    paulis = {
        (0, 0): np.eye(2, dtype=np.complex128),
        (1, 0): np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        (0, 1): np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        (1, 1): np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    }
    hd = np.zeros((dim, dim), dtype=np.complex128)
    sw = h_tab.signed_weights()
    for r in range(h_tab.num_terms):
        if abs(float(sw[r])) <= 1.0e-16:
            continue
        c = np.array([[float(sw[r])]], dtype=np.complex128)
        for q in range(p):
            c = np.kron(c, paulis[(int(h_tab.x_bits[r, q]), int(h_tab.z_bits[r, q]))])
        hd += c
    hd = 0.5 * (hd + hd.conj().T)
    ew, ev = np.linalg.eigh(hd)
    # Total magnetic moment `M_z = g * sum_i S_i^z = sum_i sigma_i^z` (`g = 2`)
    states = np.arange(dim, dtype=np.int64)
    bits = ((states[:, None] >> np.arange(p - 1, -1, -1)[None, :]) & 1).astype(np.float64)
    mz_diag = np.sum(1.0 - 2.0 * bits, axis=1)  # eigenvalues of `sum_i sigma_i^z`
    mz_eig = np.real(np.sum(np.conj(ev) * (mz_diag[:, None] * ev), axis=0))
    mz2_eig = np.real(np.sum(np.conj(ev) * ((mz_diag * mz_diag)[:, None] * ev), axis=0))

    e0 = float(ew[0])
    out = np.zeros(temps_K.size, dtype=np.float64)
    for it, tk in enumerate(temps_K):
        beta = 1.0 / (KB_MEV_PER_K * float(tk))
        w = np.exp(np.clip(-beta * (ew - e0), -500.0, 0.0))
        w /= float(np.sum(w))
        m1 = float(np.sum(w * mz_eig))
        m2 = float(np.sum(w * mz2_eig))
        chi_ion = (beta / float(p)) * max(0.0, m2 - m1 * m1)
        out[it] = MUB2_PER_MEV_TO_EMU_MOL * chi_ion
    return out


def build_tab1_finite_t_solvers() -> Dict[str, Any]:
    t0 = time.perf_counter()
    temps_8 = np.array([2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0], dtype=np.float64)
    # Non-integrable 2x2 J-K-Gamma honeycomb torus in a tilted field (`[H, M_z] != 0`!)
    sp8 = eq.SpinModelSpec(
        family="jkgamma_j3",
        l1=2,
        l2=2,
        boundary="torus",
        J=-0.40,
        K=1.40,
        Gamma=0.55,
        B_cubic=(0.45, -0.25, 0.30),
    )
    cmp = eq.compare_finite_t_solvers(
        sp8,
        temperatures_K=temps_8,
        solvers=("exact_full", "purification", "ftlm", "tpq"),
        chi_max=80,
        ftlm_samples=24,
        ftlm_krylov_dim=36,
        tpq_samples=16,
        seed=42,
    )
    t_metts0 = time.perf_counter()
    rm_metts = run_metts_thermodynamics(
        sp8,
        temps_8,
        chi_max=80,
        n_samples=64,
        n_warmup=3,
        compute_susceptibility=True,
        seed=42,
    )
    metts_elapsed = time.perf_counter() - t_metts0
    naive_curie = _exact_naive_curie_vs_kubo_chi_zz(sp8, temps_8)

    solvers_p8: Dict[str, Any] = {}
    for s_name in ("exact_full", "ftlm", "tpq", "purification"):
        rn = cmp.runs[s_name]
        solvers_p8[s_name] = {
            "u_meV": _round_list(rn["u_meV"], 5),
            "cv_J_mol_K": _round_list(rn["cv_J_mol_K"], 4),
            "s_J_mol_K": _round_list(rn["s_J_mol_K"], 4),
            "chi_zz_kubo_emu_mol": _round_list(rn["chi_zz_emu_per_mol"], 5),
            "max_energy_diff_meV": round(float(rn.get("max_abs_energy_diff_meV", 0.0)), 5),
            "max_chi_diff_emu_mol": round(float(rn.get("max_abs_chi_zz_diff_emu_mol", 0.0)), 6),
            "elapsed_s": round(float(rn["elapsed_s"]), 3),
        }
    u_ref_arr = np.asarray(cmp.runs["exact_full"]["u_meV"], dtype=np.float64)
    chi_ref_arr = np.asarray(cmp.runs["exact_full"]["chi_zz_emu_per_mol"], dtype=np.float64)
    metts_chi_zz = rm_metts.chi_kubo_tensor_emu_per_mol[:, 2, 2]
    metts_chi_zz_err = rm_metts.chi_kubo_tensor_err_emu_per_mol[:, 2, 2]
    solvers_p8["metts"] = {
        "u_meV": _round_list(rm_metts.internal_energy_per_site_meV, 5),
        "u_err_meV": _round_list(rm_metts.internal_energy_err_meV, 5),
        "cv_J_mol_K": _round_list(rm_metts.specific_heat_J_per_mol_K, 4),
        "cv_err_J_mol_K": _round_list(rm_metts.specific_heat_err_J_per_mol_K, 4),
        "s_J_mol_K": None,
        "chi_zz_kubo_emu_mol": _round_list(metts_chi_zz, 5),
        "chi_zz_err_emu_mol": _round_list(metts_chi_zz_err, 5),
        "max_energy_diff_meV": round(float(np.max(np.abs(rm_metts.internal_energy_per_site_meV - u_ref_arr))), 5),
        "max_chi_diff_emu_mol": round(float(np.max(np.abs(metts_chi_zz - chi_ref_arr))), 6),
        "elapsed_s": round(float(metts_elapsed), 3),
    }

    # Beyond-dense-ED `N = 18` (`3 x 2` Kagome antiferromagnet, `2^18 = 262,144` states): full-space `cTPQ` vs `mTPQ`
    temps_18 = np.array([2.0, 3.0, 4.5, 6.8, 10.0, 15.0, 22.0, 34.0, 52.0], dtype=np.float64)
    kag18 = FrustratedSpin2DModel("kagome_2d", l1=3, l2=2, J=1.5, Jz=1.5)
    tpq18 = run_tpq_thermodynamics(
        kag18,
        temps_18,
        ensemble="both",
        use_u1_sectors=False,
        n_samples=4,
        seed=42,
    )
    eq_audit = tpq18.ensemble_equivalence_audit or {}

    print(f"[Tab 1] 5-solver cross-audit + N=18 Kagome cTPQ/mTPQ built in {time.perf_counter() - t0:.2f}s")
    return {
        "p8_benchmark": {
            "temperatures_K": _round_list(temps_8, 2),
            "solvers": solvers_p8,
            "naive_curie_chi_zz_emu_mol": _round_list(naive_curie, 5),
        },
        "kagome18_tpq": {
            "num_sites": 18,
            "hilbert_dim": 262144,
            "J_meV": 1.5,
            "temperatures_K": _round_list(temps_18, 2),
            "ctpq_cv": _round_list(tpq18.specific_heat_J_per_mol_K, 4),
            "ctpq_cv_err": _round_list(tpq18.specific_heat_err_J_per_mol_K, 4),
            "mtpq_cv": _round_list(tpq18.mtpq_canonical_cv_J_mol_K, 4),
            "ctpq_s": _round_list(tpq18.entropy_J_per_mol_K, 4),
            "mtpq_s": _round_list(tpq18.mtpq_canonical_s_J_mol_K, 4),
            "ctpq_u": _round_list(tpq18.internal_energy_per_site_meV, 5),
            "mtpq_u": _round_list(tpq18.mtpq_canonical_u_per_site_meV, 5),
            "legendre_max_du_meV": float(f"{float(eq_audit.get('ctpq_vs_mtpq_legendre_max_du_meV', 0.0)):.2e}"),
            "ensemble_max_du_meV": round(float(eq_audit.get("microcanonical_vs_canonical_max_du_meV", 0.0)), 5),
            "elapsed_s": round(float(tpq18.elapsed_s), 2),
        },
    }


def build_tab2_automatic_symmetry() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 1) SU(2) x T_12 x D_2 isotropic 12-site Heisenberg ring (`dim = 4,096`)
    sp_su2_12 = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=12, boundary="periodic", J=1.5)
    # 2) U(1)_Sz x T x D_6 triangular `bernu_12` XXZ (`dim = 4,096`)
    tri12 = eq.SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0, Jz=1.35)
    # 3) Hidden tilted `U(1)_n` (`n || [1, 1, 1] / sqrt(3)`): 10-site ring with rotated XXZ tensor `R J_diag R^T`!
    n_hat = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    j_tilt = 1.0 * np.eye(3) + 0.55 * np.outer(n_hat, n_hat)
    g_tilt10 = eq.CrystalSpinGraph.from_unit_cell(
        [[1.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0]],
        [(0, 0, [1], j_tilt)],
        shape=(10,),
        bc="periodic",
        optimize_1d_ordering=False,
    )
    sp_tilt10 = g_tilt10.to_spec()
    # 4) Coupled spin-space group (`J_{g(i)g(j)} = R_g J_ij R_g^T`, no continuous spin symmetry): 2x2 J-K-Gamma torus (`dim = 256`)
    sp_ssg8 = eq.SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, boundary="torus", J=-0.35, K=1.2, Gamma=0.40)

    models_cfg = [
        ("su2_ring12", "12-Site Isotropic Heisenberg Ring (SU(2) × T₁₂ × D₂)", sp_su2_12, False),
        ("u1_tri12", "12-Site Triangular bernu_12 XXZ (U(1)_Sz × T × D₆)", tri12, False),
        ("tilted_u1_10", "10-Site [111]-Rotated Exchange Ring (Hidden Tilted U(1)_n̂ × T₁₀)", sp_tilt10, False),
        ("ssg_jkg8", "8-Site 2×2 J-K-Γ Honeycomb Torus (Coupled Spin-Space Group)", sp_ssg8, True),
    ]

    models_out: Dict[str, Any] = {}
    for key, label, sp_item, run_full_verify in models_cfg:
        dec = build_irrep_decomposition(sp_item)
        cert = dec.certificate
        disc = dec.discovery
        b_sorted = sorted([int(d) for d in cert.block_dimensions], reverse=True)
        entry: Dict[str, Any] = {
            "label": label,
            "num_sites": int(disc.num_sites),
            "original_dim": int(cert.original_hilbert_dim),
            "largest_block": int(cert.largest_block),
            "num_blocks": int(cert.num_blocks),
            "reduction_ratio": round(float(cert.dimension_reduction_ratio), 2),
            "continuous_symmetry": str(disc.continuous_spin_symmetry),
            "conserved_axis": _round_list(disc.conserved_u1_axis, 4) if disc.conserved_u1_axis is not None else None,
            "detected_symmetries": list(cert.detected_symmetries),
            "max_leakage_meV": float(f"{float(cert.max_block_leakage_meV):.2e}"),
            "sorted_block_dims": b_sorted[:28],
        }
        if run_full_verify:
            ver = verify_symmetry_reduction_against_unreduced(
                sp_item, temperatures_K=(6.0, 18.0), check_dynamics=True, eta_broadening_meV=0.25
            )
            entry["spectral_residual_meV"] = float(f"{float(ver['spectral_residual_meV']):.2e}")
            entry["sqw_max_diff"] = float(f"{float(ver['dynamics_comparison']['sqw_tensor_max_abs_diff']):.2e}")
        models_out[key] = entry

    # Also store the explicit `S_tot(q = M, omega; T = 8 K)` curve from `SymmetryReducedSolver` vs unreduced full-2^8 solver
    # for BOTH an `SU(2)` 8-site Heisenberg ring (`q = pi`) and the `2x2` `J-K-Gamma` spin-space-group torus (`q = M`)!
    w_dyn = np.linspace(-4.0, 6.0, 121, dtype=np.float64)
    dyn_checks: Dict[str, Any] = {}
    for d_key, d_lbl, sp_d, q_arr in (
        ("su2_ring8", "8-Site SU(2) Heisenberg Ring (q = π, T = 10 K): Wigner–Eckart vs Unreduced 2⁸", eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=1.5), np.array([[math.pi]])),
        ("ssg_jkg8", "8-Site J-K-Γ Honeycomb Torus (q = M, T = 10 K): Spin-Space Irreps vs Unreduced 2⁸", sp_ssg8, np.array([[2.0 * math.pi / math.sqrt(3.0), 0.0]])),
    ):
        red_s = SymmetryReducedSolver(sp_d)
        r_red = red_s.solve_dynamical_correlations(
            [10.0], omegas_meV=w_dyn, q_vectors=q_arr, t_max_meV_inv=7.0, dt_meV_inv=0.08, eta_broadening_meV=0.28
        )
        r_unr = run_finite_t_spin_dynamics(
            sp_d, [10.0], omegas_meV=w_dyn, q_vectors=q_arr, method="exact_lehmann", t_max_meV_inv=7.0, dt_meV_inv=0.08, eta_broadening_meV=0.28
        )
        sq_red = np.real(r_red.sqw_total[0, 0])
        sq_unr = np.real(r_unr.sqw_total[0, 0])
        dyn_checks[d_key] = {
            "label": d_lbl,
            "reduced_sqw": _round_list(sq_red, 5),
            "unreduced_sqw": _round_list(sq_unr, 5),
            "max_abs_diff": float(f"{float(np.max(np.abs(sq_red - sq_unr))):.2e}"),
        }

    print(f"[Tab 2] Automatic symmetry discovery & irrep reduction built in {time.perf_counter() - t0:.2f}s")
    return {
        "models": models_out,
        "omegas_dyn_meV": _round_list(w_dyn, 3),
        "dynamics_checks": dyn_checks,
    }


def build_tab3_quantum_classical_crossover() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 1) Triangular 1/3 `uud` magnetization plateau: quantum `S = 1/2` (`bernu_12` T = 0) vs classical `O(3)` (`T = 0` exact linear & finite-T thermal order-by-disorder!)
    qc_plat = compare_quantum_and_classical_plateaus(
        J_meV=1.0,
        classical_l=6,
        classical_temperatures_K=(0.18, 2.0),  # `T = 0.18 K` (~0.06 J S^2: sharp thermal uud plateau!) vs `2.0 K` (melted)
        n_therm=600,
        n_sweeps=1200,
        seed=42,
    )

    # 2) Specific heat `C_v(T) / R` (`= C_v / (N k_B)`): Quantum `S = 1/2` (`cTPQ`) vs Classical `O(3)` MC (`S = 1/2` exchange scale `J = 1.5 meV`)
    #    across two decades of temperature `0.05 .. 50 K` (`J S^2 = 0.375 meV = 4.35 K`)!
    temps_cv = np.array([0.08, 0.18, 0.40, 0.80, 1.25, 2.5, 5.5, 12.0, 25.0, 50.0], dtype=np.float64)
    r_gas = 8.314462618

    tri_q_mod = FrustratedSpin2DModel("triangular_2d", cluster_preset="bernu_12", J=1.5, Jz=1.5)
    tri_q_tpq = run_tpq_thermodynamics(tri_q_mod, temps_cv, ensemble="ctpq", use_u1_sectors=True, exact_sector_cutoff=1024, n_samples=4, seed=42)
    tri_c_spec = eq.SpinModelSpec(family="triangular_2d", l1=6, l2=6, boundary="torus", J=1.5, Jz=1.5)
    tri_c_mc = run_classical_spin_mc(tri_c_spec, temps_cv, n_therm=1500, n_sweeps=4000, n_overrelaxation=5, seed=42)

    kag_q_mod = FrustratedSpin2DModel("kagome_2d", l1=2, l2=2, J=1.5, Jz=1.5)
    kag_q_tpq = run_tpq_thermodynamics(kag_q_mod, temps_cv, ensemble="ctpq", use_u1_sectors=True, exact_sector_cutoff=1024, n_samples=4, seed=42)
    kag_c_spec = eq.SpinModelSpec(family="kagome_2d", l1=6, l2=6, boundary="torus", J=1.5, Jz=1.5)
    kag_c_mc = run_classical_spin_mc(kag_c_spec, temps_cv, n_therm=2000, n_sweeps=5000, n_overrelaxation=6, seed=42)

    print(f"[Tab 3] Quantum vs Classical O(3) crossover built in {time.perf_counter() - t0:.2f}s")
    return {
        "plateau": {
            "J_meV": float(qc_plat["J_meV"]),
            "fields_h": _round_list(qc_plat["fields_h"], 3),
            "quantum_t0_m": _round_list(qc_plat["quantum_bernu12_t0_m_over_msat"], 4),
            "classical_t0_m": _round_list(qc_plat["classical_t0_m_over_msat_exact"], 4),
            "classical_temps_K": [float(x) for x in qc_plat["classical_temperatures_K"]],
            "classical_lowT_m": _round_list(qc_plat["classical_finite_t_m_over_msat"][0], 4),
            "classical_highT_m": _round_list(qc_plat["classical_finite_t_m_over_msat"][1], 4),
            "classical_lowT_uud": _round_list(qc_plat["classical_uud_order_parameter"][0], 4),
            "classical_highT_uud": _round_list(qc_plat["classical_uud_order_parameter"][1], 4),
        },
        "specific_heat": {
            "temperatures_K": _round_list(temps_cv, 2),
            "triangular": {
                "quantum_cv_over_R": _round_list(tri_q_tpq.specific_heat_J_per_mol_K / r_gas, 4),
                "classical_cv_over_R": _round_list(tri_c_mc.specific_heat_over_kB, 4),
            },
            "kagome": {
                "quantum_cv_over_R": _round_list(kag_q_tpq.specific_heat_J_per_mol_K / r_gas, 4),
                "classical_cv_over_R": _round_list(kag_c_mc.specific_heat_over_kB, 4),
            },
        },
    }


def main() -> None:
    out_path = ROOT / "docs" / "finite_t_symmetry_results.json"
    payload = {
        "software": eq.software_provenance(),
        "tab1": build_tab1_finite_t_solvers(),
        "tab2": build_tab2_automatic_symmetry(),
        "tab3": build_tab3_quantum_classical_crossover(),
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
