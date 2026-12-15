# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
cross_check.py — Unified Multi-Method Cross-Verification Engine for Equipoise
=============================================================================

Provides one-call, deterministic cross-verification across mathematically distinct
representations and algorithms on the **identical physical problem**:

1. **Ad-hoc Arbitrary-Model Multi-Solver Comparators**:
   - Ground-state & excitation gap (`T = 0`): `compare_solvers(spec, solvers=...)` (in `lab.py`,
     re-exported here for convenience; compares `ed`, `camps`, `mps`, `free_majorana`, `stabilizer`,
     `aklt_exact`, `dmrg`, `lswt`).
   - Finite-temperature thermodynamics (`T > 0`): `compare_finite_t_solvers(spec, temperatures_K, ...)`
     comparing `exact_full`, `sector_exact` (`U(1)_{S^z}`, Kitaev `\mathbb{Z}_2` flux, fermion number),
     `free_xx_exact` (Jordan-Wigner), `ftlm`, `purification` (TFD), `metts`, and `majorana_qmc`
     in identical physical units (`meV/site`, `J/(mol·K)`, `emu/mol`).
   - Finite-temperature real-time dynamics & NMR `1/T_1(T)`: `compare_dynamical_solvers(spec, ...)`
     comparing exact full-spectrum Lehmann `3x3` `S_{\alpha\beta}(q, \omega; T)` against Barthel
     ancilla-backwards TFD real-time MPS evolution and SI-calibrated Moriya `1/T_1(T)`.

2. **Built-in 22-Domain Cross-Method Verification Suite (`verify_cross_methods`)**:
   Executes fast, self-contained multi-representation cross-checks spanning every domain in Equipoise
   (completing all 22 suites in a few seconds on a laptop; accessible from CLI via `equipoise verify`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .bec_qcp import Quasi2DMagnonBECModel
from .verification import CheckRecord, batch_zscore, within, worst
from .classical_mc import exact_fisher_1d_classical_chain, run_classical_spin_mc
from .disorder import (
    fit_stretched_exponential_recovery,
    run_dasgupta_ma_sdrg,
    run_disordered_spin_ensemble,
    simulate_disordered_nmr_and_stretched_t1,
)
from .dmft import (
    compare_finite_t_impurity_with_zero_t_lanczos,
    run_ed_dmft,
    solve_finite_t_anderson_impurity,
)
from .downfolding import downfold_two_site_exchange, rau_lee_kee_perturbative_jkgamma
from .ftlm import run_ftlm_thermodynamics
from .kitaev import KitaevHoneycombModel
from .kitaev3d import KitaevHyperhoneycomb3D
from .lab import (
    SolverRefusalError,
    SpinModelSpec,
    analyze_model,
    compare_solvers,
    run_experiment,
)
from .lswt import LinearSpinWaveModel
from .metts import run_metts_thermodynamics
from .multiplet_lattice import LocalMultipletExpansion
from .plateaus import solve_magnetization_plateaus
from .purification import (
    exact_xx_open_chain_thermodynamics,
    run_purification_thermodynamics,
)
from .resonance import DIPOLE_T_ANG3_PER_MUB
from .sectors import (
    SectorConservationError,
    SectorDecomposition,
    SectorResolvedThermalSolver,
    compare_kitaev_flux_sectors_with_majorana_reference,
)
from .single_ion import project_low_energy_multiplet, solve_single_ion
from .spin_ice import (
    PyrochloreSpinIceModel,
    build_ewald_dipolar_field_tensor_T,
    build_pyrochlore_oxygen_sites,
)
from .thermal_hall import (
    compute_open_cluster_kubo_thermal_hall,
    verify_thermal_hall_solvable_limits,
)
from .thermo_dynamics import run_finite_t_spin_dynamics
from .tpq import run_tpq_thermodynamics
from .units import KB_MEV_PER_K, R_GAS_J_PER_MOL_K, energy_to_mev


#: z bound for jackknife error bars from 10 bins: Student t with 9 degrees of freedom, P(|t_9| > 5) = 7.4e-4
#: per compared point, so a suite of ~15 points fails by chance about 1 % of the time for an unbiased estimator.
Z_TOL_JACKKNIFE10 = 5.0


def _z_check(
    name: str,
    estimate: Any,
    error: Any,
    reference: Any,
    *,
    subject: Tuple[str, ...],
    against: Tuple[str, ...],
    reference_label: str,
    z_tol: float = Z_TOL_JACKKNIFE10,
    note: str = "",
    exact_reference: str = "",
) -> CheckRecord:
    """
    Stochastic estimate vs an exact reference in units of the estimate's own standard error: `measured` is
    the largest `|estimate - reference| / error` over the compared points (a zero error bar with a nonzero
    difference gives `inf`). `error_bar` and `signal_scale` record the largest error bar and reference, so the
    report flags a z-test whose error bars are too large to resolve a 10 % error.
    """
    est = np.asarray(estimate, dtype=np.float64).reshape(-1)
    err = np.asarray(error, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    diff = np.abs(est - ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(err > 0.0, diff / np.where(err > 0.0, err, 1.0), np.where(diff == 0.0, 0.0, np.inf))
    return CheckRecord(
        name,
        float(worst(z)),
        float(z_tol),
        "independent_implementation",
        float(worst(np.abs(ref))),
        subject=subject,
        against=against,
        reference=reference_label,
        error_bar=float(worst(err)),
        note=note or f"max |estimate - reference| / standard error over {est.size} point(s)",
        details={"z": z.tolist(), "standard_error": err.tolist()},
        exact_reference=exact_reference,
    )


# ----------------------------------------------------------------------------
# Published values (reference_kind "literature"). A tolerance of half a unit in the last published digit
# is the precision of the number as printed; our own finite-size or convergence error must fit inside it.
# ----------------------------------------------------------------------------

# ref: A. Kitaev, Ann. Phys. 321, 2 (2006), Appendix A (arXiv:cond-mat/0506438): the vortex-free phase of
#      H = -sum J_a sigma^a sigma^a at Jx = Jy = Jz = 1 has "E0 ~ -1.5746 per unit cell (i.e., per two sites)",
#      computed on tori with periodic or antiperiodic boundary conditions.
KITAEV2006_VORTEX_FREE_E0_PER_CELL = -1.5746
# ref: O. Golinelli, Th. Jolicoeur, R. Lacaze, Phys. Rev. B 50, 3037 (1994), Table I (arXiv:cond-mat/9402043):
#      exact diagonalization of the periodic S = 1 Heisenberg chain (J = 1); N -> (E0, G(N) = E1 - E0).
GOLINELLI1994_SPIN1_RING_E0_GAP = {8: (-11.336956077897, 0.593555254375), 10: (-14.094129954932, 0.524807950414)}
# ref: A. W. Sandvik, Phys. Rev. B 56, 11678 (1997), Table I (arXiv:cond-mat/9707123): exact 4 x 4 periodic
#      square lattice, H = J sum S_i.S_j: E/N = -0.701780 and S(pi, pi) = (1/N) sum_ij (-1)^(x_ij + y_ij) <S^z_i S^z_j> = 1.47481.
SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI = (-0.701780, 1.47481)


def _kitaev_vortex_free_e0_per_cell(l_torus: int, *, jz: float = 1.0) -> float:
    """Vortex-free ground energy per unit cell on an `l x l` torus (Jx = Jy = 1), lowest of the four boundary twists."""
    m = KitaevHoneycombModel(int(l_torus), int(l_torus), jx=1.0, jy=1.0, jz=float(jz))
    twists = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    energies = np.array([m.projected_sector_ground_energy(m.uniform_flux_bonds(tw)) for tw in twists], dtype=np.float64)
    return float(np.min(energies)) / float(l_torus * l_torus)


def _spin1_ring_e0_and_gap(n_sites: int, *, J: float = 1.0) -> Tuple[float, float]:
    """E0 and the gap E0(S^z = 1) - E0(S^z = 0) of the periodic S = 1 Heisenberg chain by sector Lanczos ED."""
    from .spin1 import Spin1HaldaneChain

    r = Spin1HaldaneChain(int(n_sites), bc="periodic", J=float(J)).exact_sector_ed(compute_gap=True)
    return float(r["energy"]), float(r["haldane_gap"])


def _square_heisenberg_4x4_e_and_s_pipi(*, j2: float = 0.0) -> Tuple[float, float]:
    """E/N and S(pi, pi) of the 4 x 4 periodic J1-J2 square lattice (J1 = 1) by U(1) sector ED (S^z = 0 sector)."""
    from .lab import build_pauli_hamiltonian
    from .lattice_graph import CrystalSpinGraph

    g = CrystalSpinGraph.square_j1_j2(4, 4, J1=1.0, J2=float(j2), bc_x="periodic", bc_y="periodic")
    _, _, native = build_pauli_hamiltonian(g.to_spec())
    r = native.exact_u1_sector_ed(n_down=8, include_zeeman=True, compute_gap=False, compute_correlations=True, seed=42)
    corr = np.asarray(r["szz_corr_matrix"], dtype=np.float64)
    pos = np.asarray(native.site_positions, dtype=np.float64)
    sign = (-1.0) ** (np.rint(pos[:, 0]) + np.rint(pos[:, 1]))
    n_s = float(corr.shape[0])
    return float(r["energy"]) / n_s, float(sign @ corr @ sign) / n_s


# ============================================================================
# 1. Finite-Temperature Multi-Solver Comparator on Arbitrary `SpinModelSpec`
# ============================================================================


@dataclass
class FiniteTComparisonReport:
    """Structured multi-solver finite-temperature comparison on a single `SpinModelSpec`."""

    spec_dict: Dict[str, Any]
    temperatures_K: List[float]
    reference_solver: str | None
    runs: Dict[str, Dict[str, Any]]
    max_energy_discrepancy_meV: float
    max_specific_heat_discrepancy_J_mol_K: float
    max_chi_zz_discrepancy_emu_mol: float | None
    energy_tolerance_meV: float
    all_consistent: bool
    elapsed_s: float
    checked_quantities: Tuple[str, ...] = ("u",)  # quantities that entered `all_consistent`

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "finite_t_comparison",
            "checked_quantities": list(self.checked_quantities),
            "spec": self.spec_dict,
            "temperatures_K": list(self.temperatures_K),
            "reference_solver": self.reference_solver,
            "runs": self.runs,
            "max_energy_discrepancy_meV": self.max_energy_discrepancy_meV,
            "max_specific_heat_discrepancy_J_mol_K": self.max_specific_heat_discrepancy_J_mol_K,
            "max_chi_zz_discrepancy_emu_mol": self.max_chi_zz_discrepancy_emu_mol,
            "energy_tolerance_meV": self.energy_tolerance_meV,
            "all_consistent": self.all_consistent,
            "elapsed_s": round(self.elapsed_s, 4),
        }

    def format_table(self) -> str:
        lines: List[str] = []
        fam = self.spec_dict.get("family", "model")
        p_cnt = self.spec_dict.get("P", self.spec_dict.get("n_sites", "?"))
        lines.append(
            f"=== Finite-T Multi-Solver Cross-Check: {fam} (sites/qubits={p_cnt}, ref={self.reference_solver}) ==="
        )
        lines.append(
            f"{'Solver':<18s} {'Status':<10s} {'Max |Δu| [meV]':>15s} {'Max |ΔC| [J/molK]':>18s} "
            f"{'Max |Δχ_zz|':>13s} {'Time [s]':>9s}"
        )
        lines.append("-" * 88)
        for s_name, rec in self.runs.items():
            if not rec.get("eligible", False):
                reason = str(rec.get("reason", "ineligible"))[:46]
                lines.append(f"{s_name:<18s} {'refused':<10s}   ({reason})")
                continue
            du = rec.get("max_abs_energy_diff_meV")
            dc = rec.get("max_abs_cv_diff_J_mol_K")
            dx = rec.get("max_abs_chi_zz_diff_emu_mol")
            du_s = f"{du:.3e}" if du is not None else "ref"
            dc_s = f"{dc:.3e}" if dc is not None else "ref"
            dx_s = f"{dx:.3e}" if dx is not None else ("—" if rec.get("chi_zz_emu_per_mol") is None else "ref")
            lines.append(
                f"{s_name:<18s} {'ok':<10s} {du_s:>15s} {dc_s:>18s} {dx_s:>13s} {rec.get('elapsed_s', 0.0):>8.3f}s"
            )
        verdict = "PASS" if self.all_consistent else "EXCEEDED_TOLERANCE"
        lines.append(
            f"Verdict: {verdict} (max |Δu| = {self.max_energy_discrepancy_meV:.3e} meV <= tol {self.energy_tolerance_meV:.2e} meV, "
            f"elapsed = {self.elapsed_s:.3f}s)"
        )
        return "\n".join(lines)


def _resolve_g_zz(sp: SpinModelSpec) -> float:
    if (
        isinstance(sp.metadata, Mapping)
        and isinstance(sp.metadata.get("operator_dictionary"), Mapping)
        and "g_tensor" in sp.metadata["operator_dictionary"]
    ):
        g_mat = np.asarray(sp.metadata["operator_dictionary"]["g_tensor"], dtype=np.float64).reshape(3, 3)
        return float(np.linalg.norm(g_mat[:, 2]))
    exp_keys = set(sp.metadata.get("explicit_keys", [])) if isinstance(sp.metadata, Mapping) else set()
    if (
        abs(float(sp.g_ab) - 1.0) > 1.0e-15
        or abs(float(sp.g_c) - 1.0) > 1.0e-15
        or "g_ab" in exp_keys
        or "g_c" in exp_keys
    ):
        g_raw = sp.resolved_g_tensor()
        g_mat = np.asarray(g_raw if g_raw.shape == (3, 3) else g_raw[0], dtype=np.float64)
        return float(np.linalg.norm(g_mat[:, 2]))
    return 2.0


def _is_pure_open_xx_chain(sp: SpinModelSpec) -> Tuple[bool, float, int]:
    if sp.family != "heisenberg_xyz_chain" or str(sp.bc_x) != "open" or sp.vacancy_sites:
        return False, 0.0, 0
    if any(abs(float(x or 0.0)) > 1.0e-12 for x in (sp.hx, sp.hz, sp.h111)):
        return False, 0.0, 0
    if any(abs(float(x or 0.0)) > 1.0e-12 for x in (sp.B_cubic or ())):
        return False, 0.0, 0
    if any(abs(float(x or 0.0)) > 1.0e-12 for x in (sp.Dm or ())):
        return False, 0.0, 0
    jx = float(sp.J if sp.Jx is None else sp.Jx)
    jy = float(sp.J if sp.Jy is None else sp.Jy)
    jz = float(sp.J if sp.Jz is None else sp.Jz)
    if abs(jx - jy) <= 1.0e-12 and abs(jz) <= 1.0e-12 and abs(jx) > 1.0e-12:
        e_unit = str(sp.metadata.get("energy_unit", "meV")) if isinstance(sp.metadata, Mapping) else "meV"
        return True, jx * energy_to_mev(1.0, e_unit), int(sp.resolved_n_sites())
    return False, 0.0, 0


def compare_finite_t_solvers(
    spec: SpinModelSpec | Mapping[str, Any],
    temperatures_K: Sequence[float] = (8.0, 25.0, 80.0),
    *,
    solvers: Sequence[str] | None = None,
    chi_max: int = 16,
    ftlm_samples: int = 28,
    ftlm_krylov_dim: int = 32,
    tpq_samples: int = 20,
    metts_samples: int = 20,
    qmc_therm_sweeps: int = 120,
    qmc_meas_sweeps: int = 360,
    compute_susceptibility: bool = True,
    energy_tol_meV: float = 2.5e-2,
    cv_tol_J_mol_K: float | None = None,
    chi_tol_emu_mol: float | None = None,
    seed: int = 42,
) -> FiniteTComparisonReport:
    """
    Runs multiple independent finite-temperature solvers head-to-head on the **same `SpinModelSpec`**
    and verifies mutual consistency across `u(T)` [`meV/site`], `C(T)` [`J/(mol·K)`], `S(T)` [`J/(mol·K)`],
    and Kubo susceptibility `chi_zz(T)` [`emu/mol`].

    Supported solver keys:
      - `"exact_full"`: Full-Hilbert-space dense Lehmann Gibbs trace (`dim <= 4,096`)
      - `"sector_exact"`: Conserved-symmetry sector decomposition (`U(1)_{S^z}`, Kitaev `Z_2` flux, fermion `N`)
      - `"free_xx_exact"`: Exact Jordan-Wigner free-fermion thermodynamics on open 1D XX chains
      - `"kitaev_majorana_exact"`: Exact co-tree Majorana sector partition function on pure `2x2` / `3x2` Kitaev tori
      - `"majorana_qmc"`: Sign-problem-free Majorana QMC when `[H, W_p] == 0`
      - `"purification"`: Thermofield-double ancilla-gauge MPS Purification (`Hauschild` gauge)
      - `"ftlm"`: Stochastic Finite-Temperature Lanczos Method (`dim <= 65,536`)
      - `"tpq"` (or `"ctpq"` / `"mtpq"`): O(D)-memory Thermal Pure Quantum states with tangent-Chebyshev Kubo susceptibility
      - `"metts"`: Minimally Entangled Typical Thermal States (included when listed explicitly or `solvers=("all",)`)
    """
    t0 = time.perf_counter()
    sp = spec if isinstance(spec, SpinModelSpec) else SpinModelSpec.from_dict(dict(spec))
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or np.any(temps <= 0.0):
        raise ValueError("temperatures_K must be non-empty and strictly positive.")

    is_xx, j_xx_mev, n_xx = _is_pure_open_xx_chain(sp)
    local_d = 3 if (sp.is_spin1 or getattr(sp, "is_tj_lattice", False)) else ((int(sp.n_max) + 1) if sp.is_bosonic else 2)
    n_dof = (
        int(sp.resolved_n_sites())
        if (sp.is_spin1 or sp.is_bosonic or getattr(sp, "is_tj_lattice", False))
        else int(sp.P)
    )
    full_dim = (local_d ** n_dof) if n_dof <= 20 else (1 << 30)

    if solvers is None:
        cand_list: List[str] = []
        if is_xx:
            cand_list.append("free_xx_exact")
        if (
            full_dim <= 4096
            and not sp.is_fermionic
            and not getattr(sp, "is_custom_fermion_lattice", False)
            and not sp.is_kondo_lattice
            and not sp.is_periodic_anderson
            and not sp.is_multilayer_hubbard
            and not getattr(sp, "is_tj_lattice", False)
            and sp.family != "anderson_impurity_1d"
        ):
            cand_list.append("exact_full")
        cand_list.append("sector_exact")
        is_2d_torus = (
            sp.family not in ("heisenberg_xyz_chain", "spin1_haldane_chain")
            and str(sp.bc_x) == "periodic"
            and str(sp.bc_y) == "periodic"
        )
        if sp.family == "kitaev_honeycomb" and is_2d_torus:
            ana_k = analyze_model(sp)
            if ana_k["symmetries"]["plaquette_flux_conserved"] and abs(float(sp.kappa or 0.0)) <= 1.0e-12:
                if int(sp.P) <= 18:
                    cand_list.append("kitaev_majorana_exact")
                cand_list.append("majorana_qmc")
        if (
            not is_2d_torus
            and sp.family
            in (
                "heisenberg_xyz_chain",
                "spin1_haldane_chain",
                "jkgamma_j3",
                "kitaev_honeycomb",
                "kitaev_heisenberg",
                "custom_spin_lattice",
                "tj_lattice",
            )
            and n_dof <= 24
        ):
            cand_list.append("purification")
        if full_dim <= 4096 and "exact_full" in cand_list:
            cand_list.append("ftlm")
            cand_list.append("tpq")
    elif tuple(solvers) == ("all",):
        cand_list = [
            "free_xx_exact",
            "exact_full",
            "sector_exact",
            "kitaev_majorana_exact",
            "purification",
            "ftlm",
            "tpq",
            "metts",
            "majorana_qmc",
            "sse_qmc",
        ]
    else:
        cand_list = [str(s).strip().lower() for s in solvers]

    runs: Dict[str, Dict[str, Any]] = {}
    e_unit = str(sp.metadata.get("energy_unit", "meV")) if isinstance(sp.metadata, Mapping) else "meV"
    e_scale = energy_to_mev(1.0, e_unit)

    for s_name in cand_list:
        ts0 = time.perf_counter()
        try:
            if s_name == "free_xx_exact":
                if not is_xx:
                    msg_xx = "free_xx_exact requires an open zero-field 1D XX chain (Jx == Jy, Jz == 0)."
                    raise SolverRefusalError(msg_xx, {"requested_solver": s_name, "eligible": False, "reason": msg_xx})
                rx = exact_xx_open_chain_thermodynamics(n_xx, temps, J_meV=j_xx_mev, g_zz=_resolve_g_zz(sp))
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": True,
                    "u_meV": np.asarray(rx["internal_energy_per_site_meV"], dtype=np.float64).tolist(),
                    "cv_J_mol_K": np.asarray(rx["specific_heat_J_per_mol_K"], dtype=np.float64).tolist(),
                    "s_J_mol_K": np.asarray(rx["entropy_J_per_mol_K"], dtype=np.float64).tolist(),
                    "chi_zz_emu_per_mol": (
                        np.asarray(rx["chi_zz_emu_per_mol"], dtype=np.float64).tolist()
                        if compute_susceptibility
                        else None
                    ),
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name == "exact_full":
                rf = run_ftlm_thermodynamics(sp, temps, method="exact_full")
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": True,
                    "u_meV": rf.internal_energy_per_site_meV.tolist(),
                    "cv_J_mol_K": rf.specific_heat_J_per_mol_K.tolist(),
                    "s_J_mol_K": rf.entropy_J_per_mol_K.tolist(),
                    "chi_zz_emu_per_mol": (
                        rf.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist() if compute_susceptibility else None
                    ),
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name == "sector_exact":
                if getattr(sp, "is_tj_lattice", False):
                    from .tj_model import run_tj_thermodynamics

                    rtj = run_tj_thermodynamics(
                        sp,
                        temps,
                        method="exact_gibbs",
                        ensemble="grand_canonical",
                        energy_scale_meV=e_scale,
                        g_z=_resolve_g_zz(sp),
                    )
                    runs[s_name] = {
                        "eligible": True,
                        "is_exact": True,
                        "symmetry_kind": "u1_n_and_u1_sz_gutzwiller_d3",
                        "num_sectors": ((int(n_dof) + 1) * (int(n_dof) + 2)) // 2,
                        "u_meV": rtj.internal_energy_per_site_meV.tolist(),
                        "cv_J_mol_K": rtj.specific_heat_J_per_mol_K.tolist(),
                        "s_J_mol_K": None,
                        "chi_zz_emu_per_mol": (
                            rtj.chi_spin_zz_emu_per_mol.tolist() if compute_susceptibility else None
                        ),
                        "elapsed_s": time.perf_counter() - ts0,
                    }
                    continue
                decomp = SectorDecomposition.from_spec(sp, energy_unit=e_unit)
                use_sec_chi = bool(compute_susceptibility and decomp.symmetry_kind == "u1_sz")
                rs = SectorResolvedThermalSolver(decomp).solve(
                    temps,
                    method="exact_sector_lehmann",
                    compute_susceptibility=use_sec_chi,
                )
                chi_zz_sec = (
                    rs.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist()
                    if (use_sec_chi and rs.chi_kubo_tensor_emu_per_mol is not None)
                    else None
                )
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": bool(rs.is_exact),
                    "symmetry_kind": decomp.symmetry_kind,
                    "num_sectors": decomp.num_sectors,
                    "u_meV": rs.internal_energy_per_site_meV.tolist(),
                    "cv_J_mol_K": rs.specific_heat_J_per_mol_K.tolist(),
                    "s_J_mol_K": rs.entropy_J_per_mol_K.tolist(),
                    "chi_zz_emu_per_mol": chi_zz_sec,
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name in ("kitaev_majorana_exact", "majorana_qmc"):
                ana = analyze_model(sp)
                if sp.family != "kitaev_honeycomb" or not ana["symmetries"]["plaquette_flux_conserved"] or abs(float(sp.kappa or 0.0)) > 1.0e-12:
                    msg_kit = f"{s_name} requires pure zero-field 2D Kitaev honeycomb with [H, W_p] == 0."
                    raise SolverRefusalError(msg_kit, {"requested_solver": s_name, "eligible": False, "reason": msg_kit})
                if str(sp.bc_x) != "periodic" or str(sp.bc_y) != "periodic":
                    msg_bc = f"{s_name} comparison requires periodic torus boundary conditions."
                    raise SolverRefusalError(msg_bc, {"requested_solver": s_name, "eligible": False, "reason": msg_bc})
                kx = float(sp.K if sp.Kx is None else sp.Kx) * e_scale
                ky = float(sp.K if sp.Ky is None else sp.Ky) * e_scale
                kz = float(sp.K if sp.Kz is None else sp.Kz) * e_scale
                # H_spec = +(K_g/4) sigma^g sigma^g == -J_maj sigma^g sigma^g  =>  J_maj = -K_g / 4
                maj = KitaevHoneycombModel(int(sp.l1), int(sp.l2), jx=-0.25 * kx, jy=-0.25 * ky, jz=-0.25 * kz)
                t_dimless = KB_MEV_PER_K * temps
                if s_name == "kitaev_majorana_exact":
                    tm = maj.thermodynamics_exact_sectors(t_dimless, parity_projection=True)
                    is_ex = True
                else:
                    tm = maj.thermodynamics_majorana_qmc(
                        t_dimless,
                        n_therm=int(qmc_therm_sweeps),
                        n_sweeps=int(qmc_meas_sweeps),
                        rng=np.random.default_rng(int(seed)),
                    )
                    is_ex = False
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": is_ex,
                    "u_meV": np.asarray(tm["energy_per_spin"], dtype=np.float64).tolist(),
                    "cv_J_mol_K": (R_GAS_J_PER_MOL_K * np.asarray(tm["specific_heat_per_spin"], dtype=np.float64)).tolist(),
                    "s_J_mol_K": (R_GAS_J_PER_MOL_K * np.asarray(tm["entropy_per_spin"], dtype=np.float64)).tolist(),
                    "chi_zz_emu_per_mol": None,
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name == "purification":
                rp = run_purification_thermodynamics(
                    sp,
                    temps,
                    chi_max=int(chi_max),
                    ancilla_gauge="hauschild_u4",
                    compute_susceptibility=compute_susceptibility,
                )
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": False,
                    "u_meV": rp.internal_energy_per_site_meV.tolist(),
                    "cv_J_mol_K": rp.specific_heat_J_per_mol_K.tolist(),
                    "s_J_mol_K": rp.entropy_J_per_mol_K.tolist(),
                    "chi_zz_emu_per_mol": (
                        rp.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist()
                        if (compute_susceptibility and rp.chi_kubo_tensor_emu_per_mol is not None)
                        else None
                    ),
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name == "ftlm":
                rft = run_ftlm_thermodynamics(
                    sp,
                    temps,
                    method="ftlm",
                    n_samples=int(ftlm_samples),
                    n_krylov=int(ftlm_krylov_dim),
                    seed=int(seed),
                )
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": False,
                    "u_meV": rft.internal_energy_per_site_meV.tolist(),
                    "cv_J_mol_K": rft.specific_heat_J_per_mol_K.tolist(),
                    "s_J_mol_K": rft.entropy_J_per_mol_K.tolist(),
                    "chi_zz_emu_per_mol": (
                        rft.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist() if compute_susceptibility else None
                    ),
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name in ("tpq", "ctpq", "mtpq"):
                if getattr(sp, "is_tj_lattice", False):
                    from .tj_model import run_tj_thermodynamics

                    rtj_tpq = run_tj_thermodynamics(
                        sp,
                        temps,
                        method="ctpq",
                        ensemble="grand_canonical",
                        energy_scale_meV=e_scale,
                        g_z=_resolve_g_zz(sp),
                        n_samples=int(tpq_samples),
                        seed=int(seed),
                    )
                    runs[s_name] = {
                        "eligible": True,
                        "is_exact": False,
                        "backend_used": rtj_tpq.backend_used,
                        "u_meV": rtj_tpq.internal_energy_per_site_meV.tolist(),
                        "cv_J_mol_K": rtj_tpq.specific_heat_J_per_mol_K.tolist(),
                        "s_J_mol_K": None,
                        "chi_zz_emu_per_mol": (
                            rtj_tpq.chi_spin_zz_emu_per_mol.tolist() if compute_susceptibility else None
                        ),
                        "elapsed_s": time.perf_counter() - ts0,
                    }
                    continue
                ens_mode = "both" if s_name == "tpq" else s_name
                rtpq = run_tpq_thermodynamics(
                    sp,
                    temps,
                    ensemble=ens_mode,
                    compute_susceptibility=(compute_susceptibility and s_name != "mtpq"),
                    n_samples=int(tpq_samples),
                    seed=int(seed),
                )
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": False,
                    "backend_used": rtpq.backend_used,
                    "u_meV": rtpq.internal_energy_per_site_meV.tolist(),
                    "cv_J_mol_K": rtpq.specific_heat_J_per_mol_K.tolist(),
                    "s_J_mol_K": rtpq.entropy_J_per_mol_K.tolist(),
                    "chi_zz_emu_per_mol": (
                        rtpq.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist()
                        if (compute_susceptibility and s_name != "mtpq")
                        else None
                    ),
                    "ensemble_equivalence_audit": rtpq.ensemble_equivalence_audit,
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name == "metts":
                rm = run_metts_thermodynamics(
                    sp,
                    temps,
                    chi_max=int(chi_max),
                    n_samples=int(metts_samples),
                    n_warmup=3,
                    compute_susceptibility=compute_susceptibility,
                    seed=int(seed),
                )
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": False,
                    "u_meV": rm.internal_energy_per_site_meV.tolist(),
                    "cv_J_mol_K": rm.specific_heat_J_per_mol_K.tolist(),
                    "s_J_mol_K": None,
                    "chi_zz_emu_per_mol": (
                        rm.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist()
                        if (compute_susceptibility and rm.chi_kubo_tensor_emu_per_mol is not None)
                        else None
                    ),
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name in ("sse", "sse_qmc"):
                from .sse_qmc import run_sse_thermodynamics

                rsse = run_sse_thermodynamics(
                    sp,
                    temps,
                    n_therm=max(500, 2 * int(qmc_therm_sweeps)),  # verification: ok (integer sweep count)
                    n_sweeps=max(3000, 5 * int(qmc_meas_sweeps)),  # verification: ok (integer sweep count)
                    seed=int(seed),
                )
                aligned_z = bool(
                    abs(abs(float(rsse.quantization_axis[2])) - 1.0) <= 1.0e-9
                    or bool(rsse.sign_audit.get("is_su2_isotropic", False))
                )
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": False,
                    "backend_used": rsse.backend_used,
                    "u_meV": rsse.internal_energy_per_site_meV.tolist(),
                    "cv_J_mol_K": rsse.specific_heat_J_per_mol_K.tolist(),
                    "s_J_mol_K": None,
                    "chi_zz_emu_per_mol": (
                        rsse.chi_parallel_emu_per_mol.tolist() if (compute_susceptibility and aligned_z) else None
                    ),
                    "spin_stiffness_2d_meV": rsse.spin_stiffness_2d_meV.tolist(),
                    "elapsed_s": time.perf_counter() - ts0,
                }

            else:
                raise ValueError(f"Unknown finite-T solver {s_name!r}.")
        except (SolverRefusalError, SectorConservationError, ValueError) as exc:
            runs[s_name] = {
                "eligible": False,
                "reason": str(exc),
                "elapsed_s": time.perf_counter() - ts0,
            }

    ref_order = ("exact_full", "sector_exact", "free_xx_exact", "kitaev_majorana_exact", "purification", "ftlm", "tpq", "ctpq", "mtpq", "metts", "majorana_qmc")
    ref_solver: str | None = None
    for rk in ref_order:
        if rk in runs and runs[rk].get("eligible"):
            ref_solver = rk
            break

    max_du = 0.0
    max_dc = 0.0
    max_dx: float | None = None

    if ref_solver is not None:
        u_ref = np.asarray(runs[ref_solver]["u_meV"], dtype=np.float64)
        c_ref = np.asarray(runs[ref_solver]["cv_J_mol_K"], dtype=np.float64)
        x_ref_raw = runs[ref_solver].get("chi_zz_emu_per_mol")
        x_ref = np.asarray(x_ref_raw, dtype=np.float64) if x_ref_raw is not None else None

        for s_name, rec in runs.items():
            if not rec.get("eligible") or s_name == ref_solver:
                continue
            du = float(np.max(np.abs(np.asarray(rec["u_meV"], dtype=np.float64) - u_ref)))
            dc = float(np.max(np.abs(np.asarray(rec["cv_J_mol_K"], dtype=np.float64) - c_ref)))
            rec["max_abs_energy_diff_meV"] = du
            rec["max_abs_cv_diff_J_mol_K"] = dc
            max_du = worst(max_du, du)
            max_dc = worst(max_dc, dc)
            if x_ref is not None and rec.get("chi_zz_emu_per_mol") is not None:
                dx = float(np.max(np.abs(np.asarray(rec["chi_zz_emu_per_mol"], dtype=np.float64) - x_ref)))
                rec["max_abs_chi_zz_diff_emu_mol"] = dx
                max_dx = dx if max_dx is None else worst(max_dx, dx)

    eligible_cnt = sum(1 for r in runs.values() if r.get("eligible"))
    # `u(T)` is always part of the verdict; `C(T)` and `chi_zz(T)` only when a tolerance is given
    # (`checked_quantities` in the report says which were compared).
    all_ok = bool(eligible_cnt >= 2 and within(max_du, float(energy_tol_meV)))
    checked = ["u"]
    if cv_tol_J_mol_K is not None:
        all_ok = all_ok and within(max_dc, float(cv_tol_J_mol_K))
        checked.append("C")
    if chi_tol_emu_mol is not None and max_dx is not None:
        all_ok = all_ok and within(max_dx, float(chi_tol_emu_mol))
        checked.append("chi_zz")
    return FiniteTComparisonReport(
        spec_dict=sp.to_dict(),
        temperatures_K=temps.tolist(),
        reference_solver=ref_solver,
        runs=runs,
        max_energy_discrepancy_meV=max_du,
        max_specific_heat_discrepancy_J_mol_K=max_dc,
        max_chi_zz_discrepancy_emu_mol=max_dx,
        energy_tolerance_meV=float(energy_tol_meV),
        all_consistent=all_ok,
        elapsed_s=time.perf_counter() - t0,
        checked_quantities=tuple(checked),
    )


# ============================================================================
# 2. Finite-T Real-Time Dynamics & NMR 1/T1 Comparator (`exact_lehmann` vs `barthel_tfd`)
# ============================================================================


@dataclass
class DynamicalComparisonReport:
    """Head-to-head comparison between exact Lehmann `3x3` `S(q, w; T)` and Barthel TFD MPS dynamics."""

    num_sites: int
    temperatures_K: List[float]
    wightman_tensor_max_abs_diff: float
    sqw_total_rel_l2_diff: float
    nmr_inv_t1_exact_s_inv: List[float]
    nmr_inv_t1_barthel_s_inv: List[float]
    nmr_inv_t1_max_rel_diff: float
    kms_error_exact: float
    kms_error_barthel: float
    passed: bool
    elapsed_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "dynamical_comparison",
            "num_sites": self.num_sites,
            "temperatures_K": list(self.temperatures_K),
            "wightman_tensor_max_abs_diff": self.wightman_tensor_max_abs_diff,
            "sqw_total_rel_l2_diff": self.sqw_total_rel_l2_diff,
            "nmr_inv_t1_exact_s_inv": list(self.nmr_inv_t1_exact_s_inv),
            "nmr_inv_t1_barthel_s_inv": list(self.nmr_inv_t1_barthel_s_inv),
            "nmr_inv_t1_max_rel_diff": self.nmr_inv_t1_max_rel_diff,
            "kms_error_exact": self.kms_error_exact,
            "kms_error_barthel": self.kms_error_barthel,
            "passed": self.passed,
            "elapsed_s": round(self.elapsed_s, 4),
        }

    def format_table(self) -> str:
        verdict = "PASS" if self.passed else "EXCEEDED_TOLERANCE"
        return (
            f"=== Finite-T Dynamical Cross-Check (N={self.num_sites}, T={self.temperatures_K} K): {verdict} ===\n"
            f"  max |C_ab^Barthel(q,t) - C_ab^Lehmann(q,t)| = {self.wightman_tensor_max_abs_diff:.3e}\n"
            f"  rel-L2 ||S^Barthel(q,w) - S^Lehmann(q,w)||  = {self.sqw_total_rel_l2_diff:.3e}\n"
            f"  NMR 1/T_1 Lehmann [s^-1] = {[round(x, 3) for x in self.nmr_inv_t1_exact_s_inv]}\n"
            f"  NMR 1/T_1 Barthel [s^-1] = {[round(x, 3) for x in self.nmr_inv_t1_barthel_s_inv]} "
            f"(max rel diff = {100.0 * self.nmr_inv_t1_max_rel_diff:.2f}%)\n"
            f"  elapsed = {self.elapsed_s:.3f}s"
        )


def compare_dynamical_solvers(
    spec: Any,
    temperatures_K: Sequence[float] = (8.0,),
    *,
    t_max_meV_inv: float = 6.0,
    dt_meV_inv: float = 0.08,
    eta_broadening_meV: float = 0.28,
    chi_cool: int = 24,
    chi_dyn: int = 32,
    nmr_isotope: str = "63Cu",
    hyperfine_T_per_muB: float = 1.0,
    wightman_tol: float = 1.0e-2,
    t1_rel_tol: float = 5.0e-2,
    use_cpp: bool = True,
) -> DynamicalComparisonReport:
    """
    Compares **Exact Full-Spectrum Lehmann `3x3` `S_{ab}(q, w; T)`** (`method="exact_lehmann"`)
    directly against **Barthel Ancilla-Backwards TFD Real-Time MPS Dynamics** (`method="barthel_tfd"`)
    and SI-calibrated tensorial Moriya NMR `1 / T_1(T)` under identical `(t_max, dt, eta)` windowing.
    """
    t0 = time.perf_counter()
    common_kw = dict(
        t_max_meV_inv=float(t_max_meV_inv),
        dt_meV_inv=float(dt_meV_inv),
        eta_broadening_meV=float(eta_broadening_meV),
        chi_cool=int(chi_cool),
        chi_dyn=int(chi_dyn),
        nmr_isotope=str(nmr_isotope),
        hyperfine_T_per_muB=float(hyperfine_T_per_muB),
        use_off_diagonal_correlations=True,
        use_cpp=bool(use_cpp),
    )
    res_ex = run_finite_t_spin_dynamics(spec, temperatures_K, method="exact_lehmann", **common_kw)
    res_bt = run_finite_t_spin_dynamics(spec, temperatures_K, method="barthel_tfd", **common_kw)

    if res_ex.wightman_tensor_qt is not None and res_bt.wightman_tensor_qt is not None:
        w_diff = float(np.max(np.abs(res_bt.wightman_tensor_qt - res_ex.wightman_tensor_qt)))
    else:
        w_diff = float(np.max(np.abs(res_bt.wightman_qt - res_ex.wightman_qt)))

    denom_sqw = worst(1.0e-15, float(np.linalg.norm(res_ex.sqw_total)))
    sqw_rel = float(np.linalg.norm(res_bt.sqw_total - res_ex.sqw_total)) / denom_sqw

    t1_ex = np.asarray(res_ex.nmr_inv_t1_s_inv, dtype=np.float64)
    t1_bt = np.asarray(res_bt.nmr_inv_t1_s_inv, dtype=np.float64)
    t1_rel = float(np.max(np.abs(t1_bt - t1_ex) / np.maximum(1.0e-12, np.abs(t1_ex))))

    ok = bool(w_diff <= float(wightman_tol) and t1_rel <= float(t1_rel_tol))
    return DynamicalComparisonReport(
        num_sites=res_ex.num_sites,
        temperatures_K=res_ex.temperatures_K.tolist(),
        wightman_tensor_max_abs_diff=w_diff,
        sqw_total_rel_l2_diff=sqw_rel,
        nmr_inv_t1_exact_s_inv=t1_ex.tolist(),
        nmr_inv_t1_barthel_s_inv=t1_bt.tolist(),
        nmr_inv_t1_max_rel_diff=t1_rel,
        kms_error_exact=float(res_ex.detailed_balance_max_rel_error),
        kms_error_barthel=float(res_bt.detailed_balance_max_rel_error),
        passed=ok,
        elapsed_s=time.perf_counter() - t0,
    )


# ============================================================================
# 3. Built-In 12-Domain Canonical Multi-Method Cross-Verification Suite
# ============================================================================


@dataclass
class CrossCheckItem:
    """Single multi-method verification record within `CrossCheckSuiteReport`."""

    suite: str
    title: str
    methods_compared: Tuple[str, ...]
    metric_name: str
    measured_discrepancy: float
    tolerance: float
    passed: bool
    elapsed_s: float
    details: Dict[str, Any] = field(default_factory=dict)
    # Per-component verdicts with their reference kind and signal scale (`verification.CheckRecord`), so the
    # report can show what each comparison is against and flag checks that are weak by construction.
    checks: Tuple[CheckRecord, ...] = ()

    def __post_init__(self) -> None:
        # A NaN / inf discrepancy is a failed computation, never a pass; so is any failed component check.
        if not within(self.measured_discrepancy, self.tolerance):
            self.passed = False
        if any(not c.passed for c in self.checks):
            self.passed = False

    @property
    def weak_reasons(self) -> List[str]:
        return [f"{c.name}: {r}" for c in self.checks for r in c.weak_reasons]

    @property
    def strength(self) -> str:
        """
        `"declared"`: every component check states its reference and none is weak. `"mixed"`: at least one
        strong check, plus weak ones (e.g. self-consistency guards). `"WEAK"`: every check is weak.
        `"undeclared"`: no component checks.
        """
        if not self.checks:
            return "undeclared"
        n_weak = sum(1 for c in self.checks if c.is_weak)
        if n_weak == 0:
            return "declared"
        return "WEAK" if n_weak == len(self.checks) else "mixed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite": self.suite,
            "title": self.title,
            "methods_compared": list(self.methods_compared),
            "metric_name": self.metric_name,
            "measured_discrepancy": self.measured_discrepancy,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "elapsed_s": round(self.elapsed_s, 4),
            "details": self.details,
            "strength": self.strength,
            "weak_reasons": self.weak_reasons,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass
class CrossCheckSuiteReport:
    """Aggregated report returned by `verify_cross_methods` / CLI `equipoise verify`."""

    items: List[CrossCheckItem]
    total_elapsed_s: float

    @property
    def all_passed(self) -> bool:
        return len(self.items) > 0 and all(it.passed for it in self.items)

    @property
    def num_passed(self) -> int:
        return sum(1 for it in self.items if it.passed)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "cross_method_verification_suite",
            "all_passed": self.all_passed,
            "num_passed": self.num_passed,
            "num_total": len(self.items),
            "total_elapsed_s": round(self.total_elapsed_s, 4),
            "items": [it.to_dict() for it in self.items],
        }

    def format_table(self) -> str:
        lines: List[str] = [
            f"=== Equipoise Multi-Method Cross-Verification Suite ({self.num_passed}/{len(self.items)} PASSED in {self.total_elapsed_s:.2f}s) ===",
            f"{'Suite':<26s} {'Methods Compared':<38s} {'Discrepancy':>13s} {'Tol':>10s} {'Status':>7s} {'Checks':>11s}",
            "-" * 110,
        ]
        weak_lines: List[str] = []
        for it in self.items:
            m_str = " <-> ".join(it.methods_compared)
            if len(m_str) > 37:
                m_str = m_str[:34] + "..."
            st = "PASS" if it.passed else "FAIL"
            lines.append(
                f"{it.suite:<26s} {m_str:<38s} {it.measured_discrepancy:>13.3e} {it.tolerance:>10.1e} {st:>7s} {it.strength:>11s}"
            )
            weak_lines.extend(f"  WEAK {it.suite}: {r}" for r in it.weak_reasons)
        if weak_lines:
            lines.append("Weak component checks (passing them says little):")
            lines.extend(weak_lines)
        return "\n".join(lines)


def _suite_kitaev_representations(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    # 1) T=0 ground state on 3x2 torus (12 spins, avoids circumference-2 duplicate-edge flux twist):
    #    Lanczos ED <-> Free Majorana BdG <-> 20-Coset Spin CAMPS
    sp = SpinModelSpec(family="kitaev_honeycomb", l1=3, l2=2, boundary="torus", K=-4.0)
    cmp_gs = compare_solvers(sp, solvers=["ed", "free_majorana", "camps"], chi_max=20, n_sweeps=8, seed=seed)
    per = cmp_gs["comparison"]["per_solver"]
    e_ref = abs(float(cmp_gs["comparison"]["reference_energy_per_spin"]))
    maj_err = float(per["free_majorana"]["abs_energy_error_per_spin"])
    camps_err = float(per["camps"]["abs_energy_error_per_spin"])
    gs_err = worst(maj_err, camps_err)
    # 2) Finite-T & real-time 2-vison quench across all 32 Z_2 flux sectors <-> Free Majorana BdG Pfaffian
    fx = compare_kitaev_flux_sectors_with_majorana_reference(l1=3, l2=2, temperatures_T=(0.4, 1.2))
    disc = worst(
        gs_err,
        float(fx["thermo_energy_max_abs_err"]),
        float(fx["realtime_s_aa_max_abs_err"]),
        float(fx["twist_energy_abs_err"]) / float(fx["num_spins"]),
    )
    tol = 1.0e-6
    # 3) 3D hyperhoneycomb (10,3)b: real-space Majorana spectrum on a 2x3x4 torus vs the union of the 4x4 Bloch
    #    spectra on the commensurate k-grid (different code paths that share the unit-cell bond table; flipping
    #    one bond sign changes the spectrum by 0.31), and the lattice itself: trivalent with shortest loop 10.
    hh = KitaevHyperhoneycomb3D(2, 3, 4, jx=1.0, jy=0.8, jz=1.3)
    ev_real = np.sort(np.linalg.eigvalsh(1j * hh.majorana_matrix()))
    ev_bloch = np.sort(np.concatenate([
        np.linalg.eigvalsh(hh.bloch_matrix(2.0 * math.pi * a / 2, 2.0 * math.pi * b / 3, 2.0 * math.pi * c / 4))
        for a in range(2) for b in range(3) for c in range(4)
    ]))
    hh_scale = float(np.max(np.abs(ev_real)))
    hh_spec_err = float(worst(np.abs(ev_real - ev_bloch)))
    hh_degree = np.bincount(np.concatenate([hh._b_a, hh._b_b]), minlength=hh.P)
    hh_geom_err = float(worst(abs(hh.shortest_loop_girth() - 10), np.abs(hh_degree - 3)))
    # 4) Literature: Kitaev's vortex-free energy per unit cell, on a 36 x 36 torus (lowest boundary twist; the
    #    k-space limit is -1.5745972, so the finite-size error 9e-6 fits inside the 5e-5 printed precision).
    kit_e_cell = _kitaev_vortex_free_e0_per_cell(36)
    kit_lit_err = abs(kit_e_cell - KITAEV2006_VORTEX_FREE_E0_PER_CELL)
    kit_lit_tol = 5.0e-5  # definition: half a unit in the last digit of the published -1.5746
    return CrossCheckItem(
        suite="kitaev_representations",
        title="Kitaev Honeycomb 4-Representation Equivalence (T=0, Finite-T & 2-Vison Quench) & 3D Hyperhoneycomb Majorana Bands",
        methods_compared=("Lanczos_ED", "Free_Majorana", "Z2_Flux_Sectors", "Spin_CAMPS", "Hyperhoneycomb_Real_vs_Bloch"),
        metric_name="max(|ΔE0/P|, |Δu_T|, |ΔS_aa(t)|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(within(disc, tol) and within(hh_spec_err, 1.0e-10 * hh_scale) and within(hh_geom_err, 0.5)
                and within(kit_lit_err, kit_lit_tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("free_majorana_e0_vs_ed", maj_err, tol, "independent_implementation", e_ref,
                        subject=("kitaev",), against=("lab",), reference="Lanczos ED of the spin model", exact_reference="ED"),
            CheckRecord("camps_e0_vs_ed", camps_err, tol, "independent_implementation", e_ref,
                        subject=("camps",), against=("lab",), reference="Lanczos ED of the spin model", exact_reference="ED"),
            CheckRecord("flux_sectors_u_vs_majorana", float(fx["thermo_energy_max_abs_err"]), tol,
                        "independent_implementation", e_ref, subject=("sectors",), against=("kitaev",),
                        reference="free-Majorana Pfaffian thermodynamics", exact_reference="free_fermion"),
            CheckRecord("flux_sectors_quench_vs_majorana", float(fx["realtime_s_aa_max_abs_err"]), tol,
                        "independent_implementation", subject=("sectors",), against=("kitaev",),
                        reference="free-Majorana 2-vison quench", exact_reference="free_fermion"),
            CheckRecord("vortex_free_twist_energy", float(fx["twist_energy_abs_err"]) / float(fx["num_spins"]), tol,
                        "independent_implementation", e_ref, subject=("kitaev",), against=("sectors",),
                        reference="spin-space flux-sector ground energy", exact_reference="ED"),
            CheckRecord("hyperhoneycomb_real_space_vs_bloch_spectrum", hh_spec_err, 1.0e-10 * hh_scale,
                        "independent_implementation", hh_scale, subject=("kitaev3d",), against=("kitaev3d",),
                        reference="4x4 Bloch Majorana Hamiltonian on the commensurate k-grid",
                        note="shares the unit-cell bond table with the real-space lattice; tolerance 1e-10 x bandwidth", exact_reference="free_fermion"),
            CheckRecord("hyperhoneycomb_10_3_b_geometry", hh_geom_err, 0.5, "analytic", 10.0, subject=("kitaev3d",),
                        reference="(10,3)b net: every site trivalent, shortest loop of 10 bonds",
                        note="max(|girth - 10|, |degree - 3|)"),
            CheckRecord("vortex_free_e0_per_cell_vs_kitaev2006", kit_lit_err, kit_lit_tol, "literature",
                        abs(KITAEV2006_VORTEX_FREE_E0_PER_CELL), subject=("kitaev",),
                        reference="Kitaev, Ann. Phys. 321, 2 (2006), App. A: E0 = -1.5746 per unit cell",
                        note="36 x 36 torus, lowest of 4 boundary twists; tolerance = printed precision",
                        exact_reference="free_fermion"),
        ),
        details={
            "gs_err_per_spin": gs_err,
            "thermo_err": fx["thermo_energy_max_abs_err"],
            "quench_err": fx["realtime_s_aa_max_abs_err"],
            "vortex_free_twist_energy_err": fx["twist_energy_abs_err"],
            "hyperhoneycomb_spectrum_err": hh_spec_err,
            "kitaev_vortex_free_e0_per_cell_36x36": kit_e_cell,
        },
    )


def _suite_stabilizer_vs_statevector(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    sp = SpinModelSpec(family="toric_code_2d", l1=2, l2=2, Je=1.0, Jm=1.0)
    cmp_tc = compare_solvers(sp, solvers=["ed", "stabilizer", "camps"], chi_max=8, n_sweeps=4, seed=seed)
    per = cmp_tc["comparison"]["per_solver"]
    e_ref = abs(float(cmp_tc["comparison"]["reference_energy_per_spin"]))
    stab_err = float(per["stabilizer"]["abs_energy_error_per_spin"])
    camps_err = float(per["camps"]["abs_energy_error_per_spin"])
    disc = worst(stab_err, camps_err)
    tol = 1.0e-11
    return CrossCheckItem(
        suite="stabilizer_toric_code",
        title="2D Toric Code Stabilizer Tableau vs Exact Statevector ED vs chi=1 Spin CAMPS",
        methods_compared=("Pauli_Stabilizer", "Lanczos_ED", "Spin_CAMPS"),
        metric_name="max |ΔE0/P|",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("stabilizer_tableau_e0_vs_ed", stab_err, tol, "independent_implementation", e_ref,
                        subject=("clifford", "kitaev"), against=("lab",), reference="Lanczos ED of the spin model", exact_reference="ED"),
            CheckRecord("chi1_camps_e0_vs_ed", camps_err, tol, "independent_implementation", e_ref,
                        subject=("camps",), against=("lab",), reference="Lanczos ED of the spin model", exact_reference="ED"),
        ),
    )


def _suite_spin1_haldane_aklt(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    sp = SpinModelSpec(family="spin1_haldane_chain", n_sites=6, boundary="open", J=1.0, beta_bq=1.0 / 3.0)
    cmp_s1 = compare_solvers(sp, solvers=["aklt_exact", "ed", "mps"], chi_max=16, n_sweeps=8, seed=seed)
    per = cmp_s1["comparison"]["per_solver"]
    e_aklt = float(per["aklt_exact"]["energy_per_bond"])
    e_ref = abs(float(cmp_s1["comparison"]["reference_energy_per_spin"]))
    aklt_err = abs(e_aklt - (-2.0 / 3.0))
    ed_err = float(per["ed"]["abs_energy_error_per_spin"])
    mps_err = float(per["mps"]["abs_energy_error_per_spin"])
    disc = worst(aklt_err, ed_err, mps_err)
    tol = 1.0e-8
    # Literature: periodic Heisenberg (beta_bq = 0) rings N = 8, 10 against the exact-diagonalization table of
    # Golinelli et al. (12 decimals; stated precision better than 1e-11). Our sector Lanczos agrees to ~1e-12.
    lit_e_err, lit_gap_err = [], []
    for n_ring, (e_lit, gap_lit) in GOLINELLI1994_SPIN1_RING_E0_GAP.items():
        e_n, gap_n = _spin1_ring_e0_and_gap(n_ring)
        lit_e_err.append(abs(e_n - e_lit))
        lit_gap_err.append(abs(gap_n - gap_lit))
    lit_tol = 1.0e-10  # definition: 10 x the precision stated with the published table
    return CrossCheckItem(
        suite="spin1_aklt_spt",
        title="Spin-1 AKLT Analytical chi=2 MPS (-2/3 per bond) vs U(1) Sector ED vs FSA-MPO DMRG & Golinelli 1994 Heisenberg Rings",
        methods_compared=("AKLT_Exact_MPS", "U1_Sector_ED", "Spin1_DMRG", "Golinelli_1994_ED_Table"),
        metric_name="max(|E_bond + 2/3|, |ΔE0/L|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(within(disc, tol) and within(worst(*lit_e_err, *lit_gap_err), lit_tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("aklt_bond_energy", aklt_err, tol, "analytic", 2.0 / 3.0, subject=("spin1",),
                        reference="AKLT exact bond energy -2/3"),
            CheckRecord("u1_sector_ed_e0_vs_aklt_mps", ed_err, tol, "independent_implementation", e_ref,
                        subject=("spin1",), against=("spin1",), reference="chi = 2 AKLT MPS"),
            CheckRecord("fsa_dmrg_e0_vs_aklt_mps", mps_err, tol, "independent_implementation", e_ref,
                        subject=("spin1",), against=("spin1",), reference="chi = 2 AKLT MPS"),
            CheckRecord("heisenberg_ring_e0_vs_golinelli1994", float(worst(*lit_e_err)), lit_tol, "literature",
                        abs(GOLINELLI1994_SPIN1_RING_E0_GAP[8][0]), subject=("spin1",),
                        reference="Golinelli, Jolicoeur & Lacaze, PRB 50, 3037 (1994), Table I", note="N = 8, 10",
                        exact_reference="ED"),
            CheckRecord("heisenberg_ring_gap_vs_golinelli1994", float(worst(*lit_gap_err)), lit_tol, "literature",
                        GOLINELLI1994_SPIN1_RING_E0_GAP[10][1], subject=("spin1",),
                        reference="Golinelli, Jolicoeur & Lacaze, PRB 50, 3037 (1994), Table I", note="N = 8, 10",
                        exact_reference="ED"),
        ),
        details={"golinelli1994_e0_abs_err": lit_e_err, "golinelli1994_gap_abs_err": lit_gap_err},
    )


def _suite_fermion_and_kondo(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    # 2x2 Hubbard ladder: Canonical (N_up, N_dn) Kronecker ED vs 12-Coset Z2^F Fermionic CAMPS vs MPS
    sp_hub = SpinModelSpec(family="hubbard_2d", l1=2, l2=2, boundary="open", t=1.0, t_perp=1.2, U=4.0, n_up=2, n_down=2)
    cmp_f = compare_solvers(sp_hub, solvers=["ed", "camps", "mps"], chi_max=28, n_sweeps=8, seed=seed)
    per_f = cmp_f["comparison"]["per_solver"]
    e_hub = abs(float(cmp_f["comparison"]["reference_energy_per_spin"]))
    err_f_camps = float(per_f["camps"]["abs_energy_error_per_spin"])
    err_f_mps = float(per_f["mps"]["abs_energy_error_per_spin"])
    err_f = worst(err_f_camps, err_f_mps)
    # 1D Kondo lattice (L=3): Canonical (N_c, 2Sz) ED vs Hybrid (12,4,4) Fermion-Spin CAMPS
    sp_kl = SpinModelSpec(family="kondo_lattice_1d", n_sites=3, boundary="open", t=1.0, J_K=2.5, J_H=0.3)
    cmp_k = compare_solvers(sp_kl, solvers=["ed", "camps"], chi_max=28, n_sweeps=8, seed=seed)
    err_k = float(cmp_k["comparison"]["per_solver"]["camps"]["abs_energy_error_per_spin"])
    e_kondo = abs(float(cmp_k["comparison"]["reference_energy_per_spin"]))
    disc = worst(err_f, err_k)
    tol = 1.0e-4
    return CrossCheckItem(
        suite="fermion_kondo_camps",
        title="Canonical Fermion/Kondo Sector Kronecker ED vs 12-Coset Z2^F & (12,4,4) Hybrid CAMPS",
        methods_compared=("Canonical_Sector_ED", "12Coset_Fermion_CAMPS", "Hybrid_Kondo_CAMPS"),
        metric_name="max |ΔE0/mode|",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("hubbard_fermionic_camps_e0_vs_ed", err_f_camps, tol, "independent_implementation", e_hub,
                        subject=("fermion",), against=("fermion",), reference="canonical (N_up, N_dn) sector ED", exact_reference="ED"),
            CheckRecord("hubbard_mps_e0_vs_ed", err_f_mps, tol, "independent_implementation", e_hub,
                        subject=("fermion",), against=("fermion",), reference="canonical (N_up, N_dn) sector ED", exact_reference="ED"),
            CheckRecord("kondo_hybrid_camps_e0_vs_ed", err_k, tol, "independent_implementation", e_kondo,
                        subject=("kondo",), against=("kondo",), reference="canonical (N_c, 2S^z) sector ED", exact_reference="ED"),
        ),
    )


def _suite_finite_t_four_way(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    sp_xx = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="open", Jx=2.0, Jy=2.0, Jz=0.0)
    rep = compare_finite_t_solvers(
        sp_xx,
        temperatures_K=(6.0, 20.0, 60.0),
        solvers=("free_xx_exact", "exact_full", "sector_exact", "purification"),
        chi_max=16,
        energy_tol_meV=5.0e-3,
        seed=seed,
    )
    disc = worst(rep.max_energy_discrepancy_meV, float(rep.max_chi_zz_discrepancy_emu_mol or 0.0))
    tol = 5.0e-3
    # METTS (Markov sampling of minimally entangled typical states) on the same chain, in units of its
    # block-jackknife standard error (16 blocks of 12 samples).
    metts_r = run_metts_thermodynamics(sp_xx, (6.0, 20.0, 60.0), chi_max=16, n_samples=192, n_jackknife_blocks=16, seed=seed)
    # Per-solver components against the reference solver (`exact_full`, full-2^L Lehmann Gibbs in `ftlm`).
    ref_run = rep.runs.get(str(rep.reference_solver), {})
    u_scale = float(np.max(np.abs(ref_run["u_meV"]))) if ref_run.get("u_meV") is not None else None
    x_scale = (
        float(np.max(np.abs(ref_run["chi_zz_emu_per_mol"]))) if ref_run.get("chi_zz_emu_per_mol") is not None else None
    )
    # Tolerances relative to the signal, set by what each method is, not by this case:
    # - two exact evaluations (Jordan-Wigner, U(1) sectors vs full Lehmann) differ only by roundoff, so
    #   1e-10 of the signal leaves six orders of magnitude above double precision;
    # - TFD purification is a deterministic approximation (finite dbeta, chi_max) and is held to 0.1 % of the
    #   signal. Negative control: a 1 % error in the coupling changes u by ~1 % (tests/test_cross_check_strength.py).
    rel_tol = {"free_xx_exact": 1.0e-10, "sector_exact": 1.0e-10, "purification": 1.0e-3}
    ft_meta = {
        "free_xx_exact": ("analytic", ("ftlm",), (), "Jordan-Wigner free fermions"),
        "sector_exact": ("independent_implementation", ("sectors",), ("ftlm",), "full-2^L Lehmann Gibbs"),
        "purification": ("independent_implementation", ("purification",), ("ftlm",), "full-2^L Lehmann Gibbs"),
    }
    ft_exact = "ED" if rep.reference_solver == "exact_full" else ""
    ft_checks = []
    for s_name, (kind, subj, agn, ref_label) in ft_meta.items():
        run_s = rep.runs.get(s_name, {})
        if not run_s.get("eligible"):
            continue
        rt = rel_tol[s_name]
        ft_checks.append(CheckRecord(f"{s_name}_u_vs_{rep.reference_solver}", float(run_s.get("max_abs_energy_diff_meV", math.nan)),
                                     rt * float(u_scale if u_scale is not None else math.nan), kind, u_scale,
                                     subject=subj, against=agn, reference=ref_label, note=f"tolerance {rt:g} x max |u|",
                                     exact_reference=ft_exact if kind == "independent_implementation" else ""))
        if run_s.get("max_abs_chi_zz_diff_emu_mol") is not None:
            ft_checks.append(CheckRecord(f"{s_name}_chi_zz_vs_{rep.reference_solver}", float(run_s["max_abs_chi_zz_diff_emu_mol"]),
                                         rt * float(x_scale if x_scale is not None else math.nan), kind, x_scale,
                                         subject=subj, against=agn, reference=ref_label, note=f"tolerance {rt:g} x max |chi_zz|",
                                         exact_reference=ft_exact if kind == "independent_implementation" else ""))
    if ref_run.get("u_meV") is not None and ref_run.get("chi_zz_emu_per_mol") is not None:
        ft_checks.append(_z_check("metts_u_vs_exact_full", metts_r.internal_energy_per_site_meV, metts_r.internal_energy_err_meV,
                                  ref_run["u_meV"], subject=("metts",), against=("ftlm",),
                                  reference_label="full-2^L Lehmann Gibbs", exact_reference=ft_exact))
        ft_checks.append(_z_check("metts_chi_zz_vs_exact_full", metts_r.chi_kubo_tensor_emu_per_mol[:, 2, 2],
                                  metts_r.chi_kubo_tensor_err_emu_per_mol[:, 2, 2], ref_run["chi_zz_emu_per_mol"],
                                  subject=("metts",), against=("ftlm",), reference_label="full-2^L Lehmann Gibbs", exact_reference=ft_exact))
    return CrossCheckItem(
        suite="finite_t_four_way",
        title="Finite-T Methods: Free-Fermion JW vs Full-2^L Gibbs vs U(1) Sectors vs TFD Purification vs METTS",
        methods_compared=("Jordan_Wigner_Exact", "Full_Lehmann", "U1_Sector_Gibbs", "TFD_Purification", "METTS"),
        metric_name="max(|Δu| [meV], |Δχ_zz| [emu/mol]) of the deterministic methods; METTS in units of its error bar",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(rep.all_consistent and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=tuple(ft_checks),
    )


def _suite_dynamics_and_nmr_t1(seed: int) -> CrossCheckItem:
    _ = seed
    sp_dm = SpinModelSpec(
        family="heisenberg_xyz_chain",
        n_sites=5,
        boundary="open",
        Jx=1.0,
        Jy=0.7,
        Jz=1.3,
        Dm=(0.0, 0.0, 0.35),
    )
    rep = compare_dynamical_solvers(
        sp_dm,
        temperatures_K=(8.0,),
        t_max_meV_inv=5.0,
        dt_meV_inv=0.08,
        eta_broadening_meV=0.30,
        chi_cool=20,
        chi_dyn=24,
        nmr_isotope="63Cu",
        hyperfine_T_per_muB=1.0,
    )
    disc = worst(rep.wightman_tensor_max_abs_diff, 0.1 * rep.nmr_inv_t1_max_rel_diff)
    tol = 6.0e-3
    return CrossCheckItem(
        suite="dynamics_barthel_vs_lehmann",
        title="Off-Diagonal 3x3 S_ab(q,w;T) & SI Moriya 63Cu 1/T1: Exact Lehmann vs Barthel Ancilla-Backwards TFD",
        methods_compared=("Exact_Lehmann_3x3", "Barthel_TFD_MPS"),
        metric_name="max(|ΔC_ab(t)|, 0.1·rel_err(1/T1))",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(rep.passed and within(disc, tol)),
        elapsed_s=rep.elapsed_s,
        checks=(
            CheckRecord("barthel_tfd_wightman_vs_lehmann", float(rep.wightman_tensor_max_abs_diff), tol,
                        "independent_implementation", subject=("thermo_dynamics",), against=("thermo_dynamics",),
                        reference="exact full-spectrum Lehmann (separate code path)",
                        note="absolute, on spin-1/2 correlators |C_ab(t)| <= 1/4", exact_reference="ED"),
            CheckRecord("barthel_tfd_moriya_t1_vs_lehmann", float(rep.nmr_inv_t1_max_rel_diff), tol / 0.1,
                        "independent_implementation", 1.0, subject=("thermo_dynamics",), against=("thermo_dynamics",),
                        reference="exact full-spectrum Lehmann (separate code path)", note="relative error of 1/T1", exact_reference="ED"),
        ),
        details={"t1_rel_diff": rep.nmr_inv_t1_max_rel_diff, "wightman_diff": rep.wightman_tensor_max_abs_diff},
    )


def _suite_cef_downfolding_and_multilevel(seed: int) -> CrossCheckItem:
    _ = seed
    t0 = time.perf_counter()
    # 1) 2-site 36x36 Fock SW/Lowdin downfolding vs closed-form Rau-Lee-Kee formula (zeta << J_H << U)
    ion = solve_single_ion({"shell": "t2g5", "U": 8000.0, "hund": 800.0, "soc": 5.0})
    proj = project_low_energy_multiplet(ion, keep="lowest_kramers_doublet")
    t1, t2, t3, t4 = 3.0, 5.0, -4.0, 1.5
    b_sw = downfold_two_site_exchange(
        proj, {"angle": 90, "axis": "z", "t1": t1, "t2": t2, "t3": t3, "t4": t4}, method="second_order_sw"
    )
    rlk = rau_lee_kee_perturbative_jkgamma(t1=t1, t2=t2, t3=t3, t4=t4, U=8000.0, J_hund=800.0)
    # Every coupling here is O(t^2/U) ~ 1e-3 meV, so an absolute meV tolerance would accept all-zero output:
    # compare relative to the largest coupling. Measured 2.3e-3 - 3.7e-3 (higher-order zeta / J_H, t / U).
    sw_vec = np.array([b_sw.J_meV, b_sw.K_meV, b_sw.Gamma_meV, b_sw.Gamma_prime_meV], dtype=np.float64)
    rlk_vec = np.array([rlk["J_meV"], rlk["K_meV"], rlk["Gamma_meV"], rlk["Gamma_prime_meV"]], dtype=np.float64)
    rlk_scale = float(np.max(np.abs(rlk_vec)))
    rlk_diff = float(np.max(np.abs(sw_vec - rlk_vec))) / worst(rlk_scale, 1.0e-300)
    rlk_tol = 1.0e-2
    # 2) Multi-level CEF dimer: LocalMultipletExpansion exact_full vs TFD Purification on d=4 kept CEF quartet
    ion_yb = solve_single_ion({"shell": "Yb3+", "crystal_field": {"B20": -0.04, "B40": 0.002, "B44": 0.01}})
    lme = LocalMultipletExpansion.from_angular_momentum_exchange(
        ion_yb,
        keep=4,
        num_sites=2,
        bonds=[(0, 1, "b")],
        bond_j_tensors_meV={"b": 0.05},
    )
    r_lme_ex = lme.solve((5.0, 20.0), method="exact_full")
    r_lme_pu = lme.solve((5.0, 20.0), method="purification", chi_max=16)
    chi_scale = float(np.max(np.abs(r_lme_ex.chi_kubo_tensor_emu_per_mol)))
    lme_diff = float(np.max(np.abs(r_lme_ex.chi_kubo_tensor_emu_per_mol - r_lme_pu.chi_kubo_tensor_emu_per_mol))) / worst(
        chi_scale, 1.0e-300
    )
    lme_tol = 1.0e-4  # chi_max = 16 keeps the full d^2 = 16 space; only the imaginary-time step remains (2e-6)
    # Components in units of their own tolerance.
    disc = worst(rlk_diff / rlk_tol, lme_diff / lme_tol)
    tol = 1.0
    return CrossCheckItem(
        suite="cef_downfolding_multilevel",
        title="2-Site Fock Exchange Downfolding vs Rau-Lee-Kee Formula & Multi-Level CEF Exact vs Purification",
        methods_compared=("Fock_2Site_Downfolding", "Rau_Lee_Kee_Analytic", "MultiLevel_CEF_Exact_vs_TFD"),
        metric_name="max(rel_Δ(J,K,Γ,Γ') / 1e-2, rel_Δχ_CEF / 1e-4)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=within(disc, tol),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("fock_sw_vs_rau_lee_kee", rlk_diff, rlk_tol, "analytic", 1.0,
                        note="relative to the largest coupling (~1e-3 meV)", subject=("downfolding", "single_ion"),
                        reference="Rau-Lee-Kee closed form"),
            CheckRecord("multilevel_cef_exact_vs_purification", lme_diff, lme_tol, "independent_implementation", 1.0,
                        note="relative to max |chi|", subject=("purification",), against=("multiplet_lattice",),
                        reference="multi-level CEF exact_full Lehmann", exact_reference="ED"),
        ),
        details={
            "rlk_max_rel_diff": rlk_diff,
            "rlk_coupling_scale_meV": rlk_scale,
            "multilevel_chi_rel_diff": lme_diff,
            "multilevel_chi_scale_emu_per_mol": chi_scale,
        },
    )


def _suite_impurity_and_dmft_limits(seed: int) -> CrossCheckItem:
    _ = seed
    t0 = time.perf_counter()
    # 1) Finite-T -> 0 multi-sector Lehmann Anderson impurity A_f(w) vs T = 0 continued-fraction Lanczos
    cmp_imp = compare_finite_t_impurity_with_zero_t_lanczos(n_sites=3, low_temperature_K=0.04, eta_broadening_meV=0.12)
    spec_diff = float(cmp_imp["spectral_A_max_abs_diff"])
    # 2) U = 0 non-interacting Matsubara Green's function G_0(iw_n) vs multi-sector Lehmann solver
    imp_u0 = solve_finite_t_anderson_impurity(
        (10.0,),
        U_f_meV=0.0,
        eps_f_meV=-0.4,
        bath_energies_meV=(-0.8, +0.9),
        bath_hybridizations_meV=(0.35, 0.45),
        n_matsubara=32,
        compute_susceptibility=False,
    )
    u0_err = float(imp_u0.noninteracting_resolvent_max_abs_error)
    # 3) Bethe-lattice ED-DMFT self-consistency residual |Delta - t^2 G_imp| & |G_loc - G_imp|
    dmft = run_ed_dmft(U_meV=2.0, t_meV=1.0, temperature_K=1.5, lattice="bethe", n_bath=4, max_iter=35)
    dmft_err = worst(float(dmft.self_consistency_delta_diff_meV), float(dmft.gloc_gimp_matsubara_max_diff))
    disc = worst(spec_diff, u0_err, dmft_err)
    tol = 5.0e-3
    imp_checks = (
        CheckRecord("finite_t_sector_lehmann_vs_zero_t_lanczos_A", spec_diff, tol, "independent_implementation",
                    subject=("dmft",), against=("impurity",), reference="T = 0 continued-fraction Lanczos",
                    note="absolute, A_f(w) in 1/meV", exact_reference="ED"),
        CheckRecord("u0_greens_vs_resolvent", u0_err, tol, "analytic", subject=("dmft",),
                    reference="non-interacting resolvent (G_0^-1 = i w_n - eps_f - Delta)"),
        CheckRecord("bethe_dmft_fixed_point_residual", dmft_err, tol, "self_consistency", subject=("dmft",),
                    note="convergence of the DMFT loop, not a test of its correctness"),
    )
    return CrossCheckItem(
        suite="impurity_and_dmft",
        title="Finite-T->0 Sector Lehmann vs T=0 Lanczos A_f(w), U=0 Analytic G(iw_n) & Bethe ED-DMFT Fixed Point",
        methods_compared=("Sector_Lehmann_SIAM", "ZeroT_CF_Lanczos", "Analytic_U0_Greens", "Bethe_ED_DMFT"),
        metric_name="max(|ΔA(w)|, |ΔG_U0|, |Δ-t^2 G_imp|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=imp_checks,
        details={"spectral_diff": spec_diff, "u0_greens_err": u0_err, "dmft_self_consistency_err": dmft_err},
    )


def _suite_plateaus_lswt_and_classical(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    # 1) Polarized Bernu-12 Triangular XXZ + DM: all 12 1-magnon exact quantum ED modes vs 24x24 Colpa LSWT!
    sp_b12 = SpinModelSpec(
        family="triangular_2d",
        cluster_preset="bernu_12",
        J=1.0,
        Jz=1.2,
        Dm=(0.0, 0.0, 0.15),
        B_cubic=(0.0, 0.0, 8.0),
    )
    f_mod = sp_b12.to_frustrated_2d_model()
    e0_sat = float(f_mod.exact_u1_sector_ed(0)["energy"])
    sec1 = f_mod.exact_u1_sector_ed(1, k_lowest=12)
    ed_gaps = np.sort(np.asarray(sec1["lowest_eigenvalues"], dtype=np.float64) - e0_sat)
    lswt_mod = LinearSpinWaveModel.from_spec(sp_b12)
    out_lswt = lswt_mod.solve_spectrum([[0.0, 0.0, 0.0]], spin_dirs=np.tile([0.0, 0.0, 1.0], (12, 1)))
    w12 = np.sort(np.asarray(out_lswt["omegas_meV"][0], dtype=np.float64))
    err_1mag = worst(
        abs(e0_sat - float(out_lswt["lswt_ground_energy_per_cell_meV"])),
        float(np.max(np.abs(w12 - ed_gaps))),
    )

    # 2) Shastry-Sutherland 2x2 torus (N=16) dimer singlet: exact -3/8 J per spin vs chi=1 Spin CAMPS vs U(1)_Sz Plateau ED
    sp_ss = SpinModelSpec(family="shastry_sutherland_2d", l1=2, l2=2, boundary="torus", J=1.0, J_prime=0.35)
    cmp_ss = compare_solvers(sp_ss, solvers=["ed", "camps"], chi_max=4, n_sweeps=4, seed=seed)
    plat_ss = solve_magnetization_plateaus(sp_ss)
    e_ss_ed = float(cmp_ss["comparison"]["per_solver"]["ed"]["energy_per_spin"])
    e_ss_camps = float(cmp_ss["comparison"]["per_solver"]["camps"]["energy_per_spin"])
    e_ss_plat = float(np.min(np.array([s["energy_per_spin_zero_field"] for s in plat_ss.sectors], dtype=np.float64)))
    err_ss = worst(abs(e_ss_ed - (-0.375)), abs(e_ss_camps - (-0.375)), abs(e_ss_plat - (-0.375)))

    # 3) Open 1D Classical O(3) Heisenberg Chain: Fisher (1964) analytical exact vs PT Heatbath+Overrelaxation MC
    sp_cl = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=10, boundary="open", J=1.0)
    temps_cl = [4.0, 12.0, 30.0]
    mc_cl = run_classical_spin_mc(sp_cl, temps_cl, spin_length=0.5, n_therm=400, n_sweeps=1400, seed=seed)
    ex_cl = exact_fisher_1d_classical_chain(temps_cl, num_sites=10, J_meV=1.0, spin_length=0.5)
    # |u| = 0.052, 0.018, 0.007 meV at 4, 12, 30 K, so the former absolute 1.5e-2 meV accepted u = 0 at 30 K.
    # Judge the MC against Fisher's exact result in units of the MC's own error bar instead.
    du_cl = np.abs(mc_cl.internal_energy_per_site_meV - ex_cl["internal_energy_per_site_meV"])
    err_cl = float(np.max(du_cl))
    z_cl = worst(du_cl / np.maximum(np.asarray(mc_cl.internal_energy_per_site_err_meV, dtype=np.float64), 1.0e-300))
    z_cl_tol = 4.0

    # Literature: 4 x 4 periodic square-lattice Heisenberg ground state (lattice_graph + plateaus U(1) ED) against
    # the exact values Sandvik lists for his SSE benchmark; tolerance = half a unit in the last printed digit.
    e_sq, s_sq = _square_heisenberg_4x4_e_and_s_pipi()
    sq_e_err = abs(e_sq - SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI[0])
    sq_s_err = abs(s_sq - SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI[1])
    sq_e_tol, sq_s_tol = 5.0e-7, 5.0e-6  # definition: printed precision of -0.701780 and 1.47481

    # Exact components (ED vs LSWT in the saturated phase, dimer product state) in units of 1e-11 meV.
    disc = worst(err_1mag / 1.0e-11, err_ss / 1.0e-11, float(z_cl) / z_cl_tol, sq_e_err / sq_e_tol, sq_s_err / sq_s_tol)
    tol = 1.0
    return CrossCheckItem(
        suite="plateaus_lswt_classical",
        title="Bernu-12 1-Magnon ED vs Colpa LSWT, SS Dimer ED vs chi=1 CAMPS & Fisher Analytic vs Classical O(3) MC",
        methods_compared=("1Magnon_ED_vs_Colpa_LSWT", "SS_Plateau_ED_vs_chi1_CAMPS", "Fisher1964_vs_Classical_MC"),
        metric_name="max(|Δω_1mag| / 1e-11, |ΔE_SS| / 1e-11, z_MC(Δu_classical) / 4, 4x4 |ΔE/N| / 5e-7, |ΔS(π,π)| / 5e-6)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=within(disc, tol),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("bernu12_1magnon_ed_vs_colpa_lswt", err_1mag, 1.0e-11, "independent_implementation",
                        float(np.max(np.abs(ed_gaps))), subject=("lswt",), against=("plateaus",),
                        reference="1-magnon sector ED (LSWT is exact above saturation)", exact_reference="ED"),
            CheckRecord("ss_dimer_product_state", err_ss, 1.0e-11, "analytic", 0.375, subject=("lab", "camps", "plateaus"),
                        reference="Shastry-Sutherland dimer singlet, -3/8 J per spin"),
            CheckRecord("fisher_vs_classical_mc_z", float(z_cl), z_cl_tol, "analytic",
                        note="z-score in units of the MC error bar", subject=("classical_mc",), reference="Fisher (1964)"),
            CheckRecord("square_4x4_e_per_site_vs_sandvik1997", sq_e_err, sq_e_tol, "literature",
                        abs(SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI[0]), subject=("lattice_graph", "plateaus"),
                        reference="Sandvik, PRB 56, 11678 (1997), Table I: exact 4x4 E/N = -0.701780",
                        exact_reference="ED"),
            CheckRecord("square_4x4_s_pipi_vs_sandvik1997", sq_s_err, sq_s_tol, "literature",
                        SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI[1], subject=("lattice_graph", "plateaus"),
                        reference="Sandvik, PRB 56, 11678 (1997), Table I: exact 4x4 S(pi, pi) = 1.47481",
                        exact_reference="ED"),
        ),
        details={
            "bernu12_1mag_diff_meV": err_1mag,
            "ss_dimer_diff": err_ss,
            "fisher_mc_diff_meV": err_cl,
            "fisher_mc_max_z": float(z_cl),
            "fisher_mc_err_meV": [float(x) for x in mc_cl.internal_energy_per_site_err_meV],
            "square_4x4_e_per_site": e_sq,
            "square_4x4_s_pipi": s_sq,
        },
    )


def _suite_spin_ice_cmc_and_ewald(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    # 1) 1x1x1 (N=16) Dipolar Spin Ice: Exact 2^16 = 65,536 Boltzmann Partition Function vs Deterministic Loop+BKL CMC
    dy1 = PyrochloreSpinIceModel(lx=1, material_preset="dy2ti2o7")
    t_grid = np.geomspace(40.0, 0.40, 12)
    ex16 = dy1.exact_partition_function_thermodynamics(t_grid)
    cmc16 = dy1.run_cmc(t_grid, n_therm=450, n_meas=2000, chunk_sweeps=10, loop_moves_per_sweep=5, seed=seed)
    cmc_err = float(np.max(np.abs(cmc16["energy_per_spin_K"] - np.asarray(ex16["energy_per_spin_K"]))))

    # 2) 3D Ewald dipolar internal field (demag_factor = 1/3) vs open-space spherical cutoff direct lattice sum on magnetized q=0 state
    oxy = build_pyrochlore_oxygen_sites(dy1)
    sigma_q0 = np.array([1.0 if (s in (0, 1)) else -1.0 for s in dy1.sublattices], dtype=np.float64)
    pref_t = (DIPOLE_T_ANG3_PER_MUB * dy1.mu_eff_muB) / (dy1.lattice_a_angstrom ** 3)
    rcut = 12.0
    g1d = np.arange(-13, 14, dtype=np.float64)
    nx, ny, nz = np.meshgrid(g1d, g1d, g1d, indexing="ij")
    shifts = np.stack([nx.reshape(-1), ny.reshape(-1), nz.reshape(-1)], axis=1)
    p0 = oxy["tet_center_positions"][0]
    b_sph = np.zeros(3, dtype=np.float64)
    for j in range(dy1.n_spins):
        dv = p0 - (dy1.positions[j] + shifts)
        r2 = np.sum(dv * dv, axis=1)
        m = (r2 > 1.0e-12) & (r2 <= rcut * rcut)
        dvm, rvm = dv[m], np.sqrt(r2[m])
        mu_d = sigma_q0[j] * dy1.easy_axes[j]
        b_sph += pref_t * np.sum((3.0 * (dvm @ mu_d)[:, None] * dvm / (rvm[:, None] ** 5)) - (mu_d[None, :] / (rvm[:, None] ** 3)), axis=0)
    f_ew = build_ewald_dipolar_field_tensor_T(p0[None, :], dy1.positions, dy1.easy_axes, dy1.box_lengths, mu_eff_muB=dy1.mu_eff_muB, lattice_a_angstrom=dy1.lattice_a_angstrom, demag_factor=1.0 / 3.0)
    ew_sphere_diff = float(np.max(np.abs(f_ew[0] @ sigma_q0 - b_sph)))

    cmc_check = _z_check(
        "loop_bkl_cmc_u_vs_exact_partition_function",
        cmc16["energy_per_spin_K"],
        cmc16["energy_err_K"],
        ex16["energy_per_spin_K"],
        subject=("spin_ice",),
        against=("spin_ice",),
        reference_label="exact 2^16-state partition function", exact_reference="exact_enumeration",
    )
    ew_tol = 3.0e-3
    return CrossCheckItem(
        suite="spin_ice_cmc_and_ewald",
        title="2^16 Exact Partition Function vs Deterministic Loop+BKL CMC & 3D Ewald (N=1/3) vs Open-Sphere Dipole Sum",
        methods_compared=("Exact_2^16_Boltzmann", "Loop_BKL_Deterministic_CMC", "Ewald_vs_Spherical_Direct_Sum"),
        metric_name="z(E_CMC vs exact) and |ΔB_Ewald| [T]",
        measured_discrepancy=float(cmc_check.measured),
        tolerance=float(cmc_check.tolerance),
        passed=bool(cmc_check.passed and within(ew_sphere_diff, ew_tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            cmc_check,
            CheckRecord("ewald_q0_field_vs_open_sphere_sum", ew_sphere_diff, ew_tol, "independent_implementation",
                        float(np.max(np.abs(b_sph))), subject=("spin_ice",), against=("inline_lattice_sum",),
                        reference="direct dipole sum over a sphere of radius 12 a (written in the suite)"),
        ),
        details={"cmc_vs_exact_K": cmc_err, "cmc_z": float(cmc_check.measured), "ewald_vs_sphere_T": ew_sphere_diff},
    )


def _suite_thermal_hall_and_bec_qcp(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    # 1) Colpa symplectic c2 Berry curvature vs 1-magnon spin-flip Bloch Chern + 4-spin dimer ED vs bond-operator BdG
    th_lim = verify_thermal_hall_solvable_limits(nk=16, seed=seed)
    # 2) Open-cluster Lehmann energy-current Kubo + Qin-Niu-Shi +2 M_E^z / T Ward cancellation
    pos_4 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    j_dm = -1.0 * np.eye(3, dtype=np.float64) + np.array([[0.0, 0.3, 0.0], [-0.3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    bonds_4 = [(0, 1, j_dm), (1, 2, j_dm), (2, 3, j_dm), (3, 0, j_dm)]
    ward = compute_open_cluster_kubo_thermal_hall(pos_4, bonds_4, (10.0,), eff_field_meV=(0.0, 0.0, 0.4))
    ward_res = worst(float(ward.ward_identity_eta0_residual), float(ward.origin_shift_invariance_residual))
    # 3) YbCl3 BEC-QCP Maxwell magnetocaloric relation |(dM/dT)_H - (dS/dH)_T| & H >= H_s LSWT vs exact 1-magnon
    bec = Quasi2DMagnonBECModel()
    sc = bec.scan_phase_diagram((0.25, 0.60), (5.0, 6.2))
    lswt_2d, n_pol = bec.build_2d_lswt_model(6.5)
    q_chk = np.array([[0.4, 0.7, 0.0], [1.1, -0.5, 0.0]])
    w_lswt = np.sort(np.asarray(lswt_2d.solve_spectrum(q_chk, spin_dirs=n_pol)["omegas_meV"]), axis=1)
    bec_2d = Quasi2DMagnonBECModel(J_perp_over_J=0.0)
    w_ex = np.sort(bec_2d.exact_high_field_magnon_dispersion_meV(q_chk[:, :2], 6.5), axis=1)
    bec_lswt_diff = float(np.max(np.abs(w_lswt - w_ex)))

    disc = worst(
        float(th_lim["exact_1magnon_vs_colpa_max_omega_err_meV"]),
        float(th_lim["exact_1magnon_vs_colpa_max_kappa_err"]),
        float(th_lim["random_u1_gauge_invariance_residual"]),
        float(th_lim["isolated_dimer_triplon_vs_ed16_max_err_meV"]),
        ward_res,
        bec_lswt_diff,
    )
    # The BEC Maxwell residual is not part of the verdict: (dM/dT)_H and (dS/dH)_T are finite differences
    # of the same four Omega(T +- dT, H +- dH) values and agree algebraically, so it cannot fail.
    tol = 1.0e-7
    th_checks = (
        CheckRecord("colpa_berry_omega_vs_1magnon_bloch", float(th_lim["exact_1magnon_vs_colpa_max_omega_err_meV"]), tol,
                    "independent_implementation", subject=("thermal_hall",), against=("thermal_hall",),
                    reference="exact 1-magnon Bloch Hamiltonian (separate code path)", exact_reference="ED"),
        CheckRecord("colpa_kappa_vs_1magnon_bloch", float(th_lim["exact_1magnon_vs_colpa_max_kappa_err"]), tol,
                    "independent_implementation", subject=("thermal_hall",), against=("thermal_hall",),
                    reference="exact 1-magnon Bloch Hamiltonian (separate code path)", exact_reference="ED"),
        CheckRecord("random_u1_gauge_invariance", float(th_lim["random_u1_gauge_invariance_residual"]), tol,
                    "self_consistency", subject=("thermal_hall",), note="Berry curvature under a random U(1) gauge"),
        CheckRecord("isolated_dimer_triplon_vs_4spin_ed", float(th_lim["isolated_dimer_triplon_vs_ed16_max_err_meV"]), tol,
                    "independent_implementation", subject=("thermal_hall",), against=("thermal_hall",),
                    reference="16-state 4-spin ED", exact_reference="ED"),
        CheckRecord("open_cluster_kubo_ward_identity", float(ward.ward_identity_eta0_residual), tol, "analytic",
                    subject=("thermal_hall",), reference="Qin-Niu-Shi: Kubo + 2 M_E^z / T is eta-independent"),
        CheckRecord("open_cluster_origin_shift_invariance", float(ward.origin_shift_invariance_residual), tol,
                    "self_consistency", subject=("thermal_hall",)),
        CheckRecord("bec_lswt_vs_exact_1magnon_dispersion", bec_lswt_diff, tol, "analytic", float(np.max(np.abs(w_ex))),
                    subject=("lswt", "bec_qcp"), reference="exact 1-magnon dispersion above the saturation field"),
    )
    return CrossCheckItem(
        suite="thermal_hall_and_bec_qcp",
        title="Colpa c2 Berry vs 1-Magnon Bloch, Triplon vs 4-Spin ED, Kubo+2M_E/T Ward & BEC LSWT",
        methods_compared=("Colpa_c2_vs_1Magnon_Bloch", "Triplon_vs_4Spin_ED", "Kubo_QinNiuShi_Ward", "BEC_LSWT"),
        metric_name="max(Berry/dimer/Ward/LSWT residual)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(bool(th_lim["passed_all_audits"]) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=th_checks,
        details={"bec_maxwell_residual_diagnostic_muB_per_K": float(sc.maxwell_consistency_residual_muB_per_K)},
    )


def _suite_disorder_sdrg_and_stretched_nmr(seed: int) -> CrossCheckItem:
    t0 = time.perf_counter()
    # 1) 1D XXZ log-variable SDRG decimation vs exact 4-site open quantum ED
    j_4 = (0.015, 2.0, 0.012)
    rg4 = run_dasgupta_ma_sdrg(4, couplings_perp=j_4, anisotropy_delta=0.5, boundary="open")
    from .single_ion import spin_matrices

    s_ops = spin_matrices(0.5)
    sx, sy, sz = s_ops["Sx"], s_ops["Sy"], s_ops["Sz"]
    id2 = np.eye(2, dtype=np.complex128)

    def _op4(op: np.ndarray, idx: int) -> np.ndarray:
        mats = [op if k == idx else id2 for k in range(4)]
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    h4 = np.zeros((16, 16), dtype=np.complex128)
    for b_i, jb in enumerate(j_4):
        h4 += jb * (_op4(sx, b_i) @ _op4(sx, b_i + 1) + _op4(sy, b_i) @ _op4(sy, b_i + 1) + 0.5 * (_op4(sz, b_i) @ _op4(sz, b_i + 1)))
    ev4 = np.linalg.eigvalsh(h4)
    gap_ed = float(ev4[1] - ev4[0])
    gap_rg = float(rg4.singlet_bonds[-1].singlet_triplet_gap_meV)
    # The low-energy gap is ~3.6e-5 meV, so an absolute tolerance would be vacuous: compare relatively.
    # Second-order Dasgupta-Ma decimation has a relative error O(J_weak / J_strong) (= 7.5e-3 here; measured
    # 9.4e-3, and 8.7e-2 at ten times the ratio), so the tolerance is 2 J_weak / J_strong.
    sdrg_rel_err = abs(gap_ed - gap_rg) / worst(abs(gap_ed), 1.0e-300)
    sdrg_tol = 2.0 * worst(j_4[0], j_4[2]) / j_4[1]

    # 2) Quenched-disorder U(1)_Sz ensemble local-vs-bulk susceptibility & NMR 1st-moment Knight-shift sum rule
    ens = run_disordered_spin_ensemble("1d_chain", n_sites=6, temperatures_K=(0.5, 2.0), b_ext_T=2.0, n_samples=4, disorder_delta=0.6, seed=seed)
    nmr_d = simulate_disordered_nmr_and_stretched_t1(ens)
    # Identity guards (self_consistency): sum_i <S_i^z S_tot^z> == <S_tot^z S_tot^z> and the on-site NMR first
    # moment == bulk Knight shift hold algebraically; they only catch site-indexing / vacancy-mapping bugs and
    # are kept out of the cross-validation discrepancy (machine-precision tolerance instead).
    chi_sum_identity = float(ens.site_vs_bulk_chi_sum_rule_residual)
    m1_identity_percent = float(nmr_d.first_moment_vs_bulk_sum_rule_residual_percent)
    identities_ok = within(chi_sum_identity, 1.0e-10) and within(m1_identity_percent, 1.0e-8)

    # 3) Analytical beta = 1/2 Pollak-Johnston inverse-Laplace pair vs stretched-exponential fitter
    t_delays = np.geomspace(1.0e-3, 25.0, 60)
    r_exact_half = np.exp(-np.sqrt(t_delays / 1.0))
    fit_half = fit_stretched_exponential_recovery(t_delays, r_exact_half)
    johnston_err = worst(abs(fit_half.stretched_exponent_beta - 0.5), abs(fit_half.johnston_mean_t1_s - 2.0) / 2.0)
    johnston_tol = 2.5e-3

    # Each component is normalised by its own tolerance, so the suite discrepancy is in units of tolerance.
    disc = worst(sdrg_rel_err / sdrg_tol, johnston_err / johnston_tol)
    tol = 1.0
    return CrossCheckItem(
        suite="disorder_sdrg_stretched_nmr",
        title="Log-SDRG vs 4-Spin ED (relative gap), Pollak-Johnston beta=1/2 & Local-vs-Bulk Identity Guards",
        methods_compared=("Log_SDRG_vs_4Spin_ED", "Pollak_Johnston_Laplace", "Local_vs_Bulk_Identity_Guard"),
        metric_name="max(rel_Δgap_SDRG / (2 J_weak/J_strong), |Δβ_Johnston| / 2.5e-3)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(identities_ok and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("sdrg_gap_vs_4spin_ed", sdrg_rel_err, sdrg_tol, "independent_implementation", 1.0,
                        note="relative gap error; tolerance = 2 J_weak/J_strong (perturbative order)",
                        subject=("disorder",), against=("inline_dense_ed",), reference="4-spin dense ED", exact_reference="ED"),
            CheckRecord("pollak_johnston_beta_half", johnston_err, johnston_tol, "analytic", 0.5,
                        note="fitter on noise-free synthetic data with known answer", subject=("disorder",),
                        reference="Pollak-Johnston: <T1> = 2 T1* for beta = 1/2"),
            CheckRecord("site_sum_identity_chi", chi_sum_identity, 1.0e-10, "self_consistency",
                        note="algebraic identity; guards site indexing only", subject=("disorder",)),
            CheckRecord("site_sum_identity_first_moment", m1_identity_percent, 1.0e-8, "self_consistency",
                        note="algebraic identity; guards site indexing only", subject=("disorder",)),
        ),
        details={
            "sdrg_gap_ed_meV": gap_ed,
            "sdrg_gap_rg_meV": gap_rg,
            "sdrg_rel_err": sdrg_rel_err,
            "sdrg_tol": sdrg_tol,
            "johnston_err": johnston_err,
            "identity_chi_sum_residual": chi_sum_identity,
            "identity_first_moment_residual_percent": m1_identity_percent,
        },
    )


def _suite_abinitio_wannier_gipaw_covariance(seed: int) -> CrossCheckItem:
    from .abinitio import (
        AbInitioMaterialModel,
        audit_abinitio_consistency,
        parse_qe_gipaw_output,
        parse_qe_pw_structure,
        parse_wannier90_hr,
    )
    from .downfolding import rau_lee_kee_perturbative_jkgamma

    t0 = time.perf_counter()
    pw = parse_qe_pw_structure(
        """
CELL_PARAMETERS (angstrom)
  5.980000  0.000000  0.000000
 -2.990000  5.178832  0.000000
  0.000000  0.000000 15.000000
ATOMIC_POSITIONS (crystal)
  Ru  0.33333333  0.66666667  0.00000000
  Ru  0.66666667  0.33333333  0.00000000
  Cl  0.50000000  0.50000000  0.11000000
""",
        magnetic_elements=["Ru"],
    )
    t_z = np.array([[5.0, 15.0, 0.0], [15.0, 5.0, 0.0], [0.0, 0.0, -4.0]], dtype=np.float64)
    hr = [" w90", " 6", " 1", " 1"]
    h0 = np.zeros((6, 6), dtype=np.float64)
    h0[0:3, 3:6] = -t_z * 1.0e-3
    h0[3:6, 0:3] = -t_z.T * 1.0e-3
    for m in range(6):
        for n in range(6):
            hr.append(f"   0   0   0 {m+1:3d} {n+1:3d} {h0[m, n]:14.9f} {0.0:14.9f}")
    w_tb = parse_wannier90_hr("\n".join(hr), orbital_site_indices=[0, 0, 0, 1, 1, 1])
    gip = parse_qe_gipaw_output(
        """
Atom: 3 Cl   total EFG tensor (a.u.):
   0.180000   0.045000   0.000000
   0.045000   0.120000   0.000000
   0.000000   0.000000  -0.300000
""",
        site_isotopes={2: "35Cl"},
    )
    mat = AbInitioMaterialModel(
        name="Ru2Cl6_dimer",
        structure=pw["structure"],
        wannier=w_tb,
        interactions_meV={"U_meV": 8000.0, "J_hund_meV": 800.0, "soc_meV": 20.0},
        efg_sites=gip["efg_sites"],
    )
    mat.derive_exchange_from_wannier([(0, 1, (0, 0, 0), "z")], shell="t2g5")
    aud = audit_abinitio_consistency(mat, supercell=(1, 1, 1), bc=("open", "open", "open"), seed=seed)
    dec_z = mat.decompose_exchange((0, 1, (0, 0, 0)), convention="kitaev", bond_axis="z")["kitaev_projection"]
    rlk = rau_lee_kee_perturbative_jkgamma(t1=5.0, t2=15.0, t3=-4.0, U=8000.0, J_hund=800.0)
    rlk_err = worst(abs(dec_z["J_meV"] - rlk["J_meV"]), abs(dec_z["K_meV"] - rlk["K_meV"]), abs(dec_z["Gamma_meV"] - rlk["Gamma_meV"]))
    rlk_scale = worst(abs(rlk["J_meV"]), abs(rlk["K_meV"]), abs(rlk["Gamma_meV"]))
    cov = aud["checks"]
    cov_err = worst(
        aud["checks"]["local_so3_frame_covariance"]["ground_energy_infield_diff_meV"],
        aud["checks"]["local_so3_frame_covariance"]["kubo_chi_tensor_max_diff_emu_per_mol"],
        aud["checks"]["wannier_orbital_gauge_invariance"]["max_band_dispersion_diff_meV"],
        aud["checks"]["efg_pas_hamiltonian_equivalence"]["max_pas_vs_cartesian_spectrum_diff_MHz"],
    )
    disc = worst(cov_err, rlk_err)
    tol = 1.0e-3
    return CrossCheckItem(
        suite="abinitio_wannier_gipaw_covariance",
        title="Wannier90 -> 2-Site Lowdin 3x3 J_ij vs RLK, Local SO(3)^N Frame Covariance & GIPAW EFG PAS Identity",
        methods_compared=("Wannier_Lowdin_vs_RLK", "Global_vs_Local_SO3_Frames", "EFG_Cartesian_vs_PAS_NMR"),
        metric_name="max(|ΔJ_RLK|, |ΔE_SO3|, |Δχ_SO3|, |ΔH_Q|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(aud["all_passed"] and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("wannier_lowdin_j_vs_rau_lee_kee", rlk_err, tol, "analytic", rlk_scale,
                        subject=("abinitio", "downfolding"), reference="Rau-Lee-Kee closed form"),
            CheckRecord("local_so3_frame_covariance_e0",
                        float(cov["local_so3_frame_covariance"]["ground_energy_infield_diff_meV"]), tol,
                        "self_consistency", subject=("abinitio",), note="same solver on a site-rotated model"),
            CheckRecord("local_so3_frame_covariance_chi",
                        float(cov["local_so3_frame_covariance"]["kubo_chi_tensor_max_diff_emu_per_mol"]), tol,
                        "self_consistency", subject=("abinitio",), note="same solver on a site-rotated model"),
            CheckRecord("wannier_orbital_gauge_invariance",
                        float(cov["wannier_orbital_gauge_invariance"]["max_band_dispersion_diff_meV"]), tol,
                        "self_consistency", subject=("abinitio",)),
            CheckRecord("efg_cartesian_vs_pas_hamiltonian",
                        float(cov["efg_pas_hamiltonian_equivalence"]["max_pas_vs_cartesian_spectrum_diff_MHz"]), tol,
                        "independent_implementation", subject=("abinitio",), against=("abinitio",),
                        reference="principal-axis H_Q(nu_Q, eta) (separate code path)"),
        ),
    )


def _suite_automatic_symmetry_reduction(seed: int) -> CrossCheckItem:
    from .lattice_graph import CrystalSpinGraph
    from .symmetry import verify_symmetry_reduction_against_unreduced

    t0 = time.perf_counter()
    # 1) Periodic SU(2) + Translation + Reflection Heisenberg ring (Wigner-Eckart S(q, w; T) & Moriya 1/T1)
    sp_su2 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.4)
    v_su2 = verify_symmetry_reduction_against_unreduced(
        sp_su2,
        temperatures_K=(5.0, 25.0),
        t_max_meV_inv=4.0,
        dt_meV_inv=0.2,
        eta_broadening_meV=0.35,
        nmr_isotope="63Cu",
        hyperfine_T_per_muB=1.5,
    )

    # 2) Arbitrary tilted continuous U(1)_n axis with off-diagonal DM + anisotropic g-tensor + longitudinal field
    u_axis = np.array([1.0, -2.0, 1.5], dtype=np.float64)
    u_axis /= float(np.linalg.norm(u_axis))
    e1 = np.cross(u_axis, np.array([1.0, 0.0, 0.0]))
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(u_axis, e1)
    j_tilt = (
        1.1 * (np.outer(e1, e1) + np.outer(e2, e2))
        + 1.8 * np.outer(u_axis, u_axis)
        + 0.35 * (np.outer(e1, e2) - np.outer(e2, e1))
    )
    g_aniso = np.array([[2.2, 0.15, 0.0], [0.15, 1.9, -0.1], [0.0, -0.1, 2.5]], dtype=np.float64)
    b_aligned = np.linalg.solve(g_aniso.T, 1.25 * u_axis)
    g_tilt = CrystalSpinGraph.from_unit_cell(
        bravais_vectors=[[1.0, 0.0, 0.0]],
        sublattice_positions=[[0.0, 0.0, 0.0]],
        unit_cell_bonds=[(0, 0, (1,), j_tilt)],
        shape=(5,),
        bc="periodic",
        g_tensor=g_aniso,
        B_field=b_aligned.tolist(),
        label="tilted_u1_ring5",
    )
    v_tilt = verify_symmetry_reduction_against_unreduced(
        g_tilt.to_spec(),
        temperatures_K=(6.0, 20.0),
        t_max_meV_inv=4.0,
        dt_meV_inv=0.2,
        eta_broadening_meV=0.35,
        nmr_isotope="63Cu",
        hyperfine_T_per_muB=1.35,
    )

    # 3) Coupled Spin-Space Group on 2x2 J-K-Gamma honeycomb torus under [111] field (C_{3v} spin-orbit irreps)
    sp_jkg = SpinModelSpec(
        family="jkgamma_j3",
        l1=2,
        l2=2,
        boundary="torus",
        J=-0.5,
        K=-5.0,
        Gamma=2.5,
        B_cryst=(0.0, 0.0, 2.0),
    )
    v_jkg = verify_symmetry_reduction_against_unreduced(
        sp_jkg,
        temperatures_K=(10.0, 40.0),
        t_max_meV_inv=4.0,
        dt_meV_inv=0.2,
        eta_broadening_meV=0.45,
    )

    disc = worst(
        float(v_su2["spectral_residual_meV"]),
        float(v_su2["dynamics_comparison"]["sqw_tensor_max_abs_diff"]),
        float(v_su2["dynamics_comparison"]["nmr_inv_t1_max_rel_diff_same_broadening"]),
        float(v_tilt["spectral_residual_meV"]),
        float(v_tilt["kubo_chi_tensor_residual_emu_mol"]),
        float(v_tilt["dynamics_comparison"]["sqw_tensor_max_abs_diff"]),
        float(v_tilt["dynamics_comparison"]["nmr_inv_t1_max_rel_diff_same_broadening"]),
        float(v_jkg["spectral_residual_meV"]),
        float(v_jkg["dynamics_comparison"]["sqw_tensor_max_abs_diff"]),
    )
    tol = 1.0e-11

    def _sym_check(name: str, v: Dict[str, Any], with_chi: bool, with_t1: bool) -> CheckRecord:
        parts = [float(v["spectral_residual_meV"]), float(v["dynamics_comparison"]["sqw_tensor_max_abs_diff"])]
        if with_chi:
            parts.append(float(v["kubo_chi_tensor_residual_emu_mol"]))
        if with_t1:
            parts.append(float(v["dynamics_comparison"]["nmr_inv_t1_max_rel_diff_same_broadening"]))
        return CheckRecord(name, worst(*parts), tol, "independent_implementation", subject=("symmetry",),
                           against=("ftlm", "thermo_dynamics"), reference="unreduced full-2^N spectrum, Gibbs and Lehmann", exact_reference="ED",
                           note="spectrum, S_ab(q, w; T)" + (", chi_ab" if with_chi else "") + (", 1/T1" if with_t1 else ""))

    sym_checks = (
        _sym_check("su2_wigner_eckart_irreps_vs_unreduced", v_su2, False, True),
        _sym_check("tilted_u1_irreps_vs_unreduced", v_tilt, True, True),
        _sym_check("coupled_c3v_spin_space_irreps_vs_unreduced", v_jkg, False, False),
    )
    all_ok = bool(
        v_su2["all_exact_within_rounding"]
        and v_tilt["all_exact_within_rounding"]
        and v_jkg["all_exact_within_rounding"]
        and disc <= tol
    )
    return CrossCheckItem(
        suite="automatic_symmetry_reduction",
        title="SU(2) Wigner-Eckart, Tilted-Axis U(1)_n & Coupled Spin-Space Irreps vs Unreduced Full-Space ED",
        methods_compared=("SU2_Wigner_Eckart_Irreps", "Tilted_U1_n_Irreps", "SpinSpace_C3v_JKGamma_vs_Full_ED"),
        metric_name="max(|ΔE_spec|, |Δχ_3x3|, |ΔS_3x3(q,ω)|, |Δ(1/T1)|/|1/T1|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=all_ok,
        elapsed_s=time.perf_counter() - t0,
        checks=sym_checks,
    )


def _suite_fluctuation_pairing_rpa(seed: int) -> CrossCheckItem:
    from .fluctuation_pairing import (
        audit_pairing_vertex,
        bare_susceptibility,
        hubbard_kernel,
        layered_stack_wannier,
        normal_state,
        real_space_rpa,
        rpa_susceptibility,
        run_fluctuation_pairing,
    )

    t0 = time.perf_counter()
    n, u, kt, t_perp = 4, 1.1, 0.3, 0.7
    wtb = layered_stack_wannier(t=1.0, t_prime=-0.2, n_layers=2, t_perp=t_perp)
    ns = normal_state(wtb, nk=n, kT=kt, density=1.7)
    bare = bare_susceptibility(ns)
    kern = hubbard_kernel(ns.orbital_site_indices, u)
    rpa = rpa_susceptibility(bare, kern)
    # (a) k-space RPA vs real-space RPA on the same 4 x 4 x 2 torus
    idx = lambda x, y, ell: ((x % n) * n + (y % n)) * 2 + ell
    h1 = np.zeros((2 * n * n, 2 * n * n), dtype=np.float64)
    for x in range(n):
        for y in range(n):
            h1[idx(x, y, 0), idx(x, y, 1)] = h1[idx(x, y, 1), idx(x, y, 0)] = -t_perp
            for ell in range(2):
                for dx, dy, amp in ((1, 0, -1.0), (0, 1, -1.0), (1, 1, 0.2), (1, -1, 0.2)):
                    h1[idx(x, y, ell), idx(x + dx, y + dy, ell)] += amp
                    h1[idx(x + dx, y + dy, ell), idx(x, y, ell)] += amp
    rs = real_space_rpa(h1, u * np.eye(2 * n * n), u * np.eye(2 * n * n), kT=kt, mu=ns.mu)
    err_rs = 0.0
    for name, grid in (("chi_spin", rpa.chi_spin), ("chi_charge", rpa.chi_charge)):
        for i in range(n):
            for j in range(n):
                ft = np.zeros((2, 2), dtype=np.complex128)
                for x in range(n):
                    for y in range(n):
                        ph = np.exp(2.0j * math.pi * (i * x + j * y) / n)
                        for a in range(2):
                            for b in range(2):
                                ft[a, b] += rs[name][idx(0, 0, a), idx(x, y, b)] * ph
                err_rs = worst(err_rs, float(np.max(np.abs(ft - grid[i, j]))))
    # (b) multi-orbital code vs scalar single-band formula chi0 / (1 -/+ U chi0)
    ns1 = normal_state(layered_stack_wannier(t=1.0, t_prime=-0.2, n_layers=1), nk=12, kT=0.1, density=0.9)
    b1 = bare_susceptibility(ns1)
    r1 = rpa_susceptibility(b1, hubbard_kernel(ns1.orbital_site_indices, u))
    x0 = np.real(b1.x0[:, :, 0, 0])
    err_scalar = worst(
        float(np.max(np.abs(r1.chi_spin[:, :, 0, 0] - x0 / (1.0 - u * x0)))),
        float(np.max(np.abs(r1.chi_charge[:, :, 0, 0] - x0 / (1.0 + u * x0)))),
    )
    # (c) gap equation: residual, vertex audit and the d-wave benchmark of the square lattice
    res = run_fluctuation_pairing(
        layered_stack_wannier(t=1.0, t_prime=-0.2, n_layers=1),
        kT=0.08, density=0.88, hubbard_u=1.0, alpha_stoner_target=0.95, nk=24, nk_fs=12, energy_unit="t",
    )
    aud = audit_pairing_vertex(res.fermi_surface, res.vertex, res.solution)
    d_wave = bool(res.leading is not None and res.leading["irrep"] == "B1g")
    disc = worst(err_rs, err_scalar, float(aud["checks"]["max_eigen_residual"]), float(aud["checks"]["hermiticity_rel"]))
    tol = 1.0e-9
    rpa_checks = (
        CheckRecord("k_space_rpa_vs_real_space_rpa", err_rs, tol, "independent_implementation",
                    float(np.max(np.abs(rpa.chi_spin))), subject=("fluctuation_pairing",), against=("fluctuation_pairing",),
                    reference="real-space cluster RPA on the same torus (separate code path)"),
        CheckRecord("multi_orbital_rpa_vs_scalar_formula", err_scalar, tol, "analytic",
                    float(np.max(np.abs(r1.chi_spin[:, :, 0, 0]))), subject=("fluctuation_pairing",),
                    reference="single-band chi0 / (1 -/+ U chi0)"),
        CheckRecord("gap_equation_eigen_residual", float(aud["checks"]["max_eigen_residual"]), tol, "self_consistency",
                    subject=("fluctuation_pairing",)),
        CheckRecord("pairing_vertex_hermiticity", float(aud["checks"]["hermiticity_rel"]), tol, "self_consistency",
                    subject=("fluctuation_pairing",)),
        CheckRecord("square_lattice_leading_irrep_is_b1g", 0.0 if d_wave else 1.0, 0.5, "literature",
                    subject=("fluctuation_pairing",), reference="Scalapino, Rev. Mod. Phys. 84, 1383 (2012)",
                    note="qualitative: 0 if the leading irrep is B1g (d_x2-y2), 1 otherwise"),
    )
    return CrossCheckItem(
        suite="fluctuation_pairing_rpa",
        title="Multi-orbital RPA: k-Space vs Real-Space Torus, Scalar Hubbard Formula & FS Gap-Equation d-Wave Benchmark",
        methods_compared=("k_space_RPA", "real_space_cluster_RPA", "scalar_Hubbard_RPA_formula", "FS_linearized_gap_equation"),
        metric_name="max(|Δχ_k-vs-real|, |Δχ_scalar|, eigen residual, vertex anti-Hermiticity)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(within(disc, tol) and aud["passed"] and d_wave and res.certificate.passed),
        elapsed_s=time.perf_counter() - t0,
        checks=rpa_checks,
        details={"leading_irrep": None if res.leading is None else res.leading["irrep"], "alpha_spin": res.rpa.alpha_spin},
    )


def _suite_tpq_and_zero_t_mps_dynamics(seed: int) -> CrossCheckItem:
    from .mps_dynamics import compare_zero_t_dynamics_solvers
    from .thermo_dynamics import exact_lehmann_dynamical_spin_correlations
    from .tpq import run_tpq_dynamical_correlations

    t0 = time.perf_counter()
    sp_ring = SpinModelSpec(
        family="heisenberg_xyz_chain",
        n_sites=6,
        boundary="periodic",
        Jx=1.2,
        Jy=0.85,
        Jz=1.45,
        Dm=(0.0, 0.0, 0.25),
        B_cubic=(0.18, 0.0, 0.30),
    )
    # 1) cTPQ + mTPQ + forward-mode tangent Kubo chi_ab(T) vs exact_full + cTPQ real-time KMS
    ex_th = run_ftlm_thermodynamics(sp_ring, (4.0, 15.0, 45.0), method="exact_full")
    tpq_th = run_tpq_thermodynamics(
        sp_ring,
        (4.0, 15.0, 45.0),
        ensemble="both",
        compute_susceptibility=True,
        n_samples=60,
        n_deflate=3,
        mtpq_max_steps=140,
        seed=seed,
    )
    tpq_u_err = float(np.max(np.abs(tpq_th.internal_energy_per_site_meV - ex_th.internal_energy_per_site_meV)))
    tpq_chi_rel = float(
        np.max(
            np.abs(tpq_th.chi_iso_emu_per_mol - ex_th.chi_iso_emu_per_mol)
            / np.maximum(np.abs(ex_th.chi_iso_emu_per_mol), 1.0e-6)
        )
    )
    ens_ok = bool(tpq_th.ensemble_equivalence_audit["ctpq_vs_mtpq_legendre_consistent"])
    tpq_u_z = worst(
        np.abs(tpq_th.internal_energy_per_site_meV - ex_th.internal_energy_per_site_meV)
        / np.maximum(np.asarray(tpq_th.internal_energy_err_meV, dtype=np.float64), 1.0e-300)
    )

    # cTPQ real-time S(q, w; T) vs exact Lehmann on the SAME time window and broadening, judged in units of
    # the TPQ standard error from independent batches (the TPQ KMS residual is a sampling error, ~0.1-0.3
    # at this size, so "KMS < 1e-11" was never true; the exact spectrum is the reference instead).
    n_batches, n_per_batch = 12, 16
    tpq_batches = []
    dyn_tpq = None
    for k_b in range(n_batches):
        dyn_tpq = run_tpq_dynamical_correlations(
            sp_ring,
            temperatures_K=(12.0,),
            t_max_meV_inv=4.0,
            dt_meV_inv=0.10,
            n_samples=n_per_batch,
            seed=int(seed) * 1009 + k_b,
        )
        tpq_batches.append(np.asarray(dyn_tpq.sqw_total))
    assert dyn_tpq is not None
    ex_dyn = exact_lehmann_dynamical_spin_correlations(
        sp_ring,
        (12.0,),
        omegas_meV=dyn_tpq.omegas_meV,
        q_vectors=dyn_tpq.q_vectors,
        t_max_meV_inv=4.0,
        dt_meV_inv=0.10,
        eta_broadening_meV=dyn_tpq.eta_broadening_meV,
        source_sites=dyn_tpq.source_sites,
        components=dyn_tpq.components,
    )
    tpq_z = batch_zscore(tpq_batches, np.asarray(ex_dyn.sqw_total))
    # z <= 3.5: an unbiased estimator gives z ~ 1 (0.71 / 0.79 / 1.01 for seeds 42 / 7 / 2026 with 12 x 16 samples,
    # relative standard error 0.025-0.026, so the check resolves a 9 % error in the spectrum). Negative control: the
    # exact spectra at 13.2 / 15 / 18 K instead of 12 K give z = 1.8-2.4 / 4.4-4.9 / 7.7-8.1, so a 25 % temperature
    # error fails (a 10 % one is not resolved). With 8 x 8 samples a 25 % error passed.
    tpq_z_tol = 3.5

    # 2) Zero-T 3-way dynamical structure factor: Exact Lanczos ED vs CAMPS Chebyshev-MPS vs 2-site TDVP
    cmp_z0 = compare_zero_t_dynamics_solvers(
        sp_ring,
        q_vectors=np.array([[0.0], [math.pi]]),
        omegas_meV=np.linspace(-0.5, 5.5, 151, dtype=np.float64),
        methods=("exact_lanczos_ed", "chebyshev_mps", "tdvp2"),
        chi_gs=18,
        chi_dyn=22,
        n_cheb=72,
        t_max_meV_inv=6.0,
        dt_meV_inv=0.08,
        eta_broadening_meV=0.28,
        seed=seed,
    )
    z0_m0_err = float(cmp_z0["max_static_sq_diff"])

    tol = 2.5e-2
    # Thermodynamics: jackknife standard errors over the 60 random vectors (Student t, 59 degrees of freedom,
    # so the 10-bin bound is conservative here).
    u_check = _z_check("tpq_u_vs_exact_gibbs", tpq_th.internal_energy_per_site_meV, tpq_th.internal_energy_err_meV,
                       ex_th.internal_energy_per_site_meV, subject=("tpq",), against=("ftlm",),
                       reference_label="full-2^N Lehmann Gibbs", exact_reference="ED")
    chi_check = _z_check("tpq_chi_vs_exact_gibbs", tpq_th.chi_iso_emu_per_mol, tpq_th.chi_iso_err_emu_per_mol,
                         ex_th.chi_iso_emu_per_mol, subject=("tpq",), against=("ftlm",),
                         reference_label="full-2^N Lehmann Gibbs", exact_reference="ED")
    disc = worst(u_check.measured, chi_check.measured, tpq_z["z"])
    return CrossCheckItem(
        suite="tpq_and_zero_t_mps_dynamics",
        title="cTPQ/mTPQ Tangent Kubo & Real-Time S(q,w) vs Exact Gibbs/Lehmann, plus T=0 Lanczos ED vs CAMPS Chebyshev-MPS vs TDVP2",
        methods_compared=("cTPQ_mTPQ_TangentKubo", "Exact_Full_Gibbs", "Exact_Lehmann_Dynamics", "CAMPS_Chebyshev_MPS", "TwoSite_TDVP"),
        metric_name="max z of u, χ and S(q,w) vs exact (TPQ standard errors); |ΔM0_T0| separately",
        measured_discrepancy=disc,
        tolerance=Z_TOL_JACKKNIFE10,
        passed=bool(ens_ok and within(tpq_z["z"], tpq_z_tol) and cmp_z0["all_consistent"] and within(z0_m0_err, tol)
                    and u_check.passed and chi_check.passed),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            u_check,
            chi_check,
            CheckRecord("tpq_realtime_sqw_vs_exact_lehmann_z", float(tpq_z["z"]), tpq_z_tol, "independent_implementation",
                        1.0, error_bar=float(tpq_z["rel_l2_sem"]),
                        note=f"z-score from {n_batches} independent batches; 50% temperature error gives z >= 3.7",
                        subject=("tpq",), against=("thermo_dynamics",), reference="exact Lehmann S(q, w; T)", exact_reference="ED"),
            CheckRecord("zero_t_static_sq_ed_vs_mps", z0_m0_err, tol, "independent_implementation",
                        subject=("mps_dynamics", "camps"), against=("mps_dynamics",),
                        reference="T = 0 Lanczos ED (separate code path)", exact_reference="ED"),
        ),
        details={
            "tpq_u_err_meV": tpq_u_err,
            "tpq_u_z": tpq_u_z,
            "tpq_chi_rel": tpq_chi_rel,
            "tpq_dynamics_rel_l2_err": tpq_z["rel_l2_err"],
            "tpq_dynamics_rel_l2_sem": tpq_z["rel_l2_sem"],
            "tpq_dynamics_z": tpq_z["z"],
            "tpq_dynamics_z_tol": tpq_z_tol,
            "tpq_kms_residual": float(dyn_tpq.detailed_balance_max_rel_error),
            "exact_kms_residual_same_window": float(ex_dyn.detailed_balance_max_rel_error),
            "z0_m0_err": z0_m0_err,
        },
    )


def _suite_analytic_continuation_spectroscopy(seed: int) -> CrossCheckItem:
    from .abinitio import WannierTightBinding
    from .analytic_continuation import benchmark_analytic_continuation_on_impurity
    from .fluctuation_flex import run_flex
    from .fluctuation_pairing import hubbard_kernel

    _ = seed
    t0 = time.perf_counter()
    # 1) 4-way Matsubara analytic continuation vs Exact Multi-Sector Lehmann on Anderson impurity
    imp_bench = benchmark_analytic_continuation_on_impurity(
        temperature_K=15.0,
        U_f_meV=3.2,
        eps_f_meV=-1.6,
        n_bath=3,
        n_matsubara=48,
        eta_broadening_meV=0.25,
        w_max_meV=6.0,
        num_omega=201,
    )
    # |int A_exact - 1| only measures how much of the EXACT spectrum falls outside the frequency window, so it
    # is reported but not part of the verdict. The continuation is judged by its L1 error relative to the L1
    # distance to exact spectra of slightly wrong models (U +- 20%, eps_f + 0.3 meV): ratio < 1 means the
    # method resolves such a change, and that is the tolerance for both Nevanlinna and Pade. Measured:
    # Nevanlinna 0.29 (python) / 0.20 (C++), Pade 0.87, MaxEnt 1.6 (noise-free MaxEnt does NOT resolve it;
    # its cosine similarity 0.92 is kept only as a qualitative check, flagged weak).
    # The Nevanlinna value is set by the rounding of the float64 Matsubara input: the Pick matrix is
    # numerically singular from 8 nodes on (min/max eigenvalue ~1e-16), and relative input noise of 1e-16
    # moves the ratio over 0.18-0.78 (40 draws; 25% of them above the former tolerance 0.5, which had been
    # set on one rounding and failed on Linux C++ CI). Pade stays at 0.84-0.87. The stability of the verdict
    # under 1e-16 input noise is tested in tests/test_cross_check_strength.py.
    exact_window_loss = abs(float(imp_bench["exact_zero_moment"]) - 1.0)
    min_cos = float(np.min(np.array(list(imp_bench["cosine_similarity_vs_exact_lehmann"].values()), dtype=np.float64)))
    res_ratio = dict(imp_bench["l1_error_over_min_control"])

    # 2) Real-frequency FLEX ARPES A(k, w) & Wannier Kubo optical conductivity C_4 isotropy / Drude roll-off
    r_vecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    h_r = np.zeros((5, 1, 1), dtype=np.complex128)
    h_r[1:, 0, 0] = -180.0
    wtb = WannierTightBinding(
        num_wann=1,
        r_vectors=r_vecs,
        ndegen=np.ones(5, dtype=np.int64),
        h_r_meV=h_r,
        orbital_site_indices=[0],
        orbital_labels=["d_x2-y2"],
        fermi_energy_meV=0.0,
    )
    flx = run_flex(wtb, hubbard_kernel([0], 380.0), kT=15.0, density=0.85, nk=6, n_freq=32, max_iter=20, tol=1.0e-4)
    arpes = flx.real_frequency_arpes(
        omegas_meV=np.linspace(-900.0, 900.0, 141, dtype=np.float64),
        method="pade",
        eta_broadening_meV=30.0,
        compute_optical_conductivity=True,
        optical_omegas_meV=np.linspace(0.0, 400.0, 17, dtype=np.float64),
        wtb=wtb,
        lattice_vectors_A=np.diag([3.85, 3.85, 12.5]),
    )
    opt_mat = np.asarray(arpes.optical_conductivity, dtype=np.float64)
    dc_vec = np.asarray(arpes.dc_conductivity, dtype=np.float64)
    c4_opt_rel = float(np.max(np.abs(opt_mat[0] - opt_mat[1]))) / worst(1.0, float(dc_vec[0]))
    drude_ok = bool(dc_vec[0] > 50.0 and opt_mat[0, 0] > 2.0 * opt_mat[0, -1] and arpes.audit["strictly_nonnegative"])

    disc = worst(
        float(res_ratio["nevanlinna"]) / 1.0,
        float(res_ratio["pade"]) / 1.0,
        c4_opt_rel / 1.0e-9,
        (1.0 - min_cos) / (1.0 - 0.90),
    )
    tol = 1.0
    return CrossCheckItem(
        suite="analytic_continuation_spectroscopy",
        title="Nevanlinna/Pick vs Bryan-MaxEnt vs Pade vs Exact Lehmann SIAM & Real-Frequency FLEX ARPES / Optical Drude",
        methods_compared=("Nevanlinna_Pick_80Digit", "Bryan_SVD_MaxEnt", "Thiele_Pade_80Digit", "Exact_Lehmann_SIAM_and_FLEX"),
        metric_name="max(L1_Nev/ctrl / 1, L1_Pade/ctrl / 1, rel|σ_xx-σ_yy| / 1e-9, (1-cos_min) / 0.1)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(imp_bench["pick_is_causal"] and imp_bench["all_causal"] and drude_ok and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("nevanlinna_l1_over_wrong_model_l1", float(res_ratio["nevanlinna"]), 1.0, "independent_implementation",
                        1.0, note="< 1 resolves U +- 20% / eps_f + 0.3 meV; 0.18-0.78 under 1e-16 input rounding",
                        subject=("analytic_continuation",),
                        against=("dmft",), reference="exact multi-sector Lehmann A_f(w)", exact_reference="ED"),
            CheckRecord("pade_l1_over_wrong_model_l1", float(res_ratio["pade"]), 1.0, "independent_implementation", 1.0,
                        subject=("analytic_continuation",), against=("dmft",), reference="exact multi-sector Lehmann A_f(w)", exact_reference="ED"),
            CheckRecord("maxent_one_minus_cosine_vs_exact", 1.0 - float(imp_bench["cosine_similarity_vs_exact_lehmann"]["maxent"]),
                        0.10, "independent_implementation", 1.0,
                        weakness="qualitative only: noise-free MaxEnt L1 error exceeds that of a 20% error in U",
                        subject=("analytic_continuation",), against=("dmft",), reference="exact multi-sector Lehmann A_f(w)", exact_reference="ED"),
            CheckRecord("flex_optical_c4", c4_opt_rel, 1.0e-9, "analytic", 1.0, subject=("fluctuation_flex", "analytic_continuation"),
                        reference="C4 symmetry: sigma_xx = sigma_yy"),
        ),
        details={
            "l1_error_over_min_control": res_ratio,
            "l1_rel_errors": dict(imp_bench["l1_rel_errors_vs_exact_lehmann"]),
            "control_l1_rel_distances": dict(imp_bench["control_l1_rel_distances"]),
            "maxent_resolution_limited": not bool(imp_bench["resolves_model_change"]["maxent"]),
            "min_cosine_vs_exact": min_cos,
            "exact_window_loss": exact_window_loss,
            "optical_c4_rel": c4_opt_rel,
        },
    )


def _suite_rixs_and_magnetic_raman(seed: int) -> CrossCheckItem:
    from .rixs_raman import (
        compare_rixs_kramers_heisenberg_and_ucl,
        compute_magnetic_raman,
        compute_rixs_spectrum,
    )

    _ = seed
    t0 = time.perf_counter()
    w_ram = np.linspace(0.0, 14.0, 201, dtype=np.float64)
    # 1) 2D Kitaev honeycomb Loudon-Fleury Raman: co-tree parity-projected Majorana BdG vs Full-2^8 Spin ED & Knolle isotropy
    sp_kit_aniso = SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", Kx=-2.8, Ky=-3.2, Kz=-6.4)
    r_maj = compute_magnetic_raman(sp_kit_aniso, omegas_meV=w_ram, polarization="Eg_1", method="free_majorana", eta_broadening_meV=0.24)
    r_ed = compute_magnetic_raman(sp_kit_aniso, omegas_meV=w_ram, polarization="Eg_1", method="exact_lanczos_ed", eta_broadening_meV=0.24)
    maj_ed_diff = float(np.max(np.abs(r_maj.intensity_per_site - r_ed.intensity_per_site)))

    sp_kit_iso = SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", K=-4.0)
    r_xx = compute_magnetic_raman(sp_kit_iso, omegas_meV=w_ram, polarization="xx", method="free_majorana", eta_broadening_meV=0.25)
    r_xy = compute_magnetic_raman(sp_kit_iso, omegas_meV=w_ram, polarization="xy", method="free_majorana", eta_broadening_meV=0.25)
    r_a1g = compute_magnetic_raman(sp_kit_iso, omegas_meV=w_ram, polarization="A1g", method="exact_lanczos_ed", eta_broadening_meV=0.25)
    knolle_iso_diff = worst(float(np.max(np.abs(r_xx.intensity_per_site - r_xy.intensity_per_site))), float(r_a1g.inelastic_total_weight))

    # 2) Kramers-Heisenberg core-hole resolvent RIXS -> UCL asymptotic convergence & SU(2) q=0 bimagnon selection rule
    sp_ring = SpinModelSpec(
        family="heisenberg_xyz_chain",
        n_sites=6,
        boundary="periodic",
        Jx=1.2,
        Jy=0.8,
        Jz=1.5,
        Dm=(0.0, 0.0, 0.25),
        B_cubic=(0.15, 0.0, 0.35),
    )
    cmp_rixs = compare_rixs_kramers_heisenberg_and_ucl(
        sp_ring,
        q_vectors=np.array([[0.0], [math.pi]]),
        omega_loss_meV=np.linspace(0.0, 6.0, 121, dtype=np.float64),
        gamma_core_meV=60.0,
        core_hole_potential_meV=1.2,
        eta_broadening_meV=0.22,
    )
    kh_ucl_diff = worst(float(cmp_rixs["spin_conserving_rel_l2_diff"]), float(cmp_rixs["spin_flip_rel_l2_diff"]))

    sp_heis = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.0)
    ucl_q0 = compute_rixs_spectrum(
        sp_heis,
        q_vectors=np.array([[0.0], [math.pi]]),
        omega_loss_meV=np.linspace(0.0, 5.0, 101, dtype=np.float64),
        eps_in=(1.0, 0.0, 0.0),
        eps_out=(1.0, 0.0, 0.0),
        method="ucl_ed",
        core_hole_potential_meV=1.5,
    )
    q0_sc_leak = float(np.max(np.abs(ucl_q0.rixs_spin_conserving[0])))

    disc = worst(maj_ed_diff, knolle_iso_diff, kh_ucl_diff, q0_sc_leak)
    tol = 1.8e-2
    rixs_checks = (
        CheckRecord("raman_free_majorana_vs_spin_ed", maj_ed_diff, 1.0e-11, "independent_implementation",
                    float(np.max(np.abs(r_ed.intensity_per_site))), subject=("rixs_raman", "kitaev"), against=("rixs_raman",),
                    reference="full-2^P spin ED Loudon-Fleury Raman", exact_reference="ED"),
        CheckRecord("raman_isotropic_kitaev_xx_eq_xy_a1g_zero", knolle_iso_diff, 1.0e-11, "analytic",
                    float(np.max(np.abs(r_xx.intensity_per_site))), subject=("rixs_raman",),
                    reference="isotropic Kitaev: I_xx = I_xy, no A1g weight (Knolle et al., PRL 113, 187201 (2014))"),
        CheckRecord("kramers_heisenberg_vs_ucl_rixs", kh_ucl_diff, tol, "independent_implementation", 1.0,
                    subject=("rixs_raman",), against=("rixs_raman",), reference="ultra-short core-hole lifetime limit",
                    note="relative L2; UCL is the Gamma_core -> infinity limit, so agreement is approximate"),
        CheckRecord("su2_q0_spin_conserving_rixs_vanishes", q0_sc_leak, 1.0e-11, "analytic",
                    float(np.max(np.abs(ucl_q0.rixs_spin_conserving))), subject=("rixs_raman",),
                    reference="SU(2): spin-conserving RIXS vanishes at q = 0"),
    )
    return CrossCheckItem(
        suite="rixs_and_magnetic_raman",
        title="2D Kitaev Majorana BdG vs Spin ED Loudon-Fleury Raman, Knolle Isotropy & Kramers-Heisenberg vs UCL RIXS",
        methods_compared=("Kitaev_Majorana_BdG_Raman", "Full_2^P_Spin_ED_Raman", "Kramers_Heisenberg_BiCGSTAB", "UCL_RIXS"),
        metric_name="max(|ΔI_Raman|, |I_xx-I_xy|, rel_L2(KH-UCL), |SC(q=0)|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(
            within(maj_ed_diff, 1.0e-11)
            and within(knolle_iso_diff, 1.0e-11)
            and within(q0_sc_leak, 1.0e-11)
            and cmp_rixs["all_consistent"]
            and within(disc, tol)
        ),
        elapsed_s=time.perf_counter() - t0,
        checks=rixs_checks,
        details={"raman_maj_vs_ed": maj_ed_diff, "knolle_isotropy_err": knolle_iso_diff, "kh_vs_ucl_rel_l2": kh_ucl_diff},
    )


def _suite_broken_symmetry_sdw_rpa(seed: int) -> CrossCheckItem:
    from .abinitio import WannierTightBinding
    from .broken_symmetry_rpa import (
        audit_sdw_goldstone_mode,
        compute_sdw_generalized_rpa,
        run_sdw_hartree_fock,
    )
    from .fluctuation_pairing import kanamori_kernel

    _ = seed
    t0 = time.perf_counter()
    on = np.array([[0.15, 0.12], [0.12, -0.20]], dtype=np.complex128)
    hx = np.array([[-1.0, 0.08], [0.08, -0.65]], dtype=np.complex128)
    hy = np.array([[-0.95, -0.08], [-0.08, -0.60]], dtype=np.complex128)
    r_keys = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    wtb2 = WannierTightBinding(
        num_wann=2,
        r_vectors=r_keys,
        ndegen=np.ones(5, dtype=np.int64),
        h_r_meV=np.array([on, hx, hx.T, hy, hy.T], dtype=np.complex128),
        orbital_site_indices=[0, 0],
        orbital_labels=["a", "b"],
    )

    # 1) 2-orbital hybridized Kanamori metallic SDW: exact Ward-Takahashi Goldstone theorem
    kern_sdw = kanamori_kernel([0, 0], 2.6, 0.35)
    hf = run_sdw_hartree_fock(
        wtb2,
        kern_sdw,
        supercell=(2, 2, 1),
        pattern="neel",
        kT=0.05,
        density=1.82,
        nk_super=6,
        tol=1.0e-12,
    )
    ga = audit_sdw_goldstone_mode(hf)
    wt_err = worst(float(ga["ward_takahashi_rel_residual"]), float(ga["goldstone_eigenvalue_error"]))

    # 2) Ku-Berlijn-Lee Bloch ARPES unfolding & sublattice RPA unfolding invariance (1x1 vs 2x2 supercell)
    kern_pm = kanamori_kernel([0, 0], 0.5, 0.08)
    hf_pm1 = run_sdw_hartree_fock(wtb2, kern_pm, supercell=(1, 1, 1), seed_amplitude=0.0, kT=0.10, density=1.82, nk_super=12, tol=1.0e-12)
    hf_pm2 = run_sdw_hartree_fock(wtb2, kern_pm, supercell=(2, 2, 1), seed_amplitude=0.0, kT=0.10, density=1.82, nk_super=6, tol=1.0e-12)
    k_pts = [[0.0, 0.0], [0.25, 0.0], [0.5, 0.25], [0.5, 0.5]]
    w_arpes = np.linspace(-2.0, 2.0, 33, dtype=np.float64)
    a1 = hf_pm1.unfolded_arpes(k_pts, w_arpes)
    a2 = hf_pm2.unfolded_arpes(k_pts, w_arpes)
    arpes_unfold_err = worst(float(np.max(np.abs(a1.arpes_total - a2.arpes_total))), float(a2.weight_sum_rule_max_error))

    q_pts = [[0.0, 0.0], [0.25, 0.0], [0.5, 0.5], [1.0 / 6.0, 1.0 / 3.0]]
    w_rpa = np.linspace(0.05, 1.25, 13, dtype=np.float64)
    r1 = compute_sdw_generalized_rpa(hf_pm1, q_pts, w_rpa, eta_broadening=0.08)
    r2 = compute_sdw_generalized_rpa(hf_pm2, q_pts, w_rpa, eta_broadening=0.08)
    rpa_unfold_err = worst(
        float(np.max(np.abs(r1.chi_transverse_xx_imag - r2.chi_transverse_xx_imag))),
        float(np.max(np.abs(r1.chi_longitudinal_zz_imag - r2.chi_longitudinal_zz_imag))),
        float(np.max(np.abs(r2.chi_transverse_xx_imag - r2.chi_longitudinal_zz_imag))),
    )

    # 3) Finite-difference response inside broken-symmetry SDW vs static coupled 2P x 2P longitudinal RPA
    # Apply antisymmetric perturbation between the two +m sublattice cells (cell 0=(0,0) and cell 3=(1,1)),
    # preserving exact `mu(+eps) == mu(-eps)` symmetry in the doped metallic SDW!
    sup = hf.supercell_model
    pb = sup.kernel_super.pairs
    p_sz = pb.size
    m_sup = int(sup.wtb_super.num_wann)
    v_loc = np.array([[0.7, 0.25], [0.25, -0.4]], dtype=np.complex128)
    h_pert_up = np.zeros((m_sup, m_sup), dtype=np.complex128)
    h_pert_dn = np.zeros((m_sup, m_sup), dtype=np.complex128)
    # Cell 0 is orbitals [0:2], Cell 3 is orbitals [6:8] (both on the +m Neel sublattice)
    h_pert_up[0:2, 0:2] = v_loc
    h_pert_up[6:8, 6:8] = -v_loc
    h_pert_dn[0:2, 0:2] = -0.35 * v_loc
    h_pert_dn[6:8, 6:8] = +0.35 * v_loc

    eps_fd = 1.0e-4
    init_m = hf.orbital_moments_muB.copy()
    hf_plus = run_sdw_hartree_fock(
        wtb2, kern_sdw, supercell=(2, 2, 1), initial_moments=init_m, kT=0.05, density=1.82, nk_super=6, tol=1.0e-12,
        external_zeeman_super=(eps_fd * h_pert_up, eps_fd * h_pert_dn),
    )
    hf_minus = run_sdw_hartree_fock(
        wtb2, kern_sdw, supercell=(2, 2, 1), initial_moments=init_m, kT=0.05, density=1.82, nk_super=6, tol=1.0e-12,
        external_zeeman_super=(-eps_fd * h_pert_up, -eps_fd * h_pert_dn),
    )
    nu_p = hf_plus.n0_pair + hf_plus.mz_pair
    nd_p = hf_plus.n0_pair - hf_plus.mz_pair
    nu_m = hf_minus.n0_pair + hf_minus.mz_pair
    nd_m = hf_minus.n0_pair - hf_minus.mz_pair
    dn_fd = np.concatenate([(nu_p - nu_m) / (2.0 * eps_fd), (nd_p - nd_m) / (2.0 * eps_fd)])

    from .broken_symmetry_rpa import _compute_bare_bubble_py

    _, x0_uu = _compute_bare_bubble_py(hf.xi_up, hf.evecs_up, hf.xi_up, hf.evecs_up, pb, hf.kT, np.zeros(0), 0.05, include_exact_static=True)
    _, x0_dd = _compute_bare_bubble_py(hf.xi_dn, hf.evecs_dn, hf.xi_dn, hf.evecs_dn, pb, hf.kT, np.zeros(0), 0.05, include_exact_static=True)
    assert x0_uu is not None and x0_dd is not None
    u_s = np.real(sup.kernel_super.u_spin)
    u_c = np.real(sup.kernel_super.u_charge)
    v_long = 0.5 * np.block([[u_c - u_s, u_c + u_s], [u_c + u_s, u_c - u_s]])
    x0_2p = np.block([[x0_uu, np.zeros((p_sz, p_sz))], [np.zeros((p_sz, p_sz)), x0_dd]])
    # Pair potential vector `h_Q = H_pert[Q2, Q1]`
    dh_vec = np.concatenate([h_pert_up[pb.second, pb.first], h_pert_dn[pb.second, pb.first]])
    dn_rpa = -np.linalg.solve(np.eye(2 * p_sz, dtype=np.complex128) + x0_2p @ v_long, x0_2p @ dh_vec)
    fd_rpa_err = float(np.max(np.abs(dn_fd - dn_rpa)))

    disc = worst(wt_err, arpes_unfold_err, rpa_unfold_err, fd_rpa_err)
    tol = 1.0e-7
    sdw_checks = (
        CheckRecord("ward_takahashi_goldstone_mode", wt_err, tol, "analytic", 1.0, subject=("broken_symmetry_rpa",),
                    reference="Goldstone theorem of the conserving HF + RPA (relative residual)"),
        CheckRecord("ku_berlijn_lee_unfolding_1x1_vs_2x2_arpes", arpes_unfold_err, tol, "self_consistency",
                    subject=("broken_symmetry_rpa",), note="same solver on a 1x1 and a 2x2 cell"),
        CheckRecord("sublattice_rpa_unfolding_and_paramagnetic_isotropy", rpa_unfold_err, tol, "self_consistency",
                    subject=("broken_symmetry_rpa",), note="1x1 vs 2x2 cell; chi_xx = chi_zz in the paramagnet"),
        CheckRecord("hf_finite_difference_vs_longitudinal_rpa", fd_rpa_err, tol, "independent_implementation",
                    subject=("broken_symmetry_rpa",), against=("broken_symmetry_rpa",),
                    reference="central finite difference of the self-consistent HF"),
    )
    ok = bool(
        hf.converged
        and hf.symmetry_broken
        and hf.is_metallic
        and hf.condensation_energy_per_prim_cell < -1.0e-3
        and ga["passed"]
        and disc <= tol
    )
    return CrossCheckItem(
        suite="broken_symmetry_sdw_rpa",
        title="Broken-Symmetry SDW HF + Generalized RPA: Ward-Takahashi Goldstone, Ku-Berlijn-Lee Unfolding & FD Response",
        methods_compared=("SDW_Ward_Takahashi_Goldstone", "Ku_Berlijn_Lee_1x1_vs_2x2_Unfolding", "SDW_FiniteDiff_vs_2Px2P_RPA"),
        metric_name="max(WT_Goldstone, |ΔA_unfold|, |Δχ_unfold|, |Δ(dn/dh)_RPA|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=ok,
        elapsed_s=time.perf_counter() - t0,
        checks=sdw_checks,
        details={
            "ward_takahashi_err": wt_err,
            "arpes_unfold_err": arpes_unfold_err,
            "rpa_unfold_err": rpa_unfold_err,
            "fd_vs_longitudinal_rpa_err": fd_rpa_err,
        },
    )


def _suite_directed_loop_sse_qmc(seed: int) -> CrossCheckItem:
    from .sse_qmc import (
        audit_sse_sign_problem,
        continue_sse_dynamical_structure_factor,
        run_sse_thermodynamics,
    )

    t0 = time.perf_counter()
    # 1) 2D Honeycomb Heisenberg + in-plane field H || a (YbCl3-type auto-rotated U(1)_a axis, P = 8 torus):
    #    Directed-Loop SSE QMC vs Exact 2^8 Full Gibbs across u(T) & longitudinal chi_a(T)
    sp_hc = SpinModelSpec(
        family="kitaev_heisenberg",
        l1=2,
        l2=2,
        boundary="torus",
        J=1.0,
        K=0.0,
        B_cryst=(0.45, 0.0, 0.0),
        g_ab=3.68,
        g_c=2.44,
    )
    temps_hc = (6.0, 18.0)
    ex_hc = run_ftlm_thermodynamics(sp_hc, temps_hc, method="exact_full")
    sse_hc = run_sse_thermodynamics(sp_hc, temps_hc, n_therm=1500, n_sweeps=18000, n_bins=10, seed=seed)
    n_hat = sse_hc.quantization_axis
    chi_ex_par = np.einsum("a,tab,b->t", n_hat, ex_hc.chi_kubo_tensor_emu_per_mol, n_hat)
    hc_u_err = float(np.max(np.abs(sse_hc.internal_energy_per_site_meV - ex_hc.internal_energy_per_site_meV)))
    hc_chi_rel = float(np.max(np.abs(sse_hc.chi_parallel_emu_per_mol - chi_ex_par) / np.maximum(1.0e-6, chi_ex_par)))

    # 2) Periodic 4-site XXZ+field ring: SSE winding-number spin stiffness vs Exact Twisted-BC d^2F/dtheta^2,
    #    Exact Lehmann Matsubara chi^{zz}(pi, i*Omega_m), & MaxEnt real-frequency S^{zz}(pi, w; T) sum rule
    sp_r4 = SpinModelSpec(
        family="heisenberg_xyz_chain",
        n_sites=4,
        boundary="periodic",
        Jx=1.4,
        Jy=1.4,
        Jz=0.9,
        B_cubic=(0.0, 0.0, 0.35),
    )
    t_r4 = 4.0
    beta_r4 = 1.0 / (KB_MEV_PER_K * t_r4)
    sse_r4 = run_sse_thermodynamics(
        sp_r4,
        (t_r4,),
        n_therm=2000,
        n_sweeps=30000,
        n_bins=10,
        q_vectors=[[0.0], [math.pi]],
        n_matsubara=6,
        seed=seed,
    )
    id2 = np.eye(2, dtype=np.complex128)
    sx = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = 0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    sp_p = sx + 1.0j * sy
    sm_p = sx - 1.0j * sy

    def _op4(m: np.ndarray, idx: int) -> np.ndarray:
        return np.kron(np.kron(m if idx == 0 else id2, m if idx == 1 else id2), np.kron(m if idx == 2 else id2, m if idx == 3 else id2))

    def _h_twist(th: float) -> np.ndarray:
        h_mat = np.zeros((16, 16), dtype=np.complex128)
        for i in range(4):
            j = (i + 1) % 4
            h_mat += 0.5 * 1.4 * (np.exp(1.0j * th) * (_op4(sp_p, i) @ _op4(sm_p, j)) + np.exp(-1.0j * th) * (_op4(sm_p, i) @ _op4(sp_p, j)))
            h_mat += 0.9 * (_op4(sz, i) @ _op4(sz, j)) - 0.35 * _op4(sz, i)
        return h_mat

    def _f_twist(th: float) -> float:
        ev = np.linalg.eigvalsh(_h_twist(th))
        e0 = float(ev[0])
        return e0 - (1.0 / beta_r4) * float(np.log(np.sum(np.exp(-beta_r4 * (ev - e0)))))

    eps_th = 1.0e-4
    rho_exact = (_f_twist(eps_th) - 2.0 * _f_twist(0.0) + _f_twist(-eps_th)) / (4.0 * eps_th * eps_th)
    rho_err = abs(float(sse_r4.spin_stiffness_axes_per_site_meV[0, 0]) - rho_exact)

    evals, evecs = np.linalg.eigh(_h_twist(0.0))
    bw = np.exp(-beta_r4 * (evals - evals[0]))
    p_n = bw / float(np.sum(bw))
    sq_pi = sum(((-1.0) ** i) * _op4(sz, i) for i in range(4))
    m2_mat = np.abs(evecs.conj().T @ sq_pi @ evecs) ** 2
    de_mat = evals[:, None] - evals[None, :]
    assert sse_r4.matsubara_omegas_meV is not None and sse_r4.chi_zz_matsubara is not None
    wm = sse_r4.matsubara_omegas_meV[0]
    chi_ex_pi = np.zeros(wm.size, dtype=np.float64)
    for mi, wv in enumerate(wm):
        if mi == 0:
            w_m = np.where(np.abs(de_mat) < 1.0e-12, beta_r4 * p_n[:, None], (p_n[None, :] - p_n[:, None]) / np.where(np.abs(de_mat) < 1.0e-12, 1.0, de_mat))
            chi_ex_pi[mi] = float(np.sum(w_m * m2_mat)) / 4.0
        else:
            chi_ex_pi[mi] = float(np.sum(m2_mat * (p_n[:, None] - p_n[None, :]) * (-de_mat) / (de_mat * de_mat + wv * wv))) / 4.0
    mats_err = float(np.max(np.abs(sse_r4.chi_zz_matsubara[0, 1] - chi_ex_pi)))

    sx_pi = sum(((-1.0) ** i) * _op4(sx, i) for i in range(4))
    mx2_mat = np.abs(evecs.conj().T @ sx_pi @ evecs) ** 2
    w_m0 = np.where(
        np.abs(de_mat) < 1.0e-12,
        beta_r4 * p_n[:, None],
        (p_n[None, :] - p_n[:, None]) / np.where(np.abs(de_mat) < 1.0e-12, 1.0, de_mat),
    )
    chi_perp_pi_exact = float(np.sum(w_m0 * mx2_mat)) / 4.0
    assert sse_r4.chi_perp_static_q is not None
    worm_perp_rel = worst(
        abs(float(sse_r4.transverse_staggered_susceptibility_per_meV[0]) - chi_perp_pi_exact),
        abs(float(sse_r4.chi_perp_static_q[0, 1]) - chi_perp_pi_exact),
    ) / worst(1.0e-6, chi_perp_pi_exact)

    cont = continue_sse_dynamical_structure_factor(sse_r4, temp_index=0, method="maxent")
    cont_sr_err = float(cont.audit["max_static_sum_rule_rel_error"])

    # 3) Frustrated triangular XY odd-cycle sign-problem refusal audit
    aud_tri = audit_sse_sign_problem(SpinModelSpec(family="triangular_2d", cluster_preset="bernu_12", J=1.0))
    guardrail_ok = bool((not aud_tri.eligible) and aud_tri.frustrated_cycle_witness is not None)

    tol = 2.5e-2
    # Every stochastic estimate is compared in units of its jackknife standard error (10 bins).
    assert sse_r4.chi_zz_matsubara_err is not None and sse_r4.chi_perp_static_q_err is not None
    sse_stoch = (
        _z_check("sse_u_vs_exact_gibbs", sse_hc.internal_energy_per_site_meV, sse_hc.internal_energy_err_meV,
                 ex_hc.internal_energy_per_site_meV, subject=("sse_qmc",), against=("ftlm",),
                 reference_label="full-2^8 Lehmann Gibbs", exact_reference="ED"),
        _z_check("sse_chi_parallel_vs_exact_gibbs", sse_hc.chi_parallel_emu_per_mol, sse_hc.chi_parallel_err_emu_per_mol,
                 chi_ex_par, subject=("sse_qmc",), against=("ftlm",), reference_label="full-2^8 Lehmann Gibbs", exact_reference="ED"),
        _z_check("sse_winding_stiffness_vs_twisted_bc", sse_r4.spin_stiffness_axes_per_site_meV[0, 0],
                 sse_r4.spin_stiffness_axes_err_meV[0, 0], rho_exact, subject=("sse_qmc",), against=("inline_dense_ed",),
                 reference_label="d^2F/dtheta^2 of the twisted ring (dense ED)", exact_reference="ED"),
        _z_check("sse_matsubara_chi_zz_vs_lehmann", sse_r4.chi_zz_matsubara[0, 1], sse_r4.chi_zz_matsubara_err[0, 1],
                 chi_ex_pi, subject=("sse_qmc",), against=("inline_dense_ed",),
                 reference_label="Matsubara Lehmann sum (dense ED)", exact_reference="ED"),
        _z_check("sse_worm_chi_perp_vs_lehmann",
                 [float(sse_r4.transverse_staggered_susceptibility_per_meV[0]), float(sse_r4.chi_perp_static_q[0, 1])],
                 [float(sse_r4.transverse_staggered_susceptibility_err_per_meV[0]), float(sse_r4.chi_perp_static_q_err[0, 1])],
                 [chi_perp_pi_exact, chi_perp_pi_exact], subject=("sse_qmc",), against=("inline_dense_ed",),
                 reference_label="static Kubo chi_perp (dense ED)", note="worm and q-resolved estimators of chi_perp(pi)", exact_reference="ED"),
    )
    sse_z = {c.name: float(c.measured) for c in sse_stoch}
    disc = worst([c.measured for c in sse_stoch])
    sse_checks = sse_stoch + (
        CheckRecord("maxent_static_sum_rule", cont_sr_err, tol, "self_consistency", 1.0,
                    subject=("sse_qmc", "analytic_continuation"),
                    weakness="the static sum rule is imposed on the continuation as a constraint"),
        CheckRecord("frustrated_xy_refusal", 0.0 if guardrail_ok else 1.0, 0.5, "analytic", subject=("sse_qmc",),
                    reference="an odd frustrated XY cycle has a sign problem", note="0 if refused with a cycle witness"),
    )
    return CrossCheckItem(
        suite="sse_qmc",
        title="Directed-Loop SSE QMC vs Exact Gibbs (Honeycomb H||a), Twisted-BC Stiffness, Worm χ_⊥ & Matsubara/MaxEnt",
        methods_compared=("DirectedLoop_SSE_QMC", "Exact_Full_Gibbs", "Exact_TwistedBC_d2F", "Exact_Lehmann_Worm_ChiPerp_MaxEnt"),
        metric_name="max z of u, χ_∥, ρ_s, χ_zz(π,iΩ_m), χ_⊥ vs exact (jackknife standard errors)",
        measured_discrepancy=disc,
        tolerance=Z_TOL_JACKKNIFE10,
        passed=bool(guardrail_ok and cont.audit["strictly_nonnegative_sqw"] and all(c.passed for c in sse_stoch)
                    and within(cont_sr_err, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=sse_checks,
        details={
            "z_scores": sse_z,
            "honeycomb_u_err_meV": hc_u_err,
            "honeycomb_chi_rel": hc_chi_rel,
            "twist_rho_s_err_meV": rho_err,
            "matsubara_pi_max_err": mats_err,
            "worm_chi_perp_pi_rel": worm_perp_rel,
        },
    )


def _richardson_order(points: Sequence[Any]) -> Tuple[float, float, List[float]]:
    """
    Convergence order of `energy_abs_error` over a control sequence that doubles (e.g. U = 16, 32, 64, 128):
    the local exponents `p_i = ln(err_i / err_{i+1}) / ln(U_{i+1} / U_i)`, then one Richardson step
    `p = 2 p_last - p_prev`, which removes a correction to the local exponent that halves per doubling (O(t/U)).
    Returns `(p, |p_last - p_prev|, local exponents)`; the second value, the size of the correction removed,
    serves as the error of `p`.
    """
    pts = sorted(points, key=lambda q: float(q.control_value))
    u = np.array([float(q.control_value) for q in pts], dtype=np.float64)
    e = np.array([float(q.energy_abs_error) for q in pts], dtype=np.float64)
    p_loc = [float(math.log(e[i] / e[i + 1]) / math.log(u[i + 1] / u[i])) for i in range(len(pts) - 1)]
    if len(p_loc) < 2:
        return math.nan, math.nan, p_loc
    return 2.0 * p_loc[-1] - p_loc[-2], abs(p_loc[-1] - p_loc[-2]), p_loc


def _dense_sw_tj_ring_spectra(
    n_sites: int,
    t: float,
    u: float,
    n_up: int,
    n_down: int,
    k_values: Sequence[float],
    omegas: np.ndarray,
    eta: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Reference for `compute_tj_dynamical_response(channel="single_particle")` built from the Hubbard model,
    not from `tj_model`: on a periodic ring, the second-order Schrieffer-Wolff Hamiltonian
    `H_eff = P0 H_t P0 - P0 H_t (1 - P0) H_t P0 / U` (P0: no doubly occupied site) is formed as a dense matrix in
    the full Fock space (Jordan-Wigner fermions), which contains the exchange `J = 4 t^2 / U` with its
    `-n n / 4` term and the 3-site hopping. Returns the Lehmann spectra `A^+(k, w)` (electron addition) and
    `A^-(k, w)` (removal) of the Gutzwiller-projected operators, summed over spin, with the Lorentzian
    `2 eta / ((w - pole)^2 + eta^2)`, and the ground energy.
    """
    nm = 2 * int(n_sites)
    dim = 2 ** nm
    z2 = np.diag([1.0, -1.0])
    a2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    i2 = np.eye(2)

    def _mode(m: int) -> np.ndarray:
        out = np.ones((1, 1))
        for q in range(nm):
            out = np.kron(out, z2 if q < m else (a2 if q == m else i2))
        return out

    c_op = [_mode(m) for m in range(nm)]  # mode m = 2 * site + spin
    n_op = [c.T @ c for c in c_op]
    h_t = np.zeros((dim, dim))
    for i in range(n_sites):
        j = (i + 1) % n_sites
        for s in (0, 1):
            hop = c_op[2 * i + s].T @ c_op[2 * j + s]
            h_t -= float(t) * (hop + hop.T)
    docc = np.rint(np.diag(sum(n_op[2 * i] @ n_op[2 * i + 1] for i in range(n_sites)))).astype(int)
    p0 = np.diag((docc == 0).astype(np.float64))
    h_eff = p0 @ h_t @ p0 - (p0 @ h_t @ (np.eye(dim) - p0) @ h_t @ p0) / float(u)
    n_up_d = np.rint(np.diag(sum(n_op[2 * i] for i in range(n_sites)))).astype(int)
    n_dn_d = np.rint(np.diag(sum(n_op[2 * i + 1] for i in range(n_sites)))).astype(int)

    def _sector(nu: int, nd: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = np.flatnonzero((n_up_d == nu) & (n_dn_d == nd) & (docc == 0))
        ev, vec = np.linalg.eigh(h_eff[np.ix_(idx, idx)])
        return idx, ev, vec

    i0, e_gs, v_gs = _sector(n_up, n_down)
    psi = np.zeros(dim)
    psi[i0] = v_gs[:, 0]
    w = np.asarray(omegas, dtype=np.float64)
    spec = {+1: np.zeros((len(k_values), w.size)), -1: np.zeros((len(k_values), w.size))}
    for s in (0, 1):
        for sign in (+1, -1):
            nu, nd = n_up + (sign if s == 0 else 0), n_down + (sign if s == 1 else 0)
            if nu < 0 or nd < 0 or nu + nd > n_sites:
                continue
            idx, ev, vec = _sector(nu, nd)
            for ik, k in enumerate(k_values):
                if sign > 0:
                    op = sum(np.exp(1j * k * r) * c_op[2 * r + s].T for r in range(n_sites)) / math.sqrt(n_sites)
                else:
                    op = sum(np.exp(-1j * k * r) * c_op[2 * r + s] for r in range(n_sites)) / math.sqrt(n_sites)
                amp = np.abs(vec.conj().T @ (p0 @ op @ psi)[idx]) ** 2
                poles = sign * (ev - e_gs[0])
                spec[sign][ik] += np.sum(amp[None, :] * 2.0 * eta / ((w[:, None] - poles[None, :]) ** 2 + eta * eta), axis=1)
    return spec[+1], spec[-1], float(e_gs[0])


def _suite_tj_lattice_and_sw_limit(seed: int) -> CrossCheckItem:
    from .effective_models import EffectiveModel
    from .tj_model import TJLatticeModel, compute_tj_dynamical_response, run_tj_thermodynamics

    t0 = time.perf_counter()
    # 1) Doped 2x2x2 bilayer t-J + 3-site correlated hopping: Combinadic ED vs Graded-JW d=3 FSA-MPO DMRG
    bilayer = TJLatticeModel(
        lx=2,
        ly=2,
        n_layers=2,
        bc_x="open",
        bc_y="open",
        t=1.0,
        t_perp=0.8,
        J=0.4,
        J_perp=0.5,
        include_three_site=True,
        U_parent=10.0,
        n_up=3,
        n_down=3,
    )
    r_ed = bilayer.exact_sector_ed(compute_gap=False, compute_spin_gap=False, compute_pairing=True, seed=seed)
    r_dmrg = bilayer.run_dmrg(
        chi_max=48,
        n_sweeps=6,
        n_trials=1,
        compute_variance=True,
        compute_pairing=True,
        seed=seed,
    )
    ed_dmrg_e_err = abs(float(r_ed["energy_per_site"]) - float(r_dmrg["energy_per_site"]))
    ed_dmrg_pair_err = abs(float(r_ed["pair_interband_BA_conn"]) - float(r_dmrg["pair_interband_BA_conn"]))
    zero_docc_ok = (
        abs(float(r_ed["double_occupancy_mean"])) <= 1.0e-15
        and abs(float(r_dmrg["double_occupancy_mean"])) <= 1.0e-15
    )

    # 2) Schrieffer-Wolff Hubbard -> t-J limit: energy error O(t^3/U^2) with 3-site terms, O(t^2/U) without.
    #    The order is read from the local exponents over U = 16..128 after one Richardson step; the model
    #    without 3-site terms is the negative control and must miss order 2 by far more than that error.
    u_seq = (16.0, 32.0, 64.0, 128.0)
    certs = {}
    for three in (True, False):
        certs[three] = EffectiveModel.hubbard_to_tj(
            lx=2,
            ly=2,
            n_layers=2,
            t=1.0,
            t_perp=0.8,
            J_perp_bare=0.4,
            include_three_site=three,
            n_holes=2,
            U_operating=64.0,
            U_sequence=u_seq,
        ).certify_limit()
    cert_3s = certs[True]
    p_3s, p_3s_err, p_3s_loc = _richardson_order(cert_3s.asymptotic_points)
    p_2s, p_2s_err, p_2s_loc = _richardson_order(certs[False].asymptotic_points)
    sw_negative_control_ok = not within(abs(p_2s - 2.0), p_3s_err)
    sw_ok = bool(cert_3s.passed_asymptotic_convergence and sw_negative_control_ok)

    # 3) Single-particle spectra A^+(k, w), A^-(k, w) (continued-fraction Lanczos on the projected operators)
    #    vs the Lehmann spectra of the second-order Schrieffer-Wolff Hamiltonian built densely from the Hubbard
    #    hopping (written in the suite). Both are exact, so the tolerance is roundoff; a 10 % error in the
    #    3-site coefficient (`three_site_scale=0.9`) gives a relative difference of 5e-2.
    #    The Eskes-Meinders-Sawatzky weights (removal 1 - x, addition 2x) hold for any state of the projected
    #    space, so they stay a guard on the projected operators rather than a check.
    u_ring = 10.0
    m_ring = TJLatticeModel(
        lx=4,
        ly=1,
        n_layers=1,
        bc_x="periodic",
        t=1.0,
        J=4.0 / u_ring,
        include_three_site=True,
        U_parent=u_ring,
        n_up=1,
        n_down=1,
    )
    k_ring = [0.5 * math.pi * k for k in range(4)]
    w_grid = np.linspace(-6.0, 6.0, 241)
    eta_ring = 0.15
    dyn = compute_tj_dynamical_response(m_ring, [[k] for k in k_ring], w_grid, channel="single_particle",
                                        eta_broadening_meV=eta_ring)
    ref_add, ref_rem, _ = _dense_sw_tj_ring_spectra(4, 1.0, u_ring, 1, 1, k_ring, w_grid, eta_ring)
    spec_scale = float(worst(np.abs(ref_add), np.abs(ref_rem)))
    spec_err = float(worst(np.abs(np.asarray(dyn["spectral_addition"]) - ref_add),
                           np.abs(np.asarray(dyn["spectral_removal"]) - ref_rem)))
    mott_rem_err = abs(float(dyn["mean_removal_weight_per_site"]) - float(dyn["expected_mott_removal_weight_1_minus_x"]))
    mott_add_err = abs(float(dyn["mean_addition_weight_per_site"]) - float(dyn["expected_mott_addition_weight_2x"]))
    ems_guard_ok = within(worst(mott_rem_err, mott_add_err), 1.0e-11)

    # 4) Finite-T grand-canonical parity: Exact Gibbs vs TFD MPS Purification on d = 3 t-J + 3-site chain
    m_th = TJLatticeModel(
        lx=4,
        ly=1,
        n_layers=1,
        bc_x="open",
        t=1.0,
        J=0.5,
        include_three_site=True,
        mu=0.25,
        n_up=1,
        n_down=1,
    )
    t_grid = [12.0, 30.0]
    g_ex = run_tj_thermodynamics(m_th, t_grid, method="exact_gibbs", ensemble="grand_canonical", energy_scale_meV=1.0)
    g_pur = run_purification_thermodynamics(
        m_th,
        t_grid,
        chi_max=24,
        ancilla_gauge="hauschild_u4",
        compute_susceptibility=True,
    )
    thermo_u_err = float(np.max(np.abs(g_ex.internal_energy_per_site_meV - g_pur.internal_energy_per_site_meV)))

    disc = worst(ed_dmrg_e_err, ed_dmrg_pair_err, thermo_u_err)
    tol = 1.5e-2
    # Guards, not checks: `zero_docc_ok` (the d = 3 local space has no doubly occupied state by construction)
    # and `ems_guard_ok` (the projected-operator sum rules hold for any state).
    tj_checks = (
        CheckRecord("graded_dmrg_e0_vs_combinadic_ed", ed_dmrg_e_err, 2.5e-4, "independent_implementation",
                    abs(float(r_ed["energy_per_site"])), subject=("tj_model",), against=("tj_model",),
                    reference="combinadic (D_occ, D_spin) sector ED", exact_reference="ED"),
        CheckRecord("graded_dmrg_interband_pairing_vs_ed", ed_dmrg_pair_err, 1.0e-2 * abs(float(r_ed["pair_interband_BA_conn"])),
                    "independent_implementation", abs(float(r_ed["pair_interband_BA_conn"])), subject=("tj_model",),
                    against=("tj_model",), reference="combinadic (D_occ, D_spin) sector ED",
                    note="tolerance 1 % of the correlation: a converged DMRG observable", exact_reference="ED"),
        CheckRecord("sw_3site_energy_order", abs(p_3s - 2.0), p_3s_err, "analytic", 2.0,
                    subject=("effective_models", "tj_model", "multilayer_hubbard"),
                    reference="Schrieffer-Wolff: with 3-site terms the energy error is O(t^3/U^2)",
                    note="|p - 2| for the Richardson-extrapolated order p over U = 16..128; tolerance = size of the "
                         "Richardson correction. Without 3-site terms p -> 1 (negative control)."),
        CheckRecord("single_particle_spectra_vs_dense_sw_hubbard", spec_err, 1.0e-9 * spec_scale, "independent_implementation",
                    spec_scale, subject=("tj_model",), against=("inline_dense_ed",),
                    reference="second-order Schrieffer-Wolff Hamiltonian from the Hubbard Fock space (dense ED)",
                    note="max |A_tJ - A_ref| over k, w and both channels; tolerance 1e-9 x max A (roundoff)", exact_reference="ED"),
        CheckRecord("grand_canonical_purification_u_vs_exact_gibbs", thermo_u_err, tol, "independent_implementation",
                    float(np.max(np.abs(g_ex.internal_energy_per_site_meV))), subject=("purification",),
                    against=("tj_model",), reference="grand-canonical exact Gibbs", exact_reference="ED"),
    )
    return CrossCheckItem(
        suite="tj_lattice_and_sw_limit",
        title="Doped d=3 t-J (+3-Site) Combinadic ED vs Graded FSA-DMRG, Hubbard O((t/U)^2) SW Limit, Mott 2x Sum Rule & TFD Purification",
        methods_compared=("Combinadic_tJ_ED", "GradedJW_d3_FSA_DMRG", "Parent_Hubbard_SW_Limit", "TFD_Purification_d3"),
        metric_name="max(|ΔE_DMRG|, |ΔP_BA|, |Δu_TFD|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(
            zero_docc_ok
            and sw_ok
            and ems_guard_ok
            and within(ed_dmrg_e_err, 2.5e-4)
            and within(disc, tol)
        ),
        elapsed_s=time.perf_counter() - t0,
        checks=tj_checks,
        details={
            "bilayer_ed_dmrg_energy_err": ed_dmrg_e_err,
            "bilayer_ed_dmrg_pair_BA_err": ed_dmrg_pair_err,
            "sw_3site_local_exponents": p_3s_loc,
            "sw_3site_richardson_order": p_3s,
            "sw_2site_local_exponents": p_2s_loc,
            "sw_2site_richardson_order_negative_control": p_2s,
            "single_particle_spectra_max_abs_err": spec_err,
            "mott_removal_sum_rule_err": mott_rem_err,
            "mott_2x_addition_sum_rule_err": mott_add_err,
            "grand_canonical_tfd_u_err_meV": thermo_u_err,
        },
    )


def _suite_purification_2d_rcm_and_tj(seed: int) -> CrossCheckItem:
    from .ftlm import run_ftlm_thermodynamics
    from .lattice_graph import CrystalSpinGraph
    from .purification import _extract_purification_hamiltonian, run_purification_thermodynamics
    from .tj_model import TJLatticeModel, run_tj_thermodynamics

    _ = seed
    t0 = time.perf_counter()

    # 1) 2D Frustrated Spin Graph with non-optimal indexing + tilted [111]/Gamma field ([H, M_a] != 0):
    #    RCM reordering + FSA MPO compression + hybrid_tdvp Purification vs Exact Full-Space Lehmann Gibbs
    bonds_2d = []
    perm_scramble = [0, 4, 1, 5, 2, 6, 3, 7]
    j_kit_x = np.array([[1.1, 0.0, 0.0], [0.0, 0.5, 0.22], [0.0, 0.22, 0.5]], dtype=np.float64)
    j_heis_dm = np.array([[0.8, 0.18, 0.0], [-0.18, 0.8, 0.0], [0.0, 0.0, 1.05]], dtype=np.float64)
    for x in range(3):
        for y in range(2):
            u = perm_scramble[2 * x + y]
            v = perm_scramble[2 * (x + 1) + y]
            bonds_2d.append((u, v, j_heis_dm))
            if y == 0:
                d_v = perm_scramble[2 * (x + 1) + 1]
                bonds_2d.append((u, d_v, j_kit_x))
    for x in range(4):
        bonds_2d.append((perm_scramble[2 * x], perm_scramble[2 * x + 1], j_kit_x))
    g_2d = CrystalSpinGraph(
        8,
        bonds_2d,
        B_field=(0.25, 0.15, 0.35),
        optimize_1d_ordering=False,  # keep scrambled raw site indices to test Purification's automatic RCM!
    )
    sp_2d = g_2d.to_spec()

    ext_uncomp = _extract_purification_hamiltonian(sp_2d, energy_scale_meV=1.0, optimize_1d_ordering=False, compress_mpo=False)
    ext_rcm = _extract_purification_hamiltonian(sp_2d, energy_scale_meV=1.0, optimize_1d_ordering="auto", compress_mpo=True)
    rng_loc = np.random.default_rng(2026)
    rand_mps = []
    for k in range(8):
        cl_r = 1 if k == 0 else 4
        cr_r = 1 if k == 7 else 4
        tk = rng_loc.standard_normal((cl_r, 2, cr_r)) + 1.0j * rng_loc.standard_normal((cl_r, 2, cr_r))
        rand_mps.append(tk / np.linalg.norm(tk))
    ext_same_comp = _extract_purification_hamiltonian(sp_2d, energy_scale_meV=1.0, optimize_1d_ordering=False, compress_mpo=True)
    mpo_comp_err = worst(
        abs(ext_uncomp.mpo_meV.expectation(rand_mps) - ext_same_comp.mpo_meV.expectation(rand_mps)),
        abs(ext_uncomp.mpo_meV.expectation_squared(rand_mps) - ext_same_comp.mpo_meV.expectation_squared(rand_mps)),
    )

    temps_spin = [8.0, 22.0]
    ex_spin = run_ftlm_thermodynamics(sp_2d, temps_spin, method="exact_full", compute_susceptibility=True)
    pur_spin = run_purification_thermodynamics(
        sp_2d,
        temps_spin,
        chi_max=32,
        evolver="hybrid_tdvp",
        ancilla_gauge="hauschild_u4",
        optimize_1d_ordering="auto",
        compress_mpo=True,
        compute_susceptibility=True,
    )
    spin_u_err = float(worst(np.abs(ex_spin.internal_energy_per_site_meV - pur_spin.internal_energy_per_site_meV)))
    spin_s_err = float(worst(np.abs(ex_spin.entropy_J_per_mol_K - pur_spin.entropy_J_per_mol_K))) / 10.0
    spin_chi_scale = float(worst(1.0e-3, np.abs(ex_spin.chi_kubo_tensor_emu_per_mol)))
    spin_chi_rel = float(worst(np.abs(ex_spin.chi_kubo_tensor_emu_per_mol - pur_spin.chi_kubo_tensor_emu_per_mol))) / spin_chi_scale

    # 2) Canonical-N_e doped 2x3 t-J (+ 3-site SW) ladder (triggers RCM 2x3 -> 3x2 + FSA compression):
    #    hybrid_tdvp TFD Purification vs Exact Canonical Gibbs across U, S, chi_zz, <n> == N_e/N, and 4-pt pairing!
    m_tj = TJLatticeModel(
        lx=2,
        ly=3,
        n_layers=1,
        bc_x="open",
        bc_y="open",
        t=1.0,
        J=0.45,
        include_three_site=True,
        U_parent=9.0,
        n_holes=2,  # N = 6, N_e = 4
    )
    temps_tj = [10.0, 22.0]
    tj_ex = run_tj_thermodynamics(m_tj, temps_tj, method="exact_gibbs", ensemble="canonical_n")
    tj_pur = run_tj_thermodynamics(
        m_tj,
        temps_tj,
        method="purification",
        ensemble="canonical_n",
        chi_max=56,
        evolver="hybrid_tdvp",
        optimize_1d_ordering="auto",
        compress_mpo=True,
    )
    assert tj_pur.electron_density_per_site is not None and tj_pur.entropy_J_per_mol_K is not None and tj_ex.entropy_J_per_mol_K is not None
    tj_u_err = float(worst(np.abs(tj_ex.internal_energy_per_site_meV - tj_pur.internal_energy_per_site_meV)))
    tj_pair_err = worst(
        float(worst(np.abs(tj_ex.pair_intralayer_parallel_conn - tj_pur.pair_intralayer_parallel_conn))),
        float(worst(np.abs(tj_ex.pair_intralayer_perp_conn - tj_pur.pair_intralayer_perp_conn))),
    )
    tj_chi_scale = float(worst(1.0e-3, np.abs(tj_ex.chi_spin_zz_emu_per_mol)))
    tj_chi_rel = float(worst(np.abs(tj_ex.chi_spin_zz_emu_per_mol - tj_pur.chi_spin_zz_emu_per_mol))) / tj_chi_scale
    tj_dens_err = float(worst(np.abs(tj_pur.electron_density_per_site - (4.0 / 6.0))))

    disc = worst(mpo_comp_err, spin_u_err, spin_s_err, 0.25 * spin_chi_rel, tj_u_err, tj_pair_err, 0.25 * tj_chi_rel, tj_dens_err)
    tol = 1.5e-2
    spin_u_scale = float(worst(1.0e-3, np.abs(ex_spin.internal_energy_per_site_meV)))
    tj_u_scale = float(worst(1.0e-3, np.abs(tj_ex.internal_energy_per_site_meV)))
    tj_pair_scale = float(worst(0.05, np.abs(tj_ex.pair_intralayer_parallel_conn), np.abs(tj_ex.pair_intralayer_perp_conn)))
    pur_checks = (
        CheckRecord("spin_2d_rcm_purification_u_vs_exact_full", spin_u_err, tol, "independent_implementation",
                    spin_u_scale, subject=("purification",), against=("ftlm",),
                    reference="full-2^8 Lehmann Gibbs", exact_reference="ED"),
        CheckRecord("spin_2d_rcm_purification_chi_vs_exact_full", spin_chi_rel, 4.0 * tol, "independent_implementation",
                    1.0, subject=("purification",), against=("ftlm",),
                    reference="full-2^8 Kubo 3x3 susceptibility", exact_reference="ED"),
        CheckRecord("canonical_tj_purification_u_vs_exact_sector", tj_u_err, tol, "independent_implementation",
                    tj_u_scale, subject=("purification",), against=("tj_model",),
                    reference="canonical-N_e exact Gibbs", exact_reference="ED"),
        CheckRecord("canonical_tj_purification_pairing_vs_exact_sector", tj_pair_err, 0.05 * tj_pair_scale,
                    "independent_implementation", tj_pair_scale, subject=("purification",), against=("tj_model",),
                    reference="canonical-N_e 4-point pairing Gibbs", exact_reference="ED"),
        CheckRecord("canonical_tj_density_conservation", tj_dens_err, 1.0e-9, "analytic", 4.0 / 6.0,
                    subject=("purification",), reference="exact canonical particle number <n> = N_e / N"),
    )
    ok = bool(
        pur_spin.used_rcm_ordering
        and pur_spin.mpo_bond_dim_compressed < ext_uncomp.mpo_bond_dim_raw
        and tj_pur.used_rcm_ordering
        and (tj_pur.mpo_bond_dim_compressed or 99) < (tj_pur.mpo_bond_dim_raw or 0)
        and within(mpo_comp_err, 1.0e-11)
        and within(tj_dens_err, 1.0e-9)
        and within(disc, tol)
        and all(c.passed for c in pur_checks)
    )
    return CrossCheckItem(
        suite="purification_2d_rcm_and_tj",
        title="2D RCM + FSA-Compressed Hybrid-TDVP Purification (Frustrated Spin Kubo 3x3 & Canonical-N_e Doped t-J 4-Point Pairing vs Exact Gibbs)",
        methods_compared=("2D_RCM_Hybrid_TDVP_Purification", "Full_2^P_Lehmann_Gibbs", "Canonical_Ne_tJ_Purification", "Exact_Canonical_tJ_Gibbs"),
        metric_name="max(|ΔMPO|, |Δu_2D|, |Δu_tJ|, |ΔP_4pt|, |Δn_e|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=ok,
        elapsed_s=time.perf_counter() - t0,
        checks=pur_checks,
        details={
            "mpo_compression_exact_err": mpo_comp_err,
            "spin_2d_mpo_dim_before_after": (int(ext_uncomp.mpo_bond_dim_raw), int(ext_rcm.mpo_bond_dim_compressed)),
            "spin_2d_u_err_meV": spin_u_err,
            "spin_2d_chi_rel_err": spin_chi_rel,
            "tj_mpo_dim_before_after": (tj_pur.mpo_bond_dim_raw, tj_pur.mpo_bond_dim_compressed),
            "tj_u_err_meV": tj_u_err,
            "tj_4pt_pairing_err": tj_pair_err,
            "tj_canonical_density_err": tj_dens_err,
        },
    )


def _suite_superconducting_nambu(seed: int) -> CrossCheckItem:
    """
    23rd canonical cross-verification suite:
      1. Exact Delta=0 parity of Nambu Gor'kov spin response (X0^SC, Y0^SC) vs `fluctuation_pairing`
         & `fluctuation_nmr` (< 1e-12) and C++20 vs pure-Python parity at finite bilayer s+- gap;
      2. Nonlinear Matsubara Nambu-Eliashberg universal BCS gap ratio `2 Delta_0 / k_B T_c -> 3.5278`;
      3. Yosida spin Knight shift suppression K_s(T -> 0) -> 0 and 3-way experimental distinction:
         s++ (Hebel-Slichter peak > 1.25 + U-gap) vs d_{x^2-y^2} (suppressed peak + V-gap) vs
         bilayer s+- (suppressed peak + U-gap).
    """
    from . import fluctuation_instability as fi
    from . import fluctuation_nmr as fn
    from . import fluctuation_pairing as fp
    from . import superconducting_nambu as sn

    t0 = time.perf_counter()

    # 1. Exact Delta = 0 parity with paramagnetic RPA/NMR + finite-gap C++ vs Python parity
    wtb2 = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=0.80)
    ns2 = fp.normal_state(wtb2, nk=10, kT=0.08, density=1.7)
    pb2 = fp.same_site_pairs(ns2.orbital_site_indices)
    bdg_z = sn.run_nambu_bdg(
        wtb2, None, kT=0.08, nk=10, mu=ns2.mu, channel="singlet", pairing_source="fixed_gap",
        fixed_delta_k=np.zeros((10, 10, 2, 2), dtype=np.complex128),
    )
    x0_ref = fp.bare_susceptibility(ns2, pb2).x0
    y0_ref = fn.bare_spin_spectral_slope(ns2, pb2, eta=0.12)
    r_lor = sn.nambu_spin_susceptibility_and_slope(bdg_z, pairs=pb2, eta=0.12, kernel_type="lorentzian", use_cpp=True)
    delta0_err = worst(
        float(worst(np.abs(r_lor["x0"] - x0_ref))),
        float(worst(np.abs(r_lor["y0"] - y0_ref))),
    )
    delta0_scale = worst(float(worst(np.abs(x0_ref))), float(worst(np.abs(y0_ref))))

    d_spm = np.zeros((10, 10, 2, 2), dtype=np.complex128)
    d_spm[..., 0, 1] = 0.25
    d_spm[..., 1, 0] = 0.25
    bdg_c = sn.run_nambu_bdg(
        wtb2, None, kT=0.07, nk=10, mu=ns2.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_spm, use_cpp=True
    )
    bdg_p = sn.run_nambu_bdg(
        wtb2, None, kT=0.07, nk=10, mu=ns2.mu, channel="singlet", pairing_source="fixed_gap", fixed_delta_k=d_spm, use_cpp=False
    )
    rc = sn.nambu_spin_susceptibility_and_slope(bdg_c, pairs=pb2, eta=0.10, use_cpp=True)
    rp = sn.nambu_spin_susceptibility_and_slope(bdg_p, pairs=pb2, eta=0.10, use_cpp=False)
    cpp_py_err = worst(float(worst(np.abs(rc["x0"] - rp["x0"]))), float(worst(np.abs(rc["y0"] - rp["y0"]))))
    cpp_py_scale = worst(float(worst(np.abs(rp["x0"]))), float(worst(np.abs(rp["y0"]))))

    # 2. Nonlinear Matsubara Eliashberg BCS gap ratio
    nf = 6
    w_fs = np.full(nf, 1.0 / nf, dtype=np.float64)
    lam_0 = 0.22
    om_cut = 24.0
    gamma_e = 0.5772156649015329
    kt_c = (2.0 * math.exp(gamma_e) / math.pi) * om_cut * math.exp(-1.0 / lam_0)
    kt_dp = 0.15 * kt_c
    n_dp = fi.matsubara_count_for_cutoff(kt_dp, om_cut, n_min=4)
    el_dp = sn.solve_nonlinear_eliashberg(
        w_fs, np.full((2 * n_dp, nf, nf), -lam_0), kT=kt_dp, n_matsubara=n_dp, pairing_asymptote=-lam_0, seed=seed
    )
    bcs_ratio = 2.0 * el_dp.max_gap_omega0 / kt_c
    bcs_exact = 2.0 * math.pi / math.exp(gamma_e)
    bcs_rel_err = abs(bcs_ratio - bcs_exact) / bcs_exact

    # 3. Three-way Hebel-Slichter & STM DOS smoking gun (s++ vs d_{x^2-y^2} vs bilayer s+-)
    nuc1 = fn.NuclearSite("Cu", gamma_MHz_per_T=11.285, couplings=[(0, (0, 0), 10.0)])
    nuc2 = fn.NuclearSite("Ni0", gamma_MHz_per_T=10.0, couplings=[(0, (0, 0), 10.0)])
    wtb1 = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2)

    kern_s = fp.hubbard_kernel([0], U=-2.6)
    scan_s = sn.scan_superconducting_temperature_evolution(
        wtb1, kern_s, [0.18, 0.15, 0.04], nuclei=[nuc1], nk=28, density=0.85,
        pairing_source="bare", calibrate_to_kT_inst=0.20, eta_nmr=0.08, seed=seed,
    )
    kern_d = fp.with_intersite_terms(
        fp.hubbard_kernel([0], U=0.0),
        exchange_bonds=[(0, 0, (1, 0), 1.0), (0, 0, (0, 1), 1.0)],
        exchange_origin="independent_exchange",
    )
    scan_d = sn.scan_superconducting_temperature_evolution(
        wtb1, kern_d, [0.18, 0.15], nuclei=[nuc1], nk=28, density=0.85,
        pairing_source="bare", calibrate_to_kT_inst=0.20, eta_nmr=0.08, seed=seed,
    )
    wtb_bi = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=1.2)
    kern_spm = fp.with_intersite_terms(
        fp.hubbard_kernel([0, 1], U=0.0),
        exchange_bonds=[(0, 1, (0, 0), 1.0)],
        exchange_origin="independent_exchange",
    )
    scan_spm = sn.scan_superconducting_temperature_evolution(
        wtb_bi, kern_spm, [0.18, 0.15], nuclei=[nuc2], nk=28, density=1.7,
        pairing_source="bare", calibrate_to_kT_inst=0.20, eta_nmr=0.08, seed=seed,
    )
    hs_s = float(scan_s["hebel_slichter_peak_ratio"])
    hs_d = float(scan_d["hebel_slichter_peak_ratio"])
    hs_spm = float(scan_spm["hebel_slichter_peak_ratio"])
    yosida_lo = float(scan_s["points"][0]["nmr"][0]["yosida_knight_ratio"])

    # 4. Peierls superfluid stiffness J_s^{xx} vs 5-point twisted-phase grand-potential 2nd derivative
    #    and Coulomb-backflow electronic Raman constant-vertex gauge-invariance check
    stiff_res = sn.compute_superfluid_stiffness(bdg_c)
    js_xx = float(stiff_res.phase_stiffness_tensor[0, 0])
    dq_tw = 2.0e-3
    tb_tw = fp._TightBindingData.from_wannier(wtb2, shift_fermi=True)
    kf_tw = fp._mesh_k(10, 10)
    eye_tw = np.eye(2, dtype=np.complex128)[None, :, :]
    dk_tw = bdg_c.delta_k.reshape(-1, 2, 2)

    def _twisted_grand_pot(q_shift: float) -> float:
        dq_frac = np.array([q_shift / (2.0 * math.pi), 0.0], dtype=np.float64)
        hp = tb_tw.bloch(kf_tw + 0.5 * dq_frac) - bdg_c.mu * eye_tw
        hm = tb_tw.bloch(-kf_tw + 0.5 * dq_frac) - bdg_c.mu * eye_tw
        hb = np.empty((kf_tw.shape[0], 4, 4), dtype=np.complex128)
        hb[:, :2, :2] = hp
        hb[:, 2:, 2:] = -np.swapaxes(hm, -1, -2)
        hb[:, :2, 2:] = dk_tw
        hb[:, 2:, :2] = np.conj(np.swapaxes(dk_tw, -1, -2))
        hb = 0.5 * (hb + np.conj(np.swapaxes(hb, -1, -2)))
        ev = np.linalg.eigvalsh(hb)
        return float(-bdg_c.kT * np.sum(np.logaddexp(0.0, -ev / bdg_c.kT)) / kf_tw.shape[0])

    om_m2, om_m1, om_0, om_p1, om_p2 = (
        _twisted_grand_pot(-2.0 * dq_tw),
        _twisted_grand_pot(-dq_tw),
        _twisted_grand_pot(0.0),
        _twisted_grand_pot(dq_tw),
        _twisted_grand_pot(2.0 * dq_tw),
    )
    js_fd = (-om_p2 + 16.0 * om_p1 - 30.0 * om_0 + 16.0 * om_m1 - om_m2) / (12.0 * dq_tw * dq_tw)
    stiff_err = abs(js_xx - js_fd)

    raman_res = sn.compute_superconducting_electronic_raman(
        bdg_c,
        channels=("A1g", "const"),
        omega_max=1.0,
        n_omega=41,
        eta=0.06,
        custom_vertices={"const": np.broadcast_to(np.eye(2, dtype=np.complex128), (10, 10, 2, 2)).copy()},
    )
    raman_const_err = float(worst(np.abs(raman_res.chi_imag_screened["const"])))
    raman_scale = float(worst(1.0e-3, np.abs(raman_res.chi_imag_unscreened["A1g"])))

    disc = worst(delta0_err, cpp_py_err, bcs_rel_err, yosida_lo, stiff_err, raman_const_err)
    tol = 4.0e-2
    nambu_checks = (
        CheckRecord("nambu_delta0_vs_paramagnetic_rpa_nmr", delta0_err, 1.0e-11, "independent_implementation",
                    delta0_scale, subject=("superconducting_nambu",), against=("fluctuation_pairing", "fluctuation_nmr"),
                    reference="paramagnetic bare X0 and spin spectral slope Y0 at Delta=0", exact_reference="free_fermion"),
        CheckRecord("nambu_cpp_vs_python_bilayer_spm", cpp_py_err, 1.0e-11, "independent_implementation",
                    cpp_py_scale, subject=("superconducting_nambu",), against=("superconducting_nambu",),
                    reference="pure-Python Nambu-Gor'kov susceptibility"),
        CheckRecord("nonlinear_eliashberg_universal_bcs_ratio", bcs_rel_err, tol, "analytic", 1.0,
                    subject=("superconducting_nambu",), reference="weak-coupling BCS 2 Delta_0 / k_B T_c = 2 pi / e^gamma"),
        CheckRecord("peierls_superfluid_stiffness_vs_twisted_fd", stiff_err, 1.0e-8, "independent_implementation",
                    abs(js_fd), subject=("superconducting_nambu",), against=("inline_lattice_sum",),
                    reference="5-point twisted-phase grand-potential 2nd derivative d^2 Omega / dq^2", exact_reference="free_fermion"),
        CheckRecord("raman_constant_vertex_backflow_screening", raman_const_err, 1.0e-11, "analytic",
                    raman_scale, subject=("superconducting_nambu",),
                    reference="particle-number conservation: constant Raman vertex screens identically to zero"),
    )
    ok = bool(
        within(delta0_err, 1.0e-11)
        and within(cpp_py_err, 1.0e-11)
        and within(bcs_rel_err, tol)
        and within(yosida_lo, 5.0e-3)
        and within(stiff_err, 1.0e-8)
        and within(raman_const_err, 1.0e-11)
        and hs_s > 1.20
        and hs_d < 1.05
        and hs_spm < 1.08
        and all(c.passed for c in nambu_checks)
    )
    return CrossCheckItem(
        suite="superconducting_nambu",
        title="Superconducting Nambu-BdG & Nonlinear Eliashberg (BCS Ratio, Delta=0 Parity, Peierls Stiffness, Screened Raman & Hebel-Slichter)",
        methods_compared=("C++20_Nambu_BdG_Gorkov", "Pure_Python_Nambu", "Paramagnetic_RPA_NMR", "Nonlinear_Eliashberg_BCS"),
        metric_name="max(|Δ_0|, |Δ_cpp-py|, |Δ_BCS|/3.528, Yosida_lowT, |ΔJ_s|, |χ''_const|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=ok,
        elapsed_s=time.perf_counter() - t0,
        checks=nambu_checks,
        details={
            "delta0_parity_err": delta0_err,
            "cpp_py_err": cpp_py_err,
            "eliashberg_2Delta0_over_kBTc": bcs_ratio,
            "bcs_rel_err": bcs_rel_err,
            "yosida_low_T": yosida_lo,
            "peierls_js_xx": js_xx,
            "peierls_js_fd_err": stiff_err,
            "raman_const_screened_err": raman_const_err,
            "hebel_slichter_s_pp": hs_s,
            "hebel_slichter_d_x2y2": hs_d,
            "hebel_slichter_bilayer_s_pm": hs_spm,
        },
    )


_SUITE_REGISTRY: Dict[str, Tuple[str, Callable[[int], CrossCheckItem]]] = {
    "kitaev_representations": ("2D Kitaev 4-way representation parity (ED / Majorana / Z2 flux / CAMPS)", _suite_kitaev_representations),
    "stabilizer_toric_code": ("2D Toric Code Pauli stabilizer vs statevector ED vs chi=1 CAMPS", _suite_stabilizer_vs_statevector),
    "spin1_aklt_spt": ("Spin-1 AKLT analytical MPS (-2/3) vs U(1) ED vs Spin-1 DMRG", _suite_spin1_haldane_aklt),
    "fermion_kondo_camps": ("Canonical Fermion & Kondo sector ED vs 12-coset & Hybrid CAMPS", _suite_fermion_and_kondo),
    "finite_t_four_way": ("Finite-T 4-way: Jordan-Wigner vs Full Gibbs vs U(1) Sectors vs TFD Purification", _suite_finite_t_four_way),
    "dynamics_barthel_vs_lehmann": ("Off-diagonal 3x3 S(q,w;T) & Moriya 1/T1: Exact Lehmann vs Barthel TFD", _suite_dynamics_and_nmr_t1),
    "cef_downfolding_multilevel": ("2-site Fock downfolding vs Rau-Lee-Kee & Multi-level CEF Exact vs Purification", _suite_cef_downfolding_and_multilevel),
    "impurity_and_dmft": ("Finite-T->0 Sector SIAM vs T=0 Lanczos, U=0 G(iw_n) & Bethe ED-DMFT", _suite_impurity_and_dmft_limits),
    "plateaus_lswt_classical": ("Bernu-12 1-magnon ED vs Colpa LSWT, SS dimer CAMPS & Fisher vs Classical MC", _suite_plateaus_lswt_and_classical),
    "spin_ice_cmc_and_ewald": ("1x1x1 2^16 Exact vs Loop/BKL Spin-Ice CMC & 3D Ewald (N=1/3) vs Sphere Cutoff", _suite_spin_ice_cmc_and_ewald),
    "thermal_hall_and_bec_qcp": ("Colpa c2 Berry vs 1-Magnon Bloch, Triplon vs ED, Ward & BEC LSWT", _suite_thermal_hall_and_bec_qcp),
    "disorder_sdrg_stretched_nmr": ("1D Log-SDRG vs 4-Spin ED, Quenched NMR Sum Rule & Johnston beta=1/2", _suite_disorder_sdrg_and_stretched_nmr),
    "abinitio_wannier_gipaw_covariance": ("Wannier90 -> 3x3 J_ij vs RLK, Local SO(3)^N Spin-Frame Covariance & GIPAW EFG PAS Identity", _suite_abinitio_wannier_gipaw_covariance),
    "automatic_symmetry_reduction": ("SU(2) Wigner-Eckart, Tilted U(1)_n & Coupled Spin-Space Irreps vs Unreduced Full-Space ED", _suite_automatic_symmetry_reduction),
    "fluctuation_pairing_rpa": ("Multi-orbital RPA k-space vs real-space torus vs scalar formula & FS gap-equation d-wave benchmark", _suite_fluctuation_pairing_rpa),
    "tpq_and_zero_t_mps_dynamics": ("cTPQ/mTPQ tangent Kubo & real-time S(q,w) vs Exact Gibbs/Lehmann + T=0 Lanczos ED vs CAMPS Chebyshev-MPS vs TDVP2", _suite_tpq_and_zero_t_mps_dynamics),
    "analytic_continuation_spectroscopy": ("Nevanlinna/Pick vs Bryan-MaxEnt vs Pade vs Exact Lehmann SIAM & Real-Frequency FLEX ARPES/Optical", _suite_analytic_continuation_spectroscopy),
    "rixs_and_magnetic_raman": ("2D Kitaev Majorana BdG vs Spin ED Loudon-Fleury Raman, Knolle Isotropy & Kramers-Heisenberg vs UCL RIXS", _suite_rixs_and_magnetic_raman),
    "broken_symmetry_sdw_rpa": ("Broken-symmetry SDW HF + Generalized RPA Ward-Takahashi Goldstone, Ku-Berlijn-Lee Unfolding & 2Px2P FD Response", _suite_broken_symmetry_sdw_rpa),
    "sse_qmc": ("Sign-problem-free Directed-Loop SSE QMC vs Exact Gibbs, Twisted-BC Spin Stiffness & Lehmann Matsubara/MaxEnt", _suite_directed_loop_sse_qmc),
    "tj_lattice_and_sw_limit": ("No-double-occupancy d=3 t-J (+3-site) Combinadic ED vs Graded FSA-DMRG, Hubbard O((t/U)^2) SW Limit, Mott 2x Transfer & TFD", _suite_tj_lattice_and_sw_limit),
    "purification_2d_rcm_and_tj": ("2D RCM + FSA-Compressed Hybrid-TDVP Purification (Frustrated Spin 3x3 Kubo & Canonical-N_e Doped t-J 4-Point Pairing vs Exact Gibbs)", _suite_purification_2d_rcm_and_tj),
    "superconducting_nambu": ("Superconducting Nambu-BdG & Nonlinear Eliashberg (BCS Ratio, Delta=0 Parity, Yosida & s++/d/s+- Hebel-Slichter)", _suite_superconducting_nambu),
}

_SUITE_ALIASES: Dict[str, str] = {
    "kitaev": "kitaev_representations",
    "toric": "stabilizer_toric_code",
    "stabilizer": "stabilizer_toric_code",
    "spin1": "spin1_aklt_spt",
    "aklt": "spin1_aklt_spt",
    "fermion": "fermion_kondo_camps",
    "kondo": "fermion_kondo_camps",
    "thermo": "finite_t_four_way",
    "finite_t": "finite_t_four_way",
    "dynamics": "dynamics_barthel_vs_lehmann",
    "t1": "dynamics_barthel_vs_lehmann",
    "cef": "cef_downfolding_multilevel",
    "downfolding": "cef_downfolding_multilevel",
    "impurity": "impurity_and_dmft",
    "dmft": "impurity_and_dmft",
    "plateaus": "plateaus_lswt_classical",
    "lswt": "plateaus_lswt_classical",
    "classical": "plateaus_lswt_classical",
    "spin_ice": "spin_ice_cmc_and_ewald",
    "ewald": "spin_ice_cmc_and_ewald",
    "thermal_hall": "thermal_hall_and_bec_qcp",
    "bec": "thermal_hall_and_bec_qcp",
    "disorder": "disorder_sdrg_stretched_nmr",
    "sdrg": "disorder_sdrg_stretched_nmr",
    "abinitio": "abinitio_wannier_gipaw_covariance",
    "gipaw": "abinitio_wannier_gipaw_covariance",
    "wannier": "abinitio_wannier_gipaw_covariance",
    "symmetry": "automatic_symmetry_reduction",
    "irrep": "automatic_symmetry_reduction",
    "su2": "automatic_symmetry_reduction",
    "rpa": "fluctuation_pairing_rpa",
    "pairing": "fluctuation_pairing_rpa",
    "tpq": "tpq_and_zero_t_mps_dynamics",
    "ctpq": "tpq_and_zero_t_mps_dynamics",
    "mtpq": "tpq_and_zero_t_mps_dynamics",
    "mps_dynamics": "tpq_and_zero_t_mps_dynamics",
    "continuation": "analytic_continuation_spectroscopy",
    "arpes": "analytic_continuation_spectroscopy",
    "maxent": "analytic_continuation_spectroscopy",
    "nevanlinna": "analytic_continuation_spectroscopy",
    "pade": "analytic_continuation_spectroscopy",
    "rixs": "rixs_and_magnetic_raman",
    "raman": "rixs_and_magnetic_raman",
    "sdw": "broken_symmetry_sdw_rpa",
    "goldstone": "broken_symmetry_sdw_rpa",
    "broken_symmetry": "broken_symmetry_sdw_rpa",
    "sse": "sse_qmc",
    "directed_loop": "sse_qmc",
    "tj": "tj_lattice_and_sw_limit",
    "t_j": "tj_lattice_and_sw_limit",
    "tj_lattice": "tj_lattice_and_sw_limit",
    "purification_2d": "purification_2d_rcm_and_tj",
    "tdvp_2d": "purification_2d_rcm_and_tj",
    "tj_purification": "purification_2d_rcm_and_tj",
    "nambu": "superconducting_nambu",
    "sc_nambu": "superconducting_nambu",
    "hebel_slichter": "superconducting_nambu",
}


def list_cross_check_suites() -> List[Dict[str, str]]:
    """Lists all 23 built-in multi-method verification suites and their descriptions."""
    return [
        {"suite": k, "description": desc}
        for k, (desc, _) in _SUITE_REGISTRY.items()
    ]


def verify_cross_methods(
    suites: str | Sequence[str] = "all",
    *,
    seed: int = 42,
    raise_on_failure: bool = False,
) -> CrossCheckSuiteReport:
    """
    Executes Equipoise's canonical multi-method cross-verification suites (`suites="all"` runs all 23
    domains; pass a comma-separated string or list such as `suites="kitaev,thermo,symmetry,rixs,sdw,sse,tj,purification_2d,nambu"` for a subset).
    """
    t0 = time.perf_counter()
    if isinstance(suites, str):
        raw_tokens = [tok.strip().lower() for tok in suites.split(",") if tok.strip()]
    else:
        raw_tokens = [str(tok).strip().lower() for tok in suites if str(tok).strip()]

    if not raw_tokens or raw_tokens == ["all"]:
        selected_keys = list(_SUITE_REGISTRY.keys())
    else:
        selected_keys = []
        for tok in raw_tokens:
            if tok == "all":
                selected_keys = list(_SUITE_REGISTRY.keys())
                break
            resolved = _SUITE_ALIASES.get(tok, tok)
            if resolved not in _SUITE_REGISTRY:
                valid = ", ".join(list(_SUITE_REGISTRY.keys()) + sorted(_SUITE_ALIASES.keys()))
                raise ValueError(f"Unknown cross-check suite {tok!r}. Valid suites/aliases: {valid}")
            if resolved not in selected_keys:
                selected_keys.append(resolved)

    items: List[CrossCheckItem] = []
    for sk in selected_keys:
        _, fn = _SUITE_REGISTRY[sk]
        items.append(fn(int(seed)))

    report = CrossCheckSuiteReport(items=items, total_elapsed_s=time.perf_counter() - t0)
    if raise_on_failure and not report.all_passed:
        failed = [it.suite for it in items if not it.passed]
        raise AssertionError(f"Cross-method verification failed in suites {failed}:\n{report.format_table()}")
    return report
