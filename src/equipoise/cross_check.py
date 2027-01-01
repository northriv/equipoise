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
import warnings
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
    _DefaultFloat,
    _spec_active_local_fields,
    analyze_model,
    compare_solvers,
    run_experiment,
)
from .lswt import LinearSpinWaveModel
from .metts import run_metts_thermodynamics
from .multiplet_lattice import LocalMultipletExpansion
from .plateaus import solve_magnetization_plateaus
from .purification import (
    _extract_purification_hamiltonian,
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
from .thermo_dynamics import _compute_si_moriya_nmr_t1, _EnergyScales, run_finite_t_spin_dynamics
from .tpq import run_tpq_thermodynamics
from .units import KB_MEV_PER_K, R_GAS_J_PER_MOL_K, coupling_unit, energy_to_mev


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
# ref: S. R. White & D. A. Huse, Phys. Rev. B 48, 3844 (1993), as quoted by U. Schollwoeck, Rev. Mod. Phys. 77, 259
#      (2005), Sec. I and Table I (arXiv:cond-mat/0409292): S = 1 Heisenberg chain, ground energy per site
#      E0 = -1.401484038971(4) J (Haldane gap 0.41050(2) J, correlation length 6.03(2)).
WHITE_HUSE1993_SPIN1_E0_PER_SITE = -1.401484038971
# ref: T. Miyake & H. Akai, J. Phys. Soc. Jpn. 87, 041009 (2018), Table I (arXiv:1801.03455): the first Stevens
#      factor alpha_J of the trivalent rare-earth Hund ground multiplets, in the printed factorized form.
MIYAKE_AKAI2018_STEVENS_ALPHA_J = {
    "Ce3+": -2 / (5 * 7), "Pr3+": -(2**2) * 13 / (3**2 * 5**2 * 11), "Nd3+": -7 / (3**2 * 11**2),
    "Pm3+": 2 * 7 / (3 * 5 * 11**2), "Sm3+": 13 / (3**2 * 5 * 7), "Tb3+": -1 / (3**2 * 11),
    "Dy3+": -2 / (3**2 * 5 * 7), "Ho3+": -1 / (2 * 3**2 * 5**2), "Er3+": 2**2 / (3**2 * 5**2 * 7),
    "Tm3+": 1 / (3**2 * 11), "Yb3+": 2 / (3**2 * 7),
}
# ref: P. Stasiak & M. J. P. Gingras, Phys. Rev. B 78, 224412 (2008), Table III (arXiv:0809.0059):
#      (alpha_J, beta_J, gamma_J) of Tb3+, Dy3+ and Ho3+, in the printed factorized form.
STASIAK_GINGRAS2008_STEVENS_TB_DY_HO = {
    "Tb3+": (-1 / (3**2 * 11), 2 / (3**3 * 5 * 11**2), -1 / (3**4 * 7 * 11**2 * 13)),
    "Dy3+": (-2 / (3**2 * 5 * 7), -(2**3) / (3**3 * 5 * 7 * 11 * 13), 2**2 / (3**3 * 7 * 11**2 * 13**2)),
    "Ho3+": (-1 / (2 * 3**2 * 5**2), -1 / (2 * 3 * 5 * 7 * 11 * 13), -5 / (3**3 * 7 * 11**2 * 13**2)),
}


def _kitaev_vortex_free_e0_per_cell(l_torus: int, *, jz: float = 1.0) -> float:
    """Vortex-free ground energy per unit cell on an `l x l` torus (Jx = Jy = 1), lowest of the four boundary twists."""
    m = KitaevHoneycombModel(int(l_torus), int(l_torus), jx=1.0, jy=1.0, jz=float(jz))
    twists = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    energies = np.array([m.projected_sector_ground_energy(m.uniform_flux_bonds(tw)) for tw in twists], dtype=np.float64)
    return float(np.min(energies)) / float(l_torus * l_torus)


def _kitaev_bott_index(model: KitaevHoneycombModel, u_vec: np.ndarray) -> float:
    """
    Real-space Bott index of the occupied (negative-energy) Majorana modes of `i K(u)` on the `l1 x l2` torus
    (Loring-Hastings): `(1/2pi) Im Tr log(U V U^dag V^dag)` with `U, V = exp(2 pi i r_{1,2} / l_{1,2})` projected on
    the occupied modes. No Bloch transform and no Berry curvature; returned unrounded.
    """
    ev, vs = np.linalg.eigh(1j * model.majorana_matrix(u_vec))
    occ = vs[:, ev < 0.0]
    cell = np.arange(model.P) // 2
    u_diag = np.exp(2j * math.pi * (cell // model.l2) / model.l1)
    v_diag = np.exp(2j * math.pi * (cell % model.l2) / model.l2)
    up = occ.conj().T @ (u_diag[:, None] * occ)
    vp = occ.conj().T @ (v_diag[:, None] * occ)
    lam = np.linalg.eigvals(up @ vp @ up.conj().T @ vp.conj().T)
    return float(np.sum(np.angle(lam)) / (2.0 * math.pi))


def _stevens_factor_literature_errors() -> Tuple[float, float]:
    """
    Largest relative error of the Wigner-Eckart Stevens factors of `RareEarthJMultipletCEF` against the published
    tables: `alpha_J` of the eleven trivalent ions Ce..Yb with L > 0 and J > 0, and `(alpha_J, beta_J, gamma_J)` of
    Tb, Dy and Ho.
    """
    from .single_ion import RareEarthJMultipletCEF

    alpha_err = [abs(RareEarthJMultipletCEF(ion).alpha_J - a) / abs(a) for ion, a in MIYAKE_AKAI2018_STEVENS_ALPHA_J.items()]
    abc_err = []
    for ion, ref in STASIAK_GINGRAS2008_STEVENS_TB_DY_HO.items():
        m = RareEarthJMultipletCEF(ion)
        abc_err.extend(abs(v - r) / abs(r) for v, r in zip((m.alpha_J, m.beta_J, m.gamma_J), ref))
    return float(worst(*alpha_err)), float(worst(*abc_err))


class _EnumeratingRng:
    """
    Stand-in for `np.random.Generator.integers` that replays one branch of the sampler's random draws: call
    `c` returns the `script[c]`-th of its `(high - low) ** size` possible outcomes (mixed radix, first entry
    fastest). `radices` records the number of outcomes of every call, so all branches can be walked in turn.
    `distort(low, high, values)` lets a negative control bend the draws.
    """

    def __init__(self, script: Sequence[int], distort: Callable[[int, int, np.ndarray], np.ndarray] | None = None):
        self.script = list(script)
        self.radices: List[int] = []
        self.distort = distort

    def integers(self, low: int, high: int, size: int | None = None, dtype: Any = np.int64) -> Any:
        n_draw = 1 if size is None else int(size)
        base = int(high) - int(low)
        c = len(self.radices)
        idx = self.script[c] if c < len(self.script) else 0
        self.radices.append(base**n_draw)
        vals = np.array([(idx // base**i) % base + int(low) for i in range(n_draw)], dtype=np.int64)
        if self.distort is not None:
            vals = np.asarray(self.distort(int(low), int(high), vals), dtype=np.int64)
        out = vals.astype(dtype)
        return out if size is not None else out[0]


def _clifford_sampler_exhaustive(
    num_qubits: int = 2, *, distort: Callable[[int, int, np.ndarray], np.ndarray] | None = None
) -> Dict[str, float]:
    """
    Walks every branch of the random draws of `SymplecticCliffordSimulator.sample_clifford_circuit` on
    `num_qubits` (= 1 data + ancillas) qubits and tabulates (i) the symplectic matrix each branch builds, from the
    definition of a transvection `v -> v + <v, h> h`, and (ii) the state `C |0...0>` that `encode_with_ancillas`
    prepares. For an exact uniform sampler the symplectic part is a bijection onto `Sp(2n, F_2)` and the states are
    uniform over all `2^n prod_{k=1}^{n} (2^k + 1)` stabilizer states (the Clifford group acts transitively on them).
    """
    from .clifford import SymplecticCliffordSimulator

    n = int(num_qubits)
    sim = SymplecticCliffordSimulator(num_data=1, num_syndrome=n - 1)
    data = sim.computational_basis_tableau([0])
    omega = np.zeros((2 * n, 2 * n), dtype=np.int64)
    omega[:n, n:] = np.eye(n, dtype=np.int64)
    omega[n:, :n] = np.eye(n, dtype=np.int64)

    states: Dict[bytes, int] = {}
    sympl: Dict[bytes, int] = {}
    n_not_symplectic = 0
    n_branches = 0
    script: List[int] = []
    while True:
        rng = _EnumeratingRng(script, distort)
        circuit = sim.sample_clifford_circuit(rng)
        radices = rng.radices
        if len(script) != len(radices):
            script = script + [0] * (len(radices) - len(script))
        out = sim.encode_with_ancillas(data, circuit)
        states[out.tobytes()] = states.get(out.tobytes(), 0) + 1
        if script[0] == 0:  # the symplectic part does not depend on the first draw (the Pauli layer)
            m_rows = np.eye(2 * n, dtype=np.uint8)
            for h in circuit[1]:
                ips = ((m_rows[:, :n].astype(np.int64) @ h[n:]) + (m_rows[:, n:].astype(np.int64) @ h[:n])) & 1
                m_rows[ips == 1] ^= h[None, :]
            n_not_symplectic += int(np.any(((m_rows.astype(np.int64) @ omega @ m_rows.T.astype(np.int64)) & 1) != omega))
            sympl[m_rows.tobytes()] = sympl.get(m_rows.tobytes(), 0) + 1
        n_branches += 1
        pos = len(script) - 1  # odometer over the mixed-radix branch index, last call fastest
        while pos >= 0 and script[pos] + 1 >= radices[pos]:
            script[pos] = 0
            pos -= 1
        if pos < 0:
            break
        script[pos] += 1
        script = script[: pos + 1]

    n_states_exact = 2**n * math.prod(2**k + 1 for k in range(1, n + 1))
    # analytic: |Sp(2n, F_2)| = 2^{n^2} prod_{k=1}^{n} (4^k - 1).
    sp_order = 2 ** (n * n) * math.prod(4**k - 1 for k in range(1, n + 1))
    counts = np.array(list(states.values()), dtype=np.float64)
    p_uniform = 1.0 / float(n_states_exact)
    n_missing = n_states_exact - len(states) if len(states) < n_states_exact else 0
    tv = 0.5 * (float(np.sum(np.abs(counts / n_branches - p_uniform))) + p_uniform * n_missing)
    return {
        "num_branches": float(n_branches),
        "num_states": float(len(states)),
        "num_states_exact": float(n_states_exact),
        "state_tv_distance": tv,
        "num_symplectic_distinct": float(len(sympl)),
        "sp_order": float(sp_order),
        "num_not_symplectic": float(n_not_symplectic),
        "symplectic_coverage_err": abs(len(sympl) - sp_order) / float(sp_order) + n_not_symplectic / float(sp_order),
    }


def _spin1_kennedy_chain_energy(n_bulk: int, *, jz: float = 1.0, chi_max: int = 32, n_sweeps: int = 4) -> float:
    """
    DMRG ground energy of an open S = 1 Heisenberg chain of `n_bulk` sites with an S = 1/2 spin coupled (J = 1) at
    each end (Kennedy's construction, which screens the S = 1/2 edge states). `jz` scales the S^z S^z term.
    """
    from .spin1 import LocalHilbertSpace, LocalOperatorMPO, run_local_dmrg_mps

    spaces = [LocalHilbertSpace.spin_s(1)] + [LocalHilbertSpace.spin_s(2)] * int(n_bulk) + [LocalHilbertSpace.spin_s(1)]

    def bond(a: Any, b: Any) -> np.ndarray:
        return (np.kron(a.op("Sx"), b.op("Sx")) + np.kron(a.op("Sy"), b.op("Sy"))
                + float(jz) * np.kron(a.op("Sz"), b.op("Sz")))

    mpo = LocalOperatorMPO.build(spaces, {}, [(i, i + 1, bond(spaces[i], spaces[i + 1])) for i in range(len(spaces) - 1)])
    r = run_local_dmrg_mps(mpo, chi_max=chi_max, n_sweeps=n_sweeps, n_random_trials=1, compute_variance=False)
    return float(r["energy"])


def _spin1_bulk_e0_from_kennedy_chains(*, jz: float = 1.0) -> Tuple[float, float]:
    """
    Bulk energy per site from the energy differences of Kennedy chains: `e(12, 16) = (E_16 - E_12) / 4`. The
    end corrections decay exponentially with length, so the last step `|e(12, 16) - e(8, 12)|` bounds the remaining
    error of `e(12, 16)` (returned as its error bar).
    """
    e8, e12, e16 = (_spin1_kennedy_chain_energy(n, jz=jz) for n in (8, 12, 16))
    e_8_12, e_12_16 = (e12 - e8) / 4.0, (e16 - e12) / 4.0
    return e_12_16, abs(e_12_16 - e_8_12)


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


def _run_tj_solver(sp: SpinModelSpec, temps: np.ndarray, **options: Any) -> Tuple[Any, bool]:
    """
    `run_tj_thermodynamics`, and whether its susceptibility is that of the moments. `M_z = sum_b g_zb S_b`: if the z row of the g
    tensor has in-plane entries, a method that knows only the response of `S^z` gives the energies, but no susceptibility in a field.
    """
    from .tj_model import run_tj_thermodynamics

    try:
        return run_tj_thermodynamics(sp, temps, **options), True
    except SolverRefusalError:
        if not np.any(sp.moment_g_tensor()[2, :2]):
            raise
        return run_tj_thermodynamics(sp, temps, g_z=1.0, **options), False


def _is_pure_open_xx_chain(sp: SpinModelSpec) -> Tuple[bool, float, int]:
    if sp.family != "heisenberg_xyz_chain" or str(sp.bc_x) != "open" or sp.vacancy_sites:
        return False, 0.0, 0
    if np.any(np.abs(np.asarray(sp.resolved_b_cubic(), dtype=np.float64)) > 1.0e-12):  # the sum of all inputs of the field
        return False, 0.0, 0
    if any(abs(float(x or 0.0)) > 1.0e-12 for x in (sp.Dm or ())):
        return False, 0.0, 0
    if _spec_active_local_fields(sp) is not None:
        return False, 0.0, 0
    jx = float(sp.J if sp.Jx is None else sp.Jx)
    jy = float(sp.J if sp.Jy is None else sp.Jy)
    jz = float(sp.J if sp.Jz is None else sp.Jz)
    if abs(jx - jy) <= 1.0e-12 and abs(jz) <= 1.0e-12 and abs(jx) > 1.0e-12:
        return True, jx * energy_to_mev(1.0, coupling_unit(sp)), int(sp.resolved_n_sites())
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
    energy_tol_meV: float | None = None,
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
        if sp.family == "kitaev_honeycomb" and is_2d_torus and not sp.vacancy_sites:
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
    e_unit = coupling_unit(sp)
    e_scale = energy_to_mev(1.0, e_unit)

    for s_name in cand_list:
        ts0 = time.perf_counter()
        try:
            if s_name == "free_xx_exact":
                if not is_xx:
                    msg_xx = "free_xx_exact requires an open zero-field 1D XX chain (Jx == Jy, Jz == 0) without Dm and vacancy_sites."
                    raise SolverRefusalError(msg_xx, {"requested_solver": s_name, "eligible": False, "reason": msg_xx})
                g_row = sp.moment_g_tensor()[2]
                rx = exact_xx_open_chain_thermodynamics(n_xx, temps, J_meV=j_xx_mev, g_zz=float(g_row[2]))
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": True,
                    "u_meV": np.asarray(rx["internal_energy_per_site_meV"], dtype=np.float64).tolist(),
                    "cv_J_mol_K": np.asarray(rx["specific_heat_J_per_mol_K"], dtype=np.float64).tolist(),
                    "s_J_mol_K": np.asarray(rx["entropy_J_per_mol_K"], dtype=np.float64).tolist(),
                    "chi_zz_emu_per_mol": (
                        np.asarray(rx["chi_zz_emu_per_mol"], dtype=np.float64).tolist()
                        if compute_susceptibility and not np.any(g_row[:2])  # the free fermions give the response of S^z alone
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
                    tj_ens = str(sp.metadata.get("ensemble", "canonical_n")) if isinstance(sp.metadata, Mapping) else "canonical_n"
                    rtj, has_chi = _run_tj_solver(sp, temps, method="exact_gibbs", ensemble=tj_ens, energy_scale_meV=e_scale)
                    runs[s_name] = {
                        "eligible": True,
                        "is_exact": True,
                        "ensemble": rtj.ensemble,
                        "symmetry_kind": "u1_n_and_u1_sz_gutzwiller_d3",
                        "num_sectors": ((int(n_dof) + 1) * (int(n_dof) + 2)) // 2,
                        "u_meV": rtj.internal_energy_per_site_meV.tolist(),
                        "cv_J_mol_K": rtj.specific_heat_J_per_mol_K.tolist(),
                        "s_J_mol_K": (
                            rtj.entropy_J_per_mol_K.tolist()
                            if rtj.entropy_J_per_mol_K is not None
                            else None
                        ),
                        "chi_zz_emu_per_mol": (
                            rtj.chi_spin_zz_emu_per_mol.tolist() if compute_susceptibility and has_chi else None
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
                if sp.vacancy_sites:
                    msg_vac = f"{s_name} knows only the complete honeycomb lattice; vacancy_sites is not supported."
                    raise SolverRefusalError(msg_vac, {"requested_solver": s_name, "eligible": False, "reason": msg_vac})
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
                if getattr(sp, "is_tj_lattice", False):
                    tj_ens = str(sp.metadata.get("ensemble", "canonical_n")) if isinstance(sp.metadata, Mapping) else "canonical_n"
                    rp_tj, has_chi = _run_tj_solver(
                        sp,
                        temps,
                        method="purification",
                        ensemble=tj_ens,
                        chi_max=(72 if int(chi_max) < 72 else int(chi_max)),
                        energy_scale_meV=e_scale,
                    )
                    runs[s_name] = {
                        "eligible": True,
                        "is_exact": False,
                        "ensemble": rp_tj.ensemble,
                        "converged": bool(getattr(rp_tj, "converged", True)),
                        "warnings": list(getattr(rp_tj, "warnings", ()) or ()),
                        "u_meV": rp_tj.internal_energy_per_site_meV.tolist(),
                        "cv_J_mol_K": rp_tj.specific_heat_J_per_mol_K.tolist(),
                        "s_J_mol_K": (
                            rp_tj.entropy_J_per_mol_K.tolist()
                            if rp_tj.entropy_J_per_mol_K is not None
                            else None
                        ),
                        "chi_zz_emu_per_mol": (
                            rp_tj.chi_spin_zz_emu_per_mol.tolist() if compute_susceptibility and has_chi else None
                        ),
                        "elapsed_s": time.perf_counter() - ts0,
                    }
                    continue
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
                    "converged": bool(getattr(rp, "converged", True)),
                    "warnings": list(getattr(rp, "warnings", ()) or ()),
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
                    "u_err_meV": rft.internal_energy_err_meV.tolist(),
                    "cv_J_mol_K": rft.specific_heat_J_per_mol_K.tolist(),
                    "s_J_mol_K": rft.entropy_J_per_mol_K.tolist(),
                    "chi_zz_emu_per_mol": (
                        rft.chi_kubo_tensor_emu_per_mol[:, 2, 2].tolist() if compute_susceptibility else None
                    ),
                    "elapsed_s": time.perf_counter() - ts0,
                }

            elif s_name in ("tpq", "ctpq", "mtpq"):
                if getattr(sp, "is_tj_lattice", False):
                    tj_ens = str(sp.metadata.get("ensemble", "canonical_n")) if isinstance(sp.metadata, Mapping) else "canonical_n"
                    rtj_tpq, has_chi = _run_tj_solver(
                        sp,
                        temps,
                        method="ctpq",
                        ensemble=tj_ens,
                        energy_scale_meV=e_scale,
                        n_samples=int(tpq_samples),
                        seed=int(seed),
                    )
                    runs[s_name] = {
                        "eligible": True,
                        "is_exact": False,
                        "ensemble": rtj_tpq.ensemble,
                        "backend_used": rtj_tpq.backend_used,
                        "u_meV": rtj_tpq.internal_energy_per_site_meV.tolist(),
                        "cv_J_mol_K": rtj_tpq.specific_heat_J_per_mol_K.tolist(),
                        "s_J_mol_K": None,
                        "chi_zz_emu_per_mol": (
                            rtj_tpq.chi_spin_zz_emu_per_mol.tolist() if compute_susceptibility and has_chi else None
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
                    "u_err_meV": rtpq.internal_energy_err_meV.tolist(),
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
                metts_ens = "grand_canonical" if (getattr(sp, "is_tj_lattice", False) or sp.is_fermionic) else "canonical"
                runs[s_name] = {
                    "eligible": True,
                    "is_exact": False,
                    "ensemble": metts_ens,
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
                    n_therm=max(2000, 4 * int(qmc_therm_sweeps)),  # verification: ok (integer sweep count)
                    n_sweeps=max(32000, 10 * int(qmc_meas_sweeps)),  # verification: ok (integer sweep count)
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
    all_converged = all(
        (r.get("converged") is not False)
        for r in runs.values()
        if r.get("eligible")
    )
    # Determine effective energy tolerance (scaled to u_scale so weak couplings and huge user limits are audited).
    u_scale = 0.0
    if ref_solver is not None:
        u_scale = float(np.max(np.abs(np.asarray(runs[ref_solver]["u_meV"], dtype=np.float64))))
    if energy_tol_meV is None:
        eff_u_tol = 2.5e-2
        if math.isfinite(u_scale) and u_scale > 0.0:
            eff_u_tol = float(np.minimum(eff_u_tol, 0.05 * u_scale))
    else:
        eff_u_tol = float(energy_tol_meV)
        if math.isfinite(u_scale) and u_scale > 0.0:
            eff_u_tol = float(np.minimum(eff_u_tol, 0.25 * u_scale))

    energy_ok = True
    if ref_solver is not None:
        u_ref = np.asarray(runs[ref_solver]["u_meV"], dtype=np.float64)
        for s_name, rec in runs.items():
            if not rec.get("eligible") or s_name == ref_solver:
                continue
            u_s = np.asarray(rec["u_meV"], dtype=np.float64)
            diff_vec = np.abs(u_s - u_ref)
            du = float(np.max(diff_vec))
            # Never certify a solver whose energy is >= 50% off from exact scale (e.g. 1-sample stochastic run).
            if math.isfinite(u_scale) and u_scale > 0.0 and du >= 0.5 * u_scale:
                energy_ok = False
                continue
            if within(du, eff_u_tol):
                continue
            u_se_raw = rec.get("u_err_meV")
            if u_se_raw is not None:
                u_se = np.asarray(u_se_raw, dtype=np.float64)
                if np.all(np.isfinite(u_se)) and bool(np.all(diff_vec <= np.maximum(eff_u_tol, 4.0 * u_se))):
                    continue
            energy_ok = False
    else:
        energy_ok = within(max_du, eff_u_tol)

    all_ok = bool(eligible_cnt >= 2 and all_converged and energy_ok)
    checked = ["u"]
    if cv_tol_J_mol_K is not None:
        all_ok = all_ok and within(max_dc, float(cv_tol_J_mol_K))
        checked.append("C")
    elif ref_solver is not None and runs[ref_solver].get("is_exact"):
        c_scale = float(np.max(np.abs(np.asarray(runs[ref_solver]["cv_J_mol_K"], dtype=np.float64))))
        if math.isfinite(c_scale) and c_scale > 1.0e-6:
            all_ok = all_ok and within(max_dc, worst(0.15 * c_scale, 0.25))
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
        energy_tolerance_meV=float(eff_u_tol),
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
    t_max_meV_inv: float = _DefaultFloat(6.0),
    dt_meV_inv: float = _DefaultFloat(0.08),
    eta_broadening_meV: float = _DefaultFloat(0.28),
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
    and SI-calibrated tensorial Moriya NMR `1 / T_1(T)` with the same times, broadening and frequencies.
    The default window and step are divided by J / meV and the default broadening is multiplied by it. J is the coupling that decides
    1 / T1: the largest one in a uniform lattice, a weak one where the couplings differ (see `run_finite_t_spin_dynamics`). The default
    step is at most 0.12 / D, D being the largest distance between the levels of one site: the splitting error of the two-site gates
    shifts the phase of `C(t)` at late times, which `wightman_tol` does not forgive while the spectra are right to 1 % with 0.6 / D.
    `t1_rel_tol` is the largest relative difference of the rates; rates below a thousandth of what the whole weight would give at zero
    frequency are compared on that scale.

    The rates are for the comparison: these times are short. For the rate of a material use `run_finite_t_spin_dynamics`, whose default
    times are longer and which tells when the broadening sets the rate.
    """
    t0 = time.perf_counter()
    sp = spec if hasattr(spec, "to_extracted_purification_hamiltonian") else SpinModelSpec.of(spec)
    scales = _EnergyScales.of(_extract_purification_hamiltonian(sp, energy_scale_meV=float(energy_to_mev(1.0, coupling_unit(sp)))))
    t_max, dt, _, eta = scales.time_grid(t_max_meV_inv, dt_meV_inv, eta_broadening_meV, rate=True)
    if isinstance(dt_meV_inv, _DefaultFloat) and scales.levels > 0.0:
        dt = float(np.minimum(dt, 0.12 / scales.levels))
    common_kw = dict(
        t_max_meV_inv=float(t_max),
        dt_meV_inv=float(dt),
        eta_broadening_meV=float(eta),
        chi_cool=int(chi_cool),
        chi_dyn=int(chi_dyn),
        nmr_isotope=str(nmr_isotope),
        hyperfine_T_per_muB=float(hyperfine_T_per_muB),
        use_off_diagonal_correlations=True,
        use_cpp=bool(use_cpp),
    )
    with warnings.catch_warnings():
        if isinstance(t_max_meV_inv, _DefaultFloat) and isinstance(eta_broadening_meV, _DefaultFloat):  # not about our own times
            warnings.filterwarnings("ignore", message=r"finite-T spin dynamics: eta_broadening_meV \* t_max_meV_inv", category=UserWarning)
        res_bt = run_finite_t_spin_dynamics(spec, temperatures_K, method="barthel_tfd", **common_kw)
        res_ex = run_finite_t_spin_dynamics(
            spec, temperatures_K, method="exact_lehmann", omegas_meV=res_bt.omegas_meV, **common_kw
        )

    if res_ex.wightman_tensor_qt is not None and res_bt.wightman_tensor_qt is not None:
        w_diff = float(np.max(np.abs(res_bt.wightman_tensor_qt - res_ex.wightman_tensor_qt)))
    else:
        w_diff = float(np.max(np.abs(res_bt.wightman_qt - res_ex.wightman_qt)))

    denom_sqw = worst(1.0e-15, float(np.linalg.norm(res_ex.sqw_total)))
    sqw_rel = float(np.linalg.norm(res_bt.sqw_total - res_ex.sqw_total)) / denom_sqw

    t1_ex = np.asarray(res_ex.nmr_inv_t1_s_inv, dtype=np.float64)
    t1_bt = np.asarray(res_bt.nmr_inv_t1_s_inv, dtype=np.float64)
    # Where hardly any weight lies at zero frequency, the rate is what the end of the time window leaves of the lines far away. Below a
    # thousandth of the rate that the whole weight would give there, the difference counts relative to this thousandth.
    whole = _compute_si_moriya_nmr_t1(
        temperatures_K=res_ex.temperatures_K,
        omegas_meV=res_ex.omegas_meV,
        q_vectors=res_ex.q_vectors,
        components=("x", "y", "z"),
        wightman_qt_3=None,
        times_meV_inv=res_ex.times_meV_inv,
        eta_meV=float(eta),
        sqw_tensor_33_at_w0=res_ex.wightman_tensor_qt[..., 0] * math.sqrt(2.0 * math.pi) / float(eta),
        isotope=str(nmr_isotope),
        hyperfine_T_per_muB=float(hyperfine_T_per_muB),
        g_tensor_for_spin_obs=res_ex._resolved_g_tensor,
    )["inv_t1_s_inv"]
    t1_rel = float(np.max(np.abs(t1_bt - t1_ex) / np.maximum(np.maximum(1.0e-12, np.abs(t1_ex)), 1.0e-3 * whole)))

    ok = bool(within(w_diff, float(wightman_tol)) and within(t1_rel, float(t1_rel_tol)))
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
    # 5) Half-quantized thermal Hall conductance of the non-Abelian phase (Kitaev 2006, Sec. 8; Nasu, Yoshitake &
    #    Motome 2017): kappa_xy / T -> (nu / 2) kappa_0 / T as T -> 0. The k-space Berry-curvature value at T = 0.02
    #    (Majorana gap 0.5) against 1/2, and nu = 2 kappa_xy / kappa_0 against the real-space Bott index of the
    #    occupied Majorana modes on a 12 x 12 torus (no Bloch transform, no Berry curvature; signs compared too).
    kh = KitaevHoneycombModel(12, 12, jx=1.0, jy=0.8, jz=1.3, kappa=0.15)
    kxy_low_t = float(kh.thermal_hall_conductance([0.02], nk=61)[0])
    half_err = abs(abs(kxy_low_t) - 0.5)
    # definition: the thermal correction ~ e^{-2 Delta / T} (2 Delta / T)^2 is below 1e-18 at Delta / T = 25; 1e-8 x 1/2
    # leaves room for round-off in the Berry-curvature sum.
    half_tol = 5.0e-9
    bott = _kitaev_bott_index(kh, kh.uniform_flux_bonds())
    bott_err = abs(bott - 2.0 * kxy_low_t)
    bott_tol = 1.0e-8  # definition: round-off scale for an integer-valued index
    return CrossCheckItem(
        suite="kitaev_representations",
        title="Kitaev Honeycomb 4-Representation Equivalence (T=0, Finite-T & 2-Vison Quench), Half-Quantized Thermal Hall & 3D Hyperhoneycomb Majorana Bands",
        methods_compared=("Lanczos_ED", "Free_Majorana", "Z2_Flux_Sectors", "Spin_CAMPS", "Hyperhoneycomb_Real_vs_Bloch"),
        metric_name="max(|ΔE0/P|, |Δu_T|, |ΔS_aa(t)|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(within(disc, tol) and within(hh_spec_err, 1.0e-10 * hh_scale) and within(hh_geom_err, 0.5)
                and within(kit_lit_err, kit_lit_tol) and within(half_err, half_tol) and within(bott_err, bott_tol)),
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
                        "independent_implementation", 1.0, subject=("sectors",), against=("kitaev",),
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
            CheckRecord("thermal_hall_low_t_vs_half_quantum", half_err, half_tol, "analytic", 0.5, subject=("kitaev",),
                        reference="Kitaev, Ann. Phys. 321, 2 (2006): kappa_xy / T -> (nu / 2) pi k_B^2 / (6 hbar)",
                        note="|kappa_xy / kappa_0| at T = 0.02 (gap 0.5), Jx, Jy, Jz = 1, 0.8, 1.3, kappa = 0.15, 61 x 61 k-grid"),
            CheckRecord("thermal_hall_chern_vs_real_space_bott_index", bott_err, bott_tol, "independent_implementation",
                        1.0, subject=("kitaev",), against=("kitaev",),
                        reference="real-space Bott index of the occupied Majorana modes, 12 x 12 torus",
                        note="2 kappa_xy / kappa_0 (k-space Berry curvature) vs the Bott index, sign included",
                        exact_reference="free_fermion"),
        ),
        details={
            "gs_err_per_spin": gs_err,
            "thermo_err": fx["thermo_energy_max_abs_err"],
            "quench_err": fx["realtime_s_aa_max_abs_err"],
            "vortex_free_twist_energy_err": fx["twist_energy_abs_err"],
            "hyperhoneycomb_spectrum_err": hh_spec_err,
            "kitaev_vortex_free_e0_per_cell_36x36": kit_e_cell,
            "thermal_hall_kappa_xy_over_kappa0_T0p02": kxy_low_t,
            "bott_index_12x12": bott,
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
    # Koenig-Smolin sampler, every branch of its random draws on 2 qubits (11520 = 16 Pauli layers x 720): the
    # symplectic parts must be the 720 distinct elements of Sp(4, F_2) and C|00> must be exactly uniform over the
    # 60 two-qubit stabilizer states (total-variation distance 0, not a statistical bound).
    cl = _clifford_sampler_exhaustive(2)
    sp_missing = abs(cl["num_symplectic_distinct"] - cl["sp_order"]) + cl["num_not_symplectic"]
    sp_tol = 0.5  # definition: one missing or non-symplectic element counts 1
    tv_tol = 1.0e-12  # definition: exact counts; any non-uniform branch count moves the distance by >= 1/(2 x 11520)
    return CrossCheckItem(
        suite="stabilizer_toric_code",
        title="2D Toric Code Stabilizer Tableau vs Exact Statevector ED vs chi=1 Spin CAMPS & Exhaustive Clifford Sampler Uniformity",
        methods_compared=("Pauli_Stabilizer", "Lanczos_ED", "Spin_CAMPS", "Clifford_Sampler_Enumeration"),
        metric_name="max |ΔE0/P|",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(within(disc, tol) and within(sp_missing, sp_tol) and within(cl["state_tv_distance"], tv_tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            CheckRecord("stabilizer_tableau_e0_vs_ed", stab_err, tol, "independent_implementation", e_ref,
                        subject=("clifford", "kitaev"), against=("lab",), reference="Lanczos ED of the spin model", exact_reference="ED"),
            CheckRecord("chi1_camps_e0_vs_ed", camps_err, tol, "independent_implementation", e_ref,
                        subject=("camps",), against=("lab",), reference="Lanczos ED of the spin model", exact_reference="ED"),
            CheckRecord("clifford_sampler_covers_sp4_f2", sp_missing, sp_tol, "analytic", cl["sp_order"],
                        subject=("clifford",),
                        reference="Koenig & Smolin, J. Math. Phys. 55, 122202 (2014): |Sp(4, F_2)| = 720",
                        note="distinct symplectic matrices over all 720 branches of the draws, each checked M Omega M^T = Omega"),
            CheckRecord("clifford_sampler_state_tv_vs_uniform", cl["state_tv_distance"], tv_tol, "analytic", 1.0,
                        subject=("clifford",),
                        reference="Aaronson & Gottesman, PRA 70, 052328 (2004), Prop. 2: uniform over N = 60 two-qubit stabilizer states",
                        note="total-variation distance of C|00> over all 11520 branches; exact enumeration, no sampling error"),
        ),
        details={
            "clifford_branches": cl["num_branches"],
            "clifford_distinct_states": cl["num_states"],
            "clifford_distinct_symplectic": cl["num_symplectic_distinct"],
        },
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
    # Thermodynamic limit: bulk energy per site of the S = 1 Heisenberg chain from DMRG on Kennedy chains (S = 1/2
    # end spins), in units of its own finite-size error bar, against White & Huse (1993).
    wh_e0, wh_err = _spin1_bulk_e0_from_kennedy_chains()
    wh_z = abs(wh_e0 - WHITE_HUSE1993_SPIN1_E0_PER_SITE) / wh_err
    wh_z_tol = 1.0  # definition: for an exponentially converging sequence the last step bounds what remains
    return CrossCheckItem(
        suite="spin1_aklt_spt",
        title="Spin-1 AKLT Analytical chi=2 MPS (-2/3 per bond) vs U(1) Sector ED vs FSA-MPO DMRG, Golinelli 1994 Heisenberg Rings & White-Huse 1993 Bulk Energy",
        methods_compared=("AKLT_Exact_MPS", "U1_Sector_ED", "Spin1_DMRG", "Golinelli_1994_ED_Table", "White_Huse_1993_DMRG"),
        metric_name="max(|E_bond + 2/3|, |ΔE0/L|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(within(disc, tol) and within(worst(*lit_e_err, *lit_gap_err), lit_tol) and within(wh_z, wh_z_tol)),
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
            CheckRecord("heisenberg_bulk_e0_vs_white_huse1993", wh_z, wh_z_tol, "literature",
                        abs(WHITE_HUSE1993_SPIN1_E0_PER_SITE), subject=("spin1",), error_bar=wh_err,
                        reference="White & Huse, PRB 48, 3844 (1993): E0 = -1.401484038971(4) J per site",
                        note="(E_16 - E_12) / 4 of DMRG Kennedy chains (S = 1/2 end spins), chi = 32; "
                             "error bar = last step from (E_12 - E_8) / 4; z = |e - E0| / error bar"),
        ),
        details={"golinelli1994_e0_abs_err": lit_e_err, "golinelli1994_gap_abs_err": lit_gap_err,
                 "white_huse1993_e0_estimate": wh_e0, "white_huse1993_e0_error_bar": wh_err},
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
    # block-jackknife standard error (16 blocks of 72 samples so 5 * se < 0.10 * signal on chi_zz).
    metts_r = run_metts_thermodynamics(sp_xx, (6.0, 20.0, 60.0), chi_max=16, n_samples=1152, n_jackknife_blocks=16, seed=seed)
    # Stochastic Krylov FTLM (`method="ftlm"`) on the same chain, cross-checked against U(1)_Sz sector_exact ED.
    ftlm_r = run_ftlm_thermodynamics(sp_xx, (6.0, 20.0, 60.0), method="ftlm", n_samples=96, compute_susceptibility=True, seed=seed)
    # Literature: 1D S=1/2 periodic Heisenberg AFM chain thermodynamic extrema on L=12 via U(1)_Sz sector_exact ED
    # (Eggert, Affleck & Takahashi, PRL 73, 332 (1994); Klumper, EPJB 5, 677 (1998); Johnston et al., PRB 61, 9558 (2000)).
    kb_mev, rgas_j = 0.08617333262145, 8.31446261815324
    sp_h12 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=12, boundary="periodic", J=1.0)
    rep_h12 = compare_finite_t_solvers(sp_h12, temperatures_K=(0.48028487 / kb_mev, 0.6408510 / kb_mev), solvers=("sector_exact",), seed=seed)
    cv_h12 = float(rep_h12.runs["sector_exact"]["cv_J_mol_K"][0]) / rgas_j
    curie_1mev = float(
        run_ftlm_thermodynamics(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=2, boundary="open", J=0.0), [1.0 / kb_mev], method="exact_full").chi_iso_emu_per_mol[0]
    )
    chi_h12 = float(rep_h12.runs["sector_exact"]["chi_zz_emu_per_mol"][1]) / (4.0 * curie_1mev)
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
    sec_run = rep.runs.get("sector_exact", {})
    if sec_run.get("u_meV") is not None and sec_run.get("chi_zz_emu_per_mol") is not None:
        ft_checks.append(_z_check("ftlm_krylov_u_vs_sector_exact", ftlm_r.internal_energy_per_site_meV,
                                  ftlm_r.internal_energy_err_meV, sec_run["u_meV"],
                                  subject=("ftlm",), against=("sectors",), reference_label="U(1)_Sz sector-resolved exact Gibbs", exact_reference="ED"))
        ft_checks.append(_z_check("ftlm_krylov_chi_zz_vs_sector_exact", ftlm_r.chi_kubo_tensor_emu_per_mol[:, 2, 2],
                                  ftlm_r.chi_kubo_tensor_err_emu_per_mol[:, 2, 2], sec_run["chi_zz_emu_per_mol"],
                                  subject=("ftlm",), against=("sectors",), reference_label="U(1)_Sz sector-resolved exact Gibbs", exact_reference="ED"))
    ft_checks.append(
        CheckRecord("heisenberg_chain_chi_max_eggert_affleck_takahashi_1994", abs(chi_h12 - 0.1469263), 5.0e-5,
                    "literature", 0.1469263, subject=("sectors",),
                    reference="Eggert, Affleck & Takahashi, PRL 73, 332 (1994) / Johnston et al. (2000): chi_max J/(N g^2 mu_B^2) = 0.1469263",
                    exact_reference="ED")
    )
    ft_checks.append(
        CheckRecord("heisenberg_chain_c_max_klumper_johnston_2000", abs(cv_h12 - 0.3497121), 2.5e-3,
                    "literature", 0.3497121, subject=("sectors",),
                    reference="Klumper, EPJB 5, 677 (1998) / Johnston et al., PRB 61, 9558 (2000): C_max/(N k_B) = 0.3497121",
                    exact_reference="ED")
    )
    return CrossCheckItem(
        suite="finite_t_four_way",
        title="Finite-T Methods: Free-Fermion JW vs Full-2^L Gibbs vs U(1) Sectors vs TFD Purification vs METTS vs Krylov FTLM",
        methods_compared=("Jordan_Wigner_Exact", "Full_Lehmann", "U1_Sector_Gibbs", "TFD_Purification", "METTS", "Krylov_FTLM"),
        metric_name="max(|Δu| [meV], |Δχ_zz| [emu/mol]) of the deterministic methods; METTS/FTLM as z-scores; L=12 chain literature extrema",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(rep.all_consistent and all(c.passed for c in ft_checks) and within(disc, tol)),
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
                        "independent_implementation", 0.25, subject=("thermo_dynamics",), against=("thermo_dynamics",),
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
    # 3) Multi-orbital Hund+SOC t2g^5 EffectiveModel Fock->spin O((t/U)^2) limit & Jackeli-Khaliullin (PRL 102, 017205, 2009)
    from .effective_models import EffectiveModel

    cert_fock = EffectiveModel.fock_cluster_to_spin_exchange(
        {"shell": "t2g5", "U": 2500.0, "hund": 300.0, "soc": 140.0, "crystal_field": {"trigonal": -20.0}},
        bond_spec={"angle": 90, "t2": 150.0, "t1": 25.0, "t3": -40.0},
        hopping_scale_operating=0.25,
        hopping_scale_sequence=(1.0, 0.5, 0.25, 0.125),
    ).certify_limit()
    fock_exp_err = abs(float(cert_fock.empirical_energy_exponent) - 2.0)

    proj_jh0 = project_low_energy_multiplet(
        solve_single_ion({"shell": "t2g5", "U": 4000.0, "hund": 0.0, "soc": 300.0}),
        keep="lowest_kramers_doublet",
    )
    b90_0 = downfold_two_site_exchange(proj_jh0, {"angle": 90, "axis": "z", "t2": 10.0}, bond_label="z")
    proj_jk = project_low_energy_multiplet(
        solve_single_ion({"shell": "t2g5", "U": 8000.0, "hund": 400.0, "soc": 15.0}),
        keep="lowest_kramers_doublet",
    )
    bz_jk = downfold_two_site_exchange(proj_jk, {"angle": 90, "axis": "z", "t2": 4.0}, bond_label="z")
    k_jk_lit = -(4.0 * 16.0 / 3.0) * (1.0 / (8000.0 - 1200.0) - 1.0 / (8000.0 - 400.0))
    jk_err = worst(abs(float(b90_0.J_meV)), abs(float(b90_0.K_meV)), abs(float(bz_jk.K_meV) - k_jk_lit), abs(float(bz_jk.J_meV)))
    # 4) Stevens factors from Wigner 3j / 6j against the published rational tables.
    stevens_alpha_err, stevens_abc_err = _stevens_factor_literature_errors()
    stevens_tol = 1.0e-12  # definition: exact rationals; float 3j / 6j round-off is ~1e-15 relative

    cef_checks = (
        CheckRecord("fock_sw_vs_rau_lee_kee", rlk_diff, rlk_tol, "analytic", 1.0,
                    note="relative to the largest coupling (~1e-3 meV)", subject=("downfolding", "single_ion"),
                    reference="Rau-Lee-Kee closed form"),
        CheckRecord("multilevel_cef_exact_vs_purification", lme_diff, lme_tol, "independent_implementation", 1.0,
                    note="relative to max |chi|", subject=("purification",), against=("multiplet_lattice",),
                    reference="multi-level CEF exact_full Lehmann", exact_reference="ED"),
        CheckRecord("effective_model_t2g5_fock_to_spin_quadratic_order", fock_exp_err, 5.0e-2, "analytic", 2.0,
                    subject=("effective_models", "downfolding"),
                    reference="2nd-order SW energy residual O((t/U)^2) exponent = 2"),
        CheckRecord("jackeli_khaliullin_2009_90deg_ferromagnetic_kitaev", jk_err, 2.5e-2 * abs(k_jk_lit), "literature",
                    abs(k_jk_lit), subject=("downfolding", "single_ion"),
                    reference="Jackeli & Khaliullin, PRL 102, 017205 (2009): 90-deg t2g^5 K_JK < 0 & J_H=0 cancellation"),
        CheckRecord("stevens_alpha_j_vs_miyake_akai2018", stevens_alpha_err, stevens_tol, "literature", 1.0,
                    subject=("single_ion",),
                    reference="Miyake & Akai, J. Phys. Soc. Jpn. 87, 041009 (2018), Table I",
                    note="max relative error of alpha_J over Ce, Pr, Nd, Pm, Sm, Tb, Dy, Ho, Er, Tm, Yb (3+)"),
        CheckRecord("stevens_alpha_beta_gamma_vs_stasiak_gingras2008", stevens_abc_err, stevens_tol, "literature", 1.0,
                    subject=("single_ion",),
                    reference="Stasiak & Gingras, PRB 78, 224412 (2008), Table III",
                    note="max relative error of alpha_J, beta_J, gamma_J over Tb, Dy, Ho (3+)"),
    )
    # Components in units of their own tolerance.
    disc = worst(rlk_diff / rlk_tol, lme_diff / lme_tol, fock_exp_err / 5.0e-2, jk_err / (2.5e-2 * abs(k_jk_lit)),
                 stevens_alpha_err / stevens_tol, stevens_abc_err / stevens_tol)
    tol = 1.0
    return CrossCheckItem(
        suite="cef_downfolding_multilevel",
        title="2-Site Fock Exchange Downfolding vs Rau-Lee-Kee & Jackeli-Khaliullin, t2g^5 EffectiveModel, Multi-Level CEF & 4f Stevens Factors",
        methods_compared=("Fock_2Site_Downfolding", "Rau_Lee_Kee_and_Jackeli_Khaliullin", "MultiLevel_CEF_Exact_vs_TFD",
                          "Stevens_Factor_Tables"),
        metric_name="max(rel_Δ(J,K,Γ,Γ') / 1e-2, rel_Δχ_CEF / 1e-4, |p-2| / 0.05, rel_ΔK_JK / 0.025, rel_Δ(α,β,γ)_J / 1e-12)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(all(c.passed for c in cef_checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=cef_checks,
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
    # 2) U = 0 non-interacting Matsubara Green's function G_0(iw_n) vs independent closed-form scalar resolvent
    u0_eps_f = -0.4
    u0_mu = 0.25
    u0_hz = 0.18
    u0_ek = np.array([-0.8, 0.9], dtype=np.float64)
    u0_vk = np.array([0.35, 0.45], dtype=np.float64)
    imp_u0 = solve_finite_t_anderson_impurity(
        (10.0,),
        U_f_meV=0.0,
        eps_f_meV=u0_eps_f,
        mu_meV=u0_mu,
        mu_bath_meV=u0_mu,
        hz_imp_meV=u0_hz,
        bath_energies_meV=tuple(u0_ek),
        bath_hybridizations_meV=tuple(u0_vk),
        n_matsubara=32,
        compute_susceptibility=False,
    )
    wn_u0 = np.asarray(imp_u0.matsubara_omegas_meV[0], dtype=np.float64)
    # analytic: exact non-interacting spin-up star-bath Green's function G_0(iw_n) = [iw_n + mu - (eps_f - hz/2) - sum_k V_k^2 / (iw_n - eps_k)]^-1
    delta_u0 = np.sum((u0_vk[None, :] ** 2) / (1.0j * wn_u0[:, None] - u0_ek[None, :]), axis=1)
    g0_exact = 1.0 / (1.0j * wn_u0 + u0_mu - (u0_eps_f - 0.5 * u0_hz) - delta_u0)
    u0_scale = float(worst(1.0e-3, np.abs(g0_exact)))
    u0_err = float(worst(np.abs(np.asarray(imp_u0.greens_f_matsubara[0], dtype=np.complex128) - g0_exact)))
    # 3) Bethe-lattice ED-DMFT self-consistency residual |Delta - t^2 G_imp| & |G_loc - G_imp|
    dmft = run_ed_dmft(U_meV=2.0, t_meV=1.0, temperature_K=1.5, lattice="bethe", n_bath=4, max_iter=35)
    dmft_err = worst(float(dmft.self_consistency_delta_diff_meV), float(dmft.gloc_gimp_matsubara_max_diff))
    spec_scale = float(worst(1.0, float(cmp_imp.get("spectral_A_max_value", cmp_imp.get("spectral_A_max_abs_diff", 1.0)))))
    disc = worst(spec_diff, u0_err, dmft_err)
    tol = 5.0e-3
    imp_checks = (
        CheckRecord("finite_t_sector_lehmann_vs_zero_t_lanczos_A", spec_diff, tol, "independent_implementation",
                    spec_scale, subject=("dmft",), against=("impurity",), reference="T = 0 continued-fraction Lanczos",
                    note="absolute, A_f(w) in 1/meV", exact_reference="ED"),
        CheckRecord("u0_greens_vs_resolvent", u0_err, 1.0e-11 * u0_scale, "analytic", u0_scale, subject=("dmft",),
                    reference="independent closed-form non-interacting resolvent (G_0^-1 = i w_n + mu - eps_f - Delta)"),
        CheckRecord("bethe_dmft_fixed_point_residual", dmft_err, tol, "self_consistency", 1.0, subject=("dmft",),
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
    # Literature: Miyahara & Ueda, PRL 82, 3701 (1999), Eq. (4) localized 1-triplon gap on 2x2 Shastry-Sutherland torus (J'/J = 0.20)
    sp_ss_mu = SpinModelSpec(family="shastry_sutherland_2d", l1=2, l2=2, boundary="torus", J=1.0, J_prime=0.20)
    plat_ss_mu = solve_magnetization_plateaus(sp_ss_mu)
    sec_by_two_sz = {int(s["two_sz"]): s for s in plat_ss_mu.sectors}
    gap_ss_mu = float(sec_by_two_sz[2]["energy_zero_field"] - sec_by_two_sz[0]["energy_zero_field"])
    jp_mu = 0.20
    gap_mu_1999 = 1.0 - (jp_mu ** 2) - 0.5 * (jp_mu ** 3) - 0.125 * (jp_mu ** 4)
    ss_mu_err = abs(gap_ss_mu - gap_mu_1999)

    # 3) Open 1D Classical O(3) Heisenberg Chain: Fisher (1964) analytical exact vs PT Heatbath+Overrelaxation MC
    sp_cl = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=10, boundary="open", J=1.0)
    temps_cl = [4.0, 12.0, 30.0]
    mc_cl = run_classical_spin_mc(sp_cl, temps_cl, spin_length=0.5, n_therm=400, n_sweeps=3600, seed=seed)
    ex_cl = exact_fisher_1d_classical_chain(temps_cl, num_sites=10, J_meV=1.0, spin_length=0.5)
    # Judge the MC against Fisher's exact result in units of the MC's own error bar, recording per-T
    # signal scale and error bar so detectable relative error (4 * SE / |u|) is explicitly audited.
    du_cl = np.abs(mc_cl.internal_energy_per_site_meV - ex_cl["internal_energy_per_site_meV"])
    se_cl = np.maximum(np.asarray(mc_cl.internal_energy_per_site_err_meV, dtype=np.float64), 1.0e-300)
    sig_cl = np.abs(np.asarray(ex_cl["internal_energy_per_site_meV"], dtype=np.float64))
    z_cl_vec = du_cl / se_cl
    err_cl = float(np.max(du_cl))
    z_cl = worst(z_cl_vec)
    z_cl_4k = float(z_cl_vec[0])
    z_cl_hi = float(worst(z_cl_vec[1:]))
    z_cl_tol = 4.0
    cl_details = {
        "temperatures_K": temps_cl,
        "signal_scale_meV": [float(v) for v in sig_cl],
        "error_bar_meV": [float(v) for v in se_cl],
        "z_scores": [float(v) for v in z_cl_vec],
        "detectable_rel_error_4sigma": [float(z_cl_tol * e / worst(1.0e-300, s)) for e, s in zip(se_cl, sig_cl)],
    }

    # Literature: 4 x 4 periodic square-lattice Heisenberg ground state (lattice_graph + plateaus U(1) ED) against
    # the exact values Sandvik lists for his SSE benchmark; tolerance = half a unit in the last printed digit.
    e_sq, s_sq = _square_heisenberg_4x4_e_and_s_pipi()
    sq_e_err = abs(e_sq - SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI[0])
    sq_s_err = abs(s_sq - SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI[1])
    sq_e_tol, sq_s_tol = 5.0e-7, 5.0e-6  # definition: printed precision of -0.701780 and 1.47481

    # Exact components (ED vs LSWT in the saturated phase, dimer product state) in units of 1e-11 meV.
    pl_checks = (
        CheckRecord("bernu12_1magnon_ed_vs_colpa_lswt", err_1mag, 1.0e-11, "independent_implementation",
                    float(np.max(np.abs(ed_gaps))), subject=("lswt",), against=("plateaus",),
                    reference="1-magnon sector ED (LSWT is exact above saturation)", exact_reference="ED"),
        CheckRecord("ss_dimer_product_state", err_ss, 1.0e-11, "analytic", 0.375, subject=("lab", "camps", "plateaus"),
                    reference="Shastry-Sutherland dimer singlet, -3/8 J per spin"),
        CheckRecord("shastry_sutherland_triplon_gap_miyahara_ueda_1999", ss_mu_err, 2.0e-4, "literature", gap_mu_1999,
                    subject=("plateaus", "lab"),
                    reference="Miyahara & Ueda, PRL 82, 3701 (1999), Eq. (4): localized 1-triplon gap 0.9558 J",
                    exact_reference="ED"),
        CheckRecord("fisher_vs_classical_mc_z", z_cl_4k, z_cl_tol, "analytic",
                    signal_scale=float(sig_cl[0]), error_bar=float(se_cl[0]),
                    note="4 K z-score in units of the MC error bar", details=cl_details,
                    subject=("classical_mc",), reference="Fisher (1964)"),
        CheckRecord("fisher_vs_classical_mc_high_t_z", z_cl_hi, z_cl_tol, "analytic",
                    signal_scale=float(sig_cl[-1]), error_bar=float(se_cl[-1]),
                    note="12 K and 30 K z-scores in units of the MC error bar", details=cl_details,
                    subject=("classical_mc",), reference="Fisher (1964)"),
        CheckRecord("square_4x4_e_per_site_vs_sandvik1997", sq_e_err, sq_e_tol, "literature",
                    abs(SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI[0]), subject=("lattice_graph", "plateaus"),
                    reference="Sandvik, PRB 56, 11678 (1997), Table I: exact 4x4 E/N = -0.701780",
                    exact_reference="ED"),
        CheckRecord("square_4x4_s_pipi_vs_sandvik1997", sq_s_err, sq_s_tol, "literature",
                    SANDVIK1997_SQUARE_4X4_E_AND_S_PIPI[1], subject=("lattice_graph", "plateaus"),
                    reference="Sandvik, PRB 56, 11678 (1997), Table I: exact 4x4 S(pi, pi) = 1.47481",
                    exact_reference="ED"),
    )
    disc = worst(err_1mag / 1.0e-11, err_ss / 1.0e-11, ss_mu_err / 2.0e-4, float(z_cl) / z_cl_tol, sq_e_err / sq_e_tol, sq_s_err / sq_s_tol)
    tol = 1.0
    return CrossCheckItem(
        suite="plateaus_lswt_classical",
        title="Bernu-12 1-Magnon ED vs Colpa LSWT, SS Dimer & Miyahara-Ueda Triplon, Sandvik 4x4 & Fisher Classical MC",
        methods_compared=("1Magnon_ED_vs_Colpa_LSWT", "SS_Plateau_ED_vs_chi1_CAMPS", "Fisher1964_vs_Classical_MC"),
        metric_name="max(|Δω_1mag| / 1e-11, |ΔE_SS| / 1e-11, |Δ_1triplon| / 2e-4, z_MC / 4, 4x4 |ΔE/N| / 5e-7, |ΔS(π,π)| / 5e-6)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(all(c.passed for c in pl_checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=pl_checks,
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
    chi_check = _z_check(
        "cmc_chi_iso_vs_exact_partition_function",
        cmc16["chi_iso_per_K"],
        cmc16["chi_iso_err_per_K"],
        ex16["chi_iso_per_K"],
        subject=("spin_ice",),
        against=("spin_ice",),
        reference_label="exact 2^16-state partition function susceptibility", exact_reference="exact_enumeration",
    )
    ew_tol = 3.0e-3
    max_z_cmc = worst(float(cmc_check.measured), float(chi_check.measured))
    return CrossCheckItem(
        suite="spin_ice_cmc_and_ewald",
        title="2^16 Exact Partition Function vs Deterministic Loop+BKL CMC (E, chi) & 3D Ewald (N=1/3) vs Open-Sphere Dipole Sum",
        methods_compared=("Exact_2^16_Boltzmann", "Loop_BKL_Deterministic_CMC", "Ewald_vs_Spherical_Direct_Sum"),
        metric_name="z(E, chi CMC vs exact) and |ΔB_Ewald| [T]",
        measured_discrepancy=float(max_z_cmc),
        tolerance=float(cmc_check.tolerance),
        passed=bool(cmc_check.passed and chi_check.passed and within(ew_sphere_diff, ew_tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=(
            cmc_check,
            chi_check,
            CheckRecord("ewald_q0_field_vs_open_sphere_sum", ew_sphere_diff, ew_tol, "independent_implementation",
                        float(np.max(np.abs(b_sph))), subject=("spin_ice",), against=("inline_lattice_sum",),
                        reference="direct dipole sum over a sphere of radius 12 a (written in the suite)"),
        ),
        details={
            "cmc_vs_exact_K": cmc_err,
            "cmc_z": float(cmc_check.measured),
            "chi_z": float(chi_check.measured),
            "ewald_vs_sphere_T": ew_sphere_diff,
        },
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
    # 4) BEC saturation critical field H_s vs exact 2x2 honeycomb U(1)_Sz plateau ED & 3D dilute-Bose (H_s - H)^(2/3) scaling
    from . import lattice_graph as lg_mod

    bec_iso = Quasi2DMagnonBECModel(J_xy_meV=0.421, J_z_meV=0.421, J_perp_over_J=0.0, g_field=3.68)
    g_hc_bec = lg_mod.CrystalSpinGraph.from_unit_cell(
        [[1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]],
        [[0.0, 0.0], [0.5, math.sqrt(3.0) / 6.0]],
        [(0, 1, (0, 0), 0.421), (0, 1, (-1, 0), 0.421), (0, 1, (0, -1), 0.421)],
        shape=(2, 2),
        bc="periodic",
    )
    pl_hc_bec = solve_magnetization_plateaus(g_hc_bec.to_spec(), g_zz=3.68)
    bec_hs_err = abs(float(bec_iso.saturation_field_T) - float(pl_hc_bec.saturation_field_tesla))
    bec_3d = Quasi2DMagnonBECModel(J_perp_over_J=0.1, t_matrix_renormalization=False)
    hs_3d = float(bec_3d.saturation_field_T)
    pref_1 = float(bec_3d.quasi2d_bec_temperature_matsumoto_K(hs_3d - 0.004)) / (0.004 ** (2.0 / 3.0))
    pref_2 = float(bec_3d.quasi2d_bec_temperature_matsumoto_K(hs_3d - 0.001)) / (0.001 ** (2.0 / 3.0))
    t_above_hs = float(bec_3d.quasi2d_bec_temperature_matsumoto_K(hs_3d + 0.05))
    bec_scal_err = worst(abs(pref_2 - pref_1) / pref_2, abs(t_above_hs))

    disc = worst(
        float(th_lim["exact_1magnon_vs_colpa_max_omega_err_meV"]),
        float(th_lim["exact_1magnon_vs_colpa_max_kappa_err"]),
        float(th_lim["random_u1_gauge_invariance_residual"]),
        float(th_lim["isolated_dimer_triplon_vs_ed16_max_err_meV"]),
        ward_res,
        bec_lswt_diff,
        bec_hs_err,
    )
    # The BEC Maxwell residual is not part of the verdict: (dM/dT)_H and (dS/dH)_T are finite differences
    # of the same four Omega(T +- dT, H +- dH) values and agree algebraically, so it cannot fail.
    tol = 1.0e-7
    kappa_mesh_scale = float(worst(1.0e-3, abs(float(th_lim["mesh_convergence_nk_16_24_36"][-1]))))
    th_checks = (
        CheckRecord("colpa_berry_omega_vs_1magnon_bloch", float(th_lim["exact_1magnon_vs_colpa_max_omega_err_meV"]), tol,
                    "independent_implementation", 1.0, subject=("thermal_hall",), against=("thermal_hall",),
                    reference="exact 1-magnon Bloch Hamiltonian (separate code path)", exact_reference="ED"),
        CheckRecord("colpa_kappa_vs_1magnon_bloch", float(th_lim["exact_1magnon_vs_colpa_max_kappa_err"]), tol,
                    "independent_implementation", kappa_mesh_scale, subject=("thermal_hall",), against=("thermal_hall",),
                    reference="exact 1-magnon Bloch Hamiltonian (separate code path)", exact_reference="ED"),
        CheckRecord("random_u1_gauge_invariance", float(th_lim["random_u1_gauge_invariance_residual"]), tol,
                    "self_consistency", 1.0, subject=("thermal_hall",), note="Berry curvature under a random U(1) gauge"),
        CheckRecord("isolated_dimer_triplon_vs_4spin_ed", float(th_lim["isolated_dimer_triplon_vs_ed16_max_err_meV"]), tol,
                    "independent_implementation", 1.0, subject=("thermal_hall",), against=("thermal_hall",),
                    reference="16-state 4-spin ED", exact_reference="ED"),
        CheckRecord("open_cluster_kubo_ward_identity", float(ward.ward_identity_eta0_residual), tol, "analytic",
                    1.0, subject=("thermal_hall",), reference="Qin-Niu-Shi: Kubo + 2 M_E^z / T is eta-independent"),
        CheckRecord("open_cluster_origin_shift_invariance", float(ward.origin_shift_invariance_residual), tol,
                    "self_consistency", 1.0, subject=("thermal_hall",)),
        CheckRecord("bec_lswt_vs_exact_1magnon_dispersion", bec_lswt_diff, tol, "analytic", float(np.max(np.abs(w_ex))),
                    subject=("lswt", "bec_qcp"), reference="exact 1-magnon dispersion above the saturation field"),
        CheckRecord("bec_saturation_field_vs_honeycomb_plateau_ed", bec_hs_err, 1.0e-10 * float(bec_iso.saturation_field_T),
                    "independent_implementation", float(bec_iso.saturation_field_T), subject=("bec_qcp",), against=("plateaus",),
                    reference="exact 2x2 honeycomb U(1)_Sz plateau saturation field H_s", exact_reference="ED"),
        CheckRecord("bec_dilute_bose_two_thirds_critical_scaling", bec_scal_err, 5.0e-2, "analytic", 1.0,
                    subject=("bec_qcp",), reference="3D dilute magnon BEC T_c ~ (H_s - H)^(2/3) & T_c(H > H_s) = 0"),
    )
    return CrossCheckItem(
        suite="thermal_hall_and_bec_qcp",
        title="Colpa c2 Berry vs 1-Magnon Bloch, Triplon vs 4-Spin ED, Kubo+2M_E/T Ward & BEC Saturation/Scaling",
        methods_compared=("Colpa_c2_vs_1Magnon_Bloch", "Triplon_vs_4Spin_ED", "Kubo_QinNiuShi_Ward", "BEC_LSWT_and_Plateau_Hs"),
        metric_name="max(Berry/dimer/Ward/LSWT/Hs residual)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=(bool(th_lim["passed_all_audits"]) and all(c.passed for c in th_checks) and within(disc, tol)),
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
            CheckRecord("site_sum_identity_chi", chi_sum_identity, 1.0e-10, "self_consistency", 1.0,
                        note="algebraic identity; guards site indexing only", subject=("disorder",)),
            CheckRecord("site_sum_identity_first_moment", m1_identity_percent, 1.0e-8, "self_consistency", 100.0,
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
                        "self_consistency", 1.0, subject=("abinitio",), note="same solver on a site-rotated model"),
            CheckRecord("local_so3_frame_covariance_chi",
                        float(cov["local_so3_frame_covariance"]["kubo_chi_tensor_max_diff_emu_per_mol"]), tol,
                        "self_consistency", 1.0, subject=("abinitio",), note="same solver on a site-rotated model"),
            CheckRecord("wannier_orbital_gauge_invariance",
                        float(cov["wannier_orbital_gauge_invariance"]["max_band_dispersion_diff_meV"]), tol,
                        "self_consistency", 1.0, subject=("abinitio",)),
            CheckRecord("efg_cartesian_vs_pas_hamiltonian",
                        float(cov["efg_pas_hamiltonian_equivalence"]["max_pas_vs_cartesian_spectrum_diff_MHz"]), tol,
                        "independent_implementation",
                        float(worst(1.0, abs(float(next(iter(mat.efg_sites.values())).nu_Q_MHz)))),
                        subject=("abinitio",), against=("abinitio",),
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
        return CheckRecord(name, worst(*parts), tol, "independent_implementation", 1.0, subject=("symmetry",),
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
        and within(disc, tol)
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
    # (d) Weak-coupling (RPA / Eliashberg / FLEX) vs strong-coupling (Hubbard / t-J ED) bilayer d_{x^2-y^2} -> s+- crossover
    from .fluctuation_pairing import compare_weak_and_strong_pairing
    from .multilayer_hubbard import MultilayerHubbardModel

    m_weak = MultilayerHubbardModel(2, 2, 2, bc_x="open", bc_y="open", t=1.0, t_prime=-0.15, t_perp=0.12, U=4.0, n_up=3, n_down=3)
    m_strong = MultilayerHubbardModel(2, 2, 2, bc_x="open", bc_y="open", t=1.0, t_prime=-0.15, t_perp=0.95, U=8.0, n_up=3, n_down=3)
    cmp_w = compare_weak_and_strong_pairing(
        m_weak,
        kT_rpa=8.0,
        alpha_stoner_target=0.90,
        nk_rpa=16,
        nk_fs=12,
        include_eliashberg=True,
        nk_eliashberg=12,
        n_matsubara=12,
        include_flex=True,
        flex_kernel=hubbard_kernel([0, 1], 240.0),
        nk_flex=(12, 12),
        n_freq_flex=24,
        include_tj=True,
        exact_dim_threshold=16,
        n_samples_ftlm=4,
        seed=seed,
    )
    cmp_s = compare_weak_and_strong_pairing(
        m_strong,
        kT_rpa=8.0,
        alpha_stoner_target=0.90,
        nk_rpa=16,
        nk_fs=12,
        include_eliashberg=True,
        nk_eliashberg=12,
        n_matsubara=12,
        include_flex=True,
        flex_kernel=hubbard_kernel([0, 1], 360.0),
        nk_flex=(12, 12),
        n_freq_flex=24,
        include_tj=True,
        exact_dim_threshold=16,
        n_samples_ftlm=4,
        seed=seed + 1,
    )
    tj_w = cmp_w["strong_coupling"]["tj_ed"]
    tj_s = cmp_s["strong_coupling"]["tj_ed"]
    crossover_ok = bool(
        cmp_w["weak_methods_agree"]
        and cmp_s["weak_methods_agree"]
        and cmp_w["weak_dominant_regime"] == "d_wave_intralayer"
        and cmp_s["weak_dominant_regime"] == "s_pm_interlayer"
        and cmp_w["regimes_consistent"]
        and cmp_s["regimes_consistent"]
        and within(0.0, float(tj_w["pair_intralayer_parallel_disjoint_mean"]) - float(tj_w["pair_interlayer_nonlocal_nn_mean"]) - 1.0e-12)
        and within(0.0, float(tj_s["pair_interlayer_nonlocal_nn_mean"]) - float(tj_s["pair_intralayer_parallel_disjoint_mean"]) - 1.0e-12)
        and within(0.0, float(tj_w["pair_interband_BA_conn"]) - float(tj_s["pair_interband_BA_conn"]) - 1.0e-12)
    )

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
                    1.0, subject=("fluctuation_pairing",)),
        CheckRecord("pairing_vertex_hermiticity", float(aud["checks"]["hermiticity_rel"]), tol, "self_consistency",
                    1.0, subject=("fluctuation_pairing",)),
        CheckRecord("square_lattice_leading_irrep_is_b1g", 0.0 if d_wave else 1.0, 1.0e-12, "literature",
                    1.0, subject=("fluctuation_pairing",), reference="Scalapino, Rev. Mod. Phys. 84, 1383 (2012)",
                    note="qualitative: 0 if the leading irrep is B1g (d_x2-y2), 1 otherwise"),
        CheckRecord("weak_rpa_eliashberg_flex_vs_strong_hubbard_tj_crossover", 0.0 if crossover_ok else 1.0, 0.05,
                    "independent_implementation", 1.0,
                    subject=("fluctuation_pairing", "fluctuation_eliashberg", "fluctuation_flex_gap"),
                    against=("multilayer_hubbard", "tj_model"),
                    reference="5-solver bilayer d_{x^2-y^2} -> s+- crossover (weak U=4.0 at t_perp=0.12t -> strong U=8.0 at t_perp=0.95t)",
                    exact_reference="ED",
                    note="0 if RPA, Eliashberg, FLEX, Hubbard ED, and t-J ED all agree on B1g/d-wave at (U=4, t_perp=0.12t) and s+- at (U=8, t_perp=0.95t); note at U=6, 8, 12 with t_perp=0.12t strong-coupling finite clusters can show competing extended-s/interlayer fluctuations"),
    )
    return CrossCheckItem(
        suite="fluctuation_pairing_rpa",
        title="Multi-orbital RPA: k-Space vs Real-Space Torus, Scalar Formula, d-Wave & 5-Solver Weak-vs-Strong Bilayer Crossover",
        methods_compared=("k_space_RPA", "real_space_cluster_RPA", "Linearized_Eliashberg", "FLEX_Gap", "Hubbard_and_tJ_ED"),
        metric_name="max(|Δχ_k-vs-real|, |Δχ_scalar|, eigen residual, vertex anti-Hermiticity)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(within(disc, tol) and aud["passed"] and d_wave and crossover_ok and res.certificate.passed),
        elapsed_s=time.perf_counter() - t0,
        checks=rpa_checks,
        details={
            "leading_irrep": None if res.leading is None else res.leading["irrep"],
            "alpha_spin": res.rpa.alpha_spin,
            "bilayer_crossover_5solver_agree": crossover_ok,
        },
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
    n_batches, n_per_batch = 18, 24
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
        omegas_meV=np.linspace(-0.8, 6.5, 161, dtype=np.float64),
        methods=("exact_lanczos_ed", "chebyshev_mps", "tdvp2"),
        chi_gs=22,
        chi_dyn=26,
        n_cheb=84,
        t_max_meV_inv=6.0,
        dt_meV_inv=0.08,
        eta_broadening_meV=0.28,
        seed=seed,
    )
    z0_m0_err = float(cmp_z0["max_static_sq_diff"])
    m1_ch = np.asarray(cmp_z0["first_spectral_moments_meV"]["chebyshev_mps"], dtype=np.float64)
    m1_td = np.asarray(cmp_z0["first_spectral_moments_meV"]["tdvp2"], dtype=np.float64)
    m1_scale = float(np.max(np.abs(m1_td)))
    m1_diff = float(np.max(np.abs(m1_ch - m1_td)))
    cheb_doub_err = float(cmp_z0["results"]["chebyshev_mps"].audit["chebyshev_doubling_audit_rel_error"])

    tol = 2.5e-2
    # Thermodynamics: jackknife standard errors over the 60 random vectors (Student t, 59 degrees of freedom,
    # so the 10-bin bound is conservative here).
    u_check = _z_check("tpq_u_vs_exact_gibbs", tpq_th.internal_energy_per_site_meV, tpq_th.internal_energy_err_meV,
                       ex_th.internal_energy_per_site_meV, subject=("tpq",), against=("ftlm",),
                       reference_label="full-2^N Lehmann Gibbs", exact_reference="ED")
    chi_check = _z_check("tpq_chi_vs_exact_gibbs", tpq_th.chi_iso_emu_per_mol, tpq_th.chi_iso_err_emu_per_mol,
                         ex_th.chi_iso_emu_per_mol, subject=("tpq",), against=("ftlm",),
                         reference_label="full-2^N Lehmann Gibbs", exact_reference="ED")
    tpq_checks = (
        u_check,
        chi_check,
        CheckRecord("tpq_realtime_sqw_vs_exact_lehmann_z", float(tpq_z["z"]), tpq_z_tol, "independent_implementation",
                    1.0, error_bar=float(tpq_z["rel_l2_sem"]),
                    note=f"z-score from {n_batches} independent batches; 50% temperature error gives z >= 3.7",
                    subject=("tpq",), against=("thermo_dynamics",), reference="exact Lehmann S(q, w; T)", exact_reference="ED"),
        CheckRecord("zero_t_static_sq_ed_vs_mps", z0_m0_err, tol, "independent_implementation",
                    float(worst(0.25, float(np.max(np.abs(cmp_z0["results"]["exact_lanczos_ed"].static_sq_total))))),
                    subject=("mps_dynamics", "camps"), against=("mps_dynamics",),
                    reference="T = 0 Lanczos ED (separate code path)", exact_reference="ED"),
        CheckRecord("zero_t_first_moment_chebyshev_vs_tdvp2", m1_diff, 3.0e-2 * m1_scale, "independent_implementation",
                    m1_scale, subject=("mps_dynamics",), against=("camps",),
                    reference="2-site Krylov TDVP real-time dynamical first moment <omega>_q"),
        CheckRecord("zero_t_chebyshev_doubling_identity", cheb_doub_err, 2.5e-2, "analytic", 1.0,
                    subject=("mps_dynamics",), reference="Chebyshev recurrence moment doubling mu_{2m} = 2 ||t_m||^2 - mu_0"),
    )
    disc = worst(u_check.measured, chi_check.measured, tpq_z["z"])
    return CrossCheckItem(
        suite="tpq_and_zero_t_mps_dynamics",
        title="cTPQ/mTPQ Tangent Kubo & Real-Time S(q,w) vs Exact Gibbs/Lehmann, plus T=0 Lanczos ED vs CAMPS Chebyshev-MPS vs TDVP2",
        methods_compared=("cTPQ_mTPQ_TangentKubo", "Exact_Full_Gibbs", "Exact_Lehmann_Dynamics", "CAMPS_Chebyshev_MPS", "TwoSite_TDVP"),
        metric_name="max z of u, χ and S(q,w) vs exact (TPQ standard errors); |ΔM0_T0| & dynamical M1 separately",
        measured_discrepancy=disc,
        tolerance=Z_TOL_JACKKNIFE10,
        passed=bool(ens_ok and within(tpq_z["z"], tpq_z_tol) and cmp_z0["all_consistent"] and within(z0_m0_err, tol)
                    and all(c.passed for c in tpq_checks)),
        elapsed_s=time.perf_counter() - t0,
        checks=tpq_checks,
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
    from . import fluctuation_dynamic as fd_mod
    from . import fluctuation_pairing as fp_mod
    from .abinitio import WannierTightBinding
    from .analytic_continuation import (
        benchmark_analytic_continuation_on_impurity,
        compute_pick_causality_audit,
        continue_maxent,
        continue_nevanlinna,
        continue_pade,
    )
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
    # method resolves such a change, and that is the tolerance for Nevanlinna, Pade, and eta-broadened MaxEnt.
    # The Nevanlinna value is set by the rounding of the float64 Matsubara input: the Pick matrix is
    # numerically singular from 8 nodes on (min/max eigenvalue ~1e-16), and relative input noise of 1e-16
    # moves the ratio over 0.18-0.78 (40 draws). Pade stays at ~0.22-0.25. The stability of the verdict
    # under 1e-16 input noise is tested in tests/test_cross_check_strength.py.
    # Independently verify fixed-alpha MaxEnt KKT stationarity dQ/dA_j = 0 at the returned alpha_used (HD-4).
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
    drude_ok = bool(
        within(0.0, float(dc_vec[0]) - 50.0)
        and within(0.0, float(opt_mat[0, 0]) - 2.0 * float(opt_mat[0, -1]) - 1.0e-12)
        and arpes.audit["strictly_nonnegative"]
    )

    # 3) Weak-coupling FLEX self-energy vs independent direct band-sum 2nd-order perturbation U^2 (X0_direct * G)
    wtb_w = fp_mod.layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0)
    u_s, kt_s, den_s, n_f = 0.06, 0.25, 0.70, 48
    flx_s = run_flex(wtb_w, hubbard_kernel([0], u_s), kT=kt_s, density=den_s, nk=6, n_freq=n_f, tol=1.0e-11, max_iter=80)
    ns_s = fp_mod.normal_state(wtb_w, nk=6, kT=kt_s, mu=float(flx_s.mu))
    x0_d = fd_mod.matsubara_bare_susceptibility(ns_s, n_matsubara=n_f, method="direct").x0[..., 0, 0]
    g_full = flx_s.green[:, :, :, 0, 0]
    sig_flex_w = flx_s.sigma[:, :, :, 0, 0]
    sig2_direct = np.zeros_like(sig_flex_w)
    for m_i in range(-(n_f - 1), n_f):
        x0_m = x0_d[m_i] if m_i >= 0 else np.conj(x0_d[-m_i])
        for n_idx in range(2 * n_f):
            src_idx = n_idx - m_i
            if 0 <= src_idx < 2 * n_f:
                g_sl = g_full[src_idx]
                acc = np.zeros((6, 6), dtype=np.complex128)
                for qx in range(6):
                    for qy in range(6):
                        acc += x0_m[qx, qy] * np.roll(g_sl, shift=(qx, qy), axis=(0, 1))
                sig2_direct[n_idx] += (kt_s / 36.0) * (u_s ** 2) * acc
    mid_sl = slice(n_f - 8, n_f + 8)
    sig2_scale = float(np.max(np.abs(sig2_direct[mid_sl])))
    flex_pt2_err = float(np.max(np.abs(sig_flex_w[mid_sl] - sig2_direct[mid_sl])))

    # 4) Exact 3-pole causal rational Lehmann spectrum reconstruction by 80-digit Nevanlinna & Pade + Pick gate
    poles_3 = np.array([-1.8, -0.35, 1.45], dtype=np.float64)
    weights_3 = np.array([0.28, 0.42, 0.30], dtype=np.float64)
    wn_3 = (2.0 * np.arange(24, dtype=np.float64) + 1.0) * math.pi * 0.08
    g_3 = np.sum(weights_3[:, None] / (1.0j * wn_3[None, :] - poles_3[:, None]), axis=0)
    w_3 = np.linspace(-4.0, 4.0, 321, dtype=np.float64)
    eta_3 = 0.20
    dw_3 = float(w_3[1] - w_3[0])
    a_3 = np.sum(weights_3[:, None] * (eta_3 / math.pi) / ((w_3[None, :] - poles_3[:, None]) ** 2 + eta_3 ** 2), axis=0)
    nev_3 = continue_nevanlinna(wn_3, g_3, w_3, eta_meV=eta_3, norm_m0=1.0, project_noisy=False)
    pad_3 = continue_pade(wn_3, g_3, w_3, eta_meV=eta_3, norm_m0=1.0)
    ac_3pole_err = worst(
        float(np.sum(np.abs(nev_3.spectral_density - a_3)) * dw_3),
        float(np.sum(np.abs(pad_3.spectral_density - a_3)) * dw_3),
    )
    g_3_bad = g_3.copy()
    g_3_bad[0] += 0.30j
    pick_gate_ok = bool(
        compute_pick_causality_audit(wn_3, g_3, norm_m0=1.0)["is_pick_causal"]
        and not compute_pick_causality_audit(wn_3, g_3_bad, norm_m0=1.0)["is_pick_causal"]
    )

    # 4b) Independent fixed-alpha MaxEnt full-space Newton minimizer check (HD-4):
    # minimize Q(x) = 0.5 chi^2(D exp(x)) - alpha S_SJ(D exp(x) | D) directly in R^{N_w} and compare A(w)
    sig_3 = np.full(wn_3.size, 1.0e-2, dtype=np.float64)
    w_trap = np.full(w_3.size, dw_3, dtype=np.float64)
    w_trap[0] *= 0.5
    w_trap[-1] *= 0.5
    d_def = np.full(w_3.size, 1.0 / float(np.sum(w_trap)), dtype=np.float64)
    alpha_u = 5.0
    me_3 = continue_maxent(
        wn_3, g_3, w_3, sigma_err=sig_3, norm_m0=1.0, enforce_sum_rule=False,
        default_model=d_def, alpha_criterion="classic", alpha_min=alpha_u, alpha_max=alpha_u, n_alpha=1,
    )
    a_me = np.asarray(me_3.spectral_density, dtype=np.float64)
    k_c = 1.0 / (1.0j * wn_3[:, None] - w_3[None, :])
    k_w_me = np.vstack([np.real(k_c) * w_trap[None, :] / sig_3[:, None], np.imag(k_c) * w_trap[None, :] / sig_3[:, None]])
    y_w_me = np.concatenate([np.real(g_3) / sig_3, np.imag(g_3) / sig_3])
    ktk_me = k_w_me.T @ k_w_me

    def _q_val_me(x_v: np.ndarray) -> float:
        xc = np.clip(x_v, -60.0, 20.0)
        av = d_def * np.exp(xc)
        rv = k_w_me @ av - y_w_me
        return 0.5 * float(np.dot(rv, rv)) + alpha_u * float(np.sum(w_trap * (av * xc - (av - d_def))))

    x_ind = np.zeros(w_3.size, dtype=np.float64)
    q_cur = _q_val_me(x_ind)
    for _ in range(40):
        a_ind = d_def * np.exp(np.clip(x_ind, -60.0, 20.0))
        r_ind = k_w_me @ a_ind - y_w_me
        g_lin = k_w_me.T @ r_ind + alpha_u * w_trap * x_ind
        g_x = a_ind * g_lin
        if float(np.max(np.abs(g_x))) < 1.0e-12:
            break
        h_mat = (a_ind[:, None] * ktk_me) * a_ind[None, :] + np.diag(alpha_u * w_trap * a_ind + np.maximum(0.0, g_x) + 1.0e-12)
        dx = -np.linalg.solve(h_mat, g_x)
        step = 1.0
        while step > 1.0e-6:
            q_try = _q_val_me(x_ind + step * dx)
            if q_try < q_cur:
                x_ind = x_ind + step * dx
                q_cur = q_try
                break
            step *= 0.5
        else:
            break
    a_ind_opt = d_def * np.exp(np.clip(x_ind, -60.0, 20.0))
    maxent_kkt_err = float(np.sum(np.abs(a_me - a_ind_opt) * w_trap))

    ac_checks = (
        CheckRecord("nevanlinna_l1_over_wrong_model_l1", float(res_ratio["nevanlinna"]), 1.0, "independent_implementation",
                    1.0, note="< 1 resolves U +- 20% / eps_f + 0.3 meV; 0.18-0.78 under 1e-16 input rounding",
                    subject=("analytic_continuation",),
                    against=("dmft",), reference="exact multi-sector Lehmann A_f(w)", exact_reference="ED"),
        CheckRecord("pade_l1_over_wrong_model_l1", float(res_ratio["pade"]), 1.0, "independent_implementation", 1.0,
                    subject=("analytic_continuation",), against=("dmft",), reference="exact multi-sector Lehmann A_f(w)", exact_reference="ED"),
        CheckRecord("maxent_l1_over_wrong_model_l1", float(res_ratio["maxent"]), 1.0, "independent_implementation", 1.0,
                    note="Lorentzian eta-broadened MaxEnt -Im G^R(w+i*eta)/pi vs exact Lehmann A_f(w+i*eta)",
                    subject=("analytic_continuation",), against=("dmft",), reference="exact multi-sector Lehmann A_f(w)", exact_reference="ED"),
        CheckRecord("maxent_fixed_alpha_kkt_optimality", maxent_kkt_err, 1.0e-4, "analytic", 1.0,
                    subject=("analytic_continuation",),
                    reference="exact MaxEnt KKT stationarity d(0.5 chi^2 - alpha S)/dA = 0"),
        CheckRecord("nevanlinna_and_pade_exact_3pole_lehmann", ac_3pole_err, 1.0e-8, "analytic", 1.0,
                    subject=("analytic_continuation",),
                    reference="exact 3-pole rational Lehmann Lorentzian spectrum A_eta(w) & Pick boundary"),
        CheckRecord("flex_weak_coupling_sigma_vs_direct_second_order", flex_pt2_err, 2.5e-2 * sig2_scale,
                    "independent_implementation", sig2_scale, subject=("fluctuation_flex",),
                    against=("fluctuation_dynamic",), reference="direct band-sum 2nd-order perturbation U^2 (X0_direct * G)",
                    exact_reference="free_fermion"),
        CheckRecord("flex_optical_c4", c4_opt_rel, 1.0e-9, "analytic", 1.0, subject=("fluctuation_flex", "analytic_continuation"),
                    reference="C4 symmetry: sigma_xx = sigma_yy"),
    )
    disc = worst(
        float(res_ratio["nevanlinna"]) / 1.0,
        float(res_ratio["pade"]) / 1.0,
        float(res_ratio["maxent"]) / 1.0,
        c4_opt_rel / 1.0e-9,
        (1.0 - min_cos) / (1.0 - 0.90),
        flex_pt2_err / (2.5e-2 * sig2_scale),
        ac_3pole_err / 1.0e-8,
    )
    tol = 1.0
    return CrossCheckItem(
        suite="analytic_continuation_spectroscopy",
        title="Nevanlinna/Pick vs Bryan-MaxEnt vs Pade vs Exact Lehmann SIAM, 3-Pole Rational AC & FLEX 2nd-Order / Optical",
        methods_compared=("Nevanlinna_Pick_80Digit", "Bryan_SVD_MaxEnt", "Thiele_Pade_80Digit", "Exact_Lehmann_SIAM_and_FLEX_PT2"),
        metric_name="max(L1_Nev/ctrl, L1_Pade/ctrl, L1_3pole/1e-8, rel_ΔΣ_FLEX/2.5e-2, rel|σ_xx-σ_yy|/1e-9)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(imp_bench["pick_is_causal"] and imp_bench["all_causal"] and pick_gate_ok and drude_ok
                    and all(c.passed for c in ac_checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=ac_checks,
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
    arpes_unfold_scale = float(worst(1.0e-6, float(np.max(np.abs(a1.arpes_total)))))
    rpa_unfold_scale = float(
        worst(
            1.0e-6,
            float(np.max(np.abs(r1.chi_transverse_xx_imag))),
            float(np.max(np.abs(r1.chi_longitudinal_zz_imag))),
        )
    )
    fd_rpa_scale = float(worst(1.0e-6, float(np.max(np.abs(dn_rpa)))))
    sdw_checks = (
        CheckRecord("ward_takahashi_goldstone_mode", wt_err, tol, "analytic", 1.0, subject=("broken_symmetry_rpa",),
                    reference="Goldstone theorem of the conserving HF + RPA (relative residual)"),
        CheckRecord("ku_berlijn_lee_unfolding_1x1_vs_2x2_arpes", arpes_unfold_err, tol, "self_consistency",
                    arpes_unfold_scale, subject=("broken_symmetry_rpa",), note="same solver on a 1x1 and a 2x2 cell"),
        CheckRecord("sublattice_rpa_unfolding_and_paramagnetic_isotropy", rpa_unfold_err, tol, "self_consistency",
                    rpa_unfold_scale, subject=("broken_symmetry_rpa",), note="1x1 vs 2x2 cell; chi_xx = chi_zz in the paramagnet"),
        CheckRecord("hf_finite_difference_vs_longitudinal_rpa", fd_rpa_err, tol, "independent_implementation",
                    fd_rpa_scale, subject=("broken_symmetry_rpa",), against=("broken_symmetry_rpa",),
                    reference="central finite difference of the self-consistent HF"),
    )
    ok = bool(
        hf.converged
        and hf.symmetry_broken
        and hf.is_metallic
        and within(0.0, -1.0e-3 - float(hf.condensation_energy_per_prim_cell))
        and ga["passed"]
        and within(disc, tol)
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
    # 5) Literature: Harada & Kawashima (PRB 55, R11949, 1997; JPSJ 67, 2768, 1998, Eq. 46) & Nelson-Kosterlitz (1977)
    #    2D S=1/2 square-lattice XY BKT Weber-Minnhagen stiffness jump at T_KT = 0.3427 J on L=8.
    try:
        import equipoise_cpp as _ecpp_sse  # noqa: F401
        _has_cpp_sse = True
    except ImportError:
        _has_cpp_sse = False
    from .lattice_graph import CrystalSpinGraph

    kb_xy = 0.08617333262145
    g_xy8 = CrystalSpinGraph.from_unit_cell(
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 0.0]],
        [(0, 0, (1, 0), np.diag([-1.0, -1.0, 0.0])), (0, 0, (0, 1), np.diag([-1.0, -1.0, 0.0]))],
        shape=(8, 8),
        bc="periodic",
    )
    mc_xy8 = run_sse_thermodynamics(
        g_xy8.to_spec(),
        [0.3427 / kb_xy],
        n_therm=600,
        n_sweeps=6400 if _has_cpp_sse else 2600,
        n_bins=10,
        seed=int(seed) + 808,
    )
    y_xy8 = math.pi * float(mc_xy8.spin_stiffness_2d_meV[0]) / (2.0 * 0.3427)
    ye_xy8 = math.pi * float(mc_xy8.spin_stiffness_2d_err_meV[0]) / (2.0 * 0.3427)
    # ref: Harada & Kawashima, J. Phys. Soc. Jpn. 67, 2768 (1998), Table II (L=8: <W^2>=1.480(1) at T/J=0.342, 1.4727(9) at 0.343)
    w2_hk98_l8 = 0.3 * 1.480 + 0.7 * 1.4727
    wm_xy8_lit = (math.pi / 4.0) * w2_hk98_l8
    z_xy8 = abs(y_xy8 - wm_xy8_lit) / ye_xy8 if (ye_xy8 > 0.0 and math.isfinite(ye_xy8)) else math.inf
    sse_stoch = sse_stoch + (
        CheckRecord("square_xy_bkt_stiffness_harada_kawashima_1998", z_xy8, 4.0, "literature", wm_xy8_lit,
                    error_bar=ye_xy8, subject=("sse_qmc",),
                    reference="Harada & Kawashima, JPSJ 67, 2768 (1998), Table II (L=8 <W^2> interpolated to T_KT=0.3427 J)"),
    )
    sse_z = {c.name: float(c.measured) for c in sse_stoch}
    disc = worst([c.measured for c in sse_stoch])
    sse_checks = sse_stoch + (
        CheckRecord("maxent_static_sum_rule", cont_sr_err, tol, "self_consistency", 1.0,
                    subject=("sse_qmc", "analytic_continuation"),
                    weakness="the static sum rule is imposed on the continuation as a constraint"),
        CheckRecord("frustrated_xy_refusal", 0.0 if guardrail_ok else 1.0, 1.0e-12, "analytic", 1.0, subject=("sse_qmc",),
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
        within(abs(float(r_ed["double_occupancy_mean"])), 1.0e-15)
        and within(abs(float(r_dmrg["double_occupancy_mean"])), 1.0e-15)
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
    # 2b) Hubbard <-> t-J 2-hole pair-binding order O(t^3/U^2) with 3-site terms vs O(t^2/U) without,
    #     plus finite-U convergence of connected interlayer s+- pair correlation P_BA^{conn}.
    from .effective_models import compare_hubbard_and_tj_strong_coupling

    hj_3s = compare_hubbard_and_tj_strong_coupling(
        lx=2, ly=2, n_layers=2, t=1.0, t_perp=0.8, J_perp_bare=0.4,
        n_holes=2, U_sequence=(32.0, 64.0, 128.0, 256.0), include_three_site=True, compute_pair_binding=True,
    )
    hj_2s = compare_hubbard_and_tj_strong_coupling(
        lx=2, ly=2, n_layers=2, t=1.0, t_perp=0.8, J_perp_bare=0.4,
        n_holes=2, U_sequence=(32.0, 64.0, 128.0, 256.0), include_three_site=False, compute_pair_binding=True,
    )
    p_pb_3s = float(hj_3s["pair_binding_order"])
    p_pb_3s_err = float(hj_3s["pair_binding_order_err"])
    p_pb_2s = float(hj_2s["pair_binding_order"])
    pb_neg_ok = not within(abs(p_pb_2s - 2.0), p_pb_3s_err)
    pt_hi = hj_3s["points"][-1]
    pair_ba_hub_hi = float(pt_hi["pair_interband_BA_conn_hubbard"])
    pair_ba_err_hi = float(pt_hi["pair_interband_BA_conn_abs_err"])
    sw_ok = bool(cert_3s.passed_asymptotic_convergence and sw_negative_control_ok and pb_neg_ok)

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

    # 5) Finite-U bilayer MultilayerHubbardModel (ED & CAMPS) vs independent FermionGraphModel exact sector ED
    from . import lattice_graph as lg_mod
    from . import multilayer_hubbard as mh_mod

    m_bl = mh_mod.MultilayerHubbardModel(
        2, 1, 2, bc_x="open", bc_y="open", t=1.0, t_perp=0.65, U=4.5, layer_potentials=[-0.25, 0.25], n_up=2, n_down=2
    )
    ed_bl = m_bl.exact_sector_ed(compute_gap=False)
    camps_bl = mh_mod.run_multilayer_hubbard_camps(m_bl, chi_max=32, n_sweeps=6, n_trials=2, compute_variance=False, seed=seed)
    hops_bl = [(b[0], b[1], 1.0) for b in m_bl.intralayer_nn_bonds()] + [(b[0], b[1], 0.65) for b in m_bl.interlayer_vertical_rungs()]
    ons_bl = [-0.25 if m_bl.site_coords(i)[2] == 0 else 0.25 for i in range(4)]
    fg_bl = lg_mod.FermionGraphModel(4, hops_bl, U=[4.5] * 4, onsite_potentials=ons_bl, n_up=2, n_down=2).exact_sector_ed(compute_gap=False)
    e_fg_bl = float(fg_bl["energy"])
    mh_fg_err = worst(abs(float(ed_bl["energy"]) - e_fg_bl), abs(float(camps_bl["energy"]) - e_fg_bl))

    disc = worst(ed_dmrg_e_err, ed_dmrg_pair_err, thermo_u_err, mh_fg_err)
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
        CheckRecord("multilayer_hubbard_bilayer_ed_and_camps_vs_fermion_graph", mh_fg_err, 1.0e-6 * abs(e_fg_bl),
                    "independent_implementation", abs(e_fg_bl), subject=("multilayer_hubbard",),
                    against=("lattice_graph",), reference="FermionGraphModel exact sector ED", exact_reference="ED"),
        CheckRecord("single_particle_spectra_vs_dense_sw_hubbard", spec_err, 1.0e-9 * spec_scale, "independent_implementation",
                    spec_scale, subject=("tj_model",), against=("inline_dense_ed",),
                    reference="second-order Schrieffer-Wolff Hamiltonian from the Hubbard Fock space (dense ED)",
                    note="max |A_tJ - A_ref| over k, w and both channels; tolerance 1e-9 x max A (roundoff)", exact_reference="ED"),
        CheckRecord("grand_canonical_purification_u_vs_exact_gibbs", thermo_u_err, tol, "independent_implementation",
                    float(np.max(np.abs(g_ex.internal_energy_per_site_meV))), subject=("purification",),
                    against=("tj_model",), reference="grand-canonical exact Gibbs", exact_reference="ED"),
        CheckRecord("sw_3site_pair_binding_order", abs(p_pb_3s - 2.0), p_pb_3s_err, "analytic", 2.0,
                    subject=("effective_models", "tj_model", "multilayer_hubbard"),
                    reference="Schrieffer-Wolff: 2-hole pair-binding Delta_pair error is O(t^3/U^2) with 3-site terms",
                    note="|p - 2| for Richardson-extrapolated pair-binding order over U = 32..256; without 3-site terms p -> 1 (negative control)."),
        CheckRecord("hubbard_to_tj_interlayer_pairing_convergence", pair_ba_err_hi, 5.0e-3 * abs(pair_ba_hub_hi),
                    "independent_implementation", abs(pair_ba_hub_hi),
                    subject=("tj_model", "effective_models"), against=("multilayer_hubbard",),
                    reference="parent bilayer Hubbard exact sector ED at U/t = 256 (O(t/U) undressed-operator SW residual)",
                    exact_reference="ED"),
    )
    return CrossCheckItem(
        suite="tj_lattice_and_sw_limit",
        title="Doped d=3 t-J (+3-Site) Combinadic ED vs Graded FSA-DMRG, Hubbard O((t/U)^2) SW Limit, Bilayer ED/CAMPS & TFD",
        methods_compared=("Combinadic_tJ_ED", "GradedJW_d3_FSA_DMRG", "Parent_Hubbard_SW_and_Bilayer", "TFD_Purification_d3"),
        metric_name="max(|ΔE_DMRG|, |ΔP_BA|, |Δu_TFD|, |ΔE_bilayer|)",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(
            zero_docc_ok
            and sw_ok
            and ems_guard_ok
            and all(c.passed for c in tj_checks)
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
        J=0.65,
        include_three_site=True,
        U_parent=8.0,
        n_holes=4,  # N = 6, N_e = 2 (exact (N_phys, N_anc) charge-block conservation under truncation)
    )
    temps_tj = [6.0, 16.0]
    tj_ex = run_tj_thermodynamics(m_tj, temps_tj, method="exact_gibbs", ensemble="canonical_n")
    tj_pur = run_tj_thermodynamics(
        m_tj,
        temps_tj,
        method="purification",
        ensemble="canonical_n",
        chi_max=56,
        dbeta_max=0.02,
        evolver="hybrid_tdvp",
        optimize_1d_ordering="auto",
        compress_mpo=True,
    )
    assert tj_pur.electron_density_per_site is not None and tj_pur.entropy_J_per_mol_K is not None and tj_ex.entropy_J_per_mol_K is not None
    tj_u_err = float(worst(np.abs(tj_ex.internal_energy_per_site_meV - tj_pur.internal_energy_per_site_meV)))
    tj_par_scale = float(worst(1.0e-4, np.abs(tj_ex.pair_intralayer_parallel_conn)))
    tj_perp_scale = float(worst(1.0e-4, np.abs(tj_ex.pair_intralayer_perp_conn)))
    tj_par_err = float(worst(np.abs(tj_ex.pair_intralayer_parallel_conn - tj_pur.pair_intralayer_parallel_conn)))
    tj_perp_err = float(worst(np.abs(tj_ex.pair_intralayer_perp_conn - tj_pur.pair_intralayer_perp_conn)))
    tj_pair_rel = worst(tj_par_err / tj_par_scale, tj_perp_err / tj_perp_scale)
    tj_pair_err = worst(tj_par_err, tj_perp_err)
    tj_chi_scale = float(worst(1.0e-3, np.abs(tj_ex.chi_spin_zz_emu_per_mol)))
    tj_chi_rel = float(worst(np.abs(tj_ex.chi_spin_zz_emu_per_mol - tj_pur.chi_spin_zz_emu_per_mol))) / tj_chi_scale
    tj_dens_err = float(worst(np.abs(tj_pur.electron_density_per_site - (2.0 / 6.0))))

    # 2b) Harder 2-hole (N_e = 4) 3x2 canonical t-J ladder check (HT-12 / V16-64):
    #     w1_mpo TFD Purification vs Exact Canonical Gibbs at T = 40 K, chi_max = 128
    m_tj_2h = TJLatticeModel(
        lx=3,
        ly=2,
        n_layers=1,
        bc_x="open",
        bc_y="open",
        t=1.0,
        J=0.45,
        n_holes=2,
    )
    tj2h_ex = run_tj_thermodynamics(m_tj_2h, [40.0], method="exact_gibbs", ensemble="canonical_n")
    tj2h_pur = run_tj_thermodynamics(
        m_tj_2h,
        [40.0],
        method="purification",
        ensemble="canonical_n",
        chi_max=128,
        dbeta_max=0.08,
        evolver="w1_mpo",
        ancilla_gauge="none",
        optimize_1d_ordering="auto",
        compress_mpo=True,
    )
    tj2h_u_err = float(worst(np.abs(tj2h_ex.internal_energy_per_site_meV - tj2h_pur.internal_energy_per_site_meV)))
    tj2h_perp_exact = float(worst(np.abs(tj2h_ex.pair_intralayer_perp_conn)))
    tj2h_perp_err = float(worst(np.abs(tj2h_ex.pair_intralayer_perp_conn - tj2h_pur.pair_intralayer_perp_conn)))
    tj2h_perp_rel = tj2h_perp_err / tj2h_perp_exact

    disc = worst(
        mpo_comp_err, spin_u_err, spin_s_err, 0.25 * spin_chi_rel,
        tj_u_err, 0.25 * tj_pair_rel, 0.25 * tj_chi_rel, tj_dens_err,
        tj2h_u_err, 0.15 * tj2h_perp_rel,
    )
    tol = 1.5e-2
    spin_u_scale = float(worst(1.0e-3, np.abs(ex_spin.internal_energy_per_site_meV)))
    tj_u_scale = float(worst(1.0e-3, np.abs(tj_ex.internal_energy_per_site_meV)))
    tj2h_u_scale = float(worst(1.0e-3, np.abs(tj2h_ex.internal_energy_per_site_meV)))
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
        CheckRecord("canonical_tj_purification_pairing_vs_exact_sector", tj_pair_rel, 0.05,
                    "independent_implementation", 1.0, subject=("purification",), against=("tj_model",),
                    reference="canonical-N_e 4-point pairing Gibbs (max relative error across parallel & perpendicular channels)", exact_reference="ED"),
        CheckRecord("canonical_tj_2hole_3x2_purification_u_vs_exact_sector", tj2h_u_err, tol, "independent_implementation",
                    tj2h_u_scale, subject=("purification",), against=("tj_model",),
                    reference="canonical 2-hole (N_e=4) 3x2 ladder exact Gibbs at 40 K", exact_reference="ED"),
        CheckRecord("canonical_tj_2hole_3x2_purification_perp_pairing_vs_exact_sector", tj2h_perp_rel, 0.08,
                    "independent_implementation", 1.0, subject=("purification",), against=("tj_model",),
                    reference="canonical 2-hole (N_e=4) 3x2 ladder perpendicular connected pair correlation at 40 K (w1_mpo, chi_max=128)", exact_reference="ED"),
        CheckRecord("canonical_tj_density_conservation", tj_dens_err, 1.0e-9, "analytic", 2.0 / 6.0,
                    subject=("purification",), reference="exact canonical particle number <n> = N_e / N"),
    )
    ok = bool(
        pur_spin.used_rcm_ordering
        and within(0.0, float(ext_uncomp.mpo_bond_dim_raw) - float(pur_spin.mpo_bond_dim_compressed) - 1.0)
        and tj_pur.used_rcm_ordering
        and within(0.0, float(tj_pur.mpo_bond_dim_raw or 0) - float(tj_pur.mpo_bond_dim_compressed or 99) - 1.0)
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
    #    Compare BOTH exact raw-mesh parity and the public refined `phase_stiffness_tensor` (X4-7/X8-15).
    stiff_res = sn.compute_superfluid_stiffness(bdg_c)
    stiff_raw_t = stiff_res.phase_stiffness_tensor_raw_mesh if stiff_res.phase_stiffness_tensor_raw_mesh is not None else stiff_res.phase_stiffness_tensor
    js_xx = float(stiff_raw_t[0, 0])
    js_xx_ref = float(stiff_res.phase_stiffness_tensor[0, 0])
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
    # Also verify the refined public `phase_stiffness_tensor` against an independent 40x40 twisted FD (X4-7/X8-15).
    kf_ref = fp._mesh_k(40, 40)
    dk_ref = sn._resize_delta_fourier(bdg_c.delta_k, (40, 40)).reshape(-1, 2, 2)

    def _twisted_grand_pot_ref(q_shift: float) -> float:
        dq_frac = np.array([q_shift / (2.0 * math.pi), 0.0], dtype=np.float64)
        hp = tb_tw.bloch(kf_ref + 0.5 * dq_frac) - bdg_c.mu * eye_tw
        hm = tb_tw.bloch(-kf_ref + 0.5 * dq_frac) - bdg_c.mu * eye_tw
        hb = np.empty((kf_ref.shape[0], 4, 4), dtype=np.complex128)
        hb[:, :2, :2] = hp
        hb[:, 2:, 2:] = -np.swapaxes(hm, -1, -2)
        hb[:, :2, 2:] = dk_ref
        hb[:, 2:, :2] = np.conj(np.swapaxes(dk_ref, -1, -2))
        hb = 0.5 * (hb + np.conj(np.swapaxes(hb, -1, -2)))
        ev = np.linalg.eigvalsh(hb)
        return float(-bdg_c.kT * np.sum(np.logaddexp(0.0, -ev / bdg_c.kT)) / kf_ref.shape[0])

    js_fd_ref = (
        -_twisted_grand_pot_ref(2.0 * dq_tw)
        + 16.0 * _twisted_grand_pot_ref(dq_tw)
        - 30.0 * _twisted_grand_pot_ref(0.0)
        + 16.0 * _twisted_grand_pot_ref(-dq_tw)
        - _twisted_grand_pot_ref(-2.0 * dq_tw)
    ) / (12.0 * dq_tw * dq_tw)
    stiff_ref_rel = abs(js_xx_ref - js_fd_ref) / float(worst(1.0e-12, abs(js_fd_ref)))
    stiff_err = worst(abs(js_xx - js_fd), 0.0 if within(stiff_ref_rel, 2.0e-2) else stiff_ref_rel)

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

    # 5. Independent 1-band BCS self-consistent gap & condensation energy (NB-4)
    #    and non-constant B1g Raman pair-breaking Tsuneto sum (NR-14)
    wtb_bcs = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.15)
    u_bcs = 2.2
    kt_bcs = 0.06
    mu_bcs = -0.3
    nk_bcs = 16
    bdg_bcs = sn.run_nambu_bdg(
        wtb_bcs, fp.hubbard_kernel([0], U=-u_bcs), kT=kt_bcs, nk=nk_bcs, mu=mu_bcs,
        channel="singlet", pairing_source="bare", seed=seed,
    )
    k_1d = 2.0 * math.pi * np.arange(nk_bcs, dtype=np.float64) / float(nk_bcs)
    kx_b, ky_b = np.meshgrid(k_1d, k_1d, indexing="ij")
    xi_b = -2.0 * (np.cos(kx_b) + np.cos(ky_b)) - 4.0 * (-0.15) * np.cos(kx_b) * np.cos(ky_b) - mu_bcs
    d_bcs = 0.4
    for _ in range(400):
        ek_b = np.hypot(xi_b, d_bcs)
        d_next = float(u_bcs * np.mean(d_bcs / (2.0 * ek_b) * np.tanh(ek_b / (2.0 * kt_bcs))))
        if abs(d_next - d_bcs) < 1.0e-14:
            d_bcs = d_next
            break
        d_bcs = d_next
    ek_b = np.hypot(xi_b, d_bcs)
    om_sc = float(np.mean(xi_b - ek_b - 2.0 * kt_bcs * np.logaddexp(0.0, -ek_b / kt_bcs)) + d_bcs * d_bcs / u_bcs)
    om_n = float(np.mean(xi_b - np.abs(xi_b) - 2.0 * kt_bcs * np.logaddexp(0.0, -np.abs(xi_b) / kt_bcs)))
    d_om_bcs = om_sc - om_n
    bcs_gap_err = worst(
        abs(float(bdg_bcs.max_gap) - d_bcs) / worst(1.0e-12, d_bcs),
        abs(float(bdg_bcs.condensation_energy) - d_om_bcs) / worst(1.0e-12, abs(d_om_bcs)),
    )

    eta_ram = 0.08
    ram_b1g = sn.compute_superconducting_electronic_raman(
        bdg_bcs, channels=("B1g",), omega_max=1.5, n_omega=31, eta=eta_ram
    )
    g_b1g = np.cos(kx_b) - np.cos(ky_b)
    w_ts = (g_b1g * g_b1g) * (d_bcs * d_bcs / (ek_b * ek_b)) * np.tanh(ek_b / (2.0 * kt_bcs))
    z_ram = ram_b1g.omegas[:, None] + 1.0j * eta_ram
    e2_flat = (2.0 * ek_b).reshape(1, -1)
    w_flat = w_ts.reshape(1, -1)
    chi_ts = -np.mean(w_flat * (1.0 / (z_ram - e2_flat) - 1.0 / (z_ram + e2_flat)), axis=1)
    im_ts = np.maximum(0.0, np.imag(chi_ts))
    raman_b1g_scale = float(worst(1.0e-6, np.abs(im_ts)))
    raman_b1g_err = float(worst(np.abs(ram_b1g.chi_imag_screened["B1g"] - im_ts))) / raman_b1g_scale

    hs_violation = worst(
        worst(0.0, 1.20 - hs_s),   # tuned: isotropic s-wave coherence peak > 1.20
        worst(0.0, hs_d - 1.05),   # tuned: nodal d-wave coherence peak suppressed < 1.05
        worst(0.0, hs_spm - 1.08),  # tuned: sign-reversing s+- coherence peak suppressed < 1.08
    )
    disc = worst(delta0_err, cpp_py_err, bcs_rel_err, yosida_lo, stiff_err, raman_const_err, bcs_gap_err, raman_b1g_err, hs_violation)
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
        CheckRecord("nambu_bdg_vs_independent_bcs_gap_and_condensation", bcs_gap_err, 1.0e-6, "independent_implementation",
                    1.0, subject=("superconducting_nambu",), against=("inline_lattice_sum",),
                    reference="independent 1-band attractive-Hubbard BCS gap equation & grand-potential condensation energy",
                    exact_reference="free_fermion"),
        CheckRecord("peierls_superfluid_stiffness_vs_twisted_fd", stiff_err, 1.0e-8, "independent_implementation",
                    abs(js_fd), subject=("superconducting_nambu",), against=("inline_lattice_sum",),
                    reference="5-point twisted-phase grand-potential 2nd derivative d^2 Omega / dq^2", exact_reference="free_fermion"),
        CheckRecord("raman_constant_vertex_backflow_screening", raman_const_err, 1.0e-11, "analytic",
                    raman_scale, subject=("superconducting_nambu",),
                    reference="particle-number conservation: constant Raman vertex screens identically to zero"),
        CheckRecord("raman_b1g_pair_breaking_vs_tsuneto_sum", raman_b1g_err, 1.0e-7, "independent_implementation",
                    1.0, subject=("superconducting_nambu",), against=("inline_lattice_sum",),
                    reference="independent B1g effective-mass Tsuneto pair-breaking bubble sum",
                    exact_reference="free_fermion"),
        CheckRecord("hebel_slichter_coherence_hierarchy", hs_violation, 1.0e-12, "literature", 1.0,
                    subject=("superconducting_nambu",),
                    note="matched-broadening (eta_nmr=0.08) qualitative hierarchy: s_++ > 1.20, d-wave < 1.05, s_+- < 1.08",
                    reference="Hebel & Slichter, Phys. Rev. 113, 1504 (1959): BCS Type-II coherence factor enhances s_++ and suppresses sign-changing d/s_+-"),
    )
    ok = bool(
        within(delta0_err, 1.0e-11)
        and within(cpp_py_err, 1.0e-11)
        and within(bcs_rel_err, tol)
        and within(bcs_gap_err, 1.0e-6)
        and within(yosida_lo, 5.0e-3)
        and within(stiff_err, 1.0e-8)
        and within(raman_const_err, 1.0e-11)
        and within(raman_b1g_err, 1.0e-7)
        and within(hs_violation, 1.0e-12)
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


def _suite_dynamic_fluctuations_flex_and_nmr(seed: int) -> CrossCheckItem:
    """
    24th canonical cross-verification suite covering all remaining correlated-electron modules:
      - `fluctuation_filon` & `fluctuation_dynamic`: graded-panel LGL-Filon quadrature vs exact band sum
        on a non-periodic 2-orbital model;
      - `fluctuation_eliashberg` & `fluctuation_instability`: static-vertex log identity, Allen-Dynes (1975)
        strong-coupling Einstein asymptote, and instability-root verification against direct band-sum Eliashberg;
      - `fluctuation_flex_gap` & `fluctuation_flex_hf`: attractive-Hubbard bare pair bubble & HF dn/dh vs RPA;
      - `fluctuation_nmr`: free-electron U=0 Korringa relation & Moriya form-factor rate parity;
      - `impurity`: SingleImpurityAndersonChain U=0 exact quadratic free-fermion & interacting FermionGraphModel ED.
    """
    from . import abinitio as ab
    from . import fluctuation_dynamic as fd
    from . import fluctuation_eliashberg as fe
    from . import fluctuation_flex_gap as fg
    from . import fluctuation_flex_hf as fh
    from . import fluctuation_instability as fi
    from . import fluctuation_nmr as fn
    from . import fluctuation_pairing as fp
    from . import impurity as imp_mod
    from . import lattice_graph as lg
    from . import resonance as res_mod

    t0 = time.perf_counter()

    def _two_orb_wtb(field: np.ndarray | None = None) -> ab.WannierTightBinding:
        on = np.array([[0.2, 0.15], [0.15, -0.3]], dtype=np.complex128)
        if field is not None:
            on = on + field
        hx = np.array([[-1.0, 0.1], [0.1, -0.6]], dtype=np.complex128)
        hy = np.array([[-0.8, -0.1], [-0.1, -0.5]], dtype=np.complex128)
        blocks = {(0, 0, 0): on, (1, 0, 0): hx, (-1, 0, 0): hx.T, (0, 1, 0): hy, (0, -1, 0): hy.T}
        keys = sorted(blocks)
        return ab.WannierTightBinding(
            num_wann=2,
            r_vectors=np.array(keys, dtype=np.int64),
            ndegen=np.ones(len(keys), dtype=np.int64),
            h_r_meV=np.array([blocks[k] for k in keys], dtype=np.complex128),
            orbital_site_indices=[0, 0],
            orbital_labels=["a", "b"],
        )

    # 1. Graded-panel Filon vs exact direct band sum on non-periodic 2-orbital site
    wtb2o = _two_orb_wtb()
    ns2o = fp.normal_state(wtb2o, nk=6, kT=0.04, density=1.55)
    pb2o = fp.same_site_pairs(ns2o.orbital_site_indices)
    d_fil = fd.matsubara_bare_susceptibility(ns2o, pb2o, n_matsubara=12, method="filon", filon_tol=1.0e-10)
    d_dir = fd.matsubara_bare_susceptibility(ns2o, pb2o, n_matsubara=12, method="direct")
    filon_scale = float(worst(1.0e-12, np.abs(d_dir.x0)))
    filon_err = float(worst(np.abs(d_fil.x0 - d_dir.x0)))

    # 2. Eliashberg static-vertex log identity & Allen-Dynes (1975) strong-coupling Einstein asymptote
    rng_el = np.random.default_rng(int(seed) + 1)
    n_fs_el, n_mat_el = 8, 12
    w_el = rng_el.uniform(0.5, 1.5, n_fs_el)
    g_el = rng_el.standard_normal((n_fs_el, n_fs_el))
    g_el = 0.5 * (g_el + g_el.T)
    ref_stat = float(np.sort(np.linalg.eigvalsh(-np.sqrt(w_el)[:, None] * g_el * np.sqrt(w_el)[None, :]))[-1])
    stat_expect = fe.static_log_factor(n_mat_el) * ref_stat
    sol_stat, _ = fe.solve_linearized_eliashberg(
        w_el, np.broadcast_to(g_el, (2 * n_mat_el, n_fs_el, n_fs_el)), kT=0.05, n_matsubara=n_mat_el, n_eig=1, method="dense"
    )
    stat_log_err = abs(float(sol_stat.eigenvalues[0]) - stat_expect)

    # Allen & Dynes, PRB 12, 905 (1975): T_c / Omega_E -> 0.1827 sqrt(lambda) as lambda -> infinity
    lam_ad = 800.0
    kt_ad = 0.1827 * math.sqrt(lam_ad)
    n_ad = 64
    om_ad = 2.0 * math.pi * kt_ad * np.arange(2 * n_ad, dtype=np.float64)
    k_ad = lam_ad / (1.0 + om_ad * om_ad)
    sol_ad, _ = fe.solve_linearized_eliashberg(
        [1.0], -k_ad[:, None, None], normal_kernel=k_ad[:, None, None], kT=kt_ad, n_matsubara=n_ad, n_eig=1, method="dense"
    )
    ad_err = abs(float(sol_ad.eigenvalues[0]) - 1.0)

    # 3. Fixed-cutoff pairing-instability root verified against direct band-sum Eliashberg
    wtb1 = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.2)
    kern_inst = fp.hubbard_kernel([0], 1.65)
    om_cut_inst = 12.0
    lam_hi_i = float(fe.run_linearized_eliashberg(
        fp.normal_state(wtb1, nk=12, kT=0.18, density=0.86), kern_inst,
        n_matsubara=fi.matsubara_count_for_cutoff(0.18, om_cut_inst, n_min=12), nk_fs=12,
        dynamic_method="filon", solve_comparison_variants=False,
    )["eigenvalues"][0])
    lam_lo_i = float(fe.run_linearized_eliashberg(
        fp.normal_state(wtb1, nk=12, kT=0.06, density=0.86), kern_inst,
        n_matsubara=fi.matsubara_count_for_cutoff(0.06, om_cut_inst, n_min=12), nk_fs=12,
        dynamic_method="filon", solve_comparison_variants=False,
    )["eigenvalues"][0])
    target_lam = 0.5 * (lam_hi_i + lam_lo_i)
    inst = fi.find_pairing_instability_temperature(
        wtb1,
        kern_inst,
        kT_min=0.06,
        kT_max=0.18,
        density=0.86,
        solver="eliashberg",
        nk=12,
        nk_fs=12,
        target_eigenvalue=target_lam,
        omega_cutoff=om_cut_inst,
        n_freq_min=12,
        n_coarse_steps=4,
        kt_rel_tol=5.0e-3,
        lambda_abs_tol=1.0e-3,
        dynamic_method="filon",
        seed=seed,
    )
    kt_star = float(inst.approximation_instability_kT)
    ns_inst = fp.normal_state(wtb1, nk=12, kT=kt_star, density=0.86)
    n_f_inst = fi.matsubara_count_for_cutoff(kt_star, float(inst.omega_cutoff_target), n_min=12, n_max=512)
    el_dir = fe.run_linearized_eliashberg(
        ns_inst, kern_inst, n_matsubara=n_f_inst, nk_fs=12, dynamic_method="direct", solve_comparison_variants=False
    )
    inst_dir_err = abs(float(el_dir["eigenvalues"][0]) - target_lam)

    # 4. FLEX gap equation bare attractive-Hubbard limit vs exact band particle-particle pair bubble
    wtb_bi = fp.layered_stack_wannier(n_layers=2, t=1.0, t_prime=-0.2, t_perp=0.8)
    kt_pp = 0.30
    ns_pp = fp.normal_state(wtb_bi, nk=8, kT=kt_pp, density=1.7)
    n1_pp, n2_pp = ns_pp.nk
    i1_pp, i2_pp = (-np.arange(n1_pp)) % n1_pp, (-np.arange(n2_pp)) % n2_pp
    v_pp, e_pp = ns_pp.evecs, ns_pp.xi
    vm_pp, em_pp = v_pp[i1_pp][:, i2_pp], e_pp[i1_pp][:, i2_pp]
    x_pp, y_pp = e_pp[..., :, None], em_pp[..., None, :]
    lind_pp = (1.0 - fp._fermi(x_pp / kt_pp) - fp._fermi(y_pp / kt_pp)) / (x_pp + y_pp)
    pi_pp = np.einsum("ijan,ijcn,ijam,ijcm,ijnm->ac", v_pp, np.conj(v_pp), vm_pp, np.conj(vm_pp), lind_pp) / (n1_pp * n2_pp)
    exact_pp = float(np.sort(np.linalg.eigvals(pi_pp).real)[-1])
    kern_pp = fp.hubbard_kernel(ns_pp.orbital_site_indices, -1.0)
    ref_pp = fg.noninteracting_reference(wtb_bi, kern_pp, kT=kt_pp, density=1.7, nk=8, n_freq=64)
    sol_pp = fg.solve_flex_gap(ref_pp, vertex="bare", n_eig=1, max_iter=20, use_cpp=False)
    pp_err = abs(float(sol_pp.eigenvalues[0]) - exact_pp)

    # 5. FLEX+HF finite-difference dn/dh vs constrained static charge RPA
    kern_hf = fp.kanamori_kernel([0, 0], 0.9, 0.2)
    pb_hf = kern_hf.pairs
    f_hf, s_hf = np.asarray(pb_hf.first), np.asarray(pb_hf.second)
    kw_hf = dict(kT=0.25, density=1.6, nk=6, n_freq=32, mode="full", dynamic=False, hf_tol=1.0e-11, hf_max_iter=300, use_cpp=False)
    base_hf = fh.run_flex_hartree_fock(wtb2o, kern_hf, **kw_hf)
    x0_hf = base_hf.flex.x0[0][0, 0]
    chi_c_hf = np.linalg.solve(np.eye(pb_hf.size) + x0_hf @ kern_hf.u_charge, x0_hf)
    one_hf = np.array([1.0 if f_hf[p] == s_hf[p] else 0.0 for p in range(pb_hf.size)])
    fld_hf = np.array([[0.3, 0.2], [0.2, -0.7]], dtype=np.complex128)
    step_hf = 1.0e-4
    dm_p = fh.run_flex_hartree_fock(_two_orb_wtb(step_hf * fld_hf), kern_hf, **kw_hf).density_matrix
    dm_m = fh.run_flex_hartree_fock(_two_orb_wtb(-step_hf * fld_hf), kern_hf, **kw_hf).density_matrix
    dn_hf = ((dm_p - dm_m) / (2.0 * step_hf))[s_hf, f_hf]
    h_hf = fld_hf[s_hf, f_hf]
    lam_hf = -(one_hf @ chi_c_hf @ h_hf) / (one_hf @ chi_c_hf @ one_hf)
    exp_hf = -chi_c_hf @ (h_hf + lam_hf * one_hf)
    hf_scale = float(worst(1.0e-6, np.abs(exp_hf)))
    hf_err = float(worst(np.abs(dn_hf - exp_hf)))

    # 6. Fluctuation NMR U=0 Korringa relation & Moriya form-factor rate parity
    ns_nmr = fp.normal_state(
        fp.layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0),
        nk=64,
        kT=0.05,
        density=0.6,
        energy_unit="t",
    )
    site_nmr = fn.NuclearSite("X", 10.0, [(0, (0, 0), 5.0)])
    out_kor = fn.nmr_observables(ns_nmr, fp.hubbard_kernel([0], 0.0), [site_nmr], energy_unit_eV=0.4)
    kor_err = abs(float(out_kor["nuclei"][0]["korringa_ratio"]) - 1.0)

    ns_mor = fp.normal_state(wtb1, nk=16, kT=0.08, density=0.80)
    kern_mor = fp.hubbard_kernel([0], 1.2)
    unit_mev = 250.0
    eta_mor = 1.0e-3
    y_mor = fn.rpa_spin_spectral_slope(ns_mor, kern_mor, eta=eta_mor)["y_spin"][:, :, 0, 0].real.reshape(-1) / (unit_mev ** 2)
    i_m, j_m = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    q_m = 2.0 * math.pi * np.stack([i_m.reshape(-1), j_m.reshape(-1)], axis=1) / 16.0
    s_tot_m = 3.0 * 4.0 * (ns_mor.kT * unit_mev) * y_mor
    bonds_m = [((0.0, 0.0), 2.0), ((1.0, 0.0), 2.0)]
    ref_mor = float(res_mod.moriya_t1_form_factor_rate(q_m, s_tot_m, bonds_m, gamma_MHz_per_T=10.0)["nmr_inv_t1_s_inv"])
    site_mor = fn.NuclearSite("X", 10.0, [(0, (0, 0), 2.0), (0, (1, 0), 2.0)])
    out_mor = fn.nmr_observables(ns_mor, kern_mor, [site_mor], energy_unit_eV=0.25, eta=eta_mor, check_broadening=False)
    mor_err = abs(float(out_mor["nuclei"][0]["inv_T1_s_inv"]) - ref_mor)

    # 7. SingleImpurityAndersonChain: U=0 exact 1-body free-fermion & interacting FermionGraphModel ED
    siam_0 = imp_mod.SingleImpurityAndersonChain(
        n_sites=6, bc="open", t=1.0, V_hyb=0.65, U=0.0, eps_f=-0.35, n_up=3, n_down=3
    )
    ed_s0 = siam_0.exact_sector_ed(compute_gap=False)
    h1_s0 = np.zeros((6, 6), dtype=np.float64)
    h1_s0[0, 0] = -0.35
    h1_s0[0, 1] = h1_s0[1, 0] = -0.65
    for idx_b in range(1, 5):
        h1_s0[idx_b, idx_b + 1] = h1_s0[idx_b + 1, idx_b] = -1.0
    ev_s0, vec_s0 = np.linalg.eigh(h1_s0)
    e0_ff = 2.0 * float(np.sum(ev_s0[:3]))
    nf_up = float(np.sum(vec_s0[0, :3] ** 2))
    s2_ff = 1.5 * nf_up * (1.0 - nf_up)
    imp_u0_err = worst(abs(float(ed_s0["energy"]) - e0_ff), abs(float(ed_s0["impurity_s2"]) - s2_ff))

    siam_int = imp_mod.SingleImpurityAndersonChain(
        n_sites=4, bc="open", t=1.0, V_hyb=0.55, U=4.2, eps_f=-2.1, n_up=2, n_down=2
    )
    ed_si = siam_int.exact_sector_ed(compute_gap=False)
    fg_si = lg.FermionGraphModel(
        4,
        [(0, 1, 0.55), (1, 2, 1.0), (2, 3, 1.0)],
        U=[4.2, 0.0, 0.0, 0.0],
        onsite_potentials=[-2.1, 0.0, 0.0, 0.0],
        n_up=2,
        n_down=2,
    ).exact_sector_ed(compute_gap=False)
    imp_int_err = abs(float(ed_si["energy"]) - float(fg_si["energy"]))

    # 8. Two-Particle Self-Consistent (TPSC) Pauli sum rules, particle-hole symmetry, Galitskii-Migdal & FLEX weak-U parity
    from . import fluctuation_flex as ff_mod
    from . import tpsc_correlations as tpsc_mod

    wtb_tpsc = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=0.0, t_perp=0.0)
    tpsc_08 = tpsc_mod.run_tpsc(wtb_tpsc, U=4.0, nk=8, kT=0.25, density=0.80, n_freq=64, compute_self_energy=True)
    tpsc_12 = tpsc_mod.run_tpsc(wtb_tpsc, U=4.0, nk=8, kT=0.25, density=1.20, n_freq=64, compute_self_energy=False)
    tpsc_u_scale = float(tpsc_08.u_spin_sites[0])
    tpsc_mw_pen = 0.0 if (tpsc_08.alpha_spin_bare_rpa > 1.0 and tpsc_08.alpha_spin_tpsc < 1.0) else 1.0e9
    tpsc_pauli_ph_err = (
        worst(
            tpsc_08.pauli_sum_rule_residual,
            tpsc_08.ansatz_residual,
            tpsc_12.pauli_sum_rule_residual,
            abs(float(tpsc_08.u_spin_sites[0]) - float(tpsc_12.u_spin_sites[0])),
            abs(float(tpsc_08.u_charge_sites[0]) - float(tpsc_12.u_charge_sites[0])),
        )
        + tpsc_mw_pen
    )
    assert tpsc_08.galitskii_migdal_potential_energy is not None
    tpsc_gm_scale = abs(float(tpsc_08.ansatz_potential_energy))
    tpsc_near = tpsc_mod.run_tpsc(
        wtb_tpsc, U=4.0, nk=16, kT=0.15, density=1.0, n_freq=32, compute_self_energy=True
    )

    tpsc_wk = tpsc_mod.run_tpsc(wtb_tpsc, U=0.06, nk=6, kT=0.25, density=0.70, n_freq=48, compute_self_energy=True)
    flx_wk = ff_mod.run_flex(
        wtb_tpsc, fp.hubbard_kernel([0], 0.06), kT=0.25, density=0.70, nk=6, n_freq=48, tol=1.0e-11, max_iter=80
    )
    assert tpsc_wk.sigma_tpsc is not None
    mid_wk = slice(48 - 8, 48 + 8)
    tpsc_wk_scale = float(np.max(np.abs(flx_wk.sigma[mid_wk])))
    tpsc_wk_err = float(np.max(np.abs(tpsc_wk.sigma_tpsc[mid_wk] - flx_wk.sigma[mid_wk])))

    # 3D critical singular-cell Green integral vs exact 1D analytic reduction 24 * int_0^{arsinh(1)} arctan(tanh t) dt,
    # plus 3D TPSC fluctuation suppression 0 < T_SDW^TPSC(t_z=0.4) < T_SDW^TPSC(t_z=1.0) < T_SDW^RPA(t_z=1.0)
    from . import fluctuation_filon as ff_filon

    x_gl16, w_gl16 = ff_filon._gauss_legendre(16)
    t_max_cube = math.asinh(1.0)
    t_gl = 0.5 * t_max_cube * (x_gl16 + 1.0)
    cube_green_exact = 24.0 * 0.5 * t_max_cube * float(np.dot(w_gl16, np.arctan(np.tanh(t_gl))))
    cube_green_sch = tpsc_mod._schwinger_3d_cell_integral(0.0, 1.0, 1.0, 1.0)
    wtb_3d_cc = tpsc_mod.quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=1.0)
    wtb_q2d_cc = tpsc_mod.quasi2d_periodic_wannier(t=1.0, t_prime=0.0, t_z=0.15)
    ord_3d_cc = tpsc_mod.find_tpsc_3d_ordering_temperature(
        wtb_3d_cc, U=4.0, density=1.0, nk=(6, 6, 6), kT_min=0.05, kT_max=2.0, n_freq=24, tol_kT=2.0e-3
    )
    ord_q2d_cc = tpsc_mod.find_tpsc_3d_ordering_temperature(
        wtb_q2d_cc, U=4.0, density=1.0, nk=(6, 6, 6), kT_min=0.05, kT_max=2.0, n_freq=24, tol_kT=2.0e-3
    )
    tpsc_3d_pen = (
        0.0
        if (
            ord_3d_cc.bracket_converged
            and ord_q2d_cc.bracket_converged
            and within(0.0, float(ord_q2d_cc.kT_sdw_tpsc) - 1.0e-9)
            and within(0.0, float(ord_3d_cc.kT_sdw_tpsc) - float(ord_q2d_cc.kT_sdw_tpsc) - 1.0e-9)
            and within(0.0, float(ord_3d_cc.kT_sdw_rpa) - float(ord_3d_cc.kT_sdw_tpsc) - 1.0e-9)
        )
        else 1.0e9
    )
    tpsc_3d_err = abs(cube_green_sch - cube_green_exact) + tpsc_3d_pen
    tpsc_3d_gm = tpsc_mod.run_tpsc(
        wtb_3d_cc, U=4.0, nk=(6, 6, 6), kT=1.03 * ord_3d_cc.kT_sdw_tpsc, density=1.0, n_freq=32, compute_self_energy=True
    )
    assert (
        tpsc_08.galitskii_migdal_consistency_error is not None
        and tpsc_near.galitskii_migdal_consistency_error is not None
        and tpsc_3d_gm.galitskii_migdal_consistency_error is not None
    )
    tpsc_gm_pen = (
        0.0
        if (
            tpsc_08.converged
            and tpsc_near.converged
            and within(1.0 - float(tpsc_near.alpha_spin_tpsc), 0.05)
            and tpsc_3d_gm.converged
            and not tpsc_3d_gm.ordered_3d_sdw
        )
        else 1.0e9
    )
    tpsc_gm_err = (
        worst(
            float(tpsc_08.galitskii_migdal_consistency_error),
            float(tpsc_near.galitskii_migdal_consistency_error),
            float(tpsc_3d_gm.galitskii_migdal_consistency_error),
        )
        + tpsc_gm_pen
    ) * tpsc_gm_scale

    # Spinor Pauli-channel TPSC at zero SOC vs spinless TPSC parity
    from . import spin_orbit_pairing as sop_mod

    wtb_sp_cc = fp.layered_stack_wannier(n_layers=1, t=1.0, t_prime=-0.20, t_perp=0.0)
    tpsc_ref_cc = tpsc_mod.run_tpsc(wtb_sp_cc, U=3.5, nk=(6, 6), kT=0.25, density=0.85, n_freq=32, compute_self_energy=False)
    stb_su2_cc = sop_mod.SpinorTightBinding.from_spinless_wannier(wtb_sp_cc, ising_soc=0.0, rashba_soc=0.0)
    tpsc_sp_cc = tpsc_mod.run_spinor_tpsc(stb_su2_cc, U=3.5, nk=(6, 6), kT=0.25, density=0.85, n_freq=32)
    tpsc_sp_scale = float(tpsc_ref_cc.u_spin_sites[0])
    tpsc_sp_err = worst(
        abs(float(tpsc_sp_cc.u_spin_sites[0]) - float(tpsc_ref_cc.u_spin_sites[0])),
        abs(float(tpsc_sp_cc.u_charge_sites[0]) - float(tpsc_ref_cc.u_charge_sites[0])),
        abs(float(tpsc_sp_cc.double_occupancy_orbitals[0]) - float(tpsc_ref_cc.double_occupancy_orbitals[0])),
        abs(float(tpsc_sp_cc.local_spin_sq_xyz[0, 2]) - float(tpsc_sp_cc.local_spin_sq_xyz[0, 0])),
        tpsc_sp_cc.pauli_sum_rule_residual,
    )

    checks = (
        CheckRecord("filon_vs_direct_band_sum_nonperiodic", filon_err, 1.0e-8 * filon_scale, "independent_implementation",
                    filon_scale, subject=("fluctuation_filon", "fluctuation_dynamic"), against=("fluctuation_dynamic",),
                    reference="exact band-pair Matsubara Lindhard sum (method='direct')", exact_reference="free_fermion"),
        CheckRecord("eliashberg_static_vertex_log_identity", stat_log_err, 1.0e-10 * abs(stat_expect), "analytic",
                    abs(stat_expect), subject=("fluctuation_eliashberg",),
                    reference="lambda_dyn(Gamma_0, Z=1) = lambda_static * sum_{n<N} 2/(2n+1)"),
        CheckRecord("eliashberg_allen_dynes_1975_einstein", ad_err, 5.0e-3, "literature", 1.0,
                    subject=("fluctuation_eliashberg",),
                    reference="Allen & Dynes, PRB 12, 905 (1975): strong-coupling Einstein T_c = 0.1827 Omega_E sqrt(lambda)"),
        CheckRecord("instability_root_vs_direct_eliashberg", inst_dir_err, 5.0e-3 * target_lam, "independent_implementation",
                    target_lam, subject=("fluctuation_instability", "fluctuation_eliashberg"), against=("fluctuation_dynamic",),
                    reference="direct band-sum linearized Eliashberg at kT_inst", exact_reference="free_fermion"),
        CheckRecord("flex_gap_bare_vs_exact_pair_bubble", pp_err, 1.0e-5 * abs(exact_pp), "analytic", abs(exact_pp),
                    subject=("fluctuation_flex_gap",), reference="exact band particle-particle pair bubble Pi_pp(q=0)"),
        CheckRecord("flex_hf_dn_dh_vs_constrained_rpa", hf_err, 1.0e-3 * hf_scale, "independent_implementation", hf_scale,
                    subject=("fluctuation_flex_hf",), against=("fluctuation_pairing",),
                    reference="particle-conserving static charge RPA -(1 + X0 U^c)^{-1} X0"),
        CheckRecord("fluctuation_nmr_u0_korringa_relation", kor_err, 3.0e-2, "analytic", 1.0,
                    subject=("fluctuation_nmr",), reference="free-electron Korringa product T1 T K_s^2 = S_K"),
        CheckRecord("fluctuation_nmr_vs_moriya_form_factor", mor_err, 1.0e-4 * abs(ref_mor), "independent_implementation",
                    abs(ref_mor), subject=("fluctuation_nmr",), against=("resonance",),
                    reference="moriya_t1_form_factor_rate q-space sum"),
        CheckRecord("impurity_siam_u0_vs_free_fermion", imp_u0_err, 1.0e-10 * abs(e0_ff), "analytic", abs(e0_ff),
                    subject=("impurity",), reference="exact 6-site quadratic Slater determinant E0 and Wick <S_f^2>"),
        CheckRecord("impurity_siam_interacting_vs_fermion_graph_ed", imp_int_err, 1.0e-8 * abs(float(fg_si["energy"])),
                    "independent_implementation", abs(float(fg_si["energy"])), subject=("impurity",),
                    against=("lattice_graph",), reference="FermionGraphModel canonical sector ED", exact_reference="ED"),
        CheckRecord("tpsc_pauli_sum_rule_and_particle_hole_symmetry", tpsc_pauli_ph_err, 1.0e-8 * tpsc_u_scale,
                    "analytic", tpsc_u_scale, subject=("tpsc_correlations",),
                    reference="exact Pauli local-moment sum rule D_spin == D_charge, Mermin-Wagner alpha_S < 1, and bipartite PH symmetry n <-> 2 - n"),
        CheckRecord("tpsc_galitskii_migdal_potential_energy_identity", tpsc_gm_err, 1.5e-2 * tpsc_gm_scale,
                    "analytic", tpsc_gm_scale, subject=("tpsc_correlations",),
                    reference="Vilk-Tremblay Galitskii-Migdal identity Tr[Sigma^(1) G^(0)] == U (D^* - n^2 / 4) across 2D near-critical (1 - U_sp chi_0 < 0.05) and 3D T > T_SDW"),
        CheckRecord("tpsc_weak_coupling_self_energy_vs_flex", tpsc_wk_err, 2.5e-2 * tpsc_wk_scale,
                    "independent_implementation", tpsc_wk_scale, subject=("tpsc_correlations",),
                    against=("fluctuation_flex",), reference="weak-coupling (U = 0.06 t) O(U^2) self-energy parity with fluctuation_flex.run_flex"),
        CheckRecord("tpsc_3d_critical_cell_green_integral_and_ordering", tpsc_3d_err, 1.0e-10 * cube_green_exact,
                    "analytic", cube_green_exact, subject=("tpsc_correlations",),
                    reference="exact 3D singular-cell integral 24 * int_0^{arsinh(1)} arctan(tanh t) dt and 3D TPSC ordering 0 < T_SDW^TPSC(t_z) < T_SDW^RPA"),
        CheckRecord("tpsc_spinor_pauli_su2_parity_vs_spinless_tpsc", tpsc_sp_err, 1.0e-9 * tpsc_sp_scale,
                    "independent_implementation", tpsc_sp_scale, subject=("tpsc_correlations",),
                    against=("spin_orbit_pairing",), reference="4P x 4P spinor Pauli-channel TPSC at zero SOC vs spinless run_tpsc"),
    )
    disc = worst(
        filon_err / filon_scale,
        ad_err,
        inst_dir_err / target_lam,
        pp_err / abs(exact_pp),
        hf_err / hf_scale,
        kor_err,
        imp_int_err,
        tpsc_pauli_ph_err / tpsc_u_scale,
        tpsc_gm_err / tpsc_gm_scale,
        tpsc_wk_err / tpsc_wk_scale,
        tpsc_3d_err / cube_green_exact,
        tpsc_sp_err / tpsc_sp_scale,
    )
    tol = 3.0e-2
    return CrossCheckItem(
        suite="dynamic_fluctuations_flex_and_nmr",
        title="Filon Quadrature, Eliashberg/Allen-Dynes, Instability Root, FLEX Gap/HF, Korringa NMR & SIAM",
        methods_compared=("LGL_Filon", "Direct_Band_Sum", "Eliashberg_Instability", "FLEX_Gap_HF", "Korringa_Moriya_NMR", "SIAM_ED"),
        metric_name="max relative discrepancy across Filon, Allen-Dynes, instability, FLEX gap/HF, Korringa NMR & SIAM",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(all(c.passed for c in checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        details={
            "filon_rel_err": filon_err / filon_scale,
            "eliashberg_static_log_err": stat_log_err,
            "allen_dynes_err": ad_err,
            "instability_direct_err": inst_dir_err,
            "flex_gap_pp_err": pp_err,
            "flex_hf_rpa_rel_err": hf_err / hf_scale,
            "korringa_err": kor_err,
            "moriya_rel_err": mor_err / abs(ref_mor),
            "impurity_u0_err": imp_u0_err,
            "impurity_int_err": imp_int_err,
            "tpsc_pauli_ph_err": tpsc_pauli_ph_err,
            "tpsc_gm_rel_err": tpsc_gm_err / tpsc_gm_scale,
            "tpsc_weak_flex_rel_err": tpsc_wk_err / tpsc_wk_scale,
            "tpsc_3d_cube_green_rel_err": tpsc_3d_err / cube_green_exact,
            "tpsc_spinor_su2_rel_err": tpsc_sp_err / tpsc_sp_scale,
        },
    )


def _ruby_single_ion_strength_error(rank: int = 1) -> float:
    """
    Largest error of the single-ion line strengths `S* -> S` of `RubyPairModel` against the 6j formula for a spin
    tensor of the given `rank` on the excited ion, `4 (2S+1)(2S*+1) {3/2 S 3/2; S* 1/2 k}^2` (one orbital state, one
    parity). The operator has rank 1; `rank=2` is the negative control.
    """
    from .ruby_pair import RubyPairModel
    from .single_ion import wigner_6j

    # D = Delta_2E = 0: S and S* are good quantum numbers
    pm = RubyPairModel({"pair_type": "single_ion", "J": 44.6, "j": 0.0, "D": 0.0, "Dg_exc": 0.0, "Delta_2E": 0.0,
                        "single_ion_strength": 1.0})
    sol = pm.solve()
    s_g = np.array([row["S_nearest"] for row in sol["ground_levels"]])
    s_e = np.array([row["S_nearest"] for row in sol["excited_levels"]])
    errs = []
    for se in (1, 2):
        for sg in range(4):
            ref = 4.0 * (2 * sg + 1) * (2 * se + 1) * wigner_6j(1.5, sg, 1.5, se, 0.5, rank) ** 2
            # 2 orbital states x 2 parities, scaled by 5/4 (R = 1: total equal to the exchange-induced total)
            errs.append(abs(float(np.sum(sol["single_ion_weight_matrix"][np.ix_(s_g == sg, s_e == se)])) / (4.0 * 1.25) - ref))
    return float(worst(errs))


def _suite_defect_spin_decoherence_and_odmr(seed: int) -> CrossCheckItem:
    """
    25th canonical cross-verification suite covering solid-state defect spin decoherence, ODMR,
    stress couplings, ruby Cr3+ pairs, and Tanabe-Sugano (1954) d^3 literature secular matrices:
      `cce`, `p1_bath`, `open_system`, `pulsed_odmr`, `odmr_uncertainty`, `nv_stress`, `spin_stress`, `ruby_pair`, `single_ion`.
    """
    from . import abinitio as ab
    from . import cce as cce_mod
    from . import nv_stress as nvs
    from . import odmr_uncertainty as odmr_u
    from . import open_system as osys
    from . import p1_bath as pb_mod
    from . import pulsed_odmr as podmr
    from . import resonance as res_mod
    from . import ruby_pair as rpair
    from . import single_ion as sion
    from . import spin_stress as sstress

    _ = seed
    t0 = time.perf_counter()

    # 1. CCE-3 on 3 off-axis interacting 13C spins at low field (0.05 T) vs independent 16x16 exact coupled
    #    central-qubit + 3-nuclear-spin Hahn echo (exercises transverse ESEEM, L1 division, CCE-3, and unclamped factors)
    lat_c = np.diag([40.0, 40.0, 40.0])
    pts_c = [(1.6, 0.7, 1.9), (-1.1, 1.5, 2.1), (0.8, -1.4, 2.3)]
    sites_c = [ab.CrystalSite(i, f"C{i}", "C", tuple(np.array(p) / 40.0), p) for i, p in enumerate(pts_c)]
    b_z_c = 0.05
    sp_cce = cce_mod.CCESpec(
        structure_or_cif=ab.CrystalStructure(lat_c, sites_c),
        center_cart_A=(0.0, 0.0, 0.0),
        bath_radius_A=10.0,
        pair_cutoff_A=10.0,
        triple_cutoff_A=10.0,
        order=3,
        qubit_ms=(0.0, -1.0),
        g_electron=2.0028,
        quantization_axis=(0.0, 0.0, 1.0),
        b_ext_T=(0.0, 0.0, b_z_c),
        abundance_overrides={"13C": 1.0},
    )
    t_cce = np.linspace(0.0, 1.5, 9)
    r_cce = cce_mod.evaluate_cce_realization(sp_cce, t_cce, realization_seed=1, use_cpp=True)
    gam_13c = res_mod.NUCLEAR_ISOTOPES["13C"].gamma_MHz_per_T
    sx2 = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy2 = 0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz2 = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    id2 = np.eye(2, dtype=np.complex128)

    def _op4(mats: Sequence[np.ndarray]) -> np.ndarray:
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    ms_full = _op4([np.diag([0.0, -1.0]).astype(np.complex128), id2, id2, id2])
    i_ops4 = [[_op4([id2] + [s if k == n else id2 for k in range(3)]) for s in (sx2, sy2, sz2)] for n in range(3)]
    mu0_4pi, mu_b_si, h_si = 1.0e-7, 9.2740100783e-24, 6.62607015e-34
    h_16d = np.zeros((16, 16), dtype=np.complex128)
    for n_c in range(3):
        rv = np.asarray(pts_c[n_c], dtype=np.float64) * 1.0e-10
        rn = float(np.linalg.norm(rv))
        uh = rv / rn
        pref_a = mu0_4pi * 2.0028 * mu_b_si * (gam_13c * 1.0e6) / (rn ** 3)
        a_vec = pref_a * (3.0 * uh[2] * uh - np.array([0.0, 0.0, 1.0]))
        h_16d += ms_full @ (a_vec[0] * i_ops4[n_c][0] + a_vec[1] * i_ops4[n_c][1] + a_vec[2] * i_ops4[n_c][2])
        h_16d -= (gam_13c * 1.0e6 * b_z_c) * i_ops4[n_c][2]
    for n1 in range(3):
        for n2 in range(n1 + 1, 3):
            dv = (np.asarray(pts_c[n2], dtype=np.float64) - np.asarray(pts_c[n1], dtype=np.float64)) * 1.0e-10
            dn = float(np.linalg.norm(dv))
            du = dv / dn
            pref_d = mu0_4pi * h_si * ((gam_13c * 1.0e6) ** 2) / (dn ** 3)
            d_mat = pref_d * (np.eye(3) - 3.0 * np.outer(du, du))
            for a_i in range(3):
                for b_i in range(3):
                    if abs(d_mat[a_i, b_i]) > 0.0:
                        h_16d += d_mat[a_i, b_i] * (i_ops4[n1][a_i] @ i_ops4[n2][b_i])
    rho_coh = np.kron(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128), np.eye(8, dtype=np.complex128) / 8.0)
    pi_x4 = _op4([np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), id2, id2, id2])
    sig_rd4 = _op4([np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128), id2, id2, id2])
    ev_16, vec_16 = np.linalg.eigh(h_16d)
    l_16d = np.empty(t_cce.size, dtype=np.complex128)
    for it_c, tm_c in enumerate(t_cce):
        u_t = (vec_16 * np.exp(-1.0j * math.pi * ev_16 * (tm_c * 1.0e-3))) @ vec_16.conj().T
        u_ec = pi_x4 @ u_t @ pi_x4 @ u_t
        l_16d[it_c] = np.conj(np.trace(sig_rd4 @ (u_ec @ rho_coh @ u_ec.conj().T)))
    cce_err = float(worst(np.abs(r_cce["coherence_cce3"] - l_16d)))
    cce1_neg_ctrl = float(worst(np.abs(r_cce["coherence_cce1"] - l_16d)))

    # 1b. 2-spin off-axis CCE-2 vs exact 8D coupled density-matrix Hahn echo (exercises L_CCE1 pair-factor division)
    pts_c2 = pts_c[:2]
    sites_c2 = sites_c[:2]
    sp_cce2 = cce_mod.CCESpec(
        structure_or_cif=ab.CrystalStructure(lat_c, sites_c2),
        center_cart_A=(0.0, 0.0, 0.0),
        bath_radius_A=10.0,
        pair_cutoff_A=10.0,
        triple_cutoff_A=0.0,
        order=2,
        qubit_ms=(0.0, -1.0),
        g_electron=2.0028,
        quantization_axis=(0.0, 0.0, 1.0),
        b_ext_T=(0.0, 0.0, b_z_c),
        abundance_overrides={"13C": 1.0},
    )
    r_cce2 = cce_mod.evaluate_cce_realization(sp_cce2, t_cce, realization_seed=1, use_cpp=True)
    ms_full3 = _op4([np.diag([0.0, -1.0]).astype(np.complex128), id2, id2])
    i_ops3 = [[_op4([id2] + [s if k == n else id2 for k in range(2)]) for s in (sx2, sy2, sz2)] for n in range(2)]
    h_8d = np.zeros((8, 8), dtype=np.complex128)
    for n_c in range(2):
        rv = np.asarray(pts_c2[n_c], dtype=np.float64) * 1.0e-10
        rn = float(np.linalg.norm(rv))
        uh = rv / rn
        pref_a = mu0_4pi * 2.0028 * mu_b_si * (gam_13c * 1.0e6) / (rn ** 3)
        a_vec = pref_a * (3.0 * uh[2] * uh - np.array([0.0, 0.0, 1.0]))
        h_8d += ms_full3 @ (a_vec[0] * i_ops3[n_c][0] + a_vec[1] * i_ops3[n_c][1] + a_vec[2] * i_ops3[n_c][2])
        h_8d -= (gam_13c * 1.0e6 * b_z_c) * i_ops3[n_c][2]
    dv12 = (np.asarray(pts_c2[1], dtype=np.float64) - np.asarray(pts_c2[0], dtype=np.float64)) * 1.0e-10
    dn12 = float(np.linalg.norm(dv12))
    du12 = dv12 / dn12
    d_mat12 = (mu0_4pi * h_si * ((gam_13c * 1.0e6) ** 2) / (dn12 ** 3)) * (np.eye(3) - 3.0 * np.outer(du12, du12))
    for a_i in range(3):
        for b_i in range(3):
            if abs(d_mat12[a_i, b_i]) > 0.0:
                h_8d += d_mat12[a_i, b_i] * (i_ops3[0][a_i] @ i_ops3[1][b_i])
    rho_coh3 = np.kron(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128), np.eye(4, dtype=np.complex128) / 4.0)
    pi_x3 = _op4([np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), id2, id2])
    sig_rd3 = _op4([np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128), id2, id2])
    ev_8, vec_8 = np.linalg.eigh(h_8d)
    l_8d = np.empty(t_cce.size, dtype=np.complex128)
    for it_c, tm_c in enumerate(t_cce):
        u_t3 = (vec_8 * np.exp(-1.0j * math.pi * ev_8 * (tm_c * 1.0e-3))) @ vec_8.conj().T
        u_ec3 = pi_x3 @ u_t3 @ pi_x3 @ u_t3
        l_8d[it_c] = np.conj(np.trace(sig_rd3 @ (u_ec3 @ rho_coh3 @ u_ec3.conj().T)))
    cce2_err = float(worst(np.abs(r_cce2["coherence_cce2"] - l_8d)))

    # 1c. 1-spin I = 1 quadrupolar (14N, C_q = 2.0 MHz) CCE-1 vs exact 6D coupled density-matrix Hahn echo (W36F-4 / CC-9)
    pt_q1 = np.array([2.6, 1.1, 1.7], dtype=np.float64)
    sites_q1 = [ab.CrystalSite(0, "N0", "N", tuple(pt_q1 / 40.0), tuple(pt_q1))]
    cq_q1_mhz = 2.0
    sp_cce_q1 = cce_mod.CCESpec(
        structure_or_cif=ab.CrystalStructure(lat_c, sites_q1),
        center_cart_A=(0.0, 0.0, 0.0),
        bath_radius_A=10.0,
        pair_cutoff_A=0.0,
        triple_cutoff_A=0.0,
        order=1,
        qubit_ms=(0.0, -1.0),
        g_electron=2.0028,
        quantization_axis=(0.0, 0.0, 1.0),
        b_ext_T=(0.0, 0.0, b_z_c),
        abundance_overrides={"14N": 1.0},
        quadrupole_cq_MHz_by_isotope={"14N": cq_q1_mhz},
        quadrupole_axis=(0.0, 0.0, 1.0),
    )
    r_cce_q1 = cce_mod.evaluate_cce_realization(sp_cce_q1, t_cce, realization_seed=1, use_cpp=True)
    gam_14n = res_mod.NUCLEAR_ISOTOPES["14N"].gamma_MHz_per_T
    sm_n1 = sion.spin_matrices(1.0)
    ix1, iy1, iz1 = (np.asarray(sm_n1[k], dtype=np.complex128) for k in ("Sx", "Sy", "Sz"))
    id3 = np.eye(3, dtype=np.complex128)
    rv_q1 = pt_q1 * 1.0e-10
    rn_q1 = float(np.linalg.norm(rv_q1))
    uh_q1 = rv_q1 / rn_q1
    pref_aq1 = mu0_4pi * 2.0028 * mu_b_si * (gam_14n * 1.0e6) / (rn_q1 ** 3)
    a_q1 = pref_aq1 * (3.0 * uh_q1[2] * uh_q1 - np.array([0.0, 0.0, 1.0]))
    h_q_nuc = (cq_q1_mhz * 1.0e6 / 4.0) * (3.0 * (iz1 @ iz1) - 2.0 * id3)
    h_6d = (
        np.kron(np.diag([0.0, -1.0]).astype(np.complex128), a_q1[0] * ix1 + a_q1[1] * iy1 + a_q1[2] * iz1)
        + np.kron(id2, -(gam_14n * 1.0e6 * b_z_c) * iz1 + h_q_nuc)
    )
    rho_coh_q = np.kron(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128), id3 / 3.0)
    pi_x_q = np.kron(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), id3)
    sig_rd_q = np.kron(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128), id3)
    ev_6, vec_6 = np.linalg.eigh(h_6d)
    l_6d = np.empty(t_cce.size, dtype=np.complex128)
    for it_c, tm_c in enumerate(t_cce):
        u_tq = (vec_6 * np.exp(-1.0j * math.pi * ev_6 * (tm_c * 1.0e-3))) @ vec_6.conj().T
        u_ecq = pi_x_q @ u_tq @ pi_x_q @ u_tq
        l_6d[it_c] = np.conj(np.trace(sig_rd_q @ (u_ecq @ rho_coh_q @ u_ecq.conj().T)))
    cce_q1_err = float(worst(np.abs(r_cce_q1["coherence_cce1"] - l_6d)))

    # 2. P1 electron spin bath: quartile half-width vs analytical Kittel-Abrahams HWHM
    p1_res = pb_mod.simulate_nv_p1_static_spectrum(
        1.0, (0.0, 0.0, 0.3), exact_pair_radius_nm=0.0, min_distance_nm=0.0, intrinsic_fwhm_MHz=0.01
    )
    i_pk = int(np.argmax(p1_res["bare_transitions"]["weight"]))
    x_k, k_k = p1_res["shift_kernels"][i_pk]
    cdf_k = np.cumsum(k_k) / np.sum(k_k)
    hwhm_meas = 0.5 * float(np.interp(0.75, cdf_k, x_k) - np.interp(0.25, cdf_k, x_k))
    ka_exact = float(pb_mod.kittel_abrahams_hwhm_MHz(1.0))
    p1_err = abs(hwhm_meas - ka_exact)

    # 3. Open-system GKSL Lindblad dark Gibbs equilibrium & Jamison-Imbusch RateEquationEngine closed form
    cyc_nv = osys.OpticalCycleModel.nv_minus_preset(host_nitrogen="14N", temperature_K=0.30)
    b_dk = (0.010, -0.007, 0.030)
    st_dk = cyc_nv.solve_cw_steady_state(b_ext_T=b_dk, laser_rate_per_us=0.0, mw_rabi_MHz=0.0, temperature_K=0.30)
    w_dk = np.linalg.eigvalsh(res_mod.ODMRProbe.from_optical_cycle(cyc_nv).system.hamiltonian_MHz(b_ext_T=b_dk))
    boltz_dk = np.exp(-osys.MHZ_TO_K * (w_dk - w_dk[0]) / 0.30)
    boltz_dk /= np.sum(boltz_dk)
    osys_gibbs_err = float(worst(np.abs(np.asarray(st_dk["ground_eigen_populations"]) - boltz_dk)))

    eng_ji = osys.RateEquationEngine(
        osys.build_jamison_imbusch_ruby_spec(include_2Abar_channel=False, detailed_balance_convention="ji_single_level")
    )
    prm_ji = {"f12": 110.0, "f13": 240.0, "D2": 82.0, "D3": 48.0, "g2": 95.0, "g3": 65.0, "f14": 500.0, "D4": 150.0, "g4": 300.0}
    t_ji = 40.0
    res_ji = eng_ji.solve_steady_state([t_ji], prm_ji, audit_sensitivity=False, audit_conventions=False)
    f12_r = 110.0 / (1.0 - math.exp(-82.0 / t_ji))
    f13_r = 240.0 / (1.0 - math.exp(-48.0 / t_ji))
    f14_r = 500.0 / (1.0 - math.exp(-150.0 / t_ji))
    a_ji = np.array([
        [-(300.0 + f12_r + f13_r + f14_r), f12_r * 95.0 * math.exp(-82.0 / t_ji), f13_r * 65.0 * math.exp(-48.0 / t_ji), f14_r * 300.0 * math.exp(-150.0 / t_ji)],
        [f12_r, -(770.0 + f12_r * 95.0 * math.exp(-82.0 / t_ji)), 0.0, 0.0],
        [f13_r, 0.0, -(900.0 + f13_r * 65.0 * math.exp(-48.0 / t_ji)), 0.0],
        [f14_r, 0.0, 0.0, -(2.0e4 + f14_r * 300.0 * math.exp(-150.0 / t_ji))],
    ], dtype=np.float64)
    n_ji = np.linalg.solve(a_ji, np.array([-1.0, 0.0, 0.0, 0.0]))
    ref_n1r = float((n_ji[1] * 770.0) / (n_ji[0] * 300.0))
    osys_ji_err = abs(float(res_ji["observables"]["N1/R"][0]) - ref_n1r)

    # 4. Pulsed ODMR detuned Rabi oscillation vs exact analytical formula
    cyc_rabi, b_rabi = podmr.build_isolated_spin_cycle(spin=0.5, larmor_MHz=2000.0, g_factor=2.0)
    t_rabi = np.linspace(0.0, 0.50, 17)
    om_r, det_r = 5.0, 3.0
    pr_rabi = podmr.build_rabi_protocol(t_rabi, mw_freq_MHz=2000.0 - det_r, mw_rabi_MHz=om_r, optical_readout=False)
    rho_dn = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    out_rabi = podmr.run_pulsed_protocol(cyc_rabi, pr_rabi, b_ext_T=b_rabi, initial_rho=rho_dn)
    om_eff = math.hypot(om_r, det_r)
    rabi_exact = ((om_r / om_eff) ** 2) * (np.sin(math.pi * om_eff * t_rabi) ** 2)
    rabi_err = float(worst(np.abs(out_rabi["ground_spin_populations"][:, 0] - rabi_exact)))

    # 5. ODMR parameter uncertainty Jacobian vs independent CW ODMR central finite difference
    base_nv = osys.OpticalCycleModel.nv_minus_preset(host_nitrogen=None)
    f_odmr = np.linspace(2815.0, 2925.0, 41)
    u_odmr = odmr_u.evaluate_odmr_parameter_uncertainty(
        base_nv,
        distributions={"isc_upper_ms1_per_us": {"kind": "gaussian", "mean": 80.0, "sigma": 0.0}},
        freqs_MHz=f_odmr,
        laser_rate_per_us=1.5,
        mw_rabi_MHz=2.0,
    )
    h_fd = 1.0e-3
    cp_od = float(np.max(np.abs(res_mod.ODMRProbe.from_optical_cycle(
        odmr_u.apply_optical_cycle_parameter_overrides(base_nv, {"isc_upper_ms1_per_us": 80.0 + h_fd})
    ).cw_spectrum(f_odmr, laser_rate_per_us=1.5, mw_rabi_MHz=2.0)["contrast"])))
    cm_od = float(np.max(np.abs(res_mod.ODMRProbe.from_optical_cycle(
        odmr_u.apply_optical_cycle_parameter_overrides(base_nv, {"isc_upper_ms1_per_us": 80.0 - h_fd})
    ).cw_spectrum(f_odmr, laser_rate_per_us=1.5, mw_rabi_MHz=2.0)["contrast"])))
    fd_od = (cp_od - cm_od) / (2.0 * h_fd)
    rep_fd_od = float(u_odmr["sensitivity_analysis"]["parameters"]["isc_upper_ms1_per_us"]["d_contrast_d_param"])
    odmr_u_err = abs(rep_fd_od - fd_od)

    # 6. NV stress & general spin_stress vs direct 3x3 stress Hamiltonian ED + hydrostatic shift
    sig_uni = nvs.uniaxial_stress_GPa(4.0, (0.0, 0.0, 1.0))
    zfs_nv = nvs.stressed_nv_zfs(sig_uni, nv_orientation=0)
    zfs_gen = sstress.stressed_ground_zfs(
        spin=1.0, zfs_D_GHz=2.87, zfs_E_GHz=0.0, stress_GPa=sig_uni, spin_stress=sstress.nv_defect_in_diamond(), orientation=0
    )
    assert zfs_gen is not None
    sm1 = sion.spin_matrices(1.0)
    s1_ops = [sm1["Sx"], sm1["Sy"], sm1["Sz"]]
    h_str = 2870.0 * (s1_ops[2] @ s1_ops[2] - (2.0 / 3.0) * np.eye(3)) + nvs.nv_stress_hamiltonian_MHz(sig_uni, s1_ops, nv_orientation=0)
    ev_str = np.linalg.eigvalsh(h_str)
    lines_ed = np.sort(np.array([ev_str[1] - ev_str[0], ev_str[2] - ev_str[0]], dtype=np.float64))
    lines_nv = np.sort(np.array([1000.0 * (zfs_nv.D_GHz - zfs_nv.E_GHz), 1000.0 * (zfs_nv.D_GHz + zfs_nv.E_GHz)], dtype=np.float64))
    lines_gen = np.sort(np.array([1000.0 * (zfs_gen.D_GHz - zfs_gen.E_GHz), 1000.0 * (zfs_gen.D_GHz + zfs_gen.E_GHz)], dtype=np.float64))
    stress_err = worst(float(worst(np.abs(lines_nv - lines_ed))), float(worst(np.abs(lines_gen - lines_ed))))
    stress_scale = float(worst(np.abs(lines_ed)))

    # 7. RubyPairModel isotropic Lande interval rule E(S) = (J/2)[S(S+1) - 15/2]
    j_rp = 44.6
    pm_rp = rpair.RubyPairModel({"pair_type": "lande", "J": j_rp, "j": 0.0, "D": 0.0, "Dg_exc": 0.0})
    rp_errs = [abs(float(row["energy_cm_inv"]) - 0.5 * j_rp * (int(row["S_nearest"]) * (int(row["S_nearest"]) + 1) - 7.5)) for row in pm_rp.ground_levels()]
    rp_err = float(worst(rp_errs))
    rp_scale = 0.5 * j_rp * (12.0 - 7.5)
    #    Single-ion (Delta S = 0, +-1) line strengths against 6j symbols; negative control: rank-2 tensor
    rp_si_scale = 7.0  # largest strength, S* = 2 -> S = 3
    rp_si_err = _ruby_single_ion_strength_error()
    rp_si_neg_ctrl = _ruby_single_ion_strength_error(rank=2)

    # 8. Tanabe & Sugano, J. Phys. Soc. Jpn. 9, 753 (1954), Table III d^3 octahedral secular matrices
    b_ts, c_ts, dq_ts = 650.0, 3120.0, 1800.0
    rt2, rt3 = math.sqrt(2.0), math.sqrt(3.0)
    e_4t1_ts = np.linalg.eigvalsh(np.array([[10.0 * dq_ts + 12.0 * b_ts, 6.0 * b_ts], [6.0 * b_ts, 20.0 * dq_ts + 3.0 * b_ts]]))
    e_2e_ts = np.linalg.eigvalsh(np.array([
        [9.0 * b_ts + 3.0 * c_ts, -6.0 * rt2 * b_ts, -3.0 * rt2 * b_ts, 0.0],
        [-6.0 * rt2 * b_ts, 10.0 * dq_ts + 23.0 * b_ts + 6.0 * c_ts, 10.0 * b_ts, -rt3 * (2.0 * b_ts + c_ts)],
        [-3.0 * rt2 * b_ts, 10.0 * b_ts, 10.0 * dq_ts + 14.0 * b_ts + 3.0 * c_ts, -2.0 * rt3 * b_ts],
        [0.0, -rt3 * (2.0 * b_ts + c_ts), -2.0 * rt3 * b_ts, 30.0 * dq_ts + 7.0 * b_ts + 4.0 * c_ts],
    ]))
    r_d3 = sion.solve_single_ion({"shell": "d3", "energy_unit": "cm-1", "crystal_field": {"ten_Dq": 10.0 * dq_ts, "racah_B": b_ts, "racah_C": c_ts}, "soc": 0.0})
    e_d3_cm = np.asarray(r_d3.energies_meV, dtype=np.float64) * 8.06554393734921  # meV -> cm^-1
    e_d3_cm = e_d3_cm - e_d3_cm[0]
    ts_targets = [10.0 * dq_ts, float(e_4t1_ts[0]), float(e_2e_ts[0])]
    ts_err = float(worst([float(np.min(np.abs(e_d3_cm - tgt))) for tgt in ts_targets]))
    ts_scale = 10.0 * dq_ts

    checks = (
        CheckRecord("cce3_offaxis_three_spin_vs_exact_16d_coupled_echo", cce_err, 1.0e-10, "independent_implementation", 1.0,
                    subject=("cce",), against=("inline_dense_ed",), reference="exact 16D coupled qubit+3-off-axis-spin density-matrix Hahn echo (0.05 T)",
                    note="exercises transverse ESEEM, L1 division, CCE-3, and unclamped cluster factors", exact_reference="ED"),
        CheckRecord("cce2_offaxis_two_spin_vs_exact_8d_coupled_echo", cce2_err, 1.0e-10, "independent_implementation", 1.0,
                    subject=("cce",), against=("inline_dense_ed",), reference="exact 8D coupled qubit+2-off-axis-spin density-matrix Hahn echo (0.05 T)",
                    note="exercises CCE-2 pair-factor division by single-spin ESEEM factors where L_CCE1 != 1", exact_reference="ED"),
        CheckRecord("cce1_quadrupolar_spin1_vs_exact_6d_echo", cce_q1_err, 1.0e-10, "independent_implementation", 1.0,
                    subject=("cce",), against=("inline_dense_ed",), reference="exact 6D coupled qubit+I=1 quadrupolar (14N, C_q=2 MHz) Hahn echo",
                    exact_reference="ED"),
        CheckRecord("p1_bath_quartile_vs_kittel_abrahams", p1_err, 0.035 * ka_exact, "analytic", ka_exact,
                    subject=("p1_bath",), reference="Kittel-Abrahams dilute dipolar Lorentzian HWHM"),
        CheckRecord("open_system_dark_lindblad_vs_gibbs", osys_gibbs_err, 1.0e-7, "analytic", 1.0,
                    subject=("open_system",), reference="exact thermal Boltzmann populations exp(-E_n / k_B T) / Z"),
        CheckRecord("open_system_rate_engine_vs_closed_form_ji", osys_ji_err, 1.0e-9 * abs(ref_n1r), "analytic", abs(ref_n1r),
                    subject=("open_system",), reference="closed-form 4x4 Jamison-Imbusch steady-state rate solution"),
        CheckRecord("pulsed_odmr_detuned_rabi_formula", rabi_err, 1.0e-8, "analytic", 1.0,
                    subject=("pulsed_odmr",), reference="exact detuned Rabi formula (Omega/Omega_eff)^2 sin^2(pi Omega_eff t)"),
        CheckRecord("odmr_uncertainty_jacobian_vs_cw_fd", odmr_u_err, 1.0e-3 * abs(fd_od), "independent_implementation", abs(fd_od),
                    subject=("odmr_uncertainty",), against=("resonance",), reference="central finite difference of ODMRProbe.cw_spectrum"),
        CheckRecord("nv_and_spin_stress_vs_hamiltonian_ed", stress_err, 1.0e-6 * stress_scale, "independent_implementation", stress_scale,
                    subject=("nv_stress", "spin_stress"), against=("inline_dense_ed",),
                    reference="exact 3x3 diagonalization of D0 S_z^2 + H_stress", exact_reference="ED"),
        CheckRecord("ruby_pair_lande_interval_rule", rp_err, 1.0e-10 * rp_scale, "analytic", rp_scale,
                    subject=("ruby_pair",), reference="isotropic Heisenberg Lande rule E(S) = (J/2)[S(S+1) - 15/2]"),
        CheckRecord("ruby_pair_single_ion_strengths_vs_6j", rp_si_err, 1.0e-10 * rp_si_scale, "analytic", rp_si_scale,
                    subject=("ruby_pair",), reference="rank-1 spin tensor: 4 (2S+1)(2S*+1) {3/2 S 3/2; S* 1/2 1}^2",
                    note="the strengths of a rank-2 tensor are rejected (negative control)"),
        CheckRecord("tanabe_sugano_1954_d3_secular_table", ts_err, 1.0e-4 * ts_scale, "literature", ts_scale,
                    subject=("single_ion",), reference="Tanabe & Sugano, J. Phys. Soc. Jpn. 9, 753 (1954), Table III"),
    )
    disc = worst(cce_err, cce2_err, cce_q1_err, p1_err / ka_exact, osys_gibbs_err, rabi_err, odmr_u_err / abs(fd_od), stress_err / stress_scale, rp_err / rp_scale, rp_si_err / rp_si_scale, ts_err / ts_scale)
    tol = 3.5e-2
    return CrossCheckItem(
        suite="defect_spin_decoherence_and_odmr",
        title="Defect Spin Decoherence & ODMR: CCE-2 vs 8D Echo, P1 Kittel-Abrahams, Lindblad/Rabi, Stress, Ruby Pair & Tanabe-Sugano",
        methods_compared=("CCE2_vs_8D_Echo", "P1_Kittel_Abrahams", "Lindblad_Gibbs_Rabi", "NV_Spin_Stress_ED", "Ruby_Lande_TS1954"),
        metric_name="max relative discrepancy across CCE-2, P1 bath, Lindblad/Rabi, ODMR Jacobian, stress & Lande/TS1954",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(
            within(0.0, cce1_neg_ctrl - 0.25)
            and within(0.0, rp_si_neg_ctrl - 0.1 * rp_si_scale)
            and all(c.passed for c in checks)
            and within(disc, tol)
        ),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        details={
            "cce2_vs_8d_err": cce_err,
            "cce1_negative_control_err": cce1_neg_ctrl,
            "p1_ka_rel_err": p1_err / ka_exact,
            "lindblad_dark_gibbs_err": osys_gibbs_err,
            "ji_rate_err": osys_ji_err,
            "rabi_err": rabi_err,
            "odmr_u_fd_rel_err": odmr_u_err / abs(fd_od),
            "stress_ed_err_MHz": stress_err,
            "ruby_pair_lande_err_cm1": rp_err,
            "ruby_pair_single_ion_strength_err": rp_si_err,
            "ruby_pair_single_ion_rank2_negative_control_err": rp_si_neg_ctrl,
            "tanabe_sugano_err_cm1": ts_err,
        },
    )


def _suite_defect_electrostatics_neutrality_and_kmc(seed: int) -> CrossCheckItem:
    """
    26th canonical cross-verification suite covering charged-defect electrostatics, self-consistent
    Fermi-level neutrality, symmetry screening, crystallographic substitutional shells, and excitation kMC:
      `defect_candidates`, `charge_neutrality`, `charge_environment`, `defect_screening`,
      `substitutional_lattice`, `excitation_kmc`.
    """
    from . import charge_environment as cenv
    from . import charge_neutrality as cneu
    from . import defect_candidates as dcand
    from . import defect_screening as dscr
    from . import excitation_kmc as ekmc
    from . import single_ion as sion
    from . import substitutional_lattice as slat

    t0 = time.perf_counter()

    # 1. Makov & Payne (PRB 51, 4014, 1995) simple-cubic Madelung constant alpha_SC = 2.837297479
    l_sc, eps_dia = 10.0, 5.7
    fnv_r = dcand.compute_fnv_charge_correction(np.diag([l_sc, l_sc, l_sc]), -1, eps_dia, gaussian_width_A=0.8)
    e_mad_exact = 2.837297479 * 14.39964547842567 / (2.0 * eps_dia * l_sc)
    fnv_err = abs(float(fnv_r["total_correction_eV"]) - e_mad_exact)

    # 2. Single compensated donor self-consistent charge neutrality vs closed-form mass-action law
    nd_c, na_c, e_d_c = cneu.ppm_to_cm3(100.0), cneu.ppm_to_cm3(1.0), 3.77
    donor_c = cneu.ChargeStateDefect.from_transition_levels("D", nd_c, {(1, 0): e_d_c}, degeneracy={0: 2.0, 1: 1.0})
    acc_c = cneu.ChargeStateDefect("A", na_c, {-1: 0.0})
    sol_cn = cneu.solve_charge_neutrality([donor_c, acc_c], band_gap_eV=5.47, temperature_K=300.0)
    ef_exact = e_d_c + (8.617333262e-5 * 300.0) * math.log(0.5 * (nd_c - na_c) / na_c)
    cn_err = abs(float(sol_cn["fermi_level_eV"]) - ef_exact)

    # 3. NV^- perpendicular Stark splitting 2 d_perp |E_perp| & point-charge Coulomb field
    sm1_e = sion.spin_matrices(1.0)
    s_ops_e = [sm1_e["Sx"], sm1_e["Sy"], sm1_e["Sz"]]
    h0_nv = 2870.0 * (s_ops_e[2] @ s_ops_e[2] - (2.0 / 3.0) * np.eye(3))
    e_perp = 1.0e5
    w_st = np.linalg.eigvalsh(h0_nv + cenv.nv_stark_hamiltonian_MHz((e_perp, 0.0, 0.0), s_ops_e))
    split_exact = 2.0 * 17.0e-6 * e_perp
    stark_err = abs(float(w_st[2] - w_st[1]) - split_exact)
    f_coul = cenv.electric_field_V_per_cm(np.array([[10.0, 0.0, 0.0]]), np.array([1.0]))
    f_coul_exact = np.array([-1.439964547 / (5.7 * 100.0) * 1.0e7, 0.0, 0.0])
    coul_err = float(worst(np.abs(f_coul - f_coul_exact))) / float(worst(np.abs(f_coul_exact)))
    cenv_err = worst(stark_err / split_exact, coul_err)

    # 4. Defect symmetry screening: C3v NV^- selection rules vs Td unstrained triplet exclusion
    nv_scr = dscr.screen_known_defect_preset("nv_minus")
    opt_nv = next(t for t in nv_scr["optical_transitions"] if {t["initial"], t["final"]} == {"3A2", "3E"})
    isc_nv = next(p for p in nv_scr["isc_pathways"] if p["from"] == "3E" and p["to"] == "1A1")
    td_scr = dscr.screen_known_defect_preset("td_unstrained_triplet")
    scr_ok = bool(
        nv_scr["verdict"] == "candidate_possible"
        and opt_nv["E1_allowed"] is True
        and opt_nv["allowed_polarizations"] == ["sigma_xy"]
        and isc_nv["spin_selective_first_order_soc"] is True
        and isc_nv["high_spin_sublevel_allowability"] == {"ms=0": False, "ms=+-1": True}
        and td_scr["verdict"] == "excluded"
    )

    # 5. Corundum neighbor-shell multiplicities (1, 3, 3, 6) & binomial isolated-single fraction
    sh_cor = slat.enumerate_neighbor_shells("corundum", "Al", anion_element="O", max_distance_A=3.8, max_shells=4)["shells"]
    shells_ok = bool([int(s.coordination_number) for s in sh_cor] == [1, 3, 3, 6] and sh_cor[0].sharing_topology == "face_sharing")
    lat_cor = slat.generate_substitutional_lattice("corundum", supercell=(26, 26, 8), concentration=0.015, max_cluster_shell=4, seed=int(seed) + 2000)
    f_meas = float(lat_cor["fractions"]["single_measured"])
    f_anal = float(lat_cor["fractions"]["single_analytical"])
    f_se = float(lat_cor["fractions"]["single_1sigma"])
    z_lat = abs(f_meas - f_anal) / f_se if (f_se > 0.0 and math.isfinite(f_se)) else math.inf

    # 6. Excitation migration kMC vs independent first-principles linear master equation on identical networks (OP-22)
    sp_kmc = ekmc.ExcitationKMCSpec(
        supercell=(7, 7, 3),
        concentration=0.025,
        strain_sigma_K=20.0,
        strain_corr_length_A=3.5,
        C6_A6_per_s=1.2e8,
        cutoff_radius_A=12.0,
        n_realizations=4,
        n_walkers_per_realization=4000,
        max_steps_per_walker=15000,
        normalize_at_K=None,
        seed=int(seed) + 700,
    )
    temps_kmc = [30.0, 90.0]
    res_kmc = ekmc.run_excitation_migration_kmc(sp_kmc, temps_kmc, include_master_equation_check=False)
    ind_n1_r = np.zeros(len(temps_kmc), dtype=np.float64)
    ind_fracs = {sp_k: np.zeros(len(temps_kmc), dtype=np.float64) for sp_k in ("R", "N1", "N2", "cluster")}
    r_seeds_kmc = res_kmc["certificate"]["realization_seeds"]
    n_real_kmc = len(r_seeds_kmc)
    kmc_r6_rel_err = 0.0
    for net_seed in r_seeds_kmc:
        net_r = ekmc.build_excitation_network(sp_kmc, realization_seed=int(net_seed))
        n_nd = int(net_r.n_nodes)
        u_e = net_r.edge_src
        v_e = net_r.edge_dst
        # Independently recompute minimum-image Forster C_6 / r^6 bare transfer rates (W36E-6)
        # on single-ion (R-to-R) edges from node positions and supercell lattice vectors rather than
        # blindly trusting net_r.edge_base_rate_per_s (trap nodes sum over member atoms).
        prim_lat_kmc = np.asarray(slat.resolve_crystal_structure(sp_kmc.structure_or_cif).lattice_vectors_angstrom, dtype=np.float64)
        sc_lat_kmc = prim_lat_kmc * np.asarray(sp_kmc.supercell, dtype=np.float64).reshape(3, 1)
        inv_sc_kmc = np.linalg.inv(sc_lat_kmc)
        raw_dr_kmc = net_r.node_positions_A[v_e] - net_r.node_positions_A[u_e]
        df_kmc = raw_dr_kmc @ inv_sc_kmc
        base_dr_kmc = (df_kmc - np.round(df_kmc)) @ sc_lat_kmc
        best_d2_kmc = np.sum(base_dr_kmc * base_dr_kmc, axis=-1)
        for s1_k in (-1, 0, 1):
            for s2_k in (-1, 0, 1):
                for s3_k in (-1, 0, 1):
                    if s1_k == 0 and s2_k == 0 and s3_k == 0:
                        continue
                    cand_k = base_dr_kmc + s1_k * sc_lat_kmc[0] + s2_k * sc_lat_kmc[1] + s3_k * sc_lat_kmc[2]
                    d2_k = np.sum(cand_k * cand_k, axis=-1)
                    best_d2_kmc = np.minimum(best_d2_kmc, d2_k)
        r_ind_kmc = np.sqrt(np.maximum(1.0e-12, best_d2_kmc))
        w_base_ind_kmc = float(sp_kmc.C6_A6_per_s) / (r_ind_kmc ** 6)
        u_tr = net_r.node_is_trap[u_e]
        v_tr = net_r.node_is_trap[v_e]
        ss_mask = (~u_tr) & (~v_tr)
        if np.any(ss_mask):
            rel_ss = float(np.max(np.abs(net_r.edge_base_rate_per_s[ss_mask] - w_base_ind_kmc[ss_mask]) / np.maximum(1.0e-30, w_base_ind_kmc[ss_mask])))
            kmc_r6_rel_err = worst(kmc_r6_rel_err, rel_ss)
        w_base_use_kmc = np.where(ss_mask, w_base_ind_kmc, net_r.edge_base_rate_per_s)
        delta_uv = net_r.node_energies_K[u_e] - net_r.node_energies_K[v_e]
        p_ph = float(sp_kmc.phonon_exponent_p)
        e_ref_ph = worst(1.0e-6, float(sp_kmc.phonon_ref_energy_K))
        eta_ph = worst(1.0e-6, float(sp_kmc.homogeneous_width_K))
        delta_reg = np.hypot(np.abs(delta_uv), eta_ph) if abs(p_ph - 1.0) > 1.0e-9 else np.maximum(np.abs(delta_uv), 1.0e-7)
        for ti, t_val in enumerate(temps_kmc):
            z_s = (1.0 + math.exp(-float(sp_kmc.delta_2E_K) / t_val)) if sp_kmc.include_2Abar_sublevel else 1.0
            g_b = net_r.node_base_degeneracy.copy()
            g_e = g_b.copy()
            g_e[~net_r.node_is_trap] *= z_s
            x_ph = np.clip(delta_reg / t_val, 1.0e-11, 500.0)
            f_em = ((delta_reg / e_ref_ph) ** p_ph) / (-np.expm1(-x_ph))
            boltz_u = np.where(delta_uv >= 0.0, 1.0, np.exp(np.clip(delta_uv / t_val, -500.0, 0.0)))
            w_m = np.ones(u_e.size, dtype=np.float64)
            st_m = (~u_tr) & v_tr
            ts_m = u_tr & (~v_tr)
            tt_m = u_tr & v_tr
            w_m[st_m] = g_b[v_e[st_m]]
            w_m[ts_m] = g_e[v_e[ts_m]]
            w_m[tt_m] = np.sqrt(g_e[v_e[tt_m]] / np.maximum(1.0e-30, g_e[u_e[tt_m]]))
            w_rates = w_base_use_kmc * w_m * f_em * boltz_u
            m_lin = np.diag(net_r.node_A_rad_per_s.astype(np.float64))
            np.add.at(m_lin, (u_e, u_e), w_rates)
            np.add.at(m_lin, (v_e, u_e), -w_rates)
            pops = np.linalg.solve(m_lin, net_r.pump_probabilities.astype(np.float64))
            em_nd = net_r.node_A_rad_per_s * pops
            tot_em = worst(1.0e-30, float(np.sum(em_nd)))
            em_by_ch = {
                ch: float(np.sum(em_nd[np.asarray(net_r.node_channels) == ch]))
                for ch in ("R", "N1", "N2", "cluster")
            }
            for ch in ("R", "N1", "N2", "cluster"):
                ind_fracs[ch][ti] += (em_by_ch[ch] / tot_em) / float(n_real_kmc)
    ind_n1_r = ind_fracs["N1"] / np.maximum(1.0e-30, ind_fracs["R"])

    kmc_err = worst(
        float(worst(np.abs(np.asarray(res_kmc["ratios_mean"]["N1/R"]) - ind_n1_r))),
        *[
            float(worst(np.abs(np.asarray(res_kmc["emission_fractions_mean"][sp_k]) - ind_fracs[sp_k])))
            for sp_k in ("R", "N1", "N2", "cluster")
        ],
    )

    checks = (
        CheckRecord("fnv_cubic_makov_payne_1995_madelung", fnv_err, 1.0e-5 * e_mad_exact, "literature", e_mad_exact,
                    subject=("defect_candidates",),
                    reference="Makov & Payne, PRB 51, 4014 (1995): simple-cubic Madelung alpha_SC = 2.837297479"),
        CheckRecord("charge_neutrality_compensated_donor_analytic", cn_err, 1.0e-6 * ef_exact, "analytic", ef_exact,
                    subject=("charge_neutrality",), reference="compensated single-donor mass-action E_F"),
        CheckRecord("charge_environment_nv_stark_and_coulomb", cenv_err, 1.0e-8, "analytic", 1.0,
                    subject=("charge_environment",), reference="NV^- Stark splitting 2 d_perp |E_perp| & Coulomb's law"),
        CheckRecord("defect_screening_c3v_vs_td_selection_rules", 0.0 if scr_ok else 1.0, 1.0e-12, "analytic", 1.0,
                    subject=("defect_screening",), reference="C3v E1/SOC Wigner-Eckart rules vs Td exclusion"),
        CheckRecord("substitutional_lattice_binomial_single_fraction", z_lat if shells_ok else math.inf, Z_TOL_JACKKNIFE10,
                    "analytic", f_anal, subject=("substitutional_lattice",),
                    reference="corundum (1,3,3,6) shells & binomial isolated-dopant fraction (1 - x)^Z", error_bar=f_se),
        CheckRecord("excitation_kmc_n1_r_vs_exact_master_equation", kmc_err, 3.0e-2, "independent_implementation", 1.0,
                    subject=("excitation_kmc",), against=("inline_exact_enumeration",),
                    reference="independent first-principles linear master equation on identical disordered realizations",
                    exact_reference="exact_enumeration"),
        CheckRecord("forster_c6_r6_minimum_image_rate_law", kmc_r6_rel_err, 1.0e-10, "analytic", 1.0,
                    subject=("excitation_kmc",),
                    reference="independent minimum-image Forster dipole-dipole rate C_6 / r^6"),
    )
    disc = worst(fnv_err / e_mad_exact, cn_err / ef_exact, cenv_err, kmc_err)
    tol = 3.0e-2
    return CrossCheckItem(
        suite="defect_electrostatics_neutrality_and_kmc",
        title="Defect Electrostatics, Charge Neutrality, Symmetry Screening, Substitutional Shells & Excitation kMC",
        methods_compared=("Anisotropic_eFNV_MakovPayne", "Charge_Neutrality_MassAction", "NV_Stark_Coulomb", "C3v_Screening", "Corundum_Binomial_kMC"),
        metric_name="max discrepancy across Makov-Payne FNV, neutrality, Stark & paired kMC vs master equation",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(scr_ok and shells_ok and all(c.passed for c in checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        details={
            "fnv_makov_payne_err_eV": fnv_err,
            "charge_neutrality_err_eV": cn_err,
            "charge_environment_rel_err": cenv_err,
            "substitutional_z": z_lat,
            "kmc_vs_master_eq_err": kmc_err,
        },
    )


def _suite_dfpt_tensors_elasticity_and_distributions(seed: int) -> CrossCheckItem:
    """
    27th canonical cross-verification suite covering first-principles DFPT dielectric tensors,
    point-group property tensors, anisotropic elasticity, quadrature distribution averages,
    superposition CEF, NMR rotation tensor inversion + Edlen (1966), and multi-level CEF lattices:
      `dfpt`, `property_tensors`, `elasticity`, `distribution_average`, `cef_superposition`,
      `fitting`, `multiplet_lattice`.
    """
    from . import cef_superposition as csup
    from . import dfpt as dfpt_mod
    from . import distribution_average as davg
    from . import elasticity as elast
    from . import fitting as fit_mod
    from . import multiplet_lattice as mlat
    from . import property_tensors as ptens
    from . import resonance as res_mod
    from . import single_ion as sion

    _ = seed
    t0 = time.perf_counter()

    # 1. DFPT 2-atom cubic polar rocksalt: oscillator sum == pinv == displacement dielectric == exact LST formula
    alat_bohr = 10.0
    lat_a = np.eye(3, dtype=np.float64) * (alat_bohr * dfpt_mod.BOHR_A)
    pos_a = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64) * (alat_bohr * dfpt_mod.BOHR_A)
    k_ry = 0.08  # Ry / Bohr^2
    z_born = 1.15
    eps_inf_val = 2.40
    phi_rs = np.zeros((6, 6), dtype=np.float64)
    phi_rs[:3, :3] = k_ry * np.eye(3)
    phi_rs[3:, 3:] = k_ry * np.eye(3)
    phi_rs[:3, 3:] = -k_ry * np.eye(3)
    phi_rs[3:, :3] = -k_ry * np.eye(3)
    zstar_rs = np.array([z_born * np.eye(3), -z_born * np.eye(3)], dtype=np.float64)
    dyn_rs = dfpt_mod.QEGammaDynamicalMatrix(
        alat_bohr=alat_bohr,
        lattice_alat=np.eye(3, dtype=np.float64),
        species=["Na", "Cl"],
        species_masses_ry=np.array([22.99, 35.45], dtype=np.float64) * dfpt_mod.AMU_RY,
        type_index=np.array([0, 1], dtype=np.int64),
        positions_alat=pos_a / (alat_bohr * dfpt_mod.BOHR_A),
        force_constants=phi_rs,
        force_constants_max_imag=0.0,
        q_2pi_over_alat=np.zeros(3, dtype=np.float64),
        eps_inf=eps_inf_val * np.eye(3, dtype=np.float64),
        zstar=zstar_rs,
    )
    an_rs = dfpt_mod.analyze_gamma_dielectric(dyn_rs)
    eps_disp = eps_inf_val * np.eye(3) + dfpt_mod.lattice_dielectric_from_displacements(dyn_rs)
    # In Rydberg a.u. (e^2 = 2), Phi has optical eigenvalue 2 K and polarity 2 Z*, so Delta eps = 4 pi e^2 (Z*)^2 / (Omega * K) * 1/2 * 2 = 8 pi (Z*)^2 / (Omega * K)
    vol_bohr3 = alat_bohr ** 3
    eps0_lst = eps_inf_val + (4.0 * math.pi * 2.0 * (z_born ** 2)) / (vol_bohr3 * k_ry)
    eps0_exact = eps0_lst * np.eye(3)
    dfpt_err = worst(
        float(worst(np.abs(an_rs.eps0 - eps0_exact))),
        float(worst(np.abs(an_rs.eps0_pinv - eps0_exact))),
        float(worst(np.abs(eps_disp - eps0_exact))),
    )

    # 2. Property tensors: textbook Nye independent-component counts across point groups & magnetoelectric coupling
    ops_d3d = elast.point_group_operations("D3d")
    chars_me = [-1.0 if np.linalg.det(r) < 0 else 1.0 for r in ops_d3d]
    pt_ok = bool(
        len(ptens.invariant_tensor_basis("Oh", ("polar", "polar"), symmetric_index_pairs=((0, 1),))) == 1
        and len(ptens.invariant_tensor_basis("C2h", ("polar", "polar"), symmetric_index_pairs=((0, 1),))) == 4
        and len(ptens.invariant_tensor_basis("Oh", ("polar",) * 4, symmetric_index_pairs=((0, 1), (2, 3)))) == 3
        and len(ptens.invariant_tensor_basis("C3v", ("polar", "polar", "polar"), symmetric_index_pairs=((1, 2),))) == 4
        and len(ptens.invariant_tensor_basis("D3d", ("polar", "polar", "polar"))) == 0
        and len(ptens.invariant_tensor_basis(ops_d3d, ("polar", "axial"), characters=chars_me)) == 2
    )

    # 3. Anisotropic elasticity compliance round-trip & cubic diamond bulk modulus identity
    dia_hc = elast.HOST_CRYSTALS["diamond"]
    eps_test = np.array([[1.2e-3, -0.4e-3, 0.2e-3], [-0.4e-3, -0.7e-3, 0.5e-3], [0.2e-3, 0.5e-3, 0.9e-3]])
    eps_back = dia_hc.stiffness.strain_from_stress(dia_hc.stiffness.stress_from_strain(eps_test))
    p_gpa = 5.0
    eps_hyd = dia_hc.stiffness.strain_from_stress(-p_gpa * np.eye(3))
    c11_d = float(dia_hc.stiffness.voigt_GPa[0, 0])
    c12_d = float(dia_hc.stiffness.voigt_GPa[0, 1])
    k_bulk_d = (c11_d + 2.0 * c12_d) / 3.0
    elast_err = worst(
        float(worst(np.abs(eps_back - eps_test))) / float(worst(np.abs(eps_test))),
        abs(float(np.trace(eps_hyd)) + p_gpa / k_bulk_d) / (p_gpa / k_bulk_d),
        float(dia_hc.stiffness.symmetry_residual(dia_hc.operations)),
    )

    # 4. Distribution average vs closed-form Gaussian * uniform * sphere integral
    alp_g, mu_g, sig_g = 0.45, 0.7, 0.6
    exact_avg = (
        (1.0 / math.sqrt(1.0 + 2.0 * alp_g * sig_g * sig_g)) * math.exp(-alp_g * mu_g * mu_g / (1.0 + 2.0 * alp_g * sig_g * sig_g))
        + 0.25 * (mu_g ** 4 + 6.0 * (mu_g ** 2) * (sig_g ** 2) + 3.0 * (sig_g ** 4))
        + 1.5
        + (1.0 / 3.0)
    )
    avg_res = davg.average_over_distributions(
        lambda p: math.exp(-alp_g * p["x"] ** 2) + 0.25 * (p["x"] ** 4) + p["y"] + float(p["n"][2] ** 2),
        {"x": {"kind": "gaussian", "mean": mu_g, "sigma": sig_g}, "y": {"kind": "uniform", "min": 0.5, "max": 2.5}, "n": {"kind": "sphere"}},
        n_nodes=7,
        rtol=1.0e-7,
    )
    davg_err = abs(float(avg_res.mean) - exact_avg)

    # 5. Superposition-model CEF: regular octahedron exact cubic ratios B44/B40 = +5, B64/B60 = -21, B2m = 0
    ligs_oct = [[2.3, 0.0, 0.0], [-2.3, 0.0, 0.0], [0.0, 2.3, 0.0], [0.0, -2.3, 0.0], [0.0, 0.0, 2.3], [0.0, 0.0, -2.3]]
    b_oct = csup.stevens_coefficients(csup.superposition_cef_hamiltonian(3.5, ligs_oct, {2: 10.0, 4: 5.0, 6: 2.0}, r0_A=2.3), 3.5)
    b2_zero = float(worst([abs(v) for k, v in b_oct.items() if k.startswith("B2")]))
    csup_err = worst(abs(b_oct["B44"] / b_oct["B40"] - 5.0), abs(b_oct["B64"] / b_oct["B60"] + 21.0), b2_zero)

    # 6. NMR 3-axis rotation tensor inversion (`fitting` vs `resonance`) & Edlen (1966) standard-air refractive index
    k_tr = np.array([[0.012, 0.003, -0.002], [0.003, -0.004, 0.001], [-0.002, 0.001, 0.021]], dtype=np.float64)
    q_tr = np.array([[-0.18, 0.04, 0.02], [0.04, -0.12, -0.03], [0.02, -0.03, 0.30]], dtype=np.float64)
    pr_tr = res_mod.NMRProbe("27Al", knight_shift_tensor=k_tr, nu_Q_tensor_MHz=q_tr)
    angs_f = np.linspace(0.0, 150.0, 7)
    sweeps_f = []
    for rot_ax, init_d in (((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0))):
        rp_f = pr_tr.rotation_pattern(angs_f, rotation_axis=rot_ax, initial_direction=init_d, b_ext_T=9.0)
        f_mat = np.array([sorted(float(t["freq_MHz"]) for t in sorted(trs, key=lambda d: -d["intensity"])[:5]) for trs in rp_f["transitions_per_angle"]], dtype=np.float64)
        sweeps_f.append({"angles_deg": angs_f, "rotation_axis": rot_ax, "initial_direction": init_d, "b_ext_T": 9.0, "frequencies_MHz": f_mat})
    inv_f = fit_mod.fit_rotation_pattern_tensors("27Al", sweeps_f)
    fit_k_err = float(worst(np.abs(inv_f["K_tensor"] - k_tr))) / float(worst(np.abs(k_tr)))
    fit_q_err = float(worst(np.abs(inv_f["nu_Q_tensor_MHz"] - q_tr))) / float(worst(np.abs(q_tr)))
    fit_err = worst(fit_k_err, fit_q_err)

    # Birch & Downs, Metrologia 30, 155 (1993) / Edlen (1966) revised standard dry air at He-Ne 632.991 nm -> (n - 1) = 2.76531e-4
    edlen_n_m1 = float(fit_mod.edlen_air_refractive_index(632.991)) - 1.0
    edlen_lit = 2.76531e-4
    edlen_err = abs(edlen_n_m1 - edlen_lit)

    # 7. LocalMultipletExpansion (full d_keep = 6 on Ce3+ J = 5/2 CEF dimer) vs independent 36x36 dense Kronecker ED
    ion_ce = sion.solve_single_ion({"shell": "Ce3+", "crystal_field": {"B20": -0.45, "B40": 0.015, "B22": 0.12}})
    j_ex_m = 0.25
    lme_2 = mlat.LocalMultipletExpansion.from_angular_momentum_exchange(
        ion_ce, keep=6, num_sites=2, bonds=[(0, 1, "b")], bond_j_tensors_meV={"b": j_ex_m}
    )
    t_m = 15.0
    res_lme = lme_2.solve([t_m], method="exact_lehmann")
    # Independent 36x36 dense Kronecker Hamiltonian in the J=5/2 basis directly from ion_ce eigenpairs & spin_matrices
    v_ce = np.asarray(ion_ce.eigenvectors, dtype=np.complex128)
    h1_m = v_ce @ np.diag(np.asarray(ion_ce.energies_meV, dtype=np.float64)) @ v_ce.conj().T
    sm_52 = sion.spin_matrices(2.5)
    j_ops_m = [np.asarray(sm_52[k], dtype=np.complex128) for k in ("Sx", "Sy", "Sz")]
    mu_ops_m = [-(6.0 / 7.0) * jo for jo in j_ops_m]
    id6 = np.eye(6, dtype=np.complex128)
    h2_m = np.kron(h1_m, id6) + np.kron(id6, h1_m) + j_ex_m * sum(np.kron(jo, jo) for jo in j_ops_m)
    ev_m, vec_m = np.linalg.eigh(h2_m)
    beta_m = 1.0 / (sion.KB_MEV_PER_K * t_m)
    p_m = np.exp(-beta_m * (ev_m - ev_m[0]))
    p_m /= np.sum(p_m)
    u_ed_m = float(np.sum(p_m * ev_m)) / 2.0
    mu_tot_m = [np.kron(mo, id6) + np.kron(id6, mo) for mo in mu_ops_m]
    de_m = ev_m[:, None] - ev_m[None, :]
    w_kubo = np.where(np.abs(de_m) < 1.0e-12, beta_m * p_m[:, None], (p_m[None, :] - p_m[:, None]) / np.where(np.abs(de_m) < 1.0e-12, 1.0, de_m))
    chi_ed_m = np.zeros((3, 3), dtype=np.float64)
    for a_i in range(3):
        ma = vec_m.conj().T @ mu_tot_m[a_i] @ vec_m
        for b_i in range(3):
            mb = vec_m.conj().T @ mu_tot_m[b_i] @ vec_m
            chi_ed_m[a_i, b_i] = float(np.real(np.sum(w_kubo * ma * mb.T))) * (mlat.CHI_ION_MEV_TO_EMU_PER_MOL / 2.0)
    lme_u_err = abs(float(res_lme.internal_energy_per_site_meV[0]) - u_ed_m)
    lme_chi_err = float(worst(np.abs(res_lme.chi_kubo_tensor_emu_per_mol[0] - chi_ed_m)))
    lme_chi_scale = float(worst(1.0e-6, np.abs(chi_ed_m)))

    # 8) Phase stability: independent 3rd-order Eulerian Birch-Murnaghan EOS & exact P*DeltaV Legendre convex hull
    from . import phase_stability as ps_mod

    v0_ref, k0_ref, kp_ref, e0_ref = 40.0, 120.0, 4.5, -10.0
    ev_per_gpa_a3_si = 1.0e-21 / 1.602176634e-19  # exact: 1 GPa*A^3 = 1e-21 J / e (SI 2019)
    k0_ev_ref = k0_ref * ev_per_gpa_a3_si
    v_grid_ps = np.linspace(34.0, 45.0, 6)
    # Independent inline 3rd-order Eulerian Birch-Murnaghan E(V) & P(V)
    def _bm3_ep_inline(vol: float) -> Tuple[float, float]:
        f_s = 0.5 * ((v0_ref / vol) ** (2.0 / 3.0) - 1.0)
        e_v = e0_ref + 4.5 * k0_ev_ref * v0_ref * (f_s * f_s) * (1.0 + (kp_ref - 4.0) * f_s)
        p_v = 3.0 * k0_ref * f_s * ((1.0 + 2.0 * f_s) ** 2.5) * (1.0 + 1.5 * (kp_ref - 4.0) * f_s)
        return float(e_v), float(p_v)

    e_grid_ps = np.array([_bm3_ep_inline(float(v))[0] for v in v_grid_ps], dtype=np.float64)
    eos_fit = ps_mod.fit_birch_murnaghan_eos(v_grid_ps, e_grid_ps)
    p_test_gpa = 15.0
    # Independent bisection of P(V) == p_test_gpa
    v_lo_ps, v_hi_ps = 20.0, v0_ref
    for _ in range(80):
        v_mid_ps = 0.5 * (v_lo_ps + v_hi_ps)
        if _bm3_ep_inline(v_mid_ps)[1] > p_test_gpa:
            v_lo_ps = v_mid_ps
        else:
            v_hi_ps = v_mid_ps
    v_p_exact = 0.5 * (v_lo_ps + v_hi_ps)
    e_p_exact, p_p_check = _bm3_ep_inline(v_p_exact)
    v_p_mod = ps_mod.solve_birch_murnaghan_volume(p_test_gpa, v0_ref, k0_ref, kp_ref)
    e_p_mod, p_p_mod = ps_mod.birch_murnaghan_energy_and_pressure(v_p_mod, e0_ref, v0_ref, k0_ref, kp_ref)
    h_p_exact = float(e_p_exact) + p_test_gpa * ev_per_gpa_a3_si * v_p_exact
    ent_a = ps_mod.PhaseThermodynamicEntry("A", {"A": 1.0}, energy_eV_per_fu=-4.0, volume_angstrom3_per_fu=20.0)
    ent_b = ps_mod.PhaseThermodynamicEntry("B", {"B": 1.0}, energy_eV_per_fu=-6.0, volume_angstrom3_per_fu=22.0)
    ent_ab = ps_mod.PhaseThermodynamicEntry(
        "AB", {"A": 1.0, "B": 1.0}, energy_eV_per_fu=e0_ref, volume_angstrom3_per_fu=v0_ref,
        bulk_modulus_GPa=k0_ref, bulk_modulus_prime=kp_ref,
    )
    ent_ab_refp = ps_mod.PhaseThermodynamicEntry(
        "AB_refp", {"A": 1.0, "B": 1.0}, energy_eV_per_fu=e_p_exact, volume_angstrom3_per_fu=v_p_exact,
        bulk_modulus_GPa=k0_ref, bulk_modulus_prime=kp_ref, reference_pressure_GPa=p_test_gpa,
    )
    ent_ab_meta = ps_mod.PhaseThermodynamicEntry(
        "AB_meta", {"A": 1.0, "B": 1.0}, energy_eV_per_fu=e0_ref + 0.30, volume_angstrom3_per_fu=v0_ref,
        bulk_modulus_GPa=k0_ref, bulk_modulus_prime=kp_ref,
    )
    hull_rep = ps_mod.compute_convex_hull_stability([ent_a, ent_b, ent_ab, ent_ab_meta], pressure_GPa=p_test_gpa)
    h_ref_ab = (-4.0 + p_test_gpa * ev_per_gpa_a3_si * 20.0) + (-6.0 + p_test_gpa * ev_per_gpa_a3_si * 22.0)
    dh_exact = (h_p_exact - h_ref_ab) / 2.0  # per atom (2 atoms per formula unit AB); negative => stable
    pt_ab = hull_rep.point_by_name("AB")
    pt_ab_meta = hull_rep.point_by_name("AB_meta")
    ps_err = worst(
        abs(eos_fit["v0_angstrom3"] - v0_ref) / v0_ref,
        abs(eos_fit["b0_GPa"] - k0_ref) / k0_ref,
        abs(eos_fit["b0_prime"] - kp_ref) / kp_ref,
        abs(v_p_mod - v_p_exact) / v_p_exact,
        abs(e_p_mod - e_p_exact) / abs(e_p_exact),
        abs(p_p_mod - p_p_check) / p_test_gpa,
        abs(pt_ab.enthalpy_eV_per_fu - h_p_exact) / abs(h_p_exact),
        abs(ent_ab_refp.enthalpy_eV_per_fu(0.0) - e0_ref) / abs(e0_ref),
        abs(float(pt_ab.inverse_hull_distance_meV_per_atom or 0.0) - 1000.0 * dh_exact) / abs(1000.0 * dh_exact),
        abs(pt_ab_meta.energy_above_hull_meV_per_atom - 150.0) / 150.0,
    )

    # 9) Cluster expansion & canonical swap MC: Sanchez orthonormality, detailed balance & inline exact enumeration
    from . import abinitio as ab_ce
    from . import cluster_expansion as ce_mod

    phi3 = ce_mod.sanchez_point_basis(3)
    gram3_err = float(np.max(np.abs((phi3.T @ phi3) / 3.0 - np.eye(2))))
    mean3_err = float(np.max(np.abs(np.sum(phi3, axis=0))))

    prim_ce = ab_ce.CrystalStructure(
        lattice_vectors_angstrom=np.diag([3.8, 3.8, 12.0]),
        sites=[
            ab_ce.CrystalSite(0, "A_in", "La", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ab_ce.CrystalSite(1, "A_rs", "La", (0.5, 0.5, 0.25), (1.9, 1.9, 3.0)),
            ab_ce.CrystalSite(2, "Ni_fix", "Ni", (0.0, 0.0, 0.5), (0.0, 0.0, 6.0)),
        ],
        formula="La2Ni",
    )
    cs_ce = ce_mod.build_cluster_space(
        prim_ce,
        {0: ("La", "Ba"), 1: ("La", "Ba"), 2: ("Ni",)},
        sublattice_labels={0: "A_in", 1: "A_rs", 2: "Ni_fix"},
        pair_cutoff_angstrom=4.2,
    )
    # Direct pairwise + site-preference Hamiltonian evaluated independently without ClusterSpace correlations
    e0_ce = -5.0
    h_in_ce = 0.09  # +0.09 * phi1(A_in): penalizes Ba (+1) on inner site relative to rock-salt site
    h_rs_ce = -0.09  # -0.09 * phi1(A_rs): favors Ba (+1) on rock-salt spacer site
    j_in_nn = 0.025  # in-plane 3.8 A pair interaction on A_in and A_rs

    def _direct_layered_energy_eV(st_sc: Any) -> float:
        lat_sc = st_sc.lattice_vectors_angstrom
        e_val = 0.0
        act_coords = []
        act_spins = []
        for s_item in st_sc.sites:
            if s_item.element == "Ni":
                continue
            sp_val = 1.0 if s_item.element == "Ba" else -1.0
            z_f = s_item.frac_coords[2] % 1.0
            if abs(z_f) < 1.0e-3 or abs(z_f - 1.0) < 1.0e-3:
                e_val += h_in_ce * sp_val
            else:
                e_val += h_rs_ce * sp_val
            act_coords.append(np.asarray(s_item.frac_coords, dtype=np.float64))
            act_spins.append(sp_val)
        n_cells_sc = len(act_spins) // 2
        e_val += e0_ce * float(n_cells_sc)
        # Sum periodic in-plane 3.8 A bonds (count each undirected periodic image once: 1/2 per directed image)
        for ia in range(len(act_spins)):
            fa = act_coords[ia]
            for ib in range(len(act_spins)):
                fb = act_coords[ib]
                for sx in (-1, 0, 1):
                    for sy in (-1, 0, 1):
                        if ia == ib and sx == 0 and sy == 0:
                            continue
                        dvec = ((fb + np.array([sx, sy, 0.0])) - fa) @ lat_sc
                        dist = float(np.linalg.norm(dvec))
                        if abs(dist - 3.8) < 1.0e-2:
                            e_val += 0.5 * j_in_nn * act_spins[ia] * act_spins[ib]
        return e_val

    mp_221 = ce_mod.build_supercell_mapping(cs_ce, (2, 2, 1))
    mp_311 = ce_mod.build_supercell_mapping(cs_ce, (3, 1, 1))
    train_entries_ce = []
    for sd_ce in range(14):
        mp_cur = mp_221 if sd_ce < 10 else mp_311
        occ_cur = ce_mod.build_random_supercell_configuration(mp_cur, seed=100 + sd_ce)
        st_cur = mp_cur.decode_structure(occ_cur)
        train_entries_ce.append((st_cur, _direct_layered_energy_eV(st_cur)))
    ce_fit = ce_mod.fit_cluster_expansion(
        cs_ce, train_entries_ce, method="ridge", alpha=1.0e-10, holdout_indices=(11, 12, 13)
    )
    assert ce_fit.certificate.holdout_rmse_meV_per_prim is not None
    ce_holdout_err = float(ce_fit.certificate.holdout_rmse_meV_per_prim) * 1.0e-3

    ham_311 = ce_mod.compile_supercell_hamiltonian(ce_fit, (3, 1, 1))
    db_audit = ce_mod.audit_canonical_swap_detailed_balance(
        ham_311, {"La": 3, "Ba": 3}, temperature_K=1100.0
    )
    ce_analytic_err = worst(
        gram3_err,
        mean3_err,
        ce_holdout_err,
        db_audit["max_row_sum_error"],
        db_audit["max_detailed_balance_violation"],
        db_audit["max_stationary_distribution_error"],
    )

    # Independent inline exact Boltzmann sum over all C(6, 3) = 20 canonical states on (3, 1, 1)
    t_mc_ce = 1200.0
    beta_ce = 1.0 / (ps_mod.KB_EV_PER_K * t_mc_ce)
    act_311 = [int(i) for i in ham_311.mapping.active_sc_indices]
    boltz_w = []
    ba_rs_fracs = []
    e_prims_inline = []
    for ba_comb in ab_ce.itertools.combinations(act_311, 3):
        occ_st = np.zeros(len(ham_311.mapping.template_supercell.sites), dtype=np.int64)
        for idx_ba in ba_comb:
            occ_st[idx_ba] = 1
        st_dec = ham_311.mapping.decode_structure(occ_st)
        e_tot_st = _direct_layered_energy_eV(st_dec)
        boltz_w.append(e_tot_st)
        e_prims_inline.append(e_tot_st / 3.0)
        rs_ba = sum(
            1 for idx_ba in ba_comb
            if cs_ce.site_specs[int(ham_311.mapping.sc_to_prim_site[idx_ba])].sublattice_label == "A_rs"
        )
        ba_rs_fracs.append(float(rs_ba) / 3.0)
    bw_arr = np.array(boltz_w, dtype=np.float64)
    p_inline = np.exp(-beta_ce * (bw_arr - float(np.min(bw_arr))))
    p_inline = p_inline / float(np.sum(p_inline))
    ref_ba_rs = float(np.dot(p_inline, np.array(ba_rs_fracs, dtype=np.float64)))

    mc_ba_batches = []
    for b_id in range(6):
        mc_res = ce_mod.run_configurational_mc(
            ham_311,
            species_counts={"La": 3, "Ba": 3},
            temperatures_K=(t_mc_ce, 2200.0),
            n_equilibration_sweeps=80,
            n_production_sweeps=220,
            sample_interval_sweeps=1,
            seed=seed + 700 + 31 * b_id,
        )
        mc_ba_batches.append(mc_res.point_at(t_mc_ce).sublattice_occupancies["A_rs"]["Ba"])
    ce_z = batch_zscore(np.array(mc_ba_batches, dtype=np.float64), np.array(ref_ba_rs, dtype=np.float64))
    ce_sem_abs = float(ce_z["rel_l2_sem"]) * abs(ref_ba_rs)

    # 10) Melt & flux crystal growth: 4 independent unit-consistent analytic checks
    from . import melt_growth as mg_mod

    # 10a) Subregular ternary Redlich-Kister partial molar chemical potentials vs extensive finite differences
    mg_em_gd = [
        mg_mod.LiquidEndmemberSpec("Solv", {"Solv": 1.0}, 1150.0, 0.30, 0.0),
        mg_mod.LiquidEndmemberSpec("AO", {"A": 1.0}, 2000.0, 0.45, -1.2),
        mg_mod.LiquidEndmemberSpec("BO", {"B": 1.0}, 1800.0, 0.40, -0.8),
    ]
    mg_rk_gd = [
        mg_mod.RedlichKisterBinaryTerm("Solv", "AO", l0_eV=-0.15, l1_eV=0.06, dl0_dT_eV_per_K=1.0e-4),
        mg_mod.RedlichKisterBinaryTerm("Solv", "BO", l0_eV=0.11, l1_eV=-0.04),
        mg_mod.RedlichKisterBinaryTerm("AO", "BO", l0_eV=-0.22, l1_eV=0.05),
    ]
    mg_liq_gd = mg_mod.CalphadLiquidModel(mg_em_gd, binary_terms=mg_rk_gd)
    mg_x_gd = {"Solv": 0.72, "AO": 0.17, "BO": 0.11}
    mg_mu = mg_liq_gd.chemical_potentials_eV(mg_x_gd, 1300.0, min_clip=0.0)
    mg_h_fd = 1.0e-7
    mg_fd_errs = []
    for mg_k in ("Solv", "AO", "BO"):
        mg_np = dict(mg_x_gd)
        mg_nm = dict(mg_x_gd)
        mg_np[mg_k] += mg_h_fd
        mg_nm[mg_k] -= mg_h_fd
        mg_gp = sum(mg_np.values()) * mg_liq_gd.gibbs_eV_per_mol(mg_np, 1300.0)
        mg_gm = sum(mg_nm.values()) * mg_liq_gd.gibbs_eV_per_mol(mg_nm, 1300.0)
        mg_fd_errs.append(abs(mg_mu[mg_k] - (mg_gp - mg_gm) / (2.0 * mg_h_fd)))
    mg_mu_fd_err = worst(*mg_fd_errs)

    # 10b) Schroeder-van Laar ideal liquidus, Seltz binary solid-solution lens liquidus & evaporative yield
    mg_liq_svl = mg_mod.CalphadLiquidModel(
        [
            mg_mod.LiquidEndmemberSpec("Solv", {"Solv": 1.0}, 1000.0, 0.25, 0.0),
            mg_mod.LiquidEndmemberSpec("AO", {"A": 1.0}, 2000.0, 0.45, -1.0),
        ]
    )
    mg_sol_svl = mg_mod.SolidPhaseSpec("AO_s", {"A": 1.0}, energy_eV_per_fu=-1.0)
    mg_t_svl = mg_mod.solve_phase_liquidus_temperature(
        mg_liq_svl, mg_sol_svl, {"Solv": 0.80, "AO": 0.20}, t_min_K=500.0, t_max_K=2200.0
    )
    mg_t_svl_exact = 0.45 / (0.45 / 2000.0 - ps_mod.KB_EV_PER_K * math.log(0.20))
    mg_svl_err = abs((mg_t_svl or 0.0) - mg_t_svl_exact) / mg_t_svl_exact

    mg_liq_ss = mg_mod.CalphadLiquidModel(
        [
            mg_mod.LiquidEndmemberSpec("A", {"A": 1.0}, 1400.0, 0.35, 0.0),
            mg_mod.LiquidEndmemberSpec("B", {"B": 1.0}, 1100.0, 0.28, 0.0),
        ]
    )
    mg_ss_spec = mg_mod.SolidSolutionPhaseSpec(
        "AB_ss",
        sublattice=mg_mod.SublatticePartitionSpec("AB", 1.0, ("A", "B"), {"A": "A", "B": "B"}, {"A": 0.0, "B": 0.0}),
    )
    mg_ss_res = mg_mod.solve_solid_solution_liquidus_and_solidus(mg_liq_ss, mg_ss_spec, {"A": 0.40, "B": 0.60}, t_min_K=900.0, t_max_K=1600.0)
    mg_tl_ss = float(mg_ss_res.liquidus_temperature_K or 0.0)
    mg_kbt_ss = ps_mod.KB_EV_PER_K * mg_tl_ss
    mg_ya_seltz = 0.40 * math.exp(0.35 * (1.0 - mg_tl_ss / 1400.0) / mg_kbt_ss)
    mg_yb_seltz = 0.60 * math.exp(0.28 * (1.0 - mg_tl_ss / 1100.0) / mg_kbt_ss)
    mg_seltz_err = worst(abs((mg_ya_seltz + mg_yb_seltz) - 1.0), abs(float((mg_ss_res.equilibrium_site_fractions or {})["A"]) - mg_ya_seltz))

    mg_ev_traj = mg_mod.simulate_flux_evaporation_and_cooling(
        mg_liq_svl, mg_sol_svl, {"Solv": 10.0, "AO": 2.0}, [1600.0, 1600.0],
        evaporated_solvent_moles_schedule={"Solv": [0.0, 9.0]}, n_substeps=4,
    )
    mg_xeq_ev = math.exp(-(0.45 / ps_mod.KB_EV_PER_K) * (1.0 / 1600.0 - 1.0 / 2000.0))
    mg_ev_exact = 2.0 - 1.0 * mg_xeq_ev / (1.0 - mg_xeq_ev)
    mg_ev_err = abs(mg_ev_traj.total_crystallized_fu - mg_ev_exact) / abs(mg_ev_exact)
    mg_liquidus_seltz_evap_err = worst(mg_svl_err, mg_seltz_err, mg_ev_err)

    # 10c) Adaptive RK4 Scheil power law + strong-attraction (omega = -0.80 eV) sublattice partitioning
    mg_t_sch = 1200.0
    mg_k_b = 0.40
    mg_liq_sch = mg_mod.CalphadLiquidModel(
        [
            mg_mod.LiquidEndmemberSpec("Solv", {"Solv": 1.0}, 1000.0, 0.20, 0.0),
            mg_mod.LiquidEndmemberSpec("AO", {"A": 1.0}, 1800.0, 0.35, 0.0),
            mg_mod.LiquidEndmemberSpec("BO", {"B": 1.0}, 1800.0, 0.35, 0.0),
        ]
    )
    mg_sub_sch = mg_mod.SublatticePartitionSpec(
        name="AB_sub",
        site_multiplicity=1.0,
        species=("A", "B"),
        liquid_component_map={"A": "AO", "B": "BO"},
        site_energies_eV={"A": 0.0, "B": -ps_mod.KB_EV_PER_K * mg_t_sch * math.log(mg_k_b)},
    )
    mg_sch_res = mg_mod.simulate_scheil_gulliver_crystallization(
        mg_liq_sch,
        mg_sub_sch,
        {"Solv": 1.0e5, "AO": 1.0, "BO": 1.0e-4},
        [mg_t_sch, mg_t_sch],
        [0.0, 0.50],
        n_substeps=8,
    )
    mg_yb_num = mg_sch_res.steps[-1].instantaneous_site_fractions["B"]
    mg_yb_exact = mg_k_b * 1.0e-4 * ((1.0 - 0.50) ** (mg_k_b - 1.0))
    mg_scheil_err = abs(mg_yb_num - mg_yb_exact) / mg_yb_exact

    mg_sub_strong = mg_mod.SublatticePartitionSpec(
        name="AB_strong",
        site_multiplicity=1.0,
        species=("A", "B"),
        liquid_component_map={"A": "AO", "B": "BO"},
        site_energies_eV={"A": 0.0, "B": 0.0},
        regular_interactions_eV={("A", "B"): -0.80},
    )
    # Asymmetric 0.48/0.52 feed with strong attraction (omega = -0.80 eV < -7 kT):
    # strictly convex dg/dy = kT ln(y/(1-y)) + omega (1 - 2y) - (mu_A - mu_B) = 0
    mg_x_asym = {"Solv": 0.0, "AO": 0.48, "BO": 0.52}
    mg_part_strong = mg_mod.solve_equilibrium_crystal_partitioning(
        mg_liq_sch, mg_sub_strong, mg_x_asym, mg_t_sch
    )
    mg_kbt_sch = ps_mod.KB_EV_PER_K * mg_t_sch
    mg_dmu_asym = mg_kbt_sch * math.log(0.48 / 0.52)
    mg_y_lo, mg_y_hi = 1.0e-12, 1.0 - 1.0e-12
    for _ in range(90):
        mg_ym = 0.5 * (mg_y_lo + mg_y_hi)
        mg_f = mg_kbt_sch * math.log(mg_ym / (1.0 - mg_ym)) + (-0.80) * (1.0 - 2.0 * mg_ym) - mg_dmu_asym
        if mg_f < 0.0:
            mg_y_lo = mg_ym
        else:
            mg_y_hi = mg_ym
    mg_y_strong_exact = 0.5 * (mg_y_lo + mg_y_hi)
    mg_strong_err = worst(abs(mg_part_strong["site_fractions"]["A"] - mg_y_strong_exact), mg_part_strong["equilibrium_residual_eV"])
    mg_scheil_part_err = worst(mg_scheil_err, mg_strong_err)

    # 10d) Asymmetric 3-block 1D Markov transfer-matrix constructed independently from Boltzmann pair energies
    mg_mk_e = {"L1": 0.0, "L2": 0.05, "L3": 0.14}
    mg_mk_int = {
        ("L1", "L1"): 0.02, ("L2", "L2"): 0.0, ("L3", "L3"): 0.04,
        ("L1", "L2"): -0.055, ("L2", "L1"): -0.075, ("L1", "L3"): -0.01, ("L2", "L3"): -0.02,
    }
    mg_mk = mg_mod.LayerStackingMarkovModel(
        block_names=("L1", "L2", "L3"),
        block_thickness_angstrom={"L1": 5.0, "L2": 9.5, "L3": 13.0},
        block_free_energies_eV=mg_mk_e,
        interface_energies_eV=mg_mk_int,
    )
    mg_mk_rep = mg_mod.evaluate_stacking_intergrowth_markov(
        mg_mk, 1200.0, coherent_patch_cells=2.0, target_alternating_pair=("L1", "L2")
    )
    mg_blks = ("L1", "L2", "L3")
    mg_t_mat = np.zeros((3, 3), dtype=np.float64)
    mg_beta_mk = 2.0 / (ps_mod.KB_EV_PER_K * 1200.0)
    for mg_i, mg_bi in enumerate(mg_blks):
        for mg_j, mg_bj in enumerate(mg_blks):
            mg_e_ij = mg_mk_e[mg_bj] + mg_mk_int.get((mg_bi, mg_bj), mg_mk_int.get((mg_bj, mg_bi), 0.0))
            mg_t_mat[mg_i, mg_j] = math.exp(-mg_beta_mk * mg_e_ij)
    mg_ev_r, mg_vr = np.linalg.eig(mg_t_mat)
    mg_idx_r = int(np.argmax(np.real(mg_ev_r)))
    mg_lam_pf = float(np.real(mg_ev_r[mg_idx_r]))
    mg_rvec = np.abs(np.real(mg_vr[:, mg_idx_r]))
    mg_ev_l, mg_vl = np.linalg.eig(mg_t_mat.T)
    mg_idx_l = int(np.argmax(np.real(mg_ev_l)))
    mg_lvec = np.abs(np.real(mg_vl[:, mg_idx_l]))
    mg_p_ind = (mg_t_mat * mg_rvec[None, :]) / (mg_lam_pf * mg_rvec[:, None])
    mg_pi_indep = (mg_lvec * mg_rvec) / float(np.sum(mg_lvec * mg_rvec))
    mg_p_mat = mg_mk_rep.transition_probabilities
    mg_pi_rep = np.array([mg_mk_rep.stationary_block_fractions[b] for b in mg_blks])
    mg_dom_exact = (mg_pi_indep[0] * 5.0 + mg_pi_indep[1] * 9.5) / (
        mg_pi_indep[0] * (1.0 - mg_p_ind[0, 1]) + mg_pi_indep[1] * (1.0 - mg_p_ind[1, 0])
    )
    mg_markov_err = worst(
        float(np.max(np.abs(mg_p_mat - mg_p_ind))),
        float(np.max(np.abs(mg_pi_rep - mg_pi_indep))),
        abs(mg_mk_rep.mean_coherent_domain_angstrom - mg_dom_exact) / mg_dom_exact,
        mg_mk_rep.raw_row_sum_max_error,
    )
    mg_err = worst(mg_mu_fd_err, mg_liquidus_seltz_evap_err, mg_scheil_part_err, mg_markov_err)

    # 11) Vapor-phase crystal growth (PVT / CVT / CVD / BCF / Epitaxy): 4 independent analytic checks
    from . import vapor_growth as vg_mod

    # 11a) RAND isobaric & isochoric equilibrium: dG/dn_i|_{T,P}, dF/dn_i|_{T,V}, K_p(T) & JANAF Cl2 parity
    vg_t = 1200.0
    vg_kbt = ps_mod.KB_EV_PER_K * vg_t
    vg_a2 = vg_mod.GasSpeciesSpec("A2", {"A": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=0.0)
    vg_a = vg_mod.GasSpeciesSpec("A", {"A": 1.0}, enthalpy_ref_eV=0.50, entropy_ref_eV_per_K=0.0)
    vg_b2 = vg_mod.GasSpeciesSpec("B2", {"B": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=0.0)
    vg_ab = vg_mod.GasSpeciesSpec("AB", {"A": 1.0, "B": 1.0}, enthalpy_ref_eV=-0.16, entropy_ref_eV_per_K=0.0)
    vg_gas = vg_mod.IdealGasMixtureModel([vg_a2, vg_a, vg_b2, vg_ab])
    vg_eq_p = vg_mod.solve_gas_phase_equilibrium(vg_gas, {"A": 1.4, "B": 0.8}, vg_t, total_pressure_bar=1.5)
    vg_eq_v = vg_mod.solve_gas_phase_equilibrium(vg_gas, {"A": 1.4, "B": 0.8}, vg_t, volume_cm3=250.0)
    vg_kp1_ex = math.exp(-(2.0 * vg_a.standard_gibbs_eV(vg_t) - vg_a2.standard_gibbs_eV(vg_t)) / vg_kbt)
    vg_kp2_ex = math.exp(
        -(2.0 * vg_ab.standard_gibbs_eV(vg_t) - vg_a2.standard_gibbs_eV(vg_t) - vg_b2.standard_gibbs_eV(vg_t)) / vg_kbt
    )
    vg_kp_errs = []
    for vg_eq in (vg_eq_p, vg_eq_v):
        vg_pp = vg_eq.partial_pressures_bar
        vg_kp_errs.append(abs((vg_pp["A"] * vg_pp["A"] / vg_pp["A2"]) - vg_kp1_ex) / vg_kp1_ex)
        vg_kp_errs.append(abs((vg_pp["AB"] * vg_pp["AB"] / (vg_pp["A2"] * vg_pp["B2"])) - vg_kp2_ex) / vg_kp2_ex)
        vg_kp_errs.append(vg_eq.element_conservation_max_error)
        vg_kp_errs.append(vg_eq.kkt_max_residual_eV)
    vg_n_fd = {"A2": 0.4, "A": 0.2, "B2": 0.3, "AB": 0.5}
    vg_h_fd = 1.0e-7
    vg_ntot = sum(vg_n_fd.values())
    vg_mu_p = vg_gas.chemical_potentials_eV({k: (v / vg_ntot) * 1.5 for k, v in vg_n_fd.items()}, vg_t)
    vg_mu_v = vg_gas.chemical_potentials_eV(
        {k: v * vg_mod.R_BAR_CM3_PER_MOL_K * vg_t / 250.0 for k, v in vg_n_fd.items()}, vg_t
    )
    vg_fd_errs = []
    for vg_k in ("A2", "A", "B2", "AB"):
        vg_np = dict(vg_n_fd)
        vg_nm = dict(vg_n_fd)
        vg_np[vg_k] += vg_h_fd
        vg_nm[vg_k] -= vg_h_fd
        vg_dg = (
            vg_gas.gibbs_free_energy_eV(vg_np, vg_t, total_pressure_bar=1.5)
            - vg_gas.gibbs_free_energy_eV(vg_nm, vg_t, total_pressure_bar=1.5)
        ) / (2.0 * vg_h_fd)
        vg_df = (
            vg_gas.helmholtz_free_energy_eV(vg_np, vg_t, volume_cm3=250.0)
            - vg_gas.helmholtz_free_energy_eV(vg_nm, vg_t, volume_cm3=250.0)
        ) / (2.0 * vg_h_fd)
        vg_fd_errs.append(abs(vg_dg - vg_mu_p[vg_k]))
        vg_fd_errs.append(abs(vg_df - vg_mu_v[vg_k]))
    # Scale invariance of RAND equilibrium across 9 orders of magnitude (1.0 mol vs 1e-9 mol)
    vg_eq_tiny = vg_mod.solve_gas_phase_equilibrium(vg_gas, {"A": 1.4e-9, "B": 0.8e-9}, vg_t, total_pressure_bar=1.5)
    vg_scale_err = worst(
        abs(vg_eq_tiny.element_potentials_eV["A"] - vg_eq_p.element_potentials_eV["A"]),
        abs(vg_eq_tiny.element_potentials_eV["B"] - vg_eq_p.element_potentials_eV["B"]),
        abs(vg_eq_tiny.partial_pressures_bar["AB"] - vg_eq_p.partial_pressures_bar["AB"]) / vg_eq_p.partial_pressures_bar["AB"],
    )
    vg_rand_err = worst(*vg_kp_errs, *vg_fd_errs, vg_scale_err)

    # 11a-lit) Fuller, Schettler & Giddings, Ind. Eng. Chem. 58, 18 (1966) Table III: H2-N2 at 298.2 K, 1 atm (0.779 cm^2/s)
    vg_d_h2_n2 = vg_mod.evaluate_fuller_binary_diffusivity(
        vg_mod.GasSpeciesSpec("H2", {"H": 2.0}),
        vg_mod.GasSpeciesSpec("N2", {"N": 2.0}),
        298.2,
        1.01325,
    )
    vg_fuller_lit = 0.779
    vg_fuller_err = abs(vg_d_h2_n2 - vg_fuller_lit) / vg_fuller_lit

    # 11b) Congruent dissociative sublimation AB(s) <-> A(g) + 0.5 B2(g) & Stefan stagnant-gas CVT flux
    vg_sol_ab = mg_mod.SolidPhaseSpec("AB_s", {"A": 1.0, "B": 1.0}, energy_eV_per_fu=-1.8)
    vg_sp_ag = vg_mod.GasSpeciesSpec("A_g", {"A": 1.0}, enthalpy_ref_eV=0.2, entropy_ref_eV_per_K=1.2e-3)
    vg_sp_b2 = vg_mod.GasSpeciesSpec("B2_g", {"B": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=1.6e-3)
    vg_gas_ab = vg_mod.IdealGasMixtureModel([vg_sp_ag, vg_sp_b2])
    vg_sub_ab = vg_mod.solve_equilibrium_vapor_pressure(vg_gas_ab, vg_sol_ab, 1300.0)
    vg_dg_ab = vg_sp_ag.standard_gibbs_eV(1300.0) + 0.5 * vg_sp_b2.standard_gibbs_eV(1300.0) - vg_sol_ab.gibbs_eV_per_fu(1300.0)
    vg_p_ab_exact = 3.0 * ((0.5 * math.exp(-vg_dg_ab / (ps_mod.KB_EV_PER_K * 1300.0))) ** (2.0 / 3.0))
    vg_sub_err = abs(vg_sub_ab.equilibrium_vapor_pressure_bar - vg_p_ab_exact) / vg_p_ab_exact

    vg_sol_si = mg_mod.SolidPhaseSpec("Si_s", {"Si": 1.0}, energy_eV_per_fu=-2.5)
    vg_sp_si = vg_mod.GasSpeciesSpec.from_solid_sublimation("Si_g", vg_sol_si, enthalpy_of_sublimation_eV=1.4, sublimation_point_K=1500.0)
    vg_sp_ar = vg_mod.GasSpeciesSpec("Ar", {"Ar": 1.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=1.5e-3)
    vg_cvt = vg_mod.simulate_cvt_ampoule_transport(
        vg_mod.IdealGasMixtureModel([vg_sp_si, vg_sp_ar]),
        vg_sol_si,
        {"Ar": 1.0},
        t_source_K=1420.0,
        t_sink_K=1280.0,
        total_pressure_bar=1.0,
        diffusion_length_cm=12.0,
        effective_diffusivity_cm2_per_s=1.25,
    )
    vg_pv1 = math.exp(-(1.4 / ps_mod.KB_EV_PER_K) * (1.0 / 1420.0 - 1.0 / 1500.0))
    vg_pv2 = math.exp(-(1.4 / ps_mod.KB_EV_PER_K) * (1.0 / 1280.0 - 1.0 / 1500.0))
    vg_j_stefan_ex = (1.25 * 1.0 / (12.0 * vg_mod.R_BAR_CM3_PER_MOL_K * 1350.0)) * math.log((1.0 - vg_pv2) / (1.0 - vg_pv1))
    vg_cvt_err = abs(vg_cvt.molar_flux_stefan_mol_per_cm2_s - vg_j_stefan_ex) / vg_j_stefan_ex
    vg_sub_cvt_err = worst(vg_sub_err, vg_cvt_err)

    # 11c) Independent Grove CVD flux, multiphase GaAs MOVPE depletion & non-zero-start Rayleigh PVT
    vg_gr = vg_mod.evaluate_cvd_grove_growth_rate(
        precursor_partial_pressure_bar=1.0e-3,
        temperature_K=1050.0,
        boundary_layer_thickness_cm=0.4,
        gas_diffusivity_cm2_per_s=2.0,
        surface_rate_prefactor_cm_per_s=1.0e5,
        activation_energy_eV=1.0,
        solid_volume_angstrom3_per_fu=20.0,
        channel_height_cm=2.0,
        mean_flow_velocity_cm_per_s=15.0,
        axial_position_cm=4.0,
    )
    vg_hg_ind = 2.0 / 0.4
    vg_ks_ind = 1.0e5 * math.exp(-1.0 / (ps_mod.KB_EV_PER_K * 1050.0))
    vg_keff_ind = (vg_hg_ind * vg_ks_ind) / (vg_hg_ind + vg_ks_ind)
    vg_j_ind = vg_keff_ind * 1.0e-3 / (vg_mod.R_BAR_CM3_PER_MOL_K * 1050.0)
    vg_gr_ind = vg_j_ind * (20.0 * vg_mod.ANGSTROM3_PER_FU_TO_CM3_PER_MOL) * 1.0e4 * 3600.0
    vg_ax_ind = vg_gr_ind * math.exp(-4.0 * vg_keff_ind / (15.0 * 2.0))
    vg_gr_ind_err = worst(
        abs(vg_gr.growth_rate_um_per_h - vg_gr_ind) / vg_gr_ind,
        abs(float(vg_gr.axial_growth_rate_um_per_h or 0.0) - vg_ax_ind) / vg_ax_ind,
    )

    # Multiphase GaAs MOVPE V/III=50: GaAs depletes Ga so Ga(l) droplets do NOT co-deposit
    vg_ga_g = vg_mod.GasSpeciesSpec("Ga_g", {"Ga": 1.0}, enthalpy_ref_eV=2.82, entropy_ref_eV_per_K=1.75e-3)
    vg_as4_g = vg_mod.GasSpeciesSpec("As4_g", {"As": 4.0}, enthalpy_ref_eV=1.49, entropy_ref_eV_per_K=3.26e-3)
    vg_h2_g = vg_mod.GasSpeciesSpec("H2_g", {"H": 2.0}, enthalpy_ref_eV=0.0, entropy_ref_eV_per_K=1.35e-3)
    vg_movpe_gas = vg_mod.IdealGasMixtureModel([vg_ga_g, vg_as4_g, vg_h2_g])
    vg_ga_l = mg_mod.SolidPhaseSpec("Ga_l", {"Ga": 1.0}, energy_eV_per_fu=0.06, entropy_eV_per_fu_K=4.8e-4)
    vg_as_s = mg_mod.SolidPhaseSpec("As_s", {"As": 1.0}, energy_eV_per_fu=0.0, entropy_eV_per_fu_K=3.7e-4)
    vg_gaas_s = mg_mod.SolidPhaseSpec("GaAs_s", {"Ga": 1.0, "As": 1.0}, energy_eV_per_fu=-0.85, entropy_eV_per_fu_K=6.6e-4, is_target=True)
    vg_movpe_pt = vg_mod.evaluate_cvd_deposition_point(
        vg_movpe_gas, [vg_ga_l, vg_as_s, vg_gaas_s], {"Ga": 1.0e-4, "As": 5.0e-3, "H": 2.0}, 950.0, 0.1
    )
    vg_movpe_ok = (
        (vg_movpe_pt.primary_depositing_phase == "GaAs_s")
        and vg_movpe_pt.is_single_phase_deposition
        and within(0.0, float(vg_movpe_pt.parasitic_margin_eV_per_atom) - 0.05)
    )

    # Non-zero-start Rayleigh PVT [0.20, 0.85] must satisfy exact (1 - f)^(alpha - 1) invariant
    vg_ray = vg_mod.simulate_rayleigh_pvt_source_depletion(
        {"A": 1.0, "B": 2.6}, {"A": 0.65, "B": 0.35}, [0.20, 0.85], n_substeps=10
    )
    vg_ray_ya = vg_ray.steps[-1].remaining_source_fractions["A"]
    vg_ray_yb = vg_ray.steps[-1].remaining_source_fractions["B"]
    vg_ray_lhs = (vg_ray_yb / 0.35) / ((vg_ray_ya / 0.65) ** 2.6)
    vg_ray_rhs = (1.0 - 0.85) ** (2.6 - 1.0)
    vg_ray_err = abs(vg_ray_lhs - vg_ray_rhs) / vg_ray_rhs
    vg_cvd_ray_err = worst(vg_gr_ind_err, vg_ray_err, 0.0 if vg_movpe_ok else 1.0)

    # 11d) Independent 1D FD BVP for BCF (1951) terrace capture & independent transcendental root for Matthews-Blakeslee (1974)
    vg_bcf_lo = vg_mod.evaluate_bcf_step_flow_and_spiral_growth(
        temperature_K=1100.0,
        vapor_pressure_bar=1.0001e-5,
        equilibrium_vapor_pressure_bar=1.0e-5,
        molecular_mass_amu=28.0855,
        lattice_hop_distance_angstrom=3.84,
        step_height_angstrom=3.14,
        area_per_fu_angstrom2=14.7,
        desorption_energy_eV=1.6,
        surface_diffusion_barrier_eV=0.75,
        gamma_lateral_eV_per_angstrom2=0.06,
        vicinal_miscut_deg=0.5,
    )
    # Independent 1D finite-difference BVP: d^2 u / dxi^2 - zeta^2 u = -zeta^2 on [-1, 1], u(+-1) = 0
    vg_zeta_fd = vg_bcf_lo.terrace_width_nm / (2.0 * vg_bcf_lo.adatom_diffusion_length_nm)
    vg_n_fd = 400
    vg_dx = 1.0 / float(vg_n_fd)
    vg_diag_fd = np.full(vg_n_fd, 2.0 / (vg_dx * vg_dx) + vg_zeta_fd * vg_zeta_fd, dtype=np.float64)
    vg_off_fd = np.full(vg_n_fd - 1, -1.0 / (vg_dx * vg_dx), dtype=np.float64)
    vg_mat_fd = np.diag(vg_diag_fd) + np.diag(vg_off_fd, 1) + np.diag(vg_off_fd, -1)
    vg_mat_fd[0, 1] = -2.0 / (vg_dx * vg_dx)  # symmetry u'(0) = 0
    vg_u_fd = np.linalg.solve(vg_mat_fd, np.full(vg_n_fd, vg_zeta_fd * vg_zeta_fd, dtype=np.float64))
    vg_eta_fd = 1.0 - float(0.5 * vg_dx * (vg_u_fd[0] + 2.0 * float(np.sum(vg_u_fd[1:]))))
    vg_bcf_err = abs(vg_bcf_lo.terrace_capture_efficiency - vg_eta_fd) / vg_eta_fd

    vg_epi = vg_mod.evaluate_epitaxial_growth_mode_and_critical_thickness(
        film_lattice_constant_angstrom=5.658,
        substrate_lattice_constant_angstrom=5.431,
        burgers_vector_angstrom=3.84,
        poisson_ratio=0.28,
        geometry="uncapped_single_layer",
    )
    # Independent bisection of Matthews-Blakeslee (1974): h_c = C * (ln(h_c / b) + 1)
    vg_eps_ind = abs((5.431 - 5.658) / 5.658)
    vg_c_mb = (3.84 * (1.0 - 0.28 * 0.25)) / (8.0 * math.pi * 1.28 * vg_eps_ind * 0.5)
    vg_h_lo, vg_h_hi = 3.84, 500.0
    for _ in range(80):
        vg_hm = 0.5 * (vg_h_lo + vg_h_hi)
        if vg_hm - vg_c_mb * (math.log(vg_hm / 3.84) + 1.0) < 0.0:
            vg_h_lo = vg_hm
        else:
            vg_h_hi = vg_hm
    vg_hc_ind = 0.5 * (vg_h_lo + vg_h_hi)
    vg_mb_err = abs(vg_epi.critical_thickness_angstrom - vg_hc_ind) / vg_hc_ind
    vg_bcf_mb_err = worst(vg_bcf_err, vg_mb_err)
    vg_err = worst(vg_rand_err, vg_fuller_err, vg_sub_cvt_err, vg_cvd_ray_err, vg_bcf_mb_err)

    # 12) Synthesis suite: solid-state pathways, Brouwer/Fick annealing, Lamé container safety, PXRD, Pourbaix & TTT
    from . import abinitio as ab_mod
    from . import container_compatibility as cc_mod
    from . import post_growth_annealing as pga_mod
    from . import pourbaix_leaching as pbx_mod
    from . import powder_xrd as xrd_mod
    from . import solid_state_synthesis as sss_mod
    from . import ttt_kinetics as ttt_mod

    # 12a) Solid-state interfacial hull, Carter (1961) spherical shell ODE & uphill metastable trap guard
    ss_phases = [
        sss_mod.SynthesisPhaseSpec("A_s", {"A": 1.0}, 0.0),
        sss_mod.SynthesisPhaseSpec("B_s", {"B": 1.0}, 0.0),
        sss_mod.SynthesisPhaseSpec("AB_s", {"A": 1.0, "B": 1.0}, -0.40),
        sss_mod.SynthesisPhaseSpec("AB_meta", {"A": 1.0, "B": 1.0}, -0.30),
    ]
    ss_ir = sss_mod.evaluate_interfacial_pair_reaction(ss_phases, "A_s", "B_s", 1000.0)
    ss_hull_err = abs(ss_ir.max_driving_force_meV_per_atom - (-200.0)) / 200.0
    ss_meta_rank = sss_mod.rank_precursor_reaction_pathways(ss_phases, "AB_meta", [("A_s", "B_s")], 1000.0)
    ss_uphill_ok = ss_meta_rank[0].has_kinetic_trap_risk and ss_meta_rank[0].is_thermodynamically_uphill
    # Independent Simpson integration of Carter (1961) radial shell diffusion rate: dg/dalpha = (2/3) * [(1-a)^(-1/3) - (1+(z-1)a)^(-1/3)]
    ss_z_carter = 1.6
    ss_a_grid = np.linspace(0.0, 0.65, 2001)
    ss_integrand = (2.0 / 3.0) * (((1.0 - ss_a_grid) ** (-1.0 / 3.0)) - ((1.0 + (ss_z_carter - 1.0) * ss_a_grid) ** (-1.0 / 3.0)))
    ss_h_a = float(ss_a_grid[1] - ss_a_grid[0])
    ss_g_ode = (ss_h_a / 3.0) * float(ss_integrand[0] + ss_integrand[-1] + 4.0 * np.sum(ss_integrand[1:-1:2]) + 2.0 * np.sum(ss_integrand[2:-2:2]))
    ss_g_carter = sss_mod.spherical_diffusion_g_of_alpha(0.65, model="carter", volume_ratio_z=ss_z_carter)
    ss_a_rt = sss_mod.invert_spherical_diffusion_alpha(ss_g_carter, model="carter", volume_ratio_z=ss_z_carter)
    ss_err = worst(ss_hull_err, abs(ss_g_carter - ss_g_ode) / ss_g_ode, abs(ss_a_rt - 0.65), 0.0 if ss_uphill_ok else 1.0)

    # 12b) O'Neill & Pownceby (1993) Ni/NiO getter pO2, Brouwer -1/6 & +1/4 slopes, and TR-BDF2 Fickian switch
    pga_ninio = pga_mod.evaluate_redox_buffer_oxygen_potential(1000.0, getter_buffer="Ni/NiO")
    pga_ninio_lit = -15.62  # O'Neill & Pownceby, Contrib. Mineral. Petrol. 114, 296 (1993)
    pga_ninio_err = abs(pga_ninio["log10_p_o2_bar"] - pga_ninio_lit)
    pga_vo = pga_mod.BrouwerDefectSpec("V_O", charge=+2, site_multiplicity=3.0, formation_energy_vbm_eV=-1.2, oxygen_stoichiometry_change=-1.0)
    pga_p1 = pga_mod.solve_brouwer_defect_equilibrium([pga_vo], 1000.0, 1.0e-12, band_gap_eV=3.0)
    pga_p2 = pga_mod.solve_brouwer_defect_equilibrium([pga_vo], 1000.0, 1.0e-8, band_gap_eV=3.0)
    pga_slope_vo = (math.log(pga_p2.defect_concentrations_per_fu["V_O"]) - math.log(pga_p1.defect_concentrations_per_fu["V_O"])) / math.log(1.0e4)
    pga_acc1 = pga_mod.solve_brouwer_defect_equilibrium([pga_vo], 1000.0, 1.0e-4, band_gap_eV=3.0, fixed_dopant_charge_per_fu=-0.05)
    pga_acc2 = pga_mod.solve_brouwer_defect_equilibrium([pga_vo], 1000.0, 1.0, band_gap_eV=3.0, fixed_dopant_charge_per_fu=-0.05)
    pga_slope_h = (math.log(pga_acc2.hole_per_fu) - math.log(pga_acc1.hole_per_fu)) / math.log(1.0e4)
    pga_brouwer_err = worst(
        abs(pga_slope_vo - (-1.0 / 6.0)),
        abs(pga_slope_h - 0.25),
        abs(float(pga_p1.darken_thermodynamic_factor or 0.0) - 3.0) / 3.0,
    )
    pga_fo = 0.15
    pga_a_um = 100.0
    pga_d_cm2s = 1.0e-6
    pga_t_s = pga_fo * ((pga_a_um * 1.0e-4) ** 2) / pga_d_cm2s
    pga_cn_slab = pga_mod.simulate_fickian_annealing_profile(
        half_dimension_um=pga_a_um, d0_cm2_per_s=pga_d_cm2s, activation_energy_eV=0.0,
        times_s=[0.0, pga_t_s], temperatures_K=[1000.0, 1000.0], equilibrium_surface_concentrations=[1.0, 1.0],
        geometry="slab", n_radial_cells=120, n_time_substeps_per_segment=60,
    )
    pga_ex_slab = pga_mod.exact_isothermal_fick_fractional_uptake(pga_fo, geometry="slab")
    pga_cn_sph = pga_mod.simulate_fickian_annealing_profile(
        half_dimension_um=pga_a_um, d0_cm2_per_s=pga_d_cm2s, activation_energy_eV=0.0,
        times_s=[0.0, pga_t_s], temperatures_K=[1000.0, 1000.0], equilibrium_surface_concentrations=[1.0, 1.0],
        geometry="sphere", n_radial_cells=120, n_time_substeps_per_segment=60,
    )
    pga_ex_sph = pga_mod.exact_isothermal_fick_fractional_uptake(pga_fo, geometry="sphere")
    # Atmosphere switch c_eq: 1.0 -> 0.0 for Fo=8 must decay monotonically to < 1e-5 with zero oscillation
    pga_t_long = 8.0 * ((pga_a_um * 1.0e-4) ** 2) / pga_d_cm2s
    pga_sw = pga_mod.simulate_fickian_annealing_profile(
        half_dimension_um=pga_a_um, d0_cm2_per_s=pga_d_cm2s, activation_energy_eV=0.0,
        times_s=[0.0, pga_t_s, pga_t_s, pga_t_s + pga_t_long],
        temperatures_K=[1000.0, 1000.0, 1000.0, 1000.0],
        equilibrium_surface_concentrations=[1.0, 1.0, 0.0, 0.0],
        geometry="slab", n_radial_cells=80, n_time_substeps_per_segment=24,
    )
    pga_err = worst(
        pga_brouwer_err,
        abs(pga_cn_slab.fractional_equilibration - pga_ex_slab),
        abs(pga_cn_sph.fractional_equilibration - pga_ex_sph),
        abs(pga_sw.surface_concentration),
        abs(pga_sw.volume_average_concentration),
    )

    # 12c) Container Lamé Cauchy equilibrium, exact 2nd-order thin-wall Barlow expansion (zero rescaling),
    #      open-pO2 Pt oxidation & missing-data "unknown" guard
    cc_r_mid = 6.0
    cc_dr = 1.0e-5
    cc_sr_p, _ = cc_mod.evaluate_lame_cylinder_stresses_MPa(cc_r_mid + cc_dr, 5.0, 7.0, 40.0, 1.0)
    cc_sr_m, _ = cc_mod.evaluate_lame_cylinder_stresses_MPa(cc_r_mid - cc_dr, 5.0, 7.0, 40.0, 1.0)
    cc_sr_0, cc_st_0 = cc_mod.evaluate_lame_cylinder_stresses_MPa(cc_r_mid, 5.0, 7.0, 40.0, 1.0)
    cc_cauchy_err = abs((cc_sr_p - cc_sr_m) / (2.0 * cc_dr) + (cc_sr_0 - cc_st_0) / cc_r_mid) / abs(cc_st_0 / cc_r_mid)
    cc_thin = cc_mod.audit_sealed_ampoule_pressure_safety(
        inner_diameter_mm=200.0, outer_diameter_mm=200.002, temperature_K=1000.0, internal_pressure_bar=10.0, external_pressure_bar=1.0
    )
    # Exact asymptotic expansion: sigma_theta(r_i) = sigma_Barlow + 0.1 * (P_i - 3 P_o) / 2 + O((t/r_i))
    cc_barlow_o1 = cc_thin.barlow_thin_wall_hoop_stress_MPa + 0.1 * 0.5 * (10.0 - 3.0 * 1.0)
    cc_barlow_err = abs(cc_thin.lame_inner_hoop_stress_MPa - cc_barlow_o1) / cc_thin.barlow_thin_wall_hoop_stress_MPa
    # Open-pO2 oxidative Pt corrosion (Pt + BaO + O2 -> BaPtO3) vs missing-data "unknown"
    cc_pt_pool = [
        sss_mod.SynthesisPhaseSpec("BaO", {"Ba": 1.0, "O": 1.0}, -5.70),
        sss_mod.SynthesisPhaseSpec("BaPtO3", {"Ba": 1.0, "Pt": 1.0, "O": 3.0}, -9.70),
    ]
    cc_pt_air = cc_mod.audit_container_compatibility("Pt", "BaO", cc_pt_pool, 1000.0, p_o2_bar=0.21, energy_convention="gibbs_formation_T")
    cc_unk = cc_mod.audit_container_compatibility("Al2O3", "BaO", [sss_mod.SynthesisPhaseSpec("BaO", {"Ba": 1.0, "O": 1.0}, -5.70)], 1000.0, p_o2_bar=0.21)
    cc_guard_ok = (cc_pt_air.status == "incompatible") and ("BaPtO3" in cc_pt_air.corrosion_products) and (cc_unk.status == "unknown")
    cc_err = worst(cc_cauchy_err, cc_barlow_err, 0.0 if cc_guard_ok else 1.0)

    # 12d) PXRD true rocksalt Fm-3m MgO + diamond Fd-3m Si, Te Cromer-Mann, Fe anomalous dispersion,
    #      0.3%-strained 50/50 wt% unmixing & O(log N) Hendricks-Teller vs direct O(N^2)
    xrd_a_mgo = 4.2112
    xrd_fcc_mg = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    xrd_fcc_o = [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]
    xrd_s_mgo = ab_mod.CrystalStructure(
        np.diag([xrd_a_mgo, xrd_a_mgo, xrd_a_mgo]),
        [ab_mod.CrystalSite(i, f"Mg{i}", "Mg", fc, tuple(c * xrd_a_mgo for c in fc)) for i, fc in enumerate(xrd_fcc_mg)]
        + [ab_mod.CrystalSite(4 + i, f"O{i}", "O", fc, tuple(c * xrd_a_mgo for c in fc)) for i, fc in enumerate(xrd_fcc_o)],
        formula="MgO",
    )
    xrd_s_mgo_2x = ab_mod.CrystalStructure(
        np.diag([2.0 * xrd_a_mgo, xrd_a_mgo, xrd_a_mgo]),
        [
            ab_mod.CrystalSite(
                i + 8 * sx, f"{s.label}_{sx}", s.element,
                ((s.frac_coords[0] + sx) / 2.0, s.frac_coords[1], s.frac_coords[2]),
                ((s.frac_coords[0] + sx) * xrd_a_mgo, s.frac_coords[1] * xrd_a_mgo, s.frac_coords[2] * xrd_a_mgo),
            )
            for sx in (0, 1)
            for i, s in enumerate(xrd_s_mgo.sites)
        ],
        formula="Mg8O8",
    )
    xrd_a_si = 5.43102
    xrd_si_fc = [
        (0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0),
        (0.25, 0.25, 0.25), (0.25, 0.75, 0.75), (0.75, 0.25, 0.75), (0.75, 0.75, 0.25),
    ]
    xrd_s_si = ab_mod.CrystalStructure(
        np.diag([xrd_a_si, xrd_a_si, xrd_a_si]),
        [ab_mod.CrystalSite(i, f"Si{i}", "Si", fc, tuple(c * xrd_a_si for c in fc)) for i, fc in enumerate(xrd_si_fc)],
        formula="Si",
    )
    xrd_p_mgo = xrd_mod.simulate_powder_xrd(xrd_s_mgo, two_theta_min_deg=20.0, two_theta_max_deg=70.0, step_deg=0.05)
    xrd_p_mgo_2x = xrd_mod.simulate_powder_xrd(xrd_s_mgo_2x, two_theta_min_deg=20.0, two_theta_max_deg=70.0, step_deg=0.05)
    xrd_p_si = xrd_mod.simulate_powder_xrd(xrd_s_si, two_theta_min_deg=20.0, two_theta_max_deg=70.0, step_deg=0.05)
    xrd_sc_err = float(np.max(np.abs(xrd_p_mgo.absolute_profile_intensity - xrd_p_mgo_2x.absolute_profile_intensity))) / float(np.max(xrd_p_mgo.absolute_profile_intensity))
    # Verify FCC rocksalt MgO (200) strongest peak at 42.92 deg and diamond Si (111) at 28.44 deg (with (100)/(200) absences)
    xrd_mgo_hkls = {tuple(sorted(abs(x) for x in r.hkl)) for r in xrd_p_mgo.reflections}
    xrd_si_hkls = {tuple(sorted(abs(x) for x in r.hkl)) for r in xrd_p_si.reflections}
    xrd_sys_ok = ((0, 0, 1) not in xrd_mgo_hkls) and ((0, 0, 2) in xrd_mgo_hkls) and ((0, 0, 2) not in xrd_si_hkls) and ((1, 1, 1) in xrd_si_hkls)
    # Strained 0.3% MgO + Si 50/50 wt% unmixing
    xrd_a_mgo_str = xrd_a_mgo * 1.003
    xrd_s_mgo_str = ab_mod.CrystalStructure(
        np.diag([xrd_a_mgo_str, xrd_a_mgo_str, xrd_a_mgo_str]),
        [ab_mod.CrystalSite(s.index, s.label, s.element, s.frac_coords, tuple(c * xrd_a_mgo_str for c in s.frac_coords)) for s in xrd_s_mgo.sites],
        formula="MgO",
    )
    xrd_p_mgo_str = xrd_mod.simulate_powder_xrd(xrd_s_mgo_str, two_theta_min_deg=20.0, two_theta_max_deg=70.0, step_deg=0.05)
    xrd_y_mix = (0.5 / xrd_p_mgo_str.theoretical_density_g_per_cm3) * xrd_p_mgo_str.absolute_profile_intensity + (0.5 / xrd_p_si.theoretical_density_g_per_cm3) * xrd_p_si.absolute_profile_intensity
    xrd_unmix = xrd_mod.unmix_multiphase_xrd_weights(xrd_p_mgo.two_theta_grid_deg, xrd_y_mix, [xrd_p_mgo, xrd_p_si], phase_names=["MgO", "Si"])
    xrd_unmix_err = abs(xrd_unmix.weight_fractions["MgO"] - 0.5)
    # Te Cromer-Mann at s=0.25 A^-1 (IT Vol C: 38.70) & Fe Cu Ka anomalous dispersion (IT Vol C: f'=-1.134, f''=3.197)
    xrd_te_err = abs(float(xrd_mod.atomic_scattering_factor_f0("Te", 0.25)) - 38.70) / 38.70
    xrd_fe_fp, xrd_fe_fpp = xrd_mod.anomalous_scattering_factor_fp_fpp("Fe", xrd_mod.WAVELENGTH_CU_KA1_A)
    xrd_anom_err = worst(abs(xrd_fe_fp - (-1.134)), abs(xrd_fe_fpp - 3.197))
    # Independent O(N^2) direct Hendricks-Teller sum for N = 24 layers vs O(log N) binary doubling
    xrd_ht_qz = np.array([0.45, 0.90, 1.35], dtype=np.float64)
    xrd_ht_res = xrd_mod.simulate_hendricks_teller_stacking_diffraction(
        mg_mk, 1200.0, xrd_ht_qz, block_form_factors={"L1": 1.0, "L2": 1.8, "L3": 0.6}, n_layers=24, coherent_patch_cells=2.0
    )
    xrd_ht_f = np.array([1.0, 1.8, 0.6], dtype=np.complex128)
    xrd_ht_d = np.array([5.0, 9.5, 13.0], dtype=np.float64)
    xrd_ht_pi = np.diag(mg_pi_rep.astype(np.complex128))
    xrd_ht_errs = []
    for xrd_iq, xrd_qv in enumerate(xrd_ht_qz):
        xrd_q = mg_p_mat * np.exp(1.0j * float(xrd_qv) * xrd_ht_d)[:, None]
        xrd_s_dir = np.zeros((3, 3), dtype=np.complex128)
        xrd_qp = np.eye(3, dtype=np.complex128)
        for xrd_k in range(1, 24):
            xrd_qp = xrd_qp @ xrd_q
            xrd_s_dir += (1.0 - xrd_k / 24.0) * xrd_qp
        xrd_i_dir = float(np.real(np.vdot(xrd_ht_f, xrd_ht_pi @ xrd_ht_f))) + 2.0 * float(
            np.real(np.vdot(xrd_ht_f, (xrd_ht_pi @ xrd_s_dir) @ xrd_ht_f))
        )
        xrd_ht_errs.append(abs(float(xrd_ht_res.intensity_per_layer[xrd_iq]) - xrd_i_dir) / worst(1.0e-12, abs(xrd_i_dir)))
    xrd_err = worst(xrd_sc_err, xrd_unmix_err, xrd_te_err, xrd_anom_err, 0.0 if xrd_sys_ok else 1.0, *xrd_ht_errs)

    # 12e) Pourbaix Nernst carbonate pKa1/pKa2, Fe2+/Fe3+ E^0 & selective flux-washing + missing-ion/solid-precipitate guards
    pbx_t = 298.15
    pbx_nernst = ps_mod.KB_EV_PER_K * pbx_t * math.log(10.0)
    pbx_pka1 = (pbx_mod.BUILTIN_AQUEOUS_IONS["HCO3-"].standard_gibbs_formation_eV - pbx_mod.BUILTIN_AQUEOUS_IONS["H2CO3_aq"].standard_gibbs_formation_eV) / pbx_nernst
    pbx_pka2 = (pbx_mod.BUILTIN_AQUEOUS_IONS["CO3^2-"].standard_gibbs_formation_eV - pbx_mod.BUILTIN_AQUEOUS_IONS["HCO3-"].standard_gibbs_formation_eV) / pbx_nernst
    pbx_psi_1a = pbx_mod.evaluate_pourbaix_species_potential(pbx_mod.BUILTIN_AQUEOUS_IONS["H2CO3_aq"], pbx_pka1, 0.5, aqueous_activity_M=1.0)
    pbx_psi_1b = pbx_mod.evaluate_pourbaix_species_potential(pbx_mod.BUILTIN_AQUEOUS_IONS["HCO3-"], pbx_pka1, 0.5, aqueous_activity_M=1.0)
    pbx_psi_2a = pbx_mod.evaluate_pourbaix_species_potential(pbx_mod.BUILTIN_AQUEOUS_IONS["HCO3-"], pbx_pka2, 0.5, aqueous_activity_M=1.0)
    pbx_psi_2b = pbx_mod.evaluate_pourbaix_species_potential(pbx_mod.BUILTIN_AQUEOUS_IONS["CO3^2-"], pbx_pka2, 0.5, aqueous_activity_M=1.0)
    pbx_fe_e0 = pbx_mod.BUILTIN_AQUEOUS_IONS["Fe3+"].standard_gibbs_formation_eV - pbx_mod.BUILTIN_AQUEOUS_IONS["Fe2+"].standard_gibbs_formation_eV
    pbx_her, pbx_oer = pbx_mod.water_electrochemical_window_V(7.0)
    # Actual selective leaching window + missing-ion "unknown" guard + Sn -> SnO2 solid-precipitate rejection
    pbx_pool_ok = [
        pbx_mod.BUILTIN_AQUEOUS_IONS["K+"],
        pbx_mod.BUILTIN_AQUEOUS_IONS["H2CO3_aq"],
        pbx_mod.BUILTIN_AQUEOUS_IONS["HCO3-"],
        pbx_mod.BUILTIN_AQUEOUS_IONS["CO3^2-"],
        pbx_mod.EXTENDED_AQUEOUS_IONS["TiO2+"],
        pbx_mod.PourbaixSpeciesSpec.from_kJ_per_mol("K2CO3_s", "solid", {"K": 2.0, "C": 1.0, "O": 3.0}, -1063.5),
        pbx_mod.PourbaixSpeciesSpec.from_kJ_per_mol("TiO2_s", "solid", {"Ti": 1.0, "O": 2.0}, -889.5),
    ]
    pbx_win_ok = pbx_mod.find_selective_leaching_window(pbx_pool_ok, "TiO2_s", "K2CO3_s", [2.0, 7.0, 12.0])
    pbx_pool_nd_missing = [
        pbx_mod.BUILTIN_AQUEOUS_IONS["K+"],
        pbx_mod.BUILTIN_AQUEOUS_IONS["Cl-"],
        pbx_mod.PourbaixSpeciesSpec.from_kJ_per_mol("KCl_s", "solid", {"K": 1.0, "Cl": 1.0}, -409.14),
        pbx_mod.PourbaixSpeciesSpec.from_kJ_per_mol("Nd2O3_s", "solid", {"Nd": 2.0, "O": 3.0}, -1720.8),
    ]
    pbx_missing_refused = False
    try:
        pbx_mod.find_selective_leaching_window(pbx_pool_nd_missing, "Nd2O3_s", "KCl_s", [1.0, 7.0, 13.0])
    except ValueError:
        pbx_missing_refused = True
    pbx_pool_sn = [
        pbx_mod.EXTENDED_AQUEOUS_IONS["Sn2+"],
        pbx_mod.EXTENDED_AQUEOUS_IONS["Sn(OH)6^2-"],
        pbx_mod.EXTENDED_AQUEOUS_IONS["TiO2+"],
        pbx_mod.PourbaixSpeciesSpec.from_kJ_per_mol("Sn_s", "solid", {"Sn": 1.0}, 0.0),
        pbx_mod.PourbaixSpeciesSpec.from_kJ_per_mol("SnO2_s", "solid", {"Sn": 1.0, "O": 2.0}, -519.6),
        pbx_mod.PourbaixSpeciesSpec.from_kJ_per_mol("TiO2_s", "solid", {"Ti": 1.0, "O": 2.0}, -889.5),
    ]
    pbx_win_sn_neutral = pbx_mod.find_selective_leaching_window(pbx_pool_sn, "TiO2_s", "Sn_s", [6.0, 7.0, 8.0])
    pbx_sel_ok = pbx_win_ok.has_selective_window and pbx_missing_refused and (not pbx_win_sn_neutral.has_selective_window)
    pbx_err = worst(
        abs(pbx_psi_1a - pbx_psi_1b),
        abs(pbx_psi_2a - pbx_psi_2b),
        abs(pbx_fe_e0 - 0.769),
        abs((pbx_oer - pbx_her) - 0.5 * abs(pbx_mod.H2O_LIQUID_GIBBS_298_EV)),
        0.0 if pbx_sel_ok else 1.0,
    )

    # 12f) Independent raw-equation CNT + Avrami (1939) JMAK + Cahn (1956) Scheil critical cooling rate
    ttt_wet_err = worst(
        abs(ttt_mod.heterogeneous_wetting_factor(90.0) - 0.5),
        abs(ttt_mod.heterogeneous_wetting_factor(60.0) - (5.0 / 32.0)),
    )
    ttt_kw = dict(
        equilibrium_temperature_K=1200.0,
        transformation_enthalpy_eV_per_atom=0.18,
        interfacial_energy_eV_per_angstrom2=0.015,
        atomic_volume_angstrom3=15.0,
        diffusion_activation_eV=1.1,
        onset_fraction=0.01,
    )
    ttt_cct = ttt_mod.evaluate_cct_and_critical_cooling_rate(t_end_K=400.0, **ttt_kw)
    # Independent composite Simpson integral of 1 / tau_ind(T; X=0.01) directly from raw CNT/JMAK physics
    ttt_t_grid = np.linspace(400.0, 1199.5, 401)
    ttt_inv_tau_ind = np.zeros_like(ttt_t_grid)
    ttt_n0_m3 = 1.0 / (15.0 * 1.0e-30)
    ttt_a0_A = 15.0 ** (1.0 / 3.0)
    ttt_a_hop_m = ttt_a0_A * 1.0e-10
    for ttt_i, ttt_tk in enumerate(ttt_t_grid):
        ttt_kbt = ps_mod.KB_EV_PER_K * float(ttt_tk)
        ttt_dgv = 0.18 * (1200.0 - float(ttt_tk)) / 1200.0
        ttt_dgvol = ttt_dgv / 15.0
        ttt_rstar = 2.0 * 0.015 / ttt_dgvol
        ttt_dgs = (16.0 * math.pi * (0.015 ** 3)) / (3.0 * ttt_dgvol * ttt_dgvol)
        ttt_nstar = worst(1.0, (4.0 * math.pi * (ttt_rstar ** 3)) / (3.0 * 15.0))
        ttt_zeld = math.sqrt(ttt_dgs / (3.0 * math.pi * ttt_kbt * (ttt_nstar ** 2)))
        ttt_jmp = 1.0e13 * math.exp(-1.1 / ttt_kbt)
        ttt_beta = 4.0 * math.pi * ((ttt_rstar / ttt_a0_A) ** 2) * ttt_jmp
        ttt_i_ss = ttt_n0_m3 * ttt_zeld * ttt_beta * math.exp(-float(np.minimum(700.0, ttt_dgs / ttt_kbt)))
        ttt_u_g = ttt_a_hop_m * ttt_jmp * (1.0 - math.exp(-ttt_dgv / ttt_kbt))
        ttt_k_av = (math.pi / 3.0) * ttt_i_ss * (ttt_u_g ** 3)
        if ttt_k_av > 0.0:
            ttt_tau = ((-math.log(1.0 - 0.01)) / ttt_k_av) ** 0.25
            ttt_inv_tau_ind[ttt_i] = 1.0 / ttt_tau
    ttt_dt_s = float(ttt_t_grid[1] - ttt_t_grid[0])
    ttt_rc_ind = (ttt_dt_s / 3.0) * float(ttt_inv_tau_ind[0] + ttt_inv_tau_ind[-1] + 4.0 * np.sum(ttt_inv_tau_ind[1:-1:2]) + 2.0 * np.sum(ttt_inv_tau_ind[2:-2:2]))
    ttt_rc_err = abs(ttt_cct.critical_cooling_rate_K_per_s - ttt_rc_ind) / ttt_rc_ind
    # Explicit JMAK Avrami exponent check: t_99 / t_01 == (ln(100) / ln(1/0.99))^(1/n)
    ttt_pt_900 = ttt_mod.evaluate_cnt_jmak_point(temperature_K=900.0, equilibrium_temperature_K=1200.0, transformation_enthalpy_eV_per_atom=0.18, interfacial_energy_eV_per_angstrom2=0.015, atomic_volume_angstrom3=15.0, diffusion_activation_eV=1.1)
    ttt_jmak_ratio_ex = (math.log(100.0) / (-math.log(0.99))) ** 0.25
    ttt_jmak_err = abs((ttt_pt_900.time_to_99pct_s / ttt_pt_900.time_to_1pct_s) - ttt_jmak_ratio_ex) / ttt_jmak_ratio_ex
    ttt_err = worst(ttt_wet_err, ttt_rc_err, ttt_jmak_err)

    checks = (
        CheckRecord("dfpt_rocksalt_dielectric_three_way_and_lst", dfpt_err, 1.0e-10 * eps0_lst, "analytic", eps0_lst,
                    subject=("dfpt",), reference="Lyddane-Sachs-Teller eps0 = eps_inf + 8 pi (Z*)^2 / (Omega K)"),
        CheckRecord("property_tensors_nye_independent_counts", 0.0 if pt_ok else 1.0, 1.0e-12, "analytic", 1.0,
                    subject=("property_tensors",), reference="Nye crystal point-group tensor ranks & Cr2O3 magnetoelectric"),
        CheckRecord("elasticity_compliance_and_diamond_bulk_modulus", elast_err, 1.0e-11, "analytic", 1.0,
                    subject=("elasticity",), reference="Hooke compliance inverse & cubic K_bulk = (C11 + 2 C12) / 3"),
        CheckRecord("phase_stability_birch_murnaghan_and_pdv_hull", ps_err, 1.0e-8, "analytic", 1.0,
                    subject=("phase_stability",), reference="3rd-order Birch-Murnaghan EOS & exact P*DeltaV Legendre enthalpy hull"),
        CheckRecord("cluster_expansion_sanchez_holdout_and_detailed_balance", ce_analytic_err, 1.0e-7, "analytic", 1.0,
                    subject=("cluster_expansion",), reference="Sanchez-Ducastelle-Gratias (1984) orthonormality, held-out ECI recovery & Markov detailed balance"),
        CheckRecord("cluster_expansion_swap_mc_vs_exact_enumeration", ce_z["z"], 3.5, "independent_implementation", abs(ref_ba_rs),
                    subject=("cluster_expansion",), against=("inline_exact_enumeration",),
                    reference="direct C(6,3)=20 canonical partition-function sum for 2-sublattice Ba/La site preference",
                    error_bar=ce_sem_abs, exact_reference="exact_enumeration"),
        CheckRecord("melt_growth_rk_chemical_potential_vs_finite_difference", mg_mu_fd_err, 1.0e-8, "analytic", 1.0,
                    subject=("melt_growth",),
                    reference="Subregular Redlich-Kister partial molar chemical potential mu_m = d(N*G)/dn_m"),
        CheckRecord("melt_growth_schroeder_van_laar_seltz_and_evaporation", mg_liquidus_seltz_evap_err, 1.0e-5, "analytic", 1.0,
                    subject=("melt_growth",),
                    reference="Schroeder-van Laar liquidus, Seltz ideal solid-solution lens & evaporative mass balance"),
        CheckRecord("melt_growth_rk4_scheil_power_law_and_strong_attraction", mg_scheil_part_err, 5.0e-4, "analytic", 1.0,
                    subject=("melt_growth",),
                    reference="Adaptive RK4 Scheil power law & strong-attraction (omega=-0.80 eV) sublattice equilibrium"),
        CheckRecord("melt_growth_asymmetric_markov_stationary_and_renewal_domain", mg_markov_err, 1.0e-11, "analytic", 1.0,
                    subject=("melt_growth",),
                    reference="Asymmetric 3-block transfer-matrix stationary distribution & Renewal-Reward domain length"),
        CheckRecord("vapor_growth_rand_gibbs_helmholtz_and_mass_action", vg_rand_err, 1.0e-8, "analytic", 1.0,
                    subject=("vapor_growth",),
                    reference="Isobaric dG/dn_i, isochoric dF/dn_i, exact K_p(T) mass action & 1e-9 mol scale invariance"),
        CheckRecord("vapor_growth_fuller_h2_n2_diffusivity_literature", vg_fuller_err, 0.02, "literature", 1.0,
                    subject=("vapor_growth",),
                    reference="Fuller, Schettler & Giddings, Ind. Eng. Chem. 58, 18 (1966): H2-N2 binary diffusivity at 298.2 K"),
        CheckRecord("vapor_growth_dissociative_sublimation_and_cvt_stefan", vg_sub_cvt_err, 1.0e-7, "analytic", 1.0,
                    subject=("vapor_growth",),
                    reference="Congruent dissociative sublimation AB(s) <-> A(g) + 0.5 B2(g) & Stefan (1873) stagnant-film CVT flux"),
        CheckRecord("vapor_growth_cvd_grove_movpe_and_rayleigh_pvt", vg_cvd_ray_err, 5.0e-4, "analytic", 1.0,
                    subject=("vapor_growth",),
                    reference="Independent Grove CVD flux, multiphase GaAs MOVPE depletion & non-zero-start Rayleigh PVT"),
        CheckRecord("vapor_growth_bcf_bvp_and_matthews_blakeslee", vg_bcf_mb_err, 1.0e-4, "analytic", 1.0,
                    subject=("vapor_growth",),
                    reference="Burton, Cabrera & Frank, Philos. Trans. R. Soc. A 243, 299 (1951) 1D FD BVP & Matthews & Blakeslee, J. Cryst. Growth 27, 118 (1974)"),
        CheckRecord("solid_state_synthesis_interfacial_hull_and_carter_ode", ss_err, 1.0e-6, "analytic", 1.0,
                    subject=("solid_state_synthesis",),
                    reference="Interfacial tie-line hull, uphill trap guard & Carter, J. Chem. Phys. 34, 2010 (1961) shell diffusion ODE"),
        CheckRecord("post_growth_annealing_ninio_getter_literature", pga_ninio_err, 0.15, "literature", 15.62,
                    subject=("post_growth_annealing",),
                    reference="O'Neill & Pownceby, Contrib. Mineral. Petrol. 114, 296 (1993): Ni/NiO log10(pO2) at 1000 K"),
        CheckRecord("post_growth_annealing_brouwer_slopes_and_fick_trbdf2", pga_err, 3.0e-3, "analytic", 1.0,
                    subject=("post_growth_annealing",),
                    reference="Kröger-Vink -1/6 & +1/4 Brouwer slopes, Darken=3, Carslaw-Jaeger slab/sphere & TR-BDF2 switch"),
        CheckRecord("container_compatibility_lame_barlow_and_pt_oxidation", cc_err, 1.0e-8, "analytic", 1.0,
                    subject=("container_compatibility",),
                    reference="Lamé Cauchy radial equilibrium, O((t/r)^2) Barlow expansion & Alcock & Hooper, Proc. R. Soc. A 254, 551 (1960)"),
        CheckRecord("powder_xrd_rocksalt_unmixing_cromer_mann_and_hendricks_teller", xrd_err, 5.0e-3, "analytic", 1.0,
                    subject=("powder_xrd",),
                    reference="Rocksalt MgO/diamond Si strained wt% unmixing, Cromer & Mann, Acta Cryst. A 24, 321 (1968), Cromer & Liberman, J. Chem. Phys. 53, 1891 (1970) & Hendricks & Teller, J. Chem. Phys. 10, 147 (1942)"),
        CheckRecord("pourbaix_leaching_nernst_pka_and_selective_wash", pbx_err, 1.0e-4, "analytic", 1.0,
                    subject=("pourbaix_leaching",),
                    reference="Persson et al., Phys. Rev. B 85, 235438 (2012) Pourbaix hull, carbonate pKa, missing-ion & SnO2 guards"),
        CheckRecord("ttt_kinetics_cnt_avrami_and_cahn_scheil_integral", ttt_err, 1.0e-4, "analytic", 1.0,
                    subject=("ttt_kinetics",),
                    reference="Avrami, J. Chem. Phys. 7, 1103 (1939) JMAK law & Cahn, Acta Metall. 4, 572 (1956) independent Simpson CCT integral"),
        CheckRecord("distribution_average_vs_closed_form_gaussian_sphere", davg_err, 1.0e-5 * abs(exact_avg), "analytic", abs(exact_avg),
                    subject=("distribution_average",), reference="closed-form Gaussian x uniform x sphere integral"),
        CheckRecord("cef_superposition_octahedral_cubic_ratios", csup_err, 1.0e-10 * 21.0, "analytic", 21.0,
                    subject=("cef_superposition",), reference="Hutchings octahedral ratios B44/B40 = 5, B64/B60 = -21, B2m = 0"),
        CheckRecord("fitting_nmr_3axis_rotation_tensor_inversion", fit_err, 1.0e-3, "independent_implementation", 1.0,
                    subject=("fitting",), against=("resonance",), reference="synthetic 3-axis NMRProbe rotation patterns"),
        CheckRecord("birch_downs_1993_standard_air_refractive_index", edlen_err, 5.0e-9, "literature", edlen_lit,
                    subject=("fitting",), reference="Birch & Downs, Metrologia 30, 155 (1993): dry air (n - 1) at 632.991 nm"),
        CheckRecord("multiplet_lattice_vs_dense_kronecker_ed", worst(lme_u_err / worst(1.0e-6, abs(u_ed_m)), lme_chi_err / lme_chi_scale),
                    1.0e-10, "independent_implementation", 1.0, subject=("multiplet_lattice",), against=("inline_dense_ed",),
                    reference="16x16 dense Kronecker CEF dimer ED + Kubo Lehmann sum", exact_reference="ED"),
    )
    disc = worst(dfpt_err / eps0_lst, elast_err, ps_err, ce_analytic_err, ce_z["rel_l2_err"], mg_err, vg_err, ss_err, pga_err, cc_err, xrd_err, pbx_err, ttt_err, davg_err / abs(exact_avg), csup_err / 21.0, fit_err, edlen_err / edlen_lit, lme_chi_err / lme_chi_scale)
    tol = 2.0e-2
    return CrossCheckItem(
        suite="dfpt_tensors_elasticity_and_distributions",
        title="DFPT, Tensors, Elasticity, Phase Stability, Cluster Expansion, Melt/Vapor Growth, Synthesis & Multiplet ED",
        methods_compared=(
            "DFPT_LST",
            "Nye_PointGroup_Tensors",
            "Voigt_Elasticity",
            "BirchMurnaghan_ConvexHull",
            "ClusterExpansion_ExactEnum",
            "CALPHAD_Melt_Growth",
            "Vapor_PVT_CVT_CVD_BCF",
            "Synthesis_Anneal_Container_XRD_Pourbaix_TTT",
            "Gaussian_Sphere_Quadrature",
            "Superposition_CEF",
            "NMR_Inversion_BirchDowns1993",
            "Multiplet_Kronecker_ED",
        ),
        metric_name="max relative discrepancy across DFPT, elasticity, phase/CE/melt/vapor/synthesis suites, quadrature, CEF, NMR fit & multiplet ED",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(pt_ok and all(c.passed for c in checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        details={
            "dfpt_lst_err": dfpt_err,
            "elasticity_rel_err": elast_err,
            "distribution_avg_err": davg_err,
            "cef_superposition_err": csup_err,
            "nmr_fit_rel_err": fit_err,
            "edlen_1966_err": edlen_err,
            "multiplet_lme_u_err_meV": lme_u_err,
            "multiplet_lme_chi_rel_err": lme_chi_err / lme_chi_scale,
            "vapor_growth_err": vg_err,
            "solid_state_synthesis_err": ss_err,
            "post_growth_annealing_err": pga_err,
            "container_compatibility_err": cc_err,
            "powder_xrd_err": xrd_err,
            "pourbaix_leaching_err": pbx_err,
            "ttt_kinetics_err": ttt_err,
        },
    )


def _suite_boson_jkgamma_resonance_and_frames(seed: int) -> CrossCheckItem:
    """
    28th canonical cross-verification suite covering all remaining ground-state, dynamics, and
    exact-group-sampling modules:
      `boson`, `jkgamma`, `statevector`, `lattice_graph_components`, `resonance`,
      `frames`, `frame_benchmark`, `versor`.
    """
    from . import boson as b_mod
    from . import frame_benchmark as fb_mod
    from . import frames as fr_mod
    from . import ftlm as ftlm_mod
    from . import impurity as imp_mod
    from . import jkgamma as jkg_mod
    from . import lattice_graph as lg
    from . import lattice_graph_components as lgc
    from . import resonance as res_mod
    from . import statevector as sv_mod
    from . import versor as ver_mod
    from .lab import build_pauli_hamiltonian

    t0 = time.perf_counter()

    # 1. 1D Bose-Hubbard: hard-core Tonks-Girardeau JW free fermions (ED & DMRG) + interacting XXZ ring ED & Bethe K_LL
    tg_bh = b_mod.BoseHubbardChain(n_sites=8, bc="open", n_max=1, n_bosons=4, t=1.0, U=0.0, V=0.0)
    ed_tg = tg_bh.exact_sector_ed(compute_gap=False)
    dmrg_tg = b_mod.run_bose_hubbard_mps(tg_bh, chi_max=32, n_sweeps=10, n_trials=2, compute_variance=False, seed=seed)
    e_jw_tg = -2.0 * sum(math.cos(math.pi * m / 9.0) for m in range(1, 5))
    bh_jw_err = worst(abs(float(ed_tg["energy"]) - e_jw_tg), abs(float(dmrg_tg["energy"]) - e_jw_tg))

    v_bh = 1.1
    bh_xxz = b_mod.BoseHubbardChain(n_sites=8, bc="periodic", n_max=1, n_bosons=4, t=1.0, U=0.0, V=v_bh)
    ed_bh_xxz = bh_xxz.exact_sector_ed(compute_gap=False)
    # Exact hard-core boson <-> spin-1/2 XXZ mapping: H_BH = sum (-2t)(S^x S^x + S^y S^y) + V S^z S^z + V(N - L/4)
    # On a bipartite ring with even L, sublattice rotation S^{x,y}_i -> (-1)^i S^{x,y}_i maps -2t to +2t (SpinHalfXXZChain J=2t, delta=V/(2t)).
    xxz_ref = imp_mod.SpinHalfXXZChain(n_sites=8, bc="periodic", J=2.0, delta=v_bh / 2.0)
    e_xxz_ref = float(xxz_ref.exact_sector_ed(compute_gap=False)["energy"]) + v_bh * (4.0 - 8.0 / 4.0)
    k_ll_bethe = math.pi / (2.0 * (math.pi - math.acos(v_bh / 2.0)))
    bh_xxz_err = worst(abs(float(ed_bh_xxz["energy"]) - e_xxz_ref), abs(float(ed_bh_xxz["luttinger_K_analytic"]) - k_ll_bethe))

    # 2. JKGammaJ3Honeycomb: 4-sublattice Klein duality (J, K) <-> (-J, K + 2J) & full-ED parity via FTLM exact_full
    m_st = jkg_mod.JKGammaJ3Honeycomb(2, 2, J=0.5, K=-1.0, bc_x="periodic", bc_y="periodic")
    m_fm = jkg_mod.JKGammaJ3Honeycomb(2, 2, J=-0.5, K=0.0, bc_x="periodic", bc_y="periodic")
    ed_st = m_st.exact_lanczos_ed()
    ed_fm = m_fm.exact_lanczos_ed()
    klein_err = abs(float(ed_st["energy"]) - float(ed_fm["energy"]))
    # Independent full-diagonalization ED via FTLM exact_full at T -> 0 on the identical 2x2 periodic J-K-Gamma honeycomb
    m_jkg = jkg_mod.JKGammaJ3Honeycomb(2, 2, J=0.35, K=-1.0, Gamma=0.20, bc_x="periodic", bc_y="periodic")
    ed_jkg = m_jkg.exact_lanczos_ed()
    camps_jkg = jkg_mod.run_jkgamma_camps(m_jkg, chi_max=32, n_sweeps=8, n_trials=2, compute_variance=False, seed=seed)
    sp_jkg = SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, bc_x="periodic", bc_y="periodic", J=0.35, K=-1.0, Gamma=0.20)
    e_jkg_ref = float(
        ftlm_mod.run_ftlm_thermodynamics(sp_jkg, [1.0e-3], method="exact_full", compute_susceptibility=False).internal_energy_per_site_meV[0]
    ) * 8.0
    jkg_graph_err = worst(abs(float(ed_jkg["energy"]) - e_jkg_ref), abs(float(camps_jkg["energy"]) - e_jkg_ref))

    # 3. ExchangeSpinSimulator (`statevector`): Floquet matrix vs gate-by-gate evolution & palindromic Theta U_F Theta^-1 = U_F^-1
    sim_sv = sv_mod.ExchangeSpinSimulator(num_data=2, num_ancillas=2, depth=3, interaction="heisenberg", palindromic=True)
    rng_sv = np.random.default_rng(int(seed) + 19)
    circ_sv = sim_sv.sample_circuit(rng_sv)
    u_fl = sim_sv.floquet_operator(circ_sv)
    psi_sv = rng_sv.standard_normal(16) + 1.0j * rng_sv.standard_normal(16)
    psi_sv /= np.linalg.norm(psi_sv)
    sv_mat_err = float(np.linalg.norm(sim_sv.evolve_state(psi_sv, circ_sv) - u_fl @ psi_sv))
    sv_tr_err = float(sim_sv.floquet_time_reversal_error(circ_sv))

    # 4. lattice_graph_components: disconnected 2-component interacting FermionGraphModel vs full sector ED
    fg_disc = lg.FermionGraphModel(
        5,
        [(0, 1, 1.0), (2, 3, 0.7), (3, 4, 0.7)],
        U=[4.0, 4.0, 2.0, 2.0, 2.0],
        onsite_potentials=[-0.8, -0.8, 0.3, 0.1, 0.3],
        n_up=3,
        n_down=2,
    )
    ed_fg_disc = fg_disc.exact_sector_ed(compute_gap=False)
    sp_fg_disc = lgc.solve_charge_components(fg_disc, window=None)
    lgc_err = worst(
        abs(float(sp_fg_disc["energy"]) - float(ed_fg_disc["energy"])),
        float(worst(np.abs(np.asarray(sp_fg_disc["orbital_occupancies"]) - np.asarray(ed_fg_disc["orbital_occupancies"])))),
    )

    # 5. Resonance: 139La (I=7/2) zero-field pure NQR exact harmonic ladder & 27Al Abragam 2nd-order central shift
    pr_la = res_mod.NMRProbe("139La", nu_Q_MHz=6.0, eta=0.0)
    f_nqr = np.sort(np.unique(np.round([float(t["freq_MHz"]) for t in pr_la.transitions(b_ext_T=(0.0, 0.0, 0.0)) if float(t["freq_MHz"]) > 0.1], 8)))
    nqr_err = float(worst(np.abs(f_nqr - np.array([6.0, 12.0, 18.0]))))
    pr_al = res_mod.NMRProbe("27Al", nu_Q_MHz=2.4, eta=0.0)
    b0_al = 16.0
    nu_l_al = float(pr_al.system.gamma_MHz_per_T) * b0_al
    trs_al = pr_al.transitions(b_ext_T=(b0_al, 0.0, 0.0))
    freqs_al = np.array([float(t["freq_MHz"]) for t in trs_al], dtype=np.float64)
    f_cent_al = float(freqs_al[int(np.argmin(np.abs(freqs_al - nu_l_al)))])
    shift_al_meas = f_cent_al - nu_l_al
    shift_al_abr = (2.4 ** 2 / (16.0 * nu_l_al)) * (2.5 * 3.5 - 0.75)
    abr_err = abs(shift_al_meas - shift_al_abr)

    # 6. Unitary frames (`frames`) & `frame_benchmark`: CompositeFrame spectrum invariance & framed MPS vs ED
    sp_fr = SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, boundary="torus", Kx=1.0, Ky=1.1, Kz=0.9, h111=0.12)
    h_fr, _, m_fr = build_pauli_hamiltonian(sp_fr)
    c_fl = fr_mod.CliffordFrame.from_kitaev_flux_disentangler(sp_fr)
    c_loc = fr_mod.CliffordFrame(sp_fr.P, [("H", 0, -1), ("CZ", 0, 3), ("S", 2, -1)], name="local_cliff")
    comp_fr = fr_mod.CompositeFrame([c_fl, c_loc])
    cert_fr = comp_fr.verify_spectrum_invariance(h_fr, extra_observables=[m_fr.plaquette_pauli_table()], tol=1.0e-11)
    fr_err = worst(
        float(cert_fr.max_eigenvalue_diff),
        float(cert_fr.inverse_roundtrip_frobenius_err),
        float(cert_fr.max_observable_trace_diff),
    )

    sp_fb = SpinModelSpec(family="kondo_lattice_1d", n_sites=4, boundary="open", t=0.4, J_K=3.0, J_H=0.1)
    rep_fb = fb_mod.benchmark_frames(
        sp_fb,
        candidates=[fb_mod.FrameCandidateSpec("identity_mps", "mps")],
        chi_max=16,
        n_sweeps=6,
        n_trials=1,
        include_ed_reference=True,
        include_equal_time_mps=False,
        use_cpp=False,
        seed=seed,
    )
    fb_cand = rep_fb["candidates"][0]
    fb_err = float(fb_cand["ed_abs_energy_error_per_unit"])
    fb_scale = abs(float(rep_fb["ed_reference"]["energy_per_unit"]))

    # 7. VersorGroupM13 exact cardinality, SL(2)/SU(2) multiplication homomorphism, & FiniteUnitaryMeshM13 inverse
    ord_ok = bool(ver_mod.VERSOR_ORDER == 8191 * (8191 ** 2 - 1) and ver_mod.VERSOR_ORDER == 2 * (2 ** 13) + 8189 * (2 ** 26))
    rng_v = np.random.default_rng(int(seed) + 8191)
    idx_a = np.array([0, 1, 8191, 8192, 16384, int(rng_v.integers(0, ver_mod.VERSOR_ORDER))], dtype=np.int64)
    idx_b = np.array([1, 8192, 16384, 3, int(rng_v.integers(0, ver_mod.VERSOR_ORDER)), 0], dtype=np.int64)
    hom_err = 0.0
    for ia, ib in zip(idx_a, idx_b):
        prod_idx = int(ver_mod.VersorGroupM13.multiply_indices(int(ia), int(ib)))
        m_prod = ver_mod.VersorGroupM13.index_to_sl2(prod_idx)
        m_ref = (ver_mod.VersorGroupM13.index_to_sl2(int(ia)) @ ver_mod.VersorGroupM13.index_to_sl2(int(ib))) % ver_mod.P_MERSENNE
        hom_err = worst(hom_err, float(worst(np.abs(m_prod - m_ref))))
        inv_i = int(ver_mod.VersorGroupM13.inverse_index(int(ia)))
        if int(ver_mod.VersorGroupM13.multiply_indices(int(ia), inv_i)) != 0:
            hom_err = worst(hom_err, 1.0)
    mesh_v = ver_mod.FiniteUnitaryMeshM13(num_modes=4, dim_n=16, depth=3, compact_row0=False)
    ph_v = [rng_v.integers(0, ver_mod.CIRCLE_ORDER, size=mesh_v.N - 1, dtype=np.int64) for _ in range(mesh_v.P)]
    lay_v = mesh_v.sample_mesh(rng_v)
    vre, vim = mesh_v.forward_mesh(ph_v, lay_v)
    rec_v = mesh_v.inverse_mesh(vre, vim, lay_v)
    mesh_err = float(worst([float(worst(np.abs(x - y))) for x, y in zip(ph_v, rec_v)]))
    ver_err = worst(0.0 if ord_ok else 1.0, hom_err, mesh_err)

    checks = (
        CheckRecord("boson_tonks_girardeau_ed_dmrg_vs_jw", bh_jw_err, 1.0e-5 * abs(e_jw_tg), "analytic", abs(e_jw_tg),
                    subject=("boson",), reference="exact Jordan-Wigner free-fermion sum -2t sum cos(pi m/(L+1))"),
        CheckRecord("boson_hardcore_xxz_vs_spin_ed_and_bethe", bh_xxz_err, 1.0e-10 * abs(e_xxz_ref), "independent_implementation",
                    abs(e_xxz_ref), subject=("boson",), against=("impurity",),
                    reference="SpinHalfXXZChain exact sector ED & Bethe-ansatz K_LL", exact_reference="ED"),
        CheckRecord("jkgamma_4sublattice_klein_duality", klein_err, 1.0e-11 * abs(float(ed_fm["energy"])), "analytic",
                    abs(float(ed_fm["energy"])), subject=("jkgamma",), reference="4-sublattice Klein duality (J, K) <-> (-J, K + 2J)"),
        CheckRecord("jkgamma_camps_and_ed_vs_ftlm_full_ed", jkg_graph_err, 1.0e-4 * abs(e_jkg_ref), "independent_implementation",
                    abs(e_jkg_ref), subject=("jkgamma",), against=("ftlm",),
                    reference="FTLM exact_full T->0 diagonalization", exact_reference="ED"),
        CheckRecord("statevector_floquet_vs_gate_evolution", sv_mat_err, 1.0e-12, "independent_implementation", 1.0,
                    subject=("statevector",), against=("inline_dense_ed",), reference="dense Floquet operator matrix U_F |psi>",
                    exact_reference="ED"),
        CheckRecord("statevector_palindromic_time_reversal", sv_tr_err, 1.0e-12, "analytic", 1.0,
                    subject=("statevector",), reference="palindromic circuit transpose symmetry U_F^T = U_F"),
        CheckRecord("lattice_graph_components_vs_full_sector_ed", lgc_err, 1.0e-9 * abs(float(ed_fg_disc["energy"])),
                    "independent_implementation", abs(float(ed_fg_disc["energy"])), subject=("lattice_graph_components",),
                    against=("lattice_graph",), reference="full 5-orbital FermionGraphModel sector ED", exact_reference="ED"),
        CheckRecord("resonance_la139_pure_nqr_and_al27_abragam", worst(nqr_err / 18.0, abr_err / abs(shift_al_abr)), 5.0e-4,
                    "analytic", 1.0, subject=("resonance",),
                    reference="139La pure NQR m*nu_Q ladder & 27Al Abragam 2nd-order central shift"),
        CheckRecord("frames_composite_spectrum_invariance", fr_err, 1.0e-11, "analytic", 1.0,
                    subject=("frames",), reference="exact unitary spectrum invariance of CompositeFrame(Clifford)"),
        CheckRecord("frame_benchmark_mps_vs_ed_reference", fb_err, 1.0e-4 * fb_scale, "independent_implementation", fb_scale,
                    subject=("frame_benchmark",), against=("lab",), reference="exact Kondo-lattice ED reference", exact_reference="ED"),
        CheckRecord("versor_m13_homomorphism_and_mesh_inverse", ver_err, 1.0e-11, "analytic", 1.0,
                    subject=("versor",), reference="SL(2, F_8191) group order 8191(8191^2-1), homomorphism & mesh inverse"),
    )
    disc = worst(bh_jw_err / abs(e_jw_tg), jkg_graph_err / abs(e_jkg_ref), sv_mat_err, sv_tr_err, lgc_err / abs(float(ed_fg_disc["energy"])), abr_err / abs(shift_al_abr), fr_err, fb_err / fb_scale, ver_err)
    tol = 5.0e-4
    return CrossCheckItem(
        suite="boson_jkgamma_resonance_and_frames",
        title="1D Bose-Hubbard JW/XXZ, J-K-Gamma Klein Duality, Statevector Floquet, Charge Components, NQR/Abragam, Frames & Versor M13",
        methods_compared=("BoseHubbard_JW_XXZ", "JKGamma_Klein_GraphED", "Statevector_Floquet", "ChargeComponents_ED", "NQR_Abragam", "UnitaryFrames_VersorM13"),
        metric_name="max relative discrepancy across Boson, JKGamma, Statevector, Components, NQR, Frames & Versor",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(cert_fr.passed and ord_ok and all(c.passed for c in checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        details={
            "boson_jw_err": bh_jw_err,
            "boson_xxz_err": bh_xxz_err,
            "jkgamma_klein_err": klein_err,
            "jkgamma_graph_err": jkg_graph_err,
            "statevector_mat_err": sv_mat_err,
            "statevector_tr_err": sv_tr_err,
            "charge_components_err": lgc_err,
            "nqr_err_MHz": nqr_err,
            "abragam_rel_err": abr_err / abs(shift_al_abr),
            "frames_spec_err": fr_err,
            "frame_benchmark_err": fb_err,
            "versor_err": ver_err,
        },
    )


def _suite_cpp_python_parity_and_thread_invariance(seed: int) -> CrossCheckItem:
    """
    29th canonical cross-verification suite auditing C++20 vs pure-Python kernel parity and strict
    1-vs-4 thread `0-ULP` determinism across Filon quadrature, 3-site bilayer t-J, Directed-Loop SSE QMC,
    zero-T Chebyshev-MPS dynamics, and CCE-2 spin-bath decoherence (with non-tautological pure-Python fallback).
    """
    import os

    from . import abinitio as ab_mod
    from . import cce as cce_mod
    from . import fluctuation_dynamic as fd_mod
    from . import fluctuation_pairing as fp_mod
    from . import mps_dynamics as md_mod
    from . import tj_model as tj_mod
    from .sse_qmc import run_sse_thermodynamics

    t0 = time.perf_counter()
    try:
        import equipoise_cpp as _ecpp

        has_cpp = True
    except ImportError:
        _ecpp = None
        has_cpp = False

    prev_thr = os.environ.get("EQUIPOISE_NUM_THREADS")
    try:
        # 1) Filon quadrature: pure-Python vs direct band sum vs C++20 1-vs-4 thread 0-ULP
        ns_f = fp_mod.normal_state(fp_mod.layered_stack_wannier(n_layers=1, t=1.0, t_perp=0.0), nk=10, kT=0.08, density=0.82)
        x_py = fd_mod.matsubara_bare_susceptibility(ns_f, n_matsubara=16, method="filon", use_cpp=False).x0
        x_dir = fd_mod.matsubara_bare_susceptibility(ns_f, n_matsubara=16, method="direct").x0
        if has_cpp and _ecpp is not None:
            os.environ["EQUIPOISE_NUM_THREADS"] = "1"
            _ecpp.set_max_threads(1)
            x_c1 = fd_mod.matsubara_bare_susceptibility(ns_f, n_matsubara=16, method="filon", use_cpp=True).x0
            os.environ["EQUIPOISE_NUM_THREADS"] = "4"
            _ecpp.set_max_threads(4)
            x_c4 = fd_mod.matsubara_bare_susceptibility(ns_f, n_matsubara=16, method="filon", use_cpp=True).x0
            filon_thr_ulp = float(np.max(np.abs(x_c1 - x_c4)))
            filon_cpp_py = float(np.max(np.abs(x_c4 - x_py)))
        else:
            filon_thr_ulp = 0.0
            filon_cpp_py = 0.0
        filon_py_dir = float(np.max(np.abs(x_py - x_dir)))
        filon_parity_err = worst(filon_thr_ulp, filon_cpp_py, filon_py_dir)
        x_scale = float(np.max(np.abs(x_dir)))

        # 2) Doped 2x2x2 bilayer t-J (+3-site): pure-Python ED vs FSA-DMRG vs C++20 1-vs-4 thread 0-ULP
        bl8 = tj_mod.TJLatticeModel(
            lx=2, ly=2, n_layers=2, t=1.0, t_perp=0.8, J=0.4, J_perp=0.6, include_three_site=True, U_parent=10.0, n_up=3, n_down=3
        )
        ed_py = bl8.exact_sector_ed(compute_gap=False, compute_spin_gap=True, compute_pairing=True, use_cpp=False)
        dm_ref = bl8.run_dmrg(chi_max=64, n_sweeps=6, n_trials=1, compute_variance=False, compute_pairing=False, seed=seed, use_cpp=has_cpp)
        if has_cpp and _ecpp is not None:
            os.environ["EQUIPOISE_NUM_THREADS"] = "1"
            _ecpp.set_max_threads(1)
            ed_c1 = bl8.exact_sector_ed(compute_gap=False, compute_spin_gap=False, compute_pairing=False, use_cpp=True)
            os.environ["EQUIPOISE_NUM_THREADS"] = "4"
            _ecpp.set_max_threads(4)
            ed_c4 = bl8.exact_sector_ed(compute_gap=False, compute_spin_gap=True, compute_pairing=True, use_cpp=True)
            tj_thr_ulp = abs(float(ed_c1["energy"]) - float(ed_c4["energy"]))
            tj_cpp_py = worst(
                abs(float(ed_c4["energy"]) - float(ed_py["energy"])),
                abs(float(ed_c4["spin_gap"]) - float(ed_py["spin_gap"])),
                abs(float(ed_c4["pair_interband_BA_conn"]) - float(ed_py["pair_interband_BA_conn"])),
            )
        else:
            tj_thr_ulp = 0.0
            tj_cpp_py = 0.0
        tj_tot_err = worst(tj_thr_ulp, tj_cpp_py, abs(float(dm_ref["energy"]) - float(ed_py["energy"])))
        e_tj_scale = abs(float(ed_py["energy"]))

        # 3) Directed-Loop SSE QMC: C++20 1-vs-4 thread 0-ULP determinism & pure-Python SSE vs exact_full
        sp_s6 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.2)
        temps_s6 = [5.0, 16.0]
        ex_s6 = run_ftlm_thermodynamics(sp_s6, temps_s6, method="exact_full")
        mc_py6 = run_sse_thermodynamics(sp_s6, temps_s6, n_therm=600, n_sweeps=8000, n_bins=10, seed=int(seed) + 77, use_cpp=False)
        if has_cpp and _ecpp is not None:
            os.environ["EQUIPOISE_NUM_THREADS"] = "1"
            _ecpp.set_max_threads(1)
            mc_c1 = run_sse_thermodynamics(
                sp_s6, temps_s6, n_therm=400, n_sweeps=1600, n_bins=8, q_vectors=[[0.0], [math.pi]], n_matsubara=4, seed=int(seed) + 77, use_cpp=True
            )
            os.environ["EQUIPOISE_NUM_THREADS"] = "4"
            _ecpp.set_max_threads(4)
            mc_c4 = run_sse_thermodynamics(
                sp_s6, temps_s6, n_therm=400, n_sweeps=1600, n_bins=8, q_vectors=[[0.0], [math.pi]], n_matsubara=4, seed=int(seed) + 77, use_cpp=True
            )
            sse_thr_ulp = worst(
                float(np.max(np.abs(mc_c1.internal_energy_per_site_meV - mc_c4.internal_energy_per_site_meV))),
                float(np.max(np.abs(np.asarray(mc_c1.chi_zz_matsubara) - np.asarray(mc_c4.chi_zz_matsubara)))),
            )
        else:
            sse_thr_ulp = 0.0
        z_py6 = worst(
            np.abs(mc_py6.internal_energy_per_site_meV - ex_s6.internal_energy_per_site_meV)
            / np.maximum(np.asarray(mc_py6.internal_energy_err_meV, dtype=np.float64), 1.0e-300)
        )
        sse_u_scale = float(np.max(np.abs(ex_s6.internal_energy_per_site_meV)))
        sse_u_err = float(np.max(np.asarray(mc_py6.internal_energy_err_meV, dtype=np.float64)))

        # 4) Zero-T Chebyshev-MPS dynamics & CCE-2: C++20 vs pure-Python parity
        sp5 = SpinModelSpec(family="heisenberg_xyz_chain", n_sites=5, bc_x="open", J=1.0, Jz=1.3, hz=0.15)
        q5 = [[0.5 * math.pi], [math.pi]]
        w5 = np.linspace(-0.5, 4.5, 101, dtype=np.float64)
        ch_py = md_mod.run_zero_t_mps_dynamical_structure_factor(
            sp5, q_vectors=q5, omegas_meV=w5, method="chebyshev_mps", chi_gs=16, chi_dyn=16, n_cheb=48, gs_trials=1, seed=seed, use_cpp=False
        )
        ch_ref = md_mod.run_zero_t_mps_dynamical_structure_factor(
            sp5,
            q_vectors=q5,
            omegas_meV=w5,
            method="chebyshev_mps" if has_cpp else "exact_lanczos_ed",
            chi_gs=16,
            chi_dyn=16,
            n_cheb=48,
            gs_trials=1,
            seed=seed,
            use_cpp=True,
        )
        mps_err = float(np.max(np.abs(np.asarray(ch_ref.static_sq_total) - np.asarray(ch_py.static_sq_total))))

        lat_p = np.diag([40.0, 40.0, 40.0])
        pts_p = [(0.0, 0.0, 2.0), (0.0, 0.0, 3.35)]
        sites_p = [ab_mod.CrystalSite(i, f"C{i}", "C", tuple(np.array(p) / 40.0), p) for i, p in enumerate(pts_p)]
        sp_cce_p = cce_mod.CCESpec(
            structure_or_cif=ab_mod.CrystalStructure(lat_p, sites_p),
            center_cart_A=(0.0, 0.0, 0.0),
            bath_radius_A=8.0,
            pair_cutoff_A=8.0,
            order=2,
            qubit_ms=(0.0, -1.0),
            g_electron=2.0028,
            quantization_axis=(0.0, 0.0, 1.0),
            b_ext_T=(0.0, 0.0, 0.50),
            abundance_overrides={"13C": 1.0, "C": 1.0},
        )
        t_cce_p = np.linspace(0.0, 3.0, 7)
        cce_py = np.asarray(cce_mod.evaluate_cce_realization(sp_cce_p, t_cce_p, realization_seed=1, use_cpp=False)["coherence_cce2"])
        if has_cpp:
            cce_cpp = np.asarray(cce_mod.evaluate_cce_realization(sp_cce_p, t_cce_p, realization_seed=1, use_cpp=True)["coherence_cce2"])
            cce_p_err = float(np.max(np.abs(cce_cpp - cce_py)))
        else:
            cce_p_err = 0.0
    finally:
        if prev_thr is None:
            os.environ.pop("EQUIPOISE_NUM_THREADS", None)
        else:
            os.environ["EQUIPOISE_NUM_THREADS"] = prev_thr
        if has_cpp and _ecpp is not None:
            _ecpp.set_max_threads(0)

    checks = (
        CheckRecord("filon_cpp_vs_python_and_thread_0ulp", filon_parity_err, 1.0e-9 * x_scale, "independent_implementation",
                    x_scale, subject=("fluctuation_dynamic", "fluctuation_filon"), against=("fluctuation_dynamic",),
                    reference="pure-Python Filon, direct band sum, and C++20 1-vs-4 thread 0-ULP", exact_reference="free_fermion"),
        CheckRecord("tj_bilayer_3site_cpp_vs_python_and_thread_0ulp", tj_tot_err, 1.0e-7 * e_tj_scale, "independent_implementation",
                    e_tj_scale, subject=("tj_model",), against=("tj_model",),
                    reference="pure-Python combinadic ED, FSA-DMRG, and C++20 1-vs-4 thread 0-ULP", exact_reference="ED"),
        CheckRecord("sse_qmc_thread_0ulp_and_python_vs_ed", float(z_py6) if sse_thr_ulp == 0.0 else math.inf, Z_TOL_JACKKNIFE10,
                    "independent_implementation", sse_u_scale, error_bar=sse_u_err, subject=("sse_qmc",), against=("ftlm",),
                    reference="C++20 1-vs-4 thread 0-ULP determinism & pure-Python SSE vs exact_full", exact_reference="ED"),
        CheckRecord("mps_dynamics_and_cce_cpp_vs_python_parity", worst(mps_err, cce_p_err), 1.0e-4, "independent_implementation",
                    1.0, subject=("mps_dynamics", "cce"), against=("mps_dynamics",),
                    reference="C++20 vs pure-Python Chebyshev-MPS static S(q) & CCE-2 Hahn echo",
                    exact_reference="ED" if not has_cpp else ""),
    )
    disc = worst(filon_parity_err / x_scale, tj_tot_err / e_tj_scale, mps_err, cce_p_err)
    tol = 1.0e-4
    return CrossCheckItem(
        suite="cpp_python_parity_and_thread_invariance",
        title="C++20 vs Pure-Python Kernel Parity & 1-vs-4 Thread 0-ULP Determinism (Filon, t-J, SSE QMC, MPS Dynamics, CCE)",
        methods_compared=("Cpp20_1Thread", "Cpp20_4Threads", "PurePython_Kernel", "Exact_ED_Reference"),
        metric_name="max deterministic parity error (Filon, t-J, MPS, CCE); SSE 0-ULP & pure-Python z-score",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(sse_thr_ulp == 0.0 and all(c.passed for c in checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        details={
            "has_cpp": has_cpp,
            "filon_thr_ulp": filon_thr_ulp,
            "filon_cpp_py": filon_cpp_py,
            "filon_py_dir": filon_py_dir,
            "tj_thr_ulp": tj_thr_ulp,
            "tj_cpp_py": tj_cpp_py,
            "sse_thr_ulp": sse_thr_ulp,
            "sse_py_vs_ed_z": float(z_py6),
            "mps_cpp_py_err": mps_err,
            "cce_cpp_py_err": cce_p_err,
        },
    )


def _suite_vdw_sco_magnetism_and_spin_orbit_pairing(seed: int) -> CrossCheckItem:
    """
    30th canonical cross-verification suite covering 2D van der Waals spin-crossover thermodynamics & MC,
    Mermin–Wagner-compliant Tyablikov/Callen–RPA magnetism & 4-state exchange mapping, and
    spin-orbit-coupled / quantum-geometric superconductivity + 2D-cRPA downfolding:
      `spin_crossover`, `vdw_magnetism`, `spin_orbit_pairing`.
    """
    from . import abinitio as ab_mod
    from . import fluctuation_pairing as fp_mod
    from . import lswt as lswt_mod
    from . import spin_crossover as sco_mod
    from . import spin_orbit_pairing as sop_mod
    from . import vdw_magnetism as vdw_mod
    from .units import KB_MEV_PER_K, MUB_MEV_PER_T

    t0 = time.perf_counter()

    # 1. Non-interacting SCO Boltzmann + Clausius-Clapeyron slope vs exact closed form & FD
    ls_spec = sco_mod.SpinStateSpec(
        label="d6_LS",
        spin_s=0.0,
        orbital_degeneracy=1,
        e0_meV=0.0,
        volume_A3=46.0,
        phonon_energies_meV=(35.0, 35.0, 35.0, 28.0, 28.0, 28.0),
    )
    hs_spec = sco_mod.SpinStateSpec(
        label="d6_HS",
        spin_s=2.0,
        orbital_degeneracy=3,
        e0_meV=110.0,
        volume_A3=52.0,
        phonon_energies_meV=(22.0, 22.0, 22.0, 17.0, 17.0, 17.0),
        g_factor=2.0,
    )
    m_sco = sco_mod.SpinCrossoverModel(low_spin=ls_spec, high_spin=hs_spec, cooperativity_gamma_meV=0.0)
    t_b, p_b, b_b = 260.0, 1.5, 12.0
    kt_b = KB_MEV_PER_K * t_b
    f_ls_an = p_b * 46.0 * sco_mod.GPA_A3_TO_MEV + kt_b * sum(
        math.log1p(-math.exp(-w / kt_b)) for w in ls_spec.phonon_energies_meV
    )
    z_sp = sum(math.exp(2.0 * MUB_MEV_PER_T * b_b * ms / kt_b) for ms in (-2.0, -1.0, 0.0, 1.0, 2.0))
    f_hs_an = (
        110.0
        + p_b * 52.0 * sco_mod.GPA_A3_TO_MEV
        - kt_b * math.log(3.0 * z_sp)
        + kt_b * sum(math.log1p(-math.exp(-w / kt_b)) for w in hs_spec.phonon_energies_meV)
    )
    gam_an = 1.0 / (1.0 + math.exp((f_hs_an - f_ls_an) / kt_b))
    mf_b = sco_mod.solve_sco_mean_field(m_sco, t_b, p_b, b_b)
    c0_sco = sco_mod.compute_sco_coexistence_and_hysteresis(m_sco, pressure_GPa=0.5)
    dp_fd = 1.0e-4
    cp_sco = sco_mod.compute_sco_coexistence_and_hysteresis(m_sco, pressure_GPa=0.5 + dp_fd)
    cm_sco = sco_mod.compute_sco_coexistence_and_hysteresis(m_sco, pressure_GPa=0.5 - dp_fd)
    assert c0_sco.clapeyron_dT_dP_K_per_GPa is not None and cp_sco.t_half_K is not None and cm_sco.t_half_K is not None
    fd_clap = (cp_sco.t_half_K - cm_sco.t_half_K) / (2.0 * dp_fd)
    sco_boltz_err = worst(
        abs(mf_b.gamma_equilibrium - gam_an),
        abs(c0_sco.clapeyron_dT_dP_K_per_GPa - fd_clap) / abs(fd_clap),
    )

    # 2. Cooperative Slichter-Drickamer spinodal hysteresis width vs exact analytical formula
    t_sd = 200.0
    kt_sd = KB_MEV_PER_K * t_sd
    gam_sd = 3.0 * kt_sd
    m_sd = sco_mod.SpinCrossoverModel(low_spin=ls_spec, high_spin=hs_spec, cooperativity_gamma_meV=gam_sd)
    c_sd = sco_mod.compute_sco_coexistence_and_hysteresis(m_sd, temperature_K=t_sd)
    s_sp = math.sqrt(1.0 - 2.0 * kt_sd / gam_sd)
    df_sp_an = gam_sd * s_sp - kt_sd * math.log((1.0 + s_sp) / (1.0 - s_sp))
    dp_hyst_exact = 2.0 * df_sp_an / (m_sd.delta_volume_A3 * sco_mod.GPA_A3_TO_MEV)
    sco_sd_err = abs(c_sd.hysteresis_width - dp_hyst_exact)

    # 3. 2D 3x3 cooperative SCO + magnetic exchange MC vs exact multiplet enumeration
    lat_spec = sco_mod.LatticeSCOSpec(model=m_sco, lattice="square", l1=3, l2=3, j_elastic_meV=1.8, j_magnetic_meV=-1.4)
    temps_mc = [180.0, 220.0, 260.0]
    mc_sco = sco_mod.run_2d_spin_crossover_mc(
        lat_spec, temps_mc, pressure_GPa=0.5, field_T=0.0, n_therm=1200, n_sweeps=6000, n_bins=12, seed=int(seed)
    )
    ex_gammas = np.array(
        [sco_mod.exact_enumerate_2d_sco_cluster(lat_spec, tv, pressure_GPa=0.5, field_T=0.0)["gamma_hs"] for tv in temps_mc],
        dtype=np.float64,
    )
    zb_sco = batch_zscore(mc_sco.gamma_hs_bins, ex_gammas)
    sco_mc_scale = float(np.linalg.norm(ex_gammas))
    sco_mc_eb = float(zb_sco["rel_l2_sem"]) * sco_mc_scale
    sco_mc_z = float(zb_sco["z"])
    # Independent inline 6^4 multiplet sum on 4 sites with simultaneous elastic coupling, exchange, and field
    m_flat = sco_mod.SpinCrossoverModel(
        low_spin=sco_mod.SpinStateSpec("LS", 0.0, 1, 0.0, 46.0), high_spin=sco_mod.SpinStateSpec("HS", 2.0, 1, 1.0, 46.0)
    )
    t_l, b_l, je_l, jm_l = 12.0, 8.0, 0.4, 0.5
    ex_l = sco_mod.exact_enumerate_2d_sco_cluster(
        sco_mod.LatticeSCOSpec(model=m_flat, l1=2, l2=2, j_elastic_meV=je_l, j_magnetic_meV=jm_l), t_l, field_T=b_l
    )
    lv_l = [(0.0, 0.0)] + [(1.0, ms) for ms in (-2.0, -1.0, 0.0, 1.0, 2.0)]
    z_l = g_l = a_l = 0.0
    for i_cfg in range(6**4):
        cfg = [lv_l[(i_cfg // 6**i_s) % 6] for i_s in range(4)]
        e_l = sum(hs_l * 1.0 - 2.0 * MUB_MEV_PER_T * b_l * ms for hs_l, ms in cfg)
        for i_l in range(4):
            (h1, m1), (h2, m2) = cfg[i_l], cfg[(i_l + 1) % 4]
            e_l += -je_l * (2.0 * h1 - 1.0) * (2.0 * h2 - 1.0) + jm_l * m1 * m2 / 4.0
        w_l = math.exp(-e_l / (KB_MEV_PER_K * t_l))
        z_l += w_l
        g_l += w_l * sum(h for h, _ in cfg) / 4.0
        a_l += w_l * abs(sum(ms for _, ms in cfg)) / 8.0
    sco_lat_err = worst(abs(ex_l["gamma_hs"] - g_l / z_l), abs(ex_l["abs_m_uniform"] - a_l / z_l))

    # 4. 2D Mermin-Wagner T_C = 0 for isotropic Heisenberg & exact S=3/2 XXZ Callen-Watson integral
    iso_hc = vdw_mod.VdWLayerSpec(lattice="honeycomb", spin_s=1.5, j1_iso_meV=-2.0, sia_D_meV=0.0)
    r_mw = vdw_mod.solve_tyablikov_callen_tc(vdw_mod.build_vdw_multilayer_lswt(iso_hc, n_layers=1), nk=20)
    mw_pen = 0.0 if (r_mw.mermin_wagner_disordered and r_mw.tc_K == 0.0) else 1.0e9
    j_fm, dj_sq, nk_sq = 2.0, 0.4, 32
    sq_aniso = vdw_mod.VdWLayerSpec(lattice="square", spin_s=1.5, j1_iso_meV=-j_fm, j1_xxz_delta_meV=-dj_sq)
    r_sq = vdw_mod.solve_tyablikov_callen_tc(vdw_mod.build_vdw_multilayer_lswt(sq_aniso, n_layers=1), nk=nk_sq)
    qx_s = 2.0 * math.pi * np.arange(nk_sq) / float(nk_sq)
    g1_s, g2_s = np.meshgrid(qx_s, qx_s, indexing="ij")
    w_sq_an = 1.5 * (4.0 * dj_sq + 2.0 * j_fm * (2.0 - np.cos(g1_s) - np.cos(g2_s)))
    tc_sq_ref = ((1.5 + 1.0) / (3.0 * float(np.mean(1.0 / w_sq_an)))) / KB_MEV_PER_K
    vdw_tc_err = abs(r_sq.tc_K - tc_sq_ref) + mw_pen

    # 5. Analytic square-FM Bloch dispersion + A-type AFM bilayer spin-flip critical field vs J_perp * S / (g mu_B)
    s_bi, j_perp_bi = 1.5, 0.25
    lay_bi = vdw_mod.VdWLayerSpec(lattice="square", spin_s=s_bi, j1_iso_meV=-2.0, sia_D_meV=-0.6, g_factor=2.0)
    int_bi = vdw_mod.VdWInterlayerSpec(j_perp_iso_meV=j_perp_bi)
    b_flip_exact = (j_perp_bi * s_bi) / (lay_bi.g_factor * MUB_MEV_PER_T)
    fields_bi = np.linspace(0.5 * b_flip_exact, 1.5 * b_flip_exact, 81)
    scan_bi = vdw_mod.scan_vdw_metamagnetic_field(lay_bi, n_layers=2, interlayer_spec=int_bi, fields_T=fields_bi, seed=int(seed))
    b_flip_err = abs(scan_bi["transition_fields_T"][0] - b_flip_exact) if len(scan_bi["transition_fields_T"]) == 1 else 1.0e9
    b_flip_rel = b_flip_err / b_flip_exact
    # Closed-form analytic dispersion: omega(q) = 2 |J| S (2 - cos qx - cos qy) + 2 |D_SIA| (S - 1/2)
    mod_vdw_1 = vdw_mod.build_vdw_multilayer_lswt(lay_bi, n_layers=1)
    q_chk = np.array([[0.0, 0.0, 0.0], [0.5, 0.7, 0.0], [math.pi, math.pi, 0.0]])
    w_vdw = np.asarray(mod_vdw_1.solve_spectrum(q_chk)["omegas_meV"], dtype=np.float64).reshape(-1)
    w_analytic = 4.0 * s_bi * (2.0 - np.cos(q_chk[:, 0]) - np.cos(q_chk[:, 1])) + 2.0 * 0.6 * (s_bi - 0.5)
    lswt_disp_rel = float(np.max(np.abs(w_vdw - w_analytic))) / float(np.max(w_analytic))
    # The transition is located to 1/64 of a field step
    b_flip_tol = float(fields_bi[1] - fields_bi[0]) / 64.0 / b_flip_exact

    # 6. Four-state full 3x3 anisotropic exchange + SIA recovery
    rng_4s = np.random.default_rng(int(seed) + 101)
    j_true_4s = np.array([[-1.8, 0.25, -0.15], [-0.25, -1.6, 0.30], [0.15, 0.30, -2.1]], dtype=np.float64)
    d_sia_4s = -0.35
    samps_4s = []
    for ic in range(20):
        vv = rng_4s.normal(size=(2, 3))
        vv = 1.5 * vv / np.linalg.norm(vv, axis=1, keepdims=True)
        ev = -125.0 + float(vv[0] @ j_true_4s @ vv[1]) + d_sia_4s * float(np.sum(vv[:, 2] ** 2))
        samps_4s.append(vdw_mod.SpinConfigEnergySample(spin_vectors=vv, energy=ev))
    fit_4s = vdw_mod.fit_four_state_anisotropic_exchange(samps_4s, mode="full_3x3_target_bond", target_bond=(0, 1))
    j_4s_scale = float(np.max(np.abs(j_true_4s)))
    vdw_4s_err = worst(float(np.max(np.abs(fit_4s["j_tensor_3x3_meV"] - j_true_4s))), abs(fit_4s["d_sia_meV"] - d_sia_4s))

    # 7. Spin-orbit pairing SU(2) zero-SOC parity vs fluctuation_pairing
    wtb_sq = fp_mod.layered_stack_wannier(t=100.0, t_prime=-25.0, n_layers=1)
    stb_su2 = sop_mod.SpinorTightBinding.from_spinless_wannier(wtb_sq)
    kern_sq = fp_mod.hubbard_kernel(wtb_sq.orbital_site_indices, U=220.0)
    ns_fp = fp_mod.normal_state(wtb_sq, nk=(8, 8), kT=20.0, mu=-30.0)
    x0_fp = fp_mod.bare_susceptibility(ns_fp, kern_sq.pairs, use_cpp=False)
    rpa_fp = fp_mod.rpa_susceptibility(x0_fp, kern_sq)
    rpa_sp = sop_mod.compute_spinful_pauli_rpa(stb_su2, kern_sq, nk=(8, 8), kT=20.0, mu=-30.0)
    assert rpa_sp.chi_pauli is not None and rpa_fp.chi_spin is not None and rpa_fp.chi_charge is not None
    chi_scale = float(np.max(np.abs(rpa_fp.chi_spin)))
    sop_su2_err = worst(
        float(np.max(np.abs(rpa_sp.chi_pauli[:, :, 0::4, 0::4] - rpa_fp.chi_charge))),
        float(np.max(np.abs(rpa_sp.chi_pauli[:, :, 1::4, 1::4] - rpa_fp.chi_spin))),
        abs(rpa_sp.alpha_spin - rpa_fp.alpha_spin),
        abs(rpa_sp.alpha_charge - rpa_fp.alpha_charge),
    )

    # 8. Spinful quantum-geometric superfluid stiffness vs phase-twist FD & Peotta-Torma flat-band metric
    stb_rash = sop_mod.SpinorTightBinding.from_spinless_wannier(wtb_sq, rashba_soc=30.0)
    bdg_rash = sop_mod.run_spinful_nambu_bdg(stb_rash, uniform_singlet_gap_meV=20.0, nk=(10, 10), kT=5.0, mu=-25.0)
    stiff_rash = sop_mod.compute_quantum_geometric_superfluid_weight(bdg_rash)

    def _omega_twist(qx_p: float) -> float:
        n1_t, n2_t = 10, 10
        ns_t = 2
        kf = np.stack(np.meshgrid(np.arange(n1_t) / float(n1_t), np.arange(n2_t) / float(n2_t), indexing="ij"), axis=-1)
        rxy = stb_rash.wtb.r_vectors[:, :2].astype(np.float64)
        hr_e = stb_rash.wtb.h_r_meV / stb_rash.wtb.ndegen.astype(np.float64)[:, None, None]
        eye2 = np.eye(ns_t, dtype=np.complex128)
        ap = 2.0 * math.pi * np.einsum("ijc,rc->ijr", kf, rxy) + (0.5 * qx_p * rxy[:, 0])[None, None, :]
        ah = -2.0 * math.pi * np.einsum("ijc,rc->ijr", kf, rxy) + (0.5 * qx_p * rxy[:, 0])[None, None, :]
        hp = np.einsum("ijr,rab->ijab", np.exp(1.0j * ap), hr_e) - (-25.0) * eye2[None, None, :, :]
        hh = np.einsum("ijr,rab->ijab", np.exp(1.0j * ah), hr_e) - (-25.0) * eye2[None, None, :, :]
        hp = 0.5 * (hp + np.conj(np.swapaxes(hp, -2, -1)))
        hh = 0.5 * (hh + np.conj(np.swapaxes(hh, -2, -1)))
        hb = np.zeros((n1_t, n2_t, 4, 4), dtype=np.complex128)
        hb[:, :, :2, :2] = hp
        hb[:, :, :2, 2:] = bdg_rash.delta_k
        hb[:, :, 2:, :2] = np.conj(np.swapaxes(bdg_rash.delta_k, -2, -1))
        hb[:, :, 2:, 2:] = -np.swapaxes(hh, -2, -1)
        hb = 0.5 * (hb + np.conj(np.swapaxes(hb, -2, -1)))
        ev_t = np.linalg.eigvalsh(hb)
        tr_p = np.real(np.trace(hp, axis1=-2, axis2=-1))
        xt = np.abs(ev_t) / 10.0
        l2c = xt + np.log1p(np.exp(-2.0 * np.minimum(xt, 350.0)))
        return float(0.5 * np.mean(tr_p - 5.0 * np.sum(l2c, axis=-1)))

    hq = 1.0e-3
    js_fd = (-_omega_twist(2.0 * hq) + 16.0 * _omega_twist(hq) - 30.0 * _omega_twist(0.0) + 16.0 * _omega_twist(-hq) - _omega_twist(-2.0 * hq)) / (12.0 * hq * hq)
    twist_rel = abs(float(stiff_rash.phase_stiffness_total_meV[0, 0]) - js_fd) / abs(js_fd)

    stb_fb = sop_mod.SpinorTightBinding.two_band_topological_flat_band(
        gap_meV=400.0, flatness_ratio=0.0, m_mass=1.0, mu_offset_from_lower_meV=0.0, nk_flatten=21
    )
    bdg_fb = sop_mod.run_spinful_nambu_bdg(stb_fb, uniform_singlet_gap_meV=1.0, nk=(21, 21), kT=0.05, mu=0.0)
    stiff_fb = sop_mod.compute_quantum_geometric_superfluid_weight(bdg_fb)

    # Independent Fubini-Study quantum metric g_xx = (1 / 4) <Tr[(dP_low / dk_x)^2]> directly from H_0(k)
    def _proj_low_fb(dkx: float) -> np.ndarray:
        n_fb = 21
        kf_fb = np.stack(np.meshgrid(np.arange(n_fb) / float(n_fb), np.arange(n_fb) / float(n_fb), indexing="ij"), axis=-1)
        rxy_fb = stb_fb.wtb.r_vectors[:, :2].astype(np.float64)
        hr_fb = stb_fb.wtb.h_r_meV / stb_fb.wtb.ndegen.astype(np.float64)[:, None, None]
        ang_fb = 2.0 * math.pi * np.einsum("ijc,rc->ijr", kf_fb, rxy_fb) + (dkx * rxy_fb[:, 0])[None, None, :]
        hk_fb = np.einsum("ijr,rab->ijab", np.exp(1.0j * ang_fb), hr_fb)
        hk_fb = 0.5 * (hk_fb + np.conj(np.swapaxes(hk_fb, -2, -1)))
        _, u_fb = np.linalg.eigh(hk_fb)
        u_low = u_fb[:, :, :, :2]
        return u_low @ np.conj(np.swapaxes(u_low, -2, -1))

    h_kfd = 1.0e-4
    dp_dkx = (_proj_low_fb(h_kfd) - _proj_low_fb(-h_kfd)) / (2.0 * h_kfd)
    gxx_own = 0.25 * float(np.mean(np.real(np.trace(dp_dkx @ dp_dkx, axis1=-2, axis2=-1))))
    js_pt_ref = 1.0 * gxx_own
    pt_rel = abs(float(stiff_fb.phase_stiffness_geometric_meV[0, 0]) - js_pt_ref) / abs(js_pt_ref)
    sop_geom_err = worst(twist_rel, pt_rel)

    # 9. 2D-cRPA two-stage identity + full-target unscreened limit
    blks_dp = {
        (0, 0, 0): np.array([[0.0, 120.0], [120.0, -450.0]], dtype=np.complex128),
        (1, 0, 0): np.array([[-80.0, 40.0], [40.0, -150.0]], dtype=np.complex128),
        (-1, 0, 0): np.array([[-80.0, 40.0], [40.0, -150.0]], dtype=np.complex128),
        (0, 1, 0): np.array([[-80.0, -40.0], [-40.0, -150.0]], dtype=np.complex128),
        (0, -1, 0): np.array([[-80.0, -40.0], [-40.0, -150.0]], dtype=np.complex128),
    }
    rl_dp = sorted(blks_dp.keys())
    wtb_dp = ab_mod.WannierTightBinding(
        num_wann=2,
        r_vectors=np.array(rl_dp, dtype=np.int64),
        ndegen=np.ones(len(rl_dp), dtype=np.int64),
        h_r_meV=np.array([blks_dp[r] for r in rl_dp], dtype=np.complex128),
        orbital_site_indices=[0, 1],
        orbital_labels=["d", "p"],
    )
    crpa_res = sop_mod.compute_2d_crpa_screened_interactions(
        wtb_dp, target_orbitals=(0,), u_bare_onsite_meV=(6000.0, 3000.0), v_2d_long_range_meV=500.0, nk=(8, 8), kT=25.0
    )
    crpa_full = sop_mod.compute_2d_crpa_screened_interactions(
        wtb_dp, target_orbitals=(0, 1), u_bare_onsite_meV=(6000.0, 3000.0), v_2d_long_range_meV=500.0, nk=(8, 8), kT=25.0
    )
    crpa_full_rel = float(np.max(np.abs(crpa_full.w_r_q_meV - crpa_full.v_bare_q_meV))) / float(
        np.max(np.abs(crpa_full.v_bare_q_meV))
    )
    crpa_err = worst(crpa_res.two_stage_identity_residual, crpa_full_rel)

    # 10. Ising-SOC Pauli critical field vs eigenvector-free 4-branch spin projector, SU(2) isotropy & linearized BdG T_c
    wtb_is = fp_mod.layered_stack_wannier(t=100.0, t_prime=0.0, n_layers=1)
    stb_is = sop_mod.SpinorTightBinding.from_spinless_wannier(wtb_is, ising_soc=50.0, ising_bond_axis="x")
    ising_res = sop_mod.compute_ising_pauli_critical_field(stb_is, kT_c0=6.0, kT_eval=1.5, nk=16)

    def _chi_pair_spin_proj(n_grid: int, kt_val: float, h_val: float, beta_val: float) -> float:
        kg = 2.0 * math.pi * np.arange(n_grid, dtype=np.float64) / float(n_grid)
        kx_g, ky_g = np.meshgrid(kg, kg, indexing="ij")
        eps_g = -200.0 * (np.cos(kx_g) + np.cos(ky_g))
        da_x = -h_val * np.ones_like(eps_g)
        db_x = -h_val * np.ones_like(eps_g)
        da_z = beta_val * np.sin(kx_g)
        db_z = -beta_val * np.sin(kx_g)
        na = np.sqrt(da_x * da_x + da_z * da_z)
        nb = np.sqrt(db_x * db_x + db_z * db_z)
        denom = na * nb
        dot_ab = np.divide(da_x * db_x + da_z * db_z, denom, out=np.zeros_like(na), where=denom > 1.0e-24)
        acc_v = 0.0
        for s_one in (-1.0, 1.0):
            for s_two in (-1.0, 1.0):
                u_e = eps_g + s_one * na
                w_e = eps_g + s_two * nb
                lim_v = 0.25 / (kt_val * (np.cosh((u_e - w_e) / (4.0 * kt_val)) ** 2))
                quot_v = np.divide(
                    np.tanh(u_e / (2.0 * kt_val)) + np.tanh(w_e / (2.0 * kt_val)),
                    2.0 * (u_e + w_e),
                    out=lim_v,
                    where=np.abs(u_e + w_e) > 1.0e-8 * kt_val,
                )
                acc_v += float(np.mean(quot_v * 0.25 * (1.0 - s_one * s_two * dot_ab)))
        return acc_v

    chi_is_tc0 = _chi_pair_spin_proj(16, 6.0, 0.0, 50.0)
    h_lo, h_hi = 0.0, 24.0
    for _ in range(80):
        h_mid = 0.5 * (h_lo + h_hi)
        if _chi_pair_spin_proj(16, 1.5, h_mid, 50.0) / chi_is_tc0 >= 1.0:
            h_lo = h_mid
        else:
            h_hi = h_mid
    hc2_ising_ref = 0.5 * (h_lo + h_hi)
    ising_hc2_rel = abs(ising_res["zeeman_hc2_meV"] - hc2_ising_ref) / hc2_ising_ref

    su2_hx = sop_mod.compute_ising_pauli_critical_field(
        stb_su2, kT_c0=10.0, kT_eval=5.0, field_direction=(1.0, 0.0, 0.0), nk=8, mu=-30.0
    )
    su2_hz = sop_mod.compute_ising_pauli_critical_field(
        stb_su2, kT_c0=10.0, kT_eval=5.0, field_direction=(0.0, 0.0, 1.0), nk=8, mu=-30.0
    )
    su2_iso_rel = abs(su2_hx["zeeman_hc2_meV"] - su2_hz["zeeman_hc2_meV"]) / su2_hz["zeeman_hc2_meV"]
    kern_tc = fp_mod.hubbard_kernel(wtb_sq.orbital_site_indices, U=-float(su2_hx["u_attr_calibrated_meV"]))
    rpa_tc = sop_mod.compute_spinful_pauli_rpa(stb_su2, kern_tc, nk=(8, 8), kT=10.0, mu=-30.0)
    gap_tc = sop_mod.solve_spin_orbit_pairing_gap(stb_su2, rpa_tc, kern_tc, n_eig=1, include_rpa_fluctuation=False)
    bdg_tc_eig_err = abs(float(gap_tc.eigenvalues[0]) - 1.0)
    sop_ising_tc_err = worst(ising_hc2_rel, su2_iso_rel, bdg_tc_eig_err)

    checks = (
        CheckRecord(
            "sco_noninteracting_boltzmann_and_clapeyron",
            sco_boltz_err,
            1.0e-6,
            "analytic",
            1.0,
            subject=("spin_crossover",),
            reference="closed-form multi-phonon + Zeeman Boltzmann fraction and Clapeyron dT_{1/2}/dP = dV/dS",
        ),
        CheckRecord(
            "sco_slichter_drickamer_spinodal_and_maxwell_jump",
            sco_sd_err,
            1.0e-8 * dp_hyst_exact,
            "analytic",
            dp_hyst_exact,
            subject=("spin_crossover",),
            reference="Slichter-Drickamer exact spinodal width 2*(Gamma*s - kT*ln((1+s)/(1-s))) / dV",
        ),
        CheckRecord(
            "sco_2d_cooperative_mc_vs_exact_3x3_enumeration",
            sco_mc_z,
            4.0,
            "independent_implementation",
            sco_mc_scale,
            subject=("spin_crossover",),
            against=("spin_crossover",),
            reference="exact configurational partition sum of 3x3 cooperative SCO + magnetic cluster (same module)",
            error_bar=sco_mc_eb,
            exact_reference="exact_enumeration",
        ),
        CheckRecord(
            "sco_lattice_field_and_exchange_vs_inline_multiplet_sum",
            sco_lat_err,
            1.0e-12,
            "independent_implementation",
            1.0,
            subject=("spin_crossover",),
            against=("inline_exact_enumeration",),
            reference="sum over the 6^4 states of four S = 0 / S = 2 ions with elastic coupling, exchange and field",
            exact_reference="exact_enumeration",
        ),
        CheckRecord(
            "vdw_tyablikov_mermin_wagner_and_exact_callen_integral",
            vdw_tc_err,
            1.0e-6 * tc_sq_ref,
            "analytic",
            tc_sq_ref,
            subject=("vdw_magnetism",),
            reference="2D Mermin-Wagner T_C = 0 and exact Callen-Watson lattice integral for S=3/2 XXZ FM",
        ),
        CheckRecord(
            "vdw_multilayer_lswt_and_bilayer_spin_flip_field",
            b_flip_rel,
            b_flip_tol,
            "analytic",
            1.0,
            subject=("vdw_magnetism",),
            reference="exact bilayer spin-flip field J_perp S / (g mu_B)",
        ),
        CheckRecord(
            "vdw_square_fm_magnon_dispersion_with_quantum_anisotropy_gap",
            lswt_disp_rel,
            1.0e-10,
            "analytic",
            1.0,
            subject=("vdw_magnetism",),
            reference="closed-form 2|J|S(2 - cos qx - cos qy) + 2|D|(S - 1/2)",
        ),
        CheckRecord(
            "vdw_four_state_anisotropic_exchange_recovery",
            vdw_4s_err,
            1.0e-10 * j_4s_scale,
            "analytic",
            j_4s_scale,
            subject=("vdw_magnetism",),
            reference="exact recovery of synthetic 3x3 J_{ab} + D_SIA from non-collinear supercell energies",
        ),
        CheckRecord(
            "spin_orbit_pairing_su2_parity_vs_fluctuation_pairing",
            sop_su2_err,
            1.0e-10 * chi_scale,
            "independent_implementation",
            chi_scale,
            subject=("spin_orbit_pairing",),
            against=("fluctuation_pairing",),
            reference="zero-SOC SU(2) 4Px4P Pauli RPA parity with fluctuation_pairing.rpa_susceptibility",
        ),
        CheckRecord(
            "spin_orbit_quantum_geometric_stiffness_vs_phase_twist_and_metric",
            sop_geom_err,
            5.0e-3,
            "analytic",
            1.0,
            subject=("spin_orbit_pairing",),
            reference="4th-order phase-twist d^2 Omega/dQ^2 and Peotta-Torma flat-band metric stiffness",
        ),
        CheckRecord(
            "spin_orbit_crpa_two_stage_and_full_target_identity",
            crpa_err,
            1.0e-11,
            "analytic",
            1.0,
            subject=("spin_orbit_pairing",),
            reference="two-stage cRPA identity (I + W_r X0_t)^{-1} W_r == W_full and full-target W_r == V_bare",
        ),
        CheckRecord(
            "spin_orbit_ising_pauli_critical_field_and_bdg_tc",
            sop_ising_tc_err,
            1.0e-8,
            "analytic",
            1.0,
            subject=("spin_orbit_pairing",),
            reference="4-branch spin-projector Ising H_{c2} root, SU(2) field-axis isotropy, and linearized lambda(T_c) == 1",
        ),
    )

    disc = worst(
        sco_boltz_err,
        sco_sd_err / dp_hyst_exact,
        float(zb_sco["rel_l2_err"]),
        sco_lat_err,
        vdw_tc_err / tc_sq_ref,
        b_flip_rel,
        lswt_disp_rel,
        vdw_4s_err / j_4s_scale,
        sop_su2_err / chi_scale,
        sop_geom_err,
        crpa_err,
        sop_ising_tc_err,
    )
    tol = 3.0e-2
    return CrossCheckItem(
        suite="vdw_sco_magnetism_and_spin_orbit_pairing",
        title="2D vdW Spin Crossover, Mermin-Wagner Tyablikov Magnetism & Spin-Orbit Quantum-Geometric Pairing + cRPA",
        methods_compared=(
            "SCO_MeanField_vs_3x3_Exact",
            "Tyablikov_Callen_MerminWagner",
            "Multilayer_LSWT_4State",
            "Spinful_Pauli_RPA_SU2_Parity",
            "QuantumGeometric_Stiffness_cRPA",
        ),
        metric_name="max relative discrepancy across SCO, vdW magnetism, and spin-orbit pairing checks",
        measured_discrepancy=disc,
        tolerance=tol,
        passed=bool(all(c.passed for c in checks) and within(disc, tol)),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        details={
            "sco_boltz_clapeyron_err": sco_boltz_err,
            "sco_sd_hyst_err_GPa": sco_sd_err,
            "sco_mc_z": sco_mc_z,
            "sco_mc_rel_sem": float(zb_sco["rel_l2_sem"]),
            "vdw_tc_err_K": vdw_tc_err,
            "vdw_bilayer_flip_err_T": b_flip_err,
            "vdw_4state_err_meV": vdw_4s_err,
            "sop_su2_parity_err": sop_su2_err,
            "sop_twist_rel_err": twist_rel,
            "sop_peotta_torma_rel_err": pt_rel,
            "crpa_two_stage_res": crpa_res.two_stage_identity_residual,
            "crpa_full_target_rel_err": crpa_full_rel,
            "ising_pauli_enhancement": ising_res["pauli_enhancement_ratio"],
            "sop_ising_tc_err": sop_ising_tc_err,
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
    "superconducting_nambu": ("Superconducting Nambu-BdG & Nonlinear Eliashberg (BCS Ratio, Delta=0 Parity, Peierls Stiffness, Screened Raman & Hebel-Slichter)", _suite_superconducting_nambu),
    "dynamic_fluctuations_flex_and_nmr": ("Filon Quadrature, Eliashberg/Allen-Dynes, Instability Root, FLEX Gap/HF, Korringa NMR & SIAM", _suite_dynamic_fluctuations_flex_and_nmr),
    "defect_spin_decoherence_and_odmr": ("Defect Spin Decoherence & ODMR: CCE-2 vs 8D Echo, P1 Kittel-Abrahams, Lindblad/Rabi, Stress, Ruby Pair & Tanabe-Sugano", _suite_defect_spin_decoherence_and_odmr),
    "defect_electrostatics_neutrality_and_kmc": ("Defect Electrostatics, Charge Neutrality, Symmetry Screening, Substitutional Shells & Excitation kMC", _suite_defect_electrostatics_neutrality_and_kmc),
    "dfpt_tensors_elasticity_and_distributions": ("DFPT Dielectric LST, Nye Property Tensors, Elasticity, Distribution Quadrature, Superposition CEF, Fitting & Multiplet ED", _suite_dfpt_tensors_elasticity_and_distributions),
    "boson_jkgamma_resonance_and_frames": ("1D Bose-Hubbard JW/XXZ, J-K-Gamma Klein Duality, Statevector Floquet, Charge Components, NQR/Abragam, Frames & Versor M13", _suite_boson_jkgamma_resonance_and_frames),
    "cpp_python_parity_and_thread_invariance": ("C++20 vs Pure-Python Kernel Parity & 1-vs-4 Thread 0-ULP Determinism (Filon, t-J, SSE QMC, MPS Dynamics, CCE)", _suite_cpp_python_parity_and_thread_invariance),
    "vdw_sco_magnetism_and_spin_orbit_pairing": ("2D vdW Spin Crossover, Mermin-Wagner Tyablikov Magnetism & Spin-Orbit Quantum-Geometric Pairing + cRPA", _suite_vdw_sco_magnetism_and_spin_orbit_pairing),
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
    "filon": "dynamic_fluctuations_flex_and_nmr",
    "eliashberg": "dynamic_fluctuations_flex_and_nmr",
    "instability": "dynamic_fluctuations_flex_and_nmr",
    "flex_gap": "dynamic_fluctuations_flex_and_nmr",
    "flex_hf": "dynamic_fluctuations_flex_and_nmr",
    "fluctuation_nmr": "dynamic_fluctuations_flex_and_nmr",
    "tpsc": "dynamic_fluctuations_flex_and_nmr",
    "tpsc_correlations": "dynamic_fluctuations_flex_and_nmr",
    "cce": "defect_spin_decoherence_and_odmr",
    "p1_bath": "defect_spin_decoherence_and_odmr",
    "open_system": "defect_spin_decoherence_and_odmr",
    "pulsed_odmr": "defect_spin_decoherence_and_odmr",
    "nv_stress": "defect_spin_decoherence_and_odmr",
    "ruby_pair": "defect_spin_decoherence_and_odmr",
    "fnv": "defect_electrostatics_neutrality_and_kmc",
    "charge_neutrality": "defect_electrostatics_neutrality_and_kmc",
    "charge_environment": "defect_electrostatics_neutrality_and_kmc",
    "defect_screening": "defect_electrostatics_neutrality_and_kmc",
    "defect_kmc": "defect_electrostatics_neutrality_and_kmc",
    "dfpt": "dfpt_tensors_elasticity_and_distributions",
    "property_tensors": "dfpt_tensors_elasticity_and_distributions",
    "elasticity": "dfpt_tensors_elasticity_and_distributions",
    "phase_stability": "dfpt_tensors_elasticity_and_distributions",
    "cluster_expansion": "dfpt_tensors_elasticity_and_distributions",
    "distributions": "dfpt_tensors_elasticity_and_distributions",
    "cef_superposition": "dfpt_tensors_elasticity_and_distributions",
    "fitting": "dfpt_tensors_elasticity_and_distributions",
    "boson": "boson_jkgamma_resonance_and_frames",
    "jkgamma": "boson_jkgamma_resonance_and_frames",
    "statevector": "boson_jkgamma_resonance_and_frames",
    "components": "boson_jkgamma_resonance_and_frames",
    "resonance": "boson_jkgamma_resonance_and_frames",
    "frames": "boson_jkgamma_resonance_and_frames",
    "versor": "boson_jkgamma_resonance_and_frames",
    "cpp": "cpp_python_parity_and_thread_invariance",
    "cpp_parity": "cpp_python_parity_and_thread_invariance",
    "thread_invariance": "cpp_python_parity_and_thread_invariance",
    "vdw": "vdw_sco_magnetism_and_spin_orbit_pairing",
    "sco": "vdw_sco_magnetism_and_spin_orbit_pairing",
    "spin_crossover": "vdw_sco_magnetism_and_spin_orbit_pairing",
    "vdw_magnetism": "vdw_sco_magnetism_and_spin_orbit_pairing",
    "spin_orbit_pairing": "vdw_sco_magnetism_and_spin_orbit_pairing",
}


def list_cross_check_suites() -> List[Dict[str, str]]:
    """Lists all 30 built-in multi-method verification suites and their descriptions."""
    return [
        {"suite": k, "description": desc}
        for k, (desc, _) in _SUITE_REGISTRY.items()
    ]


def resolve_cross_check_suites(suites: str | Sequence[str] = "all") -> List[str]:
    """
    Resolves a suite selection (`"all"`, a comma-separated string or a list of suite names and
    aliases) to the registry names `verify_cross_methods` would run, in run order and without
    duplicates, without running any suite. Raises `ValueError` on an unknown name.
    """
    if isinstance(suites, str):
        raw_tokens = [tok.strip().lower() for tok in suites.split(",") if tok.strip()]
    else:
        raw_tokens = [str(tok).strip().lower() for tok in suites if str(tok).strip()]

    if not raw_tokens or raw_tokens == ["all"]:
        return list(_SUITE_REGISTRY.keys())
    selected_keys: List[str] = []
    for tok in raw_tokens:
        if tok == "all":
            return list(_SUITE_REGISTRY.keys())
        resolved = _SUITE_ALIASES.get(tok, tok)
        if resolved not in _SUITE_REGISTRY:
            valid = ", ".join(list(_SUITE_REGISTRY.keys()) + sorted(_SUITE_ALIASES.keys()))
            raise ValueError(f"Unknown cross-check suite {tok!r}. Valid suites/aliases: {valid}")
        if resolved not in selected_keys:
            selected_keys.append(resolved)
    return selected_keys


def verify_cross_methods(
    suites: str | Sequence[str] = "all",
    *,
    seed: int = 42,
    raise_on_failure: bool = False,
) -> CrossCheckSuiteReport:
    """
    Executes Equipoise's canonical multi-method cross-verification suites (`suites="all"` runs all 30
    suites; pass a comma-separated string or list such as `suites="kitaev,thermo,filon,cce,fnv,dfpt,boson,vdw"` for a subset).
    """
    t0 = time.perf_counter()
    selected_keys = resolve_cross_check_suites(suites)
    items: List[CrossCheckItem] = []
    for sk in selected_keys:
        _, fn = _SUITE_REGISTRY[sk]
        items.append(fn(int(seed)))

    report = CrossCheckSuiteReport(items=items, total_elapsed_s=time.perf_counter() - t0)
    if raise_on_failure and not report.all_passed:
        failed = [it.suite for it in items if not it.passed]
        raise AssertionError(f"Cross-method verification failed in suites {failed}:\n{report.format_table()}")
    return report
