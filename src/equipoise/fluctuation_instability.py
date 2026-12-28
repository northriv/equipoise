# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
fluctuation_instability.py — Fixed-energy-cutoff temperature continuation and safeguarded
`ln(kT)` bracketing / secant-Illinois solver for linearized pairing instability scales
`lambda_max(T_inst) = target_eigenvalue` in Dynamic Eliashberg and Self-Consistent FLEX.

Key numerical & physical principles
-----------------------------------
1. **Constant physical Matsubara energy cutoff `Omega_cut`**:
   Fixing `n_freq` while lowering temperature shrinks `Omega_cut = (2 * n_freq - 1) * pi * kT`
   in proportion to `T`, contaminating `lambda(T)` with cutoff-drift artifacts. Here `n_freq(T)`
   scales automatically as `ceil((Omega_cut / (pi * kT) + 1) / 2)` (clamped to `[n_freq_min, n_freq_max]`).
2. **Causality- & Hermiticity-preserving cross-temperature warm-starting**:
   `interpolate_flex_sigma_matsubara` interpolates the Hermitian even-frequency part `H_even(w)` and
   negative-semidefinite anti-Hermitian scattering part `A_anti(w)` of `Sigma(k, i w_n)` onto the
   new Matsubara grid (`Sigma(-i w_n) == Sigma(i w_n)^dagger` and `Im Sigma_{nu nu}(i w > 0) <= 0`
   preserved analytically), while `interpolate_flex_gap_matsubara` and
   `interpolate_eliashberg_gap_matsubara` warm-start Arnoldi / Lanczos gap iterations with a small
   symmetry-generic noise blend so point-group crossovers (`s_+- <-> d_{x^2-y^2}`) are never masked.
3. **Stoner boundary probing & scientific scope guardrail**:
   If a coarse downward temperature step hits a paramagnetic Stoner instability (`alpha_S >= 1` or
   `alpha_C >= 1`), the solver bisects near the paramagnetic Stoner edge before concluding whether
   `lambda >= target_eigenvalue` occurs in the paramagnetic phase or Stoner instability precedes it.
   Results always carry `tc_claim_refused = True`: `approximation_instability_kT` is the linearized
   pairing instability of the chosen approximation (`"eliashberg"` or `"flex"`), not a material `T_c`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .abinitio import WannierTightBinding
from .fluctuation_eliashberg import EliashbergSolution, run_linearized_eliashberg
from .fluctuation_flex import (
    FlexResult,
    _bloch_on_mesh,
    _normalize_nk,
    _validate_flex_state_inputs,
    run_flex,
)
from .fluctuation_flex_gap import FlexGapSolution, run_flex_gap
from .fluctuation_flex_hf import FlexHartreeFockResult, run_flex_hartree_fock
from .fluctuation_pairing import (
    FluctuationPairingRefusal,
    InteractionKernel,
    normal_state,
)

_KB_MEV_PER_K = 0.08617333262145

__all__ = [
    "PairingInstabilityPoint",
    "PairingInstabilitySearchResult",
    "FlexTemperatureSweepPoint",
    "FlexTemperatureSweepResult",
    "matsubara_count_for_cutoff",
    "interpolate_flex_sigma_matsubara",
    "find_pairing_instability_temperature",
    "run_flex_temperature_sweep",
]


def _kt_to_kelvin(kt_val: float, energy_unit: str | None) -> float | None:
    if energy_unit is None:
        return None
    u = str(energy_unit).strip().lower()
    if u == "mev":
        return float(kt_val) / _KB_MEV_PER_K
    if u == "ev":
        return (1000.0 * float(kt_val)) / _KB_MEV_PER_K
    raise ValueError(f"Unsupported energy_unit {energy_unit!r}; expected None, 'eV', or 'meV'.")


def matsubara_count_for_cutoff(
    kT: float,
    omega_cutoff: float,
    *,
    n_min: int = 24,
    n_max: int = 512,
    even_only: bool = True,
) -> int:
    """
    Returns `n_freq` in `[n_min, n_max]` such that the highest positive fermionic Matsubara
    frequency `(2 * n_freq - 1) * pi * kT` is at least `omega_cutoff` (up to `n_max`).
    """
    kt = float(kT)
    if kt <= 0.0:
        raise ValueError("kT must be strictly positive.")
    lo = max(2, int(n_min))
    hi = max(lo, int(n_max))
    raw = int(math.ceil((float(omega_cutoff) / (math.pi * kt) + 1.0) * 0.5))
    n = max(lo, min(hi, raw))
    if even_only and (n & 1) == 1:
        n = n + 1 if n < hi else max(lo, n - 1)
    return int(n)


def interpolate_flex_sigma_matsubara(
    prev_res: FlexResult,
    *,
    target_kT: float,
    target_n_freq: int,
) -> np.ndarray:
    """
    Interpolates a converged FLEX dynamical self-energy `prev_res.sigma` from `(prev_kT, N_old)`
    onto `(target_kT, target_n_freq)` while strictly preserving:
      1. Matsubara conjugate symmetry `Sigma(k, -i w_n) == Sigma(k, +i w_n)^dagger`, and
      2. Causality `Im Sigma_{nu nu}(k, i w_n > 0) <= 0` (via convex linear interpolation and
         positive `1/w` tail scaling of the negative-semidefinite anti-Hermitian part).
    """
    kt_old = float(prev_res.state.grid.kT)
    n_old = int(prev_res.state.grid.n_freq)
    kt_new = float(target_kT)
    n_new = int(target_n_freq)
    if n_new < 1 or kt_new <= 0.0:
        raise ValueError("target_n_freq >= 1 and target_kT > 0 are required.")
    if n_old == n_new and abs(kt_old - kt_new) <= 1.0e-15 * max(1.0, abs(kt_new)):
        return prev_res.sigma.copy()

    sig_pos = prev_res.sigma[n_old:]  # (N_old,) + nk + (M, M) on w_old > 0
    sig_pos_dag = np.conj(np.swapaxes(sig_pos, -1, -2))
    h_even = 0.5 * (sig_pos + sig_pos_dag)
    a_anti = -0.5j * (sig_pos - sig_pos_dag)  # Hermitian negative-semidefinite on w > 0

    w_old = (2.0 * np.arange(n_old, dtype=np.float64) + 1.0) * math.pi * kt_old
    w_new = (2.0 * np.arange(n_new, dtype=np.float64) + 1.0) * math.pi * kt_new
    trail_shape = sig_pos.shape[1:]
    h_flat = h_even.reshape(n_old, -1)
    a_flat = a_anti.reshape(n_old, -1)

    h_new = np.empty((n_new, h_flat.shape[1]), dtype=np.complex128)
    a_new = np.empty((n_new, a_flat.shape[1]), dtype=np.complex128)

    idx = np.searchsorted(w_old, w_new)
    below = idx == 0
    above = idx >= n_old
    inside = ~(below | above)

    if np.any(below):
        # Constant continuation below w_old[0] preserves negative-semidefiniteness of A_anti
        h_new[below] = h_flat[0][None, :]
        a_new[below] = a_flat[0][None, :]
    if np.any(above):
        # High-frequency asymptotics: Re/even part ~ 1/w^2, Im/odd part ~ 1/w
        r1 = w_old[-1] / w_new[above]
        r2 = r1 * r1
        h_new[above] = r2[:, None] * h_flat[-1][None, :]
        a_new[above] = r1[:, None] * a_flat[-1][None, :]
    if np.any(inside):
        i_hi = idx[inside]
        i_lo = i_hi - 1
        alpha = (w_new[inside] - w_old[i_lo]) / (w_old[i_hi] - w_old[i_lo])
        c_lo = (1.0 - alpha)[:, None]
        c_hi = alpha[:, None]
        h_new[inside] = c_lo * h_flat[i_lo] + c_hi * h_flat[i_hi]
        a_new[inside] = c_lo * a_flat[i_lo] + c_hi * a_flat[i_hi]

    pos_new = (h_new + 1.0j * a_new).reshape((n_new,) + trail_shape)
    neg_new = np.conj(np.swapaxes(pos_new[::-1], -1, -2))
    return np.concatenate([neg_new, pos_new], axis=0)


@dataclass(frozen=True)
class PairingInstabilityPoint:
    """Single temperature evaluation along a fixed-cutoff pairing instability search."""

    kT: float
    temperature_K: float | None
    n_freq: int
    omega_cutoff: float
    stable: bool
    refusal_reason: str
    alpha_spin: float
    alpha_charge: float
    alpha_spin_bare: float
    leading_eigenvalue: float | None
    leading_irrep: str | None
    is_s_plus_minus: bool | None
    flex_iterations: int
    gap_iterations: int
    warm_started_sigma: bool
    warm_started_gap: bool
    n_stream_chunks: int
    elapsed_s: float
    converged: bool = True
    gap_residual: float | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kT": float(self.kT),
            "temperature_K": None if self.temperature_K is None else float(self.temperature_K),
            "n_freq": int(self.n_freq),
            "omega_cutoff": float(self.omega_cutoff),
            "stable": bool(self.stable),
            "converged": bool(self.converged),
            "refusal_reason": str(self.refusal_reason),
            "alpha_spin": float(self.alpha_spin),
            "alpha_charge": float(self.alpha_charge),
            "alpha_spin_bare": float(self.alpha_spin_bare),
            "leading_eigenvalue": None if self.leading_eigenvalue is None else float(self.leading_eigenvalue),
            "leading_irrep": self.leading_irrep,
            "is_s_plus_minus": self.is_s_plus_minus,
            "flex_iterations": int(self.flex_iterations),
            "gap_iterations": int(self.gap_iterations),
            "gap_residual": None if self.gap_residual is None else float(self.gap_residual),
            "warm_started_sigma": bool(self.warm_started_sigma),
            "warm_started_gap": bool(self.warm_started_gap),
            "n_stream_chunks": int(self.n_stream_chunks),
            "elapsed_s": float(self.elapsed_s),
        }


@dataclass(frozen=True)
class PairingInstabilitySearchResult:
    """
    Outcome of `find_pairing_instability_temperature` solving `lambda_max(kT) == target_eigenvalue`
    under a fixed physical Matsubara cutoff `omega_cutoff_target`.
    """

    status: str
    solver: str
    channel: str
    target_eigenvalue: float
    target_irrep: str | None
    approximation_instability_kT: float | None
    approximation_instability_temperature_K: float | None
    eigenvalue_at_solution: float | None
    bracket_kT: Tuple[float, float] | None
    stoner_boundary_bracket_kT: Tuple[float, float] | None
    omega_cutoff_target: float
    max_eigenvalue_observed: float
    kT_at_max_eigenvalue: float | None
    leading_irrep: str | None
    is_s_plus_minus: bool | None
    num_evaluations: int
    points: Tuple[PairingInstabilityPoint, ...]
    elapsed_s: float
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    tc_claim_refused: bool = True
    scope: str = (
        "Linearized pairing instability scale (lambda == target_eigenvalue) of the specified "
        "weak-coupling/FLEX approximation at fixed Matsubara energy cutoff; omits vertex corrections, "
        "2D/quasi-2D phase fluctuations, and U/J_H uncertainty, and is NOT a material T_c prediction."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "solver": self.solver,
            "channel": self.channel,
            "target_eigenvalue": float(self.target_eigenvalue),
            "target_irrep": self.target_irrep,
            "approximation_instability_kT": (
                None if self.approximation_instability_kT is None else float(self.approximation_instability_kT)
            ),
            "approximation_instability_temperature_K": (
                None
                if self.approximation_instability_temperature_K is None
                else float(self.approximation_instability_temperature_K)
            ),
            "eigenvalue_at_solution": (
                None if self.eigenvalue_at_solution is None else float(self.eigenvalue_at_solution)
            ),
            "bracket_kT": None if self.bracket_kT is None else [float(self.bracket_kT[0]), float(self.bracket_kT[1])],
            "stoner_boundary_bracket_kT": (
                None
                if self.stoner_boundary_bracket_kT is None
                else [float(self.stoner_boundary_bracket_kT[0]), float(self.stoner_boundary_bracket_kT[1])]
            ),
            "omega_cutoff_target": float(self.omega_cutoff_target),
            "max_eigenvalue_observed": float(self.max_eigenvalue_observed),
            "kT_at_max_eigenvalue": (
                None if self.kT_at_max_eigenvalue is None else float(self.kT_at_max_eigenvalue)
            ),
            "leading_irrep": self.leading_irrep,
            "is_s_plus_minus": self.is_s_plus_minus,
            "num_evaluations": int(self.num_evaluations),
            "points": [p.to_dict() for p in self.points],
            "elapsed_s": float(self.elapsed_s),
            "warnings": list(self.warnings),
            "tc_claim_refused": bool(self.tc_claim_refused),
            "scope": self.scope,
        }


def find_pairing_instability_temperature(
    wtb: WannierTightBinding,
    kernel: InteractionKernel,
    *,
    kT_min: float,
    kT_max: float,
    density: float | None = None,
    mu: float | None = None,
    solver: str = "eliashberg",
    nk: int | Sequence[int] = 32,
    nk_fs: int = 20,
    channel: str = "singlet",
    target_eigenvalue: float = 1.0,
    target_irrep: str | None = None,
    omega_cutoff: float | None = None,
    n_freq_ref: int = 48,
    n_freq_min: int = 24,
    n_freq_max: int = 512,
    n_coarse_steps: int = 5,
    kt_rel_tol: float = 1.0e-2,
    lambda_abs_tol: float = 2.0e-3,
    max_root_evals: int = 10,
    stoner_probe_steps: int = 3,
    warm_start: bool = True,
    warm_start_noise: float = 0.03,
    include_z: bool = True,
    dynamic_method: str = "fft",
    max_chunk_bytes: float = 256.0e6,
    flex_mixing: float = 0.5,
    flex_tol: float = 1.0e-4,
    flex_max_iter: int = 60,
    flex_diis_history: int = 5,
    hf_mode: str = "none",
    hf_mixing: float = 0.5,
    hf_tol: float = 1.0e-5,
    hf_max_iter: int = 60,
    gap_n_eig: int = 4,
    gap_max_iter: int | None = None,
    gap_tol: float = 1.0e-5,
    energy_unit: str | None = None,
    shift_fermi: bool = True,
    seed: int = 0,
    use_cpp: bool = True,
    filon_tol: float = 1.0e-10,
) -> PairingInstabilitySearchResult:
    """
    Locates the pairing instability temperature scale `kT_inst` in `[kT_min, kT_max]` solving
    `lambda_max(kT_inst) == target_eigenvalue` (default `1.0`) for either:
      * `solver="eliashberg"`: Fermi-surface dynamic RPA linearized Eliashberg with `Z(k, i w_n)`
        and bounded-memory bosonic-frequency chunked streaming; or
      * `solver="flex"`: Self-consistent multi-orbital FLEX normal state + full-BZ dynamic Arnoldi
        linearized gap equation.

    Maintains a constant physical Matsubara energy cutoff `omega_cutoff` (`n_freq(T) ~ 1/T`) and
    warm-starts both normal-state self-energies `Sigma(k, i w_n), mu` and anomalous gap eigenvectors
    across temperatures, refining the bracket in `u = ln(kT)` via safeguarded Illinois/secant steps.
    """
    t0_all = time.perf_counter()
    auto_iter = gap_max_iter is None
    gap_max_iter = 40 if gap_max_iter is None else int(gap_max_iter)
    kt_lo_bound = float(kT_min)
    kt_hi_bound = float(kT_max)
    if kt_lo_bound <= 0.0 or kt_hi_bound <= kt_lo_bound:
        raise ValueError(f"Expected 0 < kT_min < kT_max, got kT_min={kT_min}, kT_max={kT_max}.")
    targ = float(target_eigenvalue)
    if targ <= 0.0:
        raise ValueError("target_eigenvalue must be > 0.")
    slv = str(solver).strip().lower()
    if slv not in ("eliashberg", "flex"):
        raise ValueError("solver must be 'eliashberg' or 'flex'.")
    ch = str(channel).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    hf_md = str(hf_mode).strip().lower()
    if hf_md not in ("none", "relative", "full"):
        raise ValueError("hf_mode must be 'none', 'relative', or 'full'.")
    if slv == "flex" and density is None:
        raise ValueError("solver='flex' requires `density` (total electrons per unit cell).")
    if slv == "eliashberg" and (density is None) == (mu is None):
        raise ValueError("solver='eliashberg' requires exactly one of `density` or `mu`.")
    if int(kernel.pairs.num_orb) != int(wtb.num_wann):
        raise ValueError(
            f"InteractionKernel orbital dimension ({kernel.pairs.num_orb}) does not match "
            f"WannierTightBinding num_wann ({wtb.num_wann})."
        )
    _ = _kt_to_kelvin(kt_hi_bound, energy_unit)  # validate energy_unit upfront

    nk_tup = _normalize_nk(nk)
    if len(nk_tup) != 2 and slv == "eliashberg":
        raise ValueError("solver='eliashberg' requires a 2D momentum mesh.")
    nk_2d: Tuple[int, int] = (nk_tup[0], nk_tup[1])

    # Measure non-interacting bandwidth on the target mesh to set a consistent physical Matsubara cutoff
    if slv == "flex":
        _validate_flex_state_inputs(wtb, kT=kt_hi_bound, density=float(density), n_freq=max(1, int(n_freq_ref)))  # type: ignore[arg-type]
        hk_ref = _bloch_on_mesh(wtb, nk_tup, shift_fermi=shift_fermi)
        eigs_ref = np.linalg.eigvalsh(hk_ref)
        bandwidth = float(np.max(eigs_ref) - np.min(eigs_ref))
    else:
        ns_ref = normal_state(
            wtb,
            nk=nk_2d,
            kT=kt_hi_bound,
            density=density,
            mu=mu if density is None else None,
            shift_fermi=shift_fermi,
        )
        bandwidth = float(np.max(ns_ref.xi) - np.min(ns_ref.xi))
    omega_cut_target = (
        float(omega_cutoff)
        if omega_cutoff is not None
        else max(2.5 * bandwidth, (2.0 * float(n_freq_ref) - 1.0) * math.pi * kt_hi_bound)
    )

    warnings_list: List[str] = []
    eval_cache: Dict[float, PairingInstabilityPoint] = {}
    # Warm-start state bank: list of `(ln_kT, kT, flex_or_hf_res_opt, gap_sol_opt)`
    warm_bank: List[Tuple[float, float, FlexResult | FlexHartreeFockResult | None, EliashbergSolution | FlexGapSolution | None]] = []
    eval_counter = 0

    def _nearest_warm(kt_q: float) -> Tuple[float | None, FlexResult | FlexHartreeFockResult | None, Any]:
        if not warm_start or not warm_bank:
            return None, None, None
        ln_q = math.log(kt_q)
        best = min(warm_bank, key=lambda item: abs(item[0] - ln_q))
        return best[1], best[2], best[3]

    def _pick_eigenvalue_and_label(
        cls_list: Sequence[Dict[str, Any]],
        fallback_eigs: Sequence[float],
        lead_fs_even: Dict[str, Any] | None = None,
    ) -> Tuple[float | None, str | None, bool | None]:
        if target_irrep is not None:
            want = str(target_irrep).strip()
            for item in cls_list:
                if item.get("irrep") == want and float(item.get("frequency_parity", 1.0)) > 0.0:
                    return float(item["eigenvalue"]), str(item["irrep"]), item.get("is_s_plus_minus")
            return None, None, None
        if lead_fs_even is not None:
            return (
                float(lead_fs_even["eigenvalue"]),
                str(lead_fs_even["irrep"]),
                lead_fs_even.get("is_s_plus_minus"),
            )
        if cls_list:
            c0 = cls_list[0]
            if c0.get("irrep") != "no_fermi_surface_gap":
                return float(c0["eigenvalue"]), str(c0["irrep"]), c0.get("is_s_plus_minus")
        if fallback_eigs:
            return float(fallback_eigs[0]), None, None
        return None, None, None

    def _eval_point(kt_val: float) -> PairingInstabilityPoint:
        nonlocal eval_counter
        # Reuse cached evaluation if requested within 1e-12 relative kT
        for kt_seen, pt_seen in eval_cache.items():
            if abs(kt_seen - kt_val) <= 1.0e-12 * max(kt_seen, kt_val):
                return pt_seen

        t_pt = time.perf_counter()
        eval_counter += 1
        nf_cur = matsubara_count_for_cutoff(
            kt_val,
            omega_cut_target,
            n_min=n_freq_min,
            n_max=n_freq_max,
            even_only=True,
        )
        om_actual = (2.0 * float(nf_cur) - 1.0) * math.pi * kt_val
        if nf_cur >= int(n_freq_max) and om_actual < 0.9 * omega_cut_target and not any("n_freq_max" in w for w in warnings_list):
            warnings_list.append(
                f"Matsubara count hit n_freq_max={n_freq_max} at kT={kt_val:.4g} "
                f"(actual cutoff {om_actual:.3g} < target {omega_cut_target:.3g})."
            )
        if (
            nf_cur <= int(n_freq_min)
            and om_actual > omega_cut_target + 4.0 * math.pi * kt_val + 1.0e-9
            and not any("n_freq_min" in w for w in warnings_list)
        ):
            warnings_list.append(
                f"Matsubara count hit n_freq_min={n_freq_min} at kT={kt_val:.4g} "
                f"(actual omega_cutoff {om_actual:.3g} > requested {omega_cut_target:.3g}); "
                "lower n_freq_min to honor a smaller cutoff."
            )

        prev_kt, prev_flex, prev_gap = _nearest_warm(kt_val)

        if slv == "eliashberg":
            if str(hf_mode).strip().lower() != "none":
                raise ValueError(
                    f"hf_mode={hf_mode!r} is not supported for solver='eliashberg' "
                    "(Fermi-surface Eliashberg does not include Hartree-Fock self-energy; use solver='flex')."
                )
            if not any("Fermi-surface-only" in w for w in warnings_list):
                warnings_list.append(
                    "solver='eliashberg' uses the Fermi-surface-only Eliashberg approximation "
                    "(off-FS band dispersion and Hartree-Fock shifts are neglected; cross-check with solver='flex')."
                )
            try:
                ns_cur = normal_state(
                    wtb,
                    nk=nk_2d,
                    kT=kt_val,
                    density=density,
                    mu=mu if density is None else None,
                    shift_fermi=shift_fermi,
                )
                el_out = run_linearized_eliashberg(
                    ns_cur,
                    kernel,
                    n_matsubara=nf_cur,
                    nk_fs=nk_fs,
                    channel=ch,
                    include_z=include_z,
                    n_eig=gap_n_eig,
                    method="lanczos",
                    max_iter=int(gap_max_iter),
                    tol=float(gap_tol),
                    seed=int(seed),
                    dynamic_method=dynamic_method,
                    classify=True,
                    initial_gap=prev_gap if isinstance(prev_gap, EliashbergSolution) else None,
                    initial_gap_kT=prev_kt,
                    warm_start_noise=warm_start_noise,
                    max_chunk_bytes=max_chunk_bytes,
                    solve_comparison_variants=False,
                    use_cpp=use_cpp,
                    filon_tol=filon_tol,
                )
            except FluctuationPairingRefusal as exc:
                reason = str(exc.structured.get("reason", "refused"))
                if reason in ("stoner_unstable", "negative_mass_renormalization"):
                    pt_u = PairingInstabilityPoint(
                        kT=kt_val,
                        temperature_K=_kt_to_kelvin(kt_val, energy_unit),
                        n_freq=nf_cur,
                        omega_cutoff=om_actual,
                        stable=False,
                        refusal_reason=reason,
                        alpha_spin=float(exc.structured.get("alpha_spin", 1.0)),
                        alpha_charge=float(exc.structured.get("alpha_charge", 0.0)),
                        alpha_spin_bare=float(exc.structured.get("alpha_spin", 1.0)),
                        leading_eigenvalue=None,
                        leading_irrep=None,
                        is_s_plus_minus=None,
                        flex_iterations=0,
                        gap_iterations=0,
                        warm_started_sigma=False,
                        warm_started_gap=False,
                        n_stream_chunks=1,
                        elapsed_s=time.perf_counter() - t_pt,
                    )
                    eval_cache[kt_val] = pt_u
                    return pt_u
                raise

            sol_e: EliashbergSolution = el_out["solution"]
            for w_el in el_out.get("warnings", ()):
                ws = str(w_el)
                if ("nk_fs" in ws or "mesh" in ws.lower()) and not any("nk_fs" in w for w in warnings_list):
                    warnings_list.append(ws)
            eigs_e = np.asarray(sol_e.eigenvalues, dtype=np.float64)
            res_e = np.asarray(sol_e.residuals, dtype=np.float64)
            scale_e = max(float(np.max(np.abs(eigs_e))) if eigs_e.size > 0 else 0.0, 1.0e-300)
            gap_conv = bool(res_e.size == 0 or float(res_e[0]) <= max(float(gap_tol), 1.0e-6) * scale_e)
            if not gap_conv:
                warnings_list.append(
                    f"Eliashberg gap eigensolver did not converge within gap_max_iter={gap_max_iter} "
                    f"at kT={kt_val:.4g} (residual={float(res_e[0]):.3e})."
                )
            lam_val, irrep_lbl, spm_flag = _pick_eigenvalue_and_label(
                el_out.get("classification", []),
                el_out.get("eigenvalues", []),
            )
            if target_irrep is not None and lam_val is None:
                n_eig_retry = max(int(gap_n_eig) * 3, 12)
                if n_eig_retry > int(gap_n_eig):
                    try:
                        el_retry = run_linearized_eliashberg(
                            ns_cur,
                            kernel,
                            n_matsubara=nf_cur,
                            nk_fs=nk_fs,
                            channel=ch,
                            include_z=include_z,
                            n_eig=n_eig_retry,
                            method="lanczos",
                            dynamic_method=dynamic_method,
                            classify=True,
                            initial_gap=None,
                            initial_gap_kT=None,
                            warm_start_noise=warm_start_noise,
                            max_chunk_bytes=max_chunk_bytes,
                            solve_comparison_variants=False,
                            use_cpp=use_cpp,
                            filon_tol=filon_tol,
                        )
                        sol_e = el_retry["solution"]
                        lam_val, irrep_lbl, spm_flag = _pick_eigenvalue_and_label(
                            el_retry.get("classification", []),
                            el_retry.get("eigenvalues", []),
                        )
                    except FluctuationPairingRefusal:
                        pass
            warm_bank.append((math.log(kt_val), kt_val, None, sol_e))
            refusal_irrep = ""
            if target_irrep is not None and lam_val is None:
                refusal_irrep = "target_irrep_not_found"
                warnings_list.append(
                    f"Target irrep {target_irrep!r} was not found among computed even-frequency gap modes at kT={kt_val:.4g}."
                )
            elif not gap_conv:
                refusal_irrep = "gap_not_converged"
            gap_res_e = float(res_e[0]) if res_e.size > 0 else 0.0
            pt_ok = PairingInstabilityPoint(
                kT=kt_val,
                temperature_K=_kt_to_kelvin(kt_val, energy_unit),
                n_freq=nf_cur,
                omega_cutoff=om_actual,
                stable=True,
                refusal_reason=refusal_irrep,
                alpha_spin=float(el_out["alpha_spin"]),
                alpha_charge=float(el_out["alpha_charge"]),
                alpha_spin_bare=float(el_out["alpha_spin"]),
                leading_eigenvalue=lam_val,
                leading_irrep=irrep_lbl,
                is_s_plus_minus=spm_flag,
                flex_iterations=0,
                gap_iterations=int(sol_e.iterations),
                warm_started_sigma=False,
                warm_started_gap=bool(sol_e.warm_started),
                n_stream_chunks=int(el_out["dynamic_audit"].get("n_chunks", 1)),
                elapsed_s=time.perf_counter() - t_pt,
                converged=gap_conv,
                gap_residual=gap_res_e,
            )
            eval_cache[kt_val] = pt_ok
            return pt_ok

        # solver == "flex"
        prev_state = prev_flex if (warm_start and prev_flex is not None and prev_flex.converged) else None
        had_warm_seed = prev_state is not None
        hf_res: FlexHartreeFockResult | None = None

        try:
            if hf_md == "none":
                init_sig = None
                init_mu = None
                if isinstance(prev_state, FlexResult):
                    init_sig = interpolate_flex_sigma_matsubara(
                        prev_state,
                        target_kT=kt_val,
                        target_n_freq=nf_cur,
                    )
                    init_mu = float(prev_state.mu)
                fr = run_flex(
                    wtb,
                    kernel,
                    kT=kt_val,
                    density=float(density),  # type: ignore[arg-type]
                    nk=nk_tup,
                    n_freq=nf_cur,
                    mixing=flex_mixing,
                    tol=flex_tol,
                    max_iter=flex_max_iter,
                    diis_history=flex_diis_history,
                    initial_sigma=init_sig,
                    initial_mu=init_mu,
                    shift_fermi=shift_fermi,
                    use_cpp=use_cpp,
                )
                wtb_for_fs = wtb
                state_conv = bool(fr.converged)
                state_iters = int(fr.iterations)
                state_warm = bool(fr.warm_started)
            else:
                hf_res = None
                if prev_state is not None:
                    try:
                        hf_try = run_flex_hartree_fock(
                            wtb,
                            kernel,
                            kT=kt_val,
                            density=float(density),  # type: ignore[arg-type]
                            mode=hf_md,
                            dynamic=True,
                            hf_mixing=hf_mixing,
                            hf_tol=hf_tol,
                            hf_max_iter=hf_max_iter,
                            warm_from=prev_state,
                            nk=nk_tup,
                            n_freq=nf_cur,
                            mixing=flex_mixing,
                            tol=flex_tol,
                            max_iter=flex_max_iter,
                            diis_history=flex_diis_history,
                            shift_fermi=shift_fermi,
                            use_cpp=use_cpp,
                        )
                        if hf_try.converged:
                            hf_res = hf_try
                    except FluctuationPairingRefusal:
                        hf_res = None
                if hf_res is None:
                    hf_res = run_flex_hartree_fock(
                        wtb,
                        kernel,
                        kT=kt_val,
                        density=float(density),  # type: ignore[arg-type]
                        mode=hf_md,
                        dynamic=True,
                        hf_mixing=hf_mixing,
                        hf_tol=hf_tol,
                        hf_max_iter=hf_max_iter,
                        nk=nk_tup,
                        n_freq=nf_cur,
                        mixing=flex_mixing,
                        tol=flex_tol,
                        max_iter=flex_max_iter,
                        diis_history=flex_diis_history,
                        shift_fermi=shift_fermi,
                        use_cpp=use_cpp,
                    )
                fr = hf_res.flex
                wtb_for_fs = hf_res.wtb_effective
                state_conv = bool(hf_res.converged and fr.converged)
                state_iters = int(hf_res.iterations)
                state_warm = bool(hf_res.warm_started)

            if not state_conv:
                warnings_list.append(f"FLEX normal state did not reach tol={flex_tol} at kT={kt_val:.4g}.")
                pt_nc = PairingInstabilityPoint(
                    kT=kt_val,
                    temperature_K=_kt_to_kelvin(kt_val, energy_unit),
                    n_freq=nf_cur,
                    omega_cutoff=om_actual,
                    stable=False,
                    refusal_reason="normal_state_not_converged",
                    alpha_spin=float(fr.alpha_spin),
                    alpha_charge=float(fr.alpha_charge),
                    alpha_spin_bare=float(fr.alpha_spin_bare),
                    leading_eigenvalue=None,
                    leading_irrep=None,
                    is_s_plus_minus=None,
                    flex_iterations=state_iters,
                    gap_iterations=0,
                    warm_started_sigma=state_warm,
                    warm_started_gap=False,
                    n_stream_chunks=1,
                    elapsed_s=time.perf_counter() - t_pt,
                    converged=False,
                )
                eval_cache[kt_val] = pt_nc
                return pt_nc
            if fr.alpha_spin >= 1.0 or fr.alpha_charge >= 1.0:
                raise FluctuationPairingRefusal(
                    "Dressed FLEX state reached Stoner boundary.",
                    {"reason": "stoner_unstable", "alpha_spin": fr.alpha_spin, "alpha_charge": fr.alpha_charge},
                )
            ns_2d = (
                normal_state(wtb_for_fs, nk=nk_2d, kT=kt_val, density=density, shift_fermi=shift_fermi)
                if len(nk_tup) == 2
                else None
            )
            g_out = run_flex_gap(
                fr,
                ns=ns_2d,
                channel=ch,
                vertices=("dynamic",),
                n_eig=gap_n_eig,
                max_iter=gap_max_iter,
                tol=gap_tol,
                nk_fs=nk_fs,
                seed=int(seed) + eval_counter,
                initial_gap=prev_gap if isinstance(prev_gap, FlexGapSolution) else None,
                initial_gap_kT=prev_kt,
                warm_start_noise=warm_start_noise,
                use_cpp=use_cpp,
            )
        except FluctuationPairingRefusal as exc:
            reason = str(exc.structured.get("reason", "refused"))
            if reason in ("stoner_unstable", "flex_stoner_unstable", "normal_state_not_converged"):
                if reason == "normal_state_not_converged":
                    warnings_list.append(f"FLEX normal state did not reach tol={flex_tol} at kT={kt_val:.4g}.")
                pt_u = PairingInstabilityPoint(
                    kT=kt_val,
                    temperature_K=_kt_to_kelvin(kt_val, energy_unit),
                    n_freq=nf_cur,
                    omega_cutoff=om_actual,
                    stable=False,
                    refusal_reason=reason,
                    alpha_spin=float(exc.structured.get("alpha_spin", 1.0)),
                    alpha_charge=float(exc.structured.get("alpha_charge", 0.0)),
                    alpha_spin_bare=float(exc.structured.get("alpha_spin", 1.0)),
                    leading_eigenvalue=None,
                    leading_irrep=None,
                    is_s_plus_minus=None,
                    flex_iterations=0,
                    gap_iterations=0,
                    warm_started_sigma=had_warm_seed,
                    warm_started_gap=False,
                    n_stream_chunks=1,
                    elapsed_s=time.perf_counter() - t_pt,
                    converged=(reason != "normal_state_not_converged"),
                )
                eval_cache[kt_val] = pt_u
                return pt_u
            raise

        gap_iter_used = int(gap_max_iter)
        # More iterations only as far as the Arnoldi basis fits the memory limit of the gap solver (4 GB).
        n_state = int(np.prod(fr.state.h_k.shape)) + int(np.prod(fr.green.shape))
        gap_iter_fit = int((4.0e9 - 96.0 * float(np.prod(fr.green.shape))) / (16.0 * n_state)) - 5
        gap_iter_more = min(max(8 * int(gap_max_iter), 300), gap_iter_fit)
        if auto_iter and gap_iter_more > int(gap_max_iter) and not g_out["solutions"]["dynamic"]["converged"]:
            try:
                g_out = run_flex_gap(
                    fr,
                    ns=ns_2d,
                    channel=ch,
                    vertices=("dynamic",),
                    n_eig=gap_n_eig,
                    max_iter=gap_iter_more,
                    tol=gap_tol,
                    nk_fs=nk_fs,
                    seed=int(seed) + eval_counter,
                    warm_start_noise=warm_start_noise,
                    use_cpp=use_cpp,
                )
                gap_iter_used = gap_iter_more
            except FluctuationPairingRefusal:
                pass  # keep the unconverged result of the first solve

        dyn_entry = g_out["solutions"]["dynamic"]
        gsol: FlexGapSolution = dyn_entry["solution"]
        lam_val, irrep_lbl, spm_flag = _pick_eigenvalue_and_label(
            dyn_entry.get("classification", []),
            dyn_entry.get("eigenvalues", []),
            lead_fs_even=dyn_entry.get("leading_fermi_surface_even"),
        )
        if target_irrep is not None and lam_val is None:
            n_eig_retry = max(int(gap_n_eig) * 3, 12)
            retry_max_iter = min(max(int(gap_max_iter) * 8, 300), max(int(gap_max_iter), gap_iter_fit))
            if n_eig_retry > int(gap_n_eig):
                try:
                    g_retry = run_flex_gap(
                        fr,
                        ns=ns_2d,
                        channel=ch,
                        vertices=("dynamic",),
                        n_eig=n_eig_retry,
                        max_iter=retry_max_iter,
                        tol=gap_tol,
                        nk_fs=nk_fs,
                        seed=int(seed) + eval_counter + 1009,
                        initial_gap=None,
                        initial_gap_kT=None,
                        warm_start_noise=warm_start_noise,
                        use_cpp=use_cpp,
                    )
                    dyn_retry = g_retry["solutions"]["dynamic"]
                    gsol = dyn_retry["solution"]
                    gap_iter_used = retry_max_iter
                    lam_val, irrep_lbl, spm_flag = _pick_eigenvalue_and_label(
                        dyn_retry.get("classification", []),
                        dyn_retry.get("eigenvalues", []),
                        lead_fs_even=dyn_retry.get("leading_fermi_surface_even"),
                    )
                except FluctuationPairingRefusal:
                    pass
        if not gsol.converged:
            warnings_list.append(
                f"FLEX gap eigensolver did not converge within max_iter={gap_iter_used} at kT={kt_val:.4g}."
            )
        if state_conv:
            warm_bank.append((math.log(kt_val), kt_val, hf_res if hf_res is not None else fr, gsol if gsol.converged else prev_gap))
        if not state_conv:
            warnings_list.append(f"FLEX normal state did not reach tol={flex_tol} at kT={kt_val:.4g}.")
        refusal_irrep = ""
        if target_irrep is not None and lam_val is None:
            refusal_irrep = "target_irrep_not_found"
            warnings_list.append(
                f"Target irrep {target_irrep!r} was not found among computed even-frequency gap modes at kT={kt_val:.4g}."
            )
        elif not gsol.converged:
            refusal_irrep = "gap_not_converged"
        gap_res_f = float(gsol.residuals[0]) if gsol.residuals.size > 0 else 0.0

        pt_ok = PairingInstabilityPoint(
            kT=kt_val,
            temperature_K=_kt_to_kelvin(kt_val, energy_unit),
            n_freq=nf_cur,
            omega_cutoff=om_actual,
            stable=True,
            refusal_reason=refusal_irrep,
            alpha_spin=float(fr.alpha_spin),
            alpha_charge=float(fr.alpha_charge),
            alpha_spin_bare=float(fr.alpha_spin_bare),
            leading_eigenvalue=lam_val,
            leading_irrep=irrep_lbl,
            is_s_plus_minus=spm_flag,
            flex_iterations=state_iters,
            gap_iterations=int(gsol.iterations),
            warm_started_sigma=state_warm,
            warm_started_gap=bool(gsol.warm_started),
            n_stream_chunks=1,
            elapsed_s=time.perf_counter() - t_pt,
            converged=bool(state_conv and gsol.converged),
            gap_residual=gap_res_f,
        )
        eval_cache[kt_val] = pt_ok
        return pt_ok

    def _is_valid_gap_point(p: PairingInstabilityPoint) -> bool:
        return bool(p.stable and p.converged and p.leading_eigenvalue is not None)

    def _finalize(
        status: str,
        *,
        kt_sol: float | None = None,
        eig_sol: float | None = None,
        bracket: Tuple[float, float] | None = None,
        stoner_bracket: Tuple[float, float] | None = None,
        irrep_sol: str | None = None,
        spm_sol: bool | None = None,
    ) -> PairingInstabilitySearchResult:
        pts_sorted = tuple(sorted(eval_cache.values(), key=lambda p: p.kT, reverse=True))
        stable_pts = [p for p in pts_sorted if _is_valid_gap_point(p)]
        if stable_pts:
            best_p = max(stable_pts, key=lambda p: float(p.leading_eigenvalue or -1.0e300))
            max_lam = float(best_p.leading_eigenvalue or 0.0)
            kt_max_lam: float | None = float(best_p.kT)
            lead_irr = irrep_sol if irrep_sol is not None else best_p.leading_irrep
            lead_spm = spm_sol if spm_sol is not None else best_p.is_s_plus_minus
        else:
            max_lam = float("nan")
            kt_max_lam = None
            lead_irr = irrep_sol
            lead_spm = spm_sol

        return PairingInstabilitySearchResult(
            status=status,
            solver=slv,
            channel=ch,
            target_eigenvalue=targ,
            target_irrep=target_irrep,
            approximation_instability_kT=kt_sol,
            approximation_instability_temperature_K=(None if kt_sol is None else _kt_to_kelvin(kt_sol, energy_unit)),
            eigenvalue_at_solution=eig_sol,
            bracket_kT=bracket,
            stoner_boundary_bracket_kT=stoner_bracket,
            omega_cutoff_target=omega_cut_target,
            max_eigenvalue_observed=max_lam,
            kT_at_max_eigenvalue=kt_max_lam,
            leading_irrep=lead_irr,
            is_s_plus_minus=lead_spm,
            num_evaluations=len(pts_sorted),
            points=pts_sorted,
            elapsed_s=time.perf_counter() - t0_all,
            warnings=tuple(warnings_list),
            tc_claim_refused=True,
        )

    _STONER_REASONS = ("stoner_unstable", "flex_stoner_unstable", "negative_mass_renormalization")

    def _failure_status(reason: str) -> str:
        if reason == "target_irrep_not_found":
            return "target_irrep_not_found"
        if reason == "normal_state_not_converged":
            return "normal_state_not_converged"
        if reason == "gap_not_converged":
            return "gap_not_converged"
        return "stoner_instability_first"

    # Stage 1: Geometric downward coarse scan from kT_max -> kT_min (stops immediately upon bracketing!)
    coarse_kts = np.geomspace(kt_hi_bound, kt_lo_bound, max(2, int(n_coarse_steps)))
    pt_hi = _eval_point(float(coarse_kts[0]))
    if not _is_valid_gap_point(pt_hi):
        fail_status = _failure_status(pt_hi.refusal_reason or ("gap_not_converged" if not pt_hi.converged else ""))
        return _finalize(
            fail_status,
            stoner_bracket=(pt_hi.kT, pt_hi.kT) if fail_status == "stoner_instability_first" else None,
        )
    assert pt_hi.leading_eigenvalue is not None
    if pt_hi.leading_eigenvalue >= targ - float(lambda_abs_tol):
        if abs(pt_hi.leading_eigenvalue - targ) <= float(lambda_abs_tol):
            return _finalize(
                "instability_found",
                kt_sol=pt_hi.kT,
                eig_sol=pt_hi.leading_eigenvalue,
                bracket=(pt_hi.kT, pt_hi.kT),
                irrep_sol=pt_hi.leading_irrep,
                spm_sol=pt_hi.is_s_plus_minus,
            )
        return _finalize(
            "already_above_threshold_at_kT_max",
            irrep_sol=pt_hi.leading_irrep,
            spm_sol=pt_hi.is_s_plus_minus,
        )

    bracket_lo_pt: PairingInstabilityPoint | None = None
    bracket_hi_pt: PairingInstabilityPoint = pt_hi

    for kt_c in coarse_kts[1:]:
        pt_c = _eval_point(float(kt_c))
        if not _is_valid_gap_point(pt_c):
            # Probe between `(pt_c.kT, bracket_hi_pt.kT [stable, lam < targ])` in ln(kT)
            # so a valid `lambda >= targ` crossing just above the boundary is not missed,
            # while tracking genuine Stoner points separately from unconverged/missing-irrep points.
            u_un = math.log(pt_c.kT)
            u_st = math.log(bracket_hi_pt.kT)
            last_stoner_u: float | None = u_un if pt_c.refusal_reason in _STONER_REASONS else None
            last_fail_reason = pt_c.refusal_reason or ("gap_not_converged" if not pt_c.converged else "")
            found_paramag_crossing = False
            for _ in range(max(0, int(stoner_probe_steps))):
                u_mid = 0.5 * (u_un + u_st)
                pt_m = _eval_point(math.exp(u_mid))
                if not _is_valid_gap_point(pt_m):
                    u_un = u_mid
                    if pt_m.refusal_reason in _STONER_REASONS:
                        last_stoner_u = u_mid
                    last_fail_reason = pt_m.refusal_reason or ("gap_not_converged" if not pt_m.converged else "")
                else:
                    assert pt_m.leading_eigenvalue is not None
                    if pt_m.leading_eigenvalue >= targ:
                        bracket_lo_pt = pt_m
                        found_paramag_crossing = True
                        break
                    bracket_hi_pt = pt_m
                    u_st = u_mid
            if found_paramag_crossing:
                break
            if last_stoner_u is not None:
                return _finalize(
                    "stoner_instability_first",
                    stoner_bracket=(math.exp(last_stoner_u), math.exp(u_st)),
                )
            return _finalize(_failure_status(last_fail_reason), stoner_bracket=None)

        assert pt_c.leading_eigenvalue is not None
        if pt_c.leading_eigenvalue >= targ:
            bracket_lo_pt = pt_c
            break
        bracket_hi_pt = pt_c

    if bracket_lo_pt is None:
        return _finalize("below_threshold_at_kT_min")

    # Stage 2: Safeguarded Illinois-secant root refinement in `u = ln(kT)` (where Cooper log is linear!)
    assert bracket_lo_pt.leading_eigenvalue is not None and bracket_hi_pt.leading_eigenvalue is not None
    pt_lo = bracket_lo_pt
    pt_up = bracket_hi_pt
    u_lo = math.log(pt_lo.kT)
    u_up = math.log(pt_up.kT)
    f_lo = float(pt_lo.leading_eigenvalue) - targ  # >= 0
    f_up = float(pt_up.leading_eigenvalue) - targ  # <= 0
    w_lo = 1.0
    w_up = 1.0
    last_side = 0

    for _ in range(max(0, int(max_root_evals))):
        if abs(f_lo) <= float(lambda_abs_tol):
            return _finalize(
                "instability_found",
                kt_sol=pt_lo.kT,
                eig_sol=pt_lo.leading_eigenvalue,
                bracket=(pt_lo.kT, pt_up.kT),
                irrep_sol=pt_lo.leading_irrep,
                spm_sol=pt_lo.is_s_plus_minus,
            )
        if abs(f_up) <= float(lambda_abs_tol):
            return _finalize(
                "instability_found",
                kt_sol=pt_up.kT,
                eig_sol=pt_up.leading_eigenvalue,
                bracket=(pt_lo.kT, pt_up.kT),
                irrep_sol=pt_up.leading_irrep,
                spm_sol=pt_up.is_s_plus_minus,
            )
        rel_span = (pt_up.kT - pt_lo.kT) / max(0.5 * (pt_up.kT + pt_lo.kT), 1.0e-300)
        if rel_span <= float(kt_rel_tol):
            break

        # Illinois-weighted secant step safeguarded inside `[u_lo + 0.12*du, u_up - 0.12*du]`
        du = u_up - u_lo
        af_lo = w_lo * abs(f_lo)
        af_up = w_up * abs(f_up)
        if af_lo + af_up > 1.0e-300:
            u_sec = (u_lo * af_up + u_up * af_lo) / (af_lo + af_up)
        else:
            u_sec = 0.5 * (u_lo + u_up)
        pad = 0.12 * du
        u_try = min(u_up - pad, max(u_lo + pad, u_sec))
        pt_try = _eval_point(math.exp(u_try))

        if not _is_valid_gap_point(pt_try):
            # Never overwrite a verified converged bracket endpoint with an unconverged/unstable
            # trial or a fabricated eigenvalue; probe interior points toward u_up instead.
            recovered = False
            u_alt = u_try
            for _ in range(3):
                u_alt = 0.5 * (u_alt + u_up)
                pt_alt = _eval_point(math.exp(u_alt))
                if _is_valid_gap_point(pt_alt):
                    u_try = u_alt
                    pt_try = pt_alt
                    recovered = True
                    break
            if not recovered:
                warnings_list.append(
                    f"Stage 2 refinement at kT={math.exp(u_try):.4g} failed ({pt_try.refusal_reason or 'unstable'}); "
                    f"returning verified converged bracket [{pt_lo.kT:.4g}, {pt_up.kT:.4g}]."
                )
                rel_span_fail = (pt_up.kT - pt_lo.kT) / max(0.5 * (pt_up.kT + pt_lo.kT), 1.0e-300)
                if rel_span_fail > float(kt_rel_tol):
                    closer_fail = pt_lo if abs(f_lo) <= abs(f_up) else pt_up
                    return _finalize(
                        "refinement_not_converged",
                        kt_sol=None,
                        eig_sol=None,
                        bracket=(pt_lo.kT, pt_up.kT),
                        irrep_sol=closer_fail.leading_irrep,
                        spm_sol=closer_fail.is_s_plus_minus,
                    )
                break

        f_try = float(pt_try.leading_eigenvalue) - targ
        if abs(f_try) <= float(lambda_abs_tol):
            return _finalize(
                "instability_found",
                kt_sol=pt_try.kT,
                eig_sol=pt_try.leading_eigenvalue,
                bracket=(pt_lo.kT, pt_up.kT),
                irrep_sol=pt_try.leading_irrep,
                spm_sol=pt_try.is_s_plus_minus,
            )
        if f_try > 0.0:
            pt_lo = pt_try
            u_lo = u_try
            f_lo = f_try
            w_lo = 1.0
            if last_side == -1:
                w_up *= 0.5
            last_side = -1
        else:
            pt_up = pt_try
            u_up = u_try
            f_up = f_try
            w_up = 1.0
            if last_side == +1:
                w_lo *= 0.5
            last_side = +1

    # Final log-temperature secant interpolation across tight bracket `[pt_lo, pt_up]`
    denom = abs(f_lo) + abs(f_up)
    u_best = (u_lo * abs(f_up) + u_up * abs(f_lo)) / denom if denom > 1.0e-300 else 0.5 * (u_lo + u_up)
    kt_best = math.exp(u_best)
    closer = pt_lo if abs(f_lo) <= abs(f_up) else pt_up
    eig_interp = targ + (f_lo * abs(f_up) + f_up * abs(f_lo)) / max(denom, 1.0e-300)
    return _finalize(
        "instability_found",
        kt_sol=kt_best,
        eig_sol=eig_interp,
        bracket=(pt_lo.kT, pt_up.kT),
        irrep_sol=closer.leading_irrep,
        spm_sol=closer.is_s_plus_minus,
    )


@dataclass(frozen=True)
class FlexTemperatureSweepPoint:
    """Single temperature point from `run_flex_temperature_sweep`."""

    kT: float
    temperature_K: float | None
    n_freq: int
    omega_cutoff: float
    stable: bool
    converged: bool
    refusal_reason: str
    mu: float
    alpha_spin: float
    alpha_charge: float
    alpha_spin_bare: float
    orbital_occupations: Tuple[float, ...]
    leading_eigenvalue: float | None
    leading_irrep: str | None
    is_s_plus_minus: bool | None
    gap_converged: bool
    flex_iterations: int
    gap_iterations: int
    warm_started_sigma: bool
    warm_started_gap: bool
    elapsed_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kT": float(self.kT),
            "temperature_K": None if self.temperature_K is None else float(self.temperature_K),
            "n_freq": int(self.n_freq),
            "omega_cutoff": float(self.omega_cutoff),
            "stable": bool(self.stable),
            "converged": bool(self.converged),
            "refusal_reason": str(self.refusal_reason),
            "mu": float(self.mu),
            "alpha_spin": float(self.alpha_spin),
            "alpha_charge": float(self.alpha_charge),
            "alpha_spin_bare": float(self.alpha_spin_bare),
            "orbital_occupations": [float(x) for x in self.orbital_occupations],
            "leading_eigenvalue": None if self.leading_eigenvalue is None else float(self.leading_eigenvalue),
            "leading_irrep": self.leading_irrep,
            "is_s_plus_minus": self.is_s_plus_minus,
            "gap_converged": bool(self.gap_converged),
            "flex_iterations": int(self.flex_iterations),
            "gap_iterations": int(self.gap_iterations),
            "warm_started_sigma": bool(self.warm_started_sigma),
            "warm_started_gap": bool(self.warm_started_gap),
            "elapsed_s": float(self.elapsed_s),
        }


@dataclass(frozen=True)
class FlexTemperatureSweepResult:
    """Result of fixed-cutoff warm-started FLEX / FLEX+HF temperature continuation."""

    hf_mode: str
    channel: str
    vertex: str
    nk: Tuple[int, ...]
    omega_cutoff_target: float | None
    points: Tuple[FlexTemperatureSweepPoint, ...]
    neg_dlambda_dln_kT: float | None
    total_flex_iterations: int
    total_gap_iterations: int
    elapsed_s: float
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    tc_claim_refused: bool = True
    scope: str = (
        "Fixed-cutoff warm-started FLEX / FLEX+HF temperature continuation and linearized pairing "
        "eigenvalue sweep; omits vertex corrections and 2D/quasi-2D phase fluctuations and is NOT a material T_c prediction."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hf_mode": self.hf_mode,
            "channel": self.channel,
            "vertex": self.vertex,
            "nk": [int(x) for x in self.nk],
            "omega_cutoff_target": None if self.omega_cutoff_target is None else float(self.omega_cutoff_target),
            "points": [p.to_dict() for p in self.points],
            "neg_dlambda_dln_kT": None if self.neg_dlambda_dln_kT is None else float(self.neg_dlambda_dln_kT),
            "total_flex_iterations": int(self.total_flex_iterations),
            "total_gap_iterations": int(self.total_gap_iterations),
            "elapsed_s": float(self.elapsed_s),
            "warnings": list(self.warnings),
            "tc_claim_refused": bool(self.tc_claim_refused),
            "scope": self.scope,
        }


def run_flex_temperature_sweep(
    wtb: WannierTightBinding,
    kernel: InteractionKernel,
    temperatures_kT: Sequence[float],
    *,
    density: float,
    nk: int | Sequence[int] = 24,
    n_freqs: Sequence[int] | None = None,
    omega_cutoff: float | None = None,
    n_freq_ref: int = 64,
    n_freq_min: int = 24,
    n_freq_max: int = 512,
    hf_mode: str = "none",
    hf_mixing: float = 0.5,
    hf_tol: float = 1.0e-5,
    hf_max_iter: int = 60,
    solve_gap: bool = True,
    channel: str = "singlet",
    vertex: str = "dynamic",
    gap_n_eig: int = 4,
    gap_max_iter: int = 60,
    gap_tol: float = 1.0e-6,
    nk_fs: int = 20,
    target_irrep: str | None = None,
    warm_start: bool = True,
    warm_start_noise: float = 0.03,
    sort_descending: bool = True,
    stop_on_instability: bool = False,
    flex_mixing: float = 0.5,
    flex_tol: float = 1.0e-5,
    flex_max_iter: int = 180,
    flex_diis_history: int = 5,
    energy_unit: str | None = None,
    shift_fermi: bool = True,
    max_bytes: float = 4.0e9,
    seed: int = 0,
    use_cpp: bool = True,
) -> FlexTemperatureSweepResult:
    """
    Evaluates self-consistent FLEX (or FLEX+HF when `hf_mode` is `'relative'` or `'full'`) and
    optionally the linearized pairing eigenvalue across an explicit temperature grid `temperatures_kT`.

    Scales `n_freq(kT)` automatically to keep a constant physical Matsubara energy cutoff `omega_cutoff`
    (unless explicit `n_freqs` are passed), warm-starting `(Sigma(k, i w_n), Sigma^HF, mu, Delta(k, i w_n))`
    across changing `(kT, n_freq)` grids with automatic cold-start fallback if a warm step hits a
    transient Stoner refusal or fails to converge.
    """
    t0_all = time.perf_counter()
    kts = [float(t) for t in temperatures_kT]
    if not kts or any(t <= 0.0 for t in kts):
        raise ValueError("temperatures_kT must be a non-empty sequence of strictly positive values.")
    hf_md = str(hf_mode).strip().lower()
    if hf_md not in ("none", "relative", "full"):
        raise ValueError("hf_mode must be 'none', 'relative', or 'full'.")
    ch = str(channel).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    vtx = str(vertex).strip().lower()
    if vtx not in ("dynamic", "static", "bare"):
        raise ValueError("vertex must be 'dynamic', 'static', or 'bare'.")
    _ = _kt_to_kelvin(kts[0], energy_unit)  # validate energy_unit upfront

    nf_list: List[int] | None = None
    if n_freqs is not None:
        nf_list = [int(n) for n in n_freqs]
        if len(nf_list) != len(kts) or any(n < 2 for n in nf_list):
            raise ValueError("n_freqs must match the length of temperatures_kT with all entries >= 2.")

    nk_tup = _normalize_nk(nk)
    nk_2d: Tuple[int, int] = (nk_tup[0], nk_tup[1])

    if nf_list is not None:
        _validate_flex_state_inputs(wtb, kT=max(kts), density=float(density), n_freq=min(nf_list))
        schedule = list(zip(kts, nf_list))
        if sort_descending:
            schedule.sort(key=lambda pair: pair[0], reverse=True)
        omega_cut_target: float | None = None
    else:
        kt_order = sorted(kts, reverse=True) if sort_descending else list(kts)
        kt_hi = max(kt_order)
        _validate_flex_state_inputs(wtb, kT=kt_hi, density=float(density), n_freq=max(1, int(n_freq_ref)))
        hk_ref = _bloch_on_mesh(wtb, nk_tup, shift_fermi=shift_fermi)
        eigs_ref = np.linalg.eigvalsh(hk_ref)
        bandwidth = float(np.max(eigs_ref) - np.min(eigs_ref))
        omega_cut_target = (
            float(omega_cutoff)
            if omega_cutoff is not None
            else max(2.5 * bandwidth, (2.0 * float(n_freq_ref) - 1.0) * math.pi * kt_hi)
        )
        schedule = [
            (
                kt_val,
                matsubara_count_for_cutoff(
                    kt_val,
                    omega_cut_target,
                    n_min=n_freq_min,
                    n_max=n_freq_max,
                    even_only=True,
                ),
            )
            for kt_val in kt_order
        ]

    def _pick_gap_label(
        cls_list: Sequence[Dict[str, Any]],
        fallback_eigs: Sequence[float],
        lead_fs_even: Dict[str, Any] | None = None,
    ) -> Tuple[float | None, str | None, bool | None]:
        if target_irrep is not None:
            want = str(target_irrep).strip()
            for item in cls_list:
                if item.get("irrep") == want and float(item.get("frequency_parity", 1.0)) > 0.0:
                    return float(item["eigenvalue"]), str(item["irrep"]), item.get("is_s_plus_minus")
            return None, None, None
        if lead_fs_even is not None:
            return (
                float(lead_fs_even["eigenvalue"]),
                str(lead_fs_even["irrep"]),
                lead_fs_even.get("is_s_plus_minus"),
            )
        if cls_list and cls_list[0].get("irrep") != "no_fermi_surface_gap":
            c0 = cls_list[0]
            return float(c0["eigenvalue"]), str(c0["irrep"]), c0.get("is_s_plus_minus")
        if fallback_eigs:
            return float(fallback_eigs[0]), None, None
        return None, None, None

    warnings_list: List[str] = []
    pts_out: List[FlexTemperatureSweepPoint] = []
    prev_state: FlexResult | FlexHartreeFockResult | None = None
    prev_gap: FlexGapSolution | None = None
    prev_kt: float | None = None
    tot_flex_it = 0
    tot_gap_it = 0

    for idx, (kt_val, nf_cur) in enumerate(schedule):
        t_pt = time.perf_counter()
        om_actual = (2.0 * float(nf_cur) - 1.0) * math.pi * kt_val
        if (
            omega_cut_target is not None
            and nf_cur >= int(n_freq_max)
            and om_actual < 0.9 * omega_cut_target
            and not any("n_freq_max" in w for w in warnings_list)
        ):
            warnings_list.append(
                f"Matsubara count hit n_freq_max={n_freq_max} at kT={kt_val:.4g} "
                f"(actual cutoff {om_actual:.3g} < target {omega_cut_target:.3g})."
            )

        use_warm = bool(warm_start and prev_state is not None)
        hf_res: FlexHartreeFockResult | None = None
        fr: FlexResult | None = None
        refusal_reason = ""
        refusal_as = 1.0
        refusal_ac = 0.0

        def _solve_normal(warm_seed: FlexResult | FlexHartreeFockResult | None) -> Tuple[FlexResult, FlexHartreeFockResult | None]:
            if hf_md == "none":
                r_f = run_flex(
                    wtb,
                    kernel,
                    kT=kt_val,
                    density=float(density),
                    nk=nk_tup,
                    n_freq=nf_cur,
                    mixing=flex_mixing,
                    tol=flex_tol,
                    max_iter=flex_max_iter,
                    diis_history=flex_diis_history,
                    initial_sigma=warm_seed if isinstance(warm_seed, FlexResult) else None,
                    shift_fermi=shift_fermi,
                    max_bytes=max_bytes,
                    use_cpp=use_cpp,
                )
                return r_f, None
            r_hf = run_flex_hartree_fock(
                wtb,
                kernel,
                kT=kt_val,
                density=float(density),
                mode=hf_md,
                dynamic=True,
                hf_mixing=hf_mixing,
                hf_tol=hf_tol,
                hf_max_iter=hf_max_iter,
                warm_from=warm_seed,
                nk=nk_tup,
                n_freq=nf_cur,
                mixing=flex_mixing,
                tol=flex_tol,
                max_iter=flex_max_iter,
                diis_history=flex_diis_history,
                shift_fermi=shift_fermi,
                max_bytes=max_bytes,
                use_cpp=use_cpp,
            )
            return r_hf.flex, r_hf

        if use_warm:
            try:
                fr_try, hf_try = _solve_normal(prev_state)
                ok_try = fr_try.converged if hf_try is None else (hf_try.converged and fr_try.converged)
                if ok_try:
                    fr, hf_res = fr_try, hf_try
            except FluctuationPairingRefusal:
                fr, hf_res = None, None

        if fr is None:
            try:
                fr, hf_res = _solve_normal(None)
            except FluctuationPairingRefusal as exc:
                reason = str(exc.structured.get("reason", "refused"))
                if reason in ("stoner_unstable", "flex_stoner_unstable"):
                    refusal_reason = reason
                    refusal_as = float(exc.structured.get("alpha_spin", 1.0))
                    refusal_ac = float(exc.structured.get("alpha_charge", 0.0))
                else:
                    raise

        if fr is None:
            pts_out.append(
                FlexTemperatureSweepPoint(
                    kT=kt_val,
                    temperature_K=_kt_to_kelvin(kt_val, energy_unit),
                    n_freq=nf_cur,
                    omega_cutoff=om_actual,
                    stable=False,
                    converged=False,
                    refusal_reason=refusal_reason,
                    mu=float("nan"),
                    alpha_spin=refusal_as,
                    alpha_charge=refusal_ac,
                    alpha_spin_bare=refusal_as,
                    orbital_occupations=(),
                    leading_eigenvalue=None,
                    leading_irrep=None,
                    is_s_plus_minus=None,
                    gap_converged=False,
                    flex_iterations=0,
                    gap_iterations=0,
                    warm_started_sigma=use_warm,
                    warm_started_gap=False,
                    elapsed_s=time.perf_counter() - t_pt,
                )
            )
            if stop_on_instability:
                break
            continue

        state_conv = bool(fr.converged) if hf_res is None else bool(hf_res.converged and fr.converged)
        state_iters = int(fr.iterations) if hf_res is None else int(hf_res.iterations)
        state_warm = bool(fr.warm_started) if hf_res is None else bool(hf_res.warm_started)
        tot_flex_it += state_iters
        occ_tot = tuple(float(2.0 * x) for x in fr.orbital_occupations_per_spin)
        lam_val: float | None = None
        irrep_lbl: str | None = None
        spm_flag: bool | None = None
        g_conv = False
        g_iters = 0
        g_warm = False
        if not state_conv:
            stable_pt = False
            pt_refusal = "normal_state_not_converged"
            warnings_list.append(f"FLEX normal state did not reach tol={flex_tol} at kT={kt_val:.4g}; gap solve skipped.")
        else:
            stable_pt = bool(fr.alpha_spin < 1.0 and fr.alpha_charge < 1.0)
            pt_refusal = "" if stable_pt else "stoner_unstable"
            if stable_pt and fr.alpha_spin < 0.98 and fr.alpha_charge < 0.98:
                prev_state = hf_res if hf_res is not None else fr

        if solve_gap and stable_pt and state_conv:
            wtb_fs = wtb if hf_res is None else hf_res.wtb_effective
            ns_2d = (
                normal_state(wtb_fs, nk=nk_2d, kT=kt_val, density=float(density), shift_fermi=shift_fermi)
                if len(nk_tup) == 2
                else None
            )
            try:
                g_out = run_flex_gap(
                    fr,
                    ns=ns_2d,
                    channel=ch,
                    vertices=(vtx,),
                    n_eig=gap_n_eig,
                    max_iter=gap_max_iter,
                    tol=gap_tol,
                    nk_fs=nk_fs,
                    seed=int(seed) + idx,
                    initial_gap=prev_gap if warm_start else None,
                    initial_gap_kT=prev_kt if warm_start else None,
                    warm_start_noise=warm_start_noise,
                    use_cpp=use_cpp,
                )
            except FluctuationPairingRefusal as exc:
                pt_refusal = str(exc.structured.get("reason", "refused"))
                warnings_list.append(f"FLEX gap solve refused ({pt_refusal}) at kT={kt_val:.4g}.")
            else:
                ent = g_out["solutions"][vtx]
                gsol: FlexGapSolution = ent["solution"]
                lam_val, irrep_lbl, spm_flag = _pick_gap_label(
                    ent.get("classification", []),
                    ent.get("eigenvalues", []),
                    lead_fs_even=ent.get("leading_fermi_surface_even"),
                )
                g_conv = bool(gsol.converged)
                g_iters = int(gsol.iterations)
                g_warm = bool(gsol.warm_started)
                tot_gap_it += g_iters
                if g_conv:
                    prev_gap = gsol
                    prev_kt = kt_val

        pts_out.append(
            FlexTemperatureSweepPoint(
                kT=kt_val,
                temperature_K=_kt_to_kelvin(kt_val, energy_unit),
                n_freq=nf_cur,
                omega_cutoff=om_actual,
                stable=stable_pt,
                converged=state_conv,
                refusal_reason=pt_refusal,
                mu=float(fr.mu),
                alpha_spin=float(fr.alpha_spin),
                alpha_charge=float(fr.alpha_charge),
                alpha_spin_bare=float(fr.alpha_spin_bare),
                orbital_occupations=occ_tot,
                leading_eigenvalue=lam_val,
                leading_irrep=irrep_lbl,
                is_s_plus_minus=spm_flag,
                gap_converged=g_conv,
                flex_iterations=state_iters,
                gap_iterations=g_iters,
                warm_started_sigma=state_warm,
                warm_started_gap=g_warm,
                elapsed_s=time.perf_counter() - t_pt,
            )
        )
        if not stable_pt and stop_on_instability:
            break

    valid = [p for p in pts_out if p.stable and p.converged and p.gap_converged and p.leading_eigenvalue is not None]
    slope: float | None = None
    if len(valid) >= 2:
        xs = np.array([-math.log(p.kT) for p in valid], dtype=np.float64)
        ys = np.array([float(p.leading_eigenvalue) for p in valid], dtype=np.float64)
        if float(np.ptp(xs)) > 1.0e-12:
            slope = float(np.polyfit(xs, ys, 1)[0])

    return FlexTemperatureSweepResult(
        hf_mode=hf_md,
        channel=ch,
        vertex=vtx,
        nk=nk_tup,
        omega_cutoff_target=omega_cut_target,
        points=tuple(pts_out),
        neg_dlambda_dln_kT=slope,
        total_flex_iterations=tot_flex_it,
        total_gap_iterations=tot_gap_it,
        elapsed_s=time.perf_counter() - t0_all,
        warnings=tuple(warnings_list),
        tc_claim_refused=True,
    )
