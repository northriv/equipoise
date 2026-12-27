"""
Static (Hartree-Fock) self-energy around the FLEX normal state.

`fluctuation_flex` drops the frequency-independent part of the self-energy, so the interaction
redistributes electrons between orbitals / layers only through the dynamical self-energy. This
module adds the static part self-consistently:

    Sigma^HF_{Q2 Q1} = sum_P U^c_{QP}(q = 0) [ n_P - n^ref_P ],   n_P = <c^dag_{P1} c_{P2}> per spin,

in the same-site pair basis of the kernel. `U^c(q = 0)` is the charge vertex of the RPA
(`chi_c = (1 + chi0 U^c)^{-1} chi0`); with this choice the uniform static charge response of the
Hartree-Fock state is that RPA susceptibility. For a Kanamori interaction the orbital-diagonal part is
`Sigma_aa = U n_a + (2 U' - J) sum_{b != a} n_b`. Intersite density terms of the kernel enter through
their `q = 0` value (Hartree term; the kernel does not contain their exchange).

Double counting. A Wannier Hamiltonian from a band calculation already contains a mean field at its
own occupations. `mode="relative"` therefore subtracts the static self-energy of the reference
density matrix `n^ref` (the non-interacting state of the same Hamiltonian at the same density and
temperature); only the change of the occupations acts back. `mode="full"` uses `n^ref = 0` (a bare
model Hamiltonian). The result depends on this convention, and both are offered for that reason.

The static self-energy is momentum independent and is folded into the one-body Hamiltonian
(`wtb_effective`); the dynamical part is solved by `run_flex` for that Hamiltonian, warm-started from
the previous outer iteration. `dynamic=False` gives the Hartree-Fock state alone.

Orbital occupations. `fluctuation_flex` keeps the frequency-independent real part that the
dynamical self-energy acquires at the Fermi level. In a multi-orbital Hamiltonian from a band
calculation this moves electrons between orbitals although the band calculation already fixed their
occupations (it can open pockets of bands that are full in the band structure).
`pin_orbital_occupations=True` adds an orbital-diagonal static shift, determined self-consistently,
that holds the orbital occupations of the dressed Green's function at those of the non-interacting
reference state. This is a double-counting convention, not a derived result; use it for
Hamiltonians whose orbital occupations are meant to be those of the band calculation.

Scope: paramagnetic state, no spin-orbit coupling, same-site pairs only. A charge instability of the
mean field shows up as a failure to converge; no ordered state is constructed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Sequence
import warnings

import numpy as np

from .abinitio import WannierTightBinding
from .fluctuation_flex import (
    FlexResult,
    FlexState,
    _bloch_on_mesh,
    _density,
    _exact_band_density_matrix,
    _get_flex_cpp,
    _green,
    _Grid,
    _kernel_matrices_on_mesh,
    _normalize_nk,
    _pack_cpp_model_dict,
    _PyDiis,
    _solve_mu,
    _validate_flex_state_inputs,
    run_flex,
)
from .fluctuation_pairing import FluctuationPairingRefusal, InteractionKernel
from .stm import JobStoppedError, _is_cpp_stopped_exc

__all__ = ["FlexHartreeFockResult", "density_matrix", "static_self_energy", "run_flex_hartree_fock"]


def _density_matrix_from_green(state: FlexState, green: np.ndarray, mu: float) -> np.ndarray:
    grid = state.grid
    m = state.num_orb
    d_sp = len(state.nk)
    iw = 1j * grid.omegas.reshape((-1,) + (1,) * (d_sp + 2))
    eye = np.eye(m).reshape((1,) * d_sp + (m, m))
    c2 = state.h_k - float(mu) * eye
    delta0 = grid.kT * np.sum(green - eye[None] / iw - c2[None] / iw**2, axis=0)
    d_k = 0.5 * (delta0 + np.conj(np.swapaxes(delta0, -1, -2))) + 0.5 * eye - c2 * grid.beta / 4.0
    return np.mean(d_k.reshape(-1, m, m), axis=0)


def density_matrix(res: FlexResult) -> np.ndarray:
    """
    Local one-body density matrix per spin, `D_ab = <c^dag_b c_a> = -(1/N) sum_k G_ab(k, tau = beta^-)`,
    with the `1 / (i w)` and `1 / (i w)^2` tails summed analytically. Its diagonal is
    `res.orbital_occupations_per_spin`.
    """
    return _density_matrix_from_green(res.state, res.green, res.mu)


def static_self_energy(kernel: InteractionKernel, dmat: np.ndarray) -> np.ndarray:
    """`Sigma^HF` (an `M x M` Hermitian matrix) of the density matrix `dmat` (`D_ab = <c^dag_b c_a>` per spin)."""
    pb = kernel.pairs
    first, second = np.asarray(pb.first), np.asarray(pb.second)
    _us, u_c = _kernel_matrices_on_mesh(kernel, (1, 1, 1))
    u_c = np.asarray(u_c).reshape(pb.size, pb.size)
    n_p = np.asarray(dmat)[second, first]  # n_P = <c^dag_{P1} c_{P2}> = D[P2, P1]
    h_q = u_c @ n_p
    m = int(np.asarray(dmat).shape[0])
    out = np.zeros((m, m), dtype=np.complex128)
    np.add.at(out, (second, first), h_q)
    return 0.5 * (out + np.conj(out.T))


@dataclass
class FlexHartreeFockResult:
    flex: FlexResult  # solution for `wtb_effective` (its `state.h_k` contains the static self-energy)
    wtb_effective: WannierTightBinding
    sigma_static: np.ndarray  # (M, M), same energy unit as the Hamiltonian
    density_matrix: np.ndarray  # (M, M) per spin
    reference_density_matrix: np.ndarray
    mode: str
    dynamic: bool
    converged: bool
    iterations: int  # outer Sigma^HF updates (NumPy) or joint iterations (C++); see `run_flex_hartree_fock`
    history: List[Dict[str, float]] = field(default_factory=list)
    backend_used: str = "python"
    warm_started: bool = False
    occupation_pin_shift: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (M,), zero mean; empty if not pinned

    def occupation_change_per_spin(self) -> np.ndarray:
        """Orbital occupations per spin minus those of the non-interacting reference state."""
        return np.real(np.diagonal(self.density_matrix) - np.diagonal(self._noninteracting))

    _noninteracting: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False)


def _with_onsite(wtb: WannierTightBinding, shift: np.ndarray) -> WannierTightBinding:
    r_vec = np.asarray(wtb.r_vectors)
    h_r = np.array(wtb.h_r_meV, dtype=np.complex128, copy=True)
    ndeg = np.asarray(wtb.ndegen)
    hit = np.nonzero(np.all(r_vec == 0, axis=1))[0]
    if hit.size == 0:
        r_vec = np.concatenate([r_vec, np.zeros((1, 3), dtype=r_vec.dtype)], axis=0)
        h_r = np.concatenate([h_r, np.zeros((1,) + h_r.shape[1:], dtype=np.complex128)], axis=0)
        ndeg = np.concatenate([ndeg, np.ones(1, dtype=ndeg.dtype)])
        idx = r_vec.shape[0] - 1
    else:
        idx = int(hit[0])
    h_r[idx] += shift * float(ndeg[idx])
    return replace(wtb, r_vectors=r_vec, ndegen=ndeg, h_r_meV=h_r)


def run_flex_hartree_fock(
    wtb: WannierTightBinding,
    kernel: InteractionKernel,
    *,
    kT: float,
    density: float,
    mode: str = "relative",
    dynamic: bool = True,
    hf_mixing: float = 0.5,
    hf_tol: float = 1.0e-5,
    hf_max_iter: int = 60,
    initial_sigma_static: np.ndarray | None = None,
    warm_from: FlexHartreeFockResult | FlexResult | None = None,
    use_cpp: bool = True,
    pin_orbital_occupations: bool = False,
    pin_tol: float = 1.0e-4,
    pin_mixing: float = 0.7,
    pin_max_step: float | None = None,
    initial_pin_shift: np.ndarray | None = None,
    **flex_kwargs: Any,
) -> FlexHartreeFockResult:
    """
    FLEX normal state with a self-consistent static self-energy (see the module docstring).

    `mode`: `"relative"` (static self-energy of the change of the density matrix from the
    non-interacting state) or `"full"`. `hf_tol` is the largest change of `Sigma^HF` between
    iterations, in the energy unit of the Hamiltonian. `dynamic=False` solves the Hartree-Fock
    equations alone. When `use_cpp=True` and `equipoise_cpp` is available, executes a single
    integrated C++20 + `kamepoolalloc` SCF loop (simultaneously updating `Sigma(k, i w_n)` and
    `Sigma^HF` with optional joint Pulay/DIIS acceleration, or skipping intermediate bubble FFTs
    when `dynamic=False`). Remaining keyword arguments (`nk`, `n_freq`, `tol`, `diis_history`, ...)
    go to `run_flex`.

    Iteration limits and counts differ between the two backends. NumPy: `hf_max_iter` outer updates
    of `Sigma^HF`, each a FLEX run of at most `max_iter` iterations; `iterations` counts the outer
    updates. C++ with `dynamic=True`: one joint loop of at most `max_iter` iterations per ramp stage
    (`hf_max_iter` is not used); `iterations` counts joint iterations over all stages. With
    `dynamic=False` both use `hf_max_iter`. If a limit is reached, `converged` is `False` and the
    state of the last iteration is returned; in the C++ backend its Stoner factors are those of the
    interaction fraction that was reached (`history[-1]["fraction"]`).

    `pin_orbital_occupations=True` (see the module docstring) holds the orbital occupations per spin
    at those of the non-interacting state to within `pin_tol`, by an orbital-diagonal shift
    `occupation_pin_shift` that is part of `wtb_effective` but not of `sigma_static`. The shift is
    updated by a Newton step with the non-interacting response `d n_a / d eps_b`, damped by
    `pin_mixing`, and no component of one update exceeds `pin_max_step` (default `10 kT`): an orbital
    that is almost full or empty responds so weakly that the linear step would otherwise be several eV
    and the iteration diverges. It needs `dynamic=True`; the outer loop is NumPy and each FLEX solve inside it uses
    the C++ kernel when `use_cpp=True` and `equipoise_cpp` is available.
    """
    from .fluctuation_flex_gap import noninteracting_reference

    md = str(mode).strip().lower()
    if md not in ("relative", "full"):
        raise ValueError("mode must be 'relative' or 'full'.")
    if not (bool(np.isfinite(float(hf_mixing))) and 0.0 < float(hf_mixing) <= 1.0):
        raise ValueError("hf_mixing must be finite and in (0, 1].")
    if not (bool(np.isfinite(float(hf_tol))) and float(hf_tol) > 0.0):
        raise ValueError("hf_tol must be positive finite.")
    if int(hf_max_iter) < 1:
        raise ValueError("hf_max_iter must be >= 1.")

    _allowed_flex_kw = {
        "nk",
        "n_freq",
        "mixing",
        "tol",
        "max_iter",
        "ramp",
        "max_ramp_splits",
        "diis_history",
        "initial_sigma",
        "initial_mu",
        "shift_fermi",
        "max_bytes",
    }
    _unknown_flex_kw = sorted(set(flex_kwargs.keys()) - _allowed_flex_kw)
    if _unknown_flex_kw:
        raise TypeError(f"run_flex_hartree_fock() got an unexpected keyword argument {_unknown_flex_kw[0]!r}")

    nk: int | Sequence[int] = flex_kwargs.get("nk", 16)
    n_freq = int(flex_kwargs.get("n_freq", 128))
    _validate_flex_state_inputs(wtb, kT=kT, density=density, n_freq=n_freq)
    shift_fermi = bool(flex_kwargs.get("shift_fermi", True))
    max_bytes = float(flex_kwargs.get("max_bytes", 2.0e9))
    nk_tup = _normalize_nk(nk)
    nk_tot = int(np.prod(nk_tup))
    m_orb = int(wtb.num_wann)
    pb = kernel.pairs
    flex_kwargs = dict(flex_kwargs)

    if warm_from is not None:
        if isinstance(warm_from, FlexHartreeFockResult):
            if warm_from.flex.state.nk != nk_tup or warm_from.flex.state.num_orb != m_orb:
                raise ValueError(
                    f"warm_from FlexHartreeFockResult mismatch: expected nk={nk_tup}, num_orb={m_orb}, "
                    f"got nk={warm_from.flex.state.nk}, num_orb={warm_from.flex.state.num_orb}."
                )
            if initial_sigma_static is None:
                initial_sigma_static = warm_from.sigma_static
            if initial_pin_shift is None and warm_from.occupation_pin_shift.size == m_orb:
                initial_pin_shift = warm_from.occupation_pin_shift
            if bool(dynamic) and flex_kwargs.get("initial_sigma") is None:
                flex_kwargs["initial_sigma"] = warm_from.flex
            if flex_kwargs.get("initial_mu") is None:
                flex_kwargs["initial_mu"] = float(warm_from.flex.mu)
        elif isinstance(warm_from, FlexResult):
            if warm_from.state.nk != nk_tup or warm_from.state.num_orb != m_orb:
                raise ValueError(
                    f"warm_from FlexResult mismatch: expected nk={nk_tup}, num_orb={m_orb}, "
                    f"got nk={warm_from.state.nk}, num_orb={warm_from.state.num_orb}."
                )
            if bool(dynamic) and flex_kwargs.get("initial_sigma") is None:
                flex_kwargs["initial_sigma"] = warm_from
            if flex_kwargs.get("initial_mu") is None:
                flex_kwargs["initial_mu"] = float(warm_from.mu)
        else:
            raise TypeError("warm_from must be a FlexHartreeFockResult, FlexResult, or None.")

    if isinstance(flex_kwargs.get("initial_sigma"), FlexResult):
        prev_fr: FlexResult = flex_kwargs["initial_sigma"]
        if prev_fr.state.nk != nk_tup or prev_fr.state.num_orb != m_orb:
            raise ValueError(
                f"initial_sigma FlexResult mismatch: expected nk={nk_tup}, num_orb={m_orb}, "
                f"got nk={prev_fr.state.nk}, num_orb={prev_fr.state.num_orb}."
            )
        from .fluctuation_instability import interpolate_flex_sigma_matsubara

        flex_kwargs["initial_sigma"] = interpolate_flex_sigma_matsubara(
            prev_fr,
            target_kT=float(kT),
            target_n_freq=n_freq,
        )
        if flex_kwargs.get("initial_mu") is None:
            flex_kwargs["initial_mu"] = float(prev_fr.mu)

    pin = bool(pin_orbital_occupations)
    if pin and not bool(dynamic):
        raise ValueError("pin_orbital_occupations needs dynamic=True (the static state alone does not move the occupations in mode='relative').")
    if pin and not (bool(np.isfinite(float(pin_tol))) and float(pin_tol) > 0.0):
        raise ValueError("pin_tol must be positive finite.")
    if pin and not (bool(np.isfinite(float(pin_mixing))) and 0.0 < float(pin_mixing) <= 1.0):
        raise ValueError("pin_mixing must be finite and in (0, 1].")
    pin_cap = 10.0 * float(kT) if pin_max_step is None else float(pin_max_step)
    if pin and not (bool(np.isfinite(pin_cap)) and pin_cap > 0.0):
        raise ValueError("pin_max_step must be positive finite.")

    cpp_mod = _get_flex_cpp() if bool(use_cpp) and not pin else None
    if cpp_mod is not None:
        pair_factor = 1.5
        orb_factor = 3.0
        size = 16.0 * 2 * n_freq * nk_tot * (pair_factor * pb.size * pb.size + orb_factor * m_orb * m_orb)
        if size > max_bytes:
            raise FluctuationPairingRefusal(
                f"FLEX arrays would need about {size / 1e9:.1f} GB (> max_bytes); reduce nk, n_freq or the pair basis.",
                {"reason": "flex_too_large", "bytes": size},
            )
        h_k0 = _bloch_on_mesh(wtb, nk_tup, shift_fermi=shift_fermi)
        state0 = FlexState(
            h_k=h_k0,
            nk=nk_tup,
            grid=_Grid(kT=float(kT), n_freq=n_freq),
            pairs=pb,
            density=float(density),
            orbital_labels=[str(s) for s in wtb.orbital_labels],
        )
        cpp_dict = _pack_cpp_model_dict(state0, kernel)
        initial_sigma = flex_kwargs.get("initial_sigma", None)
        initial_mu = flex_kwargs.get("initial_mu", None)
        init_sig = None if initial_sigma is None else np.ascontiguousarray(initial_sigma, dtype=np.complex128)
        init_hf = None if initial_sigma_static is None else np.ascontiguousarray(initial_sigma_static, dtype=np.complex128)
        init_mu_val = float(np.mean(np.linalg.eigvalsh(h_k0))) if initial_mu is None else float(initial_mu)
        mixing = float(flex_kwargs.get("mixing", 0.5))
        tol = float(flex_kwargs.get("tol", 1.0e-6))
        max_iter = int(flex_kwargs.get("max_iter", 200))
        ramp = [float(f) for f in flex_kwargs.get("ramp", (0.5, 1.0))]
        max_ramp_splits = int(flex_kwargs.get("max_ramp_splits", 40))
        diis_history = int(flex_kwargs.get("diis_history", 0))
        try:
            raw = cpp_mod.run_flex_cpp(
                nk=cpp_dict["nk"],
                num_orb=cpp_dict["num_orb"],
                n_freq=cpp_dict["n_freq"],
                kT=cpp_dict["kT"],
                density=cpp_dict["density"],
                pair_first=cpp_dict["pair_first"],
                pair_second=cpp_dict["pair_second"],
                h_k=cpp_dict["h_k"],
                u_spin_local=cpp_dict["u_spin_local"],
                u_charge_local=cpp_dict["u_charge_local"],
                u_bare_local=cpp_dict["u_bare_local"],
                u_spin_q=cpp_dict["u_spin_q"],
                u_charge_q=cpp_dict["u_charge_q"],
                mixing=mixing,
                tol=tol,
                max_iter=max_iter,
                ramp=ramp,
                max_ramp_splits=max_ramp_splits,
                diis_history=diis_history,
                return_full_x0=True,
                initial_sigma=init_sig,
                initial_mu=init_mu_val,
                hf_mode=md,
                dynamic=bool(dynamic),
                hf_mixing=float(hf_mixing),
                hf_tol=float(hf_tol),
                hf_max_iter=int(hf_max_iter),
                initial_sigma_static=init_hf,
            )
        except BaseException as exc:
            if _is_cpp_stopped_exc(exc):
                raise JobStoppedError("FLEX+HF run stopped cooperatively") from exc
            raise
        if raw["refusal_reason"]:
            frac = float(raw["failed_fraction"])
            done_frac = float(raw["last_converged_fraction"])
            a_s = float(raw["alpha_spin"])
            a_c = float(raw["alpha_charge"])
            n_split_err = int(raw["n_splits"])
            raise FluctuationPairingRefusal(
                f"The dressed Stoner factor reached 1 at interaction fraction {frac:g} (alpha_S = {a_s:.4f}, alpha_C = {a_c:.4f}) "
                f"after {n_split_err} refinements of the ramp; the self-consistent paramagnetic state was not reached.",
                {"reason": "flex_stoner_unstable", "fraction": frac, "last_converged_fraction": done_frac, "alpha_spin": a_s, "alpha_charge": a_c},
            )

        nt = 2 * n_freq
        sig_stat = np.asarray(raw["sigma_static"], dtype=np.complex128).reshape(m_orb, m_orb)
        dm_out = np.asarray(raw["density_matrix"], dtype=np.complex128).reshape(m_orb, m_orb)
        d_ref_out = np.asarray(raw["reference_density_matrix"], dtype=np.complex128).reshape(m_orb, m_orb)
        d_free_out = np.asarray(raw["noninteracting_density_matrix"], dtype=np.complex128).reshape(m_orb, m_orb)
        hk_eff = np.asarray(raw["h_k_effective"], dtype=np.complex128).reshape(nk_tup + (m_orb, m_orb))

        eff_state = FlexState(
            h_k=hk_eff,
            nk=nk_tup,
            grid=state0.grid,
            pairs=pb,
            density=float(density),
            orbital_labels=state0.orbital_labels,
        )
        flex_hist = list(raw["history"])
        flex_res = FlexResult(
            state=eff_state,
            kernel=kernel,
            mu=float(raw["mu"]),
            mu_noninteracting=float(raw["mu_noninteracting"]),
            sigma=np.asarray(raw["sigma"]).reshape((nt,) + nk_tup + (m_orb, m_orb)),
            green=np.asarray(raw["green"]).reshape((nt,) + nk_tup + (m_orb, m_orb)),
            x0=np.asarray(raw["x0"]).reshape((nt,) + nk_tup + (pb.size, pb.size)),
            alpha_spin=float(raw["alpha_spin"]),
            alpha_charge=float(raw["alpha_charge"]),
            alpha_spin_bare=float(raw["alpha_spin_bare"]),
            orbital_occupations_per_spin=np.asarray(raw["orbital_occupations_per_spin"], dtype=np.float64),
            converged=bool(raw["converged"]),
            iterations=int(raw["iterations"]) if bool(dynamic) else 0,
            history=flex_hist if bool(dynamic) else [],
            x0_jump=np.asarray(raw["x0_jump"]).reshape(nk_tup + (pb.size, pb.size)),
            backend_used="cpp20_kamestm",
            warm_started=bool(raw["warm_started"]),
            interaction_fraction=float(raw.get("interaction_fraction", 1.0)),
            tol=(float(tol) if bool(dynamic) else None),
        )
        hf_hist = [
            {
                "iteration": float(idx_h + 1),
                "fraction": float(h.get("fraction", 1.0)),
                "change": float(h.get("hf_change", 0.0)),
                "residual": float(h.get("residual", 0.0)),
                "alpha_spin": float(h.get("alpha_spin", 0.0)),
                "alpha_charge": float(h.get("alpha_charge", 0.0)),
            }
            for idx_h, h in enumerate(flex_hist)
        ]
        return FlexHartreeFockResult(
            flex=flex_res,
            wtb_effective=_with_onsite(wtb, sig_stat),
            sigma_static=sig_stat,
            density_matrix=dm_out,
            reference_density_matrix=d_ref_out,
            mode=md,
            dynamic=bool(dynamic),
            converged=bool(raw["converged"]),
            iterations=int(raw["iterations"]),
            history=hf_hist,
            backend_used="cpp20_kamestm",
            warm_started=bool(raw["warm_started"]),
            _noninteracting=d_free_out,
        )

    ref_kw = {k: v for k, v in flex_kwargs.items() if k in ("nk", "n_freq", "shift_fermi")}
    h_k0 = _bloch_on_mesh(wtb, nk_tup, shift_fermi=shift_fermi)
    grid = _Grid(kT=float(kT), n_freq=n_freq)
    state0 = FlexState(
        h_k=h_k0,
        nk=nk_tup,
        grid=grid,
        pairs=pb,
        density=float(density),
        orbital_labels=[str(s) for s in wtb.orbital_labels],
    )
    mu_free, g_free = _solve_mu(state0, None, float(np.mean(np.linalg.eigvalsh(h_k0))))
    d_free = _density_matrix_from_green(state0, g_free, mu_free)
    d_ref = d_free if md == "relative" else np.zeros_like(d_free)
    m = d_free.shape[0]
    warm_hf = initial_sigma_static is not None
    if warm_hf:
        hf = np.array(initial_sigma_static, dtype=np.complex128, copy=True).reshape(m, m)
        hf = 0.5 * (hf + np.conj(hf.T))
    else:
        hf = np.zeros((m, m), dtype=np.complex128)
    history: List[Dict[str, float]] = []
    res: FlexResult | None = None
    converged = False
    it = 0

    if not dynamic:
        diis_hist = int(flex_kwargs.get("diis_history", 0))
        hf_diis = _PyDiis(diis_hist)
        mu_cur = mu_free if flex_kwargs.get("initial_mu") is None else float(flex_kwargs["initial_mu"])
        have_g = not warm_hf
        dm = d_free
        for it in range(1, int(hf_max_iter) + 1):
            if not have_g:
                st_eff = FlexState(
                    h_k=h_k0 + hf,
                    nk=nk_tup,
                    grid=grid,
                    pairs=pb,
                    density=float(density),
                    orbital_labels=state0.orbital_labels,
                )
                mu_cur, g_cur = _solve_mu(st_eff, None, mu_cur)
                dm = _density_matrix_from_green(st_eff, g_cur, mu_cur)
                have_g = True
            new = static_self_energy(kernel, dm - d_ref)
            diff = float(np.max(np.abs(new - hf)))
            history.append({"iteration": float(it), "change": diff, "alpha_spin": 0.0, "alpha_charge": 0.0})
            if diff <= float(hf_tol):
                converged = True
                break
            hf = hf_diis.step(hf, new, float(hf_mixing))
            hf = 0.5 * (hf + np.conj(hf.T))
            have_g = False
        w_eff = _with_onsite(wtb, hf)
        res = noninteracting_reference(w_eff, kernel, kT=kT, density=density, **ref_kw)
        if not converged:
            res = replace(res, converged=False)
        if history:
            history[-1]["alpha_spin"] = float(res.alpha_spin)
            history[-1]["alpha_charge"] = float(res.alpha_charge)
        return FlexHartreeFockResult(
            flex=res,
            wtb_effective=w_eff,
            sigma_static=hf,
            density_matrix=density_matrix(res),
            reference_density_matrix=d_ref,
            mode=md,
            dynamic=False,
            converged=bool(converged),
            iterations=int(it),
            history=history,
            backend_used="python",
            warm_started=bool(warm_hf),
            _noninteracting=d_free,
        )

    py_flex_kwargs = dict(flex_kwargs)
    warm_pin = bool(pin and initial_pin_shift is not None)
    if warm_pin:
        pin_shift = np.array(initial_pin_shift, dtype=np.float64, copy=True).reshape(m)
        pin_shift = pin_shift - float(np.mean(pin_shift))
    else:
        pin_shift = np.zeros(m, dtype=np.float64)
    pin_newton: np.ndarray | None = None
    pin_mats_tol = max(20.0 * float(pin_tol), 1.0e-3)
    pin_cutoff_ok = True
    if pin:
        n_free_mats = np.real(np.diagonal(d_free))
        n_free_exact = np.real(np.diagonal(_exact_band_density_matrix(state0, mu_free)))
        occ_bounds_err0 = float(max(0.0, float(np.max(-n_free_mats)), float(np.max(n_free_mats - 1.0))))
        mats_occ_err0 = float(np.max(np.abs(n_free_mats - n_free_exact)))
        if occ_bounds_err0 > 1.0e-6 or mats_occ_err0 > pin_mats_tol:
            pin_cutoff_ok = False
        # non-interacting response d n_a / d eps_b at fixed total density (singular along a uniform shift)
        step = 0.5 * float(kT)
        jac = np.zeros((m, m), dtype=np.float64)
        n_free = n_free_mats
        for b in range(m):
            bump = np.zeros((m, m), dtype=np.complex128)
            bump[b, b] = step
            st_b = replace(state0, h_k=h_k0 + bump)
            mu_b, g_b = _solve_mu(st_b, None, mu_free)
            jac[:, b] = (np.real(np.diagonal(_density_matrix_from_green(st_b, g_b, mu_b))) - n_free) / step
        pin_newton = np.linalg.pinv(jac, rcond=1.0e-8)
    for it in range(1, int(hf_max_iter) + 1):
        w_eff = _with_onsite(wtb, hf + np.diag(pin_shift))
        if res is not None and res.converged:
            py_flex_kwargs["initial_sigma"] = res.sigma
            py_flex_kwargs["initial_mu"] = res.mu
        # with pinning the outer loop stays here and only the FLEX solve at fixed one-body terms goes to C++
        res = run_flex(w_eff, kernel, kT=kT, density=density, use_cpp=bool(use_cpp) and pin, **py_flex_kwargs)
        dm = density_matrix(res)
        new = static_self_energy(kernel, dm - d_ref)
        diff = float(np.max(np.abs(new - hf)))
        row = {"iteration": float(it), "change": diff, "alpha_spin": float(res.alpha_spin), "alpha_charge": float(res.alpha_charge)}
        pin_err = 0.0
        if pin:
            dm_diag = np.real(np.diagonal(dm))
            occ_bounds_err_i = float(max(0.0, float(np.max(-dm_diag)), float(np.max(dm_diag - 1.0))))
            _n0_i, occ0_i = _density(res.state, _green(res.state, res.mu, None), res.mu)
            occ0_ex_i = np.real(np.diagonal(_exact_band_density_matrix(res.state, res.mu)))
            mats_occ_err_i = float(np.max(np.abs(occ0_i - occ0_ex_i)))
            if occ_bounds_err_i > 1.0e-6 or mats_occ_err_i > pin_mats_tol:
                pin_cutoff_ok = False
            dn = dm_diag - np.real(np.diagonal(d_free))
            pin_err = float(np.max(np.abs(dn)))
            row["occupation_error"] = pin_err
        history.append(row)
        if not pin_cutoff_ok:
            msg_pin = (
                f"Occupation pinning stopped: Matsubara sum with n_freq={int(n_freq)} at kT={float(kT):.4g} "
                f"misses non-interacting occupations by more than {pin_mats_tol:.1e}; increase n_freq."
            )
            row["stop_reason"] = msg_pin
            warnings.warn(msg_pin, RuntimeWarning, stacklevel=2)
            converged = False
            break
        if diff <= float(hf_tol) and pin_err <= float(pin_tol):
            converged = True
            break
        if it < int(hf_max_iter):
            hf = (1.0 - float(hf_mixing)) * hf + float(hf_mixing) * new
            if pin:
                assert pin_newton is not None
                step_pin = float(pin_mixing) * (pin_newton @ dn)
                step_pin = step_pin - float(np.mean(step_pin))
                biggest = float(np.max(np.abs(step_pin)))
                if biggest > pin_cap:  # trust region: the Jacobian is the non-interacting one and nearly singular for full orbitals
                    step_pin = step_pin * (pin_cap / biggest)
                pin_shift = pin_shift - step_pin
                pin_shift = pin_shift - float(np.mean(pin_shift))
    assert res is not None
    if not (converged and res.converged):
        res = replace(res, converged=False)
    return FlexHartreeFockResult(
        flex=res,
        occupation_pin_shift=pin_shift if pin else np.zeros(0),
        wtb_effective=_with_onsite(wtb, hf + np.diag(pin_shift)),
        sigma_static=hf,
        density_matrix=density_matrix(res),
        reference_density_matrix=d_ref,
        mode=md,
        dynamic=True,
        converged=bool(converged and res.converged),
        iterations=int(it),
        history=history,
        backend_used=str(getattr(res, "backend_used", "python")),
        warm_started=bool(warm_hf or warm_pin or flex_kwargs.get("initial_sigma") is not None),
        _noninteracting=d_free,
    )
