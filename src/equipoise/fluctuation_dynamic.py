r"""
Matsubara-frequency dependence of the bare and RPA susceptibilities of `fluctuation_pairing`.

Conventions (same pair basis, normalization and `q` convention as the static `X0`):

    chi0_{PQ}(q, tau) = (1/N) sum_k sum_{mn} x_P x_Q^* f(xi_m) [1 - f(xi_n)] exp[tau (xi_m - xi_n)],   0 <= tau <= beta,
    X0_{PQ}(q, i Omega) = int_0^beta dtau exp(i Omega tau) chi0(q, tau)
                        = (1/N) sum x_P x_Q^* { -[f(xi_m) - f(xi_n)] / (xi_m - xi_n + i Omega) },

with `x_P = conj(u_{P1}(k, m)) u_{P2}(k + q, n)`, `xi_m` at `k`, `xi_n` at `k + q`, bosonic
`Omega_j = 2 pi j kT`. At `Omega = 0` this is the static `X0`; `X0(-i Omega) = X0(i Omega)^dagger`.

Three evaluations are provided:

  * `method="direct"`: the band sum above, exact at each frequency (reference; cost of one static
    `X0` per frequency, no symmetry reduction);
  * `method="fft"`: `chi0(q, tau)` as a convolution of two imaginary-time propagators evaluated
    analytically on a uniform `tau` grid, by FFT over `k`; the `tau -> Omega` transform is the exact
    transform of the periodic piecewise-linear interpolant (attenuation factor
    `[sin(theta/2) / (theta/2)]^2`, `theta = Omega dtau`), which has the correct `1 / Omega^2` decay.
    The only error is the `tau` discretization, `O((dtau * bandwidth)^2)`; it is measured, not assumed.
  * `method="filon"`: the same `chi0(q, tau)`, evaluated only on the nodes of a few Legendre-Gauss-Lobatto
    panels graded towards `tau = 0` and `tau = beta` (`fluctuation_filon`), and transformed with weights
    that integrate the piecewise polynomial interpolant against `exp(i Omega tau)` exactly. The node count
    depends only on `beta * bandwidth` and `filon_tol` (about 50-125 nodes for `beta * bandwidth = 80-1000`
    at the default `1e-10`, against thousands of uniform points), and the relative error is below
    `filon_tol`, measured against `method="direct"`.

The high-frequency tail `X0 -> C2 / Omega^2`, `C2 = (1/N) sum x x^* (xi_m - xi_n)[f(xi_n) - f(xi_m)]`
(the first-moment / f-sum-rule coefficient), is computed analytically and used to audit the cutoff
and to close frequency sums.

`equal_time_correlations` sums the RPA susceptibilities over frequency. RPA equal-time correlators
are exact to first order in an on-site `U` but violate the Pauli principle beyond it (the double
occupancy obtained from the spin and from the charge channel differ at `O(U^2)`); both are reported.
No statement about `T_c` is made anywhere in this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .fluctuation_filon import filon_default_params, filon_nodes, filon_weights
from .fluctuation_pairing import (
    FluctuationPairingRefusal,
    InteractionKernel,
    NormalState,
    PairBasis,
    _fermi,
    _q_grid,
    _try_load_rpa_cpp,
    bare_susceptibility,
    same_site_pairs,
)

__all__ = [
    "DynamicSusceptibility",
    "matsubara_bare_susceptibility",
    "high_frequency_tail_coefficient",
    "audit_dynamic_susceptibility",
    "matsubara_rpa",
    "leading_spin_mode_width",
    "equal_time_correlations",
]


@dataclass
class DynamicSusceptibility:
    """`x0[j, i1, i2]` is the pair-space matrix at `Omega_j = 2 pi j kT`, `q = (i1/n1, i2/n2)`."""

    x0: np.ndarray  # (n_matsubara, n1, n2, P, P)
    omegas: np.ndarray  # (n_matsubara,)
    tail: np.ndarray  # (n1, n2, P, P): C2 in X0 -> C2 / Omega^2
    chi_tau0: np.ndarray  # (n1, n2, P, P): chi0(q, tau = 0) = kT sum_j X0(q, i Omega_j)
    pairs: PairBasis
    kT: float
    method: str
    n_tau: int | None
    dtau_times_bandwidth: float | None
    orbital_occupations_per_spin: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # chi0(q, tau = beta^-); equals chi_tau0 for density pairs, differs for pairs of different orbitals
    chi_tau_beta: np.ndarray | None = None
    # method="filon": {"kind", "tol", "breaks" (units of beta), "degrees", "p_mid", "n_nodes", "backend"}
    tau_quadrature: Dict[str, Any] | None = None

    @property
    def n_matsubara(self) -> int:
        return int(self.omegas.size)


def _pair_basis(ns: NormalState, pairs: PairBasis | None) -> PairBasis:
    return same_site_pairs(ns.orbital_site_indices) if pairs is None else pairs


def _correlate(a: np.ndarray, b: np.ndarray, pb: PairBasis) -> np.ndarray:
    """
    `out[q, P, Q] = (1/N) sum_k a[k, P1, Q1] b[k + q, P2, Q2]` for `a`, `b` of shape `(n1, n2, M, M)`
    (FFT over `k`): `sum_k a(k) b(k + q) = ifft2[ fft2(a)(-r) * fft2(b)(r) ]`.
    """
    n1, n2 = a.shape[:2]
    ah = np.fft.fft2(a, axes=(0, 1))
    bh = np.fft.fft2(b, axes=(0, 1))
    i1 = (-np.arange(n1)) % n1
    i2 = (-np.arange(n2)) % n2
    ah = ah[i1][:, i2]
    f, s = np.asarray(pb.first), np.asarray(pb.second)
    prod = ah[:, :, f[:, None], f[None, :]] * bh[:, :, s[:, None], s[None, :]]
    return np.fft.ifft2(prod, axes=(0, 1)) / float(n1 * n2)


def _band_function(ns: NormalState, g: np.ndarray, conj_first: bool) -> np.ndarray:
    """`sum_n conj(u_a) u_b g_n` (`conj_first`) or `sum_n u_a conj(u_b) g_n` on the mesh, shape `(n1, n2, M, M)`."""
    u = ns.evecs
    if conj_first:
        return np.einsum("ijan,ijn,ijbn->ijab", np.conj(u), g, u)
    return np.einsum("ijan,ijn,ijbn->ijab", u, g, np.conj(u))


def high_frequency_tail_coefficient(ns: NormalState, pairs: PairBasis | None = None) -> np.ndarray:
    """
    `C2(q)` in `X0(q, i Omega) -> C2 / Omega^2`:
    `C2 = (1/N) sum x x^* (xi_m - xi_n) [f(xi_n) - f(xi_m)]`, positive semidefinite; by FFT over `k`.
    """
    pb = _pair_basis(ns, pairs)
    f = _fermi(ns.xi / ns.kT)
    one = np.ones_like(ns.xi)
    terms = (
        (ns.xi, f, 1.0),  # xi_m f_n
        (ns.xi * f, one, -1.0),  # - xi_m f_m
        (one, ns.xi * f, -1.0),  # - xi_n f_n
        (f, ns.xi, 1.0),  # f_m xi_n
    )
    out = None
    for gm, gn, sign in terms:
        c = sign * _correlate(_band_function(ns, gm, True), _band_function(ns, gn, False), pb)
        out = c if out is None else out + c
    return out


def _direct(ns: NormalState, pb: PairBasis, omegas: np.ndarray) -> np.ndarray:
    n1, n2 = ns.nk
    f = _fermi(ns.xi / ns.kT)
    a_conj = np.conj(ns.evecs[:, :, pb.first, :])
    out = np.zeros((omegas.size, n1, n2, pb.size, pb.size), dtype=np.complex128)
    kT = ns.kT
    for s1 in range(n1):
        for s2 in range(n2):
            xi_q = np.roll(ns.xi, shift=(-s1, -s2), axis=(0, 1))
            f_q = np.roll(f, shift=(-s1, -s2), axis=(0, 1))
            b_q = np.roll(ns.evecs, shift=(-s1, -s2), axis=(0, 1))[:, :, pb.second, :]
            x = a_conj[:, :, :, :, None] * b_q[:, :, :, None, :]
            x = np.transpose(x, (2, 0, 1, 3, 4)).reshape(pb.size, -1)
            d = (ns.xi[:, :, :, None] - xi_q[:, :, None, :]).reshape(-1)
            df = (f[:, :, :, None] - f_q[:, :, None, :]).reshape(-1)
            fm = _fermi(0.5 * (ns.xi[:, :, :, None] + xi_q[:, :, None, :]) / kT).reshape(-1)
            for j, om in enumerate(omegas):
                if om == 0.0:
                    small = np.abs(d) < 1.0e-5 * kT
                    w = np.where(small, fm * (1.0 - fm) / kT, -df / np.where(small, 1.0, d)).astype(np.complex128)
                else:
                    w = -df / (d + 1j * om)
                out[j, s1, s2] = (x * w[None, :]) @ np.conj(x).T
    return out / float(n1 * n2)


def default_n_tau(ns: NormalState, n_matsubara: int, target: float = 0.25) -> int:
    """Power of two with `dtau * (band width) <= target` and at least `8 * n_matsubara` points."""
    width = float(np.max(ns.xi) - np.min(ns.xi))
    need = max(width / (ns.kT * target), 8.0 * n_matsubara, 16.0)
    return int(2 ** math.ceil(math.log2(need)))


def matsubara_bare_susceptibility(
    ns: NormalState,
    pairs: PairBasis | None = None,
    *,
    n_matsubara: int = 16,
    method: str = "fft",
    n_tau: int | None = None,
    m_start: int = 0,
    m_count: int | None = None,
    compute_moments: bool = True,
    max_bytes: float = 2.0e9,
    use_cpp: bool = True,
    filon_tol: float = 1.0e-10,
) -> DynamicSusceptibility:
    """
    `X0(q, i Omega_j)` for `j = m_start .. m_start + m_count - 1` (default `0 .. n_matsubara - 1`)
    on the full `q` mesh, with the tail coefficient and `chi0(q, tau = 0)`. `method="fft"` uses
    the global `n_tau >= 4 * n_matsubara` grid determined by the total `n_matsubara` so frequency-chunked
    streaming matches full evaluation identically.

    `method="filon"` uses graded Legendre-Gauss-Lobatto `tau` panels whose nodes depend only on
    `beta`, the band width and `filon_tol` (relative accuracy, `0 < filon_tol < 1`; ignored by the other
    methods), never on the frequency window, so chunked streaming also uses one global rule. `n_tau` must
    be left at `None`; the result reports the number of nodes (endpoints included) as `n_tau`, whereas
    for `fft` `n_tau` counts intervals (`n_tau + 1` nodes). `dtau_times_bandwidth` is then the largest node
    gap times the band width, for information only.
    """
    pb = _pair_basis(ns, pairs)
    n1, n2 = ns.nk
    nm = int(n_matsubara)
    if nm < 1:
        raise ValueError("n_matsubara must be >= 1.")
    ms = int(m_start)
    mc = (nm - ms) if m_count is None else int(m_count)
    if ms < 0 or mc < 1 or ms + mc > nm:
        raise ValueError(f"Invalid frequency window [m_start={ms}, m_start+m_count={ms + mc}) for n_matsubara={nm}.")
    size = 16.0 * mc * n1 * n2 * pb.size * pb.size
    if size > max_bytes:
        raise FluctuationPairingRefusal(
            f"X0(q, i Omega) would need {size / 1e9:.1f} GB (> max_bytes); reduce n_matsubara, the mesh or the pair basis.",
            {"reason": "dynamic_susceptibility_too_large", "bytes": size},
        )
    key = str(method).strip().lower()
    if key not in ("fft", "direct", "filon"):
        raise ValueError("method must be 'fft', 'filon' or 'direct'.")
    if key == "fft" and n_tau is not None and int(n_tau) < 4 * nm:
        raise ValueError("n_tau must be at least 4 * n_matsubara.")
    tau_f = wts = None
    quad: Dict[str, Any] | None = None
    if key == "filon":
        if n_tau is not None:
            raise ValueError("n_tau is not used by method='filon' (the nodes follow from filon_tol).")
        ftol = float(filon_tol)
        if not (0.0 < ftol < 1.0):
            raise ValueError("filon_tol must satisfy 0 < filon_tol < 1.")
        beta_f = 1.0 / float(ns.kT)
        # global rule: band width over the whole mesh, never the frequency window
        prm = filon_default_params(beta_f, float(np.max(ns.xi) - np.min(ns.xi)), ftol)
        tau_f = filon_nodes(beta_f, prm)
        wts = filon_weights(beta_f, prm, np.arange(ms, ms + mc))
        quad = {
            "kind": "filon-lgl", "tol": ftol, "breaks": [b / float(1 << 32) for b in prm["breaks"]],
            "degrees": list(prm["degrees"]), "p_mid": int(prm["p_mid"]), "n_nodes": int(prm["n_nodes"]),
        }

    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and key == "filon" and "filon" not in getattr(cpp_mod, "MATSUBARA_BARE_METHODS", ()):
        cpp_mod = None  # extension built before the filon route: NumPy path
    if cpp_mod is not None:
        nt_arg = 0 if (key != "fft" or n_tau is None) else int(n_tau)
        filon_args: Dict[str, Any] = {} if key != "filon" else {"tau_nodes": tau_f.tolist(), "tau_weights": wts}
        rc = cpp_mod.matsubara_bare_susceptibility_cpp(
            xi=np.ascontiguousarray(ns.xi, dtype=np.float64),
            evecs=np.ascontiguousarray(ns.evecs, dtype=np.complex128),
            pair_first=[int(x) for x in pb.first],
            pair_second=[int(x) for x in pb.second],
            kT=float(ns.kT),
            n_matsubara=nm,
            method=key,
            n_tau=nt_arg,
            m_start=ms,
            m_count=mc,
            compute_moments=bool(compute_moments),
            **filon_args,
        )
        return DynamicSusceptibility(
            x0=np.asarray(rc["x0"], dtype=np.complex128),
            omegas=np.asarray(rc["omegas"], dtype=np.float64),
            tail=np.asarray(rc["tail"], dtype=np.complex128),
            chi_tau0=np.asarray(rc["chi_tau0"], dtype=np.complex128),
            pairs=pb,
            kT=float(ns.kT),
            method=key,
            n_tau=(None if key == "direct" else int(rc["n_tau"])),
            dtau_times_bandwidth=(None if key == "direct" else float(rc["dtau_times_bandwidth"])),
            orbital_occupations_per_spin=np.asarray(rc["orbital_occupations_per_spin"], dtype=np.float64),
            chi_tau_beta=np.asarray(rc["chi_tau_beta"], dtype=np.complex128),
            tau_quadrature=(None if quad is None else {**quad, "backend": "cpp"}),
        )

    omegas = 2.0 * math.pi * ns.kT * np.arange(ms, ms + mc, dtype=np.float64)
    f = _fermi(ns.xi / ns.kT)
    beta = 1.0 / ns.kT
    chi_tau0 = _correlate(_band_function(ns, f, True), _band_function(ns, 1.0 - f, False), pb)
    chi_tau_beta = _correlate(_band_function(ns, 1.0 - f, True), _band_function(ns, f, False), pb)
    tail = (
        high_frequency_tail_coefficient(ns, pb)
        if compute_moments
        else np.zeros((n1, n2, pb.size, pb.size), dtype=np.complex128)
    )
    occ = np.einsum("ijan,ijn->a", np.abs(ns.evecs) ** 2, f) / float(n1 * n2)
    key = str(method).strip().lower()
    if key == "direct":
        x0 = _direct(ns, pb, omegas)
        nt = None
        dtw = None
    elif key == "fft":
        nt = default_n_tau(ns, nm) if n_tau is None else int(n_tau)
        if nt < 4 * nm:
            raise ValueError("n_tau must be at least 4 * n_matsubara.")
        dtau = beta / nt
        dtw = dtau * float(np.max(ns.xi) - np.min(ns.xi))
        theta = omegas * dtau
        safe = np.where(theta == 0.0, 1.0, theta)
        atten = np.where(theta == 0.0, 1.0, 2.0 * (1.0 - np.cos(safe)) / safe**2)
        # end-point weight of the piecewise-linear interpolant; chi0(tau) of pairs of different orbitals is
        # not periodic (chi0(0+) - chi0(beta-) is a commutator), so tau = 0 and tau = beta are kept separately
        edge = np.where(theta == 0.0, 0.5, (1.0 + 1j * safe - np.exp(1j * safe)) / safe**2)
        x0 = np.zeros((mc, n1, n2, pb.size, pb.size), dtype=np.complex128)
        log_f = -np.logaddexp(0.0, ns.xi * beta)  # log f
        log_h = -np.logaddexp(0.0, -ns.xi * beta)  # log (1 - f)
        for j in range(nt + 1):
            tau = j * dtau
            chi = _correlate(
                _band_function(ns, np.exp(tau * ns.xi + log_f), True),
                _band_function(ns, np.exp(-tau * ns.xi + log_h), False),
                pb,
            )
            if j == 0:
                phase = edge * dtau
            elif j == nt:
                phase = np.conj(edge) * dtau  # exp(i Omega beta) = 1
            else:
                phase = atten * dtau * np.exp(1j * omegas * tau)
            x0 += phase[:, None, None, None, None] * chi[None]
    elif key == "filon":
        n_f = int(tau_f.size)
        # end nodes reuse chi0(0+) and chi0(beta-); no periodicity is assumed
        x0 = np.empty((mc, n1, n2, pb.size, pb.size), dtype=np.complex128)  # C order, so the reshape below is a view
        x0[...] = wts[:, 0, None, None, None, None] * chi_tau0[None] + wts[:, -1, None, None, None, None] * chi_tau_beta[None]
        x0f = x0.reshape(mc, -1)
        log_f = -np.logaddexp(0.0, ns.xi * beta)
        log_h = -np.logaddexp(0.0, -ns.xi * beta)
        col = 65536  # bounded temporaries
        for j0 in range(1, n_f - 1, 16):  # same batch size as the C++ kernel
            jb = min(16, n_f - 1 - j0)
            chib = np.stack(
                [
                    _correlate(
                        _band_function(ns, np.exp(tau_f[j] * ns.xi + log_f), True),
                        _band_function(ns, np.exp(-tau_f[j] * ns.xi + log_h), False),
                        pb,
                    ).reshape(-1)
                    for j in range(j0, j0 + jb)
                ]
            )
            for c0 in range(0, chib.shape[1], col):
                x0f[:, c0 : c0 + col] += wts[:, j0 : j0 + jb] @ chib[:, c0 : c0 + col]
        nt = n_f
        dtw = float(np.max(np.diff(tau_f)) * float(np.max(ns.xi) - np.min(ns.xi)))
    else:
        raise ValueError("method must be 'fft', 'filon' or 'direct'.")
    return DynamicSusceptibility(
        x0=x0, omegas=omegas, tail=tail, chi_tau0=chi_tau0, pairs=pb, kT=float(ns.kT), method=key, n_tau=nt, dtau_times_bandwidth=dtw,
        orbital_occupations_per_spin=np.real(occ), chi_tau_beta=chi_tau_beta,
        tau_quadrature=(None if quad is None else {**quad, "backend": "numpy"}),
    )


def _tail_sum(n_start: int, power: int) -> float:
    """`sum_{j >= n_start} j^(-power)` (direct sum plus Euler-Maclaurin remainder)."""
    j = np.arange(n_start, n_start + 2000, dtype=np.float64)
    m = float(n_start + 2000)
    return float(np.sum(j ** (-power))) + m ** (1 - power) / (power - 1) - 0.5 * m ** (-power)


def audit_dynamic_susceptibility(dyn: DynamicSusceptibility, ns: NormalState, *, tol_static: float = 2.0e-2) -> Dict[str, Any]:
    """
    Checks that do not need a second calculation:

      * `static_rel`: `X0(i Omega = 0)` against the static `bare_susceptibility` (measures the `tau`
        discretization error of the FFT route; machine precision for `direct`);
      * `tail_rel`: `Omega^2 X0` at the largest frequency against the analytic `C2` (how far the
        cutoff is into the asymptotic regime; informational);
      * `sum_rule_rel`: `kT sum_j X0(i Omega_j)` closed with the `C2` tail against
        `[chi0(tau = 0^+) + chi0(tau = beta^-)] / 2` (the two limits differ only for pairs of different orbitals);
      * `local_sum_rule_abs`: `(1/N) sum_q chi0_{(aa),(aa)}(tau = 0) = n_a (1 - n_a)` per spin (Wick).
    """
    static = bare_susceptibility(ns, dyn.pairs).x0
    scale = max(float(np.max(np.abs(static))), 1.0e-300)
    static_rel = float(np.max(np.abs(dyn.x0[0] - static))) / scale
    nm = dyn.n_matsubara
    out: Dict[str, Any] = {"static_rel": static_rel, "tol_static": float(tol_static), "n_matsubara": nm, "method": dyn.method}
    if nm > 1:
        om = float(dyn.omegas[-1])
        tscale = max(float(np.max(np.abs(dyn.tail))), 1.0e-300)
        c1 = np.zeros_like(dyn.tail) if dyn.chi_tau_beta is None else (dyn.chi_tau_beta - dyn.chi_tau0)
        x0_sub = dyn.x0[-1] - c1 / (1j * om)
        out["tail_rel"] = float(np.max(np.abs(om * om * x0_sub - dyn.tail))) / tscale
    herm = dyn.x0[1:] + np.conj(np.swapaxes(dyn.x0[1:], -1, -2))
    total = dyn.kT * (dyn.x0[0] + np.sum(herm, axis=0))
    total = total + dyn.kT * 2.0 * dyn.tail * _tail_sum(nm, 2) / (2.0 * math.pi * dyn.kT) ** 2
    # the symmetric frequency sum converges to the mean of the two one-sided limits
    target = dyn.chi_tau0 if dyn.chi_tau_beta is None else 0.5 * (dyn.chi_tau0 + dyn.chi_tau_beta)
    out["sum_rule_rel"] = float(np.max(np.abs(total - target))) / max(float(np.max(np.abs(target))), 1.0e-300)
    dens = dyn.pairs.density_indices()
    n1, n2 = dyn.chi_tau0.shape[:2]
    local = np.real(np.sum(dyn.chi_tau0[:, :, dens, dens], axis=(0, 1))) / float(n1 * n2)
    n = dyn.orbital_occupations_per_spin
    out["local_sum_rule_abs"] = float(np.max(np.abs(local - n * (1.0 - n)))) if n.size == len(dens) else None
    out["dtau_times_bandwidth"] = dyn.dtau_times_bandwidth
    out["passed"] = bool(static_rel <= tol_static and (out["local_sum_rule_abs"] is None or out["local_sum_rule_abs"] <= 1.0e-9))
    return out


def matsubara_rpa(
    dyn: DynamicSusceptibility,
    kernel: InteractionKernel,
    *,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    `chi_s(q, i Omega_j) = [1 - X0 U^s]^{-1} X0` and `chi_c = [1 + X0 U^c]^{-1} X0` at every stored
    frequency. Refused when the paramagnet is unstable in the static limit.
    """
    if dyn.omegas.size == 0 or abs(float(dyn.omegas[0])) > 1.0e-12 * max(float(dyn.kT), 1.0):
        raise ValueError(
            "matsubara_rpa requires the static bosonic frequency Omega_0 = 0 as the first entry "
            f"(got omegas[0] = {float(dyn.omegas[0]) if dyn.omegas.size else 'empty'}); "
            "call matsubara_bare_susceptibility with m_start=0."
        )
    if dyn.x0.ndim != 5 or dyn.x0.shape[3] != dyn.pairs.size or dyn.x0.shape[4] != dyn.pairs.size:
        raise ValueError(
            f"matsubara_rpa expects dyn.x0 shape (nm, n1, n2, {dyn.pairs.size}, {dyn.pairs.size}), "
            f"got {tuple(dyn.x0.shape)}."
        )
    if kernel.pairs.num_orb != dyn.pairs.num_orb or kernel.pairs.size != dyn.pairs.size:
        raise ValueError(
            f"matsubara_rpa orbital/pair mismatch: dyn has num_orb={dyn.pairs.num_orb} "
            f"(P={dyn.pairs.size}), kernel has num_orb={kernel.pairs.num_orb} (P={kernel.pairs.size})."
        )
    n1, n2 = dyn.x0.shape[1:3]
    u_s, u_c = kernel.matrices_at(_q_grid(n1, n2))
    expected_u_shape = (n1, n2, dyn.pairs.size, dyn.pairs.size)
    if u_s.shape != expected_u_shape or u_c.shape != expected_u_shape:
        raise ValueError(
            f"matsubara_rpa expects interaction matrices of shape {expected_u_shape}, "
            f"got u_spin={tuple(u_s.shape)}, u_charge={tuple(u_c.shape)}."
        )
    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None:
        rc = cpp_mod.matsubara_rpa_cpp(
            x0=np.ascontiguousarray(dyn.x0, dtype=np.complex128),
            u_spin=np.ascontiguousarray(u_s, dtype=np.complex128),
            u_charge=np.ascontiguousarray(u_c, dtype=np.complex128),
        )
        a_s = float(rc["alpha_spin"])
        a_c = float(rc["alpha_charge"])
        if not bool(rc["stable"]):
            raise FluctuationPairingRefusal(
                f"Paramagnetic state unstable (alpha_S = {a_s:.4f}, alpha_C = {a_c:.4f}): dynamic RPA is not defined.",
                {"reason": "stoner_unstable", "alpha_spin": a_s, "alpha_charge": a_c},
            )
        return {
            "chi_spin": np.asarray(rc["chi_spin"], dtype=np.complex128),
            "chi_charge": np.asarray(rc["chi_charge"], dtype=np.complex128),
            "alpha_spin": a_s,
            "alpha_charge": a_c,
            "u_spin": u_s,
            "u_charge": u_c,
        }
    x_static = 0.5 * (dyn.x0[0] + np.conj(np.swapaxes(dyn.x0[0], -1, -2)))
    d, v = np.linalg.eigh(x_static)
    root = (v * np.sqrt(np.maximum(d, 0.0))[..., None, :]) @ np.conj(np.swapaxes(v, -1, -2))
    a_s = float(np.max(np.linalg.eigvalsh(0.5 * (root @ u_s @ root + np.conj(np.swapaxes(root @ u_s @ root, -1, -2))))))
    a_c = float(np.max(np.linalg.eigvalsh(-0.5 * (root @ u_c @ root + np.conj(np.swapaxes(root @ u_c @ root, -1, -2))))))
    if a_s >= 1.0 or a_c >= 1.0:
        raise FluctuationPairingRefusal(
            f"Paramagnetic state unstable (alpha_S = {a_s:.4f}, alpha_C = {a_c:.4f}): dynamic RPA is not defined.",
            {"reason": "stoner_unstable", "alpha_spin": a_s, "alpha_charge": a_c},
        )
    eye = np.eye(dyn.pairs.size, dtype=np.complex128)
    chi_s = np.linalg.solve(eye - dyn.x0 @ u_s[None], dyn.x0)
    chi_c = np.linalg.solve(eye + dyn.x0 @ u_c[None], dyn.x0)
    return {"chi_spin": chi_s, "chi_charge": chi_c, "alpha_spin": a_s, "alpha_charge": a_c, "u_spin": u_s, "u_charge": u_c}


def leading_spin_mode_width(dyn: DynamicSusceptibility, kernel: InteractionKernel) -> Dict[str, Any]:
    """
    Frequency width of the leading (near-critical) spin mode: the eigenvector `v` of the largest
    eigenvalue of `chi_s(q, 0)` over the mesh, its static weight `v^dagger chi_s(q, 0) v`, the
    fraction left at the first bosonic frequency (`retention`) and, assuming a relaxational form
    `chi(i Omega) = chi(0) / (1 + |Omega| / Gamma)`, the width `Gamma = Omega_1 r / (1 - r)`.

    As `alpha_S -> 1` the static weight diverges like `1 / (1 - alpha_S)` while `Gamma` shrinks in
    proportion: a static vertex therefore overweights pairing channels mediated by this mode.
    Needs at least two stored frequencies; the width is a two-point estimate, resolved no finer
    than `Omega_1 = 2 pi kT`.
    """
    if dyn.n_matsubara < 2:
        raise ValueError("leading_spin_mode_width needs n_matsubara >= 2.")
    rpa = matsubara_rpa(dyn, kernel)
    chi0 = rpa["chi_spin"][0]
    herm = 0.5 * (chi0 + np.conj(np.swapaxes(chi0, -1, -2)))
    vals, vecs = np.linalg.eigh(herm)
    n1, n2 = vals.shape[:2]
    flat = int(np.argmax(vals[:, :, -1]))
    i, j = flat // n2, flat % n2
    v = vecs[i, j, :, -1]
    s0 = float(vals[i, j, -1])
    s1 = float(np.real(np.vdot(v, rpa["chi_spin"][1][i, j] @ v)))
    r = s1 / s0 if s0 > 0.0 else float("nan")
    om1 = float(dyn.omegas[1])
    dens = dyn.pairs.density_indices()
    return {
        "q_frac": [i / float(n1), j / float(n2)],
        "chi_static": s0,
        "retention_at_first_boson": r,
        "omega_1": om1,
        "gamma": om1 * r / (1.0 - r) if 0.0 < r < 1.0 else float("nan"),
        "density_weights": [float(abs(v[d]) ** 2) for d in dens],
        "alpha_spin": float(rpa["alpha_spin"]),
        "note": "two-point relaxational estimate; not resolved below Omega_1 = 2 pi kT",
    }


def equal_time_correlations(dyn: DynamicSusceptibility, kernel: InteractionKernel, *, orbital_density: Sequence[float] | None = None) -> Dict[str, Any]:
    """
    Equal-time RPA correlators from the frequency sum
    `S(q) = chi0(q, tau = 0) + kT sum_j [chi_RPA(i Omega_j) - X0(i Omega_j)]` (the difference decays as
    `1 / Omega^4`; its tail is closed with `+/- C2 U C2 / Omega^4` and reported as `tail_fraction`).

    Returns orbital-resolved `spin_zz[q]` (`<S^z_a S^z_b>`, connected) and `charge[q]` (`<dn_a dn_b>`),
    their real-space transforms `*_r[R1, R2, a, b]` (orbital `a` in cell 0, `b` in cell `R`), the local
    moment `<S^z_a^2>`, and the double occupancy of single-orbital sites from the spin channel
    (`n/2 - 2 <S_z^2>`) and from the charge channel (`(<dn^2> + n^2 - n) / 2`). The two agree to
    first order in `U`; their difference measures the Pauli-principle violation of RPA.
    """
    rpa = matsubara_rpa(dyn, kernel)
    nm = dyn.n_matsubara
    n1, n2 = dyn.x0.shape[1:3]
    nq = n1 * n2
    w2 = dyn.kT * 2.0 * _tail_sum(nm, 2) / (2.0 * math.pi * dyn.kT) ** 2
    w4 = dyn.kT * 2.0 * _tail_sum(nm, 4) / (2.0 * math.pi * dyn.kT) ** 4
    c1 = None if dyn.chi_tau_beta is None else (dyn.chi_tau_beta - dyn.chi_tau0)
    res: Dict[str, Any] = {"alpha_spin": rpa["alpha_spin"], "alpha_charge": rpa["alpha_charge"], "n_matsubara": nm}
    dens = dyn.pairs.density_indices()
    sums: Dict[str, np.ndarray] = {}
    for name, chi, u, sign in (("spin", rpa["chi_spin"], rpa["u_spin"], 1.0), ("charge", rpa["chi_charge"], rpa["u_charge"], -1.0)):
        delta = chi - dyn.x0
        part = delta[0] + np.sum(delta[1:] + np.conj(np.swapaxes(delta[1:], -1, -2)), axis=0)
        tail = sign * w4 * (dyn.tail @ u @ dyn.tail)
        if c1 is not None:
            tail = tail - sign * w2 * (c1 @ u @ c1)
        total = dyn.chi_tau0 + dyn.kT * part + tail
        sums[name] = 0.5 * (total + np.conj(np.swapaxes(total, -1, -2)))
        corr = float(np.max(np.abs(dyn.kT * part + tail)))
        res[f"{name}_tail_fraction"] = float(np.max(np.abs(tail))) / max(corr, 1.0e-300) if corr > 0.0 else 0.0
    spin = 0.5 * sums["spin"][:, :, dens, :][:, :, :, dens]
    charge = 2.0 * sums["charge"][:, :, dens, :][:, :, :, dens]
    res["spin_zz"] = spin
    res["charge"] = charge
    # chi_ab(q) = sum_R chi(a 0; b R) exp(2 pi i q.R)  ->  chi(a 0; b R) = (1/N) sum_q exp(-2 pi i q.R) chi_ab(q)
    res["spin_zz_r"] = np.real(np.fft.fft2(spin, axes=(0, 1))) / float(nq)
    res["charge_r"] = np.real(np.fft.fft2(charge, axes=(0, 1))) / float(nq)
    m = len(dens)
    s_loc = np.array([res["spin_zz_r"][0, 0, a, a] for a in range(m)])
    c_loc = np.array([res["charge_r"][0, 0, a, a] for a in range(m)])
    res["local_moment_sz2"] = s_loc
    n_orb = 2.0 * dyn.orbital_occupations_per_spin if orbital_density is None else np.asarray(orbital_density, dtype=np.float64)
    if n_orb.size == m:
        res["double_occupancy_from_spin"] = 0.5 * n_orb - 2.0 * s_loc
        res["double_occupancy_from_charge"] = 0.5 * (c_loc + n_orb * n_orb - n_orb)
        res["double_occupancy_uncorrelated"] = 0.25 * n_orb * n_orb
        res["pauli_violation"] = float(np.max(np.abs(res["double_occupancy_from_spin"] - res["double_occupancy_from_charge"])))
    res["note"] = "RPA equal-time correlators: exact to first order in an on-site U, not beyond; not a statement about T_c."
    return res
