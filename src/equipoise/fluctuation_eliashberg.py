r"""
Frequency-dependent linearized Eliashberg equation on the Fermi surface (non-self-consistent).

Extends the static gap equation of `fluctuation_pairing` by the Matsubara-frequency dependence of
the RPA vertex and by the normal self-energy (mass renormalization `Z`), keeping the momenta on
the Fermi surface. After the energy integration normal to the Fermi surface
(`int dxi G G = pi / (Z |omega|)`, wide-band limit):

    Z_i(n)       = 1 + (pi kT / omega_n) sum_{n'} sum_j w_j V^Z_ij(omega_n - omega_n') sgn(omega_n'),
    lambda phi_i(n) = - pi kT sum_{n'} sum_j Gamma_ij(omega_n - omega_n') w_j phi_j(n') / (|omega_n'| Z_j(n')),

with `phi = Delta Z`, `w_j = dl / |grad xi|`, `Gamma` the singlet / triplet pairing vertex of
`pairing_vertex` evaluated with `chi(q, i Omega)`, and the normal vertex

    V^n(q, i Omega) = (3/2) U^s [chi_s - (1/2) chi_0] U^s + (1/2) U^c [chi_c - (1/2) chi_0] U^c,
    V^Z_ij = sum_{PQ} x_P^* V^n_{PQ}(k_i - k_j) x_Q,   x_P = conj(u_{P1}(k_j)) u_{P2}(k_i)

(single band: `(3/2) U^2 chi_s + (1/2) U^2 chi_c - U^2 chi_0`). Only even-frequency solutions are
kept (`phi(-omega) = phi(omega)`), so the equation is solved on `omega_n > 0` with the kernel
`K(|n - n'|) + K(n + n' + 1)`.

Checks built in or tested:

  * static vertex, `Z = 1`: the eigenvalues are exactly `lambda_static * L`,
    `L = sum_{n < N} 2 / (2n + 1)`, with the same gap functions (same ranking as the static equation);
  * isotropic Einstein-phonon kernel: the strong-coupling limit `T_c = 0.1827 Omega_E sqrt(lambda)`;
  * matrix-free Lanczos against dense diagonalization.

Scope. Bare `G_0` and RPA vertex (no self-consistency, i.e. not FLEX); momenta on the Fermi
surface; wide-band energy integration; even frequency only. The eigenvalue depends on temperature
and on the Matsubara cutoff (logarithmically when the frequency-independent part of the vertex does
not vanish in the channel); `lambda = 1` is the instability condition *of this approximation* and
is not reported as a transition temperature of a material.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from .fluctuation_dynamic import (
    DynamicSusceptibility,
    _tail_sum,
    audit_dynamic_susceptibility,
    leading_spin_mode_width,
    matsubara_bare_susceptibility,
)
from .fluctuation_pairing import (
    FermiSurface,
    FluctuationPairingRefusal,
    GapSolution,
    InteractionKernel,
    NormalState,
    _bilinear,
    _try_load_rpa_cpp,
    bare_susceptibility,
    classify_pairing_symmetry,
    fermi_surface,
    pairing_vertex,
    solve_linearized_gap,
    stoner_factors,
)

__all__ = [
    "EliashbergSolution",
    "static_log_factor",
    "interpolate_eliashberg_gap_matsubara",
    "solve_linearized_eliashberg",
    "projected_normal_vertex",
    "dynamic_vertices",
    "streamed_dynamic_vertices",
    "channel_frequency_profiles",
    "run_linearized_eliashberg",
]


@dataclass
class EliashbergSolution:
    eigenvalues: np.ndarray  # descending
    phi: np.ndarray  # (n_eig, N, n_fs): anomalous self-energy phi = Delta Z on omega_n > 0
    z: np.ndarray  # (N, n_fs)
    omegas: np.ndarray  # (N,) fermionic omega_n = (2n + 1) pi kT
    kT: float
    method: str
    iterations: int
    residuals: np.ndarray
    warm_started: bool = False

    def gap(self, index: int = 0) -> np.ndarray:
        """`Delta_i(n) = phi_i(n) / Z_i(n)`."""
        return self.phi[int(index)] / self.z


def interpolate_eliashberg_gap_matsubara(
    sol_or_phi: EliashbergSolution | np.ndarray,
    *,
    target_kT: float,
    target_n_matsubara: int,
    n_fs_expected: int | None = None,
    prev_kT: float | None = None,
    max_modes: int = 4,
) -> np.ndarray | None:
    """
    Combines up to `max_modes` eigenmodes of a previous `EliashbergSolution` (or `(N_old, n_fs)` /
    `(K, N_old, n_fs)` array) and interpolates `phi(omega_n)` across positive fermionic Matsubara
    grids `(prev_kT, N_old) -> (target_kT, target_n_matsubara)`. Returns `None` if Fermi-surface
    contour size `n_fs` changed across temperatures so callers gracefully fall back to a random seed.
    """
    if isinstance(sol_or_phi, EliashbergSolution):
        arr = np.asarray(sol_or_phi.phi, dtype=np.float64)
        kt_old = float(sol_or_phi.kT) if prev_kT is None else float(prev_kT)
    else:
        arr = np.asarray(sol_or_phi, dtype=np.float64)
        kt_old = float(target_kT) if prev_kT is None else float(prev_kT)

    if arr.ndim == 2:
        phi_comb = arr
    elif arr.ndim == 3:
        k_use = max(1, min(int(max_modes), int(arr.shape[0])))
        weights = (0.45 ** np.arange(k_use, dtype=np.float64)).reshape(k_use, 1, 1)
        phi_comb = np.sum(weights * arr[:k_use], axis=0)
    else:
        raise ValueError(f"Expected 2D or 3D Eliashberg phi array, got shape {arr.shape}.")

    n_old, nf_old = int(phi_comb.shape[0]), int(phi_comb.shape[1])
    if n_fs_expected is not None and nf_old != int(n_fs_expected):
        return None
    n_new = int(target_n_matsubara)
    kt_new = float(target_kT)
    if n_old == n_new and abs(kt_old - kt_new) <= 1.0e-15 * max(1.0, abs(kt_new)):
        return phi_comb.copy()

    w_old = (2.0 * np.arange(n_old, dtype=np.float64) + 1.0) * math.pi * kt_old
    w_new = (2.0 * np.arange(n_new, dtype=np.float64) + 1.0) * math.pi * kt_new
    phi_new = np.empty((n_new, nf_old), dtype=np.float64)
    idx = np.searchsorted(w_old, w_new)
    below = idx == 0
    above = idx >= n_old
    inside = ~(below | above)
    if np.any(below):
        # Even-frequency gap: d phi / d omega |_{omega=0} == 0 -> flat low-frequency continuation
        phi_new[below] = phi_comb[0][None, :]
    if np.any(above):
        phi_new[above] = phi_comb[-1][None, :]
    if np.any(inside):
        i_hi = idx[inside]
        i_lo = i_hi - 1
        alpha = (w_new[inside] - w_old[i_lo]) / (w_old[i_hi] - w_old[i_lo])
        phi_new[inside] = (1.0 - alpha[:, None]) * phi_comb[i_lo] + alpha[:, None] * phi_comb[i_hi]
    return phi_new


def static_log_factor(n_matsubara: int) -> float:
    """`L = pi kT sum_{|omega_n| < cutoff} 1 / |omega_n| = sum_{n < N} 2 / (2n + 1)`."""
    return float(np.sum(2.0 / (2.0 * np.arange(int(n_matsubara)) + 1.0)))


def _extend(kernel: np.ndarray, n_needed: int, kT: float, asymptote: np.ndarray | float) -> Tuple[np.ndarray, float]:
    """
    Extends `kernel[m]` (bosonic `m = 0 .. M-1`) to `n_needed` frequencies with the tail
    `K(m) = K_inf + [K(M-1) - K_inf] (Omega_{M-1} / Omega_m)^2`. Returns the array and the relative
    size `|K(last) - K_inf| / |K(0) - K_inf|` of the frequency-dependent vertex at the highest
    stored bosonic frequency.
    """
    k = np.asarray(kernel, dtype=np.float64)
    m_have = k.shape[0]
    inf = np.broadcast_to(np.asarray(asymptote, dtype=np.float64), k.shape[1:])
    denom = max(float(np.max(np.abs(k[0] - inf))), 1.0e-300)
    if m_have >= n_needed:
        k_use = k[:n_needed]
        if n_needed < 2 or float(np.max(np.abs(k_use - k_use[0:1]))) <= 1.0e-12 * max(float(np.max(np.abs(k_use[0]))), 1.0e-300):
            return k_use, 0.0
        frac = float(np.max(np.abs(k_use[-1] - inf))) / denom
        return k_use, frac
    if m_have < 2:
        raise ValueError("At least two bosonic frequencies are needed to extrapolate the kernel.")
    last = k[-1] - inf
    ms = np.arange(m_have, n_needed, dtype=np.float64)
    ext = inf[None] + last[None] * ((m_have - 1.0) / ms)[:, None, None] ** 2
    frac = float(np.max(np.abs(last))) / denom
    return np.concatenate([k, ext], axis=0), frac


def _lanczos_single_pass(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim: int,
    n_eig: int,
    *,
    max_iter: int,
    tol: float,
    v0: np.ndarray,
    deflate_basis: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Single-vector reorthogonalized Lanczos pass, optionally deflated against orthonormal rows `deflate_basis`."""
    v = np.array(v0, dtype=np.float64, copy=True).reshape(dim)
    if deflate_basis is not None and deflate_basis.shape[0] > 0:
        for _ in range(2):
            v = v - deflate_basis.T @ (deflate_basis @ v)
    nv = float(np.linalg.norm(v))
    if nv <= 1.0e-13:
        return np.zeros(0), np.zeros((0, dim)), 0, np.zeros(0)
    v /= nv
    basis = [v]
    alphas: List[float] = []
    betas: List[float] = []
    vals = np.zeros(0)
    vecs = np.zeros((0, 0))
    res = np.zeros(0)
    avail = dim - (deflate_basis.shape[0] if deflate_basis is not None else 0)
    k_max = min(int(max_iter), max(1, avail))
    for it in range(1, k_max + 1):
        w = matvec(basis[-1])
        if deflate_basis is not None and deflate_basis.shape[0] > 0:
            for _ in range(2):
                w = w - deflate_basis.T @ (deflate_basis @ w)
        alphas.append(float(basis[-1] @ w))
        q = np.array(basis)
        for _ in range(2):
            w = w - q.T @ (q @ w)
        if deflate_basis is not None and deflate_basis.shape[0] > 0:
            w = w - deflate_basis.T @ (deflate_basis @ w)
        beta = float(np.linalg.norm(w))
        t = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        vals, vecs = np.linalg.eigh(t)
        take = min(n_eig, it)
        res = np.abs(beta * vecs[-1, -take:])[::-1]
        scale = max(float(np.max(np.abs(vals))), 1.0e-300)
        if (it >= n_eig and float(np.max(res)) <= tol * scale) or beta <= 1.0e-14 * scale or it == k_max:
            q = np.array(basis)
            order = np.argsort(vals)[::-1][:take]
            return vals[order], (vecs[:, order].T @ q), it, res
        betas.append(beta)
        basis.append(w / beta)
    raise RuntimeError("unreachable")


def _lanczos_largest(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim: int,
    n_eig: int,
    *,
    max_iter: int,
    tol: float,
    seed: int,
    v0: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Largest eigenpairs of a real symmetric operator via deflated multi-vector Lanczos with full
    reorthogonalization so degenerate subspaces (e.g. 2D E_u doublets) are resolved completely.
    """
    k_want = min(int(n_eig), int(dim))
    if v0 is not None:
        v_init = np.array(v0, dtype=np.float64, copy=True).reshape(dim)
    else:
        v_init = np.random.default_rng(int(seed)).standard_normal(dim)
    vals0, vecs0, it0, res0 = _lanczos_single_pass(
        matvec, dim, k_want, max_iter=max_iter, tol=tol, v0=v_init, deflate_basis=None
    )
    if k_want <= 1 or int(max_iter) < 2 or vals0.size == 0:
        return vals0, vecs0, it0, res0
    scale = max(float(np.max(np.abs(vals0))), 1.0e-300)
    # If the first pass did not converge (e.g. tiny max_iter), return directly without extra passes
    if float(np.max(res0)) > max(10.0 * float(tol), 1.0e-4) * scale:
        return vals0, vecs0, it0, res0

    bank_vals: List[float] = [float(x) for x in vals0]
    bank_vecs: List[np.ndarray] = [vecs0[i].copy() for i in range(vecs0.shape[0])]
    bank_res: List[float] = [float(x) for x in res0]
    total_it = int(it0)

    # Deflated passes orthogonal to locked eigenvectors until no new competitive eigenvalue appears
    for p_idx in range(k_want):
        if len(bank_vecs) >= dim:
            break
        u_mat = np.array(bank_vecs, dtype=np.float64)
        v_try = np.random.default_rng(int(seed) + 1009 * (p_idx + 1)).standard_normal(dim)
        vp, vecp, itp, resp = _lanczos_single_pass(
            matvec, dim, k_want, max_iter=max_iter, tol=tol, v0=v_try, deflate_basis=u_mat
        )
        total_it += int(itp)
        if vp.size == 0:
            break
        scale = max(scale, float(np.max(np.abs(vp))))
        cutoff = sorted(bank_vals, reverse=True)[k_want - 1] if len(bank_vals) >= k_want else -float("inf")
        if len(bank_vals) >= k_want and float(vp[0]) <= cutoff - 1.0e-9 * scale:
            break
        added = 0
        for i in range(vp.size):
            if len(bank_vals) >= k_want and float(vp[i]) <= cutoff - 1.0e-9 * scale:
                continue
            cand = vecp[i].copy()
            u_cur = np.array(bank_vecs, dtype=np.float64)
            for _ in range(2):
                cand = cand - u_cur.T @ (u_cur @ cand)
            nc = float(np.linalg.norm(cand))
            if nc > 0.5:
                bank_vecs.append(cand / nc)
                bank_vals.append(float(vp[i]))
                bank_res.append(float(resp[i]))
                added += 1
        if added == 0:
            break

    order = np.argsort(bank_vals)[::-1][:k_want]
    out_vals = np.array([bank_vals[i] for i in order], dtype=np.float64)
    out_vecs = np.array([bank_vecs[i] for i in order], dtype=np.float64)
    out_res = np.array([bank_res[i] for i in order], dtype=np.float64)
    return out_vals, out_vecs, total_it, out_res


def solve_linearized_eliashberg(
    weights: Sequence[float],
    pairing_kernel: np.ndarray,
    *,
    kT: float,
    n_matsubara: int,
    normal_kernel: np.ndarray | None = None,
    pairing_asymptote: np.ndarray | float = 0.0,
    n_eig: int = 4,
    method: str = "lanczos",
    max_iter: int = 300,
    tol: float = 1.0e-10,
    seed: int = 0,
    initial_gap: EliashbergSolution | np.ndarray | None = None,
    initial_gap_kT: float | None = None,
    warm_start_noise: float = 0.03,
    use_cpp: bool = True,
) -> Tuple[EliashbergSolution, Dict[str, Any]]:
    """
    Solves the even-frequency linearized Eliashberg equation for kernels given on bosonic
    frequencies `m = 0 .. M-1` (`pairing_kernel[m, i, j]`, `normal_kernel[m, i, j]`, real, the
    pairing kernel symmetric in `(i, j)`). `2 N` bosonic frequencies are needed for `N` fermionic
    ones; missing ones are extrapolated with a `1 / Omega^2` tail towards `pairing_asymptote` (the
    frequency-independent part of the vertex) and towards zero for the normal kernel.
    `normal_kernel=None` sets `Z = 1`. `method`: `"lanczos"` (matrix-free) or `"dense"`.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    nf = w.size
    n = int(n_matsubara)
    if n < 1:
        raise ValueError("n_matsubara must be >= 1.")
    kt = float(kT)
    k_ext, frac_k = _extend(pairing_kernel, 2 * n, kt, pairing_asymptote)
    if k_ext.shape[1:] != (nf, nf):
        raise ValueError("pairing_kernel must have shape (M, n_fs, n_fs).")
    k_ext = 0.5 * (k_ext + np.swapaxes(k_ext, 1, 2))
    omegas = (2.0 * np.arange(n) + 1.0) * math.pi * kt
    idx_minus = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    idx_plus = np.arange(n)[:, None] + np.arange(n)[None, :] + 1
    z = np.ones((n, nf))
    frac_z = 0.0
    if normal_kernel is not None:
        v_ext, frac_z = _extend(normal_kernel, 2 * n, kt, 0.0)
        a = v_ext @ w  # (2N, n_fs)
        z = 1.0 + (math.pi * kt / omegas)[:, None] * np.sum(a[idx_minus] - a[idx_plus], axis=1)
        if float(np.min(z)) <= 0.0:
            raise FluctuationPairingRefusal(
                "Z <= 0: the normal vertex is not positive enough for the quasiparticle picture of this approximation.",
                {"reason": "negative_mass_renormalization", "min_z": float(np.min(z))},
            )
    sa = np.sqrt(w[None, :] / (omegas[:, None] * z))  # sqrt(w_j / (omega_n Z_j(n)))
    pref = -math.pi * kt

    def matvec(y: np.ndarray) -> np.ndarray:
        x = sa * y.reshape(n, nf)
        out = np.empty((n, nf))
        for i in range(n):
            out[i] = np.einsum("pij,pj->i", k_ext[idx_minus[i]] + k_ext[idx_plus[i]], x)
        return (pref * sa * out).reshape(-1)

    key = str(method).strip().lower()
    if key not in ("lanczos", "dense"):
        raise ValueError("method must be 'lanczos' or 'dense'.")
    dim = n * nf
    v_rand = np.random.default_rng(int(seed)).standard_normal(dim) if dim > 0 else np.zeros(0, dtype=np.float64)
    used_warm = False
    v0 = v_rand
    if initial_gap is not None and dim > 0 and key == "lanczos":
        phi_w = interpolate_eliashberg_gap_matsubara(
            initial_gap,
            target_kT=kt,
            target_n_matsubara=n,
            n_fs_expected=nf,
            prev_kT=initial_gap_kT,
        )
        if phi_w is not None:
            y_warm = (sa * phi_w).reshape(dim)
            nw = float(np.linalg.norm(y_warm))
            nr = float(np.linalg.norm(v_rand))
            if nw > 1.0e-30:
                noise = max(0.0, float(warm_start_noise))
                v0 = (y_warm / nw) + (noise * (v_rand / max(nr, 1.0e-300)) if noise > 0.0 else 0.0)
                used_warm = True

    effective_key = "dense" if (key == "lanczos" and dim <= 1024) else key
    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and dim > 0 and effective_key != "dense":
        rc = cpp_mod.solve_linearized_eliashberg_cpp(
            k_ext=np.ascontiguousarray(k_ext, dtype=np.float64),
            sa=np.ascontiguousarray(sa, dtype=np.float64),
            pref=float(pref),
            n_eig=min(int(n_eig), dim),
            method=effective_key,
            max_iter=int(max_iter),
            tol=float(tol),
            v0=np.ascontiguousarray(v0, dtype=np.float64),
        )
        vals = np.asarray(rc["eigenvalues"], dtype=np.float64)
        y = np.asarray(rc["y_vecs"], dtype=np.float64)
        its = int(rc["iterations"])
        res = np.asarray(rc["residuals"], dtype=np.float64)
    elif effective_key == "dense":
        mat = np.empty((n, nf, n, nf))
        for i in range(n):
            mat[i] = np.transpose(k_ext[idx_minus[i]] + k_ext[idx_plus[i]], (1, 0, 2))
        mat = pref * sa[:, :, None, None] * mat * sa[None, None, :, :]
        mat = mat.reshape(dim, dim)
        mat = 0.5 * (mat + mat.T)
        vals, vecs = np.linalg.eigh(mat)
        order = np.argsort(vals)[::-1][: int(n_eig)]
        vals, y = vals[order], vecs[:, order].T
        its = 0
        res = np.linalg.norm(mat @ y.T - y.T * vals[None, :], axis=0)
    else:
        vals, y, its, res = _lanczos_largest(matvec, dim, min(int(n_eig), dim), max_iter=max_iter, tol=tol, seed=seed, v0=v0)
    phi = y.reshape(-1, n, nf) / sa[None]
    for a_idx in range(phi.shape[0]):
        piv = phi[a_idx, 0, int(np.argmax(np.abs(phi[a_idx, 0])))]
        nrm = math.sqrt(float(np.sum(w * phi[a_idx, 0] ** 2)))
        phi[a_idx] *= (1.0 if piv >= 0.0 else -1.0) / max(nrm, 1.0e-300)
    sol = EliashbergSolution(
        eigenvalues=np.asarray(vals),
        phi=phi,
        z=z,
        omegas=omegas,
        kT=kt,
        method=key,
        iterations=int(its),
        residuals=np.asarray(res),
        warm_started=used_warm,
    )
    info = {
        "n_matsubara": n,
        "n_boson_given": int(np.asarray(pairing_kernel).shape[0]),
        "n_boson_needed": 2 * n,
        "pairing_tail_fraction": frac_k,
        "normal_tail_fraction": frac_z,
        "dimension": dim,
        "warm_started": used_warm,
    }
    return sol, info


# =============================================================================
# Vertices from the dynamic RPA
# =============================================================================


def projected_normal_vertex(
    fs: FermiSurface,
    x0_grid: np.ndarray,
    kernel: InteractionKernel,
    *,
    max_chunk_bytes: int = 256 * 1024 * 1024,
    use_cpp: bool = True,
) -> np.ndarray:
    """
    `V^Z_ij = sum_{PQ} x_P^* V^n_PQ(k_i - k_j) x_Q` at one bosonic frequency (`x0_grid` is `X0(q, i Omega)`
    on the mesh), with `V^n = (3/2) U^s [chi_s - (1/2) X0] U^s + (1/2) U^c [chi_c - (1/2) X0] U^c`.
    `x` has the index structure of the bubble (`X0 = sum x x^dagger`), so this contraction is invariant
    under unitary orbital rotations. Complex in general; its real part enters `Z`.
    """
    pairs = kernel.pairs
    p = pairs.size
    n = fs.size
    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and n > 0:
        can_qdep = True
        du_s_fs = None
        du_c_fs = None
        if kernel.q_dependent is not None:
            if 16 * 2 * n * n * p * p <= int(max_chunk_bytes):
                q_all = (fs.k[:, None, :] - fs.k[None, :, :]).reshape(-1, 2)
                ds_raw, dc_raw = kernel.q_dependent(q_all)
                du_s_fs = np.ascontiguousarray(ds_raw, dtype=np.complex128).reshape(n, n, p, p)
                du_c_fs = np.ascontiguousarray(dc_raw, dtype=np.complex128).reshape(n, n, p, p)
            else:
                can_qdep = False
        if can_qdep:
            rc = cpp_mod.fermi_surface_vertices_cpp(
                x0_dyn=np.ascontiguousarray(np.asarray(x0_grid)[None, ...], dtype=np.complex128),
                k_fs=np.ascontiguousarray(fs.k, dtype=np.float64),
                evec_fs=np.ascontiguousarray(fs.evec, dtype=np.complex128),
                partner_fs=[],
                pair_first=[int(x) for x in pairs.first],
                pair_second=[int(x) for x in pairs.second],
                pair_transpose=[int(x) for x in pairs.transpose],
                u_spin=np.ascontiguousarray(kernel.u_spin, dtype=np.complex128),
                u_charge=np.ascontiguousarray(kernel.u_charge, dtype=np.complex128),
                u_bare=np.ascontiguousarray(kernel.u_bare, dtype=np.complex128),
                du_spin_fs=du_s_fs,
                du_charge_fs=du_c_fs,
                channel_is_singlet=True,
                compute_pairing=False,
                compute_normal=True,
                return_complex_static=True,
            )
            return np.asarray(rc["static_normal"], dtype=np.complex128)

    eye = np.eye(p, dtype=np.complex128)
    out = np.zeros((n, n), dtype=np.complex128)
    rows_per_chunk = max(1, int(max_chunk_bytes // max(1, 16 * 6 * n * p * p)))
    u_j = np.conj(fs.evec[:, pairs.first])
    u_i = fs.evec[:, pairs.second]
    for start in range(0, n, rows_per_chunk):
        stop = min(n, start + rows_per_chunk)
        q = fs.k[start:stop, None, :] - fs.k[None, :, :]
        x0q = _bilinear(x0_grid, q)
        us_q, uc_q = kernel.u_spin, kernel.u_charge
        if kernel.q_dependent is not None:
            d_s, d_c = kernel.q_dependent(q.reshape(-1, 2))
            us_q = us_q + np.asarray(d_s).reshape(q.shape[:2] + (p, p))
            uc_q = uc_q + np.asarray(d_c).reshape(q.shape[:2] + (p, p))
        chi_s = np.linalg.solve(eye - x0q @ us_q, x0q)
        chi_c = np.linalg.solve(eye + x0q @ uc_q, x0q)
        vn = 1.5 * (us_q @ (chi_s - 0.5 * x0q) @ us_q) + 0.5 * (uc_q @ (chi_c - 0.5 * x0q) @ uc_q)
        x = u_i[start:stop, None, :] * u_j[None, :, :]
        out[start:stop] = np.einsum("ijp,ijpq,ijq->ij", np.conj(x), vn, x)
    return out


def streamed_dynamic_vertices(
    ns: NormalState,
    fs: FermiSurface | None,
    kernel: InteractionKernel,
    *,
    n_boson: int,
    nk_fs: int = 16,
    channel: str = "singlet",
    include_z: bool = True,
    dynamic_method: str = "fft",
    n_tau: int | None = None,
    max_chunk_bytes: float = 512.0e6,
    force_chunk_size: int | None = None,
    tol_static_audit: float = 2.0e-2,
    use_cpp: bool = True,
    filon_tol: float = 1.0e-10,
) -> Dict[str, Any]:
    """
    Evaluates `X0(q, i Omega_m)` and projects the RPA pairing (`Gamma`) and normal (`V^Z`) vertices
    onto the Fermi surface in bounded-memory bosonic-frequency chunks `[m_start, m_start + chunk_m)`.

    * Checks static Stoner stability (`alpha_S < 1`, `alpha_C < 1`) immediately on chunk 0 (`m = 0`),
      aborting before computing higher bosonic frequencies when unstable.
    * Uses the global `n_tau` grid of `n_boson` across every chunk and accumulates the exact running
      Matsubara sum rule, producing bit-for-bit / `< 1e-14` identical vertices, `critical_spin_mode`,
      and `dynamic_audit` to unstreamed `matsubara_bare_susceptibility` + `dynamic_vertices` while
      bounding peak susceptibility memory for 6--8 orbital systems (such as 4-layer two-orbital stacks).
    * `dynamic_method="filon"` uses graded-panel `tau` nodes fixed by `beta`, the band width and
      `filon_tol` (not by `n_boson`), the same in every chunk; `n_tau` must then be `None`.
    """
    nb = int(n_boson)
    if nb < 1:
        raise ValueError("n_boson must be >= 1.")
    if int(kernel.pairs.num_orb) != int(ns.num_orb):
        raise ValueError(
            f"InteractionKernel orbital dimension ({kernel.pairs.num_orb}) does not match "
            f"NormalState num_orb ({ns.num_orb})."
        )
    n1, n2 = ns.nk
    p = kernel.pairs.size
    per_freq_bytes = 16.0 * n1 * n2 * p * p
    if force_chunk_size is not None:
        chunk_m = max(1, min(nb, int(force_chunk_size)))
    else:
        min_c = 2 if nb >= 2 else 1
        chunk_m = min(nb, max(min_c, int(float(max_chunk_bytes) // max(per_freq_bytes, 1.0))))
    allow_bytes = max(float(max_chunk_bytes), 2.5 * chunk_m * per_freq_bytes)

    # Fast exact static Lindhard pre-audit (reused below for `dyn_audit["static_rel"]`):
    # immediately catches deep Stoner instabilities in milliseconds without running any `tau` FFTs.
    bare_static_obj = bare_susceptibility(ns, kernel.pairs, use_cpp=use_cpp)
    static_ref = bare_static_obj.x0
    as_pre, ac_pre = stoner_factors(static_ref, kernel)
    pre_margin = max(2.0 * float(tol_static_audit), 5.0e-3)
    if as_pre >= 1.0 + pre_margin or ac_pre >= 1.0 + pre_margin:
        raise FluctuationPairingRefusal(
            f"Paramagnetic state unstable (alpha_S = {as_pre:.4f}, alpha_C = {ac_pre:.4f}); no Eliashberg equation is solved.",
            {"reason": "stoner_unstable", "alpha_spin": float(as_pre), "alpha_charge": float(ac_pre)},
        )

    # Chunk 0: includes m = 0 (static Stoner check) and m = 1 (when nb >= 2 and chunk_m >= 2, for leading_spin_mode_width)
    m0_cnt = min(nb, max(chunk_m, 2 if nb >= 2 else 1)) if force_chunk_size is None else min(nb, chunk_m)
    dyn0 = matsubara_bare_susceptibility(
        ns,
        kernel.pairs,
        n_matsubara=nb,
        method=dynamic_method,
        n_tau=n_tau,
        filon_tol=filon_tol,
        m_start=0,
        m_count=m0_cnt,
        compute_moments=True,
        max_bytes=allow_bytes,
        use_cpp=use_cpp,
    )
    a_s, a_c = stoner_factors(0.5 * (dyn0.x0[0] + np.conj(np.swapaxes(dyn0.x0[0], -1, -2))), kernel)
    if a_s >= 1.0 or a_c >= 1.0:
        raise FluctuationPairingRefusal(
            f"Paramagnetic state unstable (alpha_S = {a_s:.4f}, alpha_C = {a_c:.4f}); no Eliashberg equation is solved.",
            {"reason": "stoner_unstable", "alpha_spin": float(a_s), "alpha_charge": float(a_c)},
        )

    fs_use = fermi_surface(ns, nk_fs=nk_fs) if fs is None else fs

    if nb >= 2:
        if m0_cnt >= 2:
            dyn_for_width = DynamicSusceptibility(
                x0=dyn0.x0[:2],
                omegas=dyn0.omegas[:2],
                tail=dyn0.tail,
                chi_tau0=dyn0.chi_tau0,
                pairs=dyn0.pairs,
                kT=dyn0.kT,
                method=dyn0.method,
                n_tau=dyn0.n_tau,
                dtau_times_bandwidth=dyn0.dtau_times_bandwidth,
                orbital_occupations_per_spin=dyn0.orbital_occupations_per_spin,
                chi_tau_beta=dyn0.chi_tau_beta,
                tau_quadrature=dyn0.tau_quadrature,
            )
        else:
            dyn1 = matsubara_bare_susceptibility(
                ns,
                kernel.pairs,
                n_matsubara=nb,
                method=dynamic_method,
                n_tau=n_tau,
                filon_tol=filon_tol,
                m_start=1,
                m_count=1,
                compute_moments=False,
                max_bytes=allow_bytes,
                use_cpp=use_cpp,
            )
            dyn_for_width = DynamicSusceptibility(
                x0=np.concatenate([dyn0.x0[:1], dyn1.x0[:1]], axis=0),
                omegas=np.concatenate([dyn0.omegas[:1], dyn1.omegas[:1]], axis=0),
                tail=dyn0.tail,
                chi_tau0=dyn0.chi_tau0,
                pairs=dyn0.pairs,
                kT=dyn0.kT,
                method=dyn0.method,
                n_tau=dyn0.n_tau,
                dtau_times_bandwidth=dyn0.dtau_times_bandwidth,
                orbital_occupations_per_spin=dyn0.orbital_occupations_per_spin,
                chi_tau_beta=dyn0.chi_tau_beta,
                tau_quadrature=dyn0.tau_quadrature,
            )
        crit_mode = leading_spin_mode_width(dyn_for_width, kernel)
    else:
        crit_mode = None

    v0 = dynamic_vertices(fs_use, dyn0, kernel, channel=channel, include_z=include_z, use_cpp=use_cpp)
    n_fs = fs_use.size
    pairing_all = np.empty((nb, n_fs, n_fs), dtype=np.float64)
    normal_all = np.empty((nb, n_fs, n_fs), dtype=np.float64) if include_z else None
    pairing_all[:m0_cnt] = v0["pairing"]
    if normal_all is not None and v0["normal"] is not None:
        normal_all[:m0_cnt] = v0["normal"]
    max_imag = float(v0["max_imaginary_part"])
    max_herm = float(v0["max_hermiticity_error"])
    asym = np.asarray(v0["pairing_asymptote"], dtype=np.float64)

    herm_sum = dyn0.x0[0].copy()
    if m0_cnt > 1:
        herm_sum = herm_sum + np.sum(dyn0.x0[1:] + np.conj(np.swapaxes(dyn0.x0[1:], -1, -2)), axis=0)
    last_x0 = dyn0.x0[-1].copy()
    last_om = float(dyn0.omegas[-1])

    n_chunks = 1
    ms = m0_cnt
    while ms < nb:
        mc = min(chunk_m, nb - ms)
        dyn_c = matsubara_bare_susceptibility(
            ns,
            kernel.pairs,
            n_matsubara=nb,
            method=dynamic_method,
            n_tau=n_tau,
            filon_tol=filon_tol,
            m_start=ms,
            m_count=mc,
            compute_moments=False,
            max_bytes=allow_bytes,
            use_cpp=use_cpp,
        )
        herm_sum = herm_sum + np.sum(dyn_c.x0 + np.conj(np.swapaxes(dyn_c.x0, -1, -2)), axis=0)
        last_x0 = dyn_c.x0[-1].copy()
        last_om = float(dyn_c.omegas[-1])
        vc = dynamic_vertices(fs_use, dyn_c, kernel, channel=channel, include_z=include_z, use_cpp=use_cpp)
        pairing_all[ms : ms + mc] = vc["pairing"]
        if normal_all is not None and vc["normal"] is not None:
            normal_all[ms : ms + mc] = vc["normal"]
        max_imag = max(max_imag, float(vc["max_imaginary_part"]))
        max_herm = max(max_herm, float(vc["max_hermiticity_error"]))
        ms += mc
        n_chunks += 1

    # Exact dynamic susceptibility audit without retaining all `nb` mesh tensors in RAM
    s_scale = max(float(np.max(np.abs(static_ref))), 1.0e-300)
    static_rel = float(np.max(np.abs(dyn0.x0[0] - static_ref))) / s_scale
    dyn_audit: Dict[str, Any] = {
        "static_rel": static_rel,
        "tol_static": float(tol_static_audit),
        "n_matsubara": nb,
        "method": dyn0.method,
        "streamed": bool(n_chunks > 1),
        "n_chunks": int(n_chunks),
        "chunk_size": int(chunk_m),
    }
    if nb > 1:
        tscale = max(float(np.max(np.abs(dyn0.tail))), 1.0e-300)
        c1 = np.zeros_like(dyn0.tail) if dyn0.chi_tau_beta is None else (dyn0.chi_tau_beta - dyn0.chi_tau0)
        x0_sub = last_x0 - c1 / (1j * last_om)
        dyn_audit["tail_rel"] = float(np.max(np.abs(last_om * last_om * x0_sub - dyn0.tail))) / tscale
    total_freq = dyn0.kT * herm_sum + dyn0.kT * 2.0 * dyn0.tail * _tail_sum(nb, 2) / (2.0 * math.pi * dyn0.kT) ** 2
    target_tau = dyn0.chi_tau0 if dyn0.chi_tau_beta is None else 0.5 * (dyn0.chi_tau0 + dyn0.chi_tau_beta)
    dyn_audit["sum_rule_rel"] = float(np.max(np.abs(total_freq - target_tau))) / max(float(np.max(np.abs(target_tau))), 1.0e-300)
    dens = dyn0.pairs.density_indices()
    local_occ = np.real(np.sum(dyn0.chi_tau0[:, :, dens, dens], axis=(0, 1))) / float(n1 * n2)
    n_occ = dyn0.orbital_occupations_per_spin
    dyn_audit["local_sum_rule_abs"] = float(np.max(np.abs(local_occ - n_occ * (1.0 - n_occ)))) if n_occ.size == len(dens) else None
    dyn_audit["dtau_times_bandwidth"] = dyn0.dtau_times_bandwidth
    dyn_audit["passed"] = bool(static_rel <= tol_static_audit and (dyn_audit["local_sum_rule_abs"] is None or dyn_audit["local_sum_rule_abs"] <= 1.0e-9))

    return {
        "alpha_spin": float(a_s),
        "alpha_charge": float(a_c),
        "vertices": {
            "pairing": pairing_all,
            "normal": normal_all,
            "pairing_asymptote": asym,
            "max_imaginary_part": max_imag,
            "max_hermiticity_error": max_herm,
        },
        "critical_spin_mode": crit_mode,
        "dynamic_audit": dyn_audit,
        "fermi_surface": fs_use,
        "bare_static": bare_static_obj,
        "n_chunks": int(n_chunks),
    }


def dynamic_vertices(
    fs: FermiSurface,
    dyn: DynamicSusceptibility,
    kernel: InteractionKernel,
    *,
    channel: str = "singlet",
    include_z: bool = True,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Pairing vertex `Gamma[m, i, j]` (and normal vertex `V^Z[m, i, j]`) on the Fermi surface for every
    stored bosonic frequency. Returns the real parts used by the solver, the frequency-independent
    part of the pairing vertex (its `Omega -> infinity` limit) and the size of the discarded
    imaginary parts.
    """
    ch = str(channel).strip().lower()
    if ch not in ("singlet", "triplet"):
        raise ValueError("channel must be 'singlet' or 'triplet'.")
    nm = dyn.n_matsubara
    n = fs.size
    pairs = kernel.pairs
    p = pairs.size
    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None and n > 0 and nm > 0:
        can_qdep = True
        du_s_fs = None
        du_c_fs = None
        if kernel.q_dependent is not None:
            if 16 * 2 * n * n * p * p <= 256 * 1024 * 1024:
                q_all = (fs.k[:, None, :] - fs.k[None, :, :]).reshape(-1, 2)
                ds_raw, dc_raw = kernel.q_dependent(q_all)
                du_s_fs = np.ascontiguousarray(ds_raw, dtype=np.complex128).reshape(n, n, p, p)
                du_c_fs = np.ascontiguousarray(dc_raw, dtype=np.complex128).reshape(n, n, p, p)
            else:
                can_qdep = False
        if can_qdep:
            rc = cpp_mod.fermi_surface_vertices_cpp(
                x0_dyn=np.ascontiguousarray(dyn.x0, dtype=np.complex128),
                k_fs=np.ascontiguousarray(fs.k, dtype=np.float64),
                evec_fs=np.ascontiguousarray(fs.evec, dtype=np.complex128),
                partner_fs=[int(x) for x in fs.partner],
                pair_first=[int(x) for x in pairs.first],
                pair_second=[int(x) for x in pairs.second],
                pair_transpose=[int(x) for x in pairs.transpose],
                u_spin=np.ascontiguousarray(kernel.u_spin, dtype=np.complex128),
                u_charge=np.ascontiguousarray(kernel.u_charge, dtype=np.complex128),
                u_bare=np.ascontiguousarray(kernel.u_bare, dtype=np.complex128),
                du_spin_fs=du_s_fs,
                du_charge_fs=du_c_fs,
                channel_is_singlet=(ch == "singlet"),
                compute_pairing=True,
                compute_normal=bool(include_z),
                return_complex_static=False,
            )
            return {
                "pairing": np.asarray(rc["pairing_real"], dtype=np.float64),
                "normal": (np.asarray(rc["normal_real"], dtype=np.float64) if include_z else None),
                "pairing_asymptote": np.asarray(rc["pairing_asymptote_real"], dtype=np.float64),
                "max_imaginary_part": float(rc["max_imaginary_part"]),
                "max_hermiticity_error": float(rc["max_hermiticity_error"]),
            }

    gam = np.zeros((nm, n, n))
    vz = np.zeros((nm, n, n)) if include_z else None
    imag = 0.0
    herm = 0.0
    asym = None
    for m in range(nm):
        v = pairing_vertex(fs, dyn.x0[m], kernel, channel=channel, use_cpp=use_cpp)
        gam[m] = np.real(v.total)
        imag = max(imag, v.imaginary_part_max)
        herm = max(herm, v.hermiticity_error)
        if asym is None:
            asym = np.real(v.bare + v.intersite)
        if vz is not None:
            z = projected_normal_vertex(fs, dyn.x0[m], kernel, use_cpp=use_cpp)
            vz[m] = np.real(z)
    return {"pairing": gam, "normal": vz, "pairing_asymptote": asym, "max_imaginary_part": imag, "max_hermiticity_error": herm}


def channel_frequency_profiles(
    ns: NormalState, fs: FermiSurface, vertices: Dict[str, Any], *, z_lowest: np.ndarray | None = None, channel: str = "singlet", n_eig: int = 12
) -> List[Dict[str, Any]]:
    """
    How the coupling of each *static* pairing channel depends on frequency. For the first gap
    function `g` of every symmetry label of the static gap equation (`sum w g^2 = 1`):

      * `lambda_m[m] = -<g| w Gamma(i Omega_m) w |g>` (`lambda_m[0]` is the static eigenvalue);
      * `lambda_bare_part`: the same with the frequency-independent part of the vertex;
      * `retention_at_first_boson = [lambda_m[1] - bare] / [lambda_m[0] - bare]`;
      * `z_seen = <g| w Z(omega_0) |g>` if `z_lowest` is given.

    Two channels with the same static eigenvalue but different retention are not equivalent once
    the frequency dependence is kept: the static gap equation uses only `Omega = 0`, where a
    near-critical spin mode has its (diverging) maximum and its (vanishing) width does not enter.
    """
    gam = np.asarray(vertices["pairing"])
    asym = np.asarray(vertices["pairing_asymptote"])
    ref = solve_linearized_gap(fs, gam[0], channel=channel, n_eig=n_eig)
    out: List[Dict[str, Any]] = []
    seen = set()
    w = fs.weight
    for lev in classify_pairing_symmetry(ns, fs, ref):
        key = (lev["irrep"], bool(lev.get("is_s_plus_minus")))
        if key in seen:
            continue
        seen.add(key)
        g = ref.gaps[:, int(lev["indices"][0])]
        x = w * g
        lam = [-float(x @ gam[m] @ x) for m in range(gam.shape[0])]
        bare = -float(x @ asym @ x)
        den = lam[0] - bare
        row = {
            "irrep": lev["irrep"],
            "hint": lev.get("hint"),
            "is_s_plus_minus": lev.get("is_s_plus_minus"),
            "degeneracy": lev["degeneracy"],
            "lambda_static": float(lev["eigenvalues"][0]),
            "lambda_m": lam,
            "lambda_bare_part": bare,
            "retention_at_first_boson": ((lam[1] - bare) / den) if (len(lam) > 1 and abs(den) > 1.0e-300) else None,
        }
        if z_lowest is not None:
            row["z_seen"] = float(np.sum(w * g * g * np.asarray(z_lowest)))
        out.append(row)
    return out


def run_linearized_eliashberg(
    ns: NormalState,
    kernel: InteractionKernel,
    *,
    n_matsubara: int = 16,
    n_boson: int | None = None,
    nk_fs: int = 16,
    channel: str = "singlet",
    include_z: bool = True,
    n_eig: int = 4,
    method: str = "lanczos",
    max_iter: int = 300,
    tol: float = 1.0e-10,
    seed: int = 0,
    dynamic_method: str = "fft",
    classify: bool = True,
    initial_gap: EliashbergSolution | np.ndarray | None = None,
    initial_gap_kT: float | None = None,
    warm_start_noise: float = 0.03,
    max_chunk_bytes: float = 512.0e6,
    force_chunk_size: int | None = None,
    solve_comparison_variants: bool = True,
    use_cpp: bool = True,
    filon_tol: float = 1.0e-10,
) -> Dict[str, Any]:
    """
    Driver: `X0(q, i Omega)` -> dynamic vertices on the Fermi surface -> linearized Eliashberg.

    Automatically streams `X0(q, i Omega_m)` in bounded-memory bosonic-frequency chunks (default
    `max_chunk_bytes = 512 MB`), enabling 6--8 orbital layered models (4-layer two-orbital stacks, etc.) on dense
    momentum/Matsubara grids without multi-GB peak susceptibility allocations. Supports `initial_gap`
    Lanczos warm-starting across temperatures and frequency cutoffs. `dynamic_method="filon"` evaluates
    `chi0(q, tau)` on graded-panel nodes (relative accuracy `filon_tol`) instead of the uniform `fft` grid.
    """
    nb = 2 * int(n_matsubara) if n_boson is None else int(n_boson)
    st_res = streamed_dynamic_vertices(
        ns,
        None,
        kernel,
        n_boson=nb,
        nk_fs=nk_fs,
        channel=channel,
        include_z=True,
        dynamic_method=dynamic_method,
        max_chunk_bytes=max_chunk_bytes,
        force_chunk_size=force_chunk_size,
        use_cpp=use_cpp,
        filon_tol=filon_tol,
    )
    a_s = float(st_res["alpha_spin"])
    a_c = float(st_res["alpha_charge"])
    fs: FermiSurface = st_res["fermi_surface"]
    vert = st_res["vertices"]
    crit_mode = st_res["critical_spin_mode"]
    dyn_audit = st_res["dynamic_audit"]

    common = dict(
        kT=ns.kT,
        n_matsubara=n_matsubara,
        pairing_asymptote=vert["pairing_asymptote"],
        n_eig=n_eig,
        method=method,
        max_iter=int(max_iter),
        tol=float(tol),
        seed=int(seed),
        use_cpp=use_cpp,
    )
    full, info = solve_linearized_eliashberg(
        fs.weight,
        vert["pairing"],
        normal_kernel=vert["normal"] if include_z else None,
        initial_gap=initial_gap,
        initial_gap_kT=initial_gap_kT,
        warm_start_noise=warm_start_noise,
        **common,
    )
    ref = solve_linearized_gap(fs, vert["pairing"][0], channel=channel, n_eig=n_eig)
    log_l = static_log_factor(n_matsubara)
    if solve_comparison_variants:
        no_z, _ = solve_linearized_eliashberg(fs.weight, vert["pairing"], normal_kernel=None, **common)
        static_kernel = np.broadcast_to(vert["pairing"][0], (2 * int(n_matsubara),) + vert["pairing"][0].shape)
        static, _ = solve_linearized_eliashberg(
            fs.weight, static_kernel, normal_kernel=None, kT=ns.kT, n_matsubara=n_matsubara, n_eig=n_eig, method=method, use_cpp=use_cpp
        )
        static_z, _ = solve_linearized_eliashberg(
            fs.weight, static_kernel, normal_kernel=vert["normal"], kT=ns.kT, n_matsubara=n_matsubara, n_eig=n_eig, method=method, use_cpp=use_cpp
        )
        k_cmp = min(len(static.eigenvalues), len(ref.eigenvalues))
        static_err = float(np.max(np.abs(static.eigenvalues[:k_cmp] - log_l * ref.eigenvalues[:k_cmp]))) / max(
            abs(log_l * ref.eigenvalues[0]), 1.0e-300
        )
    else:
        no_z = full
        static = None
        static_z = None
        static_err = None

    def labels(sol: EliashbergSolution) -> List[Dict[str, Any]]:
        if not classify:
            return []
        g = np.stack([sol.phi[a, 0] / sol.z[0] for a in range(sol.phi.shape[0])], axis=1)
        for a in range(g.shape[1]):
            g[:, a] /= max(math.sqrt(float(np.sum(fs.weight * g[:, a] ** 2))), 1.0e-300)
        fake = GapSolution(
            channel=channel,
            eigenvalues=np.asarray(sol.eigenvalues),
            gaps=g,
            residuals=np.asarray(sol.residuals),
            parity_errors=np.zeros(g.shape[1]),
        )
        out = []
        for lev in classify_pairing_symmetry(ns, fs, fake):
            out.append(
                {
                    "eigenvalue": float(lev["eigenvalues"][0]),
                    "irrep": lev["irrep"],
                    "hint": lev.get("hint"),
                    "degeneracy": lev["degeneracy"],
                    "is_s_plus_minus": lev.get("is_s_plus_minus"),
                }
            )
        return out

    z0 = full.z[0]
    warnings: List[str] = []
    # Check Fermi-surface mesh resolution against a 2x finer nk_fs using the static vertex
    bare_static_obj = st_res.get("bare_static")
    if bare_static_obj is not None and ref.eigenvalues.size > 0:
        from .fluctuation_pairing import pairing_vertex

        nkfs_tup = (int(nk_fs), int(nk_fs)) if isinstance(nk_fs, (int, np.integer)) else (int(nk_fs[0]), int(nk_fs[1]))
        nkfs_fine = (2 * nkfs_tup[0], 2 * nkfs_tup[1])
        try:
            fs_fine = fermi_surface(ns, nk_fs=nkfs_fine)
            vert_fine = pairing_vertex(fs_fine, bare_static_obj, kernel, channel=channel)
            ref_fine = solve_linearized_gap(fs_fine, vert_fine.total, channel=channel, n_eig=1)
            l_cur, l_fine = float(ref.eigenvalues[0]), float(ref_fine.eigenvalues[0])
            rel_fs = abs(l_fine - l_cur) / max(abs(l_fine), 1.0e-300)
            if rel_fs > 0.05:
                warnings.append(
                    f"Fermi-surface mesh nk_fs={nkfs_tup} may be under-resolved: static leading eigenvalue "
                    f"changed by {rel_fs:.1%} vs 2x finer mesh nk_fs={nkfs_fine} ({l_cur:.4g} vs {l_fine:.4g}); "
                    "increase nk_fs."
                )
        except Exception:
            pass
    if vert["max_imaginary_part"] > 1.0e-6:
        warnings.append(f"Imaginary part of the projected pairing vertex up to {vert['max_imaginary_part']:.2e} (relative) was discarded.")
    if info["pairing_tail_fraction"] > 0.2:
        warnings.append("More than 20 % of the frequency-dependent vertex is still present at the bosonic cutoff; increase n_boson.")
    cls_full = labels(full)
    if static is not None:
        cls_static = labels(static)
    elif classify:
        cls_static = [
            {
                "eigenvalue": float(log_l * lev["eigenvalues"][0]),
                "irrep": lev["irrep"],
                "hint": lev.get("hint"),
                "degeneracy": lev["degeneracy"],
                "is_s_plus_minus": lev.get("is_s_plus_minus"),
            }
            for lev in classify_pairing_symmetry(ns, fs, ref)
        ]
    else:
        cls_static = []

    if cls_full and cls_static:
        lead_d = (cls_full[0]["irrep"], bool(cls_full[0]["is_s_plus_minus"]))
        lead_s = (cls_static[0]["irrep"], bool(cls_static[0]["is_s_plus_minus"]))
        if lead_d != lead_s:
            warnings.append(
                f"The leading channel differs between the static vertex ({cls_static[0]['irrep']}) and the dynamic vertex with Z "
                f"({cls_full[0]['irrep']}); see channel_profiles and critical_spin_mode."
            )
    return {
        "kT": float(ns.kT),
        "alpha_spin": float(a_s),
        "alpha_charge": float(a_c),
        "n_fs_points": int(fs.size),
        "channel": channel,
        "solution": full,
        "eigenvalues": [float(v) for v in full.eigenvalues],
        "eigenvalues_dynamic_without_z": [float(v) for v in no_z.eigenvalues] if solve_comparison_variants else [],
        "eigenvalues_static_without_z": (
            [float(v) for v in static.eigenvalues] if static is not None else [float(log_l * v) for v in ref.eigenvalues]
        ),
        "eigenvalues_static_with_z": [float(v) for v in static_z.eigenvalues] if static_z is not None else [],
        "channel_profiles": channel_frequency_profiles(ns, fs, vert, z_lowest=full.z[0], channel=channel) if classify else [],
        "critical_spin_mode": crit_mode,
        "static_ranking_caveat": (
            "A static vertex uses only Omega = 0, where a near-critical spin mode has its diverging maximum; its shrinking "
            "frequency width does not enter. Channels mediated by that mode are therefore overweighted by the static gap equation, "
            "most strongly when parameter sets are compared at equal alpha_S close to 1."
        ),
        "static_gap_equation_eigenvalues": [float(v) for v in ref.eigenvalues],
        "static_log_factor": log_l,
        "static_limit_error_rel": static_err,
        "classification": cls_full,
        "classification_static": cls_static,
        "z_lowest_frequency": {"mean": float(np.sum(fs.weight * z0) / np.sum(fs.weight)), "min": float(np.min(z0)), "max": float(np.max(z0))},
        "solver": info,
        "dynamic_audit": dyn_audit,
        "max_vertex_imaginary_part": float(vert["max_imaginary_part"]),
        "warnings": warnings,
        "scope": (
            "non-self-consistent (bare G0, RPA vertex), momenta on the Fermi surface, wide-band energy integration, "
            "even frequency; the eigenvalue depends on T and on the Matsubara cutoff; not a transition temperature"
        ),
        "tc_claim_refused": True,
    }
