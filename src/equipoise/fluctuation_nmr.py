r"""
NMR observables from the static multi-orbital RPA of `fluctuation_pairing` (paramagnetic metal).

Scope
-----
* Knight shift from `chi_s(q = 0)` and nuclear spin-lattice relaxation `1 / (T_1 T)` from the
  low-frequency slope `Y(q) = lim_{w -> 0} Im chi_s(q, w) / w`, both filtered by the hyperfine form
  factor of each nucleus.
* `Y(q)` follows from the bare slope `Y0(q)` and the static RPA enhancement,
  `Y = D Y0 D^dagger`, `D = (1 - X0 U^s)^{-1}` (first order in `w`; exact within RPA).
* Spin-rotation-invariant paramagnet only: no spin-orbit coupling, no ordered state, no orbital
  (Van Vleck) relaxation, no quadrupolar relaxation, no superconducting state. Nothing here is a
  statement about `T_c`.

Conventions
-----------
* `X0`, `chi_s` are per-spin bubbles as in `fluctuation_pairing`: `chi_{S^z S^z} = chi_s / 2`, and
  the moment (in `mu_B`) induced on orbital `a` by a uniform field `B` is
  `m_a = (g^2 / 2) mu_B B sum_b chi_s[(aa),(bb)](q = 0)`.
* Hyperfine couplings are in `T / mu_B` (field at the nucleus per unit electronic moment), the
  convention of `abinitio.HyperfineCouplingEntry`. A nucleus in cell 0 coupled to orbital `a` in
  cell `R` has the form factor `F_a(q) = sum_R A_{a R} exp(-2 pi i q.R)`, and

      1 / (T_1 T) = (k_B / hbar) (g hbar gamma_n)^2 (1 / N) sum_q sum_{ab}
                    (1/2) Tr[ P_perp conj(F_a(q)) F_b(q)^T ] Y[(aa),(bb)](q),

  with `P_perp` the projector normal to the applied field. For one band, a contact coupling and
  `U = 0` this is the Korringa law `T_1 T K^2 = (hbar / 4 pi k_B) (gamma_e / gamma_n)^2`.
* The delta function in `Y0` is regularized by a Lorentzian-derivative kernel of width `eta`
  (`2 d^2 eta / (d^2 + eta^2)^2 -> pi delta(d)`). On a finite mesh `eta` cannot be smaller than
  the level spacing at fixed `q`; when `eta > kT` the result is flagged as broadening-limited.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .fluctuation_pairing import (
    BareSusceptibility,
    FluctuationPairingRefusal,
    InteractionKernel,
    NormalState,
    PairBasis,
    _build_q_orbit_tables,
    _fermi,
    _lindhard,
    _mesh_permutation,
    _q_grid,
    _stoner_spectra,
    _try_load_rpa_cpp,
    detect_point_group,
    same_site_pairs,
)
from .resonance import MU_B_PER_ION_TO_EMU_PER_MOL, knight_shift_from_susceptibility

__all__ = [
    "NuclearSite",
    "nuclear_sites_from_hyperfine_entries",
    "bare_spin_spectral_slope",
    "rpa_spin_spectral_slope",
    "korringa_constant_s_K",
    "nmr_observables",
]

_K_B_EV_PER_K: float = 8.617333262e-5
_HBAR_EV_S: float = 6.582119569e-16
_H_EV_S: float = 4.135667696e-15
_MU_B_EV_PER_T: float = 5.7883818060e-5


@dataclass
class NuclearSite:
    """
    One nucleus (in cell 0) and its hyperfine couplings to the electronic orbitals.

    `couplings = [(orbital, (R1, R2), A), ...]`: `A` in `T / mu_B`, a scalar (isotropic contact or
    transferred coupling), a length-3 diagonal, or a `3 x 3` tensor in the frame of `field_direction`.
    """

    label: str
    gamma_MHz_per_T: float
    couplings: List[Tuple[int, Tuple[int, int], Any]]
    K_orbital: float = 0.0
    note: str = ""


def _as_tensor(a: Any) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr) * np.eye(3)
    if arr.shape == (3,):
        return np.diag(arr)
    return arr.reshape(3, 3)


def nuclear_sites_from_hyperfine_entries(
    entries: Sequence[Any],
    *,
    spin_site_to_orbitals: Mapping[int, Sequence[int]],
    nucleus_labels: Mapping[int, str],
    gamma_MHz_per_T: Mapping[int, float],
) -> List[NuclearSite]:
    """
    Builds `NuclearSite`s from bond-resolved `abinitio.HyperfineCouplingEntry` objects. Every orbital
    of a magnetic site gets the same coupling (the entry does not resolve orbitals). Site-summed
    entries carry only `sum_i A_i` at `q = 0`, which cannot give a form factor, and are refused.
    """
    grouped: Dict[int, List[Tuple[int, Tuple[int, int], Any]]] = {}
    for e in entries:
        if getattr(e, "resolution", "bond_resolved") != "bond_resolved" or e.spin_site_index is None:
            raise FluctuationPairingRefusal(
                "A site-summed hyperfine entry gives only A(q = 0); a form factor A(q) needs bond-resolved couplings.",
                {"reason": "hyperfine_not_bond_resolved", "nucleus_index": int(e.nucleus_index)},
            )
        if int(e.cell_shift[2]) != 0:
            raise FluctuationPairingRefusal(
                "Hyperfine bonds with a c-axis cell shift are outside the 2D scope; put the stack in one cell.",
                {"reason": "kz_dispersion_not_supported", "nucleus_index": int(e.nucleus_index)},
            )
        shift = (int(e.cell_shift[0]), int(e.cell_shift[1]))
        for orb in spin_site_to_orbitals[int(e.spin_site_index)]:
            grouped.setdefault(int(e.nucleus_index), []).append((int(orb), shift, np.asarray(e.A_total_T_per_muB)))
    return [
        NuclearSite(label=str(nucleus_labels[n]), gamma_MHz_per_T=float(gamma_MHz_per_T[n]), couplings=c)
        for n, c in sorted(grouped.items())
    ]


# =============================================================================
# Low-frequency slope of Im chi
# =============================================================================


def _slope_weight(xi_a: np.ndarray, xi_b: np.ndarray, kT: float, eta: float) -> np.ndarray:
    """`-[f(xi_a) - f(xi_b)] * 2 d eta / (d^2 + eta^2)^2 >= 0`, `d = xi_a - xi_b`; tends to `pi (-f') delta(d)`."""
    d = xi_a - xi_b
    df = _fermi(xi_a / kT) - _fermi(xi_b / kT)
    return np.maximum(-df * 2.0 * d * eta / (d * d + eta * eta) ** 2, 0.0)


def _particle_hole_mesh(
    ns: NormalState, pb: PairBasis, weight: Callable[[np.ndarray, np.ndarray], np.ndarray], reduce_symmetry: bool
) -> np.ndarray:
    """Pair-space particle-hole matrix on the full `q` mesh for a band-pair weight (same layout as `X0`)."""
    n1, n2 = ns.nk
    nq = n1 * n2
    a_conj = np.conj(ns.evecs[:, :, pb.first, :])
    out = np.zeros((nq, pb.size, pb.size), dtype=np.complex128)
    done = np.zeros(nq, dtype=bool)
    perms: List[Tuple[np.ndarray, bool]] = []
    if reduce_symmetry:
        minus = _mesh_permutation(-np.eye(2, dtype=np.int64), n1, n2)
        real_gauge = ns.real_gauge_violation() <= 1.0e-10
        for g in detect_point_group(ns, elementwise=True):
            perm = _mesh_permutation(g, n1, n2)
            if perm is None:
                continue
            perms.append((perm, False))
            if real_gauge:
                perms.append((minus[perm], True))
    for iq in range(nq):
        if done[iq]:
            continue
        s1, s2 = iq // n2, iq % n2
        xi_q = np.roll(ns.xi, shift=(-s1, -s2), axis=(0, 1))
        b_q = np.roll(ns.evecs, shift=(-s1, -s2), axis=(0, 1))[:, :, pb.second, :]
        w = weight(ns.xi[:, :, :, None], xi_q[:, :, None, :])
        x = a_conj[:, :, :, :, None] * b_q[:, :, :, None, :] * np.sqrt(np.maximum(w, 0.0))[:, :, None, :, :]
        x = np.transpose(x, (2, 0, 1, 3, 4)).reshape(pb.size, -1)
        mat = (x @ np.conj(x).T) / float(nq)
        out[iq] = mat
        done[iq] = True
        for perm, conj in perms:
            jq = int(perm[iq])
            if not done[jq]:
                out[jq] = np.conj(mat) if conj else mat
                done[jq] = True
    return out.reshape(n1, n2, pb.size, pb.size)


def default_broadening(ns: NormalState) -> float:
    """`max(0.5 * kT, 0.35 * bandwidth / min(nk))`: scales with mesh spacing while minimizing van Hove smearing."""
    width = float(np.max(ns.xi) - np.min(ns.xi))
    return max(0.5 * float(ns.kT), 0.35 * width / float(min(ns.nk)))


def bare_spin_spectral_slope(
    ns: NormalState,
    pairs: PairBasis | None = None,
    *,
    eta: float | None = None,
    reduce_symmetry: bool = True,
    use_cpp: bool = True,
) -> np.ndarray:
    """`Y0(q) = lim Im X0(q, w) / w` on the mesh, shape `(n1, n2, P, P)`, Hermitian positive semidefinite."""
    pb = same_site_pairs(ns.orbital_site_indices) if pairs is None else pairs
    e = default_broadening(ns) if eta is None else float(eta)
    if e <= 0.0:
        raise ValueError("eta must be positive.")
    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None:
        rep_q, orb_off, orb_tgt, orb_cj, _ = _build_q_orbit_tables(ns, reduce_symmetry)
        d_cpp = cpp_mod.compute_particle_hole_mesh_cpp(
            xi=np.ascontiguousarray(ns.xi, dtype=np.float64),
            evecs=np.ascontiguousarray(ns.evecs, dtype=np.complex128),
            pair_first=[int(x) for x in pb.first],
            pair_second=[int(x) for x in pb.second],
            kT=float(ns.kT),
            eta=e,
            compute_x0=False,
            compute_y0=True,
            compute_y0_wide=False,
            rep_q_indices=rep_q,
            orbit_offsets=orb_off,
            orbit_targets=orb_tgt,
            orbit_conj=orb_cj,
        )
        return np.asarray(d_cpp["y0"], dtype=np.complex128)
    return _particle_hole_mesh(ns, pb, lambda a, b: _slope_weight(a, b, ns.kT, e), reduce_symmetry)


def rpa_spin_spectral_slope(
    ns: NormalState,
    kernel: InteractionKernel,
    *,
    eta: float | None = None,
    bare: BareSusceptibility | np.ndarray | None = None,
    reduce_symmetry: bool = True,
    also_compute_wide_eta: bool = False,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Static `chi_s`, bare slope `Y0` and RPA slope `Y = D Y0 D^dagger` with `D = (1 - X0 U^s)^{-1}`.
    Refused (`FluctuationPairingRefusal`) when the paramagnet is Stoner-unstable in the spin channel.
    """
    pb = kernel.pairs
    e = default_broadening(ns) if eta is None else float(eta)
    if e <= 0.0:
        raise ValueError("eta must be positive.")

    y0_wide: np.ndarray | None = None
    cpp_mod = _try_load_rpa_cpp() if bool(use_cpp) else None
    if cpp_mod is not None:
        rep_q, orb_off, orb_tgt, orb_cj, _ = _build_q_orbit_tables(ns, reduce_symmetry)
        need_x0 = bare is None
        d_cpp = cpp_mod.compute_particle_hole_mesh_cpp(
            xi=np.ascontiguousarray(ns.xi, dtype=np.float64),
            evecs=np.ascontiguousarray(ns.evecs, dtype=np.complex128),
            pair_first=[int(x) for x in pb.first],
            pair_second=[int(x) for x in pb.second],
            kT=float(ns.kT),
            eta=e,
            compute_x0=need_x0,
            compute_y0=True,
            compute_y0_wide=bool(also_compute_wide_eta),
            rep_q_indices=rep_q,
            orbit_offsets=orb_off,
            orbit_targets=orb_tgt,
            orbit_conj=orb_cj,
        )
        if need_x0:
            x0 = np.asarray(d_cpp["x0"], dtype=np.complex128)
        else:
            x0 = bare.x0 if isinstance(bare, BareSusceptibility) else np.asarray(bare)
        y0 = np.asarray(d_cpp["y0"], dtype=np.complex128)
        if also_compute_wide_eta:
            y0_wide = np.asarray(d_cpp["y0_wide"], dtype=np.complex128)
    else:
        if bare is None:
            x0 = _particle_hole_mesh(ns, pb, lambda a, b: _lindhard(a, b, ns.kT), reduce_symmetry)
        else:
            x0 = bare.x0 if isinstance(bare, BareSusceptibility) else np.asarray(bare)
        y0 = bare_spin_spectral_slope(ns, pb, eta=e, reduce_symmetry=reduce_symmetry, use_cpp=False)
        if also_compute_wide_eta:
            y0_wide = bare_spin_spectral_slope(ns, pb, eta=2.0 * e, reduce_symmetry=reduce_symmetry, use_cpp=False)

    root, h_s, _h_c, u_s, _u_c = _stoner_spectra(x0, kernel)
    alpha = float(np.max(np.linalg.eigvalsh(h_s)))
    if alpha >= 1.0:
        raise FluctuationPairingRefusal(
            f"Spin Stoner factor alpha_S = {alpha:.4f} >= 1: the paramagnetic state is unstable and "
            "paramagnetic NMR observables are not defined.",
            {"reason": "stoner_unstable", "alpha_spin": alpha},
        )
    eye = np.eye(pb.size, dtype=np.complex128)
    d = np.linalg.inv(eye - x0 @ u_s)
    chi = root @ np.linalg.solve(eye - h_s, root)
    d_adj = np.conj(np.swapaxes(d, -1, -2))
    y = d @ y0 @ d_adj
    y = 0.5 * (y + np.conj(np.swapaxes(y, -1, -2)))
    out_d: Dict[str, Any] = {"x0": x0, "chi_spin": chi, "y0": y0, "y_spin": y, "eta": e, "alpha_spin": alpha, "pairs": pb}
    if y0_wide is not None:
        yw = d @ y0_wide @ d_adj
        out_d["y0_wide"] = y0_wide
        out_d["y_spin_wide"] = 0.5 * (yw + np.conj(np.swapaxes(yw, -1, -2)))
    return out_d


# =============================================================================
# Observables
# =============================================================================


def korringa_constant_s_K(gamma_MHz_per_T: float, g_factor: float = 2.0) -> float:
    """`S_0 = (hbar / 4 pi k_B) (gamma_e / gamma_n)^2` in `s K`, with `gamma_e = g mu_B / hbar`."""
    gamma_e = float(g_factor) * _MU_B_EV_PER_T / _HBAR_EV_S
    gamma_n = 2.0 * math.pi * float(gamma_MHz_per_T) * 1.0e6
    return (_HBAR_EV_S / (4.0 * math.pi * _K_B_EV_PER_K)) * (gamma_e / gamma_n) ** 2


def _form_factors(site: NuclearSite, num_orb: int, q: np.ndarray) -> np.ndarray:
    """`F[a, q, :, :] = sum_R A_{aR} exp(-2 pi i q.R)` in `T / mu_B`."""
    f = np.zeros((num_orb, q.shape[0], 3, 3), dtype=np.complex128)
    for orb, shift, a in site.couplings:
        if not 0 <= int(orb) < num_orb:
            raise ValueError(f"Nucleus {site.label!r}: orbital index {orb} out of range.")
        r = np.asarray(shift, dtype=np.float64).reshape(2)
        f[int(orb)] += np.exp(-2.0j * math.pi * (q @ r))[:, None, None] * _as_tensor(a)[None, :, :]
    return f


def nmr_observables(
    ns: NormalState,
    kernel: InteractionKernel,
    nuclei: Sequence[NuclearSite],
    *,
    energy_unit_eV: float,
    g_factor: float = 2.0,
    field_direction: Sequence[float] = (0.0, 0.0, 1.0),
    eta: float | None = None,
    mirror_permutation: Sequence[int] | None = None,
    bare: BareSusceptibility | np.ndarray | None = None,
    check_broadening: bool = True,
    use_cpp: bool = True,
) -> Dict[str, Any]:
    """
    Knight shift and `1 / (T_1 T)` of each nucleus in the paramagnetic RPA state.

    `energy_unit_eV` is the model's energy unit in eV (e.g. `1e-3` for meV, or the value of `t` for
    a model in units of `t`); it fixes the temperature `T = kT / k_B` and the absolute rates.
    `mirror_permutation` (orbital permutation of a layer mirror) splits each rate into contributions
    of mirror-even and mirror-odd spin fluctuations. When `eta` is `None`, the default broadening is
    linearly Richardson-extrapolated to `eta -> 0` using `(eta, 2 eta)` for both the total rate and
    any mirror-parity decomposition (independently of `check_broadening`). With `check_broadening`,
    the relative change between `eta` and `2 eta` is also reported in `broadening_sensitivity_rel`.
    """
    unit = float(energy_unit_eV)
    if unit <= 0.0:
        raise ValueError("energy_unit_eV must be positive.")
    g = float(g_factor)
    n1, n2 = ns.nk
    nq = n1 * n2
    m = ns.num_orb
    also_compute_wide = bool(check_broadening) or (eta is None)
    slope = rpa_spin_spectral_slope(
        ns, kernel, eta=eta, bare=bare, also_compute_wide_eta=also_compute_wide, use_cpp=use_cpp
    )
    pb: PairBasis = slope["pairs"]
    dens = np.asarray(pb.density_indices(), dtype=np.int64)

    def dd(arr: np.ndarray) -> np.ndarray:
        return arr[..., dens, :][..., :, dens].reshape(nq, m, m)

    y_rpa, y_bare = dd(slope["y_spin"]), dd(slope["y0"])
    chi0_q0 = slope["x0"][0, 0][np.ix_(dens, dens)].real
    chi_q0 = slope["chi_spin"][0, 0][np.ix_(dens, dens)].real
    y_wide = dd(slope["y_spin_wide"]) if ("y_spin_wide" in slope) else None
    y_bare_wide = dd(slope["y0_wide"]) if ("y0_wide" in slope) else None

    b = np.asarray(field_direction, dtype=np.float64).reshape(3)
    b_norm = float(np.linalg.norm(b))
    if not math.isfinite(b_norm) or b_norm <= 0.0:
        raise ValueError(f"field_direction must be a finite non-zero 3-vector, got {field_direction!r}.")
    b = b / b_norm
    p_perp = np.eye(3) - np.outer(b, b)
    q = _q_grid(n1, n2).reshape(nq, 2)
    temperature_K = float(ns.kT) * unit / _K_B_EV_PER_K
    moment_per_tesla = 0.5 * g * g * _MU_B_EV_PER_T / unit  # times sum_b chi[(aa),(bb)] -> mu_B / T
    to_emu = MU_B_PER_ION_TO_EMU_PER_MOL * 1.0e-4

    projectors: Dict[str, np.ndarray] = {}
    if mirror_permutation is not None:
        perm = np.asarray(mirror_permutation, dtype=np.int64)
        if sorted(perm.tolist()) != list(range(m)):
            raise ValueError("mirror_permutation must be a permutation of the orbitals.")
        pi_mat = np.zeros((m, m))
        pi_mat[np.arange(m), perm] = 1.0
        projectors = {"even": 0.5 * (np.eye(m) + pi_mat), "odd": 0.5 * (np.eye(m) - pi_mat)}

    warnings: List[str] = []
    if slope["eta"] > 1.0001 * float(ns.kT):
        warnings.append(
            f"eta = {slope['eta']:.4g} > kT = {ns.kT:.4g}: the low-frequency slope is limited by the mesh "
            "broadening, not by temperature; structure in Im chi sharper than eta is smeared."
        )
    if kernel.metadata.get("diagnostic_only"):
        warnings.append("Interaction kernel is flagged diagnostic_only.")

    out_nuclei: List[Dict[str, Any]] = []
    for site in nuclei:
        f = _form_factors(site, m, q)  # (M, nq, 3, 3)
        gam_h = _H_EV_S * float(site.gamma_MHz_per_T) * 1.0e6  # hbar gamma_n in eV / T
        prefactor = (_K_B_EV_PER_K / _HBAR_EV_S) * (g * gam_h / unit) ** 2
        # G[q, a, b] = (1/2) sum_{alpha alpha' beta} P[alpha, alpha'] conj(F_a[alpha, beta]) F_b[alpha', beta]
        g_ab = 0.5 * np.einsum("xy,aqxz,bqyz->qab", p_perp, np.conj(f), f)

        def rate(y: np.ndarray, left: np.ndarray | None = None, right: np.ndarray | None = None) -> float:
            yy = y if left is None else np.einsum("ab,qbc,cd->qad", left, y, right)
            return prefactor * float(np.real(np.einsum("qab,qab->", g_ab, yy))) / float(nq)

        inv_t1t_raw = rate(y_rpa)
        inv_t1t_bare_raw = rate(y_bare)
        inv_t1t = inv_t1t_raw
        inv_t1t_bare = inv_t1t_bare_raw
        used_extrap = False
        broadening_sens_rel: float | None = None
        if y_wide is not None:
            inv_t1t_wide = rate(y_wide)
            broadening_sens_rel = abs(inv_t1t_wide - inv_t1t_raw) / max(abs(inv_t1t_raw), 1.0e-300)
            # Linear Richardson extrapolation eta -> 0 from (eta, 2*eta) when using default broadening
            if eta is None:
                extrap = 2.0 * inv_t1t_raw - inv_t1t_wide
                if extrap > 0.0:
                    inv_t1t = extrap
                    used_extrap = True
                if y_bare_wide is not None:
                    extrap_bare = 2.0 * inv_t1t_bare_raw - rate(y_bare_wide)
                    if extrap_bare > 0.0:
                        inv_t1t_bare = extrap_bare
                if broadening_sens_rel > 0.09 or extrap <= 0.0:
                    warnings.append(
                        f"Nucleus {site.label!r}: large broadening shift ({broadening_sens_rel:.1%} between "
                        f"eta={slope['eta']:.4g} and 2*eta); 1/(T1*T) is sensitive to mesh/Lorentzian broadening."
                    )

        def shift(chi: np.ndarray) -> np.ndarray:
            k = np.zeros((3, 3))
            for a in range(m):
                chi_a = moment_per_tesla * float(np.sum(chi[a, :])) * to_emu
                k += np.asarray(knight_shift_from_susceptibility(chi_a, f[a, 0].real))
            return k

        k_tensor = shift(chi_q0)
        k_spin = float(b @ k_tensor @ b)
        k_spin_bare = float(b @ shift(chi0_q0) @ b)
        s0 = korringa_constant_s_K(site.gamma_MHz_per_T, g)
        entry: Dict[str, Any] = {
            "label": site.label,
            "gamma_MHz_per_T": float(site.gamma_MHz_per_T),
            "K_spin": k_spin,
            "K_spin_noninteracting": k_spin_bare,
            "K_total": k_spin + float(site.K_orbital),
            "K_spin_tensor": k_tensor.tolist(),
            "inv_T1T_s_inv_K_inv": inv_t1t,
            "inv_T1T_noninteracting_s_inv_K_inv": inv_t1t_bare,
            "inv_T1_s_inv": inv_t1t * temperature_K,
            "enhancement_T1T": inv_t1t / inv_t1t_bare if inv_t1t_bare > 0.0 else float("nan"),
            "enhancement_K": k_spin / k_spin_bare if abs(k_spin_bare) > 0.0 else float("nan"),
            "korringa_constant_s_K": s0,
            # 1 for a free-electron contact coupling; > 1 when finite-q (antiferromagnetic) fluctuations dominate.
            "korringa_ratio": (s0 * inv_t1t / (k_spin * k_spin)) if abs(k_spin) > 0.0 else float("inf"),
            "mean_form_factor_perp_T2_per_muB2": float(np.real(np.einsum("qaa->", g_ab))) / float(nq) * 2.0,
            "note": site.note,
        }
        if check_broadening and broadening_sens_rel is not None:
            entry["broadening_sensitivity_rel"] = broadening_sens_rel
        if projectors:
            y_parity = (2.0 * y_rpa - y_wide) if (used_extrap and y_wide is not None) else y_rpa
            parts = {
                name: rate(y_parity, p, p) for name, p in projectors.items()
            }
            cross = inv_t1t - parts["even"] - parts["odd"]
            ff = {name: float(np.real(np.einsum("qab,ba->", g_ab, p))) for name, p in projectors.items()}
            ff_tot = max(ff["even"] + ff["odd"], 1.0e-300)
            entry["parity_contributions"] = {
                "even": parts["even"],
                "odd": parts["odd"],
                "cross": cross,
                "even_fraction": parts["even"] / inv_t1t if inv_t1t > 0.0 else float("nan"),
                "odd_fraction": parts["odd"] / inv_t1t if inv_t1t > 0.0 else float("nan"),
            }
            # Property of the hyperfine geometry alone: which mirror channel this nucleus can see at all.
            entry["form_factor_parity_weights"] = {"even": ff["even"] / ff_tot, "odd": ff["odd"] / ff_tot}
        out_nuclei.append(entry)

    return {
        "temperature_K": temperature_K,
        "kT": float(ns.kT),
        "energy_unit_eV": unit,
        "g_factor": g,
        "field_direction": b.tolist(),
        "eta": float(slope["eta"]),
        "alpha_spin": float(slope["alpha_spin"]),
        "nuclei": out_nuclei,
        "warnings": warnings,
        "scope": (
            "paramagnetic static RPA; spin part only (no orbital / quadrupolar relaxation, no spin-orbit "
            "coupling); hyperfine couplings are inputs; not a statement about T_c"
        ),
    }
