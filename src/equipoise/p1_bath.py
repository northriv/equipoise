# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Static substitutional-nitrogen (P1) electron spin bath around a diamond NV^- center (stage 1).

Model
-----
* NV^- ground state (S = 1) with its own 14N (I = 1) hyperfine and quadrupole couplings, taken from
  `ODMRProbe.diamond_nv_minus(host_nitrogen="14N")` (NV frame: z || NV axis || crystal [111]).
* Each P1 center is an electron S = 1/2 bound to a 14N (I = 1) with an axial hyperfine tensor along
  its Jahn-Teller axis (one of the four <111> directions, chosen at random), so the six P1 eigenstates
  carry electron moments <S> whose size and direction depend on the field (hyperfine vs. Zeeman).
* P1 centers occupy randomly chosen carbon sites of the diamond lattice (Poisson statistics at the
  requested concentration), excluding the NV's own vacancy and nitrogen sites and an optional
  minimum NV-P1 distance.
* NV-P1 coupling is the point-dipole electron-electron interaction
  `H_dd / h = J0 / r^3 [S_NV . S_P1 - 3 (S_NV . r)(S_P1 . r)]`, `J0 = mu0 g_NV g_P1 mu_B^2 / (4 pi h)`.

Static (quasi-frozen) bath
--------------------------
P1 states are drawn from their thermal populations and held fixed during the measurement (no bath
dynamics: P1 flip-flops and the resulting spectral diffusion belong to stage 2, CCE).

* Far P1 centers act through the first-order (secular) shift
  `delta nu_t = Delta<S_NV>_t . sum_j T_j . <S_P1>_j` of every bare NV transition t; its distribution is
  obtained from the exact characteristic function (lattice sum near the NV, Poisson continuum beyond).
* The nearest P1 inside `exact_pair_radius_nm` is treated exactly: the 54-dimensional NV(14N) x P1(14N)
  pair Hamiltonian is diagonalized, so close-pair satellites, their intensities and second-order
  effects come out without perturbation theory.

Configurations near an NV-P1 cross-relaxation resonance (an NV transition within
`crossing_window_MHz` (default max(5 MHz, 10 x Kittel-Abrahams HWHM)) of a P1 ESR transition) or near
the NV GSLAC are refused with
`SolverRefusalError`: there the bath cannot be treated as static (stage 1.5). First-order far-field
shifts are also refused when NV levels coupled by `S_z` are nearly degenerate (the 14N `m_I = 0`
doublet near B = 0); `method="monte_carlo", far_field="mean_field"` diagonalizes the far field instead.

Charged defects (Monte Carlo)
-----------------------------
With `charge_environment` (`charge_environment.ChargeEnvironment`), the nitrogen that gave its electron
to the NV (N_s^+, nonmagnetic) and the other charged defects are placed by a correlation model; the
P1 bath is the remaining neutral nitrogen and the electric field at the NV enters through the NV^-
ground-state Stark coupling. `charge_neutrality.solve_charge_neutrality` gives the P1 and N_s^+
densities from the total N and NV concentrations.

Check
-----
In the dilute, high-field limit with B || NV axis, the far-field shift distribution of a
`Delta m_S = 1` line is a Lorentzian whose half width at half maximum is the Kittel-Abrahams
(1953) dilute-dipole result `HWHM = (8 pi^2 / (9 sqrt 3)) n J0 |Delta m_S| |m_P1|` with
`|m_P1| = 1/2` (`kittel_abrahams_hwhm_MHz`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .charge_environment import (
    NV_STARK_PARAMETERS,
    ChargeEnvironment,
    nv_stark_hamiltonian_MHz,
    sample_charge_configuration,
)
from .lab import SolverRefusalError
from .resonance import MUB_MHZ_PER_T, ODMRProbe, ParameterProvenance
from .single_ion import spin_matrices
from .units import KB_MEV_PER_K, MEV_TO_MHZ

__all__ = [
    "DIAMOND_LATTICE_CONSTANT_NM",
    "DIAMOND_ATOM_DENSITY_PER_NM3",
    "P1_CENTER_PARAMETERS",
    "electron_dipolar_constant_MHz_nm3",
    "kittel_abrahams_hwhm_MHz",
    "p1_center_hamiltonian_MHz",
    "p1_center_states",
    "sample_p1_sites_nm",
    "nv_bare_transitions",
    "simulate_nv_p1_static_spectrum",
    "broaden_spectrum_with_shift_samples",
]

DIAMOND_LATTICE_CONSTANT_NM: float = 0.356683
DIAMOND_ATOM_DENSITY_PER_NM3: float = 8.0 / DIAMOND_LATTICE_CONSTANT_NM**3  # ~176.2 nm^-3

_MU0_OVER_4PI: float = 1.0e-7  # T m / A
_MU_B_J_PER_T: float = 9.2740100783e-24
_PLANCK_J_S: float = 6.62607015e-34
_MHZ_TO_K: float = (1.0 / MEV_TO_MHZ) / KB_MEV_PER_K

_NV_G: float = 2.0028

_P1_REFERENCE = (
    "Smith, Sorokin, Gelles & Lasher, Phys. Rev. 115, 1546 (1959); "
    "Cook & Whiffen, Proc. R. Soc. Lond. A 295, 99 (1966); "
    "Loubser & van Wyk, Rep. Prog. Phys. 41, 1201 (1978)"
)

P1_CENTER_PARAMETERS: Dict[str, Tuple[float, ParameterProvenance]] = {
    "g": (
        2.0024,
        ParameterProvenance(source="literature", convention="isotropic electron g of the P1 (N_s^0) center",
                            reference=_P1_REFERENCE, unit="dimensionless"),
    ),
    "A_parallel_MHz": (
        114.03,
        ParameterProvenance(source="literature", convention="14N hyperfine along the Jahn-Teller <111> axis, H = S.A.I",
                            reference=_P1_REFERENCE, unit="MHz"),
    ),
    "A_perp_MHz": (
        81.33,
        ParameterProvenance(source="literature", convention="14N hyperfine perpendicular to the Jahn-Teller axis",
                            reference=_P1_REFERENCE, unit="MHz"),
    ),
    "P_MHz": (
        -3.97,
        ParameterProvenance(source="literature", convention="14N quadrupole P [(n.I)^2 - I(I+1)/3] along the JT axis",
                            reference=_P1_REFERENCE, unit="MHz",
                            notes="small; affects only nuclear-spin-flip satellites"),
    ),
    "gamma_14N_MHz_per_T": (
        3.0777,
        ParameterProvenance(source="literature", convention="H_Z,n / h = -gamma_n B . I", unit="MHz/T"),
    ),
}

# Crystal -> NV frame: z' || [111], x' || [-1,-1,2] (in a {110} mirror plane containing the NV axis).
_E_Z = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
_E_X = np.array([-1.0, -1.0, 2.0]) / math.sqrt(6.0)
_E_Y = np.cross(_E_Z, _E_X)
_CRYSTAL_TO_NV = np.vstack([_E_X, _E_Y, _E_Z])  # rows: NV-frame axes in crystal coordinates

_JT_AXES_CRYSTAL = np.array(
    [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
) / math.sqrt(3.0)
_JT_AXES_NV = _JT_AXES_CRYSTAL @ _CRYSTAL_TO_NV.T

# NV^- in the crystal frame: vacancy at the origin (spin position), its nitrogen on the opposite
# sublattice along +[111] (crystal coordinates, nm).
_NV_VACANCY_SITE = np.zeros(3)
_NV_NITROGEN_SITE = 0.25 * DIAMOND_LATTICE_CONSTANT_NM * np.ones(3)


def electron_dipolar_constant_MHz_nm3(g1: float = _NV_G, g2: float | None = None) -> float:
    """`J0 = mu0 g1 g2 mu_B^2 / (4 pi h)` in `MHz nm^3` (about 52.06 for the NV-P1 pair)."""
    g2v = P1_CENTER_PARAMETERS["g"][0] if g2 is None else float(g2)
    j0_hz_m3 = _MU0_OVER_4PI * g1 * g2v * _MU_B_J_PER_T**2 / _PLANCK_J_S
    return j0_hz_m3 * 1.0e27 * 1.0e-6


def kittel_abrahams_hwhm_MHz(
    concentration_ppm: float,
    *,
    delta_ms: float = 1.0,
    p1_moment: float = 0.5,
) -> float:
    """
    Kittel-Abrahams dilute-limit Lorentzian half width (MHz) of an NV `Delta m_S` line in a static,
    randomly placed bath of electron moments `p1_moment` quantized along the NV axis:
    `HWHM = (8 pi^2 / (9 sqrt 3)) n J0 |delta_ms| |p1_moment|`, `n` = P1 number density.
    """
    n_nm3 = float(concentration_ppm) * 1.0e-6 * DIAMOND_ATOM_DENSITY_PER_NM3
    c_amp = electron_dipolar_constant_MHz_nm3() * abs(float(delta_ms)) * abs(float(p1_moment))
    return (8.0 * math.pi**2 / (9.0 * math.sqrt(3.0))) * n_nm3 * c_amp


# ----------------------------------------------------------------------------------------------
# P1 center
# ----------------------------------------------------------------------------------------------

_S_HALF = spin_matrices(0.5)
_I_ONE = spin_matrices(1.0)
_S_OPS_P1 = [np.kron(_S_HALF[k], np.eye(3)) for k in ("Sx", "Sy", "Sz")]
_I_OPS_P1 = [np.kron(np.eye(2), _I_ONE[k]) for k in ("Sx", "Sy", "Sz")]


def p1_center_hamiltonian_MHz(b_ext_T: Sequence[float], jt_axis: Sequence[float]) -> np.ndarray:
    """6x6 P1 Hamiltonian `H/h` (MHz) for field `b_ext_T` and unit Jahn-Teller axis `jt_axis` (same frame)."""
    b = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
    n = np.asarray(jt_axis, dtype=np.float64).reshape(3)
    n = n / np.linalg.norm(n)
    g = P1_CENTER_PARAMETERS["g"][0]
    a_par = P1_CENTER_PARAMETERS["A_parallel_MHz"][0]
    a_perp = P1_CENTER_PARAMETERS["A_perp_MHz"][0]
    p_q = P1_CENTER_PARAMETERS["P_MHz"][0]
    gam_n = P1_CENTER_PARAMETERS["gamma_14N_MHz_per_T"][0]
    a_ten = a_perp * np.eye(3) + (a_par - a_perp) * np.outer(n, n)
    h = np.zeros((6, 6), dtype=np.complex128)
    for a in range(3):
        h += g * MUB_MHZ_PER_T * b[a] * _S_OPS_P1[a]
        h -= gam_n * b[a] * _I_OPS_P1[a]
        for c in range(3):
            if a_ten[a, c] != 0.0:
                h += a_ten[a, c] * (_S_OPS_P1[a] @ _I_OPS_P1[c])
    i_n = sum(n[a] * _I_OPS_P1[a] for a in range(3))
    h += p_q * (i_n @ i_n - (2.0 / 3.0) * np.eye(6))
    return 0.5 * (h + h.conj().T)


def p1_center_states(
    b_ext_T: Sequence[float],
    jt_axis: Sequence[float],
    temperature_K: float = 300.0,
) -> Dict[str, np.ndarray]:
    """Eigen-energies (MHz), eigenvectors, electron moments `<S>` (shape (6, 3)) and thermal populations."""
    h = p1_center_hamiltonian_MHz(b_ext_T, jt_axis)
    w, v = np.linalg.eigh(h)
    mom = np.stack([np.real(np.sum(v.conj() * (op @ v), axis=0)) for op in _S_OPS_P1], axis=1)
    if temperature_K is None or float(temperature_K) <= 0.0:
        raise ValueError("temperature_K must be positive.")
    x = -(w - w[0]) * _MHZ_TO_K / float(temperature_K)
    pop = np.exp(x - np.max(x))
    pop /= np.sum(pop)
    return {"energies_MHz": w, "vectors": v, "moments": mom, "populations": pop}


def _p1_esr_frequencies_MHz(b_nv_T: np.ndarray) -> np.ndarray:
    """Allowed electron-spin-flip transition frequencies (MHz) of P1 for all four JT orientations."""
    out: List[float] = []
    for axis in _JT_AXES_NV:
        st = p1_center_states(b_nv_T, axis, 300.0)
        w, v = st["energies_MHz"], st["vectors"]
        for op in _S_OPS_P1:
            m = np.abs(v.conj().T @ op @ v) ** 2
            for i in range(6):
                for f in range(i + 1, 6):
                    if m[f, i] > 1.0e-3:
                        out.append(abs(w[f] - w[i]))
    return np.unique(np.round(np.asarray(out), 6))


# ----------------------------------------------------------------------------------------------
# Lattice sampling
# ----------------------------------------------------------------------------------------------


def _nearest_fcc(points_half_a: np.ndarray) -> np.ndarray:
    """Nearest point of the D3 (fcc) lattice {integer vectors with even sum} in units of a/2."""
    r = np.rint(points_half_a)
    odd = (np.sum(r, axis=1).astype(np.int64) % 2) != 0
    if np.any(odd):
        diff = points_half_a[odd] - r[odd]
        k = np.argmax(np.abs(diff), axis=1)
        rows = np.arange(r[odd].shape[0])
        step = np.where(diff[rows, k] >= 0.0, 1.0, -1.0)
        r_odd = r[odd].copy()
        r_odd[rows, k] += step
        r[odd] = r_odd
    return r


def _nearest_diamond_site_nm(points_nm: np.ndarray) -> np.ndarray:
    a = DIAMOND_LATTICE_CONSTANT_NM
    half = 0.5 * a
    shift = 0.25 * a * np.ones(3)
    site_a = _nearest_fcc(points_nm / half) * half
    site_b = _nearest_fcc((points_nm - shift) / half) * half + shift
    da = np.sum((points_nm - site_a) ** 2, axis=1)
    db = np.sum((points_nm - site_b) ** 2, axis=1)
    return np.where((da <= db)[:, None], site_a, site_b)


def sample_p1_sites_nm(
    concentration_ppm: float,
    rng: np.random.Generator,
    *,
    radius_nm: float,
    min_distance_nm: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """
    Random P1 positions (crystal frame, nm, relative to the NV vacancy) on carbon sites of diamond
    within `radius_nm`. Returns `(positions, n_excluded)`; the NV's own vacancy and nitrogen sites
    and sites closer than `min_distance_nm` are excluded (counted in `n_excluded`).
    """
    # Sample in a slightly larger sphere so every site inside `radius_nm` has its whole (equal-volume)
    # Voronoi cell covered; sites beyond `radius_nm` are dropped afterwards.
    r_samp = float(radius_nm) + 0.5 * DIAMOND_LATTICE_CONSTANT_NM
    n_sites = DIAMOND_ATOM_DENSITY_PER_NM3 * (4.0 / 3.0) * math.pi * r_samp**3
    n_p1 = int(rng.poisson(float(concentration_ppm) * 1.0e-6 * n_sites))
    if n_p1 == 0:
        return np.zeros((0, 3)), 0
    u = rng.normal(size=(n_p1, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    rad = r_samp * rng.random(n_p1) ** (1.0 / 3.0)
    sites = _nearest_diamond_site_nm(u * rad[:, None])
    sites = np.unique(np.round(sites, 9), axis=0)
    own = np.all(np.abs(sites - _NV_VACANCY_SITE) < 1e-6, axis=1) | np.all(
        np.abs(sites - _NV_NITROGEN_SITE) < 1e-6, axis=1
    )
    dist = np.linalg.norm(sites, axis=1)
    inside = dist <= radius_nm
    bad = own | (dist < float(min_distance_nm)) | ~inside
    return sites[~bad], int(np.count_nonzero(inside & (own | (dist < float(min_distance_nm)))))


# ----------------------------------------------------------------------------------------------
# NV transitions and the exact pair
# ----------------------------------------------------------------------------------------------


def _stress_spec(stress_GPa, nv_orientation: int, stress_parameters) -> Tuple | None:
    """Hashable description of the applied stress (for caching NV systems and pair tables)."""
    if stress_GPa is None:
        return None
    s = np.asarray(stress_GPa, dtype=np.float64).reshape(3, 3)
    p = stress_parameters if isinstance(stress_parameters, str) else tuple(
        sorted((str(k), float(v)) for k, v in dict(stress_parameters).items())
    )
    return (tuple(np.round(0.5 * (s + s.T).ravel(), 12)), int(nv_orientation), p)


def _nv_system(host_nitrogen: str | None, stress: Tuple | None = None):
    if stress is None:
        return ODMRProbe.diamond_nv_minus(host_nitrogen=host_nitrogen).system
    s, k, p = stress
    return ODMRProbe.diamond_nv_minus(
        host_nitrogen=host_nitrogen, stress_GPa=np.asarray(s).reshape(3, 3), nv_orientation=k,
        stress_parameters=p if isinstance(p, str) else dict(p),
    ).system


def _lattice_deformation(stress: Tuple | None, lattice_deformation) -> np.ndarray:
    """`F` acting on the bath positions (frame with the NV along [111]); user `F` is in the crystal frame."""
    from .nv_stress import _ORIENT_ROT, nv_lattice_deformation

    k = 0 if stress is None else int(stress[1])
    if lattice_deformation is not None:
        r = _ORIENT_ROT[k]
        return r @ np.asarray(lattice_deformation, dtype=np.float64).reshape(3, 3) @ r.T
    if stress is None:
        return np.eye(3)
    return nv_lattice_deformation(np.asarray(stress[0]).reshape(3, 3), k)


def _stress_report(stress: Tuple | None, f_def: np.ndarray) -> Dict[str, Any]:
    from .nv_stress import NV_STRESS_PARAMETER_SETS, nv_stress_couplings_MHz

    if stress is None and np.allclose(f_def, np.eye(3)):
        return {}
    out: Dict[str, Any] = {"lattice_deformation": f_def, "lattice_volume_ratio": float(np.linalg.det(f_def))}
    if stress is not None:
        s, k, p = stress
        params = p if isinstance(p, str) else dict(p)
        out.update({
            "stress_GPa": np.asarray(s).reshape(3, 3), "nv_orientation": k,
            "stress_couplings_MHz": nv_stress_couplings_MHz(np.asarray(s).reshape(3, 3), k, params),
            "stress_parameter_provenance": (
                {kk: vv[1].to_dict() for kk, vv in NV_STRESS_PARAMETER_SETS[p].items()} if isinstance(p, str)
                else {"custom": dict(p)}
            ),
        })
    return out


def _transition_table(
    w: np.ndarray,
    v: np.ndarray,
    rho_diag: np.ndarray,
    drive_op: np.ndarray,
    s_ops: Sequence[np.ndarray],
    rel_tol: float = 1.0e-6,
) -> Dict[str, np.ndarray]:
    """Absorption-like transitions `(freq, weight, Delta<S>)` between eigenstates (weight >= 0)."""
    m2 = np.abs(v.conj().T @ drive_op @ v) ** 2
    s_exp = np.stack([np.real(np.sum(v.conj() * (op @ v), axis=0)) for op in s_ops], axis=1)
    dpop = np.abs(rho_diag[:, None] - rho_diag[None, :])  # [i, f]: |p_i - p_f| (ODMR contrast)
    wt = m2.T * dpop  # m2[f, i]
    freq = w[None, :] - w[:, None]  # E_f - E_i, rows i
    mask = (freq > 0.0) & (wt > 0.0)
    if not np.any(mask):
        return {"freq_MHz": np.zeros(0), "weight": np.zeros(0), "delta_S": np.zeros((0, 3))}
    wmax = float(np.max(wt[mask]))
    mask &= wt > rel_tol * wmax
    ii, ff = np.nonzero(mask)
    return {
        "freq_MHz": freq[ii, ff],
        "weight": wt[ii, ff],
        "delta_S": s_exp[ff] - s_exp[ii],
    }


def _eigh_sz_resolved(h: np.ndarray, sz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    `eigh` with exact degeneracies resolved in the NV `S_z` basis (degenerate perturbation theory for the
    first-order bath shift, whose only within-(+-1) matrix elements are those of `S_z`). The tie-breaker
    is 1e-7 MHz, far below any physical scale.
    """
    return np.linalg.eigh(0.5 * (h + h.conj().T) + 1.0e-7 * sz)


def nv_bare_transitions(
    b_nv_T: Sequence[float],
    *,
    coil_direction: Sequence[float] = (1.0, 0.0, 0.0),
    host_nitrogen: str | None = "14N",
    stress_GPa: np.ndarray | None = None,
    nv_orientation: int = 0,
    stress_parameters: str | Mapping[str, float] = "experiment",
) -> Dict[str, np.ndarray]:
    """
    Bare NV^- ODMR transitions in the NV frame with optical m_S = 0 initialization (nuclear spin
    unpolarized): `freq_MHz`, `weight` (relative line strength), and `delta_S` (= <S>_f - <S>_i).
    `stress_GPa` (crystal frame, tensile +) adds the spin-stress coupling of NV orientation `nv_orientation`.
    """
    sysm = _nv_system(host_nitrogen, _stress_spec(stress_GPa, nv_orientation, stress_parameters))
    b = np.asarray(b_nv_T, dtype=np.float64).reshape(3)
    w, v = _eigh_sz_resolved(sysm.hamiltonian_MHz(b_ext_T=b), sysm.S0_ops[2])
    c = np.asarray(coil_direction, dtype=np.float64).reshape(3)
    c = c / np.linalg.norm(c)
    drive = sum(c[a] * sysm.S0_ops[a] for a in range(3))
    rho0 = sysm.P_ms0 / np.real(np.trace(sysm.P_ms0))
    rho_diag = np.real(np.sum(v.conj() * (rho0 @ v), axis=0))
    return _transition_table(w, v, rho_diag, drive, sysm.S0_ops)


def _dipolar_tensors_MHz(r_nv_frame_nm: np.ndarray, j0: float) -> np.ndarray:
    r = np.linalg.norm(r_nv_frame_nm, axis=1)
    rh = r_nv_frame_nm / r[:, None]
    eye = np.eye(3)[None, :, :]
    return (j0 / r**3)[:, None, None] * (eye - 3.0 * rh[:, :, None] * rh[:, None, :])


class _ExactPair:
    """NV(14N) x P1(14N) pair Hamiltonian for one NV-P1 separation and P1 JT orientation."""

    def __init__(self, sysm, b_nv: np.ndarray, drive: np.ndarray, temperature_K: float):
        self.sysm = sysm
        self.b = b_nv
        self.h_nv = sysm.hamiltonian_MHz(b_ext_T=b_nv)
        self.d_nv = sysm.dim
        self.eye_nv = np.eye(self.d_nv)
        self.eye_p1 = np.eye(6)
        self.s_nv = [np.kron(op, self.eye_p1) for op in sysm.S0_ops]
        self.s_p1 = [np.kron(self.eye_nv, op) for op in _S_OPS_P1]
        self.drive = np.kron(drive, self.eye_p1)
        self.rho_nv = sysm.P_ms0 / np.real(np.trace(sysm.P_ms0))
        self.temperature_K = temperature_K
        self._p1_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.ss = np.stack([[self.s_nv[a] @ self.s_p1[c] for c in range(3)] for a in range(3)])  # (3,3,D,D)
        self.h_nv_full = np.kron(self.h_nv, self.eye_p1)

    def _p1(self, orient: int) -> Tuple[np.ndarray, np.ndarray]:
        if orient not in self._p1_cache:
            h = p1_center_hamiltonian_MHz(self.b, _JT_AXES_NV[orient])
            st = p1_center_states(self.b, _JT_AXES_NV[orient], self.temperature_K)
            rho = st["vectors"] @ np.diag(st["populations"]) @ st["vectors"].conj().T
            self._p1_cache[orient] = (h, rho)
        return self._p1_cache[orient]

    def transitions(
        self, t_dd: np.ndarray, orient: int, h_nv_extra: np.ndarray | None = None
    ) -> Dict[str, np.ndarray]:
        """Pair transitions; `h_nv_extra` (NV-space, MHz) adds e.g. a Stark term and a static mean field."""
        h_p1, rho_p1 = self._p1(orient)
        h = self.h_nv_full + np.kron(self.eye_nv, h_p1) + np.einsum("ac,acij->ij", t_dd, self.ss)
        if h_nv_extra is not None:
            h = h + np.kron(h_nv_extra, self.eye_p1)
        w, v = _eigh_sz_resolved(h, self.s_nv[2])
        rho0 = np.kron(self.rho_nv, rho_p1)
        rho_diag = np.real(np.sum(v.conj() * (rho0 @ v), axis=0))
        return _transition_table(w, v, rho_diag, self.drive, self.s_nv)


# ----------------------------------------------------------------------------------------------
# Spectrum
# ----------------------------------------------------------------------------------------------


def _sz_coupled_gap_MHz(sysm, b_nv: np.ndarray) -> float:
    """Smallest splitting between NV eigenstates connected by `S_z` (the within-(+-1) bath coupling)."""
    w, v = _eigh_sz_resolved(sysm.hamiltonian_MHz(b_ext_T=b_nv), sysm.S0_ops[2])
    sz = np.abs(v.conj().T @ sysm.S0_ops[2] @ v)
    np.fill_diagonal(sz, 0.0)
    ii, jj = np.nonzero(sz > 0.05)
    return float(np.min(np.abs(w[ii] - w[jj]))) if ii.size else float("inf")


def _check_static_bath_validity(
    b_nv: np.ndarray,
    bare: Mapping[str, np.ndarray],
    crossing_window_MHz: float | None,
    concentration_ppm: float,
    nv_system=None,
):
    """
    Refuses NV-P1 cross relaxation and the NV GSLAC, where the bath cannot be static. The default window
    is `max(5 MHz, 10 x Kittel-Abrahams HWHM)`: P1 fields must stay small compared with the NV level
    spacing and the NV-P1 detuning. With `nv_system` (first-order far field) it also refuses NV levels
    coupled by `S_z` that are split by less than the window (e.g. the 14N m_I = 0 doublet near B = 0,
    split only by ~kHz second-order hyperfine terms): there the far field must be diagonalized
    (`far_field="mean_field"`).
    """
    if crossing_window_MHz is None:
        crossing_window_MHz = max(5.0, 10.0 * kittel_abrahams_hwhm_MHz(concentration_ppm))
    if nv_system is not None:
        sz_gap = _sz_coupled_gap_MHz(nv_system, b_nv)
        if sz_gap < crossing_window_MHz:
            raise SolverRefusalError(
                f"NV levels coupled by S_z are split by only {sz_gap:.3g} MHz (< {crossing_window_MHz} MHz): "
                "first-order bath shifts are invalid; use method='monte_carlo' with far_field='mean_field'.",
                {
                    "solver": "simulate_nv_p1_static_spectrum",
                    "eligible": False,
                    "sz_coupled_gap_MHz": sz_gap,
                    "crossing_window_MHz": float(crossing_window_MHz),
                    "recommended": ["method='monte_carlo', far_field='mean_field'"],
                },
            )
    p1_lines = _p1_esr_frequencies_MHz(b_nv)
    nv_lines = bare["freq_MHz"]
    gap = float(np.min(np.abs(nv_lines[:, None] - p1_lines[None, :]))) if p1_lines.size else float("inf")
    if gap < crossing_window_MHz or float(np.min(nv_lines)) < crossing_window_MHz:
        raise SolverRefusalError(
            f"NV transition within {crossing_window_MHz} MHz of a P1 ESR line (gap {gap:.1f} MHz) or of zero "
            f"frequency (lowest NV line {float(np.min(nv_lines)):.1f} MHz): NV-P1 cross relaxation / GSLAC "
            "mixing makes the static-bath model invalid here.",
            {
                "solver": "simulate_nv_p1_static_spectrum",
                "eligible": False,
                "nv_p1_gap_MHz": gap,
                "lowest_nv_line_MHz": float(np.min(nv_lines)),
                "crossing_window_MHz": float(crossing_window_MHz),
                "recommended": ["move the field away from the NV-P1 resonance", "stage 1.5 dynamic NV+P1 model"],
            },
        )
    return p1_lines, gap


def _lorentzian_sum(freqs: np.ndarray, centers: np.ndarray, weights: np.ndarray, fwhm: float) -> np.ndarray:
    g = 0.5 * fwhm
    out = np.zeros_like(freqs)
    step = max(1, int(2.0e6 // max(1, freqs.size)))
    for i0 in range(0, centers.size, step):
        c = centers[i0 : i0 + step]
        wt = weights[i0 : i0 + step]
        out += np.sum(wt[None, :] * (g / math.pi) / ((freqs[:, None] - c[None, :]) ** 2 + g * g), axis=1)
    return out


def _simulate_monte_carlo(
    concentration_ppm: float,
    b_ext_T: Sequence[float],
    *,
    freqs_MHz: Sequence[float] | None = None,
    coil_direction: Sequence[float] = (1.0, 0.0, 0.0),
    temperature_K: float = 300.0,
    n_configurations: int = 2000,
    intrinsic_fwhm_MHz: float = 0.2,
    exact_pair_radius_nm: float = 1.5,
    min_distance_nm: float = 0.5,
    radius_factor: float = 10.0,
    min_radius_nm: float = 5.0,
    crossing_window_MHz: float | None = None,
    host_nitrogen: str | None = "14N",
    seed: int = 2026,
    keep_shift_samples: bool = True,
    charge_environment: ChargeEnvironment | None = None,
    far_field: str | None = None,
    stress_GPa: np.ndarray | None = None,
    nv_orientation: int = 0,
    stress_parameters: str | Mapping[str, float] = "experiment",
    lattice_deformation: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Configuration-averaged static ODMR spectrum of one NV^- (NV frame: z || NV axis) in a random P1 bath.

    `b_ext_T` and `coil_direction` are given in the NV frame (x' || [-1,-1,2], z' || [111]).
    Returns the averaged line strength on `freqs_MHz` (Lorentzian intrinsic width
    `intrinsic_fwhm_MHz`), the bare transitions, far-field shift samples per bare transition,
    the Kittel-Abrahams reference width, and bookkeeping on exact pairs and excluded sites.

    `far_field="first_order"` shifts the bare lines by `Delta<S> . h_far`; `"mean_field"` adds
    `S_NV . h_far` (and the Stark term) to the NV Hamiltonian and diagonalizes it for each configuration,
    which stays exact for the static bath when the far field is not small compared with an NV level
    splitting (e.g. near B = 0 with a transverse electric field). With `charge_environment` the bath is
    placed by `sample_charge_configuration` and `"mean_field"` is the default.
    """
    conc = float(concentration_ppm)
    if conc < 0.0:
        raise ValueError("concentration_ppm must be non-negative.")
    if far_field is None:
        far_field = "mean_field" if charge_environment is not None else "first_order"
    far_field = str(far_field).strip().lower()
    if far_field not in ("first_order", "mean_field"):
        raise ValueError(f"far_field must be 'first_order' or 'mean_field', got {far_field!r}.")
    mean_field = far_field == "mean_field"
    env = charge_environment
    b_nv = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
    stress = _stress_spec(stress_GPa, nv_orientation, stress_parameters)
    f_def = _lattice_deformation(stress, lattice_deformation)
    vol_ratio = float(np.linalg.det(f_def))
    sysm = _nv_system(host_nitrogen, stress)
    c = np.asarray(coil_direction, dtype=np.float64).reshape(3)
    c = c / np.linalg.norm(c)
    drive = sum(c[a] * sysm.S0_ops[a] for a in range(3))

    bare = nv_bare_transitions(b_nv, coil_direction=c, host_nitrogen=host_nitrogen, stress_GPa=stress_GPa,
                               nv_orientation=nv_orientation, stress_parameters=stress_parameters)
    if bare["freq_MHz"].size == 0:
        raise ValueError("No allowed NV transitions for this field / coil direction.")

    p1_lines, gap = _check_static_bath_validity(
        b_nv, bare, crossing_window_MHz, conc, nv_system=None if mean_field else sysm
    )
    nv_lines = bare["freq_MHz"]

    n_nm3 = conc * 1.0e-6 * DIAMOND_ATOM_DENSITY_PER_NM3
    r_s = (3.0 / (4.0 * math.pi * n_nm3)) ** (1.0 / 3.0) if n_nm3 > 0.0 else float("inf")
    radius_nm = max(float(min_radius_nm), float(radius_factor) * r_s) if n_nm3 > 0.0 else float(min_radius_nm)
    j0 = electron_dipolar_constant_MHz_nm3()

    # P1 moments and populations per JT orientation (NV frame).
    p1_tab = [p1_center_states(b_nv, ax, temperature_K) for ax in _JT_AXES_NV]
    p1_mom = np.stack([t["moments"] for t in p1_tab])  # (4, 6, 3)
    p1_cdf = np.stack([np.cumsum(t["populations"]) for t in p1_tab])  # (4, 6)

    rng = np.random.default_rng(int(seed))
    pair = _ExactPair(sysm, b_nv, drive, float(temperature_K)) if exact_pair_radius_nm > 0.0 else None
    n_bare = nv_lines.size
    n_conf = int(n_configurations)
    shifts = np.zeros((n_conf, n_bare))
    centers: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    n_exact = 0
    n_excluded = 0
    n_p1_total = 0
    exact_distances: List[float] = []
    h_nv0 = sysm.hamiltonian_MHz(b_ext_T=b_nv)
    rho_nv0 = sysm.P_ms0 / np.real(np.trace(sysm.P_ms0))
    e_fields = np.zeros((n_conf, 3))
    nearest_plus = np.full(n_conf, np.inf)
    n_plus_total = 0

    for k in range(n_conf):
        h_extra = None
        if env is not None:
            cfg = sample_charge_configuration(conc, env, rng, radius_nm=radius_nm, min_distance_nm=min_distance_nm,
                                              deformation=None if vol_ratio == 1.0 and np.allclose(f_def, np.eye(3)) else f_def)
            sites, n_exc = cfg["p1_sites_nm"], cfg["n_excluded"]
            e_fields[k] = _CRYSTAL_TO_NV @ cfg["electric_field_V_per_cm"]
            nearest_plus[k] = cfg["nearest_ionized_donor_nm"]
            n_plus_total += cfg["ionized_donor_sites_nm"].shape[0]
            h_extra = nv_stark_hamiltonian_MHz(
                e_fields[k], sysm.S0_ops,
                d_parallel_Hz_cm_per_V=env.d_parallel_Hz_cm_per_V, d_perp_Hz_cm_per_V=env.d_perp_Hz_cm_per_V,
            )
        else:
            sites, n_exc = sample_p1_sites_nm(conc, rng, radius_nm=radius_nm, min_distance_nm=min_distance_nm)
            if stress is not None or lattice_deformation is not None:
                sites = sites @ f_def.T
        n_excluded += n_exc
        n_p1_total += sites.shape[0]
        h_loc = np.zeros(3)
        near_idx = -1
        if sites.shape[0] > 0:
            r_nv = sites @ _CRYSTAL_TO_NV.T
            dist = np.linalg.norm(r_nv, axis=1)
            orient = rng.integers(0, 4, size=sites.shape[0])
            u = rng.random(sites.shape[0])
            state = np.minimum(np.sum(u[:, None] >= p1_cdf[orient], axis=1), 5)
            mom = p1_mom[orient, state]  # (n, 3)
            t_dd = _dipolar_tensors_MHz(r_nv, j0)
            if pair is not None:
                j_near = int(np.argmin(dist))
                if dist[j_near] <= exact_pair_radius_nm:
                    near_idx = j_near
            far = np.ones(sites.shape[0], dtype=bool)
            if near_idx >= 0:
                far[near_idx] = False
            h_loc = np.einsum("nab,nb->a", t_dd[far], mom[far])
        shifts[k] = bare["delta_S"] @ h_loc
        if mean_field:
            h_mf = sum(h_loc[a] * sysm.S0_ops[a] for a in range(3))
            if h_extra is not None:
                h_mf = h_mf + h_extra
            if near_idx >= 0:
                n_exact += 1
                exact_distances.append(float(dist[near_idx]))
                tr = pair.transitions(t_dd[near_idx], int(orient[near_idx]), h_nv_extra=h_mf)
            else:
                w_k, v_k = _eigh_sz_resolved(h_nv0 + h_mf, sysm.S0_ops[2])
                rd = np.real(np.sum(v_k.conj() * (rho_nv0 @ v_k), axis=0))
                tr = _transition_table(w_k, v_k, rd, drive, sysm.S0_ops)
            centers.append(tr["freq_MHz"])
            weights.append(tr["weight"])
            continue
        if near_idx >= 0:
            n_exact += 1
            exact_distances.append(float(dist[near_idx]))
            tr = pair.transitions(t_dd[near_idx], int(orient[near_idx]))
            centers.append(tr["freq_MHz"] + tr["delta_S"] @ h_loc)
            weights.append(tr["weight"])
        else:
            centers.append(nv_lines + shifts[k])
            weights.append(bare["weight"])

    all_c = np.concatenate(centers)
    all_w = np.concatenate(weights) / float(n_configurations)
    if freqs_MHz is None:
        lo, hi = float(np.min(nv_lines)), float(np.max(nv_lines))
        pad = max(10.0, 20.0 * kittel_abrahams_hwhm_MHz(conc) + 5.0 * intrinsic_fwhm_MHz)
        if env is not None:
            e_perp = np.linalg.norm(e_fields[:, :2], axis=1)
            pad += 2.0 * float(np.percentile(e_perp, 95.0)) * env.d_perp_Hz_cm_per_V * 1.0e-6
        w_l = float(intrinsic_fwhm_MHz)
        near = np.unique(np.round(np.asarray(nv_lines, dtype=np.float64).reshape(-1), 6))[:, None] + np.linspace(-12.0, 12.0, 241) * w_l
        freqs = np.unique(np.concatenate([np.linspace(lo - pad, hi + pad, 4001), near.reshape(-1)]))
    else:
        freqs = np.asarray(freqs_MHz, dtype=np.float64)
    spectrum = _lorentzian_sum(freqs, all_c, all_w, float(intrinsic_fwhm_MHz))

    p_exact_expected = (
        1.0 - math.exp(-n_nm3 / vol_ratio * (4.0 / 3.0) * math.pi * (exact_pair_radius_nm**3 - min_distance_nm**3))
        if exact_pair_radius_nm > min_distance_nm
        else 0.0
    )
    assumptions = [
        "static (frozen) P1 bath: no flip-flop dynamics or spectral diffusion (stage 2: CCE)",
        "point-dipole NV-P1 coupling; NV spin density at the vacancy site",
        "nearest P1 within exact_pair_radius_nm diagonalized exactly; all others "
        + ("as a static mean field in the NV Hamiltonian" if mean_field else "first order"),
        "P1 Jahn-Teller orientations equally likely; P1 states thermal at temperature_K",
        "single NV orientation (NV frame); no sample-shape (demagnetizing) mean field",
        f"NV-P1 sites closer than {min_distance_nm} nm excluded (other defect complexes)",
    ]
    out_charge: Dict[str, Any] = {}
    if env is not None:
        assumptions += [
            f"charged defects placed by model {env.model!r}; point charges screened by eps_r = "
            f"{env.relative_permittivity}; NV^- charge at the vacancy site",
            "NV ground-state Stark coupling only (no strain, no field gradients); charges beyond the bath "
            "radius ignored",
        ]
        out_charge = {
            "charge_environment": env.to_dict(),
            "electric_field_V_per_cm": e_fields,
            "nearest_ionized_donor_nm": nearest_plus,
            "mean_ionized_donors_per_configuration": n_plus_total / float(n_conf),
            "stark_parameter_provenance": {k: v[1].to_dict() for k, v in NV_STARK_PARAMETERS.items()},
        }
    if stress is not None or lattice_deformation is not None:
        assumptions.append(
            "NV ground-state spin-stress coupling (linear, nv_stress); bath positions deformed by F = I + "
            "epsilon (linear elasticity unless lattice_deformation is given); P1 parameters unstressed"
        )
    return {
        **out_charge,
        **_stress_report(stress, f_def),
        "far_field": far_field,
        "freqs_MHz": freqs,
        "line_strength": spectrum,
        "stick_freqs_MHz": all_c,
        "stick_weights": all_w,
        "bare_transitions": bare,
        "shift_samples_MHz": shifts if (keep_shift_samples and not mean_field) else None,
        "kittel_abrahams_hwhm_MHz": kittel_abrahams_hwhm_MHz(conc),
        "p1_number_density_per_nm3": n_nm3,
        "bath_radius_nm": radius_nm,
        "mean_p1_per_configuration": n_p1_total / float(n_configurations),
        "exact_pair_fraction": n_exact / float(n_configurations),
        "exact_pair_fraction_expected": p_exact_expected,
        "exact_pair_distances_nm": np.asarray(exact_distances),
        "excluded_sites_per_configuration": n_excluded / float(n_configurations),
        "nv_p1_gap_MHz": gap,
        "p1_esr_lines_MHz": p1_lines,
        "assumptions": assumptions,
        "parameter_provenance": {k: v[1].to_dict() for k, v in P1_CENTER_PARAMETERS.items()},
        "method": "monte_carlo",
    }


# ----------------------------------------------------------------------------------------------
# Characteristic function of the dipolar shift from a continuum of P1 beyond a radius
# ----------------------------------------------------------------------------------------------

_EULER_GAMMA = 0.5772156649015329


def _si_cin(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Si(x) and Ci(x) - gamma - ln x for x > 0 (series for x <= 20, asymptotic beyond)."""
    x = np.asarray(x, dtype=np.float64)
    si = np.zeros_like(x)
    cin = np.zeros_like(x)
    small = x <= 20.0
    xs = x[small]
    if xs.size:
        x2 = xs * xs
        term = xs.copy()  # (-1)^n x^{2n+1}/(2n+1)!
        acc_si = np.zeros_like(xs)
        u = -0.5 * x2  # (-1)^n x^{2n}/(2n)!, n = 1
        acc_ci = np.zeros_like(xs)
        for n in range(0, 80):
            acc_si += term / (2 * n + 1)
            term = -term * x2 / ((2 * n + 2) * (2 * n + 3))
            m = n + 1
            acc_ci += u / (2 * m)
            u = -u * x2 / ((2 * m + 1) * (2 * m + 2))
        si[small] = acc_si
        cin[small] = acc_ci
    xl = x[~small]
    if xl.size:
        inv2 = 1.0 / (xl * xl)
        f = np.zeros_like(xl)
        g = np.zeros_like(xl)
        tf = np.ones_like(xl)
        tg = np.ones_like(xl)
        for k in range(0, 9):
            f += tf
            g += tg
            tf = -tf * (2 * k + 1) * (2 * k + 2) * inv2
            tg = -tg * (2 * k + 2) * (2 * k + 3) * inv2
        f = f / xl
        g = g * inv2
        si[~small] = 0.5 * math.pi - f * np.cos(xl) - g * np.sin(xl)
        cin[~small] = f * np.sin(xl) - g * np.cos(xl) - _EULER_GAMMA - np.log(xl)
    return si, cin


_G_LOGX = np.linspace(-8.0, 8.0, 16001)


def _g_tables() -> Tuple[np.ndarray, np.ndarray]:
    xg = 10.0 ** _G_LOGX
    si, cin = _si_cin(xg)
    g_c = (np.cos(xg) - 1.0) / xg + si
    g_s = (xg - np.sin(xg)) / xg + cin
    return g_c, g_s


_G_C_TAB, _G_S_TAB = _g_tables()


def _g_c_s(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """G_c(x) = int_0^x (1 - cos y)/y^2 dy and G_s(x) = int_0^x (sin y - y)/y^2 dy (x >= 0)."""
    x = np.asarray(x, dtype=np.float64)
    lx = np.log10(np.maximum(x, 1.0e-300))
    gc = np.interp(lx, _G_LOGX, _G_C_TAB)
    gs = np.interp(lx, _G_LOGX, _G_S_TAB)
    lo = x < 1.0e-8
    gc = np.where(lo, 0.5 * x, gc)
    gs = np.where(lo, -x * x / 12.0, gs)
    hi = x > 1.0e8
    gc = np.where(hi, 0.5 * math.pi, gc)
    gs = np.where(hi, 1.0 - _EULER_GAMMA - np.log(np.maximum(x, 1.0)), gs)
    return gc, gs


def _sphere_quadrature(n_mu: int = 24, n_phi: int = 48) -> Tuple[np.ndarray, np.ndarray]:
    mu, w_mu = np.polynomial.legendre.leggauss(n_mu)
    phi = (np.arange(n_phi) + 0.5) * (2.0 * math.pi / n_phi)
    mm, pp = np.meshgrid(mu, phi, indexing="ij")
    st = np.sqrt(1.0 - mm * mm)
    dirs = np.stack([st * np.cos(pp), st * np.sin(pp), mm], axis=-1).reshape(-1, 3)
    w = (w_mu[:, None] * np.full(n_phi, 2.0 * math.pi / n_phi)[None, :]).ravel()
    return dirs, w


_SPHERE_DIRS, _SPHERE_W = _sphere_quadrature(16, 32)


def _continuum_log_cf(
    t: np.ndarray,
    delta_s: np.ndarray,
    p1_mom: np.ndarray,
    p1_pw: np.ndarray,
    c_frac: float,
    r_min_nm: float,
    j0: float,
    n_coarse: int = 2049,
) -> np.ndarray:
    """
    log of E[exp(-2 pi i t delta)] for the first-order shift `delta = Delta<S> . T(r) . <S_P1>` from a
    Poisson continuum of P1 (density `c_frac` x carbon density) at r > `r_min_nm`:
    `-n int_{r>R} d^3r <1 - e^{-2 pi i t delta}> = -n sum_dir w (1/3) <|a| G_c(|a| S) + i a G_s(|a| S)>`,
    `a = 2 pi t J0 u(dir)`, `u = Delta<S> . (I - 3 r r) . <S_P1>`, `S = R^-3`.
    Evaluated on a coarse |t| grid and interpolated; E[...] at -t is the complex conjugate.
    """
    n_dens = c_frac * DIAMOND_ATOM_DENSITY_PER_NM3
    if n_dens <= 0.0 or t.size == 0:
        return np.zeros(t.size, dtype=np.complex128)
    s_cut = 1.0 / r_min_nm**3
    dirs, wq = _SPHERE_DIRS, _SPHERE_W
    m = p1_mom.reshape(-1, 3)  # (24, 3)
    pw = p1_pw.reshape(-1)
    ds = np.asarray(delta_s, dtype=np.float64)
    u = (m @ ds)[None, :] - 3.0 * (dirs @ ds)[:, None] * (dirs @ m.T)  # (n_dir, 24)
    amp = (wq[:, None] * pw[None, :] / 3.0).ravel()
    a_unit = 2.0 * math.pi * j0 * u.ravel()  # a = a_unit * t
    t_max = float(np.max(np.abs(t)))
    # log-spaced |t| nodes: the CF decays on 1/(2 pi Gamma), which can be far below t_max at high density
    tc = np.concatenate([[0.0], np.geomspace(t_max * 1.0e-7, t_max, int(n_coarse) - 1)])
    out_c = np.zeros(tc.size, dtype=np.complex128)
    chunk = max(1, int(4.0e6 // max(1, a_unit.size)))
    for i0 in range(0, tc.size, chunk):
        tt = tc[i0 : i0 + chunk]
        a = tt[:, None] * a_unit[None, :]
        aa = np.abs(a)
        gc, gs = _g_c_s(aa * s_cut)
        out_c[i0 : i0 + chunk] = -n_dens * np.sum(amp[None, :] * (aa * gc + 1j * a * gs), axis=1)
    ta = np.abs(t)
    re = np.interp(ta, tc, out_c.real)
    im = np.interp(ta, tc, out_c.imag)
    return re + 1j * np.where(t >= 0.0, im, -im)


# ----------------------------------------------------------------------------------------------
# Deterministic near-shell enumeration
# ----------------------------------------------------------------------------------------------

_PAIR_CACHE: Dict[Tuple, Dict[str, Any]] = {}


def _enumerate_near_sites_nm(r_max_nm: float, r_min_nm: float) -> np.ndarray:
    """All carbon sites of diamond with r_min <= |r| <= r_max (crystal frame, nm), sorted by distance."""
    a = DIAMOND_LATTICE_CONSTANT_NM
    n = int(math.ceil(r_max_nm / (0.5 * a))) + 1
    rng_i = np.arange(-n, n + 1)
    ii, jj, kk = np.meshgrid(rng_i, rng_i, rng_i, indexing="ij")
    pts = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)
    fcc = pts[(np.sum(pts, axis=1) % 2) == 0] * (0.5 * a)
    sites = np.vstack([fcc, fcc + 0.25 * a])
    d = np.linalg.norm(sites, axis=1)
    own = (d < 1e-9) | np.all(np.abs(sites - _NV_NITROGEN_SITE) < 1e-9, axis=1)
    keep = (~own) & (d >= r_min_nm) & (d <= r_max_nm)
    sites, d = sites[keep], d[keep]
    order = np.lexsort((sites[:, 2], sites[:, 1], sites[:, 0], np.round(d, 9)))
    return sites[order]


def _near_pair_table(
    sysm, b_nv: np.ndarray, coil: np.ndarray, drive: np.ndarray, temperature_K: float,
    r_exact: float, r_min: float, host_nitrogen: str | None,
    stress: Tuple | None = None, f_def: np.ndarray | None = None,
) -> Dict[str, Any]:
    f_def = np.eye(3) if f_def is None else f_def
    key = (tuple(np.round(b_nv, 12)), tuple(np.round(coil, 12)), float(temperature_K), float(r_exact),
           float(r_min), host_nitrogen, stress, tuple(np.round(f_def.ravel(), 12)))
    if key in _PAIR_CACHE:
        return _PAIR_CACHE[key]
    sites = _enumerate_near_sites_nm(r_exact, r_min)
    r_nv = sites @ f_def.T @ _CRYSTAL_TO_NV.T
    j0 = electron_dipolar_constant_MHz_nm3()
    t_dd = _dipolar_tensors_MHz(r_nv, j0) if sites.shape[0] else np.zeros((0, 3, 3))
    pair = _ExactPair(sysm, b_nv, drive, float(temperature_K))
    lines = []  # per site: list over orientations of transition dicts
    for s_idx in range(sites.shape[0]):
        lines.append([pair.transitions(t_dd[s_idx], o) for o in range(4)])
    tab = {"sites_nm": sites, "r_nm": np.linalg.norm(sites, axis=1), "t_dd": t_dd, "lines": lines}
    if len(_PAIR_CACHE) > 16:
        _PAIR_CACHE.clear()
    _PAIR_CACHE[key] = tab
    return tab


def _simulate_enumerate(
    concentration_ppm: float,
    b_ext_T: Sequence[float],
    *,
    freqs_MHz: Sequence[float] | None,
    coil_direction: Sequence[float],
    temperature_K: float,
    n_configurations: int,
    intrinsic_fwhm_MHz: float,
    exact_pair_radius_nm: float,
    min_distance_nm: float,
    radius_factor: float,
    min_radius_nm: float,
    crossing_window_MHz: float | None,
    host_nitrogen: str | None,
    seed: int,
    keep_shift_samples: bool,
    n_shell_bins: int,
    stress_GPa: np.ndarray | None = None,
    nv_orientation: int = 0,
    stress_parameters: str | Mapping[str, float] = "experiment",
    lattice_deformation: np.ndarray | None = None,
) -> Dict[str, Any]:
    conc = float(concentration_ppm)
    if conc < 0.0:
        raise ValueError("concentration_ppm must be non-negative.")
    ignored_enum: List[str] = []
    if abs(float(radius_factor) - 10.0) > 1.0e-12:
        ignored_enum.append(f"radius_factor={radius_factor}")
    if abs(float(min_radius_nm) - 5.0) > 1.0e-12:
        ignored_enum.append(f"min_radius_nm={min_radius_nm}")
    if not bool(keep_shift_samples):
        ignored_enum.append("keep_shift_samples=False")
    if ignored_enum:
        import warnings as _warnings

        _warnings.warn(
            "p1_bath method='enumerate' integrates the far-field continuum analytically and does not emit "
            f"Monte Carlo shift samples; ignoring {', '.join(ignored_enum)}.",
            UserWarning,
            stacklevel=3,
        )
    c_frac = conc * 1.0e-6
    fwhm = float(intrinsic_fwhm_MHz)
    if fwhm <= 0.0:
        raise ValueError("intrinsic_fwhm_MHz must be positive for the enumerated spectrum.")
    b_nv = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
    stress = _stress_spec(stress_GPa, nv_orientation, stress_parameters)
    f_def = _lattice_deformation(stress, lattice_deformation)
    vol_ratio = float(np.linalg.det(f_def))
    sysm = _nv_system(host_nitrogen, stress)
    coil = np.asarray(coil_direction, dtype=np.float64).reshape(3)
    coil = coil / np.linalg.norm(coil)
    drive = sum(coil[a] * sysm.S0_ops[a] for a in range(3))
    bare = nv_bare_transitions(b_nv, coil_direction=coil, host_nitrogen=host_nitrogen, stress_GPa=stress_GPa,
                               nv_orientation=nv_orientation, stress_parameters=stress_parameters)
    if bare["freq_MHz"].size == 0:
        raise ValueError("No allowed NV transitions for this field / coil direction.")
    p1_lines, gap = _check_static_bath_validity(b_nv, bare, crossing_window_MHz, conc, nv_system=sysm)
    # Spectrum classes: lines carrying >= 1e-3 of the strongest weight (the validity check used all lines).
    keep = bare["weight"] >= 1.0e-3 * float(np.max(bare["weight"]))
    nu_b, w_b, ds_b = bare["freq_MHz"][keep], bare["weight"][keep], bare["delta_S"][keep]
    n_cls = nu_b.size

    r_exact = float(exact_pair_radius_nm)
    r_min = float(min_distance_nm)
    use_near = r_exact > r_min
    tab = (
        _near_pair_table(sysm, b_nv, coil, drive, temperature_K, r_exact, r_min, host_nitrogen, stress, f_def)
        if use_near
        else {"sites_nm": np.zeros((0, 3)), "r_nm": np.zeros(0), "t_dd": np.zeros((0, 3, 3)), "lines": []}
    )
    n_near = tab["sites_nm"].shape[0]
    # Probability that site s is the nearest occupied near site (sites sorted by distance).
    w_site = c_frac * (1.0 - c_frac) ** np.arange(n_near)
    p_none = (1.0 - c_frac) ** n_near

    # Shell bins (contiguous in the distance-sorted list).
    n_bins = max(1, min(int(n_shell_bins), n_near)) if n_near else 0
    bin_of = (np.arange(n_near) * n_bins) // max(1, n_near) if n_near else np.zeros(0, dtype=np.int64)

    # ---- rest of the bath: first-order shifts via characteristic functions (no sampling) ----
    n_nm3 = c_frac * DIAMOND_ATOM_DENSITY_PER_NM3
    j0 = electron_dipolar_constant_MHz_nm3()
    p1_tab = [p1_center_states(b_nv, ax, temperature_K) for ax in _JT_AXES_NV]
    p1_mom = np.stack([t["moments"] for t in p1_tab])  # (4, 6, 3)
    p1_pw = np.stack([t["populations"] for t in p1_tab]) / 4.0  # (4, 6), sums to 1
    r_far_in = r_exact if use_near else r_min
    r_lat = max(r_far_in + 1.5, 3.0)
    shell = _enumerate_near_sites_nm(r_lat, r_far_in)
    shell = shell[np.linalg.norm(shell, axis=1) > r_far_in + 1.0e-9]
    t_shell = _dipolar_tensors_MHz(shell @ f_def.T @ _CRYSTAL_TO_NV.T, j0) if shell.shape[0] else np.zeros((0, 3, 3))
    radius_nm = float("inf")

    # ---- assign pair lines to bare classes (by Delta<S>) ----
    def _cls(ds_line: np.ndarray, f_line: np.ndarray) -> np.ndarray:
        d2 = np.sum((ds_line[:, None, :] - ds_b[None, :, :]) ** 2, axis=2)
        d2 = d2 + 1.0e-9 * np.abs(f_line[:, None] - nu_b[None, :])
        return np.argmin(d2, axis=1)

    pair_f: List[np.ndarray] = []
    pair_w: List[np.ndarray] = []
    pair_c: List[np.ndarray] = []
    pair_bin: List[np.ndarray] = []
    for s_idx in range(n_near):
        for o in range(4):
            tr = tab["lines"][s_idx][o]
            if tr["freq_MHz"].size == 0:
                continue
            pair_f.append(tr["freq_MHz"])
            pair_w.append(tr["weight"] * (w_site[s_idx] / 4.0))
            pair_c.append(_cls(tr["delta_S"], tr["freq_MHz"]))
            pair_bin.append(np.full(tr["freq_MHz"].size, bin_of[s_idx]))
    pf = np.concatenate(pair_f) if pair_f else np.zeros(0)
    pw = np.concatenate(pair_w) if pair_w else np.zeros(0)
    pc = np.concatenate(pair_c) if pair_c else np.zeros(0, dtype=np.int64)
    pb_ = np.concatenate(pair_bin) if pair_bin else np.zeros(0, dtype=np.int64)

    ka = kittel_abrahams_hwhm_MHz(conc)
    margin = max(20.0, 40.0 * ka + 25.0 * fwhm)
    class_grids = []
    shift_kernels: List[Tuple[np.ndarray, np.ndarray]] = []
    cont_cache: Dict[Tuple, np.ndarray] = {}
    lost_kernel = 0.0
    for b in range(n_cls):
        sel = pc == b
        off = pf[sel] - nu_b[b]
        half_w = (float(np.max(np.abs(off))) if off.size else 0.0) + margin
        df = max(fwhm / 4.0, 2.0 * half_w / 2**17)
        n_pts = int(2 ** math.ceil(math.log2(max(64, 2.0 * half_w / df))))
        x = (np.arange(n_pts) - n_pts // 2) * df
        t = np.fft.fftfreq(n_pts, d=df)
        lor = np.exp(-math.pi * fwhm * np.abs(t))

        def _hist(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
            pos = values / df + n_pts // 2
            i_lo = np.floor(pos).astype(np.int64)
            frac = pos - i_lo
            h = np.zeros(n_pts)
            ok = (i_lo >= 0) & (i_lo + 1 < n_pts)
            np.add.at(h, i_lo[ok], weights[ok] * (1.0 - frac[ok]))
            np.add.at(h, i_lo[ok] + 1, weights[ok] * frac[ok])
            return h

        def _shift_cf_terms(t_dd: np.ndarray) -> Tuple[float, np.ndarray]:
            """(W, D(t)) for first-order shifts of sites with tensors t_dd: W - D = sum <1 - e^{-2 pi i t delta}>."""
            nonlocal lost_kernel
            if t_dd.shape[0] == 0:
                return 0.0, np.zeros(n_pts, dtype=np.complex128)
            v = np.einsum("sab,a->sb", t_dd, ds_b[b])
            delta = np.einsum("sb,okb->sok", v, p1_mom).ravel()
            wts = np.broadcast_to(p1_pw, (t_dd.shape[0], 4, 6)).ravel()
            h = _hist(delta, wts)
            w_tot = float(np.sum(wts))
            lost_kernel = max(lost_kernel, c_frac * (w_tot - float(np.sum(h))))
            return w_tot, np.fft.fft(np.fft.ifftshift(h))

        log_far = np.zeros(n_pts, dtype=np.complex128)
        if c_frac > 0.0:
            w_l, d_l = _shift_cf_terms(t_shell)
            ck = (tuple(np.round(ds_b[b], 6)), n_pts, round(df, 12))
            if ck not in cont_cache:
                cont_cache[ck] = _continuum_log_cf(
                    t, ds_b[b], p1_mom, p1_pw, c_frac / vol_ratio, r_lat * vol_ratio ** (1.0 / 3.0), j0
                )
            log_far = -c_frac * (w_l - d_l) + cont_cache[ck]
        # near sites beyond the nearest one (bins > j) as first-order spins
        log_bin = np.zeros((max(1, n_bins), n_pts), dtype=np.complex128)
        if c_frac > 0.0:
            for j in range(n_bins):
                w_j, d_j = _shift_cf_terms(tab["t_dd"][bin_of == j])
                log_bin[j] = -c_frac * (w_j - d_j)
        log_beyond = np.zeros_like(log_bin)
        if n_bins > 1:
            log_beyond[:-1] = np.cumsum(log_bin[::-1], axis=0)[::-1][1:]
        phi_far = np.exp(log_far)

        acc = np.fft.fft(_hist(np.zeros(1), np.array([p_none * w_b[b]]))) * phi_far
        for j in range(n_bins):
            m = sel & (pb_ == j)
            if not np.any(m):
                continue
            sticks = _hist(pf[m] - nu_b[b], pw[m])
            acc = acc + np.fft.fft(sticks) * phi_far * np.exp(log_beyond[j])
        y = np.real(np.fft.ifft(acc * lor)) / df
        class_grids.append((nu_b[b] + x, y))
        phi_all = phi_far * np.exp(np.sum(log_bin[:n_bins], axis=0)) if n_bins else phi_far
        kern = np.fft.fftshift(np.real(np.fft.ifft(phi_all))) / df
        shift_kernels.append((x, kern))

    if freqs_MHz is None:
        lo = min(g[0][0] for g in class_grids)
        hi = max(g[0][-1] for g in class_grids)
        # Uniform grid plus points that resolve every line (its own fine grid within 12 widths of the unshifted line)
        w_l = float(intrinsic_fwhm_MHz) + 2.0 * float(ka)
        near = [gx[np.abs(gx - f0) < 12.0 * w_l] for (gx, _), f0 in zip(class_grids, nu_b)]
        near = [g[:: max(1, int(0.05 * w_l / (g[1] - g[0])))] if g.size > 1 else g for g in near]
        freqs = np.unique(np.concatenate([np.linspace(lo, hi, 8001), *near]))
    else:
        freqs = np.asarray(freqs_MHz, dtype=np.float64)
    spectrum = np.zeros_like(freqs)
    for gx, gy in class_grids:
        spectrum += np.interp(freqs, gx, gy, left=0.0, right=0.0)

    return {
        **_stress_report(stress, f_def),
        "freqs_MHz": freqs,
        "line_strength": spectrum,
        "bare_transitions": {k: v[keep] for k, v in bare.items()},  # indexed like shift_kernels
        "all_bare_transitions": bare,
        "shift_samples_MHz": None,
        "shift_kernels": shift_kernels,
        "kittel_abrahams_hwhm_MHz": ka,
        "p1_number_density_per_nm3": n_nm3,
        "bath_radius_nm": radius_nm,
        "near_sites": int(n_near),
        "near_site_distances_nm": tab["r_nm"],
        "nearest_site_weights": w_site,
        "exact_pair_fraction": 1.0 - p_none,
        "exact_pair_fraction_expected": 1.0 - p_none,
        "lost_kernel_weight": lost_kernel,
        "nv_p1_gap_MHz": gap,
        "p1_esr_lines_MHz": p1_lines,
        "assumptions": [
            "static (frozen) P1 bath: no flip-flop dynamics or spectral diffusion (stage 2: CCE)",
            "point-dipole NV-P1 coupling; NV spin density at the vacancy site",
            "every near site (<= exact_pair_radius_nm) enumerated with the probability that it holds the "
            "nearest P1; that P1 diagonalized exactly with the NV, all other P1 first order",
            "rest of the bath first order through exact characteristic functions: lattice sum up to "
            f"{r_lat:.2f} nm, continuum (Poisson) beyond; near sites beyond the nearest in shell bins; c << 1",
            "P1 Jahn-Teller orientations equally likely; P1 states thermal at temperature_K",
            "single NV orientation (NV frame); no sample-shape (demagnetizing) mean field",
            f"NV-P1 sites closer than {min_distance_nm} nm excluded (other defect complexes)",
        ],
        "parameter_provenance": {k: v[1].to_dict() for k, v in P1_CENTER_PARAMETERS.items()},
        "method": "enumerate",
    }


def simulate_nv_p1_static_spectrum(
    concentration_ppm: float,
    b_ext_T: Sequence[float],
    *,
    freqs_MHz: Sequence[float] | None = None,
    coil_direction: Sequence[float] = (1.0, 0.0, 0.0),
    temperature_K: float = 300.0,
    n_configurations: int = 2000,
    intrinsic_fwhm_MHz: float = 0.2,
    exact_pair_radius_nm: float = 1.5,
    min_distance_nm: float = 0.5,
    radius_factor: float = 10.0,
    min_radius_nm: float = 5.0,
    crossing_window_MHz: float | None = None,
    host_nitrogen: str | None = "14N",
    seed: int = 2026,
    keep_shift_samples: bool = True,
    method: str = "enumerate",
    n_shell_bins: int = 12,
    charge_environment: ChargeEnvironment | None = None,
    far_field: str | None = None,
    stress_GPa: np.ndarray | None = None,
    nv_orientation: int = 0,
    stress_parameters: str | Mapping[str, float] = "experiment",
    lattice_deformation: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Configuration-averaged static ODMR spectrum of one NV^- (NV frame: z || NV axis) in a random P1 bath.

    `b_ext_T` and `coil_direction` are given in the NV frame (x' || [-1,-1,2], z' || [111]).

    `stress_GPa` (crystal frame, tensile positive; `nv_stress.hydrostatic_stress_GPa(P)` for pressure P)
    adds the NV ground-state spin-stress coupling of orientation `nv_orientation` (0-3: [111], [1-1-1],
    [-11-1], [-1-11]; `b_ext_T` stays in that NV's frame) with `stress_parameters` (a set name or a
    mapping, e.g. couplings fitted to DFT with `fit_nv_stress_parameters`), and deforms the bath lattice
    by `F = I + epsilon` (linear elasticity of diamond). `lattice_deformation` (crystal frame) overrides
    `F`, e.g. from a measured equation of state at tens of GPa. Radii (`exact_pair_radius_nm`,
    `min_distance_nm`, bath radius) refer to the undeformed lattice.

    `method="enumerate"` (default, deterministic): every lattice site within `exact_pair_radius_nm` is
    weighted by the probability that it holds the nearest P1 (`c (1 - c)^{#closer sites}`); that P1 is
    diagonalized exactly with the NV. The rest of the bath enters through the exact characteristic
    function of its first-order shift: lattice sum out to ~3 nm, Poisson continuum beyond (closed form
    in Si/Ci). No sampling: `n_configurations` and `seed` are not used. Valid for `c << 1`.

    `method="monte_carlo"`: whole configurations are sampled (nearest P1 exact, others first order),
    `n_configurations` of them; returns `shift_samples_MHz` (the enumerate method returns `shift_kernels`).

    Returns the averaged line strength on `freqs_MHz` (density per MHz; Lorentzian intrinsic width
    `intrinsic_fwhm_MHz`), the bare transitions, first-order shift samples of the whole bath per bare
    transition, the Kittel-Abrahams reference width, and bookkeeping.

    `charge_environment` (Monte Carlo only): ionized donors (N_s^+) and charged acceptors are placed by
    `ChargeEnvironment.model` (see `charge_environment.py`); `concentration_ppm` stays the neutral P1
    density, the electric field at the NV enters through its ground-state Stark coupling, and the
    far bath is treated as a per-configuration static mean field (`far_field="mean_field"`). Use
    `solve_charge_neutrality` + `charge_environment_from_neutrality` to get both from the total
    nitrogen and NV concentrations.
    """
    m = str(method).strip().lower()
    if m == "enumerate" and (charge_environment is not None or (far_field or "first_order") != "first_order"):
        raise ValueError(
            "charge_environment and far_field='mean_field' need method='monte_carlo' (the enumerated kernel "
            "assumes independent, uniformly occupied sites and first-order far-field shifts)."
        )
    kw = dict(
        freqs_MHz=freqs_MHz, coil_direction=coil_direction, temperature_K=temperature_K,
        n_configurations=n_configurations, intrinsic_fwhm_MHz=intrinsic_fwhm_MHz,
        exact_pair_radius_nm=exact_pair_radius_nm, min_distance_nm=min_distance_nm,
        radius_factor=radius_factor, min_radius_nm=min_radius_nm, crossing_window_MHz=crossing_window_MHz,
        host_nitrogen=host_nitrogen, seed=seed, keep_shift_samples=keep_shift_samples,
        stress_GPa=stress_GPa, nv_orientation=nv_orientation, stress_parameters=stress_parameters,
        lattice_deformation=lattice_deformation,
    )
    if m == "monte_carlo":
        return _simulate_monte_carlo(
            concentration_ppm, b_ext_T, charge_environment=charge_environment, far_field=far_field, **kw
        )
    if m == "enumerate":
        return _simulate_enumerate(concentration_ppm, b_ext_T, n_shell_bins=n_shell_bins, **kw)
    raise ValueError(f"Unknown method {method!r}; expected 'enumerate' or 'monte_carlo'.")


def broaden_spectrum_with_shift_samples(
    freqs_MHz: Sequence[float],
    values: Sequence[float],
    shift_samples_MHz: Sequence[float],
) -> np.ndarray:
    """
    Convolves a spectrum on a uniform grid with the empirical distribution of static shifts
    (e.g. `shift_samples_MHz[:, t]` of one `|Delta m_S| = 1` transition). Shifts are binned to the
    grid spacing; weight shifted beyond the grid is dropped (so the area is kept only if the grid
    covers the tails).
    """
    f = np.asarray(freqs_MHz, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    df = np.diff(f)
    if f.size < 2 or not np.allclose(df, df[0], rtol=1e-6, atol=1e-12):
        raise ValueError("freqs_MHz must be uniformly spaced.")
    s = np.asarray(shift_samples_MHz, dtype=np.float64).ravel()
    k = np.rint(s / df[0]).astype(np.int64)
    k = k[np.abs(k) < f.size]
    ks, counts = np.unique(k, return_counts=True)
    out = np.zeros_like(y)
    for kk, cc in zip(ks, counts):
        if kk >= 0:
            out[kk:] += cc * y[: f.size - kk]
        else:
            out[: f.size + kk] += cc * y[-kk:]
    return out / max(1, s.size)
