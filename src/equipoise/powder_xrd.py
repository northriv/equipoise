# Copyright (c) 2026 Kentaro KITAGA
# SPDX-License-Identifier: MIT
"""
Laboratory & synchrotron Powder X-Ray Diffraction (PXRD) simulator from `CrystalStructure`,
supercell-invariant quantitative multi-phase weight-fraction (`wt%`) unmixing, linear-metric
lattice-parameter refinement, and singularity-free `O(log N)` Hendricks-Teller 1D Markov
layer-stacking fault diffraction (`LayerStackingMarkovModel`) in pure Python + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .abinitio import CrystalStructure, _strip_element_symbol
from .melt_growth import LayerStackingMarkovModel, evaluate_stacking_intergrowth_markov
from .units import NA_PER_MOL
from .vapor_growth import _STANDARD_ATOMIC_MASS_AMU

# Standard X-ray tube wavelengths [Angstrom]
WAVELENGTH_CU_KA1_A: float = 1.540598
WAVELENGTH_CU_KA2_A: float = 1.544426
WAVELENGTH_MO_KA1_A: float = 0.709319
WAVELENGTH_CO_KA1_A: float = 1.789010

# Atomic numbers for fallback Thomas-Fermi form factors
_ATOMIC_NUMBER: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20,
    "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40,
    "Nb": 41, "Mo": 42, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50, "Sb": 51,
    "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Sm": 62,
    "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72,
    "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83,
}

# International Tables for Crystallography Vol. C (Table 6.1.1.4) Cromer-Mann coefficients:
#   element -> (a1, b1, a2, b2, a3, b3, a4, b4, c)
_CROMER_MANN_TABLE: Dict[str, Tuple[float, ...]] = {
    "H": (0.489918, 20.6593, 0.262003, 7.74039, 0.196767, 49.5519, 0.049879, 2.20159, 0.001305),
    "Li": (1.1282, 3.9546, 0.7508, 1.0524, 0.6175, 85.3905, 0.4653, 168.261, 0.0377),
    "B": (2.0545, 23.2185, 1.3326, 1.0210, 1.0979, 60.3498, 0.7068, 0.1403, -0.1932),
    "C": (2.3100, 20.8439, 1.0200, 10.2075, 1.5886, 0.5687, 0.8650, 51.6512, 0.2156),
    "N": (12.2126, 0.0057, 3.1322, 9.8933, 2.0125, 28.9975, 1.1663, 0.5826, -11.529),
    "O": (3.0485, 13.2771, 2.2868, 5.7011, 1.5463, 0.3239, 0.8670, 32.9089, 0.2508),
    "F": (3.5392, 10.2825, 2.6412, 4.2944, 1.5170, 0.2615, 1.0243, 26.1476, 0.2776),
    "Na": (4.7626, 3.2850, 3.1736, 8.8422, 1.2674, 0.3136, 1.1128, 129.424, 0.6760),
    "Mg": (5.4204, 2.8275, 2.1735, 79.2611, 1.2269, 0.3808, 2.3073, 7.1937, 0.8584),
    "Al": (6.4202, 3.0387, 1.9002, 0.7426, 1.5936, 31.5472, 1.9646, 85.0886, 1.1151),
    "Si": (6.2915, 2.4386, 3.0353, 32.3337, 1.9891, 0.6785, 1.5410, 81.6937, 1.1407),
    "S": (6.9053, 1.4679, 5.2034, 22.2151, 1.4379, 0.2536, 1.5863, 56.1720, 0.8669),
    "Cl": (11.4604, 0.0104, 7.1964, 1.1662, 6.2556, 18.5194, 1.6455, 47.7784, -9.5574),
    "K": (8.2186, 12.7949, 7.4398, 0.7748, 1.0519, 213.187, 0.8659, 41.6841, 1.4228),
    "Ca": (8.6266, 10.4421, 7.3873, 0.6599, 1.5899, 85.7484, 1.0211, 178.437, 1.3751),
    "Ti": (9.7595, 7.8508, 7.3558, 0.5000, 1.6991, 35.6338, 1.9021, 116.105, 1.2807),
    "Cr": (10.6406, 6.1038, 7.3537, 0.3920, 3.3240, 20.2626, 1.4922, 98.7399, 1.1832),
    "Mn": (11.2819, 5.3409, 7.3573, 0.3432, 3.0193, 17.8674, 2.2441, 83.7543, 1.0896),
    "Fe": (11.7695, 4.7611, 7.3573, 0.3072, 3.5222, 15.3535, 2.3045, 76.8805, 1.0369),
    "Co": (12.2841, 4.2791, 7.3409, 0.2784, 4.0034, 13.5359, 2.3488, 71.1692, 1.0118),
    "Ni": (12.8376, 3.8785, 7.2920, 0.2565, 4.4438, 12.1763, 2.3800, 66.3421, 1.0341),
    "Cu": (13.3380, 3.5828, 7.1676, 0.2470, 5.6158, 11.3966, 1.6735, 64.8126, 1.1910),
    "Zn": (14.0743, 3.2655, 7.0318, 0.2333, 5.1652, 10.3163, 2.4100, 58.7097, 1.3041),
    "Ga": (15.2354, 3.0669, 6.7006, 0.2412, 4.3591, 10.7805, 2.9623, 61.4135, 1.7189),
    "Ge": (16.0816, 2.8509, 6.3747, 0.2516, 3.7068, 11.4468, 3.6830, 54.7625, 2.1313),
    "As": (16.6723, 2.6345, 6.0701, 0.2647, 3.4313, 12.9479, 4.2779, 47.7972, 2.5310),
    "Sr": (17.5663, 1.5564, 9.8184, 14.0988, 5.4220, 0.1664, 2.6694, 132.376, 2.5064),
    "Y": (17.7760, 1.4029, 10.2946, 12.8006, 5.7263, 0.1256, 3.2659, 104.354, 1.9121),
    "Zr": (17.8765, 1.2762, 10.9480, 11.9160, 5.4173, 0.1176, 3.6572, 87.6627, 2.0693),
    "Ru": (19.2674, 0.8085, 12.9182, 8.4347, 4.8634, 24.7997, 1.5676, 94.2928, 5.3787),
    "I": (20.1472, 4.3470, 18.9949, 0.3814, 7.5138, 27.7660, 2.2735, 66.8776, 4.0712),
    "Ba": (20.3361, 3.2160, 19.2970, 0.2756, 10.8880, 20.2073, 2.6959, 167.202, 2.7731),
    "La": (20.5780, 2.9482, 19.5990, 0.2445, 11.3727, 18.7726, 3.2872, 133.124, 2.1468),
    "Pr": (22.0440, 2.7739, 19.6697, 0.2221, 12.3856, 16.7669, 2.8243, 143.644, 2.0583),
    "Nd": (22.6851, 2.6627, 19.6847, 0.2116, 12.7740, 15.8850, 2.8513, 137.903, 1.9849),
    "Yb": (28.1209, 1.1964, 19.8397, 10.2289, 11.9222, 0.1292, 3.2416, 99.9293, 6.8698),
    "Pt": (27.0059, 1.5129, 17.7639, 8.8117, 15.7131, 0.4246, 5.7837, 38.6103, 11.6883),
    "Au": (16.8819, 0.4611, 18.5913, 8.6216, 25.5582, 1.4826, 5.8600, 36.3956, 12.0658),
}


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _check_positive_finite(val: float, name: str) -> float:
    f = _check_finite(val, name)
    if f <= 0.0:
        raise ValueError(f"{name} must be strictly positive finite, got {val!r}.")
    return f


def atomic_scattering_factor_f0(
    element: str,
    sin_theta_over_lambda: float | np.ndarray,
) -> float | np.ndarray:
    """
    Evaluate neutral-atom X-ray form factor `f_0(s)` (`s = sin(theta) / lambda` [A^-1]) using
    International Tables Vol. C Cromer-Mann coefficients (or Thomas-Fermi rational fallback).
    """
    el = _strip_element_symbol(element)
    s_arr = np.asarray(sin_theta_over_lambda, dtype=np.float64)
    s2 = s_arr * s_arr
    if el in _CROMER_MANN_TABLE:
        a1, b1, a2, b2, a3, b3, a4, b4, c = _CROMER_MANN_TABLE[el]
        val = (
            c
            + a1 * np.exp(-b1 * s2)
            + a2 * np.exp(-b2 * s2)
            + a3 * np.exp(-b3 * s2)
            + a4 * np.exp(-b4 * s2)
        )
    elif el in _ATOMIC_NUMBER:
        z = float(_ATOMIC_NUMBER[el])
        s_z = 0.25 * (z ** (1.0 / 3.0))
        val = z / ((1.0 + s2 / (s_z * s_z)) ** 2)
    else:
        raise ValueError(f"Unknown element symbol {element!r} for X-ray atomic scattering factor.")
    return float(val) if np.ndim(sin_theta_over_lambda) == 0 else val


@dataclass(frozen=True)
class XRDReflection:
    """One grouped powder Bragg reflection."""

    hkl: Tuple[int, int, int]
    multiplicity: int
    d_spacing_angstrom: float
    two_theta_deg: float
    structure_factor_sq_sum: float
    absolute_intensity_per_vol2: float
    relative_intensity_100: float


@dataclass(frozen=True)
class PowderXRDPattern:
    """Complete simulated powder X-ray diffraction pattern with supercell-invariant absolute scale."""

    formula: str
    wavelength_angstrom: float
    cell_volume_angstrom3: float
    theoretical_density_g_per_cm3: float
    reflections: Tuple[XRDReflection, ...]
    two_theta_grid_deg: np.ndarray
    absolute_profile_intensity: np.ndarray
    normalized_profile_intensity: np.ndarray


def simulate_powder_xrd(
    structure: CrystalStructure,
    *,
    two_theta_min_deg: float = 5.0,
    two_theta_max_deg: float = 90.0,
    step_deg: float = 0.02,
    wavelength_angstrom: float = WAVELENGTH_CU_KA1_A,
    include_ka2_doublet: bool = False,
    ka2_wavelength_angstrom: float = WAVELENGTH_CU_KA2_A,
    ka2_ratio: float = 0.5,
    u_caglioti: float = 0.01,
    v_caglioti: float = -0.005,
    w_caglioti: float = 0.015,
    pseudo_voigt_eta: float = 0.5,
    b_iso_angstrom2: float = 0.5,
    crystallite_size_nm: Optional[float] = None,
) -> PowderXRDPattern:
    """
    Simulate an exact supercell-invariant Bragg-Brentano powder X-ray diffraction pattern from
    `CrystalStructure`, with Cromer-Mann form factors, Debye-Waller `B_iso`, unpolarized Lorentz-
    polarization `LP(theta)`, Caglioti + Scherrer Pseudo-Voigt peak profiles, and optional Ka1/Ka2.
    """
    tt_min = _check_positive_finite(two_theta_min_deg, "two_theta_min_deg")
    tt_max = _check_positive_finite(two_theta_max_deg, "two_theta_max_deg")
    if tt_max <= tt_min or tt_max >= 179.9:
        raise ValueError(f"Invalid two_theta range [{tt_min}, {tt_max}] deg.")
    step = _check_positive_finite(step_deg, "step_deg")
    lam = _check_positive_finite(wavelength_angstrom, "wavelength_angstrom")
    eta = _check_finite(pseudo_voigt_eta, "pseudo_voigt_eta")
    if not (0.0 <= eta <= 1.0):
        raise ValueError("pseudo_voigt_eta must lie in [0, 1].")
    b_iso = _check_finite(b_iso_angstrom2, "b_iso_angstrom2")
    if b_iso < 0.0:
        raise ValueError("b_iso_angstrom2 must be non-negative.")

    c_mat = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
    v_cell = abs(float(np.linalg.det(c_mat)))
    if v_cell <= 1.0e-9:
        raise ValueError("CrystalStructure has zero or singular cell volume.")

    # Reciprocal lattice row matrix B = 2 pi (C^{-1})^T => G_hkl = h @ B
    b_mat = 2.0 * math.pi * np.linalg.inv(c_mat).T
    lam_min = min(lam, ka2_wavelength_angstrom) if include_ka2_doublet else lam
    g_max = (4.0 * math.pi / lam_min) * math.sin(math.radians(0.5 * tt_max))
    g_min = (4.0 * math.pi / (max(lam, ka2_wavelength_angstrom) if include_ka2_doublet else lam)) * math.sin(
        math.radians(0.5 * tt_min)
    )

    # Exact bounding box for integer hkl inside sphere ||h B|| <= g_max: |h_k| <= g_max * ||(B^{-1})_col_k||
    b_inv = np.linalg.inv(b_mat)
    h_bounds = [int(math.ceil(g_max * float(np.linalg.norm(b_inv[:, k])))) + 1 for k in range(3)]
    h_grid = np.arange(-h_bounds[0], h_bounds[0] + 1, dtype=np.int64)
    k_grid = np.arange(-h_bounds[1], h_bounds[1] + 1, dtype=np.int64)
    l_grid = np.arange(-h_bounds[2], h_bounds[2] + 1, dtype=np.int64)
    hh, kk, ll = np.meshgrid(h_grid, k_grid, l_grid, indexing="ij")
    hkl_all = np.column_stack([hh.ravel(), kk.ravel(), ll.ravel()])
    g_vecs = hkl_all.astype(np.float64) @ b_mat
    g_norms = np.linalg.norm(g_vecs, axis=1)
    mask = (g_norms >= max(1.0e-8, g_min * 0.999)) & (g_norms <= g_max * 1.001)
    hkl_sel = hkl_all[mask]
    g_sel = g_norms[mask]

    frac_coords = np.array([s.frac_coords for s in structure.sites], dtype=np.float64)
    elements = [_strip_element_symbol(s.element) for s in structure.sites]
    unique_els = sorted(set(elements))
    mass_cell_amu = sum(_STANDARD_ATOMIC_MASS_AMU.get(el, 28.0) for el in elements)
    density_g_cm3 = float(mass_cell_amu / (NA_PER_MOL * v_cell * 1.0e-24))

    s_sel = g_sel / (4.0 * math.pi)  # sin(theta)/lambda [A^-1]
    d_sel = (2.0 * math.pi) / g_sel
    dw_sel = np.exp(-b_iso * (s_sel * s_sel))

    f0_by_el = {el: np.asarray(atomic_scattering_factor_f0(el, s_sel), dtype=np.float64) for el in unique_els}
    f_hkl = np.zeros(hkl_sel.shape[0], dtype=np.complex128)
    for j, el in enumerate(elements):
        phase = 2.0 * math.pi * (hkl_sel @ frac_coords[j])
        f_hkl += (f0_by_el[el] * dw_sel) * np.exp(1.0j * phase)
    f2_sel = np.real(f_hkl * np.conj(f_hkl))

    # Group reflections by identical d-spacing (within 1e-5 A)
    order = np.argsort(-d_sel)
    groups: List[Tuple[Tuple[int, int, int], int, float, float]] = []
    for idx in order:
        f2 = float(f2_sel[idx])
        if f2 <= 1.0e-10:
            continue
        d_i = float(d_sel[idx])
        hkl_i = (int(hkl_sel[idx, 0]), int(hkl_sel[idx, 1]), int(hkl_sel[idx, 2]))
        if groups and abs(groups[-1][2] - d_i) <= 1.0e-5 * max(1.0, d_i):
            rep_hkl, mult, d_rep, f2_sum = groups[-1]
            # Prefer canonical positive hkl label
            if (hkl_i[0] >= 0 and hkl_i[1] >= 0 and hkl_i[2] >= 0) and not (
                rep_hkl[0] >= 0 and rep_hkl[1] >= 0 and rep_hkl[2] >= 0
            ):
                rep_hkl = hkl_i
            groups[-1] = (rep_hkl, mult + 1, d_rep, f2_sum + f2)
        else:
            groups.append((hkl_i, 1, d_i, f2))

    # Build Bragg peak table for primary wavelength lam and render Pseudo-Voigt profile
    n_grid = int(round((tt_max - tt_min) / step)) + 1
    tt_grid = np.linspace(tt_min, tt_max, n_grid, dtype=np.float64)
    profile_abs = np.zeros(n_grid, dtype=np.float64)

    def _add_peak(tt0_deg: float, area: float) -> None:
        if tt0_deg < tt_min - 2.0 or tt0_deg > tt_max + 2.0 or area <= 0.0:
            return
        th = math.radians(0.5 * tt0_deg)
        tan_th = math.tan(th)
        fwhm2 = max(1.0e-6, u_caglioti * tan_th * tan_th + v_caglioti * tan_th + w_caglioti)
        fwhm = math.sqrt(fwhm2)
        if crystallite_size_nm is not None:
            l_a = _check_positive_finite(crystallite_size_nm, "crystallite_size_nm") * 10.0
            beta_sch = math.degrees(0.9 * lam / (l_a * max(1.0e-6, math.cos(th))))
            fwhm = math.sqrt(fwhm * fwhm + beta_sch * beta_sch)
        # Window +- 15 FWHM for fast accurate rendering
        win = 15.0 * fwhm
        i0 = max(0, int(math.floor((tt0_deg - win - tt_min) / step)))
        i1 = min(n_grid, int(math.ceil((tt0_deg + win - tt_min) / step)) + 1)
        if i1 <= i0:
            return
        dx = tt_grid[i0:i1] - tt0_deg
        sig = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        gam = 0.5 * fwhm
        gauss = (1.0 / (sig * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * (dx / sig) ** 2)
        lorentz = (gam / math.pi) / (dx * dx + gam * gam)
        profile_abs[i0:i1] += area * (eta * lorentz + (1.0 - eta) * gauss)

    refl_raw: List[Tuple[Tuple[int, int, int], int, float, float, float, float]] = []
    v2 = v_cell * v_cell
    for hkl_g, mult_g, d_g, f2_sum in groups:
        sin_th = lam / (2.0 * d_g)
        if 0.0 < sin_th < 1.0:
            th = math.asin(sin_th)
            tt_deg = math.degrees(2.0 * th)
            if tt_min <= tt_deg <= tt_max:
                lp = (1.0 + math.cos(2.0 * th) ** 2) / (sin_th * sin_th * math.cos(th))
                i_abs = (f2_sum / v2) * lp
                refl_raw.append((hkl_g, mult_g, d_g, tt_deg, f2_sum, i_abs))
                w_ka1 = 1.0 / (1.0 + ka2_ratio) if include_ka2_doublet else 1.0
                _add_peak(tt_deg, i_abs * w_ka1)
        if include_ka2_doublet:
            sin_th2 = ka2_wavelength_angstrom / (2.0 * d_g)
            if 0.0 < sin_th2 < 1.0:
                th2 = math.asin(sin_th2)
                tt2_deg = math.degrees(2.0 * th2)
                if tt_min <= tt2_deg <= tt_max:
                    lp2 = (1.0 + math.cos(2.0 * th2) ** 2) / (sin_th2 * sin_th2 * math.cos(th2))
                    i_abs2 = (f2_sum / v2) * lp2
                    _add_peak(tt2_deg, i_abs2 * (ka2_ratio / (1.0 + ka2_ratio)))

    max_i = max((r[5] for r in refl_raw), default=1.0)
    reflections = tuple(
        XRDReflection(
            hkl=r[0],
            multiplicity=r[1],
            d_spacing_angstrom=r[2],
            two_theta_deg=r[3],
            structure_factor_sq_sum=r[4],
            absolute_intensity_per_vol2=r[5],
            relative_intensity_100=100.0 * r[5] / max(1.0e-300, max_i),
        )
        for r in refl_raw
    )
    prof_max = float(np.max(profile_abs)) if profile_abs.size else 1.0
    profile_norm = (100.0 * profile_abs / prof_max) if prof_max > 0.0 else profile_abs.copy()

    return PowderXRDPattern(
        formula=str(structure.formula),
        wavelength_angstrom=lam,
        cell_volume_angstrom3=v_cell,
        theoretical_density_g_per_cm3=density_g_cm3,
        reflections=reflections,
        two_theta_grid_deg=tt_grid,
        absolute_profile_intensity=profile_abs,
        normalized_profile_intensity=profile_norm,
    )


def _solve_nnls(a_mat: np.ndarray, b_vec: np.ndarray, *, max_iter: int = 200) -> np.ndarray:
    """Lawson-Hanson active-set non-negative least squares `min_{x >= 0} ||A x - b||_2` in pure NumPy."""
    _m, n = a_mat.shape
    x = np.zeros(n, dtype=np.float64)
    passive = np.zeros(n, dtype=bool)
    ata = a_mat.T @ a_mat
    atb = a_mat.T @ b_vec

    for _ in range(max_iter):
        w = atb - ata @ x
        w[passive] = -math.inf
        idx = int(np.argmax(w))
        if w[idx] <= 1.0e-12 * max(1.0, float(np.max(np.abs(atb)))):
            break
        passive[idx] = True
        while True:
            p_idx = np.where(passive)[0]
            s_p, _, _, _ = np.linalg.lstsq(a_mat[:, p_idx], b_vec, rcond=1.0e-12)
            s = np.zeros(n, dtype=np.float64)
            s[p_idx] = s_p
            if np.all(s[p_idx] > 0.0):
                x = s
                break
            neg = p_idx[s_p <= 0.0]
            alpha = float(np.min(x[neg] / np.maximum(1.0e-300, x[neg] - s[neg])))
            x = x + alpha * (s - x)
            passive[x <= 1.0e-14] = False
            x[~passive] = 0.0
    return np.maximum(0.0, x)


@dataclass(frozen=True)
class PhaseUnmixingResult:
    """Quantitative multi-phase PXRD weight-fraction (`wt%`) and volume-fraction unmixing result."""

    phase_names: Tuple[str, ...]
    volume_fractions: Dict[str, float]
    weight_fractions: Dict[str, float]
    scale_factors: Dict[str, float]
    r_wp: float
    fitted_intensity: np.ndarray


def unmix_multiphase_xrd_weights(
    two_theta_deg: Sequence[float] | np.ndarray,
    observed_intensity: Sequence[float] | np.ndarray,
    reference_patterns: Sequence[PowderXRDPattern],
    *,
    phase_names: Optional[Sequence[str]] = None,
    fit_linear_background: bool = True,
) -> PhaseUnmixingResult:
    """
    Quantitatively unmix an observed multi-phase PXRD profile into phase volume fractions and
    weight fractions (`wt%`) using supercell-invariant absolute unit-volume reference profiles
    and theoretical densities (`w_a = s_a * rho_a / sum_b s_b * rho_b`).
    """
    if not reference_patterns:
        raise ValueError("reference_patterns must be non-empty.")
    tt = np.asarray(two_theta_deg, dtype=np.float64).reshape(-1)
    y_obs = np.asarray(observed_intensity, dtype=np.float64).reshape(-1)
    if tt.size != y_obs.size or tt.size < 4:
        raise ValueError("two_theta_deg and observed_intensity must match with length >= 4.")

    n_ph = len(reference_patterns)
    names = tuple(phase_names) if phase_names is not None else tuple(
        p.formula if p.formula else f"phase_{i}" for i, p in enumerate(reference_patterns)
    )
    if len(names) != n_ph or len(set(names)) != n_ph:
        raise ValueError("phase_names must have unique names matching reference_patterns length.")

    cols: List[np.ndarray] = []
    for pat in reference_patterns:
        interp_i = np.interp(tt, pat.two_theta_grid_deg, pat.absolute_profile_intensity, left=0.0, right=0.0)
        cols.append(interp_i)

    a_ph = np.column_stack(cols)
    if fit_linear_background:
        # Project out unconstrained linear background [1, t_norm] then solve NNLS on phase scales
        t_norm = (tt - float(np.mean(tt))) / max(1.0, float(np.max(tt) - np.min(tt)))
        bg_mat = np.column_stack([np.ones_like(tt), t_norm])
        q_bg, _ = np.linalg.qr(bg_mat)
        a_proj = a_ph - q_bg @ (q_bg.T @ a_ph)
        y_proj = y_obs - q_bg @ (q_bg.T @ y_obs)
        scales = _solve_nnls(a_proj, y_proj)
        bg_coeff, _, _, _ = np.linalg.lstsq(bg_mat, y_obs - a_ph @ scales, rcond=1.0e-12)
        y_fit = a_ph @ scales + bg_mat @ bg_coeff
    else:
        scales = _solve_nnls(a_ph, y_obs)
        y_fit = a_ph @ scales

    s_sum = max(1.0e-300, float(np.sum(scales)))
    vol_fracs = {names[i]: float(scales[i] / s_sum) for i in range(n_ph)}
    rhos = np.array([p.theoretical_density_g_per_cm3 for p in reference_patterns], dtype=np.float64)
    w_raw = scales * rhos
    w_sum = max(1.0e-300, float(np.sum(w_raw)))
    wt_fracs = {names[i]: float(w_raw[i] / w_sum) for i in range(n_ph)}
    r_wp = float(np.linalg.norm(y_obs - y_fit) / max(1.0e-300, float(np.linalg.norm(y_obs))))

    return PhaseUnmixingResult(
        phase_names=names,
        volume_fractions=vol_fracs,
        weight_fractions=wt_fracs,
        scale_factors={names[i]: float(scales[i]) for i in range(n_ph)},
        r_wp=r_wp,
        fitted_intensity=y_fit,
    )


@dataclass(frozen=True)
class LatticeRefinementResult:
    """Linear reciprocal-metric least-squares unit-cell refinement from indexed PXRD peaks."""

    crystal_system: str
    a_angstrom: float
    b_angstrom: float
    c_angstrom: float
    sigma_a_angstrom: float
    sigma_b_angstrom: float
    sigma_c_angstrom: float
    volume_angstrom3: float
    max_two_theta_residual_deg: float


def refine_lattice_parameters_from_peaks(
    indexed_peaks: Sequence[Tuple[int, int, int, float]],
    *,
    crystal_system: str,
    wavelength_angstrom: float = WAVELENGTH_CU_KA1_A,
) -> LatticeRefinementResult:
    """
    Refine unit-cell parameters `(a, b, c)` from indexed Bragg peaks `(h, k, l, two_theta_deg)`
    via exact linear least squares on `Q_hkl = 1 / d_hkl^2 = (2 sin(theta) / lambda)^2`.
    """
    lam = _check_positive_finite(wavelength_angstrom, "wavelength_angstrom")
    cs = str(crystal_system).strip().lower()
    if cs not in ("cubic", "tetragonal", "hexagonal", "orthorhombic"):
        raise ValueError(f"Unsupported crystal_system {crystal_system!r}.")
    if not indexed_peaks:
        raise ValueError("indexed_peaks must be non-empty.")

    q_obs = np.array(
        [(2.0 * math.sin(math.radians(0.5 * _check_positive_finite(tt, "two_theta_deg"))) / lam) ** 2 for _, _, _, tt in indexed_peaks],
        dtype=np.float64,
    )
    rows = []
    for h, k, l, _ in indexed_peaks:
        hf, kf, lf = float(h), float(k), float(l)
        if cs == "cubic":
            rows.append([hf * hf + kf * kf + lf * lf])
        elif cs == "tetragonal":
            rows.append([hf * hf + kf * kf, lf * lf])
        elif cs == "hexagonal":
            rows.append([(4.0 / 3.0) * (hf * hf + hf * kf + kf * kf), lf * lf])
        else:
            rows.append([hf * hf, kf * kf, lf * lf])

    x_mat = np.asarray(rows, dtype=np.float64)
    n_p = x_mat.shape[1]
    if x_mat.shape[0] < n_p:
        raise ValueError(f"Need at least {n_p} peaks to refine {cs} cell, got {x_mat.shape[0]}.")

    p_hat, _, rank, _ = np.linalg.lstsq(x_mat, q_obs, rcond=1.0e-12)
    if rank < n_p or np.any(p_hat <= 0.0):
        raise ValueError("Indexed peaks are rank-deficient or yield non-positive reciprocal metric.")

    q_fit = x_mat @ p_hat
    resid = q_obs - q_fit
    dof = max(1, x_mat.shape[0] - n_p)
    s2 = float(np.dot(resid, resid)) / float(dof)
    cov = s2 * np.linalg.inv(x_mat.T @ x_mat)
    sig_p = np.sqrt(np.maximum(0.0, np.diag(cov)))

    # Propagate sigma(a) = 0.5 * A^(-3/2) * sigma(A)
    def _param_and_sig(idx: int) -> Tuple[float, float]:
        val = 1.0 / math.sqrt(float(p_hat[idx]))
        sig = 0.5 * (float(p_hat[idx]) ** (-1.5)) * float(sig_p[idx])
        return float(val), float(sig)

    if cs == "cubic":
        a, sa = _param_and_sig(0)
        b, sb, c, sc = a, sa, a, sa
        vol = a ** 3
    elif cs == "tetragonal":
        a, sa = _param_and_sig(0)
        c, sc = _param_and_sig(1)
        b, sb = a, sa
        vol = a * a * c
    elif cs == "hexagonal":
        a, sa = _param_and_sig(0)
        c, sc = _param_and_sig(1)
        b, sb = a, sa
        vol = 0.5 * math.sqrt(3.0) * a * a * c
    else:
        a, sa = _param_and_sig(0)
        b, sb = _param_and_sig(1)
        c, sc = _param_and_sig(2)
        vol = a * b * c

    tt_res_max = 0.0
    for i, (_, _, _, tt_o) in enumerate(indexed_peaks):
        s_f = min(1.0, 0.5 * lam * math.sqrt(float(q_fit[i])))
        tt_f = math.degrees(2.0 * math.asin(s_f))
        tt_res_max = max(tt_res_max, abs(tt_o - tt_f))

    return LatticeRefinementResult(
        crystal_system=cs,
        a_angstrom=a,
        b_angstrom=b,
        c_angstrom=c,
        sigma_a_angstrom=sa,
        sigma_b_angstrom=sb,
        sigma_c_angstrom=sc,
        volume_angstrom3=float(vol),
        max_two_theta_residual_deg=float(tt_res_max),
    )


@dataclass(frozen=True)
class HendricksTellerDiffractionResult:
    """Exact 1D Markov stacking-fault (00l) diffraction intensity via binary doubling."""

    qz_inv_angstrom: np.ndarray
    intensity_per_layer: np.ndarray
    n_layers: int
    alternating_order_fidelity: float
    mean_coherent_domain_angstrom: float


def _binary_doubling_q_sums(q_mat: np.ndarray, n_layers: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact `(A_N, B_N) = (sum_{k=0}^{N-1} Q^k, sum_{k=0}^{N-1} k * Q^k)` in `O(log N)`
    matrix multiplications with zero `(I - Q)^{-1}` singularity even right on Bragg peaks.
    """
    m = q_mat.shape[0]
    eye = np.eye(m, dtype=np.complex128)
    a_cur = np.zeros((m, m), dtype=np.complex128)
    b_cur = np.zeros((m, m), dtype=np.complex128)
    p_cur = eye.copy()
    m_cur = 0

    for bit in bin(n_layers)[2:]:
        # Double: m_cur -> 2 * m_cur
        if m_cur > 0:
            a_new = a_cur + a_cur @ p_cur
            b_new = b_cur + (b_cur + m_cur * a_cur) @ p_cur
            p_new = p_cur @ p_cur
            a_cur, b_cur, p_cur = a_new, b_new, p_new
            m_cur *= 2
        if bit == "1":
            # Increment: m_cur -> m_cur + 1
            a_cur = a_cur + p_cur
            b_cur = b_cur + m_cur * p_cur
            p_cur = p_cur @ q_mat
            m_cur += 1
    return a_cur, b_cur


def simulate_hendricks_teller_stacking_diffraction(
    markov_model: LayerStackingMarkovModel,
    temperature_K: float,
    qz_inv_angstrom: Sequence[float] | np.ndarray,
    *,
    block_form_factors: Optional[
        Mapping[str, Union[float, complex, Callable[[np.ndarray], np.ndarray]]]
    ] = None,
    n_layers: int = 256,
    coherent_patch_cells: float = 1.0,
) -> HendricksTellerDiffractionResult:
    """
    Compute exact disorder-averaged 1D Hendricks-Teller / Kakinoki-Komura `(00l)` stacking
    diffraction intensity `I(q_z) / N` directly from `melt_growth.LayerStackingMarkovModel`:

        I(q_z) / N = f^H Pi f + 2 Re[ f^H Pi * sum_{k=1}^{N-1} (1 - k / N) Q(q_z)^k * f ],
        Q_{ab}(q_z) = P_{ab} * exp(i * q_z * d_a).
    """
    n_l = int(n_layers)
    if n_l < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
    qz = np.asarray(qz_inv_angstrom, dtype=np.float64).reshape(-1)
    if qz.size == 0 or not np.all(np.isfinite(qz)):
        raise ValueError("qz_inv_angstrom must be non-empty finite values.")

    rep = evaluate_stacking_intergrowth_markov(
        markov_model, temperature_K, coherent_patch_cells=coherent_patch_cells
    )
    names = markov_model.block_names
    m = len(names)
    pi_vec = np.array([rep.stationary_block_fractions[b] for b in names], dtype=np.float64)
    p_mat = np.asarray(rep.transition_probabilities, dtype=np.float64)
    d_vec = np.array([float(markov_model.block_thickness_angstrom[b]) for b in names], dtype=np.float64)

    f_grid = np.ones((qz.size, m), dtype=np.complex128)
    if block_form_factors is not None:
        for j, b in enumerate(names):
            if b in block_form_factors:
                val = block_form_factors[b]
                if callable(val):
                    f_grid[:, j] = np.asarray(val(qz), dtype=np.complex128)
                else:
                    f_grid[:, j] = complex(val)

    eye = np.eye(m, dtype=np.complex128)
    pi_mat = np.diag(pi_vec.astype(np.complex128))
    inten = np.zeros(qz.size, dtype=np.float64)

    for iq, qv in enumerate(qz):
        fv = f_grid[iq]
        phases = np.exp(1.0j * float(qv) * d_vec)
        q_mat = p_mat * phases[:, None]
        a_n, b_n = _binary_doubling_q_sums(q_mat, n_l)
        s_mat = (a_n - eye) - (b_n / float(n_l))
        diag_term = float(np.real(np.vdot(fv, pi_mat @ fv)))
        cross_term = 2.0 * float(np.real(np.vdot(fv, (pi_mat @ s_mat) @ fv)))
        inten[iq] = max(0.0, diag_term + cross_term)

    return HendricksTellerDiffractionResult(
        qz_inv_angstrom=qz,
        intensity_per_layer=inten,
        n_layers=n_l,
        alternating_order_fidelity=rep.alternating_order_fidelity,
        mean_coherent_domain_angstrom=rep.mean_coherent_domain_angstrom,
    )


__all__ = [
    "HendricksTellerDiffractionResult",
    "LatticeRefinementResult",
    "PhaseUnmixingResult",
    "PowderXRDPattern",
    "WAVELENGTH_CO_KA1_A",
    "WAVELENGTH_CU_KA1_A",
    "WAVELENGTH_CU_KA2_A",
    "WAVELENGTH_MO_KA1_A",
    "XRDReflection",
    "atomic_scattering_factor_f0",
    "refine_lattice_parameters_from_peaks",
    "simulate_hendricks_teller_stacking_diffraction",
    "simulate_powder_xrd",
    "unmix_multiphase_xrd_weights",
]
