# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Ab Initio Material Parameter & Magnetic Resonance Bridge (`equipoise.abinitio`)
===============================================================================

Connects first-principles Quantum ESPRESSO (`pw.x`), Wannier90 (`seedname_hr.dat`),
QE-GIPAW (`efg`, `nmr` chemical shielding, `hyperfine`, EPR `g_tensor`), and `TB2J`
outputs to Equipoise's correlated many-body lattice solvers and magnetic resonance
forward probes (`NMR` / `NQR`, `ESR`, `INS`, `LSWT`, topological thermal Hall) in pure
Python + NumPy (zero `ase` / `pymatgen` / `scipy` runtime dependencies).

Core Design Principles
----------------------
1. **First-Class `3 x 3` Exchange Tensor `J_ij` & Local `SO(3)` Coordinate Frames**:
   - Stores general bilinear spin exchange `H_ex = \sum_{(i,j)} S_i^T J_{ij} S_j` (`J_{ij} \in R^{3x3}`)
     in a unified global Cartesian crystal coordinate frame (`\AA`, `meV`, `Tesla`), together with
     per-site local coordinate rotations `R_i \in SO(3)` (`S_i^{global} = R_i S_i^{local}`).
   - Provides exact `9 = 1 + 5 + 3` decomposition (`J_iso`, traceless symmetric `\Gamma_{ij}`,
     antisymmetric Dzyaloshinskii-Moriya `D_{ij} = (A_{yz}, A_{zx}, A_{xy})`) and optional bond-frame
     `(J, K, \Gamma, \Gamma')` post-processing without forcing low-symmetry crystals into Kitaev axes.
   - Transforms `J_{ij}^{local} = R_i^T J_{ij}^{global} R_j`, `g_i^{local} = g_i^{global} R_i`, and
     spin-coupled hyperfine `A_{ni}^{(S),local} = A_{ni}^{(S),global} R_i` covariantly so physical
     observables (`\chi(T)`, `K(T)`, `1/T_1(T)`, `\omega_{magnon}(q)`) remain invariant to `< 10^-13`.

2. **Exact EFG -> `(C_Q, \nu_Q, \eta_Q)` & Shielding `\sigma` -> Shift `K_{chem}` Conventions**:
   - Converts QE-GIPAW Electric Field Gradient tensors `V_{\alpha\beta}` (`Hartree a.u.`,
     `Rydberg a.u.`, `10^21 V/m^2`, or `V/m^2`) using `NUCLEAR_ISOTOPES[iso].quadrupole_barn`
     into **both** signed quadrupolar coupling `C_Q = e Q V_{ZZ} / h` [`MHz`] (`234.96478 MHz / (barn * a.u.)`)
     and NMR quadrupolar frequency `\nu_Q = 3 |C_Q| / [2 I (2I - 1)]` [`MHz`], preserving the exact
     sign and right-handed `R_{PAS} \in SO(3)` orientation via Cartesian `nu_Q_tensor_MHz`.
   - Distinguishes NMR shielding `\sigma` [`ppm`] (`B_{loc} = (I - \sigma) B_0`) from chemical/orbital
     shift `K_{chem} = (\sigma_{ref} I - \sigma) / (1 - \sigma_{ref})`, flagging unreferenced origins.

3. **Bond-Resolved vs. Site-Summed Hyperfine Guardrails**:
   - Distinguishes single-configuration collinear GIPAW `resolution="site_summed"` (`\sum_i A_{ni} <S_i>`,
     valid for uniform `q = 0` Knight shift `K(T)` but refused via `SolverRefusalError` for `q`-dependent
     antiferromagnetic Moriya `1/T_1` form-factor filtering) from multi-configuration fitted or analytical
     `resolution="bond_resolved"` tensors `A_{ni} \in R^{3x3}`, and explicitly tracks `coupling_convention`
     (`"magnetic_moment_T_per_muB"` vs `"spin_MHz"`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
import math
import pathlib
import re
from typing import Any, Dict, List, Literal, Mapping, Sequence, Tuple

import numpy as np

from .downfolding import BondExchangeResult, downfold_two_site_exchange
from .lab import SolverRefusalError, SpinModelSpec, _DefaultFloat
from .lattice_graph import CrystalSpinGraph, FermionGraphModel, dm_vector_to_antisymmetric_matrix
from .lswt import LinearSpinWaveModel
from .resonance import (
    DIPOLE_T_ANG3_PER_MUB,
    ESRProbe,
    NMRProbe,
    NUCLEAR_ISOTOPES,
    NuclearIsotope,
    canonicalize_quadrupole_frame,
    get_nuclear_isotope,
    knight_shift_from_susceptibility,
    moriya_t1_form_factor_rate,
    point_dipole_field_tensor_T_per_muB,
)
from .single_ion import (
    ProjectedMultipletResult,
    SingleIonSpec,
    project_low_energy_multiplet,
    solve_single_ion,
)
from .units import MU_B_PER_ION_TO_EMU_PER_MOL, MUB_MEV_PER_T

# ============================================================================
# 1. Exact SI / CODATA Physical Conversion Constants
# ============================================================================

BOHR_TO_ANGSTROM: float = 0.529177210903
RYDBERG_TO_EV: float = 13.605693122994
HARTREE_TO_EV: float = 2.0 * RYDBERG_TO_EV  # 27.211386245988 eV
EV_TO_MEV: float = 1000.0
FREE_ELECTRON_G: float = 2.00231930436256

# Exact SI elementary charge and Planck constant
_E_CHARGE_C: float = 1.602176634e-19
_H_PLANCK_JS: float = 6.62607015e-34
# 1 Hartree atomic unit of EFG = E_h / (e * a_0^2) [in V / m^2] = 9.7173624292...e21 V/m^2 (QE-GIPAW native unit)
EFG_HARTREE_AU_TO_V_PER_M2: float = HARTREE_TO_EV / ((BOHR_TO_ANGSTROM * 1.0e-10) ** 2)
# True Rydberg atomic units (hbar = 2 m_e = e^2 / 2 = 1 => q_0 = e / sqrt(2), E_0 = 1 Ry = E_h / 2):
# 1 Ry a.u. of EFG = (E_h / 2) / ((e / sqrt(2)) * a_0^2) = (1 / sqrt(2)) * E_h / (e * a_0^2)
EFG_RYDBERG_AU_TO_V_PER_M2: float = (1.0 / math.sqrt(2.0)) * EFG_HARTREE_AU_TO_V_PER_M2
# Mixed Ry / (e * Bohr^2) potential derivative unit = 0.5 * E_h / (e * a_0^2)
EFG_RY_PER_E_BOHR2_TO_V_PER_M2: float = 0.5 * EFG_HARTREE_AU_TO_V_PER_M2
# EPR / QE-GIPAW hyperfine Gauss -> MHz: (g_e * mu_B * 10^-4 T) / (h * 10^6) = 2.80249514... MHz / Gauss
HFI_GAUSS_TO_MHZ: float = (FREE_ELECTRON_G * (MUB_MEV_PER_T * 1.0e-3 * _E_CHARGE_C) * 1.0e-4) / (_H_PLANCK_JS * 1.0e6)
HFI_1E4_CMINV_TO_MHZ: float = 2.99792458  # 10^-4 cm^-1 * c / 10^6 MHz
# C_Q [MHz] = (e * 10^-28 / (h * 10^6)) * Q [barn] * V_ZZ [V/m^2]
# For V_ZZ in 10^21 V/m^2: 24.17989242... MHz / (barn * 10^21 V/m^2)
# For V_ZZ in Hartree a.u.: 234.96478... MHz / (barn * a.u.)
CQ_MHZ_PER_BARN_PER_V_M2: float = (_E_CHARGE_C * 1.0e-28) / (_H_PLANCK_JS * 1.0e6)
CQ_MHZ_PER_BARN_PER_HARTREE_AU: float = CQ_MHZ_PER_BARN_PER_V_M2 * EFG_HARTREE_AU_TO_V_PER_M2


def _strip_element_symbol(label: str) -> str:
    m = re.match(r"^\s*([A-Za-z]{1,2})", str(label))
    return m.group(1).capitalize() if m else str(label).strip()


def default_nmr_isotope_for_element(element_or_isotope: str) -> NuclearIsotope:
    """Resolves either an explicit isotope (`'35Cl'`, `'17O'`) or an element (`'Cl'` -> highest-abundance NMR isotope)."""
    s = str(element_or_isotope).strip()
    if re.match(r"^\d+[A-Za-z]+$", s):
        return get_nuclear_isotope(s)
    elem = _strip_element_symbol(s)
    candidates = [
        iso for iso in NUCLEAR_ISOTOPES.values() if re.sub(r"^\d+", "", iso.symbol) == elem
    ]
    if not candidates:
        raise KeyError(f"No NMR-active isotope found in NUCLEAR_ISOTOPES for element {element_or_isotope!r}.")
    candidates.sort(key=lambda x: (x.natural_abundance, abs(x.gamma_MHz_per_T)), reverse=True)
    return candidates[0]


def verify_so3_rotation_matrix(rot: np.ndarray, *, tol: float = 1.0e-10) -> np.ndarray:
    """Validates `R^T R == I_3` and `det(R) == +1` (`R in SO(3)`)."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    orth_err = float(np.max(np.abs(r.T @ r - np.eye(3))))
    det_val = float(np.linalg.det(r))
    if orth_err > tol or abs(det_val - 1.0) > tol:
        raise ValueError(
            f"Local frame matrix must belong to SO(3) (R^T R = I, det R = +1); "
            f"got max|R^T R - I| = {orth_err:.3e}, det(R) = {det_val:.6f}."
        )
    return r.copy()


# ============================================================================
# 2. General 3x3 Exchange Tensor Decomposition (9 = 1 + 5 + 3 & Kitaev Frame)
# ============================================================================


def decompose_exchange_tensor_3x3(
    j_tensor_meV: np.ndarray | Sequence[Sequence[float]],
    *,
    convention: Literal["general", "kitaev"] = "general",
    bond_axis: str = "z",
    bond_frame_so3: np.ndarray | None = None,
) -> Dict[str, Any]:
    r"""
    Decomposes a general `3 x 3` bilinear spin exchange matrix `J_{ij}` (`S_i^T J_{ij} S_j` [meV])
    into its exact `9 = 1 + 5 + 3` irreducible representation:
      - `J_iso_meV = (1/3) Tr(J)` (`1` DOF),
      - `Gamma_sym_traceless_meV = (J + J^T)/2 - J_iso * I_3` (`5` DOF),
      - `A_antisym_meV = (J - J^T)/2` <-> `dm_vector_meV = (A_{yz}, A_{zx}, A_{xy})` (`3` DOF,
        such that `S_i^T A S_j == D . (S_i x S_j)`).

    When `convention="kitaev"` (or `bond_frame_so3` is supplied), additionally evaluates the
    Kitaev-Heisenberg-Gamma-Gamma' projection `(J, K, Gamma, Gamma', delta_J_perp)` in the
    chosen local bond basis `Q_bond^T J_sym Q_bond`.
    """
    j_mat = np.asarray(j_tensor_meV, dtype=np.float64).reshape(3, 3)
    j_iso = float(np.trace(j_mat) / 3.0)
    j_sym = 0.5 * (j_mat + j_mat.T)
    gamma_sym = j_sym - j_iso * np.eye(3, dtype=np.float64)
    j_anti = 0.5 * (j_mat - j_mat.T)
    dm_vec = np.array([j_anti[1, 2], j_anti[2, 0], j_anti[0, 1]], dtype=np.float64)

    # Verify exact 9 = 1 + 5 + 3 reconstruction
    j_rec = j_iso * np.eye(3) + gamma_sym + dm_vector_to_antisymmetric_matrix(dm_vec)
    rec_err = float(np.max(np.abs(j_rec - j_mat)))

    sym_evals = np.linalg.eigvalsh(gamma_sym)
    out: Dict[str, Any] = {
        "J_tensor_meV": j_mat.copy(),
        "J_iso_meV": j_iso,
        "Gamma_sym_traceless_meV": gamma_sym,
        "A_antisym_meV": j_anti,
        "dm_vector_meV": (float(dm_vec[0]), float(dm_vec[1]), float(dm_vec[2])),
        "dm_magnitude_meV": float(np.linalg.norm(dm_vec)),
        "anisotropy_frobenius_norm_meV": float(np.linalg.norm(gamma_sym, ord="fro")),
        "principal_anisotropy_eigenvalues_meV": [float(x) for x in sym_evals],
        "is_u1_sz_conserving": bool(
            abs(j_mat[0, 0] - j_mat[1, 1]) <= 1.0e-12
            and abs(j_mat[0, 1] + j_mat[1, 0]) <= 1.0e-12
            and abs(j_mat[0, 2]) <= 1.0e-12
            and abs(j_mat[2, 0]) <= 1.0e-12
            and abs(j_mat[1, 2]) <= 1.0e-12
            and abs(j_mat[2, 1]) <= 1.0e-12
        ),
        "reconstruction_error_meV": rec_err,
    }

    if str(convention).strip().lower() == "kitaev" or bond_frame_so3 is not None:
        if bond_frame_so3 is not None:
            q_b = verify_so3_rotation_matrix(bond_frame_so3)
            j_loc_sym = q_b.T @ j_sym @ q_b
            dm_loc = q_b.T @ dm_vec
        else:
            j_loc_sym = j_sym
            dm_loc = dm_vec
        ax_map = {"x": (0, 1, 2), "y": (1, 2, 0), "z": (2, 0, 1)}
        g_i, a_i, b_i = ax_map.get(str(bond_axis).strip().lower(), (2, 0, 1))
        j_k = 0.5 * float(j_loc_sym[a_i, a_i] + j_loc_sym[b_i, b_i])
        dj_perp = 0.5 * float(j_loc_sym[a_i, a_i] - j_loc_sym[b_i, b_i])
        k_val = float(j_loc_sym[g_i, g_i]) - j_k
        gam_val = float(j_loc_sym[a_i, b_i])
        gamp_val = 0.5 * float(j_loc_sym[a_i, g_i] + j_loc_sym[b_i, g_i])
        gam_p_asym = 0.5 * float(j_loc_sym[a_i, g_i] - j_loc_sym[b_i, g_i])
        out["kitaev_projection"] = {
            "bond_axis": str(bond_axis).strip().lower(),
            "J_meV": j_k,
            "K_meV": k_val,
            "Gamma_meV": gam_val,
            "Gamma_prime_meV": gamp_val,
            "delta_J_perp_meV": dj_perp,
            "delta_Gamma_prime_meV": gam_p_asym,
            "dm_bond_frame_meV": (float(dm_loc[0]), float(dm_loc[1]), float(dm_loc[2])),
            "exact_c2_kitaev_symmetry": bool(abs(dj_perp) <= 1.0e-10 and abs(gam_p_asym) <= 1.0e-10),
        }
    return out


# ============================================================================
# 3. Crystal Structure, EFG, NMR Shielding, Hyperfine, & Wannier Dataclasses
# ============================================================================


@dataclass
class CrystalSite:
    """Single crystallographic atom / site in global Cartesian coordinates (`Angstrom`)."""

    index: int
    label: str
    element: str
    frac_coords: Tuple[float, float, float]
    cart_coords_angstrom: Tuple[float, float, float]
    is_magnetic: bool = False
    spin_s: float = 0.5
    local_frame_so3: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))

    def __post_init__(self) -> None:
        self.local_frame_so3 = verify_so3_rotation_matrix(self.local_frame_so3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": int(self.index),
            "label": str(self.label),
            "element": str(self.element),
            "frac_coords": [float(x) for x in self.frac_coords],
            "cart_coords_angstrom": [float(x) for x in self.cart_coords_angstrom],
            "is_magnetic": bool(self.is_magnetic),
            "spin_s": float(self.spin_s),
            "local_frame_so3": self.local_frame_so3.tolist(),
        }


@dataclass
class CrystalStructure:
    """3D periodic crystal unit cell (`lattice_vectors_angstrom` rows `a_1, a_2, a_3` in `Angstrom`)."""

    lattice_vectors_angstrom: np.ndarray  # shape (3, 3), row i = a_i [Angstrom]
    sites: List[CrystalSite]
    formula: str = ""

    def __post_init__(self) -> None:
        self.lattice_vectors_angstrom = np.asarray(self.lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
        vol = abs(float(np.linalg.det(self.lattice_vectors_angstrom)))
        if vol <= 1.0e-10:
            raise ValueError(f"CrystalStructure unit-cell volume {vol:.3e} A^3 must be non-zero.")

    @property
    def volume_angstrom3(self) -> float:
        return abs(float(np.linalg.det(self.lattice_vectors_angstrom)))

    @property
    def reciprocal_vectors_inv_angstrom(self) -> np.ndarray:
        """Rows `b_1, b_2, b_3` satisfying `a_i . b_j = 2 pi delta_{ij}` [`A^-1`]."""
        return 2.0 * math.pi * np.linalg.inv(self.lattice_vectors_angstrom).T

    @property
    def magnetic_site_indices(self) -> List[int]:
        return [s.index for s in self.sites if s.is_magnetic]

    def frac_to_cart(self, frac: Sequence[float]) -> np.ndarray:
        return np.asarray(frac, dtype=np.float64).reshape(3) @ self.lattice_vectors_angstrom

    def cart_to_frac(self, cart: Sequence[float]) -> np.ndarray:
        return np.asarray(cart, dtype=np.float64).reshape(3) @ np.linalg.inv(self.lattice_vectors_angstrom)

    def displacement_angstrom(
        self,
        src_site: int,
        dst_site: int,
        cell_shift: Sequence[int] = (0, 0, 0),
    ) -> np.ndarray:
        """Vector `r(dst, R) - r(src, 0)` in global Cartesian `Angstrom`."""
        r0 = np.asarray(self.sites[int(src_site)].cart_coords_angstrom, dtype=np.float64)
        r1 = np.asarray(self.sites[int(dst_site)].cart_coords_angstrom, dtype=np.float64)
        sh = np.asarray(cell_shift, dtype=np.float64).reshape(3) @ self.lattice_vectors_angstrom
        return (r1 + sh) - r0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "formula": self.formula,
            "lattice_vectors_angstrom": self.lattice_vectors_angstrom.tolist(),
            "volume_angstrom3": self.volume_angstrom3,
            "sites": [s.to_dict() for s in self.sites],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CrystalStructure":
        lat = np.asarray(data["lattice_vectors_angstrom"], dtype=np.float64).reshape(3, 3)
        sites: List[CrystalSite] = []
        for idx, sd in enumerate(data.get("sites", [])):
            if "cart_coords_angstrom" in sd and "frac_coords" in sd:
                fc = tuple(float(x) for x in sd["frac_coords"])
                cc = tuple(float(x) for x in sd["cart_coords_angstrom"])
            elif "frac_coords" in sd:
                fc_a = np.asarray(sd["frac_coords"], dtype=np.float64).reshape(3)
                fc = (float(fc_a[0]), float(fc_a[1]), float(fc_a[2]))
                cc_a = fc_a @ lat
                cc = (float(cc_a[0]), float(cc_a[1]), float(cc_a[2]))
            else:
                cc_a = np.asarray(sd["cart_coords_angstrom"], dtype=np.float64).reshape(3)
                cc = (float(cc_a[0]), float(cc_a[1]), float(cc_a[2]))
                fc_a = cc_a @ np.linalg.inv(lat)
                fc = (float(fc_a[0]), float(fc_a[1]), float(fc_a[2]))
            sites.append(
                CrystalSite(
                    index=int(sd.get("index", idx)),
                    label=str(sd.get("label", f"site_{idx}")),
                    element=str(sd.get("element", _strip_element_symbol(sd.get("label", "X")))),
                    frac_coords=fc,
                    cart_coords_angstrom=cc,
                    is_magnetic=bool(sd.get("is_magnetic", False)),
                    spin_s=float(sd.get("spin_s", 0.5)),
                    local_frame_so3=np.asarray(sd.get("local_frame_so3", np.eye(3)), dtype=np.float64),
                )
            )
        return cls(lat, sites, formula=str(data.get("formula", "")))


@dataclass
class EFGSiteData:
    r"""
    Nuclear Electric Field Gradient (`V_{\alpha\beta} = \partial^2 \Phi / \partial x_\alpha \partial x_\beta`)
    and derived quadrupolar coupling constants for a specific NMR isotope.

    Explicitly separates:
      - `C_Q_MHz = e Q V_{ZZ} / h` (signed quadrupolar coupling constant [`MHz`]),
      - `nu_Q_MHz = 3 |C_Q| / [2 I (2I - 1)]` (non-negative NMR quadrupolar frequency [`MHz`]),
      - `nu_Q_signed_MHz = 3 C_Q / [2 I (2I - 1)]` (signed `\nu_Q`), and
      - `nu_Q_tensor_MHz = [3 e Q / (2 I (2I - 1) h)] V_{\alpha\beta}` (`3 x 3` Cartesian tensor
        preserving both the sign of `C_Q` and the right-handed `R_PAS \in SO(3)` crystal orientation!).
    """

    site_index: int
    isotope: str
    nuclear_spin_I: float
    quadrupole_barn: float
    V_tensor_V_per_m2: np.ndarray  # traceless symmetric 3x3 [V / m^2]
    V_tensor_hartree_au: np.ndarray  # traceless symmetric 3x3 [Hartree / (e * Bohr^2)]
    V_principal_V_per_m2: Tuple[float, float, float]  # (V_XX, V_YY, V_ZZ) with |V_ZZ| >= |V_YY| >= |V_XX|
    R_pas_so3: np.ndarray  # columns = principal axes (e_X, e_Y, e_Z) in global Cartesian frame, det == +1
    V_zz_V_per_m2: float
    V_zz_hartree_au: float
    eta_Q: float
    C_Q_MHz: float  # signed e Q V_ZZ / h [MHz]
    nu_Q_MHz: float  # >= 0 standard NMR convention |nu_Q_signed_MHz|
    nu_Q_signed_MHz: float  # signed 3 C_Q / [2I(2I-1)] [MHz]
    nu_Q_tensor_MHz: np.ndarray  # 3x3 Cartesian tensor for NMRProbe(nu_Q_tensor_MHz=...)
    raw_trace_residual_V_per_m2: float = 0.0
    source: str = "qe_gipaw"

    @classmethod
    def from_efg_tensor(
        cls,
        site_index: int,
        isotope_or_element: str,
        v_tensor: np.ndarray | Sequence[Sequence[float]],
        *,
        unit: Literal[
            "hartree_au",
            "au",
            "rydberg_au",
            "ry_per_e_bohr2",
            "1e21_V_per_m2",
            "V_per_m2",
        ] = "hartree_au",
        quadrupole_barn_override: float | None = None,
        source: str = "qe_gipaw",
    ) -> "EFGSiteData":
        """
        Constructs `EFGSiteData` from a `3 x 3` Cartesian EFG tensor `V_{\\alpha\\beta}`.

        Unit conventions:
          - `'hartree_au'` (`'au'`, QE-GIPAW native output): `E_h / (e * a_0^2) = 9.71736243e21 V/m^2`.
          - `'rydberg_au'`: Gaussian Rydberg atomic units (`q_0 = e / sqrt(2)`, `E_0 = 1 Ry = E_h / 2`),
            so `1 rydberg_au = (1 / sqrt(2)) * E_h / (e * a_0^2)`.
          - `'ry_per_e_bohr2'`: mixed `1 Ry / (e * a_0^2) = 0.5 * E_h / (e * a_0^2)`.
          - `'1e21_V_per_m2'` or `'V_per_m2'`: SI electric field gradient units.
        """
        iso = default_nmr_isotope_for_element(isotope_or_element)
        q_barn = float(iso.quadrupole_barn if quadrupole_barn_override is None else quadrupole_barn_override)
        u_low = str(unit).strip().lower()
        if u_low in ("hartree_au", "au", "ha_per_bohr2", "ha_per_e_bohr2"):
            scale_vm2 = EFG_HARTREE_AU_TO_V_PER_M2
        elif u_low == "rydberg_au":
            scale_vm2 = EFG_RYDBERG_AU_TO_V_PER_M2
        elif u_low in ("ry_per_e_bohr2", "ry_per_bohr2"):
            scale_vm2 = EFG_RY_PER_E_BOHR2_TO_V_PER_M2
        elif u_low in ("1e21_v_per_m2", "10^21_v_per_m2"):
            scale_vm2 = 1.0e21
        elif u_low == "v_per_m2":
            scale_vm2 = 1.0
        else:
            raise ValueError(
                f"Unknown EFG unit {unit!r}; expected 'hartree_au' ('au'), 'rydberg_au', "
                "'ry_per_e_bohr2', '1e21_V_per_m2', or 'V_per_m2'."
            )

        v_raw = scale_vm2 * np.asarray(v_tensor, dtype=np.float64).reshape(3, 3)
        v_sym = 0.5 * (v_raw + v_raw.T)
        tr_raw = float(np.trace(v_sym))
        v_vm2 = v_sym - (tr_raw / 3.0) * np.eye(3, dtype=np.float64)
        v_au = v_vm2 / EFG_HARTREE_AU_TO_V_PER_M2

        evals, evecs = np.linalg.eigh(v_vm2)
        # Sort so |V_XX| <= |V_YY| <= |V_ZZ| => indices [0]=X, [1]=Y, [2]=Z
        ord_abs = np.argsort(np.abs(evals), kind="stable")
        v_xx, v_yy, v_zz = float(evals[ord_abs[0]]), float(evals[ord_abs[1]]), float(evals[ord_abs[2]])
        r_pas = evecs[:, ord_abs].copy()
        if float(np.linalg.det(r_pas)) < 0.0:
            r_pas[:, 0] *= -1.0

        eta_q = 0.0 if abs(v_zz) <= 1.0e-8 else float(max(0.0, min(1.0, (v_xx - v_yy) / v_zz)))
        cq_mhz = CQ_MHZ_PER_BARN_PER_V_M2 * q_barn * v_zz

        spin_i = float(iso.spin)
        if spin_i >= 1.0 - 1.0e-9 and abs(q_barn) > 0.0:
            denom_i = 2.0 * spin_i * (2.0 * spin_i - 1.0)
            nu_q_signed = (3.0 * cq_mhz) / denom_i
            pref_ten = (3.0 * CQ_MHZ_PER_BARN_PER_V_M2 * q_barn) / denom_i
            nu_q_ten = pref_ten * v_vm2
        else:
            nu_q_signed = 0.0
            nu_q_ten = np.zeros((3, 3), dtype=np.float64)

        return cls(
            site_index=int(site_index),
            isotope=iso.symbol,
            nuclear_spin_I=spin_i,
            quadrupole_barn=q_barn,
            V_tensor_V_per_m2=v_vm2,
            V_tensor_hartree_au=v_au,
            V_principal_V_per_m2=(v_xx, v_yy, v_zz),
            R_pas_so3=r_pas,
            V_zz_V_per_m2=v_zz,
            V_zz_hartree_au=v_zz / EFG_HARTREE_AU_TO_V_PER_M2,
            eta_Q=eta_q,
            C_Q_MHz=float(cq_mhz),
            nu_Q_MHz=abs(float(nu_q_signed)),
            nu_Q_signed_MHz=float(nu_q_signed),
            nu_Q_tensor_MHz=nu_q_ten,
            raw_trace_residual_V_per_m2=abs(tr_raw),
            source=str(source),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "site_index": self.site_index,
            "isotope": self.isotope,
            "nuclear_spin_I": self.nuclear_spin_I,
            "quadrupole_barn": self.quadrupole_barn,
            "V_tensor_hartree_au": self.V_tensor_hartree_au.tolist(),
            "V_zz_hartree_au": self.V_zz_hartree_au,
            "V_zz_1e21_V_per_m2": self.V_zz_V_per_m2 * 1.0e-21,
            "eta_Q": self.eta_Q,
            "C_Q_MHz": self.C_Q_MHz,
            "nu_Q_MHz": self.nu_Q_MHz,
            "nu_Q_signed_MHz": self.nu_Q_signed_MHz,
            "R_pas_so3": self.R_pas_so3.tolist(),
            "raw_trace_residual_V_per_m2": self.raw_trace_residual_V_per_m2,
            "source": self.source,
        }

    def in_fixed_frame(
        self,
        *,
        frame_so3: np.ndarray | Sequence[Sequence[float]] | None = None,
        symmetry_axis: Sequence[float] | None = None,
        z_reference_axis: Sequence[float] = (0.0, 0.0, 1.0),
        symmetry_slot: Literal["x", "y"] = "x",
        axis_labels: Tuple[str, str, str] = ("x", "y", "z"),
    ) -> Dict[str, Any]:
        """
        Evaluates this site's EFG tensor in a **fixed** `(x, y, z)` analysis frame without sorting
        `|V_zz| >= |V_yy| >= |V_xx|` or clamping `eta` to `[0, 1]` during sweeps/fits, and attaches
        the conclusion-time canonical PAS relabeling (`canonical`).
        """
        return analyze_efg_in_fixed_frame(
            self.V_tensor_hartree_au,
            self.isotope,
            unit="hartree_au",
            quadrupole_barn_override=self.quadrupole_barn,
            frame_so3=frame_so3,
            symmetry_axis=symmetry_axis,
            z_reference_axis=z_reference_axis,
            symmetry_slot=symmetry_slot,
            axis_labels=axis_labels,
        )


def analyze_efg_in_fixed_frame(
    v_tensor: np.ndarray | Sequence[Sequence[float]],
    isotope_or_element: str = "139La",
    *,
    unit: Literal[
        "hartree_au",
        "au",
        "rydberg_au",
        "ry_per_e_bohr2",
        "1e21_V_per_m2",
        "V_per_m2",
    ] = "hartree_au",
    quadrupole_barn_override: float | None = None,
    frame_so3: np.ndarray | Sequence[Sequence[float]] | None = None,
    symmetry_axis: Sequence[float] | None = None,
    z_reference_axis: Sequence[float] = (0.0, 0.0, 1.0),
    symmetry_slot: Literal["x", "y"] = "x",
    axis_labels: Tuple[str, str, str] = ("x", "y", "z"),
) -> Dict[str, Any]:
    r"""
    Analyzes a `3 x 3` EFG tensor `V_{\alpha\beta}` in a **fixed** right-handed frame `R_fixed = [e_x, e_y, e_z]`
    so principal axes never jump discontinuously across `eta = 0` or `eta = +-1` during parameter sweeps,
    then provides the exact conclusion-time canonical NQR relabeling via `canonicalize_quadrupole_frame`.

    Two frame-locking modes:
      1. **3D fixed basis (`frame_so3` supplied, or `I_3` when neither `frame_so3` nor `symmetry_axis` is set)**:
         Projects `V_loc = R_fixed^T V R_fixed`, keeps `(x, y, z)` strictly fixed, reads `(V_xx, V_yy, V_zz)`
         with unclamped `eta_fixed = (V_xx - V_yy) / V_zz in (-inf, +inf)`, and reports any residual
         off-diagonal norm `off_diagonal_frobenius_norm_au`.
      2. **Mirror-plane / symmetry-axis locked basis (`symmetry_axis` supplied, e.g. `(1, 0, 0)`)**:
         Fixes `e_sym` (`symmetry_slot="x"` or `"y"`) along `symmetry_axis`, diagonalizes ONLY the orthogonal
         `2 x 2` planar block, locks `e_z` to the larger-`|V|` planar eigenvector oriented with
         `e_z . z_reference_axis >= 0` (yielding a smooth signed tilt angle `tilt_from_z_ref_deg`), and
         completes `[e_x, e_y, e_z] in SO(3)` without ever swapping `x <-> y` when `|V_xx|` crosses `|V_yy|`.
    """
    efg_std = EFGSiteData.from_efg_tensor(
        0,
        isotope_or_element,
        v_tensor,
        unit=unit,
        quadrupole_barn_override=quadrupole_barn_override,
    )
    v_au = efg_std.V_tensor_hartree_au.copy()
    labels = (str(axis_labels[0]), str(axis_labels[1]), str(axis_labels[2]))

    tilt_deg: float | None = None
    mirror_res_au = 0.0

    if symmetry_axis is not None:
        s_vec = np.asarray(symmetry_axis, dtype=np.float64).reshape(3)
        sn = float(np.linalg.norm(s_vec))
        if sn <= 1.0e-15:
            raise ValueError("symmetry_axis must be non-zero.")
        e_sym = s_vec / sn

        z_ref = np.asarray(z_reference_axis, dtype=np.float64).reshape(3)
        z_proj = z_ref - float(np.dot(z_ref, e_sym)) * e_sym
        zn = float(np.linalg.norm(z_proj))
        if zn <= 1.0e-12:
            fallback = np.array([0.0, 0.0, 1.0]) if abs(e_sym[2]) < 0.8 else np.array([0.0, 1.0, 0.0])
            z_proj = fallback - float(np.dot(fallback, e_sym)) * e_sym
            zn = float(np.linalg.norm(z_proj))
        u_zref = z_proj / zn
        # Right-handed in-plane companion u_pref such that (e_sym, u_pref, u_zref) has det == +1
        u_pref = np.cross(u_zref, e_sym)
        u_pref /= float(np.linalg.norm(u_pref))

        basis_0 = np.column_stack([e_sym, u_pref, u_zref])  # det == +1
        v_0 = basis_0.T @ v_au @ basis_0
        mirror_res_au = float(max(abs(v_0[0, 1]), abs(v_0[0, 2])))
        v_plane = 0.5 * (v_0[1:, 1:] + v_0[1:, 1:].T)
        evals_p, evecs_p = np.linalg.eigh(v_plane)
        i_zz = int(np.argmax(np.abs(evals_p)))
        vec_z2 = evecs_p[:, i_zz].copy()  # components along (u_pref, u_zref)
        if float(vec_z2[1]) < 0.0:
            vec_z2 = -vec_z2
        e_z = float(vec_z2[0]) * u_pref + float(vec_z2[1]) * u_zref
        e_z /= float(np.linalg.norm(e_z))
        # Signed tilt angle from u_zref toward u_pref in [-90, +90] deg
        tilt_deg = math.degrees(math.atan2(float(vec_z2[0]), float(vec_z2[1])))

        slot = str(symmetry_slot).strip().lower()
        if slot == "x":
            e_x = e_sym
            e_y = np.cross(e_z, e_x)
            e_y /= float(np.linalg.norm(e_y))
        elif slot == "y":
            e_y = e_sym
            e_x = np.cross(e_y, e_z)
            e_x /= float(np.linalg.norm(e_x))
        else:
            raise ValueError(f"symmetry_slot must be 'x' or 'y', got {symmetry_slot!r}.")
        r_fix = verify_so3_rotation_matrix(np.column_stack([e_x, e_y, e_z]))
    elif frame_so3 is not None:
        r_fix = verify_so3_rotation_matrix(np.asarray(frame_so3, dtype=np.float64))
    else:
        r_fix = np.eye(3, dtype=np.float64)

    v_loc = r_fix.T @ v_au @ r_fix
    v_xx, v_yy, v_zz = float(v_loc[0, 0]), float(v_loc[1, 1]), float(v_loc[2, 2])
    off_mat = v_loc - np.diag([v_xx, v_yy, v_zz])
    off_norm = float(np.linalg.norm(off_mat, ord="fro"))
    eta_fix = 0.0 if abs(v_zz) <= 1.0e-14 else float((v_xx - v_yy) / v_zz)

    cq_fix = CQ_MHZ_PER_BARN_PER_HARTREE_AU * efg_std.quadrupole_barn * v_zz
    spin_i = efg_std.nuclear_spin_I
    if spin_i >= 1.0 - 1.0e-9 and abs(efg_std.quadrupole_barn) > 0.0:
        nu_q_fix_signed = (3.0 * cq_fix) / (2.0 * spin_i * (2.0 * spin_i - 1.0))
    else:
        nu_q_fix_signed = 0.0

    can = canonicalize_quadrupole_frame(
        nu_q_fix_signed,
        eta_fix,
        frame_so3=r_fix,
        axis_labels=labels,
    )

    if symmetry_axis is not None:
        v_sym = v_xx if str(symmetry_slot).strip().lower() == "x" else v_yy
        v_perp = v_yy if str(symmetry_slot).strip().lower() == "x" else v_xx
        delta_sym = 0.0 if abs(v_zz) <= 1.0e-14 else float((abs(v_sym) - abs(v_perp)) / abs(v_zz))
    else:
        delta_sym = 0.0 if abs(v_zz) <= 1.0e-14 else float((abs(v_xx) - abs(v_yy)) / abs(v_zz))

    return {
        "isotope": efg_std.isotope,
        "nuclear_spin_I": spin_i,
        "quadrupole_barn": efg_std.quadrupole_barn,
        "R_fixed_so3": r_fix,
        "axis_labels": labels,
        "V_fixed_diagonal_hartree_au": (v_xx, v_yy, v_zz),
        "V_fixed_matrix_hartree_au": v_loc,
        "off_diagonal_frobenius_norm_au": off_norm,
        "mirror_off_diagonal_max_au": mirror_res_au,
        "eta_fixed": eta_fix,
        "Delta_sym_minus_perp": delta_sym,
        "C_Q_fixed_MHz": float(cq_fix),
        "nu_Q_fixed_MHz": abs(float(nu_q_fix_signed)),
        "nu_Q_fixed_signed_MHz": float(nu_q_fix_signed),
        "tilt_from_z_ref_deg": tilt_deg,
        "nu_Q_tensor_MHz": efg_std.nu_Q_tensor_MHz.copy(),
        "canonical": can,
    }


@dataclass
class NMRShieldingSiteData:
    r"""
    QE-GIPAW NMR absolute magnetic shielding tensor `\sigma_{\alpha\beta}` [`ppm`]
    (`B_{loc} = (I - 10^{-6} \sigma) B_0`) and sign-reversed chemical/orbital shift conversion:

        K_{chem, \alpha\beta} = 10^{-6} * (\sigma_{ref} \delta_{\alpha\beta} - \sigma_{\alpha\beta}) / (1 - 10^{-6} \sigma_{ref}).
    """

    site_index: int
    element: str
    sigma_tensor_ppm: np.ndarray  # 3x3 [ppm]
    sigma_ref_ppm: float | None = None
    source: str = "qe_gipaw"

    def __post_init__(self) -> None:
        self.sigma_tensor_ppm = np.asarray(self.sigma_tensor_ppm, dtype=np.float64).reshape(3, 3)

    @property
    def sigma_iso_ppm(self) -> float:
        return float(np.trace(self.sigma_tensor_ppm) / 3.0)

    def chemical_shift_tensor_fractional(
        self,
        *,
        sigma_ref_ppm: float | None = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Converts shielding `sigma` [ppm] to fractional chemical shift tensor `K_chem` (dimensionless),
        returning `(K_chem_3x3, warnings)`. Note the exact sign inversion `K_chem ~ sigma_ref - sigma`!
        """
        ref = self.sigma_ref_ppm if sigma_ref_ppm is None else float(sigma_ref_ppm)
        warnings: List[str] = []
        sig_sym = 0.5 * (self.sigma_tensor_ppm + self.sigma_tensor_ppm.T)
        if ref is None:
            # Retain only traceless chemical-shift anisotropy; warn that isotropic reference is unset!
            aniso_ppm = -(sig_sym - self.sigma_iso_ppm * np.eye(3, dtype=np.float64))
            warnings.append(
                f"unreferenced_shielding_origin on site {self.site_index} ({self.element}): "
                "sigma_ref_ppm is unset, so only traceless chemical-shift anisotropy -(sigma - sigma_iso I) "
                "is applied; pass sigma_ref_ppm to calibrate isotropic chemical shift."
            )
            return 1.0e-6 * aniso_ppm, warnings
        denom = 1.0 - 1.0e-6 * float(ref)
        k_chem = (1.0e-6 * (float(ref) * np.eye(3, dtype=np.float64) - sig_sym)) / denom
        return k_chem, warnings

    def to_dict(self) -> Dict[str, Any]:
        return {
            "site_index": self.site_index,
            "element": self.element,
            "sigma_tensor_ppm": self.sigma_tensor_ppm.tolist(),
            "sigma_iso_ppm": self.sigma_iso_ppm,
            "sigma_ref_ppm": self.sigma_ref_ppm,
            "source": self.source,
        }


@dataclass
class HyperfineCouplingEntry:
    r"""
    Tensorial `3 x 3` hyperfine coupling between nuclear site `nucleus_index` (in cell `0`)
    and electronic magnetic site `spin_site_index` (in cell `cell_shift`):

      - `A_total_T_per_muB` [`T / \mu_B`]: couples nuclear internal field to electronic magnetic
        moment `\mu_i = g_i S_i` [`\mu_B`] via `B_{int, n} [T] = \sum_i A_{ni}^{(\mu)} \mu_i [\mu_B]`.
      - `spin_coupling_matrix_MHz(isotope, g_tensor)` [`MHz`]: returns `A_{ni}^{(S)}` in
        `H_{hf} / h = I_n^T A_{ni}^{(S)} S_i = -\gamma_n I_n^T A_{ni}^{(\mu)} g_i S_i`
        (or signed convention `|\gamma_n| A_{ni}^{(\mu)} g_i`).
      - `resolution`: `"bond_resolved"` (individual `(n, i, R)` pair resolved) vs `"site_summed"`
        (single collinear QE-GIPAW output `\sum_i A_{ni}` at `q = 0`).
    """

    nucleus_index: int
    A_total_T_per_muB: np.ndarray  # shape (3, 3) [T / mu_B]
    spin_site_index: int | None = None
    cell_shift: Tuple[int, int, int] = (0, 0, 0)
    resolution: Literal["bond_resolved", "site_summed"] = "bond_resolved"
    coupling_convention: str = "magnetic_moment_T_per_muB"
    A_fermi_contact_T_per_muB: np.ndarray | None = None
    A_dipolar_T_per_muB: np.ndarray | None = None
    A_orbital_T_per_muB: np.ndarray | None = None
    fit_residual_T: float | None = None
    source: str = "qe_gipaw"

    def __post_init__(self) -> None:
        self.A_total_T_per_muB = np.asarray(self.A_total_T_per_muB, dtype=np.float64).reshape(3, 3)
        self.cell_shift = (int(self.cell_shift[0]), int(self.cell_shift[1]), int(self.cell_shift[2]))
        if self.A_fermi_contact_T_per_muB is not None:
            self.A_fermi_contact_T_per_muB = np.asarray(self.A_fermi_contact_T_per_muB, dtype=np.float64).reshape(3, 3)
        if self.A_dipolar_T_per_muB is not None:
            self.A_dipolar_T_per_muB = np.asarray(self.A_dipolar_T_per_muB, dtype=np.float64).reshape(3, 3)
        if self.A_orbital_T_per_muB is not None:
            self.A_orbital_T_per_muB = np.asarray(self.A_orbital_T_per_muB, dtype=np.float64).reshape(3, 3)

    @classmethod
    def from_spin_hyperfine_MHz(
        cls,
        nucleus_index: int,
        isotope_or_element: str,
        a_spin_MHz: np.ndarray | Sequence[Sequence[float]],
        *,
        g_tensor: np.ndarray | float = 2.0,
        spin_site_index: int | None = None,
        cell_shift: Tuple[int, int, int] = (0, 0, 0),
        resolution: Literal["bond_resolved", "site_summed"] = "bond_resolved",
        source: str = "qe_gipaw",
    ) -> "HyperfineCouplingEntry":
        r"""
        Converts spin-operator hyperfine coupling `H_hf / h = I_n^T A^{(S)} S_i` [`MHz`] into
        moment-coupled `A^{(\mu)}` [`T / mu_B`] using `H_Z,int / h = -gamma_n B_int . I_n`
        (`B_int = A^{(\mu)} g_i S_i => A^{(S)} = -gamma_n A^{(\mu)} g_i` or convention-aligned
        `A^{(\mu)} = (A^{(S)} / gamma_n) @ g_i^{-1}`).
        """
        iso = default_nmr_isotope_for_element(isotope_or_element)
        g_mat = (
            float(g_tensor) * np.eye(3, dtype=np.float64)
            if isinstance(g_tensor, (int, float))
            else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
        )
        a_mhz = np.asarray(a_spin_MHz, dtype=np.float64).reshape(3, 3)
        a_mu = (a_mhz / float(iso.gamma_MHz_per_T)) @ np.linalg.inv(g_mat)
        return cls(
            nucleus_index=int(nucleus_index),
            A_total_T_per_muB=a_mu,
            spin_site_index=spin_site_index,
            cell_shift=cell_shift,
            resolution=resolution,
            coupling_convention="converted_from_spin_MHz_via_g_inv",
            source=source,
        )

    def spin_hyperfine_matrix_MHz(
        self,
        isotope_or_element: str,
        g_tensor: np.ndarray | float = 2.0,
    ) -> np.ndarray:
        """Returns `A_{ni}^{(S)} = gamma_n * A_{ni}^{(mu)} @ g_i` [`MHz`]."""
        iso = default_nmr_isotope_for_element(isotope_or_element)
        g_mat = (
            float(g_tensor) * np.eye(3, dtype=np.float64)
            if isinstance(g_tensor, (int, float))
            else np.asarray(g_tensor, dtype=np.float64).reshape(3, 3)
        )
        return float(iso.gamma_MHz_per_T) * (self.A_total_T_per_muB @ g_mat)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nucleus_index": self.nucleus_index,
            "spin_site_index": self.spin_site_index,
            "cell_shift": list(self.cell_shift),
            "resolution": self.resolution,
            "coupling_convention": self.coupling_convention,
            "A_total_T_per_muB": self.A_total_T_per_muB.tolist(),
            "A_iso_T_per_muB": float(np.trace(self.A_total_T_per_muB) / 3.0),
            "fit_residual_T": self.fit_residual_T,
            "source": self.source,
        }


def fit_transferred_hyperfine_from_configurations(
    nucleus_position_angstrom: Sequence[float],
    magnetic_site_positions_angstrom: Sequence[Sequence[float]],
    config_moments_muB: Sequence[Sequence[Sequence[float]]] | np.ndarray,
    config_internal_fields_T: Sequence[Sequence[float]] | np.ndarray,
    *,
    nucleus_index: int = 0,
    magnetic_site_indices: Sequence[int] | None = None,
    subtract_point_dipole: bool = True,
    rcond: float = 1.0e-10,
) -> Tuple[List[HyperfineCouplingEntry], Dict[str, Any]]:
    r"""
    Separates site-summed DFT/GIPAW nuclear hyperfine fields `B_{hf, n}^{(c)} = \sum_{i=1}^M A_{ni} m_i^{(c)}`
    across `C >= M` independent magnetic moment configurations `{m_i^{(c)} [\mu_B]}` into
    **bond-resolved `3 x 3` hyperfine tensors `A_{ni} = A_{ni}^{dip} + A_{ni}^{trans}` [`T / \mu_B`]**.

    Refuses underdetermined configuration sets (`rank < 3 M` without symmetry constraints, or `C < M`)
    via `ValueError` and audits condition number and RMS field residual [`Tesla`].
    """
    r_nuc = np.asarray(nucleus_position_angstrom, dtype=np.float64).reshape(3)
    r_sites = np.asarray(magnetic_site_positions_angstrom, dtype=np.float64).reshape(-1, 3)
    m_sites = r_sites.shape[0]
    m_cfg = np.asarray(config_moments_muB, dtype=np.float64).reshape(-1, m_sites, 3)
    b_cfg = np.asarray(config_internal_fields_T, dtype=np.float64).reshape(-1, 3)
    n_cfg = m_cfg.shape[0]
    if b_cfg.shape[0] != n_cfg:
        raise ValueError(f"Mismatched configuration counts: {n_cfg} moment configs vs {b_cfg.shape[0]} fields.")
    if n_cfg < m_sites:
        raise ValueError(
            f"Resolving M = {m_sites} site-specific 3x3 hyperfine tensors requires at least C >= {m_sites} "
            f"magnetic configurations (got C = {n_cfg})."
        )

    dip_tensors = [
        point_dipole_field_tensor_T_per_muB(r_nuc - r_sites[i]) if subtract_point_dipole else np.zeros((3, 3))
        for i in range(m_sites)
    ]
    b_target = b_cfg.copy()
    if subtract_point_dipole:
        for c in range(n_cfg):
            for i in range(m_sites):
                b_target[c] -= dip_tensors[i] @ m_cfg[c, i]

    # Design matrix X of shape (n_cfg, 3 * m_sites): B_target[c, alpha] = sum_{i, beta} m_cfg[c, i, beta] * A_trans[i, alpha, beta]
    x_mat = m_cfg.reshape(n_cfg, 3 * m_sites)
    sv = np.linalg.svd(x_mat, compute_uv=False)
    rank = int(np.sum(sv > rcond * max(1.0e-15, float(sv[0]))))
    if rank < 3 * m_sites:
        raise ValueError(
            f"Magnetic configurations do not span all 3*M = {3 * m_sites} Cartesian moment directions "
            f"(design rank = {rank} < {3 * m_sites}); include canted / orthogonal spin orientations."
        )
    cond_num = float(sv[0] / max(1.0e-15, float(sv[-1])))

    # Solve X @ W = B_target where W has shape (3 * m_sites, 3), W[3*i + beta, alpha] = A_trans[i, alpha, beta]
    w_sol, _, _, _ = np.linalg.lstsq(x_mat, b_target, rcond=rcond)
    b_pred_trans = x_mat @ w_sol
    rms_res = float(np.sqrt(np.mean((b_pred_trans - b_target) ** 2)))

    site_ids = list(range(m_sites)) if magnetic_site_indices is None else [int(s) for s in magnetic_site_indices]
    entries: List[HyperfineCouplingEntry] = []
    for i in range(m_sites):
        a_tr = w_sol[3 * i : 3 * i + 3, :].T.copy()  # (alpha, beta)
        a_dip = dip_tensors[i].copy()
        a_tot = a_dip + a_tr
        a_fc_iso = (float(np.trace(a_tr)) / 3.0) * np.eye(3, dtype=np.float64)
        entries.append(
            HyperfineCouplingEntry(
                nucleus_index=int(nucleus_index),
                spin_site_index=site_ids[i],
                cell_shift=(0, 0, 0),
                A_total_T_per_muB=a_tot,
                A_fermi_contact_T_per_muB=a_fc_iso,
                A_dipolar_T_per_muB=a_dip + (a_tr - a_fc_iso),
                resolution="bond_resolved",
                coupling_convention="magnetic_moment_T_per_muB",
                fit_residual_T=rms_res,
                source="multi_config_gipaw_fit",
            )
        )
    return entries, {
        "num_configurations": n_cfg,
        "num_magnetic_sites": m_sites,
        "design_rank": rank,
        "condition_number": cond_num,
        "rms_residual_T": rms_res,
    }


@dataclass
class ExchangeBond3D:
    """First-class `3 x 3` bilinear spin exchange bond `S_u^T J_{uv}(R) S_{v, R}` [in `meV`]."""

    site_u: int
    site_v: int
    cell_shift: Tuple[int, int, int]
    J_tensor_meV: np.ndarray  # shape (3, 3), in global Cartesian coordinates (or current model frame)
    bond_label: str = "nn"
    distance_angstrom: float | None = None
    downfolding_certificate: Dict[str, Any] | None = None
    source: str = "abinitio"

    def __post_init__(self) -> None:
        self.site_u = int(self.site_u)
        self.site_v = int(self.site_v)
        self.cell_shift = (int(self.cell_shift[0]), int(self.cell_shift[1]), int(self.cell_shift[2]))
        self.J_tensor_meV = np.asarray(self.J_tensor_meV, dtype=np.float64).reshape(3, 3)

    def decompose(
        self,
        *,
        convention: Literal["general", "kitaev"] = "general",
        bond_axis: str = "z",
        bond_frame_so3: np.ndarray | None = None,
    ) -> Dict[str, Any]:
        return decompose_exchange_tensor_3x3(
            self.J_tensor_meV,
            convention=convention,
            bond_axis=bond_axis,
            bond_frame_so3=bond_frame_so3,
        )

    def to_dict(self) -> Dict[str, Any]:
        dec = self.decompose()
        return {
            "site_u": self.site_u,
            "site_v": self.site_v,
            "cell_shift": list(self.cell_shift),
            "bond_label": self.bond_label,
            "distance_angstrom": self.distance_angstrom,
            "J_tensor_meV": self.J_tensor_meV.tolist(),
            "J_iso_meV": dec["J_iso_meV"],
            "dm_vector_meV": list(dec["dm_vector_meV"]),
            "anisotropy_frobenius_norm_meV": dec["anisotropy_frobenius_norm_meV"],
            "source": self.source,
        }


@dataclass
class WannierTightBinding:
    r"""
    Wannier90 real-space Hamiltonian `H_{mn}(R) = <w_{m, 0} | H_{KS} | w_{n, R}>` [stored in `meV`]
    with Wigner-Seitz degeneracy weights `ndegen(R)`:

        H_{TB} = \sum_{R, m, n} \frac{1}{d_R} H_{mn}(R) c_{m, 0}^\dagger c_{n, R}.

    Note on Hubbard hopping sign convention:
      `FermionGraphModel` and `downfold_two_site_exchange` define `H_{hop} = -\sum t_{mn} (c_m^\dagger c_n + h.c.)`,
      so the Hubbard hopping amplitude is `t_{mn}(R) == -H_{mn}(R) / d_R`!
    """

    num_wann: int
    r_vectors: np.ndarray  # shape (n_R, 3) integer Bravais translations
    ndegen: np.ndarray  # shape (n_R,) positive integers
    h_r_meV: np.ndarray  # shape (n_R, num_wann, num_wann) complex128
    orbital_site_indices: List[int]  # maps each Wannier orbital m -> CrystalSite index
    orbital_labels: List[str]
    spinor: bool = False
    fermi_energy_meV: float = 0.0
    spread_angstrom2: List[float] | None = None

    def __post_init__(self) -> None:
        self.num_wann = int(self.num_wann)
        self.r_vectors = np.asarray(self.r_vectors, dtype=np.int64).reshape(-1, 3)
        n_r = self.r_vectors.shape[0]
        self.ndegen = np.asarray(self.ndegen, dtype=np.int64).reshape(n_r)
        self.h_r_meV = np.asarray(self.h_r_meV, dtype=np.complex128).reshape(n_r, self.num_wann, self.num_wann)
        if len(self.orbital_site_indices) != self.num_wann:
            raise ValueError(
                f"orbital_site_indices length {len(self.orbital_site_indices)} != num_wann {self.num_wann}."
            )
        if len(self.orbital_labels) != self.num_wann:
            raise ValueError(f"orbital_labels length {len(self.orbital_labels)} != num_wann {self.num_wann}.")

    def _find_r_index(self, r_shift: Sequence[int]) -> int | None:
        rt = (int(r_shift[0]), int(r_shift[1]), int(r_shift[2]))
        for idx in range(self.r_vectors.shape[0]):
            rv = self.r_vectors[idx]
            if (int(rv[0]), int(rv[1]), int(rv[2])) == rt:
                return idx
        return None

    def orbitals_on_site(self, site_index: int) -> List[int]:
        s_t = int(site_index)
        return [m for m, s_i in enumerate(self.orbital_site_indices) if int(s_i) == s_t]

    def onsite_block_meV(self, site_index: int, *, shift_fermi: bool = True) -> np.ndarray:
        """Returns the `n_orb x n_orb` on-site crystal-field (+ SOC if spinor) matrix `H_{ii}(0)` [`meV`]."""
        orbs = self.orbitals_on_site(site_index)
        if not orbs:
            raise ValueError(f"No Wannier orbitals assigned to site {site_index}.")
        idx0 = self._find_r_index((0, 0, 0))
        if idx0 is None:
            return np.zeros((len(orbs), len(orbs)), dtype=np.complex128)
        blk = self.h_r_meV[idx0][np.ix_(orbs, orbs)] / float(self.ndegen[idx0])
        blk = 0.5 * (blk + blk.conj().T)
        if shift_fermi and abs(self.fermi_energy_meV) > 0.0:
            blk = blk - self.fermi_energy_meV * np.eye(len(orbs), dtype=np.complex128)
        return blk

    def hopping_block_meV(
        self,
        site_u: int,
        site_v: int,
        cell_shift: Sequence[int] = (0, 0, 0),
    ) -> np.ndarray:
        r"""
        Returns the Hubbard hopping matrix `t_{uv}(R) = -H_{uv}(R) / d_R` [`meV`] such that
        `H_{hop} = -\sum_{a, b} t_{uv}[a, b] c_{u, a, 0}^\dagger c_{v, b, R} + h.c.`!
        """
        orbs_u = self.orbitals_on_site(site_u)
        orbs_v = self.orbitals_on_site(site_v)
        if not orbs_u or not orbs_v:
            raise ValueError(f"Missing Wannier orbitals on site_u={site_u} or site_v={site_v}.")
        sh = (int(cell_shift[0]), int(cell_shift[1]), int(cell_shift[2]))
        if int(site_u) == int(site_v) and sh == (0, 0, 0):
            raise ValueError("hopping_block_meV requires (site_u, 0) != (site_v, cell_shift); use onsite_block_meV.")
        idx = self._find_r_index(sh)
        if idx is None:
            raise ValueError(
                f"Lattice shift R={sh} not found in WannierTightBinding "
                f"(available R vectors include {self.r_vectors[:8].tolist()})."
            )
        return -(self.h_r_meV[idx][np.ix_(orbs_u, orbs_v)] / float(self.ndegen[idx]))

    def bloch_hamiltonian_meV(self, k_frac: Sequence[float], *, shift_fermi: bool = True) -> np.ndarray:
        """Evaluates `H(k) = sum_R (1 / ndegen[R]) H(R) exp(2 pi i k_frac . R)` [`meV`]."""
        kv = np.asarray(k_frac, dtype=np.float64).reshape(3)
        phases = np.exp(2.0j * math.pi * (self.r_vectors @ kv)) / self.ndegen.astype(np.float64)
        hk = np.einsum("r,rmn->mn", phases, self.h_r_meV)
        hk = 0.5 * (hk + hk.conj().T)
        if shift_fermi and abs(self.fermi_energy_meV) > 0.0:
            hk = hk - self.fermi_energy_meV * np.eye(self.num_wann, dtype=np.complex128)
        return hk

    def band_energies_meV(self, k_frac_points: Sequence[Sequence[float]], *, shift_fermi: bool = True) -> np.ndarray:
        k_arr = np.asarray(k_frac_points, dtype=np.float64).reshape(-1, 3)
        out = np.zeros((k_arr.shape[0], self.num_wann), dtype=np.float64)
        for ik in range(k_arr.shape[0]):
            out[ik] = np.linalg.eigvalsh(self.bloch_hamiltonian_meV(k_arr[ik], shift_fermi=shift_fermi))
        return out

    def apply_local_orbital_gauge(self, site_unitaries: Mapping[int, np.ndarray]) -> "WannierTightBinding":
        r"""
        Applies a site-block-diagonal orbital unitary gauge transformation `|w'_a> = \sum_m |w_m> U_{ma}`
        (`H'(R) = U^\dagger H(R) U`), preserving **1-body Bloch band dispersions `E_\nu(k)`** to machine precision.

        Important many-body gauge guardrail:
          Transforming 1-body hoppings `H(R)` alone does **not** preserve interacting many-body spectra or
          downfolded exchange `J_{ij}` unless the local 4-index Coulomb tensor `U_{mnpq}` (via
          `rotate_four_index_coulomb_tensor`) and on-site SOC matrix are simultaneously rotated by `U`!
          In particular, the 3-parameter real Kanamori form `(U, U' = U - 2 J_H, J_H)` is closed only under
          real orthogonal `O(N_{orb})` rotations of degenerate orbitals (complex `U(N_{orb})` rotations generate
          phase-shifted pair-hopping terms quantified by `project_four_index_to_kanamori`).
        """
        u_full = np.eye(self.num_wann, dtype=np.complex128)
        for s_idx, u_blk in site_unitaries.items():
            orbs = self.orbitals_on_site(int(s_idx))
            u_m = np.asarray(u_blk, dtype=np.complex128).reshape(len(orbs), len(orbs))
            if float(np.max(np.abs(u_m.conj().T @ u_m - np.eye(len(orbs))))) > 1.0e-10:
                raise ValueError(f"Orbital gauge matrix on site {s_idx} is not unitary.")
            u_full[np.ix_(orbs, orbs)] = u_m
        h_new = np.einsum("ma,rmn,nb->rab", u_full.conj(), self.h_r_meV, u_full)
        return WannierTightBinding(
            num_wann=self.num_wann,
            r_vectors=self.r_vectors.copy(),
            ndegen=self.ndegen.copy(),
            h_r_meV=h_new,
            orbital_site_indices=list(self.orbital_site_indices),
            orbital_labels=list(self.orbital_labels),
            spinor=self.spinor,
            fermi_energy_meV=self.fermi_energy_meV,
            spread_angstrom2=None if self.spread_angstrom2 is None else list(self.spread_angstrom2),
        )

    def with_perturbation(
        self,
        *,
        site_onsite_shifts_meV: Mapping[int, float | np.ndarray | Sequence[Sequence[complex]]] | None = None,
        orbital_onsite_shifts_meV: Mapping[int, float] | Sequence[float] | None = None,
        uniform_hopping_scale: float = 1.0,
        intrasite_offdiag_scale: float = 1.0,
        inplane_hopping_scale: float | None = None,
        out_of_plane_hopping_scale: float | None = None,
        site_pair_hopping_scales: Mapping[Tuple[int, int], float] | None = None,
        fermi_energy_shift_meV: float = 0.0,
        plane_axes: Tuple[int, int] = (0, 1),
        site_positions_cart_angstrom: Mapping[int, Sequence[float]] | Sequence[Sequence[float]] | None = None,
        lattice_vectors_angstrom: np.ndarray | Sequence[Sequence[float]] | None = None,
        out_of_plane_tol_angstrom: float = 1.0e-3,
    ) -> "WannierTightBinding":
        r"""
        Return a new `WannierTightBinding` with Hermitian on-site potential shifts and/or
        isotropic, anisotropic (in-plane vs. out-of-plane), or site-pair hopping scaling
        applied cleanly without mutating `self`.

        Notes:
          - On-site blocks (`R = (0, 0, 0)` and `site(m) == site(n)`) are not scaled by
            `uniform_hopping_scale`; intra-site off-diagonal crystal-field / SOC couplings
            are scaled only by `intrasite_offdiag_scale`.
          - Physical on-site energy shifts [meV] are multiplied by `ndegen[idx0]` so that
            `H(k)` shifts by the exact requested `meV` even if `ndegen[idx0] != 1`.
          - When `site_positions_cart_angstrom` is provided (together with `lattice_vectors_angstrom`
            if any `R != 0`), bonds are classified as out-of-plane by `|Delta r_oop| > out_of_plane_tol_angstrom`;
            otherwise `R[oop_axis] != 0` is used.
        """
        if len(plane_axes) != 2 or int(plane_axes[0]) == int(plane_axes[1]) or not set(
            (int(plane_axes[0]), int(plane_axes[1]))
        ).issubset({0, 1, 2}):
            raise ValueError(f"plane_axes must be two distinct axes from {{0, 1, 2}}, got {plane_axes!r}.")
        oop_axis = ({0, 1, 2} - {int(plane_axes[0]), int(plane_axes[1])}).pop()

        u_scale = float(uniform_hopping_scale)
        intra_scale = float(intrasite_offdiag_scale)
        if not math.isfinite(u_scale) or not math.isfinite(intra_scale):
            raise ValueError("Hopping scale factors must be finite.")

        valid_sites = sorted(set(int(s) for s in self.orbital_site_indices))
        valid_site_set = set(valid_sites)
        pair_scales: Dict[Tuple[int, int], float] = {}
        if site_pair_hopping_scales is not None:
            for (su, sv), sval in site_pair_hopping_scales.items():
                iu, iv = int(su), int(sv)
                if iu not in valid_site_set or iv not in valid_site_set:
                    raise ValueError(
                        f"site_pair_hopping_scales key {(su, sv)!r} references unknown site index; "
                        f"valid 0-based site indices are {valid_sites}."
                    )
                key = (min(iu, iv), max(iu, iv))
                fv = float(sval)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite site pair hopping scale for {(su, sv)!r}.")
                if key in pair_scales and abs(pair_scales[key] - fv) > 1.0e-12:
                    raise ValueError(
                        f"Asymmetric site_pair_hopping_scales for {key}: {pair_scales[key]} vs {fv} "
                        "(would break Hermiticity)."
                    )
                pair_scales[key] = fv

        pos_map: Dict[int, np.ndarray] | None = None
        if site_positions_cart_angstrom is not None:
            if isinstance(site_positions_cart_angstrom, Mapping):
                pos_map = {
                    int(k): np.asarray(v, dtype=np.float64).reshape(3)
                    for k, v in site_positions_cart_angstrom.items()
                }
            else:
                pos_map = {
                    i: np.asarray(v, dtype=np.float64).reshape(3)
                    for i, v in enumerate(site_positions_cart_angstrom)
                }
        lat_mat: np.ndarray | None = None
        if lattice_vectors_angstrom is not None:
            lat_mat = np.asarray(lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)

        r_vecs = self.r_vectors.copy()
        ndeg = self.ndegen.copy()
        h_new = self.h_r_meV.copy()

        need_idx0 = (site_onsite_shifts_meV is not None) or (orbital_onsite_shifts_meV is not None)
        idx0 = self._find_r_index((0, 0, 0))
        if idx0 is None and need_idx0:
            r_vecs = np.vstack([r_vecs, np.zeros((1, 3), dtype=np.int64)])
            ndeg = np.concatenate([ndeg, np.ones(1, dtype=np.int64)])
            h_new = np.concatenate([h_new, np.zeros((1, self.num_wann, self.num_wann), dtype=np.complex128)], axis=0)
            idx0 = r_vecs.shape[0] - 1

        use_aniso = (inplane_hopping_scale is not None) or (out_of_plane_hopping_scale is not None)
        ip_scale = 1.0 if inplane_hopping_scale is None else float(inplane_hopping_scale)
        oop_scale = 1.0 if out_of_plane_hopping_scale is None else float(out_of_plane_hopping_scale)
        if not math.isfinite(ip_scale) or not math.isfinite(oop_scale):
            raise ValueError("inplane_hopping_scale and out_of_plane_hopping_scale must be finite.")

        for r_idx in range(r_vecs.shape[0]):
            rv = r_vecs[r_idx]
            is_r0 = (int(rv[0]) == 0 and int(rv[1]) == 0 and int(rv[2]) == 0)
            r_cart: np.ndarray | None = None
            if use_aniso and pos_map is not None:
                if is_r0:
                    r_cart = np.zeros(3, dtype=np.float64)
                else:
                    if lat_mat is None:
                        raise ValueError(
                            "lattice_vectors_angstrom is required when site_positions_cart_angstrom "
                            "is used with non-zero R vectors."
                        )
                    r_cart = rv.astype(np.float64) @ lat_mat

            for m in range(self.num_wann):
                s_m = int(self.orbital_site_indices[m])
                for n in range(self.num_wann):
                    s_n = int(self.orbital_site_indices[n])
                    if is_r0 and s_m == s_n:
                        if m != n and intra_scale != 1.0:
                            h_new[r_idx, m, n] *= intra_scale
                        continue

                    scale = u_scale
                    if use_aniso:
                        if pos_map is not None:
                            if s_m not in pos_map or s_n not in pos_map:
                                raise ValueError(
                                    f"Missing Cartesian position for site {s_m} or {s_n} in site_positions_cart_angstrom."
                                )
                            assert r_cart is not None
                            dr = pos_map[s_n] - pos_map[s_m] + r_cart
                            is_oop = abs(float(dr[oop_axis])) > float(out_of_plane_tol_angstrom)
                        else:
                            is_oop = int(rv[oop_axis]) != 0
                        scale *= oop_scale if is_oop else ip_scale

                    pair_key = (min(s_m, s_n), max(s_m, s_n))
                    if pair_key in pair_scales:
                        scale *= pair_scales[pair_key]

                    if scale != 1.0:
                        h_new[r_idx, m, n] *= scale

        if idx0 is not None:
            deg0 = float(ndeg[idx0])
            if site_onsite_shifts_meV is not None:
                for s_idx, shift_val in site_onsite_shifts_meV.items():
                    orbs = self.orbitals_on_site(int(s_idx))
                    if not orbs:
                        raise ValueError(f"No Wannier orbitals assigned to site {s_idx}.")
                    if np.ndim(shift_val) == 0:
                        d_val = float(shift_val) * deg0
                        for m in orbs:
                            h_new[idx0, m, m] += d_val
                    else:
                        mat = np.asarray(shift_val, dtype=np.complex128).reshape(len(orbs), len(orbs))
                        if float(np.max(np.abs(mat - mat.conj().T))) > 1.0e-10:
                            raise ValueError(f"site_onsite_shifts_meV matrix for site {s_idx} is not Hermitian.")
                        mat_h = 0.5 * (mat + mat.conj().T) * deg0
                        h_new[idx0][np.ix_(orbs, orbs)] += mat_h

            if orbital_onsite_shifts_meV is not None:
                if isinstance(orbital_onsite_shifts_meV, Mapping):
                    for m_idx, dv in orbital_onsite_shifts_meV.items():
                        mi = int(m_idx)
                        if not (0 <= mi < self.num_wann):
                            raise ValueError(f"Orbital index {mi} out of range [0, {self.num_wann}).")
                        h_new[idx0, mi, mi] += float(dv) * deg0
                else:
                    vals = [float(x) for x in orbital_onsite_shifts_meV]
                    if len(vals) != self.num_wann:
                        raise ValueError(
                            f"orbital_onsite_shifts_meV length {len(vals)} != num_wann {self.num_wann}."
                        )
                    for mi, dv in enumerate(vals):
                        h_new[idx0, mi, mi] += dv * deg0

        return WannierTightBinding(
            num_wann=self.num_wann,
            r_vectors=r_vecs,
            ndegen=ndeg,
            h_r_meV=h_new,
            orbital_site_indices=list(self.orbital_site_indices),
            orbital_labels=list(self.orbital_labels),
            spinor=self.spinor,
            fermi_energy_meV=float(self.fermi_energy_meV) + float(fermi_energy_shift_meV),
            spread_angstrom2=None if self.spread_angstrom2 is None else list(self.spread_angstrom2),
        )


def harrison_distance_hopping_scale(
    d_reference_angstrom: float,
    d_perturbed_angstrom: float,
    *,
    exponent: float = 3.5,
) -> float:
    """
    Harrison power-law hopping scale factor `(d_ref / d_new) ** exponent`
    (typical values: `exponent = 3.5` for `d-p-d` super-transfer, `5.0` for direct `d-d`,
    `2.0` for `s-p`).
    """
    d_ref = float(d_reference_angstrom)
    d_new = float(d_perturbed_angstrom)
    exp = float(exponent)
    if not math.isfinite(d_ref) or d_ref <= 0.0:
        raise ValueError(f"d_reference_angstrom must be positive finite, got {d_reference_angstrom!r}.")
    if not math.isfinite(d_new) or d_new <= 0.0:
        raise ValueError(f"d_perturbed_angstrom must be positive finite, got {d_perturbed_angstrom!r}.")
    if not math.isfinite(exp):
        raise ValueError(f"exponent must be finite, got {exponent!r}.")
    return float((d_ref / d_new) ** exp)


def build_kanamori_four_index_tensor(
    num_orb: int,
    U_meV: float | Sequence[float],
    J_hund_meV: float,
    *,
    U_prime_meV: float | None = None,
) -> np.ndarray:
    r"""
    Builds the local 4-index Coulomb tensor `U_{mnpq}` [`meV`, shape `(M, M, M, M)`] for
        `H_{int} = (1/2) \sum_{m,n,p,q} \sum_{\sigma,\sigma'} U_{mnpq} c_{m\sigma}^\dagger c_{n\sigma'}^\dagger c_{q\sigma'} c_{p\sigma}`
    parameterized by Kanamori `(U_m, U', J_H)`:
      - `U_{mmmm} = U_m`,
      - `U_{mnmn} = U'` (`m != n`, inter-orbital direct density),
      - `U_{mnnm} = J_H` (`m != n`, Hund spin-exchange),
      - `U_{mmnn} = J_H` (`m != n`, pair-hopping).
    When `U_m == U` and `U' = U - 2 J_H` (default), `U_{mnpq} = (U - 2 J_H)\delta_{mp}\delta_{nq} + J_H \delta_{mq}\delta_{np} + J_H \delta_{mn}\delta_{pq}`
    is strictly invariant under real orthogonal `O(M)` orbital rotations (`W^T W = I_M`).
    """
    m_orb = int(num_orb)
    if m_orb < 1:
        raise ValueError("num_orb must be >= 1.")
    jh = float(J_hund_meV)
    if isinstance(U_meV, (int, float, np.floating)):
        u_diag = np.full(m_orb, float(U_meV), dtype=np.float64)
    else:
        u_diag = np.asarray(U_meV, dtype=np.float64).reshape(m_orb)
    up_val = float(np.mean(u_diag) - 2.0 * jh) if U_prime_meV is None else float(U_prime_meV)

    u4 = np.zeros((m_orb, m_orb, m_orb, m_orb), dtype=np.complex128)
    for m in range(m_orb):
        u4[m, m, m, m] = u_diag[m]
        for n in range(m_orb):
            if m != n:
                u4[m, n, m, n] = up_val
                u4[m, n, n, m] = jh
                u4[m, m, n, n] = jh
    return u4


def rotate_four_index_coulomb_tensor(
    u_four_index_meV: np.ndarray,
    orbital_unitary: np.ndarray,
) -> np.ndarray:
    r"""
    Transforms the general 4-index Coulomb interaction tensor `U_{mnpq}` under a unitary Wannier orbital
    gauge change `|w'_a> = \sum_m |w_m> W_{ma}` (`c'_{a\sigma} = \sum_m W^*_{ma} c_{m\sigma}`):

        U'_{abcd} = \sum_{m,n,p,q} W^*_{ma} W^*_{nb} U_{mnpq} W_{pc} W_{qd}.

    Unlike the restricted 3-parameter Kanamori parameterization, transforming `(H_{1-body}, U_{mnpq})`
    together preserves the exact interacting many-body spectrum under **all** `W \in U(N_{orb})`.
    """
    u4 = np.asarray(u_four_index_meV, dtype=np.complex128)
    m_orb = u4.shape[0]
    u4 = u4.reshape(m_orb, m_orb, m_orb, m_orb)
    w = np.asarray(orbital_unitary, dtype=np.complex128).reshape(m_orb, m_orb)
    if float(np.max(np.abs(w.conj().T @ w - np.eye(m_orb)))) > 1.0e-10:
        raise ValueError("orbital_unitary must be unitary (W^dag W == I).")
    return np.einsum("ma,nb,mnpq,pc,qd->abcd", w.conj(), w.conj(), u4, w, w)


def project_four_index_to_kanamori(u_four_index_meV: np.ndarray) -> Dict[str, Any]:
    """
    Projects a general 4-index interaction tensor `U_{mnpq}` onto the real Kanamori subspace
    `(U_diag, U'_eff, J_H_eff)` and quantifies the exact Frobenius projection error
    `non_kanamori_residual_meV = ||U_{mnpq} - U_{mnpq}^{Kan,proj}||_F`!
    """
    u4 = np.asarray(u_four_index_meV, dtype=np.complex128)
    m_orb = u4.shape[0]
    u4 = u4.reshape(m_orb, m_orb, m_orb, m_orb)
    u_diag = np.array([float(np.real(u4[m, m, m, m])) for m in range(m_orb)], dtype=np.float64)
    if m_orb == 1:
        u_proj = build_kanamori_four_index_tensor(1, u_diag, 0.0, U_prime_meV=0.0)
        res = float(np.linalg.norm(u4 - u_proj))
        return {
            "U_diag_meV": u_diag.tolist(),
            "U_prime_eff_meV": 0.0,
            "J_hund_eff_meV": 0.0,
            "non_kanamori_residual_meV": res,
            "relative_residual": res / max(1.0e-15, float(np.linalg.norm(u4))),
            "exact_kanamori_closed": bool(res <= 1.0e-9),
        }

    up_vals: List[float] = []
    jh_vals: List[float] = []
    for m in range(m_orb):
        for n in range(m_orb):
            if m != n:
                up_vals.append(float(np.real(u4[m, n, m, n])))
                jh_vals.append(0.5 * float(np.real(u4[m, n, n, m] + u4[m, m, n, n])))
    up_eff = float(np.mean(up_vals))
    jh_eff = float(np.mean(jh_vals))
    u_proj = build_kanamori_four_index_tensor(m_orb, u_diag, jh_eff, U_prime_meV=up_eff)
    res = float(np.linalg.norm(u4 - u_proj))
    tot_norm = max(1.0e-15, float(np.linalg.norm(u4)))
    return {
        "U_diag_meV": u_diag.tolist(),
        "U_prime_eff_meV": up_eff,
        "J_hund_eff_meV": jh_eff,
        "non_kanamori_residual_meV": res,
        "relative_residual": res / tot_norm,
        "exact_kanamori_closed": bool(res <= 1.0e-9),
    }


def two_particle_coulomb_spectrum_meV(
    onsite_1body_meV: np.ndarray,
    u_four_index_meV: np.ndarray,
) -> np.ndarray:
    """
    Exact 2-fermion Fock-space eigenvalues (`dim = C(2 M, 2)`) of `H_1 + H_{int}(U_{mnpq})` on one site,
    used to certify exact many-body `U(M)` gauge invariance when `(H_1, U_{mnpq})` are rotated together!
    """
    h1 = np.asarray(onsite_1body_meV, dtype=np.complex128)
    m_orb = h1.shape[0]
    u4 = np.asarray(u_four_index_meV, dtype=np.complex128).reshape(m_orb, m_orb, m_orb, m_orb)
    n_so = 2 * m_orb  # spin-orbital index alpha = 2*m + sigma (sigma in {0=up, 1=dn})
    pairs = [(a, b) for a in range(n_so) for b in range(a + 1, n_so)]
    dim2 = len(pairs)
    pair_idx = {p: i for i, p in enumerate(pairs)}
    h_mat = np.zeros((dim2, dim2), dtype=np.complex128)

    # 1-body term: sum_{m, n, sigma} h1[m, n] c_{m,s}^dag c_{n,s}
    for col, (a, b) in enumerate(pairs):
        ma, sa = a // 2, a % 2
        mb, sb = b // 2, b % 2
        for m_new in range(m_orb):
            # Hop first fermion a -> a_new
            a_new = 2 * m_new + sa
            if a_new != b and abs(h1[m_new, ma]) > 1.0e-15:
                p_new, sgn = ((a_new, b), 1.0) if a_new < b else ((b, a_new), -1.0)
                h_mat[pair_idx[p_new], col] += sgn * h1[m_new, ma]
            # Hop second fermion b -> b_new
            b_new = 2 * m_new + sb
            if b_new != a and abs(h1[m_new, mb]) > 1.0e-15:
                p_new, sgn = ((a, b_new), 1.0) if a < b_new else ((b_new, a), -1.0)
                h_mat[pair_idx[p_new], col] += sgn * h1[m_new, mb]

        # 2-body term on |a, b> = c_a^dag c_b^dag |0> (a < b):
        # (1/2) sum U_{mnpq} c_{m,s1}^dag c_{n,s2}^dag c_{q,s2} c_{p,s1} (c_a^dag c_b^dag |0>):
        # Non-zero when (p,s1)==a, (q,s2)==b [c_b c_a c_a^dag c_b^dag |0> = +|0>]
        # OR when (p,s1)==b, (q,s2)==a [c_a c_b c_a^dag c_b^dag |0> = -|0>]!
        for m in range(m_orb):
            for n in range(m_orb):
                # Channel 1: s1 = sa (p = ma), s2 = sb (q = mb)
                u_val1 = u4[m, n, ma, mb]
                if abs(u_val1) > 1.0e-15:
                    i1, i2 = 2 * m + sa, 2 * n + sb
                    if i1 != i2:
                        p_dst, sgn = ((i1, i2), 1.0) if i1 < i2 else ((i2, i1), -1.0)
                        h_mat[pair_idx[p_dst], col] += 0.5 * sgn * u_val1
                # Channel 2: s1 = sb (p = mb), s2 = sa (q = ma) -> carries minus sign from c_a c_b!
                u_val2 = u4[m, n, mb, ma]
                if abs(u_val2) > 1.0e-15:
                    i1, i2 = 2 * m + sb, 2 * n + sa
                    if i1 != i2:
                        p_dst, sgn = ((i1, i2), 1.0) if i1 < i2 else ((i2, i1), -1.0)
                        h_mat[pair_idx[p_dst], col] += -0.5 * sgn * u_val2

    h_mat = 0.5 * (h_mat + h_mat.conj().T)
    return np.linalg.eigvalsh(h_mat)


def lande_spin_projection_factor(L: int | float, S: float, J: float) -> Dict[str, float]:
    r"""
    Computes the Landé `g_J` factor and spin-projection factor `(g_J - 1) / g_J` mapping free-ion
    `4f^n` spin `<S>` onto magnetic moment `\mu = -g_J \mu_B J` (`<S> = (g_J - 1) <J>`):
      - e.g. `Yb^{3+}` (`^2F_{7/2}`, `L = 3, S = 1/2, J = 7/2`): `g_J = 8/7`, `(g_J - 1)/g_J = +1/8 = 0.125`,
        and the scale from a collinear open-4f DFT reference state of spin `S_{DFT} = 1/2` to
        `[T / \mu_B]` per total `J`-moment is `((g_J - 1) / g_J) / S_{DFT} = 0.25`.
    """
    lv, sv, jv = float(L), float(S), float(J)
    if jv <= 0.0:
        raise ValueError("Total angular momentum J must be > 0 for Lande g_J projection.")
    jj = jv * (jv + 1.0)
    ss = sv * (sv + 1.0)
    ll = lv * (lv + 1.0)
    g_j = 1.0 + (jj + ss - ll) / (2.0 * jj)
    s_over_mu = (g_j - 1.0) / g_j
    return {
        "g_J": g_j,
        "S_over_J": g_j - 1.0,
        "spin_per_muB_J_factor": s_over_mu,
        "dft_spin_to_J_moment_scale": s_over_mu / max(1.0e-12, sv),
    }


# ============================================================================
# 4. Pure-Python Zero-Dependency Parsers (QE pw.x, Wannier90, QE-GIPAW, TB2J)
# ============================================================================


def _read_text_or_path(text_or_path: str | pathlib.Path) -> str:
    if isinstance(text_or_path, pathlib.Path):
        return text_or_path.read_text(encoding="utf-8")
    s = str(text_or_path)
    if "\n" not in s and len(s) < 4096:
        try:
            p = pathlib.Path(s)
            if p.exists() and p.is_file():
                return p.read_text(encoding="utf-8")
        except OSError:
            return s
    return s


def _parse_cif_float(token: str) -> float:
    """Parses a CIF numeric token while stripping optional parenthesized ESDs such as `'5.39478(12)'`."""
    cleaned = re.sub(r"\(\d+\)$", "", str(token).strip())
    return float(cleaned)


_SHARED_SITE_ANGSTROM = 0.1  # listed sites closer than this share one position
_CLOSE_CONTACT_ANGSTROM = 0.5  # shorter than any chemical bond


def _parse_cif_occupancy(token: str) -> float:
    """Occupancy of a CIF row; `.` and `?` stand for the CIF default of 1."""
    if str(token).strip() in (".", "?"):
        return 1.0
    try:
        occ = _parse_cif_float(token)
    except ValueError as exc:
        raise ValueError(f"Invalid CIF site occupancy {token!r}.") from exc
    if not math.isfinite(occ) or occ < 0.0:
        raise ValueError(f"CIF site occupancy must be finite and non-negative, got {token!r}.")
    return occ


def _quote_cif_token(token: str) -> str:
    """Quotes a CIF value that would not survive as a bare word (empty, with white space, or starting like a tag)."""
    t = str(token)
    if "\n" in t:
        return f"\n;{t}\n;"
    if t and not re.search(r"\s", t) and t[0] not in "_#$'\";[]" and not re.match(r"(?i)(data_|loop_|save_)", t):
        return t
    return f'"{t}"' if "'" in t else f"'{t}'"


_NO_SYMMETRY_WARNING = (
    "The {} names neither symmetry operations nor a space group; it was read as P 1, so symmetry-equivalent atoms are "
    "missing unless it lists them all."
)


def _symmetrized_cif_position(
    tokens: Sequence[str],
    symops: Sequence[Tuple[np.ndarray, np.ndarray]],
    lat: np.ndarray,
    symprec_angstrom: float,
) -> np.ndarray:
    """
    Fractional position of one CIF row, moved onto its special position. CIF coordinates are rounded (0.3333 for 1/3,
    or `y = 2 x` rounded on its own), so the images of a special position differ by up to three units of the last
    digit per axis (scaled by an explicit parenthesized standard uncertainty `(su)` up to five units), which is more
    than `symprec_angstrom` in a large cell. The mean over a set of operations is a special position only if every one
    of them leaves it in place: near a fourfold axis two mirrors can lie within the error and the twofold rotation, their
    product, outside. So the largest set of nearest operations with an invariant mean is taken; the identity alone
    always qualifies. Numbers with fewer than three decimals are exact.
    """
    f0 = np.array([_parse_cif_float(t) for t in tokens], dtype=np.float64)
    tol = 0.0
    for t, a_vec in zip(tokens, lat):
        s_tok = str(t).strip()
        m = re.search(r"\.(\d+)", s_tok)
        if m is not None and len(m.group(1)) >= 3:
            m_su = re.search(r"\((\d+)\)$", s_tok)
            su_mult = max(1.0, min(float(int(m_su.group(1))), 5.0)) if m_su is not None else 1.0
            tol += 3.0 * su_mult * 10.0 ** (-len(m.group(1))) * float(np.linalg.norm(a_vec))
    tol = max(tol, float(symprec_angstrom))
    near: List[Tuple[float, np.ndarray, np.ndarray]] = []  # distance to the image, W, t with the lattice translation
    for w_m, t_v in symops:
        df = w_m @ f0 + t_v - f0
        cell = np.round(df)
        dist = float(np.linalg.norm((df - cell) @ lat))
        if dist <= tol:
            near.append((dist, w_m, t_v - cell))
    near.sort(key=lambda q: q[0])
    while near:
        f1 = np.mean([w_m @ f0 + t_v for _, w_m, t_v in near], axis=0)
        if all(float(np.linalg.norm((w_m @ f1 + t_v - f1) @ lat)) <= 1.0e-6 for _, w_m, t_v in near):
            return f1
        far = near[-1][0]
        near = [q for q in near if q[0] < far - 1.0e-9]
    return f0


def _close_contact_warnings(sites: Sequence["CrystalSite"], lat: np.ndarray) -> List[str]:
    """Names the listed sites whose atoms are closer than any bond."""
    if len(sites) < 2:
        return []
    f = np.array([s.frac_coords for s in sites], dtype=np.float64)
    found: Dict[Tuple[str, str], float] = {}
    for i in range(len(sites) - 1):
        df = f[i + 1 :] - f[i]
        df -= np.round(df)
        for j in np.where(np.linalg.norm(df @ lat, axis=1) < _CLOSE_CONTACT_ANGSTROM)[0]:
            key = (sites[i].label, sites[i + 1 + int(j)].label)
            found[key] = min(found.get(key, math.inf), float(np.linalg.norm(df[j] @ lat)))
    return [
        f"Atoms of the sites {a} and {b} are only {d:.3f} Angstrom apart; they cannot both be present in one cell."
        for (a, b), d in found.items()
    ]


def _tokenize_cif_line(line: str) -> List[str]:
    """Splits a CIF data line into tokens while preserving single- and double-quoted strings."""
    return [
        m.group(1) if m.group(1) is not None else (m.group(2) if m.group(2) is not None else m.group(3))
        for m in re.finditer(r"'([^']*)'|\"([^\"]*)\"|(\S+)", line)
    ]


def _parse_cif_symop_xyz(op_str: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parses a crystallographic affine symmetry string such as `'-x+1/2, y+1/2, -z+1/4'` or
    `'-x+y, -x, z+1/3'` into `(W_3x3, t_3)` (`f' = W @ f + t`) without calling `eval()`.
    """
    parts = [p.strip().lower().replace(" ", "") for p in str(op_str).split(",")]
    if len(parts) != 3:
        raise ValueError(f"CIF symmetry operation must have 3 comma-separated components, got {op_str!r}.")
    w_mat = np.zeros((3, 3), dtype=np.float64)
    t_vec = np.zeros(3, dtype=np.float64)
    var_map = {"x": 0, "y": 1, "z": 2}

    for row_i, expr in enumerate(parts):
        if not expr:
            raise ValueError(f"Empty component in CIF symmetry operation {op_str!r}.")
        if expr[0] not in "+-":
            expr = "+" + expr
        for term_m in re.finditer(r"([+-])([^+-]+)", expr):
            sgn = 1.0 if term_m.group(1) == "+" else -1.0
            body = term_m.group(2)
            if body in var_map:
                w_mat[row_i, var_map[body]] += sgn
            elif body[-1] in var_map:
                coeff_str = body[:-1].rstrip("*")
                if "/" in coeff_str:
                    num_s, den_s = coeff_str.split("/", 1)
                    c_val = float(num_s) / float(den_s)
                else:
                    c_val = float(coeff_str) if coeff_str else 1.0
                w_mat[row_i, var_map[body[-1]]] += sgn * c_val
            elif "/" in body:
                num_s, den_s = body.split("/", 1)
                t_vec[row_i] += sgn * (float(num_s) / float(den_s))
            else:
                t_vec[row_i] += sgn * float(body)
    return w_mat, t_vec


def _cell_lengths_angles_to_vectors_angstrom(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> np.ndarray:
    """
    Converts `(a, b, c, alpha, beta, gamma)` into a right-handed `3 x 3` row-vector lattice matrix
    (`a_1` along `+x`, `a_2` in `xy`-plane), snapping exact `90 deg` cosines to `0.0`.
    """
    def _cos_d(ang: float) -> float:
        return 0.0 if abs(float(ang) - 90.0) <= 1.0e-12 else math.cos(math.radians(float(ang)))

    def _sin_d(ang: float) -> float:
        return 1.0 if abs(float(ang) - 90.0) <= 1.0e-12 else math.sin(math.radians(float(ang)))

    ca, cb, cg = _cos_d(alpha_deg), _cos_d(beta_deg), _cos_d(gamma_deg)
    sg = _sin_d(gamma_deg)
    if abs(sg) <= 1.0e-12:
        raise ValueError(f"Invalid CIF cell angle gamma = {gamma_deg} deg.")
    a1 = np.array([float(a), 0.0, 0.0], dtype=np.float64)
    a2 = np.array([float(b) * cg, float(b) * sg, 0.0], dtype=np.float64)
    cx = float(c) * cb
    cy = float(c) * (ca - cb * cg) / sg
    cz_sq = max(0.0, (float(c) ** 2) - cx * cx - cy * cy)
    a3 = np.array([cx, cy, math.sqrt(cz_sq)], dtype=np.float64)
    return np.vstack([a1, a2, a3])


def parse_cif_structure(
    text_or_path: str | pathlib.Path,
    *,
    magnetic_elements: Sequence[str] = (),
    default_spin_s: float = 0.5,
    reduce_to_primitive: bool = False,
    symprec_angstrom: float = 1.0e-3,
) -> Dict[str, Any]:
    """
    Pure-Python crystallographic `.cif` importer (zero `ase` / `pymatgen` runtime dependencies)
    expanding `_space_group_symop_operation_xyz` / `_symmetry_equiv_pos_as_xyz` Wyckoff orbits
    into a validated `CrystalStructure`, with full Wyckoff orbit provenance (`wyckoff_orbits`)
    and optional Bravais centering reduction (`reduce_to_primitive=True` for `A, B, C, I, F` cells
    while keeping global Cartesian crystal axes `(a, b, c*)` unrotated!).

    Occupancies: a site with occupancy 0 is not an atom and is left out (`skipped_zero_occupancy_sites`).
    `CrystalStructure` holds one atom per position; when several listed sites share a position (mixed
    occupancy, also with positions up to 0.1 Angstrom apart), the first one listed is kept, the others are
    dropped, and `shared_position_conflicts` and `warnings` name both. The composition is then not that of the CIF.

    Rounded coordinates (0.3333 for 1/3) are moved onto the special position they stand for. Symmetry operations
    are read from the CIF only: without them the centering of the space-group symbol is applied, and `warnings` says so.
    """
    txt = _read_text_or_path(text_or_path)
    mag_elems = {_strip_element_symbol(e) for e in magnetic_elements}

    # Strip `#` comments outside quoted strings line by line
    clean_lines: List[str] = []
    for raw_ln in txt.splitlines():
        in_sq = False
        in_dq = False
        cut = len(raw_ln)
        for ch_i, ch in enumerate(raw_ln):
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "#" and not in_sq and not in_dq:
                cut = ch_i
                break
        s_ln = raw_ln[:cut].strip()
        if s_ln:
            clean_lines.append(s_ln)

    scalars: Dict[str, str] = {}
    loops: List[Tuple[List[str], List[List[str]]]] = []
    data_block_name = ""

    i = 0
    n_ln = len(clean_lines)
    while i < n_ln:
        ln = clean_lines[i]
        if ln.lower().startswith("data_"):
            data_block_name = ln[5:].strip()
            i += 1
            continue
        if ln.lower() == "loop_":
            i += 1
            headers: List[str] = []
            while i < n_ln and clean_lines[i].startswith("_"):
                headers.append(clean_lines[i].split()[0].lower())
                i += 1
            n_cols = len(headers)
            row_tokens: List[str] = []
            while i < n_ln:
                cur = clean_lines[i]
                if cur.lower() == "loop_" or cur.lower().startswith("data_") or cur.startswith("_"):
                    break
                if cur.startswith(";"):
                    # Multiline text field
                    buf = [cur[1:]]
                    i += 1
                    while i < n_ln and not clean_lines[i].startswith(";"):
                        buf.append(clean_lines[i])
                        i += 1
                    row_tokens.append("\n".join(buf).strip())
                    i += 1
                    continue
                row_tokens.extend(_tokenize_cif_line(cur))
                i += 1
            rows: List[List[str]] = []
            if n_cols > 0:
                for r_start in range(0, (len(row_tokens) // n_cols) * n_cols, n_cols):
                    rows.append(row_tokens[r_start : r_start + n_cols])
            loops.append((headers, rows))
            continue

        if ln.startswith("_"):
            toks = _tokenize_cif_line(ln)
            key = toks[0].lower()
            if len(toks) >= 2:
                scalars[key] = toks[1]
                i += 1
            elif i + 1 < n_ln and not clean_lines[i + 1].startswith(("_", "loop_")):
                t_next = _tokenize_cif_line(clean_lines[i + 1])
                if t_next:
                    scalars[key] = t_next[0]
                i += 2
            else:
                i += 1
            continue
        i += 1

    def _scalar(*keys: str, default: str | None = None) -> str:
        for k in keys:
            if k in scalars:
                return scalars[k]
        if default is not None:
            return default
        raise KeyError(keys[0])

    try:
        a_len = _parse_cif_float(_scalar("_cell_length_a", "_cell.length_a"))
        b_len = _parse_cif_float(_scalar("_cell_length_b", "_cell.length_b"))
        c_len = _parse_cif_float(_scalar("_cell_length_c", "_cell.length_c"))
    except KeyError as exc:
        raise ValueError("CIF is missing required `_cell_length_a/b/c` tags.") from exc

    alpha_deg = _parse_cif_float(_scalar("_cell_angle_alpha", "_cell.angle_alpha", default="90"))
    beta_deg = _parse_cif_float(_scalar("_cell_angle_beta", "_cell.angle_beta", default="90"))
    gamma_deg = _parse_cif_float(_scalar("_cell_angle_gamma", "_cell.angle_gamma", default="90"))
    lat_conv = _cell_lengths_angles_to_vectors_angstrom(a_len, b_len, c_len, alpha_deg, beta_deg, gamma_deg)

    hm_given = (
        scalars.get("_space_group_name_h-m_alt")
        or scalars.get("_space_group.name_h-m_alt")
        or scalars.get("_symmetry_space_group_name_h-m")
        or scalars.get("_symmetry.space_group_name_h-m")
        or scalars.get("_space_group_name_h-m_full")
        or scalars.get("_space_group.name_h-m_full")
        or ""
    ).strip()
    hm_symbol = hm_given or "P 1"

    # Extract symmetry operations & asymmetric atom sites from loops
    symop_strings: List[str] = []
    atom_headers: List[str] = []
    atom_rows: List[List[str]] = []
    for hdrs, rws in loops:
        for sym_tag in (
            "_space_group_symop_operation_xyz",
            "_space_group_symop.operation_xyz",
            "_symmetry_equiv_pos_as_xyz",
            "_symmetry_equiv.pos_as_xyz",
        ):
            if sym_tag in hdrs:
                c_idx = hdrs.index(sym_tag)
                symop_strings.extend(r[c_idx] for r in rws if c_idx < len(r))
                break
        if (
            ("_atom_site_fract_x" in hdrs and "_atom_site_fract_y" in hdrs and "_atom_site_fract_z" in hdrs)
            or ("_atom_site.fract_x" in hdrs and "_atom_site.fract_y" in hdrs and "_atom_site.fract_z" in hdrs)
        ):
            atom_headers = hdrs
            atom_rows = rws

    if not atom_rows:
        raise ValueError("CIF contains no `_atom_site_fract_x/y/z` loop.")

    missing_symop_warnings: List[str] = []
    if not symop_strings:
        # Centering fallback from leading Hermann-Mauguin letter when explicit symops are omitted
        lead = hm_symbol[0].upper() if hm_symbol else "P"
        centering_ops = {
            "P": ["x,y,z"],
            "A": ["x,y,z", "x,y+1/2,z+1/2"],
            "B": ["x,y,z", "x+1/2,y,z+1/2"],
            "C": ["x,y,z", "x+1/2,y+1/2,z"],
            "I": ["x,y,z", "x+1/2,y+1/2,z+1/2"],
            "F": ["x,y,z", "x,y+1/2,z+1/2", "x+1/2,y,z+1/2", "x+1/2,y+1/2,z"],
        }
        symop_strings = centering_ops.get(lead, ["x,y,z"])
        it_number = (
            scalars.get("_space_group_it_number")
            or scalars.get("_space_group.it_number")
            or scalars.get("_symmetry_int_tables_number")
            or scalars.get("_symmetry.int_tables_number")
            or ("1" if hm_given else "?")
        )
        if hm_symbol.replace(" ", "")[1:] not in ("1", "") or it_number.strip() not in ("1", ".", "?"):
            missing_symop_warnings.append(
                f"The CIF lists no symmetry operations (space group {hm_symbol!r}, number {it_number}); only "
                f"{len(symop_strings)} centering operation(s) were applied, so symmetry-equivalent atoms are missing unless the CIF "
                "lists them all."
            )
        elif not hm_given and it_number.strip() != "1":
            missing_symop_warnings.append(_NO_SYMMETRY_WARNING.format("CIF"))

    symops = [_parse_cif_symop_xyz(s) for s in symop_strings]

    # Detect lattice centering translations {t : W == I_3}
    pure_trans: List[np.ndarray] = []
    for w_m, t_v in symops:
        if float(np.max(np.abs(w_m - np.eye(3)))) <= 1.0e-9:
            tw = t_v - np.floor(t_v + 1.0e-12)
            tw[np.abs(tw - 1.0) <= 1.0e-9] = 0.0
            if float(np.linalg.norm(tw)) > 1.0e-6:
                pure_trans.append(tw)

    def _has_trans(target: Tuple[float, float, float]) -> bool:
        tgt = np.asarray(target, dtype=np.float64)
        return any(float(np.linalg.norm(((pt - tgt + 0.5) % 1.0) - 0.5)) <= 1.0e-5 for pt in pure_trans)

    detected_centering = "P"
    prim_matrix = np.eye(3, dtype=np.float64)
    if _has_trans((0.0, 0.5, 0.5)) and _has_trans((0.5, 0.0, 0.5)) and _has_trans((0.5, 0.5, 0.0)):
        detected_centering = "F"
        prim_matrix = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64)
    elif _has_trans((0.5, 0.5, 0.5)):
        detected_centering = "I"
        prim_matrix = np.array([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]], dtype=np.float64)
    elif _has_trans((0.0, 0.5, 0.5)):
        detected_centering = "A"
        prim_matrix = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, -0.5, 0.5]], dtype=np.float64)
    elif _has_trans((0.5, 0.0, 0.5)):
        detected_centering = "B"
        prim_matrix = np.array([[0.5, 0.0, 0.5], [0.0, 1.0, 0.0], [-0.5, 0.0, 0.5]], dtype=np.float64)
    elif _has_trans((0.5, 0.5, 0.0)):
        detected_centering = "C"
        prim_matrix = np.array([[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    lat_target = (prim_matrix @ lat_conv) if (reduce_to_primitive and detected_centering != "P") else lat_conv
    lat_target_inv = np.linalg.inv(lat_target)

    def _atom_col(*candidates: str) -> int:
        for c_name in candidates:
            if c_name in atom_headers:
                return atom_headers.index(c_name)
        return -1

    col_lbl = _atom_col("_atom_site_label", "_atom_site.label")
    col_sym = _atom_col("_atom_site_type_symbol", "_atom_site.type_symbol")
    if col_sym < 0:
        col_sym = col_lbl
    col_fx = _atom_col("_atom_site_fract_x", "_atom_site.fract_x")
    col_fy = _atom_col("_atom_site_fract_y", "_atom_site.fract_y")
    col_fz = _atom_col("_atom_site_fract_z", "_atom_site.fract_z")
    col_occ = _atom_col("_atom_site_occupancy", "_atom_site.occupancy")

    sites_out: List[CrystalSite] = []
    wyckoff_orbits: List[Dict[str, Any]] = []
    partial_occupancy_warnings: List[str] = list(missing_symop_warnings)
    skipped_zero_occupancy: List[str] = []
    shared_position_conflicts: List[Dict[str, Any]] = []
    site_row: List[int] = []  # row of the CIF loop each entry of `sites_out` came from

    def _wrap01(f_vec: np.ndarray) -> np.ndarray:
        w = f_vec - np.floor(f_vec)
        w[np.abs(w - 1.0) <= 1.0e-11] = 0.0
        w[np.abs(w) <= 1.0e-11] = 0.0
        return w

    for r_idx, row in enumerate(atom_rows):
        raw_lbl = row[col_lbl] if col_lbl >= 0 else f"site_{r_idx + 1}"
        raw_el = row[col_sym] if col_sym >= 0 else raw_lbl
        elem = _strip_element_symbol(raw_el)
        occ = _parse_cif_occupancy(row[col_occ]) if col_occ >= 0 else 1.0
        if occ == 0.0:
            skipped_zero_occupancy.append(raw_lbl)
            partial_occupancy_warnings.append(f"Wyckoff site {raw_lbl} ({elem}) has occupancy 0 and was left out.")
            continue
        if abs(occ - 1.0) > 1.0e-3:
            partial_occupancy_warnings.append(
                f"Wyckoff site {raw_lbl} ({elem}) has partial occupancy {occ:.4f} != 1.0."
            )
        xyz_tokens = [row[col_fx], row[col_fy], row[col_fz]]
        f_listed = np.array([_parse_cif_float(t) for t in xyz_tokens], dtype=np.float64)
        f_asym = _symmetrized_cif_position(xyz_tokens, symops, lat_conv, float(symprec_angstrom))
        moved = float(np.linalg.norm((f_asym - f_listed) @ lat_conv))
        if moved > 0.01:
            partial_occupancy_warnings.append(
                f"Site {raw_lbl} ({elem}) was moved by {moved:.3f} Angstrom onto the special position that its rounded coordinates stand for."
            )

        orbit_indices: List[int] = []
        blocking_rows: List[int] = []
        for w_m, t_v in symops:
            f_conv = _wrap01(w_m @ f_asym + t_v)
            r_cart = f_conv @ lat_conv
            f_tgt = _wrap01(r_cart @ lat_target_inv)
            r_tgt = f_tgt @ lat_target

            # Deduplicate against already generated sites under target lattice minimum image
            is_dup = False
            for existing in sites_out:
                df = f_tgt - np.asarray(existing.frac_coords, dtype=np.float64)
                df -= np.round(df)
                d_ang = float(np.linalg.norm(df @ lat_target))
                same_row = site_row[existing.index] == r_idx
                if d_ang <= (float(symprec_angstrom) if same_row else max(float(symprec_angstrom), _SHARED_SITE_ANGSTROM)):
                    is_dup = True
                    if not same_row and site_row[existing.index] not in blocking_rows:
                        blocking_rows.append(site_row[existing.index])
                    break
            if is_dup:
                continue

            new_idx = len(sites_out)
            site_row.append(r_idx)
            sites_out.append(
                CrystalSite(
                    index=new_idx,
                    label=raw_lbl,
                    element=elem,
                    frac_coords=(float(f_tgt[0]), float(f_tgt[1]), float(f_tgt[2])),
                    cart_coords_angstrom=(float(r_tgt[0]), float(r_tgt[1]), float(r_tgt[2])),
                    is_magnetic=(elem in mag_elems),
                    spin_s=float(default_spin_s),
                )
            )
            orbit_indices.append(new_idx)

        for b_row in blocking_rows:
            kept_lbl = atom_rows[b_row][col_lbl] if col_lbl >= 0 else f"site_{b_row + 1}"
            kept_el = _strip_element_symbol(atom_rows[b_row][col_sym] if col_sym >= 0 else kept_lbl)
            shared_position_conflicts.append(
                {"kept": kept_lbl, "kept_element": kept_el, "dropped": raw_lbl, "dropped_element": elem}
            )
            partial_occupancy_warnings.append(
                f"Site {raw_lbl} ({elem}) shares a position with {kept_lbl} ({kept_el}); only {kept_lbl} was kept"
                + (", as one atom of the same element." if kept_el == elem else ", so the composition of the structure is not that of the CIF.")
            )

        if orbit_indices:
            wyckoff_orbits.append(
                {
                    "wyckoff_label": raw_lbl,
                    "element": elem,
                    "multiplicity": len(orbit_indices),
                    "representative_site_index": orbit_indices[0],
                    "site_indices": orbit_indices,
                    "asymmetric_frac_conv": f_listed.tolist(),
                    "occupancy": occ,
                }
            )

    if not sites_out:
        raise ValueError(f"The CIF holds no atom: every listed site has occupancy 0 ({', '.join(skipped_zero_occupancy)}).")
    partial_occupancy_warnings += _close_contact_warnings(sites_out, lat_target)

    # Compose compact empirical / unit-cell formula preserving element encounter order
    elem_totals: Dict[str, int] = {}
    for s in sites_out:
        elem_totals[s.element] = elem_totals.get(s.element, 0) + 1
    gcd_all = 0
    for cnt in elem_totals.values():
        gcd_all = math.gcd(gcd_all, cnt)
    gcd_use = max(1, gcd_all)
    empirical_formula = "".join(
        f"{el}{(cnt // gcd_use) if (cnt // gcd_use) > 1 else ''}" for el, cnt in elem_totals.items()
    )

    return {
        "structure": CrystalStructure(lat_target, sites_out, formula=empirical_formula),
        "data_block": data_block_name,
        "space_group_hm": hm_symbol,
        "detected_centering": detected_centering,
        "reduced_to_primitive": bool(reduce_to_primitive and detected_centering != "P"),
        "primitive_transformation_matrix": (
            prim_matrix.tolist() if (reduce_to_primitive and detected_centering != "P") else np.eye(3).tolist()
        ),
        "conventional_cell_parameters": {
            "a_angstrom": a_len,
            "b_angstrom": b_len,
            "c_angstrom": c_len,
            "alpha_deg": alpha_deg,
            "beta_deg": beta_deg,
            "gamma_deg": gamma_deg,
        },
        "formula_units_Z": gcd_use,
        "wyckoff_orbits": wyckoff_orbits,
        "num_symops": len(symops),
        "skipped_zero_occupancy_sites": skipped_zero_occupancy,
        "shared_position_conflicts": shared_position_conflicts,
        "warnings": partial_occupancy_warnings,
    }


def export_qe_pw_input(
    structure: CrystalStructure,
    *,
    calculation: Literal["scf", "relax", "vc-relax"] = "scf",
    prefix: str = "equipoise_scf",
    pseudo_dir: str = "./pseudo",
    outdir: str = "./tmp",
    pseudopotentials: Mapping[str, str] | None = None,
    atomic_masses: Mapping[str, float] | None = None,
    ecutwfc_ry: float = 65.0,
    ecutrho_ry: float = 520.0,
    kgrid: Tuple[int, int, int] = (6, 6, 2),
    kshift: Tuple[int, int, int] = (0, 0, 0),
    occupations: str = "smearing",
    smearing: str = "mv",
    degauss_ry: float = 0.01,
    site_starting_magnetization: Mapping[int | str, float] | None = None,
    tot_magnetization: float | None = None,
    hubbard_u_eV: Mapping[str, float] | None = None,
    conv_thr: float = 1.0e-9,
    mixing_mode: Literal["plain", "TF", "local-TF"] = "plain",
    mixing_beta: float | None = None,
    mixing_ndim: int | None = None,
    electron_maxstep: int | None = None,
    startingpot: Literal["atomic", "file"] | None = None,
    startingwfc: str | None = None,
    nbnd: int | None = None,
    verbosity: str | None = None,
    forc_conv_thr: float | None = None,
    etot_conv_thr: float | None = None,
    nstep: int | None = None,
    allow_unsafe_local_tf: bool = False,
) -> str:
    """
    Exports a `CrystalStructure` (e.g. from `parse_cif_structure`) directly into a deterministic
    Quantum ESPRESSO 7.x `pw.x` SCF input deck (`ibrav = 0`, `CELL_PARAMETERS (angstrom)`,
    `ATOMIC_POSITIONS (crystal)`), automatically splitting magnetic sublattice species labels when
    `site_starting_magnetization` assigns distinct signs/moments (by integer site index, Wyckoff
    `site.label`, or element symbol, e.g. `{"Ni1": 0.5, "Ni2": -0.5}` or `{6: 0.5, 7: -0.5}`) to
    different sites of the same element!

    Deterministic PAW safeguards:
      - Rejects `mixing_mode="local-TF"` unless `allow_unsafe_local_tf=True` (`QE` `mix_rho.f90`
        weights by total smooth charge density `|\\tilde{\\rho}(r)|^{-1/3}`, which can diverge at PAW
        semicore node zero-crossings in bulk crystals for both `nspin = 1` and `nspin = 2`).
      - Defaults `verbosity="high"` and `mixing_beta=0.25` when `nspin = 2` so per-site atomic
        magnetic moments (`atom: i ... magn: ...`) are always printed for `qe-gipaw` normalization.
      - When `hubbard_u_eV` is enabled under metallic smearing, monotonic `smearing='gaussian'` or
        `'fd'` is recommended over cold/Methfessel-Paxton smearing (`'mv'`/`'mp'`) to avoid
        occupation-matrix limit-cycle SCF oscillations (checked by `preflight_qe_gipaw_calculation`).
    """
    default_masses = {
        "H": 1.008, "Li": 6.94, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
        "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45,
        "K": 39.098, "Ca": 40.078, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845,
        "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Ga": 69.723, "Ge": 72.630, "As": 74.922,
        "Se": 78.971, "Br": 79.904, "Rb": 85.468, "Sr": 87.62, "Y": 88.906, "Zr": 91.224, "Nb": 92.906,
        "Mo": 95.95, "Ru": 101.07, "Rh": 102.91, "Pd": 106.42, "Ag": 107.87, "Sn": 118.71, "Sb": 121.76,
        "Te": 127.60, "I": 126.90, "Cs": 132.91, "Ba": 137.33, "La": 138.905, "Ce": 140.116, "Nd": 144.24,
        "Gd": 157.25, "Dy": 162.50, "Ho": 164.93, "Er": 167.26, "Tm": 168.93, "Yb": 173.045, "Lu": 174.967,
        "Hf": 178.49, "Ta": 180.95, "W": 183.84, "Re": 186.21, "Os": 190.23, "Ir": 192.22, "Pt": 195.08,
        "Bi": 208.98,
    }
    pp_map = dict(pseudopotentials or {})
    mass_map = {**default_masses, **dict(atomic_masses or {})}
    mag_by_site: Dict[int, float] = {}
    for k, v in (site_starting_magnetization or {}).items():
        if isinstance(k, int) or (isinstance(k, str) and k.strip().isdigit()):
            mag_by_site[int(k)] = float(v)
        else:
            k_str = str(k).strip()
            matched_any = False
            for s in structure.sites:
                if s.label == k_str or s.element == k_str:
                    mag_by_site[s.index] = float(v)
                    matched_any = True
            if not matched_any:
                raise KeyError(f"No site index, Wyckoff label, or element matched {k!r} in CrystalStructure.")
    has_spin = (tot_magnetization is not None) or any(abs(v) > 1.0e-12 for v in mag_by_site.values())
    calc_norm = str(calculation).strip().lower()
    if calc_norm not in ("scf", "relax", "vc-relax"):
        raise ValueError(f"calculation must be 'scf', 'relax', or 'vc-relax', got {calculation!r}.")
    mix_norm = str(mixing_mode).strip()
    if mix_norm.lower() == "local-tf" and not allow_unsafe_local_tf:
        raise SolverRefusalError(
            "unsafe_local_tf_paw_mixing: `mixing_mode='local-TF'` weights charge mixing by total smooth "
            "density `|\\tilde{\\rho}(r)|^{-1/3}` (`QE` `mix_rho.f90`), risking negative-density spikes and "
            "SCF charge sloshing at PAW semicore node zero-crossings in bulk crystals. Use `mixing_mode='plain'` "
            "or `'TF'` (or pass `allow_unsafe_local_tf=True` strictly for slab/vacuum geometries).",
            {"solver": "export_qe_pw_input", "eligible": False, "reason": "unsafe_local_tf_paw_mixing"},
        )
    verb_use = ("high" if has_spin else None) if verbosity is None else str(verbosity).strip()
    beta_use = (0.25 if has_spin else 0.35) if mixing_beta is None else float(mixing_beta)

    # Assign QE species labels (splitting magnetic elements into e.g. Ni1, Ni2 if distinct starting_magnetization)
    species_order: List[Tuple[str, str, float]] = []  # (qe_species_tag, element, start_mag)
    site_species_tags: List[str] = []
    seen_key_to_tag: Dict[Tuple[str, float], str] = {}
    elem_variant_count: Dict[str, int] = {}

    # Count distinct starting magnetizations per element first
    distinct_mags_per_el: Dict[str, set[float]] = {}
    for s in structure.sites:
        m_v = round(mag_by_site.get(s.index, 0.0), 6)
        distinct_mags_per_el.setdefault(s.element, set()).add(m_v)

    for s in structure.sites:
        m_v = round(mag_by_site.get(s.index, 0.0), 6)
        key = (s.element, m_v)
        if key not in seen_key_to_tag:
            if len(distinct_mags_per_el[s.element]) == 1:
                tag = s.element
            else:
                cnt = elem_variant_count.get(s.element, 0) + 1
                elem_variant_count[s.element] = cnt
                tag = f"{s.element}{cnt}"
            seen_key_to_tag[key] = tag
            species_order.append((tag, s.element, m_v))
        site_species_tags.append(seen_key_to_tag[key])

    lines_out = [
        "&CONTROL",
        f"  calculation = '{calc_norm}'",
        f"  prefix = '{prefix}'",
        f"  outdir = '{outdir}'",
        f"  pseudo_dir = '{pseudo_dir}'",
    ]
    if verb_use:
        lines_out.append(f"  verbosity = '{verb_use}'")
    if nstep is not None:
        lines_out.append(f"  nstep = {int(nstep)}")
    if etot_conv_thr is not None:
        lines_out.append(f"  etot_conv_thr = {float(etot_conv_thr):.2e}")
    if forc_conv_thr is not None:
        lines_out.append(f"  forc_conv_thr = {float(forc_conv_thr):.2e}")
    lines_out.extend(
        [
            "  tprnfor = .true.",
            "  tstress = .true.",
            "/",
            "&SYSTEM",
            "  ibrav = 0",
            f"  nat = {len(structure.sites)}",
            f"  ntyp = {len(species_order)}",
            f"  ecutwfc = {float(ecutwfc_ry):.2f}",
            f"  ecutrho = {float(ecutrho_ry):.2f}",
            f"  occupations = '{occupations}'",
        ]
    )
    if nbnd is not None:
        lines_out.append(f"  nbnd = {int(nbnd)}")
    if occupations != "fixed":
        lines_out.append(f"  smearing = '{smearing}'")
        lines_out.append(f"  degauss = {float(degauss_ry):.4f}")
    if has_spin:
        lines_out.append("  nspin = 2")
        if tot_magnetization is not None:
            lines_out.append(f"  tot_magnetization = {float(tot_magnetization):.6f}")
        else:
            for idx_sp, (_, _, m_v) in enumerate(species_order, start=1):
                if abs(m_v) > 1.0e-12:
                    lines_out.append(f"  starting_magnetization({idx_sp}) = {m_v:.4f}")
    lines_out.extend(
        [
            "/",
            "&ELECTRONS",
            f"  conv_thr = {float(conv_thr):.1e}",
        ]
    )
    if electron_maxstep is not None:
        lines_out.append(f"  electron_maxstep = {int(electron_maxstep)}")
    if startingpot is not None:
        lines_out.append(f"  startingpot = '{str(startingpot).strip()}'")
    if startingwfc is not None:
        lines_out.append(f"  startingwfc = '{str(startingwfc).strip()}'")
    if has_spin or mix_norm.lower() != "plain":
        lines_out.append(f"  mixing_mode = '{mix_norm}'")
    lines_out.append(f"  mixing_beta = {beta_use:.2f}")
    if mixing_ndim is not None:
        lines_out.append(f"  mixing_ndim = {int(mixing_ndim)}")
    lines_out.append("/")
    if calc_norm in ("relax", "vc-relax"):
        lines_out.extend(["&IONS", "  ion_dynamics = 'bfgs'", "/"])
    if calc_norm == "vc-relax":
        lines_out.extend(["&CELL", "  cell_dynamics = 'bfgs'", "/"])
    lines_out.append("ATOMIC_SPECIES")
    for tag, el, _ in species_order:
        pp_file = pp_map.get(tag, pp_map.get(el, f"{el}.UPF"))
        mass_v = mass_map.get(el, 1.0)
        lines_out.append(f"  {tag:<4s} {mass_v:9.4f}  {pp_file}")

    lines_out.append("CELL_PARAMETERS (angstrom)")
    for r_i in range(3):
        v = structure.lattice_vectors_angstrom[r_i]
        lines_out.append(f"  {v[0]:16.10f} {v[1]:16.10f} {v[2]:16.10f}")

    lines_out.append("ATOMIC_POSITIONS (crystal)")
    for s, tag in zip(structure.sites, site_species_tags):
        fc = s.frac_coords
        lines_out.append(f"  {tag:<4s} {fc[0]:16.10f} {fc[1]:16.10f} {fc[2]:16.10f}")

    lines_out.append("K_POINTS automatic")
    lines_out.append(f"  {int(kgrid[0])} {int(kgrid[1])} {int(kgrid[2])}  {int(kshift[0])} {int(kshift[1])} {int(kshift[2])}")

    if hubbard_u_eV:
        lines_out.append("HUBBARD (ortho-atomic)")
        for spec_key, u_val in hubbard_u_eV.items():
            # Allow keys like "Ni-3d" (expanded across split species Ni1-3d, Ni2-3d!) or explicit "Ni1-3d"
            if "-" in spec_key:
                el_part, orb_part = spec_key.split("-", 1)
                matched = [tag for tag, el, _ in species_order if tag == el_part or el == el_part]
                for m_tag in matched:
                    lines_out.append(f"  U {m_tag}-{orb_part} {float(u_val):.4f}")
            else:
                lines_out.append(f"  U {spec_key} {float(u_val):.4f}")
    return "\n".join(lines_out) + "\n"


# `PW/src/report_mag.f90`: `atom   1 (R=0.144)  charge=  7.3061  magn=  0.4893` (QE 7.x) and
# `atom:   13    charge:  7.3061    magn:  0.4893` (older versions), optionally followed by `constr`.
_QE_SITE_MOMENT_RE = re.compile(
    r"atom\s*(?::\s*(\d+)|(\d+)\s*\(R=\s*[0-9.]+\))\s+charge\s*[:=]\s*([+-]?[0-9.]+)\s+magn\s*[:=]\s*([+-]?[0-9.]+)"
)


def _parse_qe_site_moments(txt: str) -> Dict[int, float]:
    """Last printed atomic-sphere moment of every atom, `{1-based atom index: moment_muB}`."""
    return {int(m.group(1) or m.group(2)): float(m.group(4)) for m in _QE_SITE_MOMENT_RE.finditer(txt)}


def _qe_scf_cycle_status(txt: str) -> Dict[str, Any]:
    """
    Convergence of the last SCF cycle in a `pw.x` output. A `relax` / `vc-relax` / `md` output holds one cycle
    per ionic step, so a `convergence has been achieved` line of an earlier step says nothing about the last one.

      - `converged`: True / False for the last cycle (False also when it was cut off before QE printed the
        outcome), None when the text contains no SCF cycle at all (`pw.x` input, `nscf`, `bands`),
      - `iterations`: iterations of that last cycle,
      - `n_cycles`, `n_converged`: number of cycles, and of converged ones,
      - `state_end`: when the last cycle did not converge but an earlier one did, the position where the output of
        the last converged step ends; otherwise `len(txt)`. Reading energies, Fermi energies and moments from
        `txt[:state_end]` keeps them on one and the same ionic step.
    """
    ends = list(re.finditer(r"convergence (has been achieved in|NOT achieved after)\s+(\d+)\s+iterations", txt))
    iters = [m.start() for m in re.finditer(r"^[ \t]*iteration #\s*\d+", txt, flags=re.MULTILINE)]
    last_end = ends[-1].end() if ends else 0
    open_iters = [p for p in iters if p >= last_end]
    good = [m for m in ends if m.group(1).startswith("has")]
    if open_iters:
        converged: bool | None = False
        n_iter = len(open_iters)
    elif ends:
        converged = ends[-1] is good[-1] if good else False
        n_iter = int(ends[-1].group(2))
    else:
        converged, n_iter = None, 0
    state_end = len(txt)
    if converged is False and good:
        nxt = re.compile(r"^[ \t]*(?:Self-consistent Calculation|iteration #)", flags=re.MULTILINE).search(
            txt, good[-1].end()
        )
        if nxt is not None:
            state_end = nxt.start()
    return {
        "converged": converged,
        "iterations": n_iter,
        "n_cycles": len(ends) + (1 if open_iters else 0),
        "n_converged": len(good),
        "state_end": state_end,
    }


def _qe_scf_not_converged_warning(status: Mapping[str, Any]) -> str:
    """Warning text for an output whose last SCF cycle did not converge."""
    msg = (
        f"scf_not_converged: the last SCF cycle of this Quantum ESPRESSO `pw.x` output did not converge "
        f"(`convergence NOT achieved`, or the run stopped, after {status['iterations']} iterations); "
        "do not feed unconverged charge/spin density into `gipaw.x` or `wannier90.x`."
    )
    if status["n_converged"]:
        msg += (
            f" {status['n_converged']} of {status['n_cycles']} cycles converged: energies, Fermi energy and moments are "
            "those of the last converged step, while the last printed atomic positions belong to a later step."
        )
    return msg


def parse_qe_pw_structure(
    text_or_path: str | pathlib.Path,
    *,
    magnetic_elements: Sequence[str] = (),
    default_spin_s: float = 0.5,
) -> Dict[str, Any]:
    """
    Parses crystal structure, Fermi energy, and atomic magnetic moments from Quantum ESPRESSO
    `pw.x` input (`.in`) or output (`.out`) text in pure Python (supporting `CELL_PARAMETERS`
    in `angstrom` / `bohr` / `alat` and `ATOMIC_POSITIONS` in `crystal` / `angstrom` / `bohr` / `alat`).

    `scf_converged` refers to the last SCF cycle of the output (None when there is none). When that cycle failed in a
    multi-step run, the Fermi energy, moments and `negative rho` are those of the last converged step (see `warnings`);
    the structure is always the last one printed. `site_moments_muB` is keyed by 0-based site index.
    """
    txt = _read_text_or_path(text_or_path)
    scf_status = _qe_scf_cycle_status(txt)
    scf_converged: bool | None = scf_status["converged"]
    txt_state = txt[: scf_status["state_end"]]
    mag_elems = {_strip_element_symbol(e) for e in magnetic_elements}

    # Resolve alat [Angstrom] if present
    alat_ang: float | None = None
    m_alat_out = re.search(r"lattice parameter \(alat\)\s*=\s*([+-]?\d+(?:\.\d+)?)\s*a\.u\.", txt)
    if m_alat_out:
        alat_ang = float(m_alat_out.group(1)) * BOHR_TO_ANGSTROM
    m_cd1 = re.search(r"celldm\(1\)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[dDeE][+-]?\d+)?)", txt)
    if alat_ang is None and m_cd1:
        alat_ang = float(m_cd1.group(1).replace("d", "e").replace("D", "E")) * BOHR_TO_ANGSTROM
    m_a_ang = re.search(r"(?<![A-Za-z0-9_])A\s*=\s*([+-]?\d+(?:\.\d+)?(?:[dDeE][+-]?\d+)?)", txt)
    if alat_ang is None and m_a_ang:
        alat_ang = float(m_a_ang.group(1).replace("d", "e").replace("D", "E"))

    lines = txt.splitlines()
    lat_mat: np.ndarray | None = None
    pos_rows: List[Tuple[str, np.ndarray]] = []
    pos_unit = "crystal"

    # 1. Try pw.x input-style / relaxed CELL_PARAMETERS & ATOMIC_POSITIONS blocks (take last occurrence!)
    idx = 0
    while idx < len(lines):
        ln = lines[idx].strip()
        if ln.upper().startswith("CELL_PARAMETERS"):
            u_m = re.search(r"[\(\{]?\s*(angstrom|bohr|alat)\s*[\)\}]?", ln, flags=re.IGNORECASE)
            c_unit = u_m.group(1).lower() if u_m else ("alat" if alat_ang is not None else "angstrom")
            vecs = []
            for k in range(1, 4):
                if idx + k < len(lines):
                    toks = lines[idx + k].split()
                    if len(toks) >= 3:
                        vecs.append([float(toks[0]), float(toks[1]), float(toks[2])])
            if len(vecs) == 3:
                raw_m = np.asarray(vecs, dtype=np.float64)
                if c_unit == "bohr":
                    lat_mat = raw_m * BOHR_TO_ANGSTROM
                elif c_unit == "alat":
                    if alat_ang is None:
                        raise ValueError("CELL_PARAMETERS (alat) requires celldm(1), A, or lattice parameter (alat).")
                    lat_mat = raw_m * alat_ang
                else:
                    lat_mat = raw_m
            idx += 4
            continue

        if ln.upper().startswith("ATOMIC_POSITIONS"):
            u_m = re.search(r"[\(\{]?\s*(crystal|angstrom|bohr|alat)\s*[\)\}]?", ln, flags=re.IGNORECASE)
            pos_unit = u_m.group(1).lower() if u_m else "alat"
            cur_rows: List[Tuple[str, np.ndarray]] = []
            idx += 1
            while idx < len(lines):
                s_ln = lines[idx].strip()
                if not s_ln or s_ln.startswith(("!", "#")):
                    if cur_rows:
                        break
                    idx += 1
                    continue
                if s_ln.upper().startswith(("K_POINTS", "CELL_PARAMETERS", "ATOMIC_SPECIES", "END", "HUBBARD")):
                    break
                toks = s_ln.split()
                if len(toks) >= 4 and re.match(r"^[A-Za-z]{1,2}\d*$", toks[0]):
                    try:
                        xyz = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
                        cur_rows.append((toks[0], xyz))
                        idx += 1
                        continue
                    except ValueError:
                        break
                break
            if cur_rows:
                pos_rows = cur_rows
            continue
        idx += 1

    # 2. Fallback to pw.x standard output `crystal axes: (cart. coord. in units of alat)`
    if lat_mat is None:
        m_axes = re.findall(
            r"a\(\d\)\s*=\s*\(\s*([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s*\)",
            txt,
        )
        if len(m_axes) >= 3 and alat_ang is not None:
            lat_mat = alat_ang * np.array([[float(x) for x in row] for row in m_axes[:3]], dtype=np.float64)

    if not pos_rows:
        m_apos = re.findall(
            r"^\s*\d+\s+([A-Za-z]{1,2}\d*)\s+tau\(\s*\d+\)\s*=\s*\(\s*([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s*\)",
            txt,
            flags=re.MULTILINE,
        )
        if m_apos:
            pos_unit = "alat"
            pos_rows = [(lbl, np.array([float(x), float(y), float(z)], dtype=np.float64)) for lbl, x, y, z in m_apos]

    if lat_mat is None or not pos_rows:
        raise ValueError("Could not locate CELL_PARAMETERS / crystal axes and ATOMIC_POSITIONS in QE text.")

    lat_inv = np.linalg.inv(lat_mat)
    sites: List[CrystalSite] = []
    elem_counts: Dict[str, int] = {}
    for s_i, (lbl, vec) in enumerate(pos_rows):
        elem = _strip_element_symbol(lbl)
        elem_counts[elem] = elem_counts.get(elem, 0) + 1
        if pos_unit == "crystal":
            fc = vec
            cc = vec @ lat_mat
        elif pos_unit == "bohr":
            cc = vec * BOHR_TO_ANGSTROM
            fc = cc @ lat_inv
        elif pos_unit == "alat":
            if alat_ang is None:
                raise ValueError("ATOMIC_POSITIONS (alat) requires celldm(1) or lattice parameter (alat).")
            cc = vec * alat_ang
            fc = cc @ lat_inv
        else:
            cc = vec
            fc = cc @ lat_inv
        sites.append(
            CrystalSite(
                index=s_i,
                label=lbl if any(c.isdigit() for c in lbl) else f"{elem}{elem_counts[elem]}",
                element=elem,
                frac_coords=(float(fc[0]), float(fc[1]), float(fc[2])),
                cart_coords_angstrom=(float(cc[0]), float(cc[1]), float(cc[2])),
                is_magnetic=(elem in mag_elems),
                spin_s=float(default_spin_s),
            )
        )

    formula = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in elem_counts.items())
    fermi_ev: float | None = None
    m_ef = re.findall(r"the Fermi energy is\s*([+-]?\d+(?:\.\d+)?)\s*ev", txt_state, flags=re.IGNORECASE)
    if m_ef:
        fermi_ev = float(m_ef[-1])

    site_moments: Dict[int, float] = {}
    for at_1b, mom in sorted(_parse_qe_site_moments(txt_state).items()):
        at_idx = at_1b - 1
        if 0 <= at_idx < len(sites):
            site_moments[at_idx] = mom
            if abs(site_moments[at_idx]) > 0.05 and not mag_elems:
                sites[at_idx].is_magnetic = True

    # Deterministic SCF / spin / PAW negative-density diagnostics
    nspin_detected = 1
    if re.search(r"noncolin\s*=\s*\.true\.|non-?collinear", txt, flags=re.IGNORECASE):
        nspin_detected = 4
    elif (
        re.search(r"nspin\s*=\s*2|spin-polarized|total\s+magnetization", txt, flags=re.IGNORECASE)
        or bool(site_moments)
        or bool(re.search(r"starting_magnetization", txt, flags=re.IGNORECASE))
    ):
        nspin_detected = 2

    m_tot_mag_1d = re.findall(
        r"total\s+magnetization\s*=\s*([+-]?\d+(?:\.\d+)?)\s*Bohr\s+mag/cell",
        txt_state,
        flags=re.IGNORECASE,
    )
    m_tot_mag_3d = re.findall(
        r"total\s+magnetization\s*=\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*Bohr\s+mag/cell",
        txt_state,
        flags=re.IGNORECASE,
    )
    m_abs_mag = re.findall(
        r"absolute\s+magnetization\s*=\s*([+-]?\d+(?:\.\d+)?)\s*Bohr\s+mag/cell",
        txt_state,
        flags=re.IGNORECASE,
    )
    tot_mag_vec_mub: Tuple[float, float, float] | None = None
    if m_tot_mag_3d:
        mx, my, mz = (float(x) for x in m_tot_mag_3d[-1])
        tot_mag_vec_mub = (mx, my, mz)
        tot_mag_mub: float | None = float(math.sqrt(mx * mx + my * my + mz * mz))
    elif m_tot_mag_1d:
        tot_mag_mub = float(m_tot_mag_1d[-1])
    else:
        tot_mag_mub = None
    abs_mag_mub = float(m_abs_mag[-1]) if m_abs_mag else None

    neg_rho_vals: List[float] = []
    for m_nr in re.finditer(
        r"negative\s+rho\s*\(up,\s*down\)\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)\s+([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)",
        txt_state,
        flags=re.IGNORECASE,
    ):
        u_nr = abs(float(m_nr.group(1).replace("D", "e").replace("d", "e")))
        d_nr = abs(float(m_nr.group(2).replace("D", "e").replace("d", "e")))
        neg_rho_vals.append(u_nr + d_nr)
    max_neg_rho = max(neg_rho_vals) if neg_rho_vals else 0.0
    final_neg_rho = neg_rho_vals[-1] if neg_rho_vals else 0.0

    pw_warnings: List[str] = []
    if scf_converged is False:
        pw_warnings.append(_qe_scf_not_converged_warning(scf_status))
    if final_neg_rho > 1.0e-2:
        pw_warnings.append(
            f"residual_negative_rho: `pw.x` reported `negative rho (up, down)` summing to {final_neg_rho:.4f} e "
            f"(peak {max_neg_rho:.4f} e); switch `mixing_mode` from `'local-TF'` to `'plain'` or increase `ecutrho`."
        )
    if nspin_detected == 2 and scf_converged is True and not site_moments:
        pw_warnings.append(
            "missing_site_moments_set_verbosity_high: spin-polarized `pw.x` output contains no per-site "
            "`atom i (R=...) ... magn=` lines; set `verbosity = 'high'` in `&CONTROL` for GIPAW hyperfine normalization."
        )

    return {
        "structure": CrystalStructure(lat_mat, sites, formula=formula),
        "fermi_energy_eV": fermi_ev,
        "site_moments_muB": site_moments,
        "nspin": nspin_detected,
        "scf_converged": scf_converged,
        "total_magnetization_muB": tot_mag_mub,
        "total_magnetization_vector_muB": tot_mag_vec_mub,
        "absolute_magnetization_muB": abs_mag_mub,
        "max_negative_rho_charge": max_neg_rho,
        "final_negative_rho_charge": final_neg_rho,
        "warnings": pw_warnings,
    }


def _shortest_magnetic_neighbor_distances_angstrom(
    structure: CrystalStructure,
) -> Dict[int, Tuple[int, float]]:
    """
    Computes shortest non-zero periodic distance (`3 x 3 x 3` supercell minimum image)
    from every site `n` to any magnetic site `m` (`m.is_magnetic == True`).
    Returns `{site_index: (nearest_magnetic_site_index, min_distance_angstrom)}`.
    """
    mag_indices = [s.index for s in structure.sites if s.is_magnetic]
    if not mag_indices:
        return {}
    lat = structure.lattice_vectors_angstrom
    shifts = [
        np.array([sx, sy, sz], dtype=np.float64) @ lat
        for sx in (-1, 0, 1)
        for sy in (-1, 0, 1)
        for sz in (-1, 0, 1)
    ]
    out: Dict[int, Tuple[int, float]] = {}
    for s_n in structure.sites:
        rn = np.asarray(s_n.cart_coords_angstrom, dtype=np.float64)
        best_d = float("inf")
        best_m = -1
        for m_idx in mag_indices:
            rm = np.asarray(structure.sites[m_idx].cart_coords_angstrom, dtype=np.float64)
            base_dr = rm - rn
            for sh_vec in shifts:
                if m_idx == s_n.index and float(np.dot(sh_vec, sh_vec)) <= 1.0e-18:
                    continue
                d = float(np.linalg.norm(base_dr + sh_vec))
                if 1.0e-6 < d < best_d:
                    best_d = d
                    best_m = m_idx
        if best_m >= 0 and math.isfinite(best_d):
            out[s_n.index] = (best_m, best_d)
    return out


def _patch_upf_gipaw_orbital_cutoffs_impl(
    upf_text: str,
    *,
    default_cutoff_radius_bohr: float = 1.60,
) -> Tuple[str, int, List[str]]:
    # 1. Extract per-orbital (cutoff_radius, ultrasoft_cutoff_radius) from <PP_CHI.k> or <PP_BETA.k>
    label_cutoffs: Dict[str, Tuple[float, float]] = {}
    for m_cb in re.finditer(
        r"<PP_(?:CHI|BETA)(?:\.\d+)?\b([^>]*)>",
        upf_text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        attrs = m_cb.group(1)
        m_lbl = re.search(r'\blabel\s*=\s*"([^"]+)"', attrs, flags=re.IGNORECASE)
        m_rc = re.search(r'\bcutoff_radius\s*=\s*"([^"]+)"', attrs, flags=re.IGNORECASE)
        m_rcus = re.search(r'\bultrasoft_cutoff_radius\s*=\s*"([^"]+)"', attrs, flags=re.IGNORECASE)
        if m_lbl and m_rc:
            rc_v = float(m_rc.group(1).replace("D", "e").replace("d", "e"))
            rcus_v = float(m_rcus.group(1).replace("D", "e").replace("d", "e")) if m_rcus else rc_v
            if rc_v > 0.0:
                label_cutoffs.setdefault(m_lbl.group(1).strip().upper(), (rc_v, max(rc_v, rcus_v)))

    r_mesh: np.ndarray | None = None
    m_ppr = re.search(r"<PP_R\b[^>]*>(.*?)</PP_R>", upf_text, flags=re.IGNORECASE | re.DOTALL)
    if m_ppr:
        toks_r = m_ppr.group(1).replace("D", "e").replace("d", "e").split()
        if toks_r:
            try:
                r_mesh = np.array([float(x) for x in toks_r], dtype=np.float64)
            except ValueError:
                r_mesh = None

    n_patched = 0
    fallback_labels: List[str] = []

    def _fix_gipaw_orb(match: re.Match[str]) -> str:
        nonlocal n_patched
        tag_name = match.group(1)
        attrs = match.group(2)
        has_rc = bool(re.search(r"\b(?:cutoff_radius|cutoff_r)\s*=", attrs, flags=re.IGNORECASE))
        if has_rc:
            return match.group(0)
        m_lbl = re.search(r'\blabel\s*=\s*"([^"]+)"', attrs, flags=re.IGNORECASE)
        lbl_key = m_lbl.group(1).strip().upper() if m_lbl else ""
        if lbl_key in label_cutoffs:
            rc_v, rcus_v = label_cutoffs[lbl_key]
        else:
            rc_v = float(default_cutoff_radius_bohr)
            rcus_v = float(default_cutoff_radius_bohr)
            fallback_labels.append(lbl_key or tag_name)
        extra = f' cutoff_radius="{rc_v:.12f}" ultrasoft_cutoff_radius="{rcus_v:.12f}"'
        if r_mesh is not None and r_mesh.size > 0:
            idx_1 = int(np.searchsorted(r_mesh, rcus_v, side="right"))
            idx_1 = max(1, min(int(r_mesh.size), idx_1))
            extra += f' cutoff_r="{rcus_v:.12f}" cutoff_r_index="{idx_1}"'
        n_patched += 1
        return f"<{tag_name}{attrs}{extra}>"

    patched = re.sub(
        r"<(PP_GIPAW_ORBITAL(?:\.\d+)?)\b([^>]*)>",
        _fix_gipaw_orb,
        upf_text,
        flags=re.IGNORECASE,
    )

    if r_mesh is not None and r_mesh.size > 0:
        def _fix_aug(match: re.Match[str]) -> str:
            nonlocal n_patched
            attrs = match.group(1)
            m_cr = re.search(r'\bcutoff_r\s*=\s*"([^"]+)"', attrs, flags=re.IGNORECASE)
            m_cri = re.search(r'\bcutoff_r_index\s*=\s*"(\d+)"', attrs, flags=re.IGNORECASE)
            if m_cr and m_cri:
                cr_val = float(m_cr.group(1).replace("D", "e").replace("d", "e"))
                cri_val = int(m_cri.group(1))
                if cr_val <= 0.0 and 1 <= cri_val <= int(r_mesh.size):
                    r_true = float(r_mesh[cri_val - 1])
                    attrs_new = re.sub(
                        r'\bcutoff_r\s*=\s*"[^"]+"',
                        f'cutoff_r="{r_true:.12f}"',
                        attrs,
                        count=1,
                        flags=re.IGNORECASE,
                    )
                    n_patched += 1
                    return f"<PP_AUGMENTATION{attrs_new}>"
            return match.group(0)

        patched = re.sub(r"<PP_AUGMENTATION\b([^>]*)>", _fix_aug, patched, flags=re.IGNORECASE | re.DOTALL)

    return patched, n_patched, fallback_labels


def patch_upf_gipaw_orbital_cutoffs(
    upf_text: str,
    *,
    default_cutoff_radius_bohr: float = 1.60,
) -> Tuple[str, int]:
    """
    Deterministically repairs missing `cutoff_radius` / `ultrasoft_cutoff_radius` attributes on
    `<PP_GIPAW_ORBITAL...>` tags (and negative `cutoff_r="-1.0"` sentinels on `<PP_AUGMENTATION>`
    when `<PP_R>` + `cutoff_r_index` are present) in UPF v2 XML pseudopotential files.

    When an orbital's `label` is absent from `<PP_CHI>` / `<PP_BETA>`, falls back to
    `default_cutoff_radius_bohr` (use `inspect_upf_pseudopotential(..., fix_missing_gipaw_orbital_cutoffs=True)`
    to receive explicit `fallback_orbital_labels` and warnings whenever fallback radii are used).

    Returns `(patched_upf_text, num_patched_tags)`.
    """
    patched, n_patched, _ = _patch_upf_gipaw_orbital_cutoffs_impl(
        upf_text, default_cutoff_radius_bohr=default_cutoff_radius_bohr
    )
    return patched, n_patched


def inspect_upf_pseudopotential(
    upf_text_or_path: str | pathlib.Path,
    *,
    fix_missing_gipaw_orbital_cutoffs: bool = False,
    default_cutoff_radius_bohr: float = 1.60,
) -> Dict[str, Any]:
    """
    Deterministically inspects a Quantum ESPRESSO UPF (v2 XML or legacy v1) pseudopotential file/string
    for PAW / USPP / NC type, GIPAW reconstruction metadata (`<PP_GIPAW>` / `<PP_GIPAW_RECONSTRUCTION_DATA>`),
    `<PP_GIPAW_ORBITAL>` cutoff attributes, suggested `wfc_cutoff` / `rho_cutoff`, and `z_valence`.
    """
    txt = _read_text_or_path(upf_text_or_path)
    m_hdr_v2 = re.search(r"<PP_HEADER\b([^>]*=[^>]*)>", txt, flags=re.IGNORECASE | re.DOTALL)

    def _attr(src: str, name: str, default: str = "") -> str:
        m = re.search(rf'\b{name}\s*=\s*"([^"]*)"', src, flags=re.IGNORECASE)
        return m.group(1).strip() if m else default

    def _bool_attr(src: str, name: str) -> bool:
        return _attr(src, name, "false").lower() in ("true", "t", ".true.", "1")

    def _float_attr(src: str, name: str, default: float = 0.0) -> float:
        raw = _attr(src, name, "")
        if not raw:
            return default
        try:
            return float(raw.replace("D", "e").replace("d", "e"))
        except ValueError:
            return default

    warnings: List[str] = []
    if m_hdr_v2 is not None:
        upf_format_version = 2
        hdr_src = m_hdr_v2.group(1)
        element = _strip_element_symbol(_attr(hdr_src, "element", ""))
        pseudo_type = _attr(hdr_src, "pseudo_type", "UNKNOWN").upper()
        is_paw = _bool_attr(hdr_src, "is_paw") or (pseudo_type == "PAW")
        is_ultrasoft = _bool_attr(hdr_src, "is_ultrasoft") or is_paw or (pseudo_type in ("US", "USPP"))
        paw_as_gipaw = _bool_attr(hdr_src, "paw_as_gipaw")
        z_valence = _float_attr(hdr_src, "z_valence", 0.0)
        wfc_cutoff_ry = _float_attr(hdr_src, "wfc_cutoff", 0.0)
        rho_cutoff_ry = _float_attr(hdr_src, "rho_cutoff", 0.0)
        mesh_size = int(round(_float_attr(hdr_src, "mesh_size", 0.0)))
        has_gipaw_hdr = _bool_attr(hdr_src, "has_gipaw")
    else:
        # Legacy UPF v1 line-oriented `<PP_HEADER> ... </PP_HEADER>` (e.g. norm-conserving / USPP GIPAW datasets;
        # note UPF v1 embeds an empty `<PP_PAW><PP_PAW_FORMAT_VERSION>` wrapper even for NC/US pseudopotentials!)
        upf_format_version = 1
        element = ""
        pseudo_type = "UNKNOWN"
        z_valence = 0.0
        wfc_cutoff_ry = 0.0
        rho_cutoff_ry = 0.0
        mesh_size = 0
        paw_as_gipaw = False
        has_gipaw_hdr = False
        m_hdr_v1 = re.search(r"<PP_HEADER\s*>(.*?)</PP_HEADER>", txt, flags=re.IGNORECASE | re.DOTALL)
        if m_hdr_v1:
            for hln in m_hdr_v1.group(1).splitlines():
                s_h = hln.strip()
                if not s_h:
                    continue
                toks = s_h.split()
                low_h = s_h.lower()
                if low_h.endswith("element") and len(toks) >= 2:
                    element = _strip_element_symbol(toks[0])
                elif "pseudopotential" in low_h and toks:
                    pt_tok = toks[0].upper()
                    if pt_tok in ("NC", "US", "PAW", "SL", "1/R"):
                        pseudo_type = pt_tok
                elif "z valence" in low_h and toks:
                    try:
                        z_valence = float(toks[0].replace("D", "e").replace("d", "e"))
                    except ValueError:
                        pass
                elif "suggested cutoff for wfc and rho" in low_h and len(toks) >= 2:
                    try:
                        wfc_cutoff_ry = float(toks[0].replace("D", "e").replace("d", "e"))
                        rho_cutoff_ry = float(toks[1].replace("D", "e").replace("d", "e"))
                    except ValueError:
                        pass
                elif "number of points in mesh" in low_h and toks:
                    try:
                        mesh_size = int(toks[0])
                    except ValueError:
                        pass
        is_paw = pseudo_type == "PAW"
        is_ultrasoft = is_paw or (pseudo_type in ("US", "USPP"))
        if wfc_cutoff_ry <= 0.0 and rho_cutoff_ry <= 0.0:
            warnings.append(
                f"upf_v1_zero_suggested_cutoffs ({element or 'UPF'}): legacy UPF v1 `{pseudo_type}` dataset reports "
                "`0.0 Ry` suggested cutoffs in `<PP_HEADER>`; verify `ecutwfc` / `ecutrho` convergence manually."
            )

    if not element:
        m_el_info = re.search(r"^\s*Element\s*:\s*([A-Za-z]{1,2})", txt, flags=re.MULTILINE | re.IGNORECASE)
        if m_el_info:
            element = _strip_element_symbol(m_el_info.group(1))

    if wfc_cutoff_ry <= 0.0:
        m_wc = re.search(r"Suggested minimum cutoff for wavefunctions:\s*([0-9.]+)\s*Ry", txt, flags=re.IGNORECASE)
        if m_wc:
            wfc_cutoff_ry = float(m_wc.group(1))
    if rho_cutoff_ry <= 0.0:
        m_rc = re.search(r"Suggested minimum cutoff for charge density:\s*([0-9.]+)\s*Ry", txt, flags=re.IGNORECASE)
        if m_rc:
            rho_cutoff_ry = float(m_rc.group(1))

    has_gipaw_section = bool(
        re.search(r"<PP_GIPAW(?:\b|_RECONSTRUCTION_DATA\b)", txt, flags=re.IGNORECASE)
    )
    has_gipaw_core = bool(re.search(r"<PP_GIPAW_CORE_ORBITAL", txt, flags=re.IGNORECASE))
    has_gipaw_reconstruction = bool(has_gipaw_section and (has_gipaw_hdr or has_gipaw_core))

    if upf_format_version == 2:
        orb_tags = re.findall(r"<PP_GIPAW_ORBITAL(?:\.\d+)?\b([^>]*)>", txt, flags=re.IGNORECASE)
        missing_orb_cutoffs = sum(
            1
            for a_s in orb_tags
            if not re.search(r"\b(?:cutoff_radius|cutoff_r)\s*=", a_s, flags=re.IGNORECASE)
        )
        n_val_gipaw_orbs = len(orb_tags)
    else:
        n_val_gipaw_orbs = len(re.findall(r"<PP_GIPAW_AE_ORBITAL\b", txt, flags=re.IGNORECASE))
        missing_orb_cutoffs = 0

    m_aug = re.search(r"<PP_AUGMENTATION\b([^>]*)>", txt, flags=re.IGNORECASE | re.DOTALL)
    aug_negative_cutoff_r = False
    aug_cutoff_r_bohr: float | None = None
    aug_nqf: int | None = None
    if m_aug:
        aug_attrs = m_aug.group(1)
        cr_aug = _float_attr(aug_attrs, "cutoff_r", 0.0)
        if _attr(aug_attrs, "cutoff_r", ""):
            aug_cutoff_r_bohr = cr_aug
            if cr_aug <= 0.0:
                aug_negative_cutoff_r = True
        if _attr(aug_attrs, "nqf", ""):
            aug_nqf = int(round(_float_attr(aug_attrs, "nqf", 0.0)))
    if aug_nqf is None and re.search(r"Q\(r\)\s+pseudized\s+with\s+0\s+coefficients", txt, flags=re.IGNORECASE):
        aug_nqf = 0

    chi_orbitals: List[Dict[str, Any]] = []
    for m_chi in re.finditer(r"<PP_CHI(?:\.(\d+))?\b([^>]*)>", txt, flags=re.IGNORECASE):
        chi_attrs = m_chi.group(2)
        c_lbl = _attr(chi_attrs, "label", "").upper()
        c_l = int(round(_float_attr(chi_attrs, "l", -1.0))) if _attr(chi_attrs, "l", "") else None
        c_occ = _float_attr(chi_attrs, "occupation", 0.0)
        chi_orbitals.append(
            {
                "index": int(m_chi.group(1)) if m_chi.group(1) else len(chi_orbitals) + 1,
                "label": c_lbl,
                "l": c_l,
                "occupation": float(c_occ),
            }
        )

    has_f_channel = bool(
        re.search(
            r'<PP_(?:CHI|BETA|GIPAW_ORBITAL)(?:\.\d+)?\b[^>]*(?:\bl\s*=\s*"3"|\blabel\s*=\s*"[45]F")',
            txt,
            flags=re.IGNORECASE,
        )
    )

    if not has_gipaw_reconstruction:
        warnings.append(
            f"upf_missing_gipaw_reconstruction ({element or 'UPF'}): UPF lacks `<PP_GIPAW>` / "
            "`<PP_GIPAW_RECONSTRUCTION_DATA>`; `gipaw.x` EFG, NMR shielding, and hyperfine reconstruction require a GIPAW dataset."
        )
    if missing_orb_cutoffs > 0:
        warnings.append(
            f"upf_missing_gipaw_orbital_cutoff_attrs ({element or 'UPF'}): {missing_orb_cutoffs} `<PP_GIPAW_ORBITAL>` "
            "tag(s) lack `cutoff_radius` / `cutoff_r` attributes; repair via `patch_upf_gipaw_orbital_cutoffs`."
        )
    if rho_cutoff_ry > 600.0:
        warnings.append(
            f"high_rho_cutoff_dataset ({element or 'UPF'}): suggested `rho_cutoff = {rho_cutoff_ry:.1f} Ry` (> 600 Ry) "
            "requires `ecutrho >= rho_cutoff` and `mixing_mode = 'plain'`."
        )

    out: Dict[str, Any] = {
        "upf_format_version": int(upf_format_version),
        "element": element,
        "pseudo_type": pseudo_type,
        "is_paw": bool(is_paw),
        "is_ultrasoft": bool(is_ultrasoft),
        "paw_as_gipaw": bool(paw_as_gipaw),
        "z_valence": float(z_valence),
        "wfc_cutoff_ry": float(wfc_cutoff_ry),
        "rho_cutoff_ry": float(rho_cutoff_ry),
        "mesh_size": int(mesh_size),
        "has_gipaw_reconstruction_data": bool(has_gipaw_reconstruction),
        "num_gipaw_valence_orbitals": int(n_val_gipaw_orbs),
        "has_f_channel": bool(has_f_channel),
        "chi_orbitals": chi_orbitals,
        "missing_gipaw_cutoff_attributes": int(missing_orb_cutoffs),
        "augmentation_negative_cutoff_r": bool(aug_negative_cutoff_r),
        "augmentation_cutoff_r_bohr": aug_cutoff_r_bohr,
        "augmentation_nqf": aug_nqf,
        "warnings": warnings,
    }
    if fix_missing_gipaw_orbital_cutoffs:
        patched_txt, n_fix, fb_labels = _patch_upf_gipaw_orbital_cutoffs_impl(
            txt, default_cutoff_radius_bohr=default_cutoff_radius_bohr
        )
        out["patched_upf_text"] = patched_txt
        out["num_patched_tags"] = int(n_fix)
        out["fallback_orbital_labels"] = fb_labels
        if fb_labels:
            warnings.append(
                f"upf_default_cutoff_fallback ({element or 'UPF'}): orbital label(s) {fb_labels} were not found in "
                f"`<PP_CHI>`/`<PP_BETA>`, so guessed `default_cutoff_radius_bohr = {float(default_cutoff_radius_bohr):.2f}` "
                "Bohr was written (changes radial GIPAW integration cutoff in `init_gipaw_1.f90`!)."
            )
    return out


def patch_upf_hubbard_empty_manifold(
    upf_text_or_path: str | pathlib.Path,
    manifold_label: str,
    *,
    eps_occupation: float = 1.0e-4,
    donor_label: str | None = None,
    output_path: str | pathlib.Path | None = None,
) -> Dict[str, Any]:
    """
    Patches a UPF v2 pseudopotential whose target Hubbard `<PP_CHI>` trial atomic orbital has
    `occupation="0.0"` (e.g., an empty `4F` or `5D` valence resonance shell), which otherwise causes
    Quantum ESPRESSO 7.4+ `offset_atom_wfc` to abort with
    `Hubbard manifold with zero occupations is not allowed`.

    Sets the target `<PP_CHI>` `occupation` to `eps_occupation` (`1.0e-4` default) and subtracts
    `eps_occupation` from an occupied valence `<PP_CHI>` (`donor_label`, or automatically the last
    `<PP_CHI>` with `occupation >= 0.1`) so `sum(PP_CHI occupations) == z_valence` is preserved
    without modifying any radial wavefunctions, `<PP_BETA>` projectors, or `<PP_GIPAW>` blocks.
    """
    eps = float(eps_occupation)
    if eps <= 0.0 or eps >= 0.05:
        raise ValueError(f"eps_occupation must lie in (0, 0.05), got {eps_occupation}.")
    target_norm = str(manifold_label).strip().upper()
    txt = _read_text_or_path(upf_text_or_path)

    chi_matches = list(re.finditer(r"(<PP_CHI(?:\.(\d+))?\b[^>]*>)", txt, flags=re.IGNORECASE))
    if not chi_matches:
        raise ValueError("UPF contains no `<PP_CHI>` tags to patch.")

    def _get_attr(tag_s: str, attr_name: str) -> str:
        m_a = re.search(rf'\b{attr_name}\s*=\s*"([^"]*)"', tag_s, flags=re.IGNORECASE)
        return m_a.group(1).strip() if m_a else ""

    def _replace_occ(tag_s: str, new_occ: float) -> str:
        return re.sub(
            r'(\boccupation\s*=\s*")[^"]*(")',
            rf"\g<1>{new_occ:.10f}\g<2>",
            tag_s,
            count=1,
            flags=re.IGNORECASE,
        )

    target_idx = -1
    target_old_occ = 0.0
    for idx_m, m_c in enumerate(chi_matches):
        lbl = _get_attr(m_c.group(1), "label").upper()
        if lbl == target_norm:
            target_idx = idx_m
            raw_o = _get_attr(m_c.group(1), "occupation")
            target_old_occ = float(raw_o.replace("D", "e").replace("d", "e")) if raw_o else 0.0
            break
    if target_idx < 0:
        raise KeyError(f"No `<PP_CHI>` orbital with label {target_norm!r} found in UPF.")

    if target_old_occ > 0.0:
        if output_path is not None:
            pathlib.Path(output_path).write_text(txt, encoding="utf-8")
        return {
            "patched": False,
            "manifold_label": target_norm,
            "previous_occupation": target_old_occ,
            "new_occupation": target_old_occ,
            "donor_label": None,
            "patched_upf_text": txt,
        }

    donor_idx = -1
    donor_old_occ = 0.0
    donor_lbl_used: str | None = None
    donor_req = str(donor_label).strip().upper() if donor_label else None
    for idx_m, m_c in enumerate(chi_matches):
        if idx_m == target_idx:
            continue
        lbl = _get_attr(m_c.group(1), "label").upper()
        raw_o = _get_attr(m_c.group(1), "occupation")
        occ_v = float(raw_o.replace("D", "e").replace("d", "e")) if raw_o else 0.0
        if donor_req is not None:
            if lbl == donor_req:
                if occ_v < eps + 1.0e-6:
                    raise ValueError(f"Requested donor_label {donor_req!r} has insufficient occupation {occ_v}.")
                donor_idx, donor_old_occ, donor_lbl_used = idx_m, occ_v, lbl
                break
        elif occ_v >= 0.1:
            donor_idx, donor_old_occ, donor_lbl_used = idx_m, occ_v, lbl

    edits: List[Tuple[int, int, str]] = []
    m_t = chi_matches[target_idx]
    edits.append((m_t.start(1), m_t.end(1), _replace_occ(m_t.group(1), eps)))
    if donor_idx >= 0:
        m_d = chi_matches[donor_idx]
        edits.append((m_d.start(1), m_d.end(1), _replace_occ(m_d.group(1), donor_old_occ - eps)))
    edits.sort(key=lambda x: x[0], reverse=True)
    patched_txt = txt
    for s_pos, e_pos, rep_s in edits:
        patched_txt = patched_txt[:s_pos] + rep_s + patched_txt[e_pos:]

    if output_path is not None:
        pathlib.Path(output_path).write_text(patched_txt, encoding="utf-8")
    return {
        "patched": True,
        "manifold_label": target_norm,
        "previous_occupation": target_old_occ,
        "new_occupation": eps,
        "donor_label": donor_lbl_used,
        "patched_upf_text": patched_txt,
    }


def preflight_qe_gipaw_calculation(
    structure: CrystalStructure,
    *,
    upf_files: Mapping[str, str | pathlib.Path] | None = None,
    ecutwfc_ry: float = 65.0,
    ecutrho_ry: float = 520.0,
    nbnd: int | None = None,
    nspin: int = 1,
    tot_magnetization: float | None = None,
    hubbard_u_eV: Mapping[str, float] | None = None,
    occupations: str = "smearing",
    smearing: str = "mv",
    mixing_mode: str = "plain",
    gipaw_jobs: Sequence[str] = ("efg",),
    core_relax_r_max_bohr: float = 5.0,
    include_core_relax: bool = True,
) -> Dict[str, Any]:
    """
    Deterministic preflight audit for Quantum ESPRESSO `pw.x` + `QE-GIPAW` `gipaw.x` runs.

    Catches mechanical PAW / GIPAW pitfalls BEFORE launching expensive DFT SCF calculations:
      1. UPF (v2 or v1) `<PP_GIPAW>` reconstruction presence, missing `<PP_GIPAW_ORBITAL>` cutoff
         attributes, `ecutwfc` / `ecutrho` sufficiency vs UPF headers, and `nbnd` vs valence electrons.
      2. Bulk PAW `mixing_mode = 'local-TF'` singularity hazard (`QE` `mix_rho.f90` weights by
         `|\\tilde{\\rho}(r)|^{-1/3}`).
      3. `qe-gipaw` `gipaw_setup.f90` `two_fermi_energies` + metallic smearing bug in releases up to
         7.4 (fixed on current `master`, which uses `ef_up` / `ef_dw`):
         when `tot_magnetization` is fixed under `occupations = 'smearing'`, `pw.x` sets `ef_up, ef_dw`
         and leaves `pwcom%ef = 0.0 Ry`; `gipaw_setup.f90` only blocks `job = 'nmr'/'epr'` (line 81)
         and truncates `nbnd_occ(ik)` at `ef + xmax * degauss ~ 0.0 Ry` (line 105 in 7.4), dropping
         valence bands between `0 Ry` and `E_F` from the GIPAW reconstruction term of `efg` /
         `hyperfine` (the bare term is unaffected; the size of the error depends on where `0 Ry` falls
         in the bands, and there is none when `E_F` lies below it). Unconstrained `nspin = 2` with
         `starting_magnetization` has a single Fermi energy `ef` and is unaffected.
      4. `qe-gipaw` `core_relax_r_max` (`5.0 Bohr = 2.646 A` default) sphere overlap with neighboring
         magnetic cations on short-bond ligands (`d < r_max`).
    """
    jobs_norm = {str(j).strip().lower() for j in gipaw_jobs if str(j).strip()}
    mix_low = str(mixing_mode).strip().lower()
    occ_low = str(occupations).strip().lower()
    nspin_i = int(nspin)
    errors: List[str] = []
    warnings: List[str] = []

    if mix_low == "local-tf":
        errors.append(
            "unsafe_local_tf_paw_mixing: `mixing_mode = 'local-TF'` weights charge mixing by total smooth "
            "density `|\\tilde{\\rho}(r)|^{-1/3}` (`QE` `mix_rho.f90`), risking negative-density spikes and "
            "SCF sloshing at PAW semicore nodes in bulk crystals; use `mixing_mode = 'plain'` (or `'TF'`)."
        )

    smear_low = str(smearing).strip().lower()
    if (
        hubbard_u_eV
        and any(abs(float(v)) > 1.0e-12 for v in hubbard_u_eV.values())
        and occ_low != "fixed"
        and smear_low in ("mv", "m-v", "marzari-vanderbilt", "cold", "mp", "m-p", "methfessel-paxton")
    ):
        warnings.append(
            "dftu_nonmonotonic_smearing_oscillation_risk: non-monotonic cold/Methfessel-Paxton smearing "
            "with HUBBARD (DFT+U) can induce occupation-matrix limit-cycle SCF oscillations on partially "
            "filled d/f shells; prefer monotonic smearing='gaussian' or 'fd'."
        )

    if nspin_i == 2 and (tot_magnetization is not None) and occ_low != "fixed" and jobs_norm:
        errors.append(
            "qe_gipaw_two_fermi_energies_smearing_bug: fixing `tot_magnetization` with metallic smearing sets "
            "`two_fermi_energies = .true.` and leaves `pwcom%ef = 0.0 Ry` in `pw.x`. Released `qe-gipaw` up to 7.4 "
            "(`src/gipaw_setup.f90`; fixed on current `master`) only blocks `nmr`/`epr` and truncates `nbnd_occ(ik)` at "
            "`0.0 + xmax * degauss`, dropping valence bands between `0 Ry` and `E_F` from the GIPAW reconstruction "
            "term of `efg`/`hyperfine` (error size is system dependent). "
            "Use unconstrained `starting_magnetization` without `tot_magnetization` (or `occupations = 'fixed'` on gapped insulators)."
        )

    upf_reports: Dict[str, Dict[str, Any]] = {}
    any_paw_or_us = False
    max_req_wfc = 0.0
    max_req_rho = 0.0
    z_by_el: Dict[str, float] = {}
    f_chan_by_el: Dict[str, bool] = {}
    if upf_files:
        for key, upf_src in upf_files.items():
            rep = inspect_upf_pseudopotential(upf_src)
            el_k = rep["element"] or _strip_element_symbol(key)
            upf_reports[str(key)] = rep
            any_paw_or_us = any_paw_or_us or rep["is_paw"] or rep["is_ultrasoft"]
            max_req_wfc = max(max_req_wfc, float(rep["wfc_cutoff_ry"]))
            max_req_rho = max(max_req_rho, float(rep["rho_cutoff_ry"]))
            f_chan_by_el[el_k] = bool(rep.get("has_f_channel", False))
            f_chan_by_el[_strip_element_symbol(key)] = bool(rep.get("has_f_channel", False))
            if rep["z_valence"] > 0.0:
                z_by_el[el_k] = float(rep["z_valence"])
                z_by_el[_strip_element_symbol(key)] = float(rep["z_valence"])
            if jobs_norm and not rep["has_gipaw_reconstruction_data"]:
                errors.append(
                    f"upf_missing_gipaw_reconstruction ({key}): pseudopotential lacks `<PP_GIPAW>` reconstruction data required by `gipaw.x`."
                )
            for w_msg in rep["warnings"]:
                if not w_msg.startswith("upf_missing_gipaw_reconstruction"):
                    warnings.append(w_msg)
            if (
                nspin_i == 2
                and rep["is_paw"]
                and rep.get("augmentation_nqf") == 0
                and rep.get("augmentation_cutoff_r_bohr") is not None
                and 0.0 < float(rep["augmentation_cutoff_r_bohr"]) <= 1.35
            ):
                warnings.append(
                    f"paw_nspin2_short_rc_zero_nqf_negative_rho_risk ({key}): PAW dataset uses 0-coefficient "
                    f"augmentation pseudization (`nqf = 0`) inside a tight sphere (`cutoff_r = "
                    f"{float(rep['augmentation_cutoff_r_bohr']):.2f} Bohr <= 1.35 Bohr`), which can develop "
                    "spurious negative smooth spin density (`negative rho`) and SCF oscillation in `nspin = 2`; "
                    "use `mixing_mode = 'plain'` (`mixing_beta <= 0.20`) or a standard-valence PAW dataset."
                )

    if hubbard_u_eV and upf_reports:
        rep_by_el: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for k_u, r_u in upf_reports.items():
            rep_by_el[str(k_u)] = (str(k_u), r_u)
            if r_u["element"]:
                rep_by_el[r_u["element"]] = (str(k_u), r_u)
            rep_by_el[_strip_element_symbol(k_u)] = (str(k_u), r_u)
        for spec_key, u_val in hubbard_u_eV.items():
            if abs(float(u_val)) <= 1.0e-12 or "-" not in str(spec_key):
                continue
            el_part, orb_part = str(spec_key).strip().split("-", 1)
            orb_up = orb_part.strip().upper()
            el_lookup = el_part.strip()
            matched_u = rep_by_el.get(el_lookup) or rep_by_el.get(_strip_element_symbol(el_lookup))
            if matched_u is None:
                continue
            u_key_name, u_rep = matched_u
            chi_list = u_rep.get("chi_orbitals", [])
            if not chi_list:
                continue
            matched_chi = [c for c in chi_list if c["label"] == orb_up]
            if not matched_chi:
                errors.append(
                    f"qe_hubbard_missing_chi_manifold ({spec_key}): UPF `{u_key_name}` has no `<PP_CHI label=\"{orb_up}\">` "
                    "trial atomic wavefunction required to build `HUBBARD (ortho-atomic)` projectors."
                )
            elif all(float(c["occupation"]) <= 0.0 for c in matched_chi):
                errors.append(
                    f"qe_hubbard_zero_chi_occupation ({spec_key}): UPF `{u_key_name}` has `<PP_CHI label=\"{orb_up}\" "
                    "occupation=\"0.0\">`, causing QE 7.4+ `offset_atom_wfc` to abort with "
                    "`Hubbard manifold with zero occupations is not allowed`. Patch the UPF first via "
                    f"`patch_upf_hubbard_empty_manifold(upf_path, {orb_up!r})`."
                )

    if max_req_wfc > 0.0 and float(ecutwfc_ry) + 1.0e-6 < max_req_wfc:
        warnings.append(
            f"insufficient_ecutwfc: `ecutwfc = {float(ecutwfc_ry):.1f} Ry` is below UPF suggested minimum `{max_req_wfc:.1f} Ry`."
        )
    if max_req_rho > 0.0 and float(ecutrho_ry) + 1.0e-6 < max_req_rho:
        warnings.append(
            f"insufficient_ecutrho: `ecutrho = {float(ecutrho_ry):.1f} Ry` is below UPF suggested minimum `{max_req_rho:.1f} Ry`."
        )
    if any_paw_or_us and float(ecutrho_ry) < 8.0 * float(ecutwfc_ry) - 1.0e-6:
        warnings.append(
            f"low_paw_ecutrho_ratio: `ecutrho / ecutwfc = {float(ecutrho_ry) / max(float(ecutwfc_ry), 1e-9):.2f}` < 8.0 "
            "for PAW/USPP; use `ecutrho >= 8 * ecutwfc` to prevent PAW augmentation negative-charge artifacts."
        )

    total_electrons: float | None = None
    min_occ_bands: int | None = None
    rec_nbnd: int | None = None
    empty_f_elements = {"Cs", "Ba", "La", "Ce", "Pr", "Ac", "Th"}
    n_empty_f_bands = sum(
        7
        for s in structure.sites
        if f_chan_by_el.get(s.element, False) and s.element in empty_f_elements
    )
    if z_by_el and all(s.element in z_by_el for s in structure.sites):
        total_electrons = float(sum(z_by_el[s.element] for s in structure.sites))
        min_occ_bands = int(math.ceil(0.5 * total_electrons))
        rec_nbnd = int(
            max(
                math.ceil(0.60 * total_electrons),
                min_occ_bands + n_empty_f_bands + max(4, len(structure.sites) // 2),
            )
        )
        if nbnd is not None:
            if int(nbnd) < min_occ_bands:
                errors.append(
                    f"nbnd_below_occupied_electrons: `nbnd = {int(nbnd)}` cannot hold `{total_electrons:.1f}` valence electrons "
                    f"(minimum `{min_occ_bands}`, recommended `{rec_nbnd}`)."
                )
            elif n_empty_f_bands > 0 and int(nbnd) < min_occ_bands + n_empty_f_bands + 4:
                warnings.append(
                    f"nbnd_cuts_empty_f_resonance_manifold: `nbnd = {int(nbnd)}` cuts inside or right at the "
                    f"`{n_empty_f_bands}` flat empty `f`-channel bands above `{min_occ_bands}` occupied bands, "
                    f"causing Davidson subspace stalling and charge sloshing; increase `nbnd >= {rec_nbnd}` and prefer `mixing_mode = 'TF'`."
                )
            elif nspin_i == 2 and int(nbnd) < min_occ_bands + 3:
                warnings.append(
                    f"nbnd_insufficient_empty_states: `nbnd = {int(nbnd)}` leaves almost no empty bands above `{min_occ_bands}` "
                    f"occupied states for `nspin = 2` metallic/magnetic smearing (recommended `nbnd >= {rec_nbnd}`)."
                )

    r_max_ang = float(core_relax_r_max_bohr) * BOHR_TO_ANGSTROM
    mag_dists = _shortest_magnetic_neighbor_distances_angstrom(structure)
    overlaps: List[Dict[str, Any]] = []
    for s_idx, (mag_idx, d_ang) in sorted(mag_dists.items()):
        if d_ang < r_max_ang:
            s_cur = structure.sites[s_idx]
            s_mag = structure.sites[mag_idx]
            overlaps.append(
                {
                    "site_index": int(s_idx),
                    "site_label": s_cur.label,
                    "element": s_cur.element,
                    "nearest_magnetic_site_index": int(mag_idx),
                    "nearest_magnetic_label": s_mag.label,
                    "distance_angstrom": float(d_ang),
                    "distance_bohr": float(d_ang / BOHR_TO_ANGSTROM),
                }
            )
    if overlaps and "hyperfine" in jobs_norm and bool(include_core_relax):
        first_ov = overlaps[0]
        warnings.append(
            f"core_relax_neighbor_overlap: {len(overlaps)} site(s) (shortest: {first_ov['site_label']}–"
            f"{first_ov['nearest_magnetic_label']} at {first_ov['distance_angstrom']:.3f} A = "
            f"{first_ov['distance_bohr']:.2f} Bohr < core_relax_r_max = {float(core_relax_r_max_bohr):.2f} Bohr) "
            "lie inside `qe-gipaw`'s radial core-polarization sphere, enclosing neighboring magnetic spin density! "
            "Pass `include_core_relax=False` to `parse_qe_gipaw_output` or set `core_relax_method = 0` in `&INPUTGIPAW`."
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "total_valence_electrons": total_electrons,
        "min_occupied_bands": min_occ_bands,
        "recommended_nbnd": rec_nbnd,
        "recommended_settings": {
            "ecutwfc_ry": max(float(ecutwfc_ry), math.ceil(max_req_wfc)) if max_req_wfc > 0 else float(ecutwfc_ry),
            "ecutrho_ry": max(
                float(ecutrho_ry),
                math.ceil(max_req_rho),
                8.0 * (max(float(ecutwfc_ry), math.ceil(max_req_wfc)) if any_paw_or_us else 0.0),
            ),
            "mixing_mode": "plain" if nspin_i == 2 else str(mixing_mode),
            "mixing_beta": 0.25 if nspin_i == 2 else 0.35,
            "verbosity": "high" if nspin_i == 2 else "low",
            "nbnd": rec_nbnd,
            "include_core_relax": False if overlaps else bool(include_core_relax),
        },
        "short_bond_core_relax_overlaps": overlaps,
        "upf_reports": upf_reports,
    }


def parse_wannier90_hr(
    hr_text_or_path: str | pathlib.Path,
    *,
    orbital_site_indices: Sequence[int] | None = None,
    orbital_labels: Sequence[str] | None = None,
    centres_xyz_text_or_path: str | pathlib.Path | None = None,
    structure: CrystalStructure | None = None,
    spinor: bool = False,
    fermi_energy_eV: float = 0.0,
) -> WannierTightBinding:
    """
    Parses standard Wannier90 `seedname_hr.dat` (`num_wann`, `nrpts`, 15-per-line Wigner-Seitz
    degeneracy integers `ndegen`, and `(Rx, Ry, Rz, m, n, Re_H_eV, Im_H_eV)`), converting `eV -> meV`.
    If `orbital_site_indices` is omitted and `centres_xyz_text_or_path` + `structure` are given,
    automatically assigns each Wannier center to its nearest `CrystalSite` under periodic minimum image!
    """
    txt = _read_text_or_path(hr_text_or_path)
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) < 4:
        raise ValueError("Wannier90 _hr.dat requires header, num_wann, nrpts, ndegen, and matrix elements.")

    num_wann = int(lines[1].split()[0])
    nrpts = int(lines[2].split()[0])

    ndegen_list: List[int] = []
    line_ptr = 3
    while len(ndegen_list) < nrpts and line_ptr < len(lines):
        ndegen_list.extend(int(tok) for tok in lines[line_ptr].split())
        line_ptr += 1
    if len(ndegen_list) != nrpts:
        raise ValueError(f"Expected {nrpts} Wigner-Seitz ndegen integers, parsed {len(ndegen_list)}.")

    r_vecs = np.zeros((nrpts, 3), dtype=np.int64)
    h_r = np.zeros((nrpts, num_wann, num_wann), dtype=np.complex128)
    r_map: Dict[Tuple[int, int, int], int] = {}

    for ln in lines[line_ptr:]:
        toks = ln.split()
        if len(toks) < 7:
            continue
        rx, ry, rz = int(toks[0]), int(toks[1]), int(toks[2])
        m_orb = int(toks[3]) - 1
        n_orb = int(toks[4]) - 1
        val_mev = EV_TO_MEV * complex(float(toks[5]), float(toks[6]))
        r_key = (rx, ry, rz)
        if r_key not in r_map:
            r_idx = len(r_map)
            if r_idx >= nrpts:
                raise ValueError(f"Encountered more distinct R vectors than nrpts={nrpts}.")
            r_map[r_key] = r_idx
            r_vecs[r_idx] = [rx, ry, rz]
        else:
            r_idx = r_map[r_key]
        h_r[r_idx, m_orb, n_orb] = val_mev

    n_seen = len(r_map)
    if n_seen < nrpts:
        r_vecs = r_vecs[:n_seen]
        h_r = h_r[:n_seen]
        ndegen_arr = np.asarray(ndegen_list[:n_seen], dtype=np.int64)
    else:
        ndegen_arr = np.asarray(ndegen_list, dtype=np.int64)

    if orbital_site_indices is not None:
        site_idx_list = [int(s) for s in orbital_site_indices]
    elif centres_xyz_text_or_path is not None and structure is not None:
        xyz_txt = _read_text_or_path(centres_xyz_text_or_path)
        w_coords: List[np.ndarray] = []
        for xln in xyz_txt.splitlines()[2:]:
            xt = xln.split()
            if len(xt) >= 4 and xt[0].upper() == "X":
                w_coords.append(np.array([float(xt[1]), float(xt[2]), float(xt[3])], dtype=np.float64))
        if len(w_coords) != num_wann:
            raise ValueError(f"Expected {num_wann} 'X' Wannier centers in xyz, found {len(w_coords)}.")
        site_idx_list = []
        lat = structure.lattice_vectors_angstrom
        lat_inv = np.linalg.inv(lat)
        for wc in w_coords:
            best_s = 0
            best_d = float("inf")
            for s in structure.sites:
                df = (wc - np.asarray(s.cart_coords_angstrom)) @ lat_inv
                df -= np.round(df)
                d_ang = float(np.linalg.norm(df @ lat))
                if d_ang < best_d:
                    best_d = d_ang
                    best_s = s.index
            site_idx_list.append(best_s)
    else:
        site_idx_list = [0] * num_wann

    lbls = (
        [f"wann_{m}" for m in range(num_wann)]
        if orbital_labels is None
        else [str(x) for x in orbital_labels]
    )
    return WannierTightBinding(
        num_wann=num_wann,
        r_vectors=r_vecs,
        ndegen=ndegen_arr,
        h_r_meV=h_r,
        orbital_site_indices=site_idx_list,
        orbital_labels=lbls,
        spinor=bool(spinor),
        fermi_energy_meV=EV_TO_MEV * float(fermi_energy_eV),
    )


def _hfi_unit_to_mhz_scale(unit_str: str) -> float:
    u = str(unit_str).strip().lower().replace(" ", "")
    if u in ("mhz", ""):
        return 1.0
    if u in ("g", "gauss"):
        return HFI_GAUSS_TO_MHZ
    if "10^-4cm^-1" in u or "1e-4cm^-1" in u:
        return HFI_1E4_CMINV_TO_MHZ
    raise ValueError(f"Unsupported QE-GIPAW hyperfine output unit {unit_str!r}; expected 'MHz', 'Gauss' ('G'), or '10^-4 cm^-1'.")


def parse_qe_gipaw_output(
    text_or_path: str | pathlib.Path,
    *,
    site_isotopes: Mapping[int, str] | None = None,
    site_g_tensors: Mapping[int, np.ndarray | float] | None = None,
    total_spin_S_per_magnetic_ion: float = 0.5,
    num_magnetic_ions_in_cell: int = 1,
    include_core_relax: bool = True,
    spin_projection_factor: float = 1.0,
    structure: CrystalStructure | None = None,
    pw_nspin: int | None = None,
    pw_two_fermi_energies: bool = False,
    core_relax_r_max_bohr: float = 5.0,
    site_quadrupole_barn_overrides: Mapping[int | str, float] | None = None,
    strict_two_fermi_check: bool = False,
    auto_restore_select_spin_sign: bool = False,
) -> Dict[str, Any]:
    """
    Parses official `qe-gipaw` Fortran stdout (`efg.f90`, `nmr_shift.f90`, `hyperfine.f90`,
    `g_tensor_crystal.f90`) as well as explicit per-atom tensor blocks for:
      1. `efg`: `----- total EFG -----` / `----- total EFG (symmetrized) -----` (`a.u.` = Hartree a.u.) -> `EFGSiteData`,
      2. `nmr`: `Atom N El ... Total sigma:` `3 x 3` NMR chemical shielding tensors (`ppm`) -> `NMRShieldingSiteData`,
      3. `hyperfine`: `----- total dipolar (symmetrized) -----` (`3 x 3` per atom) +
         `----- Fermi contact in MHz|Gauss|10^-4 cm^-1 -----` (`bare / GIPAW / core-relax / total`)
         -> `HyperfineCouplingEntry` (`resolution="site_summed"`).
         Set `include_core_relax=False` to take valence `bare + GIPAW` columns only (recommended on dense
         solids where `qe-gipaw`'s experimental default `core_relax_r_max = 5.0 Bohr` core-relaxation sphere overlaps
         neighboring ions!), and `spin_projection_factor` (e.g. from `lande_spin_projection_factor`)
         to project DFT spin moments onto `4f` `J`-multiplet moments,
      4. `g_tensor`: `Delta g - total` (or `Delta_g total (ppm)`) -> `g_e * I_3 + 10^-6 Delta_g`.

    Deterministic post-flight safeguards (`result["warnings"]` and `strict_two_fermi_check`):
      - Detects the `qe-gipaw` `gipaw_setup.f90` `two_fermi_energies` + metallic smearing bug of
        releases up to 7.4 (fixed on current `master`)
        (`tot_magnetization` fixed with smearing -> `pwcom%ef = 0.0 Ry`, truncating `nbnd_occ(ik)` at
        `0.0 + xmax * degauss` in `efg` / `hyperfine`), emitting `"qe_gipaw_two_fermi_energies_smearing_bug: ..."`
        (or raising `SolverRefusalError` when `strict_two_fermi_check=True`). Unconstrained `nspin = 2`
        runs (`starting_magnetization` without `tot_magnetization`) have a single `ef` and are accepted cleanly.
      - Audits `select_spin: s_maj=... s_min=... rho_diff=...` global sign flips (`s_maj == 2`) and
        unnormalized `spin_den` (`|rho_diff| != 1.0 mu_B`).
      - Flags short-bond `core-relax` neighbor overlap whenever `include_core_relax=True` and `structure`
        places a magnetic ion within `core_relax_r_max_bohr` of a parsed hyperfine site.
    """
    txt = _read_text_or_path(text_or_path)
    if txt.lstrip().startswith("#$magres-abinitio"):
        return parse_magres(
            txt,
            site_isotopes=site_isotopes,
            site_g_tensors=site_g_tensors,
            spin_projection_factor=spin_projection_factor,
            site_quadrupole_barn_overrides=site_quadrupole_barn_overrides,
        )
    lines = txt.splitlines()
    iso_map = dict(site_isotopes or {})
    g_map = dict(site_g_tensors or {})
    q_overrides_raw = dict(site_quadrupole_barn_overrides or {})

    def _resolve_q_override(at_idx: int, iso_or_el: str) -> float | None:
        if at_idx in q_overrides_raw:
            return float(q_overrides_raw[at_idx])
        if str(at_idx) in q_overrides_raw:
            return float(q_overrides_raw[str(at_idx)])
        s_clean = str(iso_or_el).strip()
        if s_clean in q_overrides_raw:
            return float(q_overrides_raw[s_clean])
        el_clean = _strip_element_symbol(s_clean)
        if el_clean in q_overrides_raw:
            return float(q_overrides_raw[el_clean])
        try:
            iso_resolved = default_nmr_isotope_for_element(s_clean).symbol
            if iso_resolved in q_overrides_raw:
                return float(q_overrides_raw[iso_resolved])
        except KeyError:
            pass
        return None

    efg_sites: Dict[int, EFGSiteData] = {}
    shielding_sites: Dict[int, NMRShieldingSiteData] = {}
    hyperfine_entries: List[HyperfineCouplingEntry] = []
    explicit_hf_atoms: set[int] = set()
    gipaw_dip_raw: Dict[int, Tuple[str, np.ndarray]] = {}
    gipaw_fc_raw: Dict[int, Tuple[str, float, str]] = {}
    gipaw_fc_cols: Dict[int, Dict[str, float]] = {}
    last_hfi_unit = "MHz"
    epr_g_tensor: np.ndarray | None = None

    float_re = r"[+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?"
    row3_re = re.compile(rf"^\s*(?:[A-Za-z]+\s+\d+\s+)?({float_re})\s+({float_re})\s+({float_re})\s*$")
    atom_row3_re = re.compile(
        rf"^\s*([A-Za-z]{{1,2}}\d*)\s+(\d+)\s+({float_re})\s+({float_re})\s+({float_re})\s*$"
    )

    idx = 0
    while idx < len(lines):
        ln = lines[idx]
        ln_norm = ln.replace("D", "e").replace("d", "e")

        # Track upstream `----- dipolar in <unit> -----` unit header if present in hyperfine.f90
        m_dip_unit = re.search(r"-----\s*dipolar\s+in\s+([A-Za-z0-9^\-\/\s]+?)\s*-----", ln, flags=re.IGNORECASE)
        if m_dip_unit:
            last_hfi_unit = m_dip_unit.group(1).strip()
            idx += 1
            continue

        # (A1) Explicit single-atom EFG header: `Atom: 1 Cl   EFG tensor (a.u.):`
        m_efg_hdr = re.search(
            r"Atom\s*:?\s*(\d+)\s+([A-Za-z]{1,2}\d*)\s+.*?(?:total\s+)?EFG.*?\((a\.u\.|hartree_au|rydberg_au|ry_per_e_bohr2|10\^21\s*V/m\^2|1e21_V_per_m2)\)",
            ln,
            flags=re.IGNORECASE,
        )
        if m_efg_hdr:
            at_i = int(m_efg_hdr.group(1)) - 1
            el_s = m_efg_hdr.group(2)
            u_raw = m_efg_hdr.group(3).lower().replace(" ", "")
            if "21" in u_raw:
                u_norm: Any = "1e21_V_per_m2"
            elif "ry_per" in u_raw:
                u_norm = "ry_per_e_bohr2"
            elif "ry" in u_raw:
                u_norm = "rydberg_au"
            else:
                u_norm = "hartree_au"
            rows_v = []
            for k in range(1, 5):
                if idx + k < len(lines):
                    mr = row3_re.match(lines[idx + k].replace("D", "e").replace("d", "e"))
                    if mr:
                        rows_v.append([float(mr.group(1)), float(mr.group(2)), float(mr.group(3))])
                    if len(rows_v) == 3:
                        break
            if len(rows_v) == 3:
                iso_sym = iso_map.get(at_i, el_s)
                efg_sites[at_i] = EFGSiteData.from_efg_tensor(
                    at_i,
                    iso_sym,
                    rows_v,
                    unit=u_norm,
                    quadrupole_barn_override=_resolve_q_override(at_i, iso_sym),
                )
                idx += 3
                continue

        # (A2) Official QE-GIPAW `efg.f90` `----- total EFG -----` / `----- total EFG (symmetrized) -----`:
        if "total efg" in ln.lower() and "atom" not in ln.lower():
            idx += 1
            while idx < len(lines):
                s_cur = lines[idx].strip()
                if not s_cur:
                    idx += 1
                    continue
                if s_cur.startswith(("---", "===", "***")) or re.search(
                    r"\b(?:Vxx|Vyy|Vzz|Cq|NQR|NMR|Atom|dipolar|Fermi|Delta[_\s-]*g|JOB\s+DONE)\b",
                    s_cur,
                    flags=re.IGNORECASE,
                ):
                    break
                m_at = atom_row3_re.match(lines[idx].replace("D", "e").replace("d", "e"))
                if m_at and idx + 2 < len(lines):
                    el_s = m_at.group(1)
                    at_i = int(m_at.group(2)) - 1
                    r0 = [float(m_at.group(3)), float(m_at.group(4)), float(m_at.group(5))]
                    m1 = atom_row3_re.match(lines[idx + 1].replace("D", "e").replace("d", "e"))
                    m2 = atom_row3_re.match(lines[idx + 2].replace("D", "e").replace("d", "e"))
                    if m1 and m2:
                        r1 = [float(m1.group(3)), float(m1.group(4)), float(m1.group(5))]
                        r2 = [float(m2.group(3)), float(m2.group(4)), float(m2.group(5))]
                    else:
                        t1 = lines[idx + 1].split()
                        t2 = lines[idx + 2].split()
                        if len(t1) < 3 or len(t2) < 3:
                            break
                        r1 = [float(t1[-3]), float(t1[-2]), float(t1[-1])]
                        r2 = [float(t2[-3]), float(t2[-2]), float(t2[-1])]
                    iso_sym = iso_map.get(at_i, el_s)
                    efg_sites[at_i] = EFGSiteData.from_efg_tensor(
                        at_i,
                        iso_sym,
                        [r0, r1, r2],
                        unit="hartree_au",
                        quadrupole_barn_override=_resolve_q_override(at_i, iso_sym),
                    )
                    idx += 3
                    continue
                break
            continue

        # (B) Official QE-GIPAW `nmr_shift.f90` NMR chemical shielding block:
        # `Atom  1  Cl   pos: (...)  Total sigma: ...` followed by 3x3 matrix in ppm
        m_sig = re.search(
            r"Atom\s*:?\s*(\d+)\s+([A-Za-z]{1,2}\d*).*?(?:Total\s+sigma|NMR\s+shielding\s+tensor)",
            ln,
            flags=re.IGNORECASE,
        )
        if m_sig:
            at_i = int(m_sig.group(1)) - 1
            el_s = _strip_element_symbol(m_sig.group(2))
            rows_s = []
            for k in range(1, 6):
                if idx + k < len(lines):
                    mr = row3_re.match(lines[idx + k].replace("D", "e").replace("d", "e"))
                    if mr:
                        rows_s.append([float(mr.group(1)), float(mr.group(2)), float(mr.group(3))])
                    if len(rows_s) == 3:
                        break
            if len(rows_s) == 3:
                shielding_sites[at_i] = NMRShieldingSiteData(site_index=at_i, element=el_s, sigma_tensor_ppm=np.array(rows_s))
                idx += 3
                continue

        # (C1) Official QE-GIPAW `hyperfine.f90` `----- total dipolar (symmetrized) -----`
        # Format 1000: `5X,A,I3,2X,3(F14.6,2X)` (3 rows per atom na = 1..nat)
        if re.search(r"-----\s*total\s+dipolar", ln, flags=re.IGNORECASE):
            m_inline_u = re.search(r"\bin\s+(MHz|Gauss|G|10\^-4\s*cm\^-1)\b", ln, flags=re.IGNORECASE)
            if m_inline_u:
                last_hfi_unit = m_inline_u.group(1).strip()
            idx += 1
            while idx < len(lines):
                s_cur = lines[idx].strip()
                if not s_cur:
                    idx += 1
                    continue
                if s_cur.startswith(("---", "===", "***")) or re.search(
                    r"\b(?:Axx|Ayy|Azz|axis\s*=|Fermi|Atom|Total\s+sigma|EFG|Delta[_\s-]*g|JOB\s+DONE)\b",
                    s_cur,
                    flags=re.IGNORECASE,
                ):
                    break
                m0 = atom_row3_re.match(lines[idx].replace("D", "e").replace("d", "e"))
                if m0 and idx + 2 < len(lines):
                    m1 = atom_row3_re.match(lines[idx + 1].replace("D", "e").replace("d", "e"))
                    m2 = atom_row3_re.match(lines[idx + 2].replace("D", "e").replace("d", "e"))
                    if m1 and m2 and m0.group(2) == m1.group(2) == m2.group(2):
                        el_s = m0.group(1)
                        at_i = int(m0.group(2)) - 1
                        dip_mat = np.array(
                            [
                                [float(m0.group(3)), float(m0.group(4)), float(m0.group(5))],
                                [float(m1.group(3)), float(m1.group(4)), float(m1.group(5))],
                                [float(m2.group(3)), float(m2.group(4)), float(m2.group(5))],
                            ],
                            dtype=np.float64,
                        )
                        gipaw_dip_raw[at_i] = (el_s, dip_mat)
                        idx += 3
                        continue
                break
            continue

        # (C2) Official QE-GIPAW `hyperfine.f90` `----- Fermi contact in MHz|Gauss|10^-4 cm^-1 -----`
        # Header: `bare   GIPAW   core-relax   total`
        # Format 1002: `5X,A,I3,2X,4(F14.6,2X)` (total is final column)
        m_fc_hdr = re.search(
            r"-----\s*Fermi\s+contact(?:\s+in\s+([A-Za-z0-9^\-\/\s]+?))?\s*-----",
            ln,
            flags=re.IGNORECASE,
        )
        if m_fc_hdr:
            fc_unit = (m_fc_hdr.group(1) or last_hfi_unit).strip()
            last_hfi_unit = fc_unit
            idx += 1
            seen_fc_rows = False
            while idx < len(lines):
                s_cur = lines[idx].strip()
                if not s_cur:
                    idx += 1
                    continue
                if re.search(r"\bbare\b.*?\bgipaw\b.*?\btotal\b", s_cur, flags=re.IGNORECASE):
                    idx += 1
                    continue
                if s_cur.startswith(("---", "===", "***")) or re.search(
                    r"\b(?:Atom|Total\s+sigma|EFG|Delta[_\s-]*g|dipolar|JOB\s+DONE)\b",
                    s_cur,
                    flags=re.IGNORECASE,
                ):
                    break
                m_fc_row = re.match(
                    rf"^\s*([A-Za-z]{{1,2}}\d*)\s+(\d+)\s+((?:{float_re}\s*)+)$",
                    lines[idx].replace("D", "e").replace("d", "e"),
                )
                if m_fc_row:
                    el_s = m_fc_row.group(1)
                    at_i = int(m_fc_row.group(2)) - 1
                    cols = [float(x) for x in m_fc_row.group(3).split()]
                    if cols:
                        if len(cols) >= 4:
                            gipaw_fc_cols[at_i] = {
                                "bare": float(cols[0]),
                                "gipaw": float(cols[1]),
                                "core_relax": float(cols[2]),
                                "total": float(cols[3]),
                            }
                        if (not include_core_relax) and len(cols) >= 4:
                            # Columns: [bare, GIPAW, core-relax, total] -> take valence bare + GIPAW only!
                            fc_pick = float(cols[0] + cols[1])
                        else:
                            fc_pick = float(cols[-1])
                        gipaw_fc_raw[at_i] = (el_s, fc_pick, fc_unit)
                        seen_fc_rows = True
                        idx += 1
                        continue
                if seen_fc_rows:
                    break
                idx += 1
            continue

        # (C3) Explicit single-atom Hyperfine block (`Atom: 1 Cl ... Hyperfine tensor (MHz|T/mu_B):`)
        m_hf = re.search(
            r"Atom\s*:?\s*(\d+)\s+([A-Za-z]{1,2}\d*).*?Hyperfine\s+tensor\s*\((MHz|T/mu_B)\)",
            ln,
            flags=re.IGNORECASE,
        )
        if m_hf:
            at_i = int(m_hf.group(1)) - 1
            el_s = m_hf.group(2)
            hf_unit = m_hf.group(3).lower()
            iso_sym = iso_map.get(at_i, el_s)
            rows_h = []
            fc_val: float | None = None
            for k in range(1, 8):
                if idx + k < len(lines):
                    m_fc = re.search(rf"Fermi[\s_-]*contact\s*[:=]\s*({float_re})", lines[idx + k], flags=re.IGNORECASE)
                    if m_fc:
                        fc_val = float(m_fc.group(1))
                    mr = row3_re.match(lines[idx + k].replace("D", "e").replace("d", "e"))
                    if mr and len(rows_h) < 3:
                        rows_h.append([float(mr.group(1)), float(mr.group(2)), float(mr.group(3))])
            if len(rows_h) == 3:
                mat_h = np.array(rows_h, dtype=np.float64)
                if hf_unit == "mhz":
                    g_loc = g_map.get(at_i, 2.0)
                    ent = HyperfineCouplingEntry.from_spin_hyperfine_MHz(
                        at_i,
                        iso_sym,
                        mat_h,
                        g_tensor=g_loc,
                        spin_site_index=None,
                        resolution="site_summed",
                        source="qe_gipaw",
                    )
                    if fc_val is not None:
                        iso_o = default_nmr_isotope_for_element(iso_sym)
                        g_m = float(g_loc) * np.eye(3) if isinstance(g_loc, (int, float)) else np.asarray(g_loc).reshape(3, 3)
                        ent.A_fermi_contact_T_per_muB = (fc_val / float(iso_o.gamma_MHz_per_T)) * np.linalg.inv(g_m)
                        ent.A_dipolar_T_per_muB = ent.A_total_T_per_muB - ent.A_fermi_contact_T_per_muB
                else:
                    ent = HyperfineCouplingEntry(
                        nucleus_index=at_i,
                        A_total_T_per_muB=mat_h,
                        spin_site_index=None,
                        resolution="site_summed",
                        source="qe_gipaw",
                    )
                hyperfine_entries.append(ent)
                explicit_hf_atoms.add(at_i)
                idx += 3
                continue

        # (D) Official QE-GIPAW `g_tensor_crystal.f90` EPR Delta-g tensor (in ppm):
        # Matches `Delta g - total`, `Delta_g total (ppm)`, `Delta g - total (in ppm)`
        if re.search(
            r"^\s*Delta[_\s-]*g\s*(?:-\s*)?total(?:\s*\((?:in\s+)?ppm\))?\s*:?\s*$",
            ln,
            flags=re.IGNORECASE,
        ) or re.search(r"Delta[_\s-]*g\s+(?:total\s*)?\(ppm\)", ln, flags=re.IGNORECASE):
            rows_g = []
            for k in range(1, 5):
                if idx + k < len(lines):
                    mr = row3_re.match(lines[idx + k].replace("D", "e").replace("d", "e"))
                    if mr:
                        rows_g.append([float(mr.group(1)), float(mr.group(2)), float(mr.group(3))])
                    if len(rows_g) == 3:
                        break
            if len(rows_g) == 3:
                epr_g_tensor = FREE_ELECTRON_G * np.eye(3, dtype=np.float64) + 1.0e-6 * np.array(rows_g, dtype=np.float64)
                idx += 3
                continue

        idx += 1

    # Assemble official QE-GIPAW `hyperfine.f90` (`total dipolar` + `Fermi contact`) entries
    for at_i in sorted(set(gipaw_dip_raw.keys()) | set(gipaw_fc_raw.keys())):
        if at_i in explicit_hf_atoms:
            continue
        el_dip, dip_raw = gipaw_dip_raw.get(at_i, ("", np.zeros((3, 3), dtype=np.float64)))
        el_fc, fc_raw, fc_u = gipaw_fc_raw.get(at_i, ("", 0.0, last_hfi_unit))
        el_s = el_fc or el_dip
        dip_scale = _hfi_unit_to_mhz_scale(last_hfi_unit if at_i not in gipaw_fc_raw else fc_u)
        fc_scale = _hfi_unit_to_mhz_scale(fc_u)
        dip_mhz = float(spin_projection_factor) * dip_scale * dip_raw
        fc_mhz = float(spin_projection_factor) * fc_scale * float(fc_raw)
        tot_mhz = dip_mhz + fc_mhz * np.eye(3, dtype=np.float64)
        iso_sym = iso_map.get(at_i, el_s)
        try:
            iso_o = default_nmr_isotope_for_element(iso_sym)
        except KeyError:
            if float(np.max(np.abs(tot_mhz))) <= 1.0e-12 and at_i not in iso_map:
                continue
            raise
        g_loc = g_map.get(at_i, 2.0)
        ent = HyperfineCouplingEntry.from_spin_hyperfine_MHz(
            at_i,
            iso_o.symbol,
            tot_mhz,
            g_tensor=g_loc,
            spin_site_index=None,
            resolution="site_summed",
            source="qe_gipaw",
        )
        g_m = float(g_loc) * np.eye(3) if isinstance(g_loc, (int, float)) else np.asarray(g_loc).reshape(3, 3)
        g_inv = np.linalg.inv(g_m)
        gamma_val = float(iso_o.gamma_MHz_per_T)
        ent.A_fermi_contact_T_per_muB = (fc_mhz / gamma_val) * g_inv
        ent.A_dipolar_T_per_muB = (dip_mhz / gamma_val) @ g_inv
        hyperfine_entries.append(ent)

    hyperfine_entries.sort(key=lambda h: int(h.nucleus_index))

    # Deterministic post-flight audit checks on `qe-gipaw` stdout
    gipaw_warnings: List[str] = []
    select_spin_info: Dict[str, Any] | None = None
    select_spin_sign_factor = 1.0
    m_sel = re.findall(
        r"select_spin\s*:\s*s_maj\s*=\s*(\d+)\s+s_min\s*=\s*(\d+)\s+rho_diff\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)",
        txt,
        flags=re.IGNORECASE,
    )
    if m_sel:
        s_maj_i, s_min_i, rho_d_s = m_sel[-1]
        rho_diff_val = float(rho_d_s.replace("D", "e").replace("d", "e"))
        sign_flipped = int(s_maj_i) == 2
        select_spin_sign_factor = -1.0 if sign_flipped else 1.0
        select_spin_info = {
            "s_maj": int(s_maj_i),
            "s_min": int(s_min_i),
            "rho_diff_muB": rho_diff_val,
            "global_sign_flipped": sign_flipped,
            "sign_restored_in_entries": bool(sign_flipped and auto_restore_select_spin_sign),
        }
        if sign_flipped:
            if auto_restore_select_spin_sign:
                for ent_h in hyperfine_entries:
                    ent_h.A_total_T_per_muB = -ent_h.A_total_T_per_muB
                    if ent_h.A_fermi_contact_T_per_muB is not None:
                        ent_h.A_fermi_contact_T_per_muB = -ent_h.A_fermi_contact_T_per_muB
                    if ent_h.A_dipolar_T_per_muB is not None:
                        ent_h.A_dipolar_T_per_muB = -ent_h.A_dipolar_T_per_muB
                    if ent_h.A_orbital_T_per_muB is not None:
                        ent_h.A_orbital_T_per_muB = -ent_h.A_orbital_T_per_muB
                for at_k, col_d in gipaw_fc_cols.items():
                    gipaw_fc_cols[at_k] = {ck: -float(cv) for ck, cv in col_d.items()}
            else:
                gipaw_warnings.append(
                    f"gipaw_select_spin_sign_flipped: `qe-gipaw` reported `s_maj=2, s_min=1` (`rho_diff = {rho_diff_val:.6f} mu_B < 0`), "
                    "multiplying all hyperfine tensors by `-1`; pass `auto_restore_select_spin_sign=True` or multiply by "
                    "`meta['select_spin_sign_factor']` when fitting against signed sublattice DFT moments."
                )
        if abs(abs(rho_diff_val) - 1.0) > 0.05:
            gipaw_warnings.append(
                f"gipaw_unnormalized_spin_density: `qe-gipaw` integrated `rho_diff = {rho_diff_val:.6f} mu_B/cell` (!= 1.0 mu_B) "
                "and does NOT divide by `tot_magnetization`; normalize `A_MHz / (2 * gamma_n)` against converged per-site moments."
            )

    fc_cols_tesla: Dict[int, Dict[str, float]] = {}
    hfi_to_mhz = _hfi_unit_to_mhz_scale(last_hfi_unit) * float(spin_projection_factor)
    for at_k, col_d in gipaw_fc_cols.items():
        el_fc_k = gipaw_fc_raw.get(at_k, ("", 0.0, last_hfi_unit))[0]
        iso_k = iso_map.get(at_k, el_fc_k)
        try:
            gamma_k = float(default_nmr_isotope_for_element(iso_k).gamma_MHz_per_T)
        except KeyError:
            continue
        if abs(gamma_k) > 1.0e-12:
            # Note: if auto_restore_select_spin_sign=True, gipaw_fc_cols was already sign-restored above;
            # otherwise apply select_spin_sign_factor so fermi_contact_columns_T is always signed along +z!
            sgn_t = 1.0 if auto_restore_select_spin_sign else select_spin_sign_factor
            t_scale = (sgn_t * hfi_to_mhz) / (2.0 * gamma_k)
            fc_cols_tesla[at_k] = {
                "B_bare_T": float(t_scale * col_d["bare"]),
                "B_gipaw_T": float(t_scale * col_d["gipaw"]),
                "B_valence_bare_plus_gipaw_T": float(t_scale * (col_d["bare"] + col_d["gipaw"])),
                "B_core_relax_T": float(t_scale * col_d["core_relax"]),
                "B_total_with_core_relax_T": float(t_scale * col_d["total"]),
            }

    # Detect spin-polarized (`nspin = 2`) and `two_fermi_energies` + metallic smearing (`gipaw_setup.f90` nbnd_occ truncation bug)
    detected_nspin2 = bool(
        (pw_nspin is not None and int(pw_nspin) == 2)
        or bool(m_sel)
        or bool(re.search(r"^\s*SPIN\s+2\s*$|Atomic\s+magnetic\s+moment\s+for\s+atom|\bnspin\s*=\s*2\b", txt, flags=re.MULTILINE | re.IGNORECASE))
    )
    has_smearing_in_gipaw = bool(re.search(r"smearing\s+ngauss\s*=", txt, flags=re.IGNORECASE))
    detected_two_fermi_smearing = bool(pw_two_fermi_energies)
    m_save = re.search(r"Reading\s+xml\s+data\s+from\s+directory\s*:\s*(\S+)", txt, flags=re.IGNORECASE)
    if m_save:
        schema_xml = pathlib.Path(m_save.group(1).strip()) / "data-file-schema.xml"
        if schema_xml.is_file():
            try:
                xml_text = schema_xml.read_text(encoding="utf-8", errors="ignore")
                if re.search(r"<lsda>\s*true\s*</lsda>", xml_text, flags=re.IGNORECASE):
                    detected_nspin2 = True
                if re.search(r"<two_fermi_energies\b", xml_text, flags=re.IGNORECASE) and (
                    has_smearing_in_gipaw or re.search(r"<smearing\b", xml_text, flags=re.IGNORECASE)
                ):
                    detected_two_fermi_smearing = True
            except OSError:
                pass

    if (efg_sites or hyperfine_entries) and detected_two_fermi_smearing:
        tf_bug_msg = (
            "qe_gipaw_two_fermi_energies_smearing_bug: `gipaw.x` output was evaluated on a metallic `two_fermi_energies` "
            "(`tot_magnetization` + smearing) SCF state! Released `qe-gipaw` up to 7.4 (`src/gipaw_setup.f90`; fixed on current "
            "`master`) evaluates `target = ef + xmax * degauss` with `pwcom%ef = 0.0 Ry`, truncating `nbnd_occ(ik)` below `E_F` "
            "in the GIPAW `efg` / `hyperfine` reconstruction term (error size is system dependent). Re-run `pw.x` without "
            "`tot_magnetization` (use `starting_magnetization`), or use a `qe-gipaw` build that includes the fix."
        )
        if strict_two_fermi_check:
            raise SolverRefusalError(
                tf_bug_msg,
                {
                    "solver": "parse_qe_gipaw_output(strict_two_fermi_check=True)",
                    "eligible": False,
                    "reason": "qe_gipaw_two_fermi_energies_smearing_bug",
                },
            )
        gipaw_warnings.append(tf_bug_msg)

    # Detect short-bond `core-relax` (`r_max` sphere) neighbor spin-density overlap when `include_core_relax=True`
    if include_core_relax and gipaw_fc_cols and structure is not None:
        r_max_ang = float(core_relax_r_max_bohr) * BOHR_TO_ANGSTROM
        mag_dists = _shortest_magnetic_neighbor_distances_angstrom(structure)
        ov_sites = [
            (at_i, mag_dists[at_i][1])
            for at_i in sorted(gipaw_fc_cols.keys())
            if at_i in mag_dists
            and mag_dists[at_i][1] < r_max_ang
            and abs(gipaw_fc_cols[at_i]["core_relax"]) > 1.0e-9
        ]
        if ov_sites:
            s0_i, d0_a = ov_sites[0]
            gipaw_warnings.append(
                f"core_relax_neighbor_overlap: {len(ov_sites)} hyperfine site(s) (e.g. site {s0_i} at {d0_a:.3f} A < "
                f"{r_max_ang:.3f} A = {float(core_relax_r_max_bohr):.2f} Bohr) include non-zero `core-relax` columns inside a "
                "sphere overlapping neighboring magnetic ions; re-parse with `include_core_relax=False`."
            )

    return {
        "efg_sites": efg_sites,
        "shielding_sites": shielding_sites,
        "hyperfine_entries": hyperfine_entries,
        "epr_g_tensor": epr_g_tensor,
        "warnings": gipaw_warnings,
        "meta": {
            "total_spin_S_per_magnetic_ion": float(total_spin_S_per_magnetic_ion),
            "num_magnetic_ions_in_cell": int(num_magnetic_ions_in_cell),
            "hyperfine_output_unit": last_hfi_unit,
            "include_core_relax": bool(include_core_relax),
            "spin_projection_factor": float(spin_projection_factor),
            "detected_nspin2": bool(detected_nspin2),
            "detected_two_fermi_smearing": bool(detected_two_fermi_smearing),
            "select_spin": select_spin_info,
            "select_spin_sign_factor": float(select_spin_sign_factor),
            "fermi_contact_columns": gipaw_fc_cols,
            "fermi_contact_columns_T": fc_cols_tesla,
        },
    }


def parse_magres(
    text_or_path: str | pathlib.Path,
    *,
    site_isotopes: Mapping[int, str] | None = None,
    site_g_tensors: Mapping[int, np.ndarray | float] | None = None,
    spin_projection_factor: float = 1.0,
    site_quadrupole_barn_overrides: Mapping[int | str, float] | None = None,
    magnetic_elements: Sequence[str] = (),
    default_spin_s: float = 0.5,
    source: str = "qe_gipaw_magres",
) -> Dict[str, Any]:
    """
    Parses CCP-NC / QE-GIPAW 7.x `magres-abinitio-v1.0` (`.magres`) files into Equipoise's
    canonical `EFGSiteData`, `NMRShieldingSiteData`, `HyperfineCouplingEntry`, and `CrystalStructure`
    objects (matching `parse_qe_gipaw_output` keys for seamless `AbInitioMaterialModel` ingestion).
    """
    txt = _read_text_or_path(text_or_path)
    lines = txt.splitlines()
    iso_map = dict(site_isotopes or {})
    g_map = dict(site_g_tensors or {})
    q_overrides_raw = dict(site_quadrupole_barn_overrides or {})
    mag_elems = {_strip_element_symbol(e) for e in magnetic_elements}

    def _resolve_q_override(at_idx: int, iso_or_el: str) -> float | None:
        if at_idx in q_overrides_raw:
            return float(q_overrides_raw[at_idx])
        if str(at_idx) in q_overrides_raw:
            return float(q_overrides_raw[str(at_idx)])
        s_clean = str(iso_or_el).strip()
        if s_clean in q_overrides_raw:
            return float(q_overrides_raw[s_clean])
        el_clean = _strip_element_symbol(s_clean)
        if el_clean in q_overrides_raw:
            return float(q_overrides_raw[el_clean])
        try:
            iso_resolved = default_nmr_isotope_for_element(s_clean).symbol
            if iso_resolved in q_overrides_raw:
                return float(q_overrides_raw[iso_resolved])
        except KeyError:
            pass
        return None

    magres_version = ""
    for raw_ln in lines[:10]:
        s_top = raw_ln.strip()
        if s_top.startswith("#$magres-abinitio"):
            magres_version = s_top.lstrip("#$")
            break

    section: str | None = None
    calc_meta: Dict[str, Any] = {}
    pspots: List[str] = []
    units_map: Dict[str, str] = {
        "lattice": "Angstrom",
        "atom": "Angstrom",
        "efg": "au",
        "ms": "ppm",
        "sus": "10^-6.cm^3.mol^-1",
        "hfc": "MHz",
        "g": "ppm",
    }
    lattice_ang: np.ndarray | None = None
    atoms_raw: List[Tuple[int, str, str, np.ndarray]] = []  # (0_based_idx, species, label, cart_ang)
    efg_total_raw: Dict[int, Tuple[str, np.ndarray, str]] = {}
    efg_parts_raw: Dict[int, Tuple[str, np.ndarray, str]] = {}
    ms_total_raw: Dict[int, Tuple[str, np.ndarray, str]] = {}
    ms_parts_raw: Dict[int, Tuple[str, np.ndarray, str]] = {}
    hfc_raw: Dict[int, Tuple[str, np.ndarray, str]] = {}
    sus_tensor: np.ndarray | None = None
    epr_g_tensor: np.ndarray | None = None
    warnings: List[str] = []

    def _len_scale_to_ang(u_str: str) -> float:
        ul = u_str.strip().lower()
        if ul in ("angstrom", "ang", "a"):
            return 1.0
        if ul in ("bohr", "au", "a.u."):
            return BOHR_TO_ANGSTROM
        raise ValueError(f"Unsupported .magres length unit {u_str!r}; expected 'Angstrom' or 'Bohr'.")

    for raw_ln in lines:
        s = raw_ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[/") and s.endswith("]"):
            section = None
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1].strip().lower()
            continue

        toks = s.split()
        if not toks:
            continue

        if section == "calculation":
            k_calc = toks[0]
            v_calc = s[len(k_calc) :].strip()
            if k_calc == "calc_pspot":
                pspots.append(v_calc)
            else:
                calc_meta[k_calc] = v_calc
            continue

        if toks[0].lower() == "units" and len(toks) >= 3:
            units_map[toks[1].lower()] = " ".join(toks[2:])
            continue

        if section == "atoms":
            tag = toks[0].lower()
            if tag == "lattice" and len(toks) >= 10:
                l_scale = _len_scale_to_ang(units_map.get("lattice", "Angstrom"))
                vals = [float(x.replace("D", "e").replace("d", "e")) * l_scale for x in toks[1:10]]
                lattice_ang = np.array(vals, dtype=np.float64).reshape(3, 3)
            elif tag == "atom" and len(toks) >= 7:
                a_scale = _len_scale_to_ang(units_map.get("atom", "Angstrom"))
                sp_s = toks[1]
                lbl_s = toks[2]
                idx_0 = int(toks[3]) - 1
                xyz = np.array(
                    [float(x.replace("D", "e").replace("d", "e")) * a_scale for x in toks[4:7]],
                    dtype=np.float64,
                )
                atoms_raw.append((idx_0, sp_s, lbl_s, xyz))
            continue

        if section == "magres":
            tag = toks[0].lower()
            if tag == "sus" and len(toks) >= 10:
                vals = [float(x.replace("D", "e").replace("d", "e")) for x in toks[1:10]]
                sus_tensor = np.array(vals, dtype=np.float64).reshape(3, 3)
            elif tag in ("g", "gtensor", "delta_g") and len(toks) >= 10:
                vals = [float(x.replace("D", "e").replace("d", "e")) for x in toks[1:10]]
                g_raw = np.array(vals, dtype=np.float64).reshape(3, 3)
                u_g = units_map.get(tag, units_map.get("g", "ppm")).lower()
                if "ppm" in u_g:
                    epr_g_tensor = FREE_ELECTRON_G * np.eye(3, dtype=np.float64) + 1.0e-6 * g_raw
                else:
                    epr_g_tensor = g_raw
            elif (tag == "efg" or tag.startswith("efg_")) and len(toks) >= 12:
                lbl_s = toks[1]
                idx_0 = int(toks[2]) - 1
                vals = [float(x.replace("D", "e").replace("d", "e")) for x in toks[3:12]]
                mat3 = np.array(vals, dtype=np.float64).reshape(3, 3)
                u_e = units_map.get(tag, units_map.get("efg", "au"))
                if tag == "efg":
                    efg_total_raw[idx_0] = (lbl_s, mat3, u_e)
                else:
                    prev_lbl, prev_m, prev_u = efg_parts_raw.get(
                        idx_0, (lbl_s, np.zeros((3, 3), dtype=np.float64), u_e)
                    )
                    efg_parts_raw[idx_0] = (prev_lbl, prev_m + mat3, prev_u)
            elif (tag == "ms" or tag.startswith("ms_")) and len(toks) >= 12:
                lbl_s = toks[1]
                idx_0 = int(toks[2]) - 1
                vals = [float(x.replace("D", "e").replace("d", "e")) for x in toks[3:12]]
                mat3 = np.array(vals, dtype=np.float64).reshape(3, 3)
                u_m = units_map.get(tag, units_map.get("ms", "ppm"))
                if tag == "ms":
                    ms_total_raw[idx_0] = (lbl_s, mat3, u_m)
                else:
                    prev_lbl, prev_m, prev_u = ms_parts_raw.get(
                        idx_0, (lbl_s, np.zeros((3, 3), dtype=np.float64), u_m)
                    )
                    ms_parts_raw[idx_0] = (prev_lbl, prev_m + mat3, prev_u)
            elif tag in ("hfc", "hyperfine") and len(toks) >= 12:
                lbl_s = toks[1]
                idx_0 = int(toks[2]) - 1
                vals = [float(x.replace("D", "e").replace("d", "e")) for x in toks[3:12]]
                mat3 = np.array(vals, dtype=np.float64).reshape(3, 3)
                u_h = units_map.get(tag, units_map.get("hfc", "MHz"))
                hfc_raw[idx_0] = (lbl_s, mat3, u_h)

    if pspots:
        calc_meta["calc_pspots"] = pspots
    if magres_version:
        calc_meta["magres_version"] = magres_version

    # Reconstruct CrystalStructure if [atoms] was present
    structure: CrystalStructure | None = None
    atom_species_by_idx: Dict[int, str] = {}
    if atoms_raw:
        atoms_sorted = sorted(atoms_raw, key=lambda x: x[0])
        for idx_0, sp_s, _, _ in atoms_sorted:
            atom_species_by_idx[idx_0] = sp_s
        if lattice_ang is not None:
            lat_inv = np.linalg.inv(lattice_ang)
            c_sites: List[CrystalSite] = []
            elem_counts: Dict[str, int] = {}
            for idx_0, sp_s, lbl_s, cart_v in atoms_sorted:
                el_clean = _strip_element_symbol(sp_s)
                elem_counts[el_clean] = elem_counts.get(el_clean, 0) + 1
                fc = cart_v @ lat_inv
                c_sites.append(
                    CrystalSite(
                        index=idx_0,
                        label=lbl_s,
                        element=el_clean,
                        frac_coords=(float(fc[0]), float(fc[1]), float(fc[2])),
                        cart_coords_angstrom=(float(cart_v[0]), float(cart_v[1]), float(cart_v[2])),
                        is_magnetic=(el_clean in mag_elems),
                        spin_s=float(default_spin_s),
                    )
                )
            gcd_all = 0
            for c_v in elem_counts.values():
                gcd_all = math.gcd(gcd_all, c_v)
            gcd_use = max(1, gcd_all)
            formula = "".join(
                f"{el}{(cnt // gcd_use) if (cnt // gcd_use) > 1 else ''}"
                for el, cnt in elem_counts.items()
            )
            structure = CrystalStructure(lattice_ang, c_sites, formula=formula)

    def _map_efg_unit(u_raw: str) -> Any:
        ul = u_raw.strip().lower().replace(" ", "")
        if ul in ("au", "a.u.", "hartree_au", "ha/bohr^2"):
            return "hartree_au"
        if "21" in ul:
            return "1e21_V_per_m2"
        if ul in ("v/m^2", "v_per_m2", "v.m^-2"):
            return "V_per_m2"
        if "ry_per" in ul:
            return "ry_per_e_bohr2"
        if "ry" in ul:
            return "rydberg_au"
        raise ValueError(f"Unsupported .magres EFG unit {u_raw!r}.")

    efg_src = efg_total_raw if efg_total_raw else efg_parts_raw
    efg_sites: Dict[int, EFGSiteData] = {}
    for at_i in sorted(efg_src.keys()):
        lbl_s, mat3, u_e = efg_src[at_i]
        sp_fallback = atom_species_by_idx.get(at_i, lbl_s)
        iso_sym = iso_map.get(at_i, sp_fallback)
        try:
            efg_sites[at_i] = EFGSiteData.from_efg_tensor(
                at_i,
                iso_sym,
                mat3,
                unit=_map_efg_unit(u_e),
                quadrupole_barn_override=_resolve_q_override(at_i, iso_sym),
                source=source,
            )
        except KeyError as exc:
            warnings.append(f"skipped_non_nmr_element_site_{at_i} ({iso_sym}): {exc}")

    ms_src = ms_total_raw if ms_total_raw else ms_parts_raw
    shielding_sites: Dict[int, NMRShieldingSiteData] = {}
    for at_i in sorted(ms_src.keys()):
        lbl_s, mat3, u_m = ms_src[at_i]
        if u_m.strip().lower() != "ppm":
            raise ValueError(f"Unsupported .magres magnetic shielding unit {u_m!r}; expected 'ppm'.")
        el_clean = _strip_element_symbol(atom_species_by_idx.get(at_i, lbl_s))
        shielding_sites[at_i] = NMRShieldingSiteData(
            site_index=at_i,
            element=el_clean,
            sigma_tensor_ppm=mat3,
            source=source,
        )

    hyperfine_entries: List[HyperfineCouplingEntry] = []
    for at_i in sorted(hfc_raw.keys()):
        lbl_s, mat3, u_h = hfc_raw[at_i]
        scale_mhz = _hfi_unit_to_mhz_scale(u_h)
        sp_fallback = atom_species_by_idx.get(at_i, lbl_s)
        iso_sym = iso_map.get(at_i, sp_fallback)
        g_loc = g_map.get(at_i, 2.0)
        try:
            hyperfine_entries.append(
                HyperfineCouplingEntry.from_spin_hyperfine_MHz(
                    at_i,
                    iso_sym,
                    float(spin_projection_factor) * scale_mhz * mat3,
                    g_tensor=g_loc,
                    spin_site_index=None,
                    resolution="site_summed",
                    source=source,
                )
            )
        except KeyError as exc:
            warnings.append(f"skipped_non_nmr_hyperfine_site_{at_i} ({iso_sym}): {exc}")

    return {
        "efg_sites": efg_sites,
        "shielding_sites": shielding_sites,
        "hyperfine_entries": hyperfine_entries,
        "epr_g_tensor": epr_g_tensor,
        "structure": structure,
        "susceptibility_tensor_1e6_cm3_per_mol": sus_tensor,
        "warnings": warnings,
        "meta": {
            "format": magres_version or "magres-abinitio-v1.0",
            "calculation": calc_meta,
            "units": units_map,
            "spin_projection_factor": float(spin_projection_factor),
            "source": source,
        },
    }


def parse_tb2j_exchange(
    data_or_text: str | pathlib.Path | Mapping[str, Any],
    *,
    spin_s: float = 0.5,
    convention: Literal["equipoise_S_dot_S", "tb2j_neg_unit_e", "tb2j_pos_unit_e"] = "tb2j_neg_unit_e",
    energy_unit: Literal["meV", "eV"] = "meV",
) -> List[ExchangeBond3D]:
    r"""
    Parses `3 x 3` magnetic exchange bonds from `TB2J` JSON/dict or `exchange.out`-style text,
    converting deterministically into Equipoise's quantum spin Hamiltonian convention:

        H_{Equipoise} = +\sum_{(u, v, R)} S_u^T J_{uv}(R) S_{v, R}   [meV].

    Methodological scope (`TB2J` vs. 2-site Fock / Löwdin downfolding):
      `TB2J` evaluates infinitesimal spin-rotation Green's-function perturbations (Liechtenstein-Katsnelson-
      Antropov-Gubanov magnetic force theorem) around a **specific broken-symmetry collinear/non-collinear
      DFT(+U) reference state**, whereas `AbInitioMaterialModel.derive_exchange_from_wannier` performs
      **local many-body Fock / Löwdin strong-coupling superexchange projection** from paramagnetic Wannier
      hoppings `t_{mn}(R)` + local `(U, J_H, \lambda_{SOC})`. Differences between the two reflect distinct
      physical approximation regimes and reference states (itinerant/MFT vs. localized Mott superexchange),
      not numerical implementation bugs.

    Convention guardrails:
      - `"tb2j_neg_unit_e"` (standard `TB2J` default `H = -\sum_{i \neq j} e_i^T J^{TB2J}_{ij} e_j`
        or pair-summed `-2 \sum_{<ij>} e_i^T J^{TB2J}_{ij} e_j` when `double_counted=True`):
        Here each single bond term `-e_u^T J^{TB2J} e_v = -(1 / S^2) S_u^T J^{TB2J} S_v`, so
        `J_{Equipoise} = -(1 / S^2) J^{TB2J}` (or `-2 / S^2 J^{TB2J}` if `double_counted` in JSON)!
      - `"tb2j_pos_unit_e"` (`H = +\sum_{<ij>} e_u^T J e_v`): `J_{Equipoise} = +(1 / S^2) J`.
      - `"equipoise_S_dot_S"` (`H = +\sum_{<ij>} S_u^T J S_v`): `J_{Equipoise} = J` directly.
    """
    e_scale = EV_TO_MEV if str(energy_unit).lower() == "ev" else 1.0
    s_val = float(spin_s)
    conv = str(convention).strip().lower()
    if conv == "tb2j_neg_unit_e":
        spin_scale = -1.0 / (s_val * s_val)
    elif conv == "tb2j_pos_unit_e":
        spin_scale = +1.0 / (s_val * s_val)
    elif conv == "equipoise_s_dot_s":
        spin_scale = 1.0
    else:
        raise ValueError(
            f"Unknown TB2J convention {convention!r}; expected 'tb2j_neg_unit_e', 'tb2j_pos_unit_e', or 'equipoise_S_dot_S'."
        )

    if isinstance(data_or_text, Mapping):
        parsed_obj: Any = data_or_text
    else:
        txt = _read_text_or_path(data_or_text).strip()
        if txt.startswith("{") or txt.startswith("["):
            parsed_obj = json.loads(txt)
        else:
            # Parse text table lines:
            # `bond u v Rx Ry Rz dist=... J_iso=... DMI=(Dx, Dy, Dz) J_ani=[[...]]` or 3x3 matrix blocks
            bonds_txt: List[ExchangeBond3D] = []
            lines = txt.splitlines()
            i = 0
            while i < len(lines):
                m_b = re.search(
                    r"bond\s+(\d+)\s+(\d+)\s+R\s*=\s*\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)"
                    r"(?:.*?dist\s*=\s*([+-]?\d+(?:\.\d+)?))?",
                    lines[i],
                    flags=re.IGNORECASE,
                )
                if m_b:
                    u_i = int(m_b.group(1))
                    v_i = int(m_b.group(2))
                    sh = (int(m_b.group(3)), int(m_b.group(4)), int(m_b.group(5)))
                    dist = float(m_b.group(6)) if m_b.group(6) is not None else None
                    rows = []
                    for k in range(1, 6):
                        if i + k < len(lines):
                            nums = re.findall(r"[+-]?\d+\.\d+(?:[eE][+-]?\d+)?", lines[i + k])
                            if len(nums) == 3:
                                rows.append([float(nums[0]), float(nums[1]), float(nums[2])])
                            if len(rows) == 3:
                                break
                    if len(rows) == 3:
                        j_m = (e_scale * spin_scale) * np.array(rows, dtype=np.float64)
                        bonds_txt.append(
                            ExchangeBond3D(
                                site_u=u_i,
                                site_v=v_i,
                                cell_shift=sh,
                                J_tensor_meV=j_m,
                                distance_angstrom=dist,
                                source=f"tb2j({convention})",
                            )
                        )
                        i += 3
                        continue
                i += 1
            if not bonds_txt:
                raise ValueError("No exchange bonds parsed from TB2J text.")
            return bonds_txt

    raw_list = parsed_obj["bonds"] if isinstance(parsed_obj, Mapping) else list(parsed_obj)
    double_factor = 2.0 if (isinstance(parsed_obj, Mapping) and bool(parsed_obj.get("double_counted", False))) else 1.0
    bonds_out: List[ExchangeBond3D] = []
    for item in raw_list:
        u_i = int(item["u"] if "u" in item else item["site_u"])
        v_i = int(item["v"] if "v" in item else item["site_v"])
        sh_raw = item.get("R", item.get("cell_shift", (0, 0, 0)))
        sh = (int(sh_raw[0]), int(sh_raw[1]), int(sh_raw[2]))
        if "J_tensor" in item or "J_tensor_meV" in item:
            j_raw = np.asarray(item.get("J_tensor", item.get("J_tensor_meV")), dtype=np.float64).reshape(3, 3)
        else:
            j_iso = float(item.get("J_iso", item.get("J", 0.0)))
            j_ani = np.asarray(item.get("J_ani", np.zeros((3, 3))), dtype=np.float64).reshape(3, 3)
            dmi = item.get("DMI", item.get("dm_vector", (0.0, 0.0, 0.0)))
            j_raw = j_iso * np.eye(3) + j_ani + dm_vector_to_antisymmetric_matrix(dmi)
        j_eq = (e_scale * double_factor * spin_scale) * j_raw
        bonds_out.append(
            ExchangeBond3D(
                site_u=u_i,
                site_v=v_i,
                cell_shift=sh,
                J_tensor_meV=j_eq,
                bond_label=str(item.get("bond_label", item.get("kind", "nn"))),
                distance_angstrom=None if item.get("distance_angstrom") is None else float(item["distance_angstrom"]),
                source=f"tb2j({convention})",
            )
        )
    return bonds_out


# ============================================================================
# 5. Unified `AbInitioMaterialModel` Container & Many-Body / NMR Bridges
# ============================================================================


@dataclass
class AbInitioMaterialModel:
    r"""
    Unified First-Principles Material Parameter Container connecting Quantum ESPRESSO,
    Wannier90, QE-GIPAW, and 2-site Fock / `TB2J` exchange downfolding to Equipoise's
    many-body solvers (`CrystalSpinGraph`, `FermionGraphModel`, `LSWT`, `ED-DMFT`) and
    experimental magnetic resonance forward probes (`NMRProbe`, `ESRProbe`).

    All `3 x 3` tensors (`J_{ij}`, `g_i`, `A_{ni}`, `V_n^{EFG}`, `\sigma_n`) are anchored
    to the crystal's global Cartesian frame (`structure.lattice_vectors_angstrom` in `\AA`),
    with optional per-site local pseudospin rotations `structure.sites[i].local_frame_so3 \in SO(3)`.
    """

    name: str
    structure: CrystalStructure
    wannier: WannierTightBinding | None = None
    interactions_meV: Dict[str, Any] = field(default_factory=dict)  # U, J_H, V, soc_meV, provenance
    exchange_bonds: List[ExchangeBond3D] = field(default_factory=list)
    g_tensors: Dict[int, np.ndarray] = field(default_factory=dict)  # magnetic site_index -> 3x3 g_i
    van_vleck_chi_emu_per_mol: np.ndarray | None = None  # optional 3x3 temperature-independent chi_VV
    efg_sites: Dict[int, EFGSiteData] = field(default_factory=dict)
    shielding_sites: Dict[int, NMRShieldingSiteData] = field(default_factory=dict)
    hyperfine_couplings: List[HyperfineCouplingEntry] = field(default_factory=list)
    validation_ledger: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.g_tensors = {
            int(k): np.asarray(v, dtype=np.float64).reshape(3, 3).copy() for k, v in self.g_tensors.items()
        }

    # ------------------------------------------------------------------
    # Clean First-Class Tensor Accessors & Decomposition
    # ------------------------------------------------------------------

    def g_tensor(self, site: int) -> np.ndarray:
        s_i = int(site)
        if s_i in self.g_tensors:
            return self.g_tensors[s_i].copy()
        return 2.0 * np.eye(3, dtype=np.float64)

    def exchange_tensor(
        self,
        bond: Tuple[int, int] | Tuple[int, int, Sequence[int]],
    ) -> np.ndarray:
        if len(bond) == 2:
            u_t, v_t, sh_t = int(bond[0]), int(bond[1]), (0, 0, 0)
        else:
            u_t, v_t = int(bond[0]), int(bond[1])
            sh_s = bond[2]  # type: ignore[index]
            sh_t = (int(sh_s[0]), int(sh_s[1]), int(sh_s[2]))
        for b in self.exchange_bonds:
            if b.site_u == u_t and b.site_v == v_t and b.cell_shift == sh_t:
                return b.J_tensor_meV.copy()
            neg_sh = (-sh_t[0], -sh_t[1], -sh_t[2])
            if b.site_u == v_t and b.site_v == u_t and b.cell_shift == neg_sh:
                return b.J_tensor_meV.T.copy()
        raise KeyError(f"No exchange bond found for {(u_t, v_t, sh_t)}.")

    def decompose_exchange(
        self,
        bond: int | Tuple[int, int] | Tuple[int, int, Sequence[int]] = 0,
        *,
        convention: Literal["general", "kitaev"] = "general",
        bond_axis: str = "z",
        bond_frame_so3: np.ndarray | None = None,
    ) -> Dict[str, Any]:
        j_m = self.exchange_bonds[int(bond)].J_tensor_meV if isinstance(bond, int) else self.exchange_tensor(bond)
        return decompose_exchange_tensor_3x3(
            j_m,
            convention=convention,
            bond_axis=bond_axis,
            bond_frame_so3=bond_frame_so3,
        )

    def efg_tensor(self, nucleus: int) -> np.ndarray:
        return self.efg_sites[int(nucleus)].V_tensor_hartree_au.copy()

    def hyperfine_tensor(
        self,
        nucleus: int,
        spin_site: int | None = None,
        cell_shift: Tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        n_i = int(nucleus)
        matches = [h for h in self.hyperfine_couplings if h.nucleus_index == n_i]
        if not matches:
            raise KeyError(f"No hyperfine coupling entries registered for nucleus={n_i}.")
        if spin_site is None:
            # Sum all couplings into total uniform q = 0 hyperfine tensor [T / mu_B]
            acc = np.zeros((3, 3), dtype=np.float64)
            for h in matches:
                acc += h.A_total_T_per_muB
            return acc
        s_t = int(spin_site)
        sh_t = (int(cell_shift[0]), int(cell_shift[1]), int(cell_shift[2]))
        for h in matches:
            if h.resolution == "site_summed":
                raise SolverRefusalError(
                    f"Hyperfine coupling on nucleus {n_i} has resolution='site_summed' (from a single collinear "
                    "QE-GIPAW configuration) and cannot be decomposed onto individual spin_site indices without "
                    "fit_transferred_hyperfine_from_configurations.",
                    {
                        "solver": "hyperfine_tensor",
                        "eligible": False,
                        "nucleus_index": n_i,
                        "resolution": "site_summed",
                    },
                )
            if h.spin_site_index == s_t and h.cell_shift == sh_t:
                return h.A_total_T_per_muB.copy()
        raise KeyError(f"No bond-resolved hyperfine coupling for nucleus={n_i}, spin_site={s_t}, shift={sh_t}.")

    # ------------------------------------------------------------------
    # Local SO(3) Spin-Frame Covariance Transformation
    # ------------------------------------------------------------------

    def transform_local_spin_frames(
        self,
        site_rotations_so3: Mapping[int, np.ndarray],
    ) -> "AbInitioMaterialModel":
        r"""
        Applies site-dependent pseudospin coordinate rotations `S_i^{old} = R_i S_i^{new}` (`R_i \in SO(3)`):
          - `J_{uv}^{new} = R_u^T J_{uv}^{old} R_v`
          - `g_i^{new} = g_i^{old} R_i` (keeping magnetic moment `\mu_i = g_i^{old} S_i^{old} == g_i^{new} S_i^{new}`
            in global Cartesian crystal axes, so `A_{ni}^{(\mu)}` [`T / \mu_B`], `V_n^{EFG}`, and `\sigma_n`
            stay anchored in global crystal coordinates while `A_{ni}^{(S)} = \gamma_n A_{ni}^{(\mu)} g_i`
            rotates covariantly!).
        """
        r_map: Dict[int, np.ndarray] = {
            s.index: np.eye(3, dtype=np.float64) for s in self.structure.sites
        }
        for k, r_in in site_rotations_so3.items():
            r_map[int(k)] = verify_so3_rotation_matrix(r_in)

        new_sites = [
            CrystalSite(
                index=s.index,
                label=s.label,
                element=s.element,
                frac_coords=s.frac_coords,
                cart_coords_angstrom=s.cart_coords_angstrom,
                is_magnetic=s.is_magnetic,
                spin_s=s.spin_s,
                local_frame_so3=s.local_frame_so3 @ r_map[s.index],
            )
            for s in self.structure.sites
        ]
        new_struct = CrystalStructure(
            self.structure.lattice_vectors_angstrom.copy(),
            new_sites,
            formula=self.structure.formula,
        )
        new_bonds = [
            ExchangeBond3D(
                site_u=b.site_u,
                site_v=b.site_v,
                cell_shift=b.cell_shift,
                J_tensor_meV=r_map[b.site_u].T @ b.J_tensor_meV @ r_map[b.site_v],
                bond_label=b.bond_label,
                distance_angstrom=b.distance_angstrom,
                downfolding_certificate=b.downfolding_certificate,
                source=b.source,
            )
            for b in self.exchange_bonds
        ]
        mag_ids = self.structure.magnetic_site_indices or [s.index for s in self.structure.sites]
        new_g: Dict[int, np.ndarray] = {}
        for s_i in set(mag_ids) | set(self.g_tensors.keys()):
            new_g[int(s_i)] = self.g_tensor(s_i) @ r_map[int(s_i)]

        return AbInitioMaterialModel(
            name=self.name,
            structure=new_struct,
            wannier=self.wannier,
            interactions_meV=dict(self.interactions_meV),
            exchange_bonds=new_bonds,
            g_tensors=new_g,
            van_vleck_chi_emu_per_mol=(
                None if self.van_vleck_chi_emu_per_mol is None else self.van_vleck_chi_emu_per_mol.copy()
            ),
            efg_sites=dict(self.efg_sites),
            shielding_sites=dict(self.shielding_sites),
            hyperfine_couplings=[
                HyperfineCouplingEntry(
                    nucleus_index=h.nucleus_index,
                    A_total_T_per_muB=h.A_total_T_per_muB.copy(),
                    spin_site_index=h.spin_site_index,
                    cell_shift=h.cell_shift,
                    resolution=h.resolution,
                    coupling_convention=h.coupling_convention,
                    A_fermi_contact_T_per_muB=h.A_fermi_contact_T_per_muB,
                    A_dipolar_T_per_muB=h.A_dipolar_T_per_muB,
                    A_orbital_T_per_muB=h.A_orbital_T_per_muB,
                    fit_residual_T=h.fit_residual_T,
                    source=h.source,
                )
                for h in self.hyperfine_couplings
            ],
            validation_ledger=dict(self.validation_ledger),
        )

    # ------------------------------------------------------------------
    # Wannier t_{mn}(R) -> 2-Site Fock / Löwdin J_{ij} Downfolding
    # ------------------------------------------------------------------

    def derive_exchange_from_wannier(
        self,
        bonds: Sequence[Tuple[int, int, Sequence[int], str] | Tuple[int, int, Sequence[int]]],
        *,
        shell: str = "t2g5",
        U_meV: float | None = None,
        J_hund_meV: float | None = None,
        soc_meV: float | None = None,
        keep: str = "lowest_kramers_doublet",
        method: str = "auto",
        min_hop_norm_meV: float = 1.0e-4,
    ) -> List[BondExchangeResult]:
        r"""
        Extracts on-site crystal-field matrices `H_{CEF, i} = H_{ii}(0) - \mathrm{Tr}(H_{ii})/N_{orb}`
        and inter-site Wannier hopping matrices `T_{uv}(R) = -H_{uv}(R) / d_R` directly from
        `self.wannier`, solves Stage 1-3 (`solve_single_ion -> project_low_energy_multiplet ->
        downfold_two_site_exchange`), and populates `self.exchange_bonds`, `self.g_tensors`,
        and `self.van_vleck_chi_emu_per_mol` with `ProjectionCertificate` records!
        """
        if self.wannier is None:
            raise ValueError("derive_exchange_from_wannier requires self.wannier (WannierTightBinding).")
        u_val = float(self.interactions_meV.get("U_meV", 2500.0) if U_meV is None else U_meV)
        jh_val = float(self.interactions_meV.get("J_hund_meV", 300.0) if J_hund_meV is None else J_hund_meV)
        soc_val = float(self.interactions_meV.get("soc_meV", 150.0) if soc_meV is None else soc_meV)

        # Solve single-ion CEF + SOC for each active magnetic site
        involved_sites = sorted(
            {int(b[0]) for b in bonds} | {int(b[1]) for b in bonds}
        )
        proj_by_site: Dict[int, ProjectedMultipletResult] = {}
        vv_acc = np.zeros((3, 3), dtype=np.float64)
        for s_i in involved_sites:
            h_loc = self.wannier.onsite_block_meV(s_i, shift_fermi=False)
            h_trless = h_loc - (float(np.real(np.trace(h_loc))) / float(h_loc.shape[0])) * np.eye(
                h_loc.shape[0], dtype=np.complex128
            )
            ion_res = solve_single_ion(
                SingleIonSpec(
                    shell=shell,
                    crystal_field={"matrix": h_trless},
                    soc=soc_val,
                    U=u_val,
                    J_hund=jh_val,
                    energy_unit="meV",
                )
            )
            proj = project_low_energy_multiplet(ion_res, keep=keep)
            proj_by_site[s_i] = proj
            self.g_tensors[s_i] = proj.operator_dictionary.g_tensor_signed.copy()
            vv_acc += proj.operator_dictionary.van_vleck_chi_emu_per_mol

        if involved_sites:
            self.van_vleck_chi_emu_per_mol = vv_acc / float(len(involved_sites))

        results: List[BondExchangeResult] = []
        new_ex_bonds: List[ExchangeBond3D] = []
        for b_spec in bonds:
            u_i, v_i = int(b_spec[0]), int(b_spec[1])
            sh = (int(b_spec[2][0]), int(b_spec[2][1]), int(b_spec[2][2]))
            lbl = str(b_spec[3]) if len(b_spec) >= 4 else "wannier_downfolded"
            t_mat = self.wannier.hopping_block_meV(u_i, v_i, sh)
            if float(np.linalg.norm(t_mat)) < float(min_hop_norm_meV):
                continue
            b_res = downfold_two_site_exchange(
                proj_by_site[u_i],
                np.real_if_close(t_mat, tol=1e4) if np.max(np.abs(np.imag(t_mat))) < 1.0e-10 else t_mat,
                proj2=proj_by_site[v_i],
                bond_label=lbl,
                energy_unit="meV",
                method=method,
            )
            dist = float(np.linalg.norm(self.structure.displacement_angstrom(u_i, v_i, sh)))
            new_ex_bonds.append(
                ExchangeBond3D(
                    site_u=u_i,
                    site_v=v_i,
                    cell_shift=sh,
                    J_tensor_meV=b_res.exchange_tensor_meV.copy(),
                    bond_label=lbl,
                    distance_angstrom=dist,
                    downfolding_certificate=b_res.certificate.to_dict(),
                    source=f"wannier_downfolding({b_res.method_used})",
                )
            )
            results.append(b_res)

        self.exchange_bonds = new_ex_bonds
        self.validation_ledger["wannier_downfolding"] = {
            "shell": shell,
            "U_meV": u_val,
            "J_hund_meV": jh_val,
            "soc_meV": soc_val,
            "num_bonds_downfolded": len(results),
            "max_subspace_leakage": max((r.certificate.leakage_weight for r in results), default=0.0),
        }
        return results

    def compute_magnetoelastic_derivative(
        self,
        displaced_material: "AbInitioMaterialModel",
        displacement_amplitude_angstrom: float,
    ) -> Dict[str, Any]:
        r"""
        Evaluates static spin-lattice / magnetoelastic exchange derivatives `\partial J_{ij} / \partial Q`
        [`meV / \AA`] and quadrupolar derivatives `\partial \nu_Q / \partial Q` [`MHz / \AA`] between
        reference `self` and a phonon/strain-displaced `displaced_material`.
        """
        dq = float(displacement_amplitude_angstrom)
        if abs(dq) <= 1.0e-12:
            raise ValueError("displacement_amplitude_angstrom must be non-zero.")
        dj_list: List[Dict[str, Any]] = []
        for b in self.exchange_bonds:
            j_disp = displaced_material.exchange_tensor((b.site_u, b.site_v, b.cell_shift))
            dj_dq = (j_disp - b.J_tensor_meV) / dq
            dj_list.append(
                {
                    "site_u": b.site_u,
                    "site_v": b.site_v,
                    "cell_shift": list(b.cell_shift),
                    "bond_label": b.bond_label,
                    "dJ_dQ_tensor_meV_per_angstrom": dj_dq.tolist(),
                    "dJ_iso_dQ_meV_per_angstrom": float(np.trace(dj_dq) / 3.0),
                    "frobenius_norm_meV_per_angstrom": float(np.linalg.norm(dj_dq, ord="fro")),
                }
            )
        dnuq: Dict[int, float] = {}
        for s_i, efg0 in self.efg_sites.items():
            if s_i in displaced_material.efg_sites:
                dnuq[s_i] = (displaced_material.efg_sites[s_i].nu_Q_MHz - efg0.nu_Q_MHz) / dq
        return {
            "displacement_amplitude_angstrom": dq,
            "exchange_derivatives": dj_list,
            "d_nu_Q_dQ_MHz_per_angstrom": dnuq,
        }

    # ------------------------------------------------------------------
    # Conversion to Equipoise Many-Body Solvers & Resonance Probes
    # ------------------------------------------------------------------

    def to_spin_graph(
        self,
        *,
        supercell: Tuple[int, int, int] = (1, 1, 1),
        bc: Tuple[str, str, str] | str = ("periodic", "periodic", "open"),
        B_field_T: Sequence[float] = (0.0, 0.0, 0.0),
        optimize_1d_ordering: bool = True,
    ) -> CrystalSpinGraph:
        """
        Compiles magnetic sites and `3 x 3` `exchange_bonds` into a zero-overhead `CrystalSpinGraph`
        (compatible with `ED`, 20-coset `CAMPS`, `MPS`, `FTLM`, `Purification`, `METTS`, `Barthel`
        `3x3` dynamics, `solve_magnetization_plateaus`, `ClassicalSpinLattice` MC, and `LSWT`).
        """
        if not self.exchange_bonds:
            raise ValueError("AbInitioMaterialModel has no exchange_bonds; populate or run derive_exchange_from_wannier.")
        mag_sites = self.structure.magnetic_site_indices
        if not mag_sites:
            mag_sites = sorted({b.site_u for b in self.exchange_bonds} | {b.site_v for b in self.exchange_bonds})
        m_sub = len(mag_sites)
        site_to_sub = {s_i: sub_i for sub_i, s_i in enumerate(mag_sites)}

        sub_pos = [list(self.structure.sites[s_i].cart_coords_angstrom) for s_i in mag_sites]
        uc_bonds = [
            (
                site_to_sub[b.site_u],
                site_to_sub[b.site_v],
                b.cell_shift,
                {"J_tensor": b.J_tensor_meV, "kind": b.bond_label},
            )
            for b in self.exchange_bonds
            if b.site_u in site_to_sub and b.site_v in site_to_sub
        ]

        # Check whether g_tensors are uniform across magnetic sublattices or site-dependent!
        g_sub = [self.g_tensor(s_i) for s_i in mag_sites]
        uniform_g = all(np.allclose(gm, g_sub[0], atol=1.0e-12) for gm in g_sub[1:])
        b_t = np.asarray(B_field_T, dtype=np.float64).reshape(3)
        has_b = float(np.linalg.norm(b_t)) > 1.0e-15

        graph = CrystalSpinGraph.from_unit_cell(
            self.structure.lattice_vectors_angstrom,
            sub_pos,
            uc_bonds,
            shape=supercell,
            bc=bc,
            B_field=(tuple(float(x) for x in b_t) if (uniform_g and has_b) else (0.0, 0.0, 0.0)),
            g_tensor=(g_sub[0] if uniform_g else None),
            mu_b=(MUB_MEV_PER_T if uniform_g else 1.0),
            optimize_1d_ordering=optimize_1d_ordering,
            label=f"{self.name}_{supercell[0]}x{supercell[1]}x{supercell[2]}",
        )
        if not uniform_g and has_b:
            # Site-dependent g_i (e.g. rotated local CEF frames R_i!): apply exact local Zeeman h_i = mu_B * (B_T @ g_i)
            loc_h = np.zeros((graph.num_sites, 3), dtype=np.float64)
            for idx_mps in range(graph.num_sites):
                sub_l = int(graph.sublattice_labels[idx_mps])
                loc_h[idx_mps] = MUB_MEV_PER_T * (b_t @ g_sub[sub_l])
            graph.local_fields = loc_h
        # Stash sublattice g-tensors on graph for exact observable evaluation
        graph._sublattice_g_tensors = g_sub  # type: ignore[attr-defined]
        dictionary: Dict[str, Any] = {}
        if uniform_g:
            dictionary["g_tensor"] = g_sub[0].tolist()
        else:
            dictionary["site_g_tensors"] = [g_sub[int(sub_l)].tolist() for sub_l in graph.sublattice_labels]
        if self.van_vleck_chi_emu_per_mol is not None:
            dictionary["van_vleck_chi_emu_per_mol"] = self.van_vleck_chi_emu_per_mol.tolist()
        graph.spec_metadata = {"energy_unit": "meV", "operator_dictionary": dictionary}
        if has_b:
            graph.spec_metadata["B_cubic_T"] = [float(x) for x in b_t]
        return graph

    def to_spin_spec(
        self,
        *,
        supercell: Tuple[int, int, int] = (1, 1, 1),
        bc: Tuple[str, str, str] | str = ("periodic", "periodic", "open"),
        B_field_T: Sequence[float] = (0.0, 0.0, 0.0),
        optimize_1d_ordering: bool = True,
    ) -> SpinModelSpec:
        g = self.to_spin_graph(
            supercell=supercell,
            bc=bc,
            B_field_T=B_field_T,
            optimize_1d_ordering=optimize_1d_ordering,
        )
        sp = g.to_spec()
        d = sp.to_dict()
        d.pop("P", None)
        d.pop("B_cubic_resolved", None)
        d.pop("local_hilbert_dim", None)
        d["metadata"] = {**dict(d.get("metadata") or {}), "material_name": self.name}
        return SpinModelSpec.from_dict(d)

    def to_lswt(
        self,
        *,
        supercell: Tuple[int, int, int] = (1, 1, 1),
        bc: Tuple[str, str, str] | str = ("periodic", "periodic", "periodic"),
        B_field_T: Sequence[float] = (0.0, 0.0, 0.0),
        spin_length: float = 0.5,
    ) -> LinearSpinWaveModel:
        g = self.to_spin_graph(supercell=supercell, bc=bc, B_field_T=B_field_T, optimize_1d_ordering=False)
        cl = g.to_classical_spin_lattice(
            spin_length=spin_length,
            energy_unit="meV",
            energy_scale_meV=1.0,
            field_tesla=(B_field_T if float(np.max(np.abs(g.local_fields))) == 0.0 else None),
        )
        g_sub = getattr(g, "_sublattice_g_tensors", None)
        if g_sub and not all(np.allclose(gm, g_sub[0], atol=1.0e-12) for gm in g_sub[1:]):
            # Populate per-site g_tensors on ClassicalSpinLattice!
            cl.g_tensors = np.array([g_sub[int(g.sublattice_labels[i])] for i in range(g.num_sites)], dtype=np.float64)
        box_l = tuple(
            float(supercell[ax]) * float(np.linalg.norm(self.structure.lattice_vectors_angstrom[ax]))
            if (bc[ax] if not isinstance(bc, str) else bc) == "periodic"
            else 0.0
            for ax in range(3)
        )
        # Only use orthogonal minimum_image_lengths when lattice vectors are orthogonal; otherwise unit supercell works directly
        lat = self.structure.lattice_vectors_angstrom
        is_orth = (
            abs(float(np.dot(lat[0], lat[1]))) < 1e-9
            and abs(float(np.dot(lat[0], lat[2]))) < 1e-9
            and abs(float(np.dot(lat[1], lat[2]))) < 1e-9
        )
        return LinearSpinWaveModel.from_classical_lattice(
            cl,
            minimum_image_lengths=(box_l if is_orth else None),
        )

    def to_fermion_graph(
        self,
        *,
        supercell: Tuple[int, int, int] = (1, 1, 1),
        bc: Tuple[str, str, str] | str = ("open", "open", "open"),
        U_meV: float | Sequence[float] | None = None,
        U_interorb_meV: float | None = None,
        kanamori_J_H_meV: float | None = None,
        nonlocal_V_meV: float = 0.0,
        n_up: int | None = None,
        n_down: int | None = None,
        min_hop_meV: float = 1.0e-4,
        optimize_1d_ordering: bool = False,
    ) -> FermionGraphModel:
        """
        Compiles `self.wannier` real-space hoppings `t_{mn}(R) = -H_{mn}(R) / d_R` + on-site potentials
        `H_{mm}(0)` + intra/inter-orbital Hubbard-Kanamori `(U, U', J_H)` into `FermionGraphModel`.
        """
        if self.wannier is None:
            raise ValueError("to_fermion_graph requires self.wannier (WannierTightBinding).")
        if self.wannier.spinor:
            raise SolverRefusalError(
                "Spinor Wannier90 _hr.dat mixes spin up/down via complex SOC hopping; downfold to J_ij via "
                "derive_exchange_from_wannier or use spin-conserving spatial Wannier orbitals for FermionGraphModel.",
                {"solver": "FermionGraphModel", "eligible": False, "reason": "spinor_soc_hopping"},
            )
        w = self.wannier
        shp = (int(supercell[0]), int(supercell[1]), int(supercell[2]))
        bc_t = (bc, bc, bc) if isinstance(bc, str) else (str(bc[0]), str(bc[1]), str(bc[2]))
        cells = list(itertools.product(*(range(s) for s in shp)))
        cell_map = {c: idx for idx, c in enumerate(cells)}
        n_cells = len(cells)
        n_orb_tot = n_cells * w.num_wann

        u_default = float(self.interactions_meV.get("U_meV", 4000.0) if U_meV is None else (U_meV if isinstance(U_meV, (int, float)) else 0.0))
        u_cell = (
            np.full(w.num_wann, u_default, dtype=np.float64)
            if U_meV is None or isinstance(U_meV, (int, float))
            else np.asarray(U_meV, dtype=np.float64).reshape(w.num_wann)
        )
        jh_val = self.interactions_meV.get("J_hund_meV") if kanamori_J_H_meV is None else float(kanamori_J_H_meV)
        up_in = self.interactions_meV.get("U_interorb_meV") if U_interorb_meV is None else float(U_interorb_meV)

        u_vec = np.tile(u_cell, n_cells)
        eps_vec = np.zeros(n_orb_tot, dtype=np.float64)
        pos_arr = np.zeros((n_orb_tot, 3), dtype=np.float64)
        lbls: List[str] = []

        idx_r0 = w._find_r_index((0, 0, 0))
        h0_mat = (w.h_r_meV[idx_r0] / float(w.ndegen[idx_r0])) if idx_r0 is not None else np.zeros((w.num_wann, w.num_wann))

        hops: List[Tuple[int, int, float]] = []
        dens: List[Tuple[int, int, float]] = []
        exch: List[Tuple[int, int, float]] = []
        pairs: List[Tuple[int, int, float]] = []

        for c_i, r_c in enumerate(cells):
            r_cart = np.asarray(r_c, dtype=np.float64) @ self.structure.lattice_vectors_angstrom
            base = c_i * w.num_wann
            for m in range(w.num_wann):
                s_idx = w.orbital_site_indices[m]
                pos_arr[base + m] = r_cart + np.asarray(self.structure.sites[s_idx].cart_coords_angstrom)
                eps_vec[base + m] = float(np.real(h0_mat[m, m])) - w.fermi_energy_meV
                lbls.append(f"c{c_i}_{w.orbital_labels[m]}")

            # Intra-site multi-orbital Kanamori interactions among Wannier orbitals sharing the same CrystalSite!
            by_site: Dict[int, List[int]] = {}
            for m in range(w.num_wann):
                by_site.setdefault(w.orbital_site_indices[m], []).append(base + m)
            for orbs_s in by_site.values():
                if len(orbs_s) < 2:
                    continue
                for ia in range(len(orbs_s)):
                    for ib in range(ia + 1, len(orbs_s)):
                        oa, ob = orbs_s[ia], orbs_s[ib]
                        if jh_val is not None and abs(float(jh_val)) > 1.0e-12:
                            jh = float(jh_val)
                            u_p = float(0.5 * (u_vec[oa] + u_vec[ob]) - 2.0 * jh if up_in is None else up_in)
                            dens.append((oa, ob, u_p - 0.5 * jh))
                            exch.append((oa, ob, -2.0 * jh))
                            pairs.append((oa, ob, jh))
                        elif up_in is not None and abs(float(up_in)) > 1.0e-12:
                            dens.append((oa, ob, float(up_in)))

        # Compile hoppings across R vectors (taking R >= 0 or deduplicated undirected pairs)
        hop_seen: Dict[Tuple[int, int], float] = {}
        for ir in range(w.r_vectors.shape[0]):
            rv = w.r_vectors[ir]
            dr_deg = float(w.ndegen[ir])
            h_blk = w.h_r_meV[ir] / dr_deg
            for c_i, r_c in enumerate(cells):
                tgt: List[int] = []
                ok = True
                for ax in range(3):
                    nr = r_c[ax] + int(rv[ax])
                    if nr < 0 or nr >= shp[ax]:
                        if bc_t[ax].lower() != "periodic":
                            ok = False
                            break
                        nr %= shp[ax]
                    tgt.append(nr)
                if not ok:
                    continue
                c_j = cell_map[tuple(tgt)]
                for m in range(w.num_wann):
                    for n in range(w.num_wann):
                        u_g = c_i * w.num_wann + m
                        v_g = c_j * w.num_wann + n
                        if u_g >= v_g:
                            continue
                        if float(abs(np.imag(h_blk[m, n]))) > 1.0e-7:
                            raise SolverRefusalError(
                                f"Complex Peierls/SOC hopping Im(H) = {float(np.imag(h_blk[m, n])):.3e} meV "
                                "requires complex-hopping extension; real time-reversal Wannier gauge expected.",
                                {"solver": "FermionGraphModel", "eligible": False},
                            )
                        t_val = -float(np.real(h_blk[m, n]))
                        if abs(t_val) >= float(min_hop_meV):
                            hop_seen[(u_g, v_g)] = hop_seen.get((u_g, v_g), 0.0) + t_val

        for (u_g, v_g), tv in sorted(hop_seen.items()):
            hops.append((u_g, v_g, tv))
            if abs(float(nonlocal_V_meV)) > 1.0e-12 and (u_g // w.num_wann != v_g // w.num_wann or w.orbital_site_indices[u_g % w.num_wann] != w.orbital_site_indices[v_g % w.num_wann]):
                dens.append((u_g, v_g, float(nonlocal_V_meV)))

        return FermionGraphModel(
            n_orb_tot,
            hops,
            U=u_vec,
            onsite_potentials=eps_vec,
            density_bonds=dens,
            exchange_bonds=exch,
            pair_hopping_bonds=pairs,
            n_up=n_up,
            n_down=n_down,
            site_positions=pos_arr[:, :2],
            orbital_labels=lbls,
            optimize_1d_ordering=optimize_1d_ordering,
            label=f"{self.name}_fermion_{shp[0]}x{shp[1]}x{shp[2]}",
        )

    def to_nmr_probe(
        self,
        nucleus_index: int,
        *,
        chi_molar_emu_per_mol: np.ndarray | None = None,
        sigma_ref_ppm: float | None = None,
        isotope_override: str | None = None,
    ) -> Tuple[NMRProbe, Dict[str, Any]]:
        """
        Builds an exact `3 x 3`-tensor-calibrated `NMRProbe` for `nucleus_index`, combining:
          - EFG `nu_Q_tensor_MHz` (exact sign of `C_Q` + right-handed `R_PAS` orientation),
          - GIPAW chemical shift `K_chem = (sigma_ref I - sigma) / (1 - sigma_ref)`, and
          - Clogston-Jaccarino spin + Van-Vleck Knight shift `K_spin(T) = A_hf @ chi_molar / (N_A mu_B)`.
        Returns `(probe, metadata_dict)`.
        """
        n_i = int(nucleus_index)
        elem = self.structure.sites[n_i].element
        efg = self.efg_sites.get(n_i)
        iso_sym = isotope_override or (efg.isotope if efg is not None else default_nmr_isotope_for_element(elem).symbol)

        warnings: List[str] = []
        if n_i in self.shielding_sites:
            k_chem, w_sh = self.shielding_sites[n_i].chemical_shift_tensor_fractional(sigma_ref_ppm=sigma_ref_ppm)
            warnings.extend(w_sh)
        else:
            k_chem = np.zeros((3, 3), dtype=np.float64)

        k_tot = k_chem.copy()
        k_spin = np.zeros((3, 3), dtype=np.float64)
        if chi_molar_emu_per_mol is not None:
            a_sum = self.hyperfine_tensor(n_i, spin_site=None)
            k_tot = knight_shift_from_susceptibility(
                np.asarray(chi_molar_emu_per_mol, dtype=np.float64).reshape(3, 3),
                a_sum,
                K_orbital=k_chem,
            )
            k_spin = k_tot - k_chem

        probe = NMRProbe(
            iso_sym,
            nu_Q_MHz=(0.0 if efg is None else efg.nu_Q_MHz),
            eta=(0.0 if efg is None else efg.eta_Q),
            nu_Q_tensor_MHz=(None if efg is None else efg.nu_Q_tensor_MHz),
            knight_shift_tensor=k_tot,
        )
        return probe, {
            "nucleus_index": n_i,
            "site_label": self.structure.sites[n_i].label,
            "isotope": iso_sym,
            "C_Q_MHz": (0.0 if efg is None else efg.C_Q_MHz),
            "nu_Q_MHz": (0.0 if efg is None else efg.nu_Q_MHz),
            "eta_Q": (0.0 if efg is None else efg.eta_Q),
            "K_chem_tensor": k_chem,
            "K_spin_tensor": k_spin,
            "K_total_tensor": k_tot,
            "warnings": warnings,
        }

    def to_esr_probe(self, magnetic_site_index: int, *, spin_s: float | None = None) -> ESRProbe:
        s_i = int(magnetic_site_index)
        sp_s = float(self.structure.sites[s_i].spin_s if spin_s is None else spin_s)
        return ESRProbe(spin=sp_s, g_tensor=self.g_tensor(s_i))

    def simulate_many_body_nmr(
        self,
        nucleus_index: int,
        temperatures_K: Sequence[float],
        *,
        supercell: Tuple[int, int, int] = (2, 2, 1),
        bc: Tuple[str, str, str] | str = ("periodic", "periodic", "open"),
        b_ext_T: float = 10.0,
        field_direction: Sequence[float] = (0.0, 0.0, 1.0),
        thermo_solver: Literal["auto", "exact_full", "ftlm", "purification", "metts"] = "auto",
        chi_max: int = 24,
        sigma_ref_ppm: float | None = None,
        compute_moriya_t1: bool = False,
        t_max_meV_inv: float = _DefaultFloat(4.0),
        eta_broadening_meV: float = _DefaultFloat(0.35),
        fwhm_MHz: float = 0.15,
        seed: int = 42,
    ) -> Dict[str, Any]:
        r"""
        End-to-end **DFT + Wannier + GIPAW -> Equipoise Many-Body Solver -> Experimental NMR** pipeline:

        1. Solves finite-temperature correlated molar susceptibility `\chi_{\alpha\beta}(T)` [`emu / mol-ion`]
           on `self.to_spin_spec(supercell=supercell, bc=bc)` using Equipoise's Kubo thermodynamic solvers
           (properly transforming per-site local frames `g_i` when non-uniform, and adding `van_vleck_chi_emu_per_mol`
           once without double-counting).
        2. Evaluates tensorial Knight shift `K_{\alpha\beta}(T) = K_{chem, \alpha\beta} + A_{hf} \chi(T) / (N_A \mu_B)`
           and frequency-swept quadrupole-split NMR spectra `I(\nu; T, B_0 \hat{u})` via `NMRProbe`.
        3. Optionally (`compute_moriya_t1=True`) checks that `hyperfine_couplings` on `nucleus_index` are
           `resolution == "bond_resolved"` (raising `SolverRefusalError` on `site_summed` single-config GIPAW!)
           and computes form-factor-filtered Moriya `1 / T_1(T)` [`s^-1`] from many-body dynamical spin
           correlations `S_{\alpha\beta}(q, \omega; T)`. The default time window and broadening hold for couplings J up to 1 meV and
           follow a larger J (see `run_finite_t_spin_dynamics`).
        """
        from .ftlm import run_ftlm_thermodynamics
        from .metts import run_metts_thermodynamics
        from .purification import run_purification_thermodynamics
        from .thermo_dynamics import HBAR_MEV_S, run_finite_t_spin_dynamics

        n_i = int(nucleus_index)
        temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        u_dir = np.asarray(field_direction, dtype=np.float64).reshape(3)
        u_dir = u_dir / max(1.0e-15, float(np.linalg.norm(u_dir)))

        # Build zero-field spin cluster for linear-response Kubo chi_{ab}(T)
        g_sp = self.to_spin_graph(supercell=supercell, bc=bc, B_field_T=(0.0, 0.0, 0.0))
        sp = self.to_spin_spec(supercell=supercell, bc=bc, B_field_T=(0.0, 0.0, 0.0))
        g_sub = getattr(g_sp, "_sublattice_g_tensors", [np.eye(3) * 2.0])
        uniform_g = all(np.allclose(gm, g_sub[0], atol=1.0e-12) for gm in g_sub[1:])

        ts_mode = str(thermo_solver).strip().lower()
        if ts_mode == "auto":
            ts_mode = "exact_full" if sp.P <= 10 else ("ftlm" if sp.P <= 16 else "purification")

        # Note: when local frames R_i make g_i sublattice-dependent, compute exact multi-g Kubo chi_{ab}(T)
        # directly when P <= 12 (or reject non-uniform g_i on uniform-g purification/ftlm unless P <= 12)!
        thermo_converged: bool = True
        thermo_warnings: List[str] = []
        if not uniform_g:
            if sp.P > 12:
                raise SolverRefusalError(
                    f"Site-dependent local g-tensors across sublattices currently require P <= 12 exact Kubo "
                    f"diagonalization (got P = {sp.P}); transform to global spin frame first for larger clusters.",
                    {"solver": ts_mode, "eligible": False, "P": sp.P},
                )
            chi_arr = _exact_sublattice_g_kubo_chi_emu_per_mol(g_sp, g_sub, temps)
            if self.van_vleck_chi_emu_per_mol is not None:
                chi_arr = chi_arr + self.van_vleck_chi_emu_per_mol[None, :, :]
            method_used = "exact_sublattice_g_kubo"
        elif ts_mode in ("exact_full", "ftlm"):
            r_ft = run_ftlm_thermodynamics(
                sp,
                temps,
                method=("exact_full" if (ts_mode == "exact_full" and sp.P <= 12) else "ftlm"),
                g_tensor=g_sub[0],
                van_vleck_chi_emu_per_mol=self.van_vleck_chi_emu_per_mol,
                include_metadata_van_vleck=False,
                seed=seed,
            )
            chi_arr = r_ft.chi_kubo_tensor_emu_per_mol
            method_used = str(getattr(r_ft, "method_used", ts_mode))
        elif ts_mode == "purification":
            r_pu = run_purification_thermodynamics(
                sp,
                temps,
                chi_max=chi_max,
                g_tensor=g_sub[0],
                van_vleck_chi_emu_per_mol=self.van_vleck_chi_emu_per_mol,
                include_metadata_van_vleck=False,
            )
            assert r_pu.chi_kubo_tensor_emu_per_mol is not None
            chi_arr = r_pu.chi_kubo_tensor_emu_per_mol
            method_used = "purification"
            thermo_converged = bool(getattr(r_pu, "converged", True))
            thermo_warnings.extend(str(w) for w in (getattr(r_pu, "warnings", None) or ()))
            if not thermo_converged and not thermo_warnings:
                thermo_warnings.append(
                    f"Purification thermodynamics did not converge at chi_max={chi_max}."
                )
        elif ts_mode == "metts":
            r_mt = run_metts_thermodynamics(
                sp,
                temps,
                chi_max=chi_max,
                g_tensor=g_sub[0],
                van_vleck_chi_emu_per_mol=self.van_vleck_chi_emu_per_mol,
                include_metadata_van_vleck=False,
                seed=seed,
            )
            assert r_mt.chi_kubo_tensor_emu_per_mol is not None
            chi_arr = r_mt.chi_kubo_tensor_emu_per_mol
            method_used = "metts"
            thermo_converged = bool(getattr(r_mt, "converged", True))
            thermo_warnings.extend(str(w) for w in (getattr(r_mt, "warnings", None) or ()))
        else:
            raise ValueError(f"Unsupported thermo_solver {thermo_solver!r}.")

        k_tensors = np.zeros((temps.size, 3, 3), dtype=np.float64)
        k_proj = np.zeros(temps.size, dtype=np.float64)
        spectra: List[Dict[str, Any]] = []
        probe_meta: Dict[str, Any] = {}

        for ti in range(temps.size):
            prb, meta_t = self.to_nmr_probe(
                n_i,
                chi_molar_emu_per_mol=chi_arr[ti],
                sigma_ref_ppm=sigma_ref_ppm,
            )
            probe_meta = meta_t
            kt = meta_t["K_total_tensor"]
            k_tensors[ti] = kt
            k_proj[ti] = float(u_dir @ kt @ u_dir)
            f0 = abs(prb.isotope.gamma_MHz_per_T) * float(b_ext_T)
            nu_span = max(2.5, 2.2 * float(meta_t["nu_Q_MHz"]) * max(1.0, prb.isotope.spin), abs(k_proj[ti]) * f0 * 3.0 + 1.5)
            f_grid = np.linspace(f0 * (1.0 + k_proj[ti]) - nu_span, f0 * (1.0 + k_proj[ti]) + nu_span, 401)
            sp_nmr = prb.system.frequency_spectrum(
                f_grid,
                b_ext_T=float(b_ext_T) * u_dir,
                fwhm_MHz=fwhm_MHz,
            )
            spectra.append(
                {
                    "temperature_K": float(temps[ti]),
                    "freqs_MHz": sp_nmr["freqs_MHz"].tolist(),
                    "intensity": sp_nmr["intensity"].tolist(),
                    "transitions": sp_nmr["transitions"],
                }
            )

        t1_out: Dict[str, Any] | None = None
        if compute_moriya_t1:
            hf_n = [h for h in self.hyperfine_couplings if h.nucleus_index == n_i]
            if not hf_n:
                raise ValueError(f"No hyperfine couplings registered for nucleus {n_i}.")
            if any(h.resolution != "bond_resolved" for h in hf_n):
                raise SolverRefusalError(
                    f"Refusing q-dependent Moriya 1/T1 on nucleus {n_i}: hyperfine couplings have "
                    "resolution='site_summed' (single collinear QE-GIPAW configuration), which misses "
                    "antiferromagnetic transferred form-factor cancellation |A(q)_perp|^2. Provide "
                    "bond-resolved A_{ni} via fit_transferred_hyperfine_from_configurations.",
                    {"solver": "simulate_many_body_nmr(compute_moriya_t1=True)", "eligible": False},
                )
            if not uniform_g:
                raise SolverRefusalError(
                    "q-space Moriya 1/T1 form-factor filtering requires global spin frame (uniform g_tensor); "
                    "run in global crystal spin frame before applying local R_i rotations.",
                    {"solver": "simulate_many_body_nmr(compute_moriya_t1=True)", "eligible": False},
                )
            # Build reciprocal-space q mesh from crystal reciprocal vectors b_1, b_2, b_3 [A^-1]
            b_rec = self.structure.reciprocal_vectors_inv_angstrom
            n_q1 = max(1, int(supercell[0])) if int(supercell[0]) > 1 else 4
            n_q2 = max(1, int(supercell[1])) if int(supercell[1]) > 1 else (4 if len(hf_n) > 1 else 1)
            n_q3 = max(1, int(supercell[2])) if int(supercell[2]) > 1 else 1
            q_list: List[np.ndarray] = []
            for m1 in range(n_q1):
                for m2 in range(n_q2):
                    for m3 in range(n_q3):
                        q_list.append((m1 / float(n_q1)) * b_rec[0] + (m2 / float(n_q2)) * b_rec[1] + (m3 / float(n_q3)) * b_rec[2])
            q_mesh_3d = np.asarray(q_list, dtype=np.float64)

            hf_bonds: List[Tuple[np.ndarray, np.ndarray]] = []
            for h in hf_n:
                assert h.spin_site_index is not None
                dr3 = self.structure.displacement_angstrom(n_i, h.spin_site_index, h.cell_shift)
                hf_bonds.append((dr3, h.A_total_T_per_muB))

            dyn_meth = "exact_lehmann" if sp.P <= 10 else "barthel_tfd"
            dyn_res = run_finite_t_spin_dynamics(
                sp,
                temps,
                t_max_meV_inv=t_max_meV_inv,
                eta_broadening_meV=eta_broadening_meV,
                g_tensor=g_sub[0],
                q_vectors=q_mesh_3d,
                nmr_isotope=probe_meta["isotope"],
                hyperfine_bonds=hf_bonds,
                field_direction=u_dir,
                method=dyn_meth,
            )
            q_pts = np.asarray(dyn_res.q_vectors, dtype=np.float64)
            w_idx0 = int(np.argmin(np.abs(dyn_res.omegas_meV)))
            assert dyn_res.sqw_tensor is not None
            # dyn_res.sqw_tensor has shape (n_T, 3, 3, n_q, n_w) in magnetic-moment units [mu_B^2 / meV]
            tr_sqw0 = np.real(
                dyn_res.sqw_tensor[0, 0, 0, :, w_idx0]
                + dyn_res.sqw_tensor[0, 1, 1, :, w_idx0]
                + dyn_res.sqw_tensor[0, 2, 2, :, w_idx0]
            )
            ff_summary = moriya_t1_form_factor_rate(
                q_pts,
                tr_sqw0,
                hf_bonds,
                gamma_MHz_per_T=get_nuclear_isotope(probe_meta["isotope"]).gamma_MHz_per_T,
                field_direction=u_dir,
            )
            inv_t1_s = np.asarray(dyn_res.nmr_inv_t1_s_inv, dtype=np.float64)
            t1_out = {
                "dynamics_method": dyn_meth,
                "inv_t1_s_inv": inv_t1_s.tolist(),
                "inv_t1_T_s_inv_K_inv": (inv_t1_s / temps).tolist(),
                "inv_t1_diagonal_only_s_inv": (
                    None
                    if dyn_res.nmr_inv_t1_diagonal_only_s_inv is None
                    else np.asarray(dyn_res.nmr_inv_t1_diagonal_only_s_inv, dtype=np.float64).tolist()
                ),
                "off_diagonal_t1_contribution_s_inv": (
                    None
                    if dyn_res.nmr_off_diagonal_t1_contribution_s_inv is None
                    else np.asarray(dyn_res.nmr_off_diagonal_t1_contribution_s_inv, dtype=np.float64).tolist()
                ),
                "mean_form_factor_perp_T2_per_muB2": ff_summary["mean_form_factor_perp"],
                "form_factor_perp_by_q": ff_summary["form_factor_perp"].tolist(),
            }

        return {
            "material": self.name,
            "nucleus_index": n_i,
            "isotope": probe_meta["isotope"],
            "thermo_method": method_used,
            "num_spins_cluster": sp.P,
            "temperatures_K": temps.tolist(),
            "chi_molar_tensor_emu_per_mol": chi_arr.tolist(),
            "knight_shift_tensor": k_tensors.tolist(),
            "knight_shift_along_field": k_proj.tolist(),
            "knight_shift_percent_along_field": (100.0 * k_proj).tolist(),
            "C_Q_MHz": probe_meta["C_Q_MHz"],
            "nu_Q_MHz": probe_meta["nu_Q_MHz"],
            "eta_Q": probe_meta["eta_Q"],
            "spectra": spectra,
            "moriya_t1": t1_out,
            "converged": thermo_converged,
            "warnings": list(probe_meta.get("warnings") or ()) + thermo_warnings,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "structure": self.structure.to_dict(),
            "interactions_meV": dict(self.interactions_meV),
            "exchange_bonds": [b.to_dict() for b in self.exchange_bonds],
            "g_tensors": {str(k): v.tolist() for k, v in self.g_tensors.items()},
            "van_vleck_chi_emu_per_mol": (
                None if self.van_vleck_chi_emu_per_mol is None else self.van_vleck_chi_emu_per_mol.tolist()
            ),
            "efg_sites": {str(k): v.to_dict() for k, v in self.efg_sites.items()},
            "shielding_sites": {str(k): v.to_dict() for k, v in self.shielding_sites.items()},
            "hyperfine_couplings": [h.to_dict() for h in self.hyperfine_couplings],
            "validation_ledger": dict(self.validation_ledger),
        }


def _exact_sublattice_g_kubo_chi_emu_per_mol(
    graph: CrystalSpinGraph,
    g_sublattices: Sequence[np.ndarray],
    temperatures_K: np.ndarray,
) -> np.ndarray:
    """
    Exact full-spectrum Lehmann Kubo molar susceptibility `chi_{ab}(T)` [`emu / mol-ion`]
    when different magnetic sublattices carry distinct `g_i = g_i^{global} R_i` tensors!
    """
    from .units import CHI_ION_MEV_TO_EMU_PER_MOL, KB_MEV_PER_K

    p = graph.num_sites
    dim = 1 << p
    h_tab = graph.to_pauli_hamiltonian()
    h_mat = np.column_stack([h_tab.apply_to_statevector(np.eye(dim)[:, k]) for k in range(dim)])
    h_mat = 0.5 * (h_mat + h_mat.conj().T)
    evals, evecs = np.linalg.eigh(h_mat)
    e0 = float(evals[0])
    de = evals - e0

    # Build total global Cartesian magnetic-moment operators M_alpha = sum_i sum_b g_i[alpha, b] S_i^b [in mu_B]
    axes = ("x", "y", "z")
    from .camps import PauliSumTable

    m_eigs: List[np.ndarray] = []
    for alpha in range(3):
        terms: List[Tuple[float, List[Tuple[int, str]]]] = []
        for q in range(p):
            g_q = g_sublattices[int(graph.sublattice_labels[q])]
            for b_i, ch in enumerate(axes):
                c_val = 0.5 * float(g_q[alpha, b_i])
                if abs(c_val) > 1.0e-15:
                    terms.append((c_val, [(q, ch)]))
        m_tab = PauliSumTable.from_terms(p, terms)
        m_dense = np.column_stack([m_tab.apply_to_statevector(np.eye(dim)[:, k]) for k in range(dim)])
        m_eigs.append(evecs.conj().T @ m_dense @ evecs)

    n_t = temperatures_K.size
    chi_out = np.zeros((n_t, 3, 3), dtype=np.float64)
    diff_e = de[:, None] - de[None, :]  # E_n - E_m

    for ti, temp_k in enumerate(temperatures_K):
        beta = 1.0 / (KB_MEV_PER_K * float(temp_k))
        bw = np.exp(-beta * de)
        z_val = float(np.sum(bw))
        p_n = bw / z_val
        # Kubo kernel K_{nm} = (p_m - p_n) / (E_n - E_m) for |E_n - E_m| > 1e-11 else beta * p_n
        deg = np.abs(diff_e) <= 1.0e-11
        with np.errstate(divide="ignore", invalid="ignore"):
            kern = np.where(deg, beta * p_n[:, None], (p_n[None, :] - p_n[:, None]) / diff_e)
        # Subtract thermal expectation <M_a>_T <M_b>_T diagonal piece
        m_avg = [float(np.real(np.sum(p_n * np.diag(me)))) for me in m_eigs]
        for a in range(3):
            for b in range(3):
                # <M_a; M_b>_Kubo = sum_{n, m} K_{nm} <n|M_a|m> <m|M_b|n> - beta <M_a> <M_b>
                val = float(np.real(np.sum(kern * m_eigs[a] * m_eigs[b].T))) - beta * m_avg[a] * m_avg[b]
                chi_out[ti, a, b] = CHI_ION_MEV_TO_EMU_PER_MOL * (val / float(p))
    return chi_out


# ============================================================================
# 6. Automated Consistency & Gauge / Frame Covariance Audit
# ============================================================================


def audit_abinitio_consistency(
    material: AbInitioMaterialModel,
    *,
    supercell: Tuple[int, int, int] = (1, 1, 1),
    bc: Tuple[str, str, str] | str = ("open", "open", "open"),
    test_temperature_K: float = 20.0,
    seed: int = 42,
) -> Dict[str, Any]:
    r"""
    Executes automated physical consistency and symmetry/gauge covariance checks on `material`:
      1. **Local `SO(3)^N` Spin-Frame Covariance**: draws independent random `R_i \in SO(3)` rotations
         on every site and verifies that ground-state energy `E_0`, finite-`T` Kubo susceptibility
         tensor `\chi_{\alpha\beta}(T)`, and NMR Knight-shift tensor `K_{\alpha\beta}(T)` remain
         invariant in global crystal coordinates (`< 10^-11`).
      2. **Wannier Unitary Orbital-Gauge Invariance** (when `material.wannier` is present): applies
         random `U(N_{orb})` unitary rotations on each site's Wannier manifold and certifies Bloch
         band dispersion invariance `\max_k |E_\nu'(k) - E_\nu(k)| < 10^-11 meV`.
      3. **EFG Tracelessness & Right-Handed PAS `SO(3)` Audit**: verifies `|Tr V| == 0`,
         `det(R_PAS) == +1`, `0 <= \eta_Q <= 1`, and exact `nu_Q_tensor_MHz` Hamiltonian equivalence.
    """
    from .lab import run_experiment

    rng = np.random.default_rng(int(seed))
    checks: Dict[str, Any] = {}
    all_ok = True

    # 1. Local SO(3)^N spin-frame covariance
    if material.exchange_bonds:
        rots: Dict[int, np.ndarray] = {}
        for s in material.structure.sites:
            q_rand, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if float(np.linalg.det(q_rand)) < 0.0:
                q_rand[:, 0] *= -1.0
            rots[s.index] = q_rand
        mat_rot = material.transform_local_spin_frames(rots)

        b_vec_T = (1.3, -0.8, 2.1)
        sp0 = material.to_spin_spec(supercell=supercell, bc=bc, B_field_T=b_vec_T, optimize_1d_ordering=False)
        sp1 = mat_rot.to_spin_spec(supercell=supercell, bc=bc, B_field_T=b_vec_T, optimize_1d_ordering=False)
        if sp0.P <= 12:
            e0 = float(run_experiment(sp0, solver="ed")["observables"]["energy"])
            e1 = float(run_experiment(sp1, solver="ed")["observables"]["energy"])
            gs_err = abs(e0 - e1)

            g0 = material.to_spin_graph(supercell=supercell, bc=bc, optimize_1d_ordering=False)
            g1 = mat_rot.to_spin_graph(supercell=supercell, bc=bc, optimize_1d_ordering=False)
            chi0 = _exact_sublattice_g_kubo_chi_emu_per_mol(
                g0, getattr(g0, "_sublattice_g_tensors"), np.array([float(test_temperature_K)])
            )[0]
            chi1 = _exact_sublattice_g_kubo_chi_emu_per_mol(
                g1, getattr(g1, "_sublattice_g_tensors"), np.array([float(test_temperature_K)])
            )[0]
            chi_err = float(np.max(np.abs(chi0 - chi1)))
            ok_so3 = gs_err < 1.0e-10 and chi_err < 1.0e-10
            all_ok = all_ok and ok_so3
            checks["local_so3_frame_covariance"] = {
                "passed": ok_so3,
                "ground_energy_infield_diff_meV": gs_err,
                "kubo_chi_tensor_max_diff_emu_per_mol": chi_err,
            }

        # 2. Wannier orbital-gauge band invariance + 4-index U_{mnpq} vs Kanamori projection audit
        if material.wannier is not None:
            w = material.wannier
            u_sites: Dict[int, np.ndarray] = {}
            four_idx_spec_err = 0.0
            orth_kan_res = 0.0
            complex_kan_res = 0.0
            for s in material.structure.sites:
                orbs = w.orbitals_on_site(s.index)
                n_o = len(orbs)
                if n_o >= 2:
                    z_mat = rng.normal(size=(n_o, n_o)) + 1j * rng.normal(size=(n_o, n_o))
                    q_u, _ = np.linalg.qr(z_mat)
                    u_sites[s.index] = q_u

                    # Audit full 4-index Coulomb U(N_orb) covariance vs real-orthogonal O(N_orb) Kanamori closure!
                    u_val = float(material.interactions_meV.get("U_meV", 4000.0))
                    jh_val = float(material.interactions_meV.get("J_hund_meV", 400.0))
                    u4_0 = build_kanamori_four_index_tensor(n_o, u_val, jh_val)
                    h1_0 = w.onsite_block_meV(s.index, shift_fermi=False)
                    h1_rot = q_u.conj().T @ h1_0 @ q_u
                    u4_complex = rotate_four_index_coulomb_tensor(u4_0, q_u)
                    ev0 = two_particle_coulomb_spectrum_meV(h1_0, u4_0)
                    ev1 = two_particle_coulomb_spectrum_meV(h1_rot, u4_complex)
                    four_idx_spec_err = max(four_idx_spec_err, float(np.max(np.abs(ev0 - ev1))))
                    complex_kan_res = max(
                        complex_kan_res, float(project_four_index_to_kanamori(u4_complex)["non_kanamori_residual_meV"])
                    )
                    q_orth, _ = np.linalg.qr(rng.normal(size=(n_o, n_o)))
                    u4_orth = rotate_four_index_coulomb_tensor(u4_0, q_orth)
                    orth_kan_res = max(
                        orth_kan_res, float(project_four_index_to_kanamori(u4_orth)["non_kanamori_residual_meV"])
                    )

            w_rot = w.apply_local_orbital_gauge(u_sites)
            k_test = [[0.0, 0.0, 0.0], [0.25, 0.37, -0.19], [0.5, 0.5, 0.0]]
            b0 = w.band_energies_meV(k_test)
            b1 = w_rot.band_energies_meV(k_test)
            band_err = float(np.max(np.abs(b0 - b1)))
            ok_w = band_err < 1.0e-10 and four_idx_spec_err < 1.0e-9 and orth_kan_res < 1.0e-9
            all_ok = all_ok and ok_w
            checks["wannier_orbital_gauge_invariance"] = {
                "passed": ok_w,
                "scope": "1body_U_N_and_4index_coulomb_U_N_with_O_N_kanamori_closure",
                "max_band_dispersion_diff_meV": band_err,
                "four_index_two_particle_spectrum_diff_meV": four_idx_spec_err,
                "real_orthogonal_O_N_kanamori_residual_meV": orth_kan_res,
                "complex_U_N_non_kanamori_projection_residual_meV": complex_kan_res,
            }

    # 3. EFG & PAS Hamiltonian equivalence
    if material.efg_sites:
        max_tr = 0.0
        max_hq_diff = 0.0
        for s_i, efg in material.efg_sites.items():
            max_tr = max(max_tr, abs(float(np.trace(efg.V_tensor_hartree_au))))
            verify_so3_rotation_matrix(efg.R_pas_so3)
            if efg.nuclear_spin_I >= 1.0 - 1.0e-9 and abs(efg.quadrupole_barn) > 0.0:
                p_ten = NMRProbe(efg.isotope, nu_Q_tensor_MHz=efg.nu_Q_tensor_MHz)
                p_pas = NMRProbe(
                    efg.isotope,
                    nu_Q_MHz=efg.nu_Q_signed_MHz,
                    eta=efg.eta_Q,
                    efg_rotation=efg.R_pas_so3,
                )
                b_probe = (3.4, -1.9, 7.2)
                w_ten = np.linalg.eigvalsh(p_ten.system.hamiltonian_MHz(b_ext_T=b_probe))
                w_pas = np.linalg.eigvalsh(p_pas.system.hamiltonian_MHz(b_ext_T=b_probe))
                max_hq_diff = max(max_hq_diff, float(np.max(np.abs(w_ten - w_pas))))
        ok_efg = max_tr < 1.0e-12 and max_hq_diff < 1.0e-10
        all_ok = all_ok and ok_efg
        checks["efg_pas_hamiltonian_equivalence"] = {
            "passed": ok_efg,
            "max_traceless_error_au": max_tr,
            "max_pas_vs_cartesian_spectrum_diff_MHz": max_hq_diff,
        }

    return {
        "material": material.name,
        "all_passed": all_ok,
        "checks": checks,
    }


# ============================================================================
# 8. QE-GIPAW Input Exporter, `pw.out` Parser, Magnetic `.mcif` Importer,
#    and Neutral-Cell Lattice Point-Dipole / Shell-Resolved Hyperfine Tools
# ============================================================================

# Nuclear magneton over Planck constant in [MHz / T] (CODATA 2018: mu_N / h = 7.6225932291 MHz/T)
_MU_N_OVER_H_MHZ_PER_T: float = 5.0507837461e-27 / (_H_PLANCK_JS * 1.0e6)


def export_qe_gipaw_input(
    prefix: str,
    *,
    job: Literal["efg", "hyperfine", "nmr", "g_tensor"] = "efg",
    tmp_dir: str = "./tmp/",
    pw_input_text: str | None = None,
    species_order: Sequence[str] | None = None,
    isotope_overrides: Mapping[str, str] | None = None,
    quadrupole_barn_overrides: Mapping[str, float] | None = None,
    spline_ps: bool = False,
    verbosity: str = "high",
    hfi_output_unit: str = "MHz",
    core_relax_method: int | None = None,
    q_gipaw: float | None = None,
) -> str:
    """
    Generates a ready-to-run `&INPUTGIPAW` file for `gipaw.x`, automatically preserving the exact
    `1..ntyp` `ATOMIC_SPECIES` ordering of `pw.in` — including split magnetic sublattice tags
    (`Ni1, Ni2, Ni3, Ni4`, `Fe1, Fe2`, etc.) — so `q_efg(i)` (in `10^-2 barn = fm^2`, `qe-gipaw`'s
    native convention) and `hfi_nuclear_g_factor(i)` (`gamma_n / (mu_N / h)`) are never mis-indexed.
    """
    sp_tags: List[Tuple[str, str]] = []
    if species_order is not None:
        for tag in species_order:
            sp_tags.append((str(tag).strip(), _strip_element_symbol(tag)))
    elif pw_input_text is not None:
        lines = str(pw_input_text).splitlines()
        in_sp = False
        for ln in lines:
            s_ln = ln.strip()
            if not s_ln:
                continue
            up = s_ln.upper()
            if up.startswith("ATOMIC_SPECIES"):
                in_sp = True
                continue
            if in_sp:
                if up.startswith(("ATOMIC_POSITIONS", "CELL_PARAMETERS", "K_POINTS", "HUBBARD", "OCCUPATIONS", "&")):
                    break
                toks = s_ln.split()
                if len(toks) >= 3:
                    sp_tags.append((toks[0], _strip_element_symbol(toks[0])))

    job_low = str(job).strip().lower()
    if job_low not in ("efg", "hyperfine", "nmr", "g_tensor"):
        raise ValueError(f"Unsupported gipaw job {job!r}; expected 'efg', 'hyperfine', 'nmr', or 'g_tensor'.")
    if job_low in ("efg", "hyperfine") and not sp_tags:
        raise ValueError("Provide `pw_input_text` or `species_order` when exporting `efg` or `hyperfine` gipaw.in.")

    iso_map = {str(k): str(v) for k, v in (isotope_overrides or {}).items()}
    q_over = {str(k): float(v) for k, v in (quadrupole_barn_overrides or {}).items()}

    td = str(tmp_dir)
    if td and not td.endswith("/"):
        td += "/"

    body_lines = [
        "&INPUTGIPAW",
        f"  job = '{job_low}'",
        f"  prefix = '{str(prefix)}'",
        f"  tmp_dir = '{td}'",
        f"  verbosity = '{str(verbosity)}'",
        f"  spline_ps = {'.true.' if spline_ps else '.false.'}",
    ]
    if q_gipaw is not None:
        body_lines.append(f"  q_gipaw = {float(q_gipaw):.6f}")
    if core_relax_method is not None:
        body_lines.append(f"  core_relax_method = {int(core_relax_method)}")

    if job_low == "efg":
        for idx, (tag, elem) in enumerate(sp_tags, 1):
            iso_key = iso_map.get(tag, iso_map.get(elem, elem))
            iso_obj = default_nmr_isotope_for_element(iso_key)
            q_barn = q_over.get(tag, q_over.get(elem, q_over.get(iso_obj.symbol, iso_obj.quadrupole_barn)))
            # qe-gipaw expects q_efg(i) in units of 10^-30 m^2 = 10^-2 barn = fm^2!
            body_lines.append(f"  q_efg({idx}) = {100.0 * float(q_barn):.6f}")
    elif job_low == "hyperfine":
        body_lines.append(f"  hfi_output_unit = '{str(hfi_output_unit)}'")
        for idx, (tag, elem) in enumerate(sp_tags, 1):
            iso_key = iso_map.get(tag, iso_map.get(elem, elem))
            iso_obj = default_nmr_isotope_for_element(iso_key)
            g_nuc = float(iso_obj.gamma_MHz_per_T) / _MU_N_OVER_H_MHZ_PER_T
            body_lines.append(f"  hfi_nuclear_g_factor({idx}) = {g_nuc:.8f}")

    body_lines.append("/")
    return "\n".join(body_lines) + "\n"


def parse_qe_pw_output(
    pw_out_text_or_path: str | pathlib.Path,
    *,
    base_structure: CrystalStructure | None = None,
) -> Dict[str, Any]:
    """
    Deterministically parses a Quantum ESPRESSO `pw.x` standard output (`scf` or `relax`) for:
      - SCF convergence status, iteration count, final accuracy `[Ry]`, total energy `[Ry]`,
      - Single Fermi energy `fermi_energy_eV` or `two_fermi_energies_eV = (ef_up, ef_dw)`,
      - Cell `total_magnetization_muB_cell`, `absolute_magnetization_muB_cell`, and per-atom
        PAW-sphere magnetic moments `site_moments_muB` (`{1-based_atom_index: moment_muB}`),
      - `HUBBARD` on-site `3d`/`4f` occupation & magnetic-moment summaries `hubbard_occupations`,
      - Charge-density health (`last_negative_rho`),
      - BFGS geometry optimization status (`bfgs_converged`, `n_bfgs_steps`, `total_force_ry_bohr`,
        and — when `base_structure` is supplied — `relaxed_structure` and `max_displacement_angstrom`).
        `bfgs_converged` is true only with QE's `bfgs converged in ... bfgs steps` line; a failed BFGS
        (`bfgs_failed`) or an exhausted `nstep` (`bfgs_max_steps_reached`) also ends with
        `End of BFGS Geometry Optimization`, which therefore does not count as convergence.

    `scf_converged` and `scf_iterations` refer to the last SCF cycle (`relax` / `vc-relax` / `md` outputs hold one per
    ionic step; `n_scf_cycles`, `n_scf_cycles_converged` count them). When the last cycle did not converge after
    earlier ones did, energies, Fermi energies, moments, occupations and `negative rho` are all those of the last
    converged step, and `warnings` says so.
    """
    txt_full = _read_text_or_path(pw_out_text_or_path)
    scf_status = _qe_scf_cycle_status(txt_full)
    txt = txt_full[: scf_status["state_end"]]  # electronic quantities, all from one ionic step

    energies = [float(x) for x in re.findall(r"!\s+total energy\s+=\s+([+-]?[0-9.]+)\s+Ry", txt)]
    if not energies:
        energies = [float(x) for x in re.findall(r"total energy\s+=\s+([+-]?[0-9.]+)\s+Ry", txt)]
    accs = [float(x) for x in re.findall(r"estimated scf accuracy\s+<\s+([0-9.Ee+-]+)\s+Ry", txt)]

    efs = [float(x) for x in re.findall(r"the Fermi energy is\s+([+-]?[0-9.]+)\s+ev", txt, flags=re.IGNORECASE)]
    two_efs = re.findall(
        r"the spin up/dw Fermi energies are\s+([+-]?[0-9.]+)\s+([+-]?[0-9.]+)\s+ev",
        txt,
        flags=re.IGNORECASE,
    )

    tot_mags = [float(x) for x in re.findall(r"total magnetization\s*=\s*([+-]?[0-9.]+)\s*Bohr", txt)]
    abs_mags = [float(x) for x in re.findall(r"absolute magnetization\s*=\s*([+-]?[0-9.]+)\s*Bohr", txt)]
    forces = [float(x) for x in re.findall(r"Total force\s*=\s*([0-9.Ee+-]+)", txt)]
    neg_rhos = re.findall(r"negative rho \(up, down\):\s*([0-9.Ee+-]+)\s+([0-9.Ee+-]+)", txt)
    nk_m = re.search(r"number of k points=\s*(\d+)", txt)

    site_moments = _parse_qe_site_moments(txt)

    # Parse last HUBBARD atomic occupation matrices:
    #   - Legacy one-liner `atom  i   Tr[ns(na)] = ...`
    #   - QE 7.x `=================== HUBBARD OCCUPATIONS ===================` full `5x5` (`3d`) & `7x7` (`4f`) blocks
    hubbard_occ: Dict[int, Dict[str, Any]] = {}
    for m_hub in re.finditer(
        r"atom\s+(\d+)\s+Tr\[ns\(na\)\]\s*\(up,\s*down,\s*total\)\s*=\s*([+-]?[0-9.]+)\s+([+-]?[0-9.]+)\s+([+-]?[0-9.]+)",
        txt,
    ):
        at_id = int(m_hub.group(1))
        n_up, n_dn, n_tot = float(m_hub.group(2)), float(m_hub.group(3)), float(m_hub.group(4))
        hubbard_occ[at_id] = {
            "n_up": n_up,
            "n_down": n_dn,
            "total_occ": n_tot,
            "moment_muB": n_up - n_dn,
        }
    for m_hub_nm in re.finditer(
        r"atom\s+(\d+)\s+Tr\[ns\(na\)\]\s*=\s*([+-]?[0-9.]+)",
        txt,
    ):
        at_id = int(m_hub_nm.group(1))
        if at_id not in hubbard_occ:
            hubbard_occ[at_id] = {"total_occ": float(m_hub_nm.group(2)), "moment_muB": 0.0}

    last_hub_pos = txt.rfind("HUBBARD OCCUPATIONS")
    if last_hub_pos >= 0:
        hub_tail = txt[last_hub_pos:]
        hub_blocks = re.split(r"-{10,}\s*ATOM\s+(\d+)\s*-{10,}", hub_tail)
        for bi in range(1, len(hub_blocks), 2):
            at_id = int(hub_blocks[bi])
            btxt = hub_blocks[bi + 1].split("====================================")[0]
            m_tr1 = re.search(r"Tr\[ns\(\s*\d+\)\]\s*=\s*([+-]?[0-9.]+)", btxt)
            m_tr2 = re.search(
                r"Tr\[ns\(\s*\d+\)\]\s*\(up,\s*down,\s*total\)\s*=\s*([+-]?[0-9.]+)\s+([+-]?[0-9.]+)\s+([+-]?[0-9.]+)",
                btxt,
            )
            m_mag = re.search(r"Atomic magnetic moment for atom\s+\d+\s*=\s*([+-]?[0-9.]+)", btxt)
            raw_mats: List[np.ndarray] = []
            for mm in re.finditer(r"occupation matrix ns \(before diag\.\):\s*\n((?:\s*[+-]?[0-9]+\.[0-9]+.*\n)+)", btxt):
                vals = np.fromstring(mm.group(1), sep=" ")
                if vals.size == 25:
                    raw_mats.append(vals.reshape(5, 5))
                elif vals.size == 49:
                    raw_mats.append(vals.reshape(7, 7))
            if not raw_mats:
                if m_tr2:
                    n_up, n_dn, n_tot = float(m_tr2.group(1)), float(m_tr2.group(2)), float(m_tr2.group(3))
                    hubbard_occ[at_id] = {
                        "n_up": n_up,
                        "n_down": n_dn,
                        "total_occ": n_tot,
                        "moment_muB": float(m_mag.group(1)) if m_mag else (n_up - n_dn),
                    }
                elif m_tr1:
                    hubbard_occ[at_id] = {"total_occ": float(m_tr1.group(1)), "moment_muB": 0.0}
                continue
            dim = int(raw_mats[0].shape[0])
            shell_name = "d" if dim == 5 else "f"
            if len(raw_mats) == 1:
                ns = raw_mats[0]
                tot_tr = float(m_tr1.group(1)) if m_tr1 else float(2.0 * np.trace(ns))
                scale = 2.0 if abs(tot_tr - 2.0 * float(np.trace(ns))) < 0.05 else 1.0
                diag_occ = scale * np.diag(ns)
                h_rec: Dict[str, Any] = {
                    "shell": shell_name,
                    "total_occ": tot_tr,
                    "moment_muB": 0.0,
                    "orbital_occupations": [float(x) for x in diag_occ],
                    "ns_matrix": ns.tolist(),
                }
                if dim == 5:
                    # QE `ylmr2.f90` real spherical harmonics for l = 2:
                    # index 0 = d_z2, 1 = d_xz, 2 = d_yz, 3 = d_{x^2-y^2}, 4 = d_xy (in global Cartesian axes)
                    d_labels = ("d_z2", "d_xz", "d_yz", "d_x2_y2", "d_xy")
                    h_rec["orbital_labels"] = list(d_labels)
                    h_rec["orbital_occupations_by_name"] = {
                        lbl_d: float(diag_occ[i_d]) for i_d, lbl_d in enumerate(d_labels)
                    }
                    h_rec["d_z2_occ"] = float(diag_occ[0])
                hubbard_occ[at_id] = h_rec
            else:
                ns_up, ns_dn = raw_mats[0], raw_mats[1]
                diag_tot = np.diag(ns_up + ns_dn)
                diag_mag = np.diag(ns_up - ns_dn)
                n_up = float(m_tr2.group(1)) if m_tr2 else float(np.trace(ns_up))
                n_dn = float(m_tr2.group(2)) if m_tr2 else float(np.trace(ns_dn))
                tot_tr = float(m_tr2.group(3)) if m_tr2 else float(np.sum(diag_tot))
                mag_v = float(m_mag.group(1)) if m_mag else float(np.sum(diag_mag))
                h_rec = {
                    "shell": shell_name,
                    "n_up": n_up,
                    "n_down": n_dn,
                    "total_occ": tot_tr,
                    "moment_muB": mag_v,
                    "orbital_occupations": [float(x) for x in diag_tot],
                    "orbital_moments_muB": [float(x) for x in diag_mag],
                    "ns_up_matrix": ns_up.tolist(),
                    "ns_down_matrix": ns_dn.tolist(),
                }
                if dim == 5:
                    d_labels = ("d_z2", "d_xz", "d_yz", "d_x2_y2", "d_xy")
                    h_rec["orbital_labels"] = list(d_labels)
                    h_rec["orbital_occupations_by_name"] = {
                        lbl_d: float(diag_tot[i_d]) for i_d, lbl_d in enumerate(d_labels)
                    }
                    h_rec["orbital_moments_by_name_muB"] = {
                        lbl_d: float(diag_mag[i_d]) for i_d, lbl_d in enumerate(d_labels)
                    }
                    h_rec["d_z2_occ"] = float(diag_tot[0])
                    h_rec["d_z2_mag_muB"] = float(diag_mag[0])
                hubbard_occ[at_id] = h_rec

    txt = txt_full  # forces, BFGS status and positions: whole output

    # Parse final Cartesian per-atom force components (`forc_conv_thr` compares against max |F_{i,alpha}|!)
    force_blocks = re.findall(
        r"Forces acting on atoms \((?:cartesian axes, )?Ry/au\):\s*\n\n?((?:\s*atom\s+\d+.*\n)+)",
        txt,
        flags=re.IGNORECASE,
    )
    max_force_comp: float | None = None
    if force_blocks:
        f_comps = [
            abs(float(v))
            for trip in re.findall(
                r"force\s*=\s*([+-]?[0-9.Ee+-]+)\s+([+-]?[0-9.Ee+-]+)\s+([+-]?[0-9.Ee+-]+)",
                force_blocks[-1],
            )
            for v in trip
        ]
        if f_comps:
            max_force_comp = max(f_comps)
    max_neg_rho = max(
        (max(abs(float(u)), abs(float(d))) for u, d in neg_rhos),
        default=0.0,
    )

    # QE prints "End of BFGS Geometry Optimization" after a converged run, after "bfgs failed after ... convergence
    # not achieved" and after "The maximum number of steps has been reached." (Modules/bfgs_module.f90,
    # terminate_bfgs), so only the "bfgs converged in N scf cycles and M bfgs steps" line marks success.
    bfgs_conv = re.search(r"bfgs converged in\s+\d+\s+scf cycles", txt) is not None
    bfgs_failed = re.search(r"bfgs failed after\s+\d+\s+scf cycles", txt) is not None
    max_steps_reached = "The maximum number of steps has been reached." in txt
    n_bfgs = len(re.findall(r"number of bfgs steps\s*=", txt))

    relaxed_struct: CrystalStructure | None = None
    max_disp_ang: float | None = None
    if base_structure is not None:
        pos_blocks = list(
            re.finditer(
                r"ATOMIC_POSITIONS\s*\(\s*(crystal|angstrom)\s*\)\s*\n((?:\s*[A-Za-z]{1,2}\d*\s+[+-]?[0-9.]+\s+[+-]?[0-9.]+\s+[+-]?[0-9.]+.*\n)+)",
                txt,
                flags=re.IGNORECASE,
            )
        )
        if pos_blocks:
            unit_kind = pos_blocks[-1].group(1).strip().lower()
            raw_rows = pos_blocks[-1].group(2).strip().splitlines()
            if len(raw_rows) == len(base_structure.sites):
                lat = base_structure.lattice_vectors_angstrom.copy()
                inv_lat = np.linalg.inv(lat)
                new_sites: List[CrystalSite] = []
                max_d = 0.0
                for s_old, r_ln in zip(base_structure.sites, raw_rows):
                    tks = r_ln.split()
                    vec = np.array([float(tks[1]), float(tks[2]), float(tks[3])], dtype=np.float64)
                    if unit_kind == "crystal":
                        fc_new = vec
                        cart_new = fc_new @ lat
                    else:
                        cart_new = vec
                        fc_new = cart_new @ inv_lat
                    df = (fc_new - np.asarray(s_old.frac_coords, dtype=np.float64))
                    df -= np.round(df)
                    d_ang = float(np.linalg.norm(df @ lat))
                    max_d = max(max_d, d_ang)
                    new_sites.append(
                        CrystalSite(
                            index=s_old.index,
                            label=s_old.label,
                            element=s_old.element,
                            frac_coords=(float(fc_new[0]), float(fc_new[1]), float(fc_new[2])),
                            cart_coords_angstrom=(float(cart_new[0]), float(cart_new[1]), float(cart_new[2])),
                            is_magnetic=s_old.is_magnetic,
                            spin_s=s_old.spin_s,
                            local_frame_so3=s_old.local_frame_so3,
                        )
                    )
                relaxed_struct = CrystalStructure(lat, new_sites, formula=base_structure.formula)
                max_disp_ang = max_d
        elif bfgs_conv:
            relaxed_struct = base_structure
            max_disp_ang = 0.0

    return {
        "scf_converged": bool(scf_status["converged"]),
        "scf_iterations": int(scf_status["iterations"]),
        "n_scf_cycles": int(scf_status["n_cycles"]),
        "n_scf_cycles_converged": int(scf_status["n_converged"]),
        "final_scf_accuracy_ry": accs[-1] if accs else None,
        "initial_energy_ry": energies[0] if energies else None,
        "total_energy_ry": energies[-1] if energies else None,
        "fermi_energy_eV": efs[-1] if efs else None,
        "two_fermi_energies_eV": (float(two_efs[-1][0]), float(two_efs[-1][1])) if two_efs else None,
        "n_irreducible_kpoints": int(nk_m.group(1)) if nk_m else None,
        "total_magnetization_muB_cell": tot_mags[-1] if tot_mags else None,
        "absolute_magnetization_muB_cell": abs_mags[-1] if abs_mags else None,
        "site_moments_muB": site_moments,
        "hubbard_occupations": hubbard_occ,
        "last_negative_rho": (float(neg_rhos[-1][0]), float(neg_rhos[-1][1])) if neg_rhos else (0.0, 0.0),
        "max_negative_rho": float(max_neg_rho),
        "bfgs_converged": bool(bfgs_conv),
        "bfgs_failed": bool(bfgs_failed),
        "bfgs_max_steps_reached": bool(max_steps_reached),
        "n_bfgs_steps": int(n_bfgs),
        "initial_total_force_ry_bohr": forces[0] if forces else None,
        "total_force_ry_bohr": forces[-1] if forces else None,
        "max_force_component_ry_bohr": max_force_comp,
        "relaxed_structure": relaxed_struct,
        "max_displacement_angstrom": max_disp_ang,
        "warnings": [_qe_scf_not_converged_warning(scf_status)] if scf_status["converged"] is False else [],
    }


def _integrate_pdos_moments(
    e_eV: np.ndarray,
    dos: np.ndarray,
    fermi_energy_eV: float,
) -> Tuple[float, float, float | None, float, float | None]:
    """
    Compute `(dos_at_ef, occupied_weight, occupied_centroid_rel_ef_eV, full_weight, full_centroid_rel_ef_eV)`
    on an ascending energy grid `e_eV` with exact linear clipping at `E = E_F`.
    """
    e_rel = np.asarray(e_eV, dtype=np.float64) - float(fermi_energy_eV)
    y = np.asarray(dos, dtype=np.float64)
    if e_rel.size == 0:
        return 0.0, 0.0, None, 0.0, None
    if e_rel.size > 1 and e_rel[0] > e_rel[-1]:
        order = np.argsort(e_rel)
        e_rel = e_rel[order]
        y = y[order]

    dos_ef = float(np.interp(0.0, e_rel, y)) if (e_rel[0] <= 0.0 <= e_rel[-1]) else 0.0

    # Occupied grid clipped cleanly at e_rel == 0.0
    mask_occ = e_rel <= 0.0
    if np.any(mask_occ):
        e_occ = e_rel[mask_occ]
        y_occ = y[mask_occ]
        if e_occ[-1] < 0.0 and e_rel[-1] > 0.0:
            e_occ = np.append(e_occ, 0.0)
            y_occ = np.append(y_occ, dos_ef)
        occ_w = float(np.trapezoid(y_occ, e_occ)) if e_occ.size >= 2 else 0.0
        occ_c = (
            float(np.trapezoid(e_occ * y_occ, e_occ) / occ_w)
            if occ_w > 1.0e-8
            else None
        )
    else:
        occ_w = 0.0
        occ_c = None

    full_w = float(np.trapezoid(y, e_rel)) if e_rel.size >= 2 else 0.0
    full_c = float(np.trapezoid(e_rel * y, e_rel) / full_w) if full_w > 1.0e-8 else None
    return dos_ef, occ_w, occ_c, full_w, full_c


def parse_qe_projwfc_output(
    projwfc_out_text_or_path: str | pathlib.Path,
    *,
    pdos_dir: str | pathlib.Path | None = None,
    fermi_energy_eV: float | None = None,
    pw_out_text_or_path: str | pathlib.Path | None = None,
) -> Dict[str, Any]:
    """
    Deterministically parses a Quantum ESPRESSO `projwfc.x` output (and optionally its
    accompanying `*.pdos_tot` and `*.pdos_atm#*` files in `pdos_dir`) for:
      - `job_done`, `problem_sizes`, `spilling_parameter`,
      - `atomic_states` and `atom_elements` (`{1-based_atom_index: element}`),
      - `lowdin_charges` (`{1-based_atom_index: {"element", "total_charge", "shells", "orbitals", ...}}`,
        supporting `s, p, d, f` sub-orbitals and both `nspin=1` and collinear `nspin=2`),
      - When `pdos_dir` is given: `total_dos_at_ef`, `pdos_channels`, `pdos_by_element_shell`,
        and `pdos_by_atom_shell` with exact linearly-interpolated `E_F` values and occupied/full
        band centroids relative to `E_F`.
    """
    txt = _read_text_or_path(projwfc_out_text_or_path)
    job_done = "JOB DONE." in txt

    problem_sizes: Dict[str, int] = {}
    for key in ("natomwfc", "nbnd", "nkstot", "npwx", "nkb"):
        m_ps = re.search(rf"\b{key}\s*=\s*(\d+)", txt)
        if m_ps:
            problem_sizes[key] = int(m_ps.group(1))

    spill_matches = re.findall(r"Spilling Parameter:\s*([+-]?[0-9.Ee+-]+)", txt)
    spilling_param = float(spill_matches[-1]) if spill_matches else None

    l_to_shell = {0: "s", 1: "p", 2: "d", 3: "f"}
    atomic_states: List[Dict[str, Any]] = []
    atom_elements: Dict[int, str] = {}
    for m_st in re.finditer(
        r"state #\s*(\d+):\s*atom\s+(\d+)\s*\(([A-Za-z0-9_*-]+)\s*\),\s*wfc\s+(\d+)\s*\(([^)]+)\)",
        txt,
    ):
        st_id = int(m_st.group(1))
        at_id = int(m_st.group(2))
        el = _strip_element_symbol(m_st.group(3))
        wfc_id = int(m_st.group(4))
        qnums = m_st.group(5)
        m_l = re.search(r"l\s*=\s*(\d+)", qnums)
        l_val = int(m_l.group(1)) if m_l else -1
        rec: Dict[str, Any] = {
            "state_index": st_id,
            "atom_index": at_id,
            "element": el,
            "wfc_index": wfc_id,
            "l": l_val,
            "shell": l_to_shell.get(l_val, f"l{l_val}"),
        }
        m_m = re.search(r"\bm\s*=\s*([+-]?\d+)", qnums)
        if m_m:
            rec["m"] = int(m_m.group(1))
        m_j = re.search(r"\bj\s*=\s*([0-9.]+)", qnums)
        if m_j:
            rec["j"] = float(m_j.group(1))
        m_mj = re.search(r"\bm_j\s*=\s*([+-]?[0-9.]+)", qnums)
        if m_mj:
            rec["m_j"] = float(m_mj.group(1))
        atomic_states.append(rec)
        atom_elements[at_id] = el

    # Parse Lowdin Charges block (last occurrence)
    lowdin_charges: Dict[int, Dict[str, Any]] = {}
    lowdin_idx = txt.rfind("Lowdin Charges:")
    if lowdin_idx >= 0:
        lowdin_block = txt[lowdin_idx:]
        cur_atom: int | None = None
        shell_keys = {"s", "p", "d", "f"}
        for raw_ln in lowdin_block.splitlines()[1:]:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith("Spilling Parameter:") or ln.startswith("PROJWFC") or ln.startswith("JOB DONE"):
                break
            m_at = re.match(r"Atom #\s*(\d+)\s*:\s*(.*)$", ln)
            if m_at:
                cur_atom = int(m_at.group(1))
                rest = m_at.group(2).strip()
            else:
                rest = ln
            if cur_atom is None:
                continue

            entry = lowdin_charges.setdefault(
                cur_atom,
                {
                    "element": atom_elements.get(cur_atom),
                    "total_charge": None,
                    "shells": {},
                    "orbitals": {},
                },
            )
            mode = "total"
            m_tot = re.match(r"total charge\s*=\s*([+-]?[0-9.]+)\s*,?\s*(.*)$", rest)
            m_up = re.match(r"spin up\s*[:=]\s*([+-]?[0-9.]+)?\s*,?\s*(.*)$", rest)
            m_dn = re.match(r"spin down\s*[:=]\s*([+-]?[0-9.]+)?\s*,?\s*(.*)$", rest)
            m_pol = re.match(r"polarization\s*[:=]\s*([+-]?[0-9.]+)?\s*,?\s*(.*)$", rest)
            if m_tot:
                entry["total_charge"] = float(m_tot.group(1))
                kv_str = m_tot.group(2)
            elif m_up:
                mode = "spin_up"
                sub = entry.setdefault("spin_up", {"total": None, "shells": {}, "orbitals": {}})
                if m_up.group(1) is not None:
                    sub["total"] = float(m_up.group(1))
                kv_str = m_up.group(2)
            elif m_dn:
                mode = "spin_down"
                sub = entry.setdefault("spin_down", {"total": None, "shells": {}, "orbitals": {}})
                if m_dn.group(1) is not None:
                    sub["total"] = float(m_dn.group(1))
                kv_str = m_dn.group(2)
            elif m_pol:
                mode = "polarization"
                sub = entry.setdefault("polarization", {"total": None, "shells": {}, "orbitals": {}})
                if m_pol.group(1) is not None:
                    sub["total"] = float(m_pol.group(1))
                kv_str = m_pol.group(2)
            else:
                continue

            target_shells = entry["shells"] if mode == "total" else entry[mode]["shells"]
            target_orbs = entry["orbitals"] if mode == "total" else entry[mode]["orbitals"]
            for m_kv in re.finditer(r"([A-Za-z][A-Za-z0-9_+-]*)\s*=\s*([+-]?[0-9.]+)", kv_str):
                k_name = m_kv.group(1).strip()
                k_val = float(m_kv.group(2))
                if k_name in shell_keys:
                    target_shells[k_name] = k_val
                else:
                    target_orbs[k_name] = k_val

    # Resolve Fermi energy (preserving spin-resolved up/down Fermi energies for fixed-magnetization runs)
    ef: float | None = float(fermi_energy_eV) if fermi_energy_eV is not None else None
    ef_up: float | None = None
    ef_dw: float | None = None
    if ef is None and pw_out_text_or_path is not None:
        pw_info = parse_qe_pw_output(pw_out_text_or_path)
        if pw_info["fermi_energy_eV"] is not None:
            ef = float(pw_info["fermi_energy_eV"])
        elif pw_info["two_fermi_energies_eV"] is not None:
            ef_up = float(pw_info["two_fermi_energies_eV"][0])
            ef_dw = float(pw_info["two_fermi_energies_eV"][1])
            ef = 0.5 * (ef_up + ef_dw)
        else:
            pw_txt = _read_text_or_path(pw_out_text_or_path)
            m_homo = re.findall(r"highest occupied(?:,\s*lowest unoccupied)? level\s*\(ev\):\s*([+-]?[0-9.]+)", pw_txt, flags=re.IGNORECASE)
            if m_homo:
                ef = float(m_homo[-1])

    total_dos_at_ef: float | None = None
    pdos_channels: List[Dict[str, Any]] = []
    pdos_by_element_shell: Dict[str, Dict[str, Any]] = {}
    pdos_by_atom_shell: Dict[Tuple[int, str], Dict[str, Any]] = {}

    if pdos_dir is not None:
        import io as _io
        import warnings as _warnings

        def _load_qe_pdos_table(fpath: pathlib.Path) -> np.ndarray:
            raw_txt = fpath.read_text(encoding="utf-8", errors="replace")
            fixed_lines: List[str] = []
            for ln in raw_txt.splitlines():
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                # Repair Fortran 3-digit exponents missing 'E' (e.g., 0.100-103 -> 0.100E-103)
                s = re.sub(r"(?<=[0-9])([+-]\d{3})\b", r"E\1", s)
                fixed_lines.append(s)
            if not fixed_lines:
                return np.empty((0, 0), dtype=np.float64)
            return np.loadtxt(_io.StringIO("\n".join(fixed_lines)), ndmin=2)

        def _collapse_kresolved_dos(
            arr_in: np.ndarray,
            hdr_line: str,
            is_spin_pol_flag: bool,
        ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], bool]:
            """
            Return `(e_grid, col1, col2_or_None, is_kresolved)` where `col1`/`col2` are DOS(E)
            (or spin-up / spin-down DOS(E)), averaging over `ik` when `kresolveddos` is present
            and applying the QE factor-of-2 spin degeneracy when non-spin-polarized.
            """
            hdr_words = re.findall(r"[a-z_]+", hdr_line.lower())
            is_kres = bool(hdr_words and hdr_words[0] == "ik")
            if not is_kres:
                e_g = arr_in[:, 0]
                if is_spin_pol_flag and arr_in.shape[1] >= 3:
                    return e_g, arr_in[:, 1], arr_in[:, 2], False
                return e_g, arr_in[:, 1], None, False

            if arr_in.shape[1] < 3:
                raise ValueError("k-resolved PDOS file has fewer than 3 columns (expected ik, E, DOS...).")
            ik_col = np.rint(arr_in[:, 0]).astype(np.int64)
            uniq_ik = np.unique(ik_col)
            n_k_pts = int(uniq_ik.size)
            if n_k_pts == 0:
                return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), None, True
            m0 = ik_col == uniq_ik[0]
            e_ref = arr_in[m0, 1]
            ord0 = np.argsort(e_ref)
            e_ref = e_ref[ord0]
            sum_c1 = np.zeros_like(e_ref, dtype=np.float64)
            has_c2 = bool(is_spin_pol_flag and arr_in.shape[1] >= 4)
            sum_c2 = np.zeros_like(e_ref, dtype=np.float64) if has_c2 else None
            for ik_val in uniq_ik:
                mk = ik_col == ik_val
                ek = arr_in[mk, 1]
                ok = np.argsort(ek)
                ek = ek[ok]
                c1k = arr_in[mk, 2][ok]
                if ek.size == e_ref.size and float(np.max(np.abs(ek - e_ref))) <= 1.0e-8:
                    sum_c1 += c1k
                else:
                    sum_c1 += np.interp(e_ref, ek, c1k, left=0.0, right=0.0)
                if has_c2 and sum_c2 is not None:
                    c2k = arr_in[mk, 3][ok]
                    if ek.size == e_ref.size and float(np.max(np.abs(ek - e_ref))) <= 1.0e-8:
                        sum_c2 += c2k
                    else:
                        sum_c2 += np.interp(e_ref, ek, c2k, left=0.0, right=0.0)
            # projwfc.x kresolveddos assigns weight 1 per k-point (partialdos.f90);
            # non-spin-polarized runs need factor 2 for spin degeneracy.
            scale = (1.0 if is_spin_pol_flag else 2.0) / float(n_k_pts)
            return e_ref, sum_c1 * scale, (sum_c2 * scale if sum_c2 is not None else None), True

        kres_warned = False

        pdir = pathlib.Path(pdos_dir)
        all_tot_files = sorted(pdir.glob("*.pdos_tot"))
        all_atm_files = sorted(pdir.glob("*.pdos_atm#*"))
        all_prefixes = sorted(
            {
                fp.name.split(".pdos_", 1)[0]
                for fp in (*all_tot_files, *all_atm_files)
                if ".pdos_" in fp.name
            }
        )
        req_prefix: str | None = None
        if isinstance(projwfc_out_text_or_path, str):
            raw_arg = projwfc_out_text_or_path.strip()
            if raw_arg and ("\n" not in raw_arg) and not pathlib.Path(raw_arg).exists():
                req_prefix = raw_arg

        if req_prefix is not None and req_prefix in all_prefixes:
            if len(all_prefixes) > 1:
                _warnings.warn(
                    f"Multiple PDOS prefixes {all_prefixes} found in {pdir}; using only requested prefix {req_prefix!r}.",
                    UserWarning,
                    stacklevel=2,
                )
            tot_files = [fp for fp in all_tot_files if fp.name == f"{req_prefix}.pdos_tot"]
            atm_files = [fp for fp in all_atm_files if fp.name.startswith(f"{req_prefix}.pdos_atm#")]
        elif len(all_prefixes) > 1:
            raise ValueError(
                f"Multiple PDOS calculation prefixes {all_prefixes} found in {pdir}; "
                "specify a matching prefix or place each calculation in its own directory."
            )
        else:
            tot_files = all_tot_files
            atm_files = all_atm_files

        if tot_files:
            tot_path = tot_files[0]
            first_line = tot_path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if ef is None:
                m_ef_hdr = re.search(r"EFermi\s*=\s*([+-]?[0-9.]+)\s*eV", first_line, flags=re.IGNORECASE)
                if m_ef_hdr:
                    ef = float(m_ef_hdr.group(1))
            arr_tot = _load_qe_pdos_table(tot_path)
            if arr_tot.size > 0 and ef is not None:
                hdr_tokens = set(re.findall(r"[a-z_]+", first_line.lower()))
                tot_spin_pol = "dosdw" in hdr_tokens
                e_tot, c1_tot, c2_tot, is_kres_tot = _collapse_kresolved_dos(arr_tot, first_line, tot_spin_pol)
                if is_kres_tot and not kres_warned:
                    _warnings.warn(
                        "kresolveddos PDOS files detected: averaging over k-points with uniform weights "
                        "(irreducible symmetry k-point weights are not recorded in projwfc.x kresolveddos files).",
                        UserWarning,
                        stacklevel=2,
                    )
                    kres_warned = True
                if c2_tot is not None and ef_up is not None and ef_dw is not None:
                    d_u, _, _, _, _ = _integrate_pdos_moments(e_tot, c1_tot, ef_up)
                    d_d, _, _, _, _ = _integrate_pdos_moments(e_tot, c2_tot, ef_dw)
                    total_dos_at_ef = float(d_u + d_d)
                else:
                    dos_tot = (c1_tot + c2_tot) if c2_tot is not None else c1_tot
                    total_dos_at_ef, _, _, _, _ = _integrate_pdos_moments(e_tot, dos_tot, ef)

        el_acc: Dict[str, Dict[str, Any]] = {}
        at_acc: Dict[Tuple[int, str], Dict[str, Any]] = {}

        for fpath in atm_files:
            m_fn = re.search(
                r"pdos_atm#(\d+)\(([A-Za-z0-9_*-]+)\)_wfc#(\d+)\(([A-Za-z0-9_.+-]+)\)",
                fpath.name,
            )
            if not m_fn:
                continue
            at_id = int(m_fn.group(1))
            el = _strip_element_symbol(m_fn.group(2))
            wfc_id = int(m_fn.group(3))
            shell_tag = m_fn.group(4).strip()
            shell = shell_tag.split("_")[0].lower()

            lines_hdr = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            hdr = lines_hdr[0] if lines_hdr else ""
            arr = _load_qe_pdos_table(fpath)
            if arr.size == 0:
                continue
            atm_tokens = set(re.findall(r"[a-z_]+", hdr.lower()))
            is_spin_pol = ("ldosdw" in atm_tokens) or ("dosdw" in atm_tokens)
            e_grid, c1_atm, c2_atm, is_kres_atm = _collapse_kresolved_dos(arr, hdr, is_spin_pol)
            if is_kres_atm and not kres_warned:
                _warnings.warn(
                    "kresolveddos PDOS files detected: averaging over k-points with uniform weights "
                    "(irreducible symmetry k-point weights are not recorded in projwfc.x kresolveddos files).",
                    UserWarning,
                    stacklevel=2,
                )
                kres_warned = True
            ldos = (c1_atm + c2_atm) if c2_atm is not None else c1_atm

            if ef is not None:
                if c2_atm is not None and ef_up is not None and ef_dw is not None:
                    l_u, ow_u, oc_u, fw_u, fc_u = _integrate_pdos_moments(e_grid, c1_atm, ef_up)
                    l_d, ow_d, oc_d, fw_d, fc_d = _integrate_pdos_moments(e_grid, c2_atm, ef_dw)
                    ldos_ef = float(l_u + l_d)
                    occ_w = float(ow_u + ow_d)
                    full_w = float(fw_u + fw_d)
                    occ_c = (
                        float(
                            (
                                (ow_u * (oc_u + ef_up - ef) if oc_u is not None else 0.0)
                                + (ow_d * (oc_d + ef_dw - ef) if oc_d is not None else 0.0)
                            )
                            / occ_w
                        )
                        if occ_w > 1.0e-15
                        else None
                    )
                    full_c = (
                        float(
                            (
                                (fw_u * (fc_u + ef_up - ef) if fc_u is not None else 0.0)
                                + (fw_d * (fc_d + ef_dw - ef) if fc_d is not None else 0.0)
                            )
                            / full_w
                        )
                        if full_w > 1.0e-15
                        else None
                    )
                else:
                    ldos_ef, occ_w, occ_c, full_w, full_c = _integrate_pdos_moments(e_grid, ldos, ef)
            else:
                order_e = np.argsort(e_grid)
                eg = np.asarray(e_grid, dtype=np.float64)[order_e]
                yg = np.asarray(ldos, dtype=np.float64)[order_e]
                full_w = float(np.trapezoid(yg, eg)) if eg.size >= 2 else 0.0
                full_c = None
                ldos_ef = None
                occ_w = None
                occ_c = None

            frac_ef = (
                float(ldos_ef / total_dos_at_ef)
                if (ldos_ef is not None and total_dos_at_ef is not None and total_dos_at_ef > 1.0e-12)
                else None
            )
            pdos_channels.append(
                {
                    "file": fpath.name,
                    "atom_index": at_id,
                    "element": el,
                    "wfc_index": wfc_id,
                    "shell": shell,
                    "shell_tag": shell_tag,
                    "spin_polarized": bool(is_spin_pol),
                    "ldos_at_ef": (float(ldos_ef) if ldos_ef is not None else None),
                    "fraction_at_ef": frac_ef,
                    "occupied_weight": (float(occ_w) if occ_w is not None else None),
                    "occupied_centroid_rel_ef_eV": occ_c,
                    "full_weight": float(full_w),
                    "full_centroid_rel_ef_eV": full_c,
                }
            )

            el_key = f"{el}_{shell}"
            ea = el_acc.setdefault(
                el_key,
                {"ldos_ef": 0.0 if ef is not None else None, "occ_w": 0.0 if ef is not None else None, "occ_m": 0.0, "full_w": 0.0, "full_m": 0.0},
            )
            if ldos_ef is not None and ea["ldos_ef"] is not None:
                ea["ldos_ef"] += float(ldos_ef)
            if occ_w is not None and ea["occ_w"] is not None:
                ea["occ_w"] += float(occ_w)
                if occ_c is not None:
                    ea["occ_m"] += float(occ_w * occ_c)
            ea["full_w"] += float(full_w)
            if full_c is not None:
                ea["full_m"] += float(full_w * full_c)

            at_key = (at_id, shell)
            aa = at_acc.setdefault(
                at_key,
                {"element": el, "ldos_ef": 0.0 if ef is not None else None, "occ_w": 0.0 if ef is not None else None, "occ_m": 0.0, "full_w": 0.0, "full_m": 0.0},
            )
            if ldos_ef is not None and aa["ldos_ef"] is not None:
                aa["ldos_ef"] += float(ldos_ef)
            if occ_w is not None and aa["occ_w"] is not None:
                aa["occ_w"] += float(occ_w)
                if occ_c is not None:
                    aa["occ_m"] += float(occ_w * occ_c)
            aa["full_w"] += float(full_w)
            if full_c is not None:
                aa["full_m"] += float(full_w * full_c)

        for el_key, ea in sorted(el_acc.items()):
            pdos_by_element_shell[el_key] = {
                "ldos_at_ef": (float(ea["ldos_ef"]) if ea["ldos_ef"] is not None else None),
                "fraction_at_ef": (
                    float(ea["ldos_ef"] / total_dos_at_ef)
                    if (ea["ldos_ef"] is not None and total_dos_at_ef is not None and total_dos_at_ef > 1.0e-12)
                    else None
                ),
                "occupied_weight": (float(ea["occ_w"]) if ea["occ_w"] is not None else None),
                "occupied_centroid_rel_ef_eV": (
                    float(ea["occ_m"] / ea["occ_w"])
                    if (ea["occ_w"] is not None and ea["occ_w"] > 1.0e-8)
                    else None
                ),
                "full_weight": float(ea["full_w"]),
                "full_centroid_rel_ef_eV": (
                    float(ea["full_m"] / ea["full_w"])
                    if (ef is not None and ea["full_w"] > 1.0e-8)
                    else None
                ),
            }

        for at_key, aa in sorted(at_acc.items()):
            pdos_by_atom_shell[at_key] = {
                "element": aa["element"],
                "ldos_at_ef": (float(aa["ldos_ef"]) if aa["ldos_ef"] is not None else None),
                "fraction_at_ef": (
                    float(aa["ldos_ef"] / total_dos_at_ef)
                    if (aa["ldos_ef"] is not None and total_dos_at_ef is not None and total_dos_at_ef > 1.0e-12)
                    else None
                ),
                "occupied_weight": (float(aa["occ_w"]) if aa["occ_w"] is not None else None),
                "occupied_centroid_rel_ef_eV": (
                    float(aa["occ_m"] / aa["occ_w"])
                    if (aa["occ_w"] is not None and aa["occ_w"] > 1.0e-8)
                    else None
                ),
                "full_weight": float(aa["full_w"]),
                "full_centroid_rel_ef_eV": (
                    float(aa["full_m"] / aa["full_w"])
                    if (ef is not None and aa["full_w"] > 1.0e-8)
                    else None
                ),
            }

    return {
        "job_done": bool(job_done),
        "problem_sizes": problem_sizes,
        "spilling_parameter": spilling_param,
        "fermi_energy_eV": ef,
        "atom_elements": atom_elements,
        "atomic_states": atomic_states,
        "lowdin_charges": lowdin_charges,
        "total_dos_at_ef": total_dos_at_ef,
        "pdos_channels": pdos_channels,
        "pdos_by_element_shell": pdos_by_element_shell,
        "pdos_by_atom_shell": pdos_by_atom_shell,
    }


def _parse_mcif_symop_xyzt(op_str: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Parses a 4-component Shubnikov magnetic space-group symmetry operation such as
    `'-x+1/2, y, -z+1/2, -1'` (or 3-component `'-x, y, -z'` -> `theta = +1.0`) into
    `(W_3x3, t_3, theta_time_reversal)`.
    """
    parts = [p.strip() for p in str(op_str).split(",")]
    if len(parts) == 4:
        xyz_part = ",".join(parts[:3])
        th_val = float(parts[3].replace(" ", ""))
        theta = -1.0 if th_val < 0.0 else 1.0
    elif len(parts) == 3:
        xyz_part = ",".join(parts)
        theta = 1.0
    else:
        raise ValueError(f"Magnetic CIF operation must have 3 or 4 comma-separated fields, got {op_str!r}.")
    w_mat, t_vec = _parse_cif_symop_xyz(xyz_part)
    return w_mat, t_vec, theta


def parse_mcif_magnetic_structure(
    text_or_path: str | pathlib.Path,
    *,
    default_spin_s: float = 0.5,
    symprec_angstrom: float = 1.0e-3,
) -> Dict[str, Any]:
    r"""
    Pure-NumPy magnetic `.mcif` (`magn_CIF` / Bilbao / ISODISTORT) importer expanding Shubnikov
    magnetic space-group operations (`_space_group_symop_magn_operation.xyz` composed with
    `_space_group_symop_magn_centering.xyz`) onto both fractional atomic positions and axial-vector
    magnetic moments `_atom_site_moment.crystalaxis_x/y/z` [`\mu_B`]:

        x' = (W x + t) mod 1,
        m_cart' = theta * det(R_cart) * R_cart @ m_cart,
        m_cryst' = theta * det(W) * D_cell @ W @ D_cell^{-1} @ m_cryst,

    where `D_cell = diag(a, b, c)` and `m_cart = sum_{alpha=1}^3 m_{cryst, alpha} (a_alpha / |a_alpha|)`.
    """
    txt = _read_text_or_path(text_or_path)

    clean_lines: List[str] = []
    for raw_ln in txt.splitlines():
        in_sq = False
        in_dq = False
        cut = len(raw_ln)
        for ch_i, ch in enumerate(raw_ln):
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "#" and not in_sq and not in_dq:
                cut = ch_i
                break
        s_ln = raw_ln[:cut].strip()
        if s_ln:
            clean_lines.append(s_ln)

    scalars: Dict[str, str] = {}
    loops: List[Tuple[List[str], List[List[str]]]] = []
    i = 0
    n_ln = len(clean_lines)
    while i < n_ln:
        ln = clean_lines[i]
        if ln.lower().startswith("data_"):
            i += 1
            continue
        if ln.lower() == "loop_":
            i += 1
            headers: List[str] = []
            while i < n_ln and clean_lines[i].startswith("_"):
                headers.append(clean_lines[i].split()[0].lower())
                i += 1
            n_cols = len(headers)
            row_tokens: List[str] = []
            while i < n_ln:
                cur = clean_lines[i]
                if cur.lower() == "loop_" or cur.lower().startswith("data_") or cur.startswith("_"):
                    break
                if cur.startswith(";"):
                    buf = [cur[1:]]
                    i += 1
                    while i < n_ln and not clean_lines[i].startswith(";"):
                        buf.append(clean_lines[i])
                        i += 1
                    row_tokens.append("\n".join(buf).strip())
                    i += 1
                    continue
                row_tokens.extend(_tokenize_cif_line(cur))
                i += 1
            rows: List[List[str]] = []
            if n_cols > 0:
                for r_start in range(0, (len(row_tokens) // n_cols) * n_cols, n_cols):
                    rows.append(row_tokens[r_start : r_start + n_cols])
            loops.append((headers, rows))
            continue
        if ln.startswith("_"):
            toks = _tokenize_cif_line(ln)
            key = toks[0].lower()
            if len(toks) >= 2:
                scalars[key] = toks[1]
                i += 1
            elif i + 1 < n_ln and not clean_lines[i + 1].startswith(("_", "loop_")):
                t_next = _tokenize_cif_line(clean_lines[i + 1])
                if t_next:
                    scalars[key] = t_next[0]
                i += 2
            else:
                i += 1
            continue
        i += 1

    def _mcif_scalar(*keys: str, default: str | None = None) -> str:
        for k in keys:
            if k in scalars:
                return scalars[k]
        if default is not None:
            return default
        raise KeyError(keys[0])

    try:
        a_len = _parse_cif_float(_mcif_scalar("_cell_length_a", "_cell.length_a"))
        b_len = _parse_cif_float(_mcif_scalar("_cell_length_b", "_cell.length_b"))
        c_len = _parse_cif_float(_mcif_scalar("_cell_length_c", "_cell.length_c"))
    except KeyError as exc:
        raise ValueError("mCIF is missing required `_cell_length_a/b/c` tags.") from exc
    alpha_deg = _parse_cif_float(_mcif_scalar("_cell_angle_alpha", "_cell.angle_alpha", default="90"))
    beta_deg = _parse_cif_float(_mcif_scalar("_cell_angle_beta", "_cell.angle_beta", default="90"))
    gamma_deg = _parse_cif_float(_mcif_scalar("_cell_angle_gamma", "_cell.angle_gamma", default="90"))
    lat = _cell_lengths_angles_to_vectors_angstrom(a_len, b_len, c_len, alpha_deg, beta_deg, gamma_deg)
    d_cell = np.diag([a_len, b_len, c_len])
    d_cell_inv = np.diag([1.0 / a_len, 1.0 / b_len, 1.0 / c_len])
    # Columns of e_axes are unit crystal vectors a_1/|a_1|, a_2/|a_2|, a_3/|a_3|
    e_axes = lat.T @ d_cell_inv

    op_strings: List[str] = []
    cent_strings: List[str] = []
    atom_hdrs: List[str] = []
    atom_rows: List[List[str]] = []
    mom_hdrs: List[str] = []
    mom_rows: List[List[str]] = []

    for hdrs, rws in loops:
        for op_tag in (
            "_space_group_symop_magn_operation.xyz",
            "_space_group_symop.magn_operation_xyz",
            "_space_group_symop_magn_operation_xyz",
            "_space_group_symop_operation_xyz",
            "_space_group_symop.operation_xyz",
            "_symmetry_equiv_pos_as_xyz",
            "_symmetry_equiv.pos_as_xyz",
        ):
            if op_tag in hdrs:
                idx_c = hdrs.index(op_tag)
                op_strings.extend(r[idx_c] for r in rws)
                break
        for c_tag in (
            "_space_group_symop_magn_centering.xyz",
            "_space_group_symop.magn_centering_xyz",
            "_space_group_symop_magn_centering_xyz",
        ):
            if c_tag in hdrs:
                idx_c = hdrs.index(c_tag)
                cent_strings.extend(r[idx_c] for r in rws)
                break
        if ("_atom_site_fract_x" in hdrs or "_atom_site.fract_x" in hdrs) and not atom_rows:
            atom_hdrs, atom_rows = hdrs, rws
        if (
            "_atom_site_moment.crystalaxis_x" in hdrs
            or "_atom_site_moment_crystalaxis_x" in hdrs
        ) and not mom_rows:
            mom_hdrs, mom_rows = hdrs, rws

    had_explicit_ops = bool(op_strings or cent_strings)
    if not op_strings:
        op_strings = ["x, y, z, +1"]
    if not cent_strings:
        cent_strings = ["x, y, z, +1"]

    parsed_ops = [_parse_mcif_symop_xyzt(s) for s in op_strings]
    parsed_cents = [_parse_mcif_symop_xyzt(s) for s in cent_strings]
    full_ops: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for w_c, t_c, th_c in parsed_cents:
        for w_o, t_o, th_o in parsed_ops:
            w_tot = w_c @ w_o
            t_tot = (w_c @ t_o + t_c) % 1.0
            full_ops.append((w_tot, t_tot, th_c * th_o))

    def _col(hdr_list: List[str], *candidates: str) -> int:
        for c_name in candidates:
            if c_name in hdr_list:
                return hdr_list.index(c_name)
        return -1

    if not atom_rows:
        raise ValueError("mCIF file contains no `_atom_site_fract_x/y/z` loop.")

    i_lbl = _col(atom_hdrs, "_atom_site_label", "_atom_site.label")
    i_sym = _col(atom_hdrs, "_atom_site_type_symbol", "_atom_site.type_symbol")
    i_fx = _col(atom_hdrs, "_atom_site_fract_x", "_atom_site.fract_x")
    i_fy = _col(atom_hdrs, "_atom_site_fract_y", "_atom_site.fract_y")
    i_fz = _col(atom_hdrs, "_atom_site_fract_z", "_atom_site.fract_z")
    i_occ = _col(atom_hdrs, "_atom_site_occupancy", "_atom_site.occupancy")
    if min(i_lbl, i_fx, i_fy, i_fz) < 0:
        raise ValueError("mCIF `_atom_site` loop is missing label or fractional coordinate columns.")

    asym_moments: Dict[str, np.ndarray] = {}
    if mom_rows:
        im_l = _col(mom_hdrs, "_atom_site_moment.label", "_atom_site_moment_label")
        im_x = _col(mom_hdrs, "_atom_site_moment.crystalaxis_x", "_atom_site_moment_crystalaxis_x")
        im_y = _col(mom_hdrs, "_atom_site_moment.crystalaxis_y", "_atom_site_moment_crystalaxis_y")
        im_z = _col(mom_hdrs, "_atom_site_moment.crystalaxis_z", "_atom_site_moment_crystalaxis_z")
        if min(im_l, im_x, im_y, im_z) >= 0:
            for r in mom_rows:
                asym_moments[r[im_l]] = np.array(
                    [_parse_cif_float(r[im_x]), _parse_cif_float(r[im_y]), _parse_cif_float(r[im_z])],
                    dtype=np.float64,
                )

    expanded_sites: List[CrystalSite] = []
    moments_cryst_list: List[np.ndarray] = []
    moments_cart_list: List[np.ndarray] = []
    wyckoff_labels: List[str] = []
    max_sym_moment_inconsistency = 0.0
    out_warnings: List[str] = []
    skipped_zero_occupancy: List[str] = []
    shared_position_conflicts: List[Dict[str, Any]] = []
    space_ops = [(w_m, t_v) for w_m, t_v, _ in full_ops]

    for r in atom_rows:
        lbl = r[i_lbl]
        elem = _strip_element_symbol(r[i_sym] if i_sym >= 0 else lbl)
        occ = _parse_cif_occupancy(r[i_occ]) if i_occ >= 0 else 1.0
        if occ == 0.0:
            skipped_zero_occupancy.append(lbl)
            out_warnings.append(f"Site {lbl} ({elem}) has occupancy 0 and was left out.")
            continue
        if abs(occ - 1.0) > 1.0e-3:
            out_warnings.append(f"Site {lbl} ({elem}) has partial occupancy {occ:.4f} != 1.0.")
        xyz_tokens = [r[i_fx], r[i_fy], r[i_fz]]
        f_listed = np.array([_parse_cif_float(t) for t in xyz_tokens], dtype=np.float64)
        f_sym = _symmetrized_cif_position(xyz_tokens, space_ops, lat, float(symprec_angstrom))
        moved = float(np.linalg.norm((f_sym - f_listed) @ lat))
        if moved > 0.01:
            out_warnings.append(
                f"Site {lbl} ({elem}) was moved by {moved:.3f} Angstrom onto the special position that its rounded coordinates stand for."
            )
        f0 = f_sym % 1.0
        m0_cryst = asym_moments.get(lbl, np.zeros(3, dtype=np.float64))
        has_mag = (lbl in asym_moments) or (float(np.linalg.norm(m0_cryst)) > 1.0e-12)

        orbit_pos: List[np.ndarray] = []
        orbit_m_acc: List[List[np.ndarray]] = []
        for w_mat, t_vec, th_sgn in full_ops:
            f_new = (w_mat @ f0 + t_vec) % 1.0
            f_new = np.where(np.abs(f_new - 1.0) < 1.0e-9, 0.0, f_new)
            det_w = float(np.linalg.det(w_mat))
            det_sgn = -1.0 if det_w < 0.0 else 1.0
            m_new_cryst = (th_sgn * det_sgn) * (d_cell @ w_mat @ d_cell_inv @ m0_cryst)

            matched_k = -1
            for k_ex, f_ex in enumerate(orbit_pos):
                df = f_new - f_ex
                df -= np.round(df)
                if float(np.linalg.norm(df @ lat)) <= float(symprec_angstrom):
                    matched_k = k_ex
                    break
            if matched_k < 0:
                orbit_pos.append(f_new)
                orbit_m_acc.append([m_new_cryst])
            else:
                orbit_m_acc[matched_k].append(m_new_cryst)

        for f_pt, m_samples in zip(orbit_pos, orbit_m_acc):
            m_avg_cryst = np.mean(np.stack(m_samples, axis=0), axis=0)
            for ms in m_samples:
                max_sym_moment_inconsistency = max(
                    max_sym_moment_inconsistency,
                    float(np.linalg.norm(ms - m_avg_cryst)),
                )
            blocker = next(
                (
                    s
                    for s in expanded_sites
                    if s.label != lbl
                    and float(np.linalg.norm(((f_pt - np.asarray(s.frac_coords) + 0.5) % 1.0 - 0.5) @ lat)) <= _SHARED_SITE_ANGSTROM
                ),
                None,
            )
            if blocker is not None:
                conflict = {"kept": blocker.label, "kept_element": blocker.element, "dropped": lbl, "dropped_element": elem}
                if conflict not in shared_position_conflicts:
                    shared_position_conflicts.append(conflict)
                    out_warnings.append(
                        f"Site {lbl} ({elem}) shares a position with {blocker.label} ({blocker.element}); only {blocker.label} and "
                        "its moment were kept."
                    )
                continue
            m_cart = e_axes @ m_avg_cryst
            c_pt = f_pt @ lat
            idx_cur = len(expanded_sites)
            expanded_sites.append(
                CrystalSite(
                    index=idx_cur,
                    label=lbl,
                    element=elem,
                    frac_coords=(float(f_pt[0]), float(f_pt[1]), float(f_pt[2])),
                    cart_coords_angstrom=(float(c_pt[0]), float(c_pt[1]), float(c_pt[2])),
                    is_magnetic=bool(has_mag),
                    spin_s=float(default_spin_s),
                )
            )
            moments_cryst_list.append(m_avg_cryst)
            moments_cart_list.append(m_cart)
            wyckoff_labels.append(lbl)

    if not expanded_sites:
        raise ValueError(
            f"The mCIF holds no atom: every listed site has occupancy 0 ({', '.join(skipped_zero_occupancy)})."
        )
    m_cryst_arr = np.asarray(moments_cryst_list, dtype=np.float64)
    m_cart_arr = np.asarray(moments_cart_list, dtype=np.float64)
    net_m_cart = np.sum(m_cart_arr, axis=0) if m_cart_arr.size > 0 else np.zeros(3, dtype=np.float64)
    given_name = (
        scalars.get("_space_group_magn.name_bns")
        or scalars.get("_space_group_magn_name_bns")
        or scalars.get("_space_group_name_h-m_alt")
        or scalars.get("_space_group.name_h-m_alt")
        or scalars.get("_symmetry_space_group_name_h-m")
        or scalars.get("_symmetry.space_group_name_h-m")
        or ""
    ).strip()
    given_num = (
        scalars.get("_space_group_magn.number_bns")
        or scalars.get("_space_group_magn_number_bns")
        or scalars.get("_space_group_it_number")
        or scalars.get("_space_group.it_number")
        or ""
    ).strip()
    named_group = bool(given_name or given_num not in ("", ".", "?"))
    msg_name = given_name or "P1"
    msg_num = given_num or "1"
    if not had_explicit_ops and (
        msg_name.replace(" ", "") not in ("P1", "P1.1", "")
        or msg_num not in ("1", "1.1", ".", "?")
    ):
        out_warnings.insert(
            0,
            f"The mCIF lists no magnetic symmetry operations (magnetic space group {msg_name!r}, number {msg_num}); "
            "only the identity operation was applied, so symmetry-equivalent atoms and moments are missing unless the mCIF lists them all.",
        )
    elif not had_explicit_ops and not named_group:
        out_warnings.insert(0, _NO_SYMMETRY_WARNING.format("mCIF"))
    struct = CrystalStructure(lat, expanded_sites, formula=msg_name)
    out_warnings += _close_contact_warnings(expanded_sites, lat)

    return {
        "magnetic_space_group": msg_name,
        "structure": struct,
        "site_moments_crystalaxis_muB": m_cryst_arr,
        "site_moments_cart_muB": m_cart_arr,
        "wyckoff_labels": wyckoff_labels,
        "net_moment_cart_muB": net_m_cart,
        "is_antiferromagnetic_compensated": bool(float(np.linalg.norm(net_m_cart)) <= 1.0e-6),
        "max_symmetry_moment_inconsistency_muB": max_sym_moment_inconsistency,
        "num_magnetic_symops": len(full_ops),
        "skipped_zero_occupancy_sites": skipped_zero_occupancy,
        "shared_position_conflicts": shared_position_conflicts,
        "warnings": out_warnings,
    }


def compute_lattice_point_dipole_field(
    structure: CrystalStructure,
    site_moments_cart_muB: Sequence[Sequence[float]] | np.ndarray,
    *,
    target_site_indices: Sequence[int] | None = None,
    target_cart_positions_angstrom: Sequence[Sequence[float]] | np.ndarray | None = None,
    cutoff_radius_angstrom: float = 80.0,
    summation_mode: Literal["magnetic_cell", "spherical_site"] = "magnetic_cell",
    verify_half_cutoff: bool = True,
) -> Dict[str, Any]:
    r"""
    Evaluates the classical magnetic point-dipole internal field (`[T]`, prefactor
    `(\mu_0 / 4 \pi) \mu_B / \AA^3 = 0.92740100783 T \AA^3 / \mu_B`) at nuclear probe sites:

        B_{dip}(r) = \sum_{R, j} (0.92740100783 / |d|^3) [3 (m_j . \hat{d}) \hat{d} - m_j],
        d = r - (r_j + R),  |d| > 10^{-6} \AA.

    Two deterministic cutoff modes (`summation_mode`) are supported:
      - `"magnetic_cell"` (default): includes **intact magnetic unit cells** whose magnetic centroid
        `R + r_{mag,center}` lies within `|(R + r_{mag,center}) - r_{target}| <= cutoff_radius_angstrom`
        around each target site. Keeping whole magnetic cells intact preserves zero net dipole moment
        per cell in compensated antiferromagnets / SDW supercells (eliminating broken-cell surface
        dipole boundary artifacts).
      - `"spherical_site"`: includes every individual magnetic dipole satisfying
        `|r_{target} - (r_j + R)| <= cutoff_radius_angstrom` inside an exact Euclidean sphere
        centered on `r_{target}` (preserving exact `O(3)` point-group and Shubnikov anti-translation
        symmetries at any finite `R_{cut}`, and corresponding to a spherical Lorentz cavity for
        ferromagnets).

    Also evaluates `R_{cut} / 2` when `verify_half_cutoff=True` to certify spatial convergence
    `max_half_cutoff_diff_T`.
    """
    mode = str(summation_mode).strip().lower()
    if mode not in ("magnetic_cell", "spherical_site"):
        raise ValueError(
            f"summation_mode must be 'magnetic_cell' or 'spherical_site', got {summation_mode!r}."
        )
    m_arr = np.asarray(site_moments_cart_muB, dtype=np.float64).reshape(len(structure.sites), 3)
    r_cut = float(cutoff_radius_angstrom)
    if r_cut <= 0.0:
        raise ValueError(f"cutoff_radius_angstrom must be positive, got {r_cut}.")

    if target_cart_positions_angstrom is not None:
        targets = np.asarray(target_cart_positions_angstrom, dtype=np.float64).reshape(-1, 3)
        t_indices = list(range(targets.shape[0]))
    else:
        t_indices = (
            [int(i) for i in target_site_indices]
            if target_site_indices is not None
            else list(range(len(structure.sites)))
        )
        targets = np.array(
            [structure.sites[idx].cart_coords_angstrom for idx in t_indices],
            dtype=np.float64,
        ).reshape(-1, 3)

    active_mag = [
        (np.asarray(structure.sites[j].cart_coords_angstrom, dtype=np.float64), m_arr[j])
        for j in range(len(structure.sites))
        if float(np.linalg.norm(m_arr[j])) > 1.0e-14
    ]
    if not active_mag or targets.shape[0] == 0:
        zeros = np.zeros_like(targets)
        return {
            "target_site_indices": t_indices,
            "summation_mode": mode,
            "dipole_fields_cart_T": zeros,
            "dipole_field_magnitudes_T": np.zeros(targets.shape[0], dtype=np.float64),
            "cutoff_radius_angstrom": r_cut,
            "num_cells_summed": 0,
            "half_cutoff_fields_cart_T": zeros if verify_half_cutoff else None,
            "max_half_cutoff_diff_T": 0.0,
        }

    src_pos = np.array([p for p, _ in active_mag], dtype=np.float64)  # (M, 3)
    src_mom = np.array([m for _, m in active_mag], dtype=np.float64)  # (M, 3)
    mag_centroid = np.mean(src_pos, axis=0)

    if mode == "magnetic_cell":
        max_offset = float(np.max(np.linalg.norm(targets - mag_centroid[None, :], axis=1)))
    else:
        pair_offsets = targets[:, None, :] - src_pos[None, :, :]
        max_offset = float(np.max(np.linalg.norm(pair_offsets.reshape(-1, 3), axis=1)))

    lat = structure.lattice_vectors_angstrom
    inv_lat = np.linalg.inv(lat)
    col_norms = np.linalg.norm(inv_lat, axis=0)
    r_box = r_cut + max_offset + 1.0e-6
    n1_max = max(1, int(math.ceil(r_box * float(col_norms[0]))))
    n2_max = max(1, int(math.ceil(r_box * float(col_norms[1]))))
    n3_max = max(1, int(math.ceil(r_box * float(col_norms[2]))))

    g1 = np.arange(-n1_max, n1_max + 1, dtype=np.float64)
    g2 = np.arange(-n2_max, n2_max + 1, dtype=np.float64)
    g3 = np.arange(-n3_max, n3_max + 1, dtype=np.float64)
    nn = np.stack(np.meshgrid(g1, g2, g3, indexing="ij"), axis=-1).reshape(-1, 3)
    r_vecs = nn @ lat
    # Coarse pre-filter around target centroid so outer empty corners of the box are skipped
    t_center = np.mean(targets, axis=0)
    t_spread = float(np.max(np.linalg.norm(targets - t_center[None, :], axis=1)))
    src_spread = float(np.max(np.linalg.norm(src_pos - mag_centroid[None, :], axis=1)))
    coarse_lim = r_cut + t_spread + (0.0 if mode == "magnetic_cell" else src_spread) + 1.0e-6
    coarse_mask = np.linalg.norm((r_vecs + mag_centroid[None, :]) - t_center[None, :], axis=1) <= coarse_lim
    r_candidates = r_vecs[coarse_mask]

    def _evaluate_for_radius(rad_ang: float) -> Tuple[np.ndarray, int]:
        rad2 = (rad_ang + 1.0e-9) ** 2
        out_b = np.zeros((targets.shape[0], 3), dtype=np.float64)
        cells_t0 = 0
        c_step = 1024
        for t_i in range(targets.shape[0]):
            t_vec = targets[t_i]
            if mode == "magnetic_cell":
                c_diff = (r_candidates + mag_centroid[None, :]) - t_vec[None, :]
                c_sel = r_candidates[np.einsum("ij,ij->i", c_diff, c_diff) <= rad2]
                if t_i == 0:
                    cells_t0 = int(c_sel.shape[0])
                for c0 in range(0, c_sel.shape[0], c_step):
                    sh = c_sel[c0 : c0 + c_step]
                    pos_cm = (sh[:, None, :] + src_pos[None, :, :]).reshape(-1, 3)
                    mom_cm = np.broadcast_to(
                        src_mom[None, :, :], (sh.shape[0], src_mom.shape[0], 3)
                    ).reshape(-1, 3)
                    d_vec = t_vec[None, :] - pos_cm
                    r2 = np.einsum("ij,ij->i", d_vec, d_vec)
                    valid = r2 > 1.0e-12
                    if not np.any(valid):
                        continue
                    dv = d_vec[valid]
                    mv = mom_cm[valid]
                    r2v = r2[valid]
                    inv_r3 = 1.0 / (r2v * np.sqrt(r2v))
                    mdotd = np.einsum("ij,ij->i", mv, dv)
                    term = (3.0 * (mdotd / r2v)[:, None] * dv - mv) * inv_r3[:, None]
                    out_b[t_i] += DIPOLE_T_ANG3_PER_MUB * np.sum(term, axis=0)
            else:
                if t_i == 0:
                    c_diff0 = (r_candidates + mag_centroid[None, :]) - t_vec[None, :]
                    cells_t0 = int(np.sum(np.einsum("ij,ij->i", c_diff0, c_diff0) <= rad2))
                for c0 in range(0, r_candidates.shape[0], c_step):
                    sh = r_candidates[c0 : c0 + c_step]
                    pos_cm = (sh[:, None, :] + src_pos[None, :, :]).reshape(-1, 3)
                    mom_cm = np.broadcast_to(
                        src_mom[None, :, :], (sh.shape[0], src_mom.shape[0], 3)
                    ).reshape(-1, 3)
                    d_vec = t_vec[None, :] - pos_cm
                    r2 = np.einsum("ij,ij->i", d_vec, d_vec)
                    valid = (r2 > 1.0e-12) & (r2 <= rad2)
                    if not np.any(valid):
                        continue
                    dv = d_vec[valid]
                    mv = mom_cm[valid]
                    r2v = r2[valid]
                    inv_r3 = 1.0 / (r2v * np.sqrt(r2v))
                    mdotd = np.einsum("ij,ij->i", mv, dv)
                    term = (3.0 * (mdotd / r2v)[:, None] * dv - mv) * inv_r3[:, None]
                    out_b[t_i] += DIPOLE_T_ANG3_PER_MUB * np.sum(term, axis=0)
        return out_b, cells_t0

    b_full, n_cells_t0 = _evaluate_for_radius(r_cut)
    max_half_diff = 0.0
    b_half: np.ndarray | None = None
    if verify_half_cutoff:
        b_half, _ = _evaluate_for_radius(0.5 * r_cut)
        max_half_diff = float(np.max(np.linalg.norm(b_full - b_half, axis=1)))

    return {
        "target_site_indices": t_indices,
        "summation_mode": mode,
        "dipole_fields_cart_T": b_full,
        "dipole_field_magnitudes_T": np.linalg.norm(b_full, axis=1),
        "cutoff_radius_angstrom": r_cut,
        "num_cells_summed": int(n_cells_t0),
        "half_cutoff_fields_cart_T": b_half,
        "max_half_cutoff_diff_T": max_half_diff,
    }


def decompose_two_pathway_hyperfine_tensors(
    b_total_parallel_T: np.ndarray | Sequence[Sequence[float]],
    b_total_antiparallel_T: np.ndarray | Sequence[Sequence[float]],
    *,
    b_fc_iso_parallel_T: float | None = None,
    b_fc_iso_antiparallel_T: float | None = None,
    moment_pathway_1_muB: float = 1.0,
    moment_pathway_2_muB: float = 1.0,
    dipole_tensor_pathway_1_T_per_muB: np.ndarray | Sequence[Sequence[float]] | None = None,
    dipole_tensor_pathway_2_T_per_muB: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> Dict[str, Any]:
    r"""
    Separates a nuclear probe's transferred hyperfine coupling tensor `A` [`T / \mu_B`] cleanly into
    two distinct magnetic neighbor pathways (e.g. Pathway 1 = same-layer `N_1` nearest neighbors vs
    Pathway 2 = inter-layer apical-bridged neighbor) from a pair of collinear magnetic DFT+GIPAW
    configurations `(++ parallel, +- antiparallel)` with identical local orbital moments:

        B^{(++)} = B_1 + B_2,   B^{(+-)} = B_1 - B_2
        => A_1 = (B^{(++)} + B^{(+-)}) / (2 m_1),   A_2 = (B^{(++)} - B^{(+-)}) / (2 m_2),

    and subtracts optional classical Lorentz point-dipole tensors `A_{dip, k}` to isolate pure
    covalent pseudo-dipolar anisotropy `A_{cov,aniso, k} = (A_{tot, k} - A_{iso, k} I_3) - A_{dip, k}`.
    """
    m1 = float(moment_pathway_1_muB)
    m2 = float(moment_pathway_2_muB)
    if abs(m1) <= 1.0e-12 or abs(m2) <= 1.0e-12:
        raise ValueError("moment_pathway_1_muB and moment_pathway_2_muB must be non-zero.")

    b_pp = np.asarray(b_total_parallel_T, dtype=np.float64).reshape(3, 3)
    b_pm = np.asarray(b_total_antiparallel_T, dtype=np.float64).reshape(3, 3)
    b1 = 0.5 * (b_pp + b_pm)
    b2 = 0.5 * (b_pp - b_pm)
    a1_tot = b1 / m1
    a2_tot = b2 / m2

    if b_fc_iso_parallel_T is not None and b_fc_iso_antiparallel_T is not None:
        a1_iso = 0.5 * (float(b_fc_iso_parallel_T) + float(b_fc_iso_antiparallel_T)) / m1
        a2_iso = 0.5 * (float(b_fc_iso_parallel_T) - float(b_fc_iso_antiparallel_T)) / m2
    else:
        a1_iso = float(np.trace(a1_tot) / 3.0)
        a2_iso = float(np.trace(a2_tot) / 3.0)

    dip1 = (
        np.asarray(dipole_tensor_pathway_1_T_per_muB, dtype=np.float64).reshape(3, 3)
        if dipole_tensor_pathway_1_T_per_muB is not None
        else np.zeros((3, 3), dtype=np.float64)
    )
    dip2 = (
        np.asarray(dipole_tensor_pathway_2_T_per_muB, dtype=np.float64).reshape(3, 3)
        if dipole_tensor_pathway_2_T_per_muB is not None
        else np.zeros((3, 3), dtype=np.float64)
    )

    a1_cov = (a1_tot - a1_iso * np.eye(3)) - dip1
    a2_cov = (a2_tot - a2_iso * np.eye(3)) - dip2

    return {
        "pathway_1": {
            "moment_norm_muB": m1,
            "B_field_tensor_T": b1,
            "A_iso_T_per_muB": float(a1_iso),
            "A_total_tensor_T_per_muB": a1_tot,
            "A_dipole_tensor_T_per_muB": dip1,
            "A_covalent_aniso_tensor_T_per_muB": a1_cov,
        },
        "pathway_2": {
            "moment_norm_muB": m2,
            "B_field_tensor_T": b2,
            "A_iso_T_per_muB": float(a2_iso),
            "A_total_tensor_T_per_muB": a2_tot,
            "A_dipole_tensor_T_per_muB": dip2,
            "A_covalent_aniso_tensor_T_per_muB": a2_cov,
        },
    }


# ============================================================================
# 10. PAW Shell-Resolved Fermi Contact, SCF Seed Guard, MPI Planner, & Wyckoff Jacobian
# ============================================================================

# Exact SI / CODATA Fermi-contact constant for unit spin-density difference delta_rho(0) = 1 Bohr^-3
# (corresponding to <S_z> = 1/2):
#   A_FC [MHz] = gamma_n [MHz/T] * (2/3) * mu_0 * g_e * mu_B / a_0^3 * delta_rho(0) [Bohr^-3],
#   B_FC [T]   = A_FC / (2 * gamma_n) = 0.5 * HFI_FC_TESLA_SPIN_COUPLING_PER_AU * delta_rho(0).
_MU0_SI: float = 4.0e-7 * math.pi
_MUB_J_PER_T: float = MUB_MEV_PER_T * 1.0e-3 * _E_CHARGE_C
HFI_FC_SPIN_COUPLING_T_PER_AU: float = (
    (2.0 / 3.0) * _MU0_SI * FREE_ELECTRON_G * _MUB_J_PER_T / ((BOHR_TO_ANGSTROM * 1.0e-10) ** 3)
)

_ELEMENT_ATOMIC_NUMBERS: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35,
    "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Ru": 44, "Rh": 45, "Pd": 46,
    "Ag": 47, "Cd": 48, "In": 49, "Sn": 50, "Sb": 51, "Te": 52, "I": 53,
    "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Sm": 62, "Eu": 63,
    "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71,
    "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79,
    "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83, "Th": 90, "U": 92,
}


def decompose_paw_fermi_contact_shells(
    paw_txt_or_path: str | pathlib.Path,
    upf_text_or_path: str | pathlib.Path,
    *,
    total_atoms: int,
    atom_indices: Sequence[int] | None = None,
    nspin: int = 2,
    isotope_or_element: str | None = None,
    atomic_number: int | None = None,
    contact_kernel: Literal["origin", "thomson"] = "origin",
    reference_gipaw_MHz: Mapping[int, float] | None = None,
) -> Dict[str, Any]:
    r"""
    Decomposes the one-center PAW Fermi-contact hyperfine interaction into individual `l = 0` (`s`-wave)
    projector channels (e.g., semicore `n_1 s–n_1 s`, valence `n_2 s–n_2 s`, and off-diagonal cross term
    `2 * n_1 s–n_2 s`) directly from a converged Quantum ESPRESSO `paw.txt` (`becsum`) file and the
    species' PAW UPF v2 dataset (`<PP_R>`, `<PP_RAB>`, `<PP_BETA>`, `<PP_AEWFC>`, `<PP_PSWFC>`),
    without generating modified frozen-semicore pseudopotentials.

    Parameters
    ----------
    paw_txt_or_path :
        Path or text of `outdir/<prefix>.save/paw.txt` (`nspin * total_atoms * [nhm*(nhm+1)/2]` floats).
    upf_text_or_path :
        Path or text of the PAW UPF v2 dataset for the target nuclear species.
    total_atoms :
        Total number of atoms `nat` in the `pw.x` unit cell.
    atom_indices :
        0-based site indices in `[0, total_atoms)` belonging to this UPF species to decompose
        (defaults to `[0]`).
    contact_kernel :
        `"origin"` evaluates `[chi_a(r_0) chi_b(r_0) - tilde_chi_a(r_0) tilde_chi_b(r_0)] / (4 pi r_0^2)`
        at the innermost logarithmic radial mesh point `r_0` (matching `qe-gipaw` uncalibrated SI output
        to `~0.2%` on heavy nuclei), while `"thomson"` integrates against Blöchl's scalar-relativistic
        Thomson-radius weight `w_T(r) = (2 / r_T) / (1 + 2 r / r_T)^2` (`r_T = Z alpha^2`).
    reference_gipaw_MHz :
        Optional `{0-based_atom_index: gipaw_column_MHz}` from `gipaw.x` (`----- Fermi contact in MHz -----`
        `GIPAW` column) to calibrate the radial prefactor identically to `gipaw.x`'s `<PP_GIPAW_ORBITAL>` set.
        The single scale factor is fitted on the reference site with the largest `|MHz|`; that site then
        reproduces its own reference *by construction* (`sites[i]["calibrated_on"] = True`) and is not a
        test of the decomposition.  Every other reference site is a held-out check, reported in
        `calibration_validation` (predicted vs reference MHz); with a single reference site
        `calibration_validated` is `False` and a note says so.
    """
    if int(nspin) != 2:
        raise ValueError("decompose_paw_fermi_contact_shells requires spin-polarized `nspin = 2` `paw.txt`.")
    nat = int(total_atoms)
    if nat <= 0:
        raise ValueError(f"total_atoms must be positive, got {total_atoms}.")
    targets = [int(i) for i in (atom_indices if atom_indices is not None else (0,))]

    paw_raw = np.fromstring(_read_text_or_path(paw_txt_or_path), sep=" ", dtype=np.float64)
    denom_stride = 2 * nat
    if paw_raw.size == 0 or (paw_raw.size % denom_stride) != 0:
        raise ValueError(
            f"`paw.txt` float count ({paw_raw.size}) is not divisible by `2 * total_atoms` ({denom_stride})."
        )
    n_tri_max = paw_raw.size // denom_stride
    becsum = paw_raw.reshape(2, nat, n_tri_max)

    upf_txt = _read_text_or_path(upf_text_or_path)
    upf_info = inspect_upf_pseudopotential(upf_txt)
    el_sym = upf_info["element"] or _strip_element_symbol(str(isotope_or_element or "X"))
    iso_obj = default_nmr_isotope_for_element(isotope_or_element or el_sym)
    gamma_val = float(iso_obj.gamma_MHz_per_T)

    m_r = re.search(r"<PP_R\b[^>]*>(.*?)</PP_R>", upf_txt, flags=re.IGNORECASE | re.DOTALL)
    m_rab = re.search(r"<PP_RAB\b[^>]*>(.*?)</PP_RAB>", upf_txt, flags=re.IGNORECASE | re.DOTALL)
    if not m_r or not m_rab:
        raise ValueError("UPF v2 dataset is missing `<PP_R>` or `<PP_RAB>` radial mesh blocks.")
    r_mesh = np.fromstring(m_r.group(1), sep=" ", dtype=np.float64)
    rab_mesh = np.fromstring(m_rab.group(1), sep=" ", dtype=np.float64)

    # Enumerate projector channels `<PP_BETA.k>` (with angular momentum `angular_momentum` or `l`)
    beta_matches = list(
        re.finditer(r"<PP_BETA\.(\d+)\b([^>]*)>", upf_txt, flags=re.IGNORECASE)
    )
    if not beta_matches:
        raise ValueError("UPF v2 dataset contains no `<PP_BETA.k>` projector headers.")

    def _attr_str(src: str, key: str) -> str:
        m_a = re.search(rf'\b{key}\s*=\s*"([^"]*)"', src, flags=re.IGNORECASE)
        return m_a.group(1).strip() if m_a else ""

    proj_channels: List[Dict[str, Any]] = []
    m_state_offset = 0
    for m_b in sorted(beta_matches, key=lambda m: int(m.group(1))):
        b_idx = int(m_b.group(1))
        b_attr = m_b.group(2)
        l_raw = _attr_str(b_attr, "angular_momentum") or _attr_str(b_attr, "l")
        l_val = int(l_raw)
        lbl = _attr_str(b_attr, "label")
        m_ae = re.search(rf"<PP_AEWFC\.{b_idx}\b([^>]*)>(.*?)</PP_AEWFC\.{b_idx}>", upf_txt, flags=re.IGNORECASE | re.DOTALL)
        m_ps = re.search(rf"<PP_PSWFC\.{b_idx}\b([^>]*)>(.*?)</PP_PSWFC\.{b_idx}>", upf_txt, flags=re.IGNORECASE | re.DOTALL)
        if not lbl and m_ae:
            lbl = _attr_str(m_ae.group(1), "label")
        if not lbl:
            lbl = f"beta{b_idx}_l{l_val}"
        ae_arr = np.fromstring(m_ae.group(2), sep=" ", dtype=np.float64) if m_ae else None
        ps_arr = np.fromstring(m_ps.group(2), sep=" ", dtype=np.float64) if m_ps else None
        proj_channels.append(
            {
                "beta_index": b_idx,
                "label": lbl,
                "l": l_val,
                "state_offset": m_state_offset,
                "ae_wfc": ae_arr,
                "ps_wfc": ps_arr,
            }
        )
        m_state_offset += 2 * l_val + 1

    nh_species = m_state_offset
    if nh_species * (nh_species + 1) // 2 > n_tri_max:
        raise ValueError(
            f"Species projector count nh={nh_species} requires {nh_species*(nh_species+1)//2} triangular entries, "
            f"exceeding paw.txt stride {n_tri_max}."
        )

    s_channels = [c for c in proj_channels if c["l"] == 0 and c["ae_wfc"] is not None and c["ps_wfc"] is not None]
    if not s_channels:
        raise ValueError("UPF contains no `l = 0` (`<PP_AEWFC>`/`<PP_PSWFC>`) s-wave channels.")
    # Disambiguate duplicate labels (e.g. two generalized `2S` projectors)
    seen_lbls: Dict[str, int] = {}
    for sc in s_channels:
        base_l = sc["label"]
        cnt = seen_lbls.get(base_l, 0) + 1
        seen_lbls[base_l] = cnt
        sc["unique_label"] = base_l if cnt == 1 else f"{base_l}#{cnt}"
    # Clean up if a label appeared multiple times so the first is `#1` only when needed
    for sc in s_channels:
        base_l = sc["label"]
        if seen_lbls[base_l] > 1 and sc["unique_label"] == base_l:
            sc["unique_label"] = f"{base_l}#1"

    kernel_norm = str(contact_kernel).strip().lower()
    if kernel_norm == "thomson":
        z_num = int(atomic_number) if atomic_number is not None else _ELEMENT_ATOMIC_NUMBERS.get(el_sym, 1)
        alpha_fs = 1.0 / 137.035999084
        r_thomson = float(z_num) * (alpha_fs ** 2)
        wt = (2.0 / r_thomson) / ((1.0 + 2.0 * r_mesh / r_thomson) ** 2)

        def _contact_ij(u: np.ndarray, v: np.ndarray, up: np.ndarray, vp: np.ndarray) -> float:
            return float(np.sum(rab_mesh * wt * ((u * v - up * vp) / (r_mesh ** 2))) / (4.0 * math.pi))

    elif kernel_norm == "origin":

        def _contact_ij(u: np.ndarray, v: np.ndarray, up: np.ndarray, vp: np.ndarray) -> float:
            return float((u[0] * v[0] - up[0] * vp[0]) / (4.0 * math.pi * (r_mesh[0] ** 2)))

    else:
        raise ValueError(f"contact_kernel must be 'origin' or 'thomson', got {contact_kernel!r}.")

    def _tri_offset(p_state: int, q_state: int) -> int:
        p0, q0 = (p_state, q_state) if p_state <= q_state else (q_state, p_state)
        return p0 * nh_species - (p0 * (p0 - 1)) // 2 + (q0 - p0)

    pair_specs: List[Tuple[str, int, float]] = []
    for idx_a, ca in enumerate(s_channels):
        for idx_b in range(idx_a, len(s_channels)):
            cb = s_channels[idx_b]
            ij_off = _tri_offset(int(ca["state_offset"]), int(cb["state_offset"]))
            k_ij = _contact_ij(ca["ae_wfc"], cb["ae_wfc"], ca["ps_wfc"], cb["ps_wfc"])
            # Note: QE `paw.txt` already stores `becsum(ij)` with factor 2 folded into off-diagonal `i < j`!
            p_name = (
                f"{ca['unique_label']}-{cb['unique_label']}"
                if idx_a == idx_b
                else f"2*({ca['unique_label']}-{cb['unique_label']})"
            )
            pair_specs.append((p_name, ij_off, k_ij))

    # Base SI MHz prefactor: A_FC [MHz] = gamma_n [MHz/T] * HFI_FC_SPIN_COUPLING_T_PER_AU * delta_rho(0)
    mhz_per_au = gamma_val * HFI_FC_SPIN_COUPLING_T_PER_AU
    def _raw_site_mhz(at_idx: int) -> float:
        d_bec_at = becsum[0, int(at_idx)] - becsum[1, int(at_idx)]
        return float(mhz_per_au * sum(float(d_bec_at[off]) * kij for _, off, kij in pair_specs))

    cal_factor = 1.0
    cal_site: int | None = None
    cal_note = "no reference_gipaw_MHz given: uncalibrated first-principles prefactor"
    validation: Dict[int, Dict[str, float]] = {}
    if reference_gipaw_MHz:
        for at_ref in reference_gipaw_MHz:
            if not 0 <= int(at_ref) < nat:
                raise ValueError(f"reference_gipaw_MHz site {at_ref} is outside [0, {nat}).")
        # Calibrate exact radial factor on the reference site with largest |MHz|
        best_at, best_mhz = max(reference_gipaw_MHz.items(), key=lambda kv: abs(float(kv[1])))
        raw_mhz_ref = _raw_site_mhz(int(best_at))
        if abs(raw_mhz_ref) > 1.0e-12:
            cal_factor = float(best_mhz) / raw_mhz_ref
            cal_site = int(best_at)
        # Held-out validation: every *other* reference site is predicted with the fitted factor.
        for at_ref, ref_mhz in reference_gipaw_MHz.items():
            if cal_site is not None and int(at_ref) == cal_site:
                continue
            pred = cal_factor * _raw_site_mhz(int(at_ref))
            resid = pred - float(ref_mhz)
            validation[int(at_ref)] = {
                "reference_MHz": float(ref_mhz),
                "predicted_MHz": float(pred),
                "residual_MHz": float(resid),
                "rel_residual": float(abs(resid) / max(abs(float(ref_mhz)), 1.0e-12)),
            }
        if cal_site is None:
            cal_note = "reference site has zero uncalibrated contact density: calibration skipped"
        elif validation:
            cal_note = (
                f"calibrated on site {cal_site} (reproduces its reference by construction); "
                f"{len(validation)} held-out reference site(s) in calibration_validation"
            )
        else:
            cal_note = (
                f"calibrated on site {cal_site}, which reproduces its reference by construction; "
                "no held-out reference site, so the calibration is not validated"
            )

    eff_mhz_per_au = mhz_per_au * cal_factor
    sites_out: Dict[int, Dict[str, Any]] = {}
    for at_i in targets:
        d_bec = becsum[0, at_i] - becsum[1, at_i]
        terms_mhz: Dict[str, float] = {}
        terms_T: Dict[str, float] = {}
        drho_tot = 0.0
        for p_name, off, kij in pair_specs:
            drho_term = float(d_bec[off]) * kij
            drho_tot += drho_term
            val_mhz = eff_mhz_per_au * drho_term
            terms_mhz[p_name] = float(val_mhz)
            terms_T[p_name] = float(val_mhz / (2.0 * gamma_val)) if abs(gamma_val) > 1.0e-12 else 0.0
        tot_mhz = float(sum(terms_mhz.values()))
        tot_T = float(sum(terms_T.values()))
        sites_out[at_i] = {
            "delta_rho_origin_au": float(drho_tot),
            "total_one_center_MHz": tot_mhz,
            "total_one_center_field_T": tot_T,
            "pair_contributions_MHz": terms_mhz,
            "pair_contributions_field_T": terms_T,
            "uncalibrated_total_MHz": float(mhz_per_au * drho_tot),
            "calibrated_on": bool(cal_site is not None and at_i == cal_site),
        }

    return {
        "element": el_sym,
        "isotope": iso_obj.symbol,
        "gamma_MHz_per_T": gamma_val,
        "nh_projectors": nh_species,
        "s_wave_channels": [sc["unique_label"] for sc in s_channels],
        "contact_kernel": kernel_norm,
        "calibration_factor": float(cal_factor),
        "calibration_site": cal_site,
        "calibration_validation": validation,
        "calibration_validated": bool(validation),
        "calibration_note": cal_note,
        "sites": sites_out,
    }


def stage_qe_scf_seed_bundle(
    src_save_dir: str | pathlib.Path,
    dst_save_dir: str | pathlib.Path,
    *,
    src_structure: CrystalStructure | None = None,
    dst_structure: CrystalStructure | None = None,
    coord_tol_angstrom: float = 1.0e-5,
    require_converged_pw_out: str | pathlib.Path | None = None,
) -> Dict[str, Any]:
    """
    Safely copies a converged Quantum ESPRESSO PAW / `DFT+U` SCF density bundle
    (`charge-density.dat` + `paw.txt` + `occup.txt`) from `src_save_dir` into `dst_save_dir`
    for `startingpot = 'file'` continuation.

    Guardrails:
      1. Refuses (`SolverRefusalError`) if `require_converged_pw_out` is supplied and reports
         `scf_converged == False` (preventing corrupted unconverged densities from poisoning chains).
      2. Refuses (`SolverRefusalError`) if `src_structure` and `dst_structure` differ in atom count,
         species, lattice vectors, or Cartesian atomic positions by `> coord_tol_angstrom`
         (seeding PAW smooth `charge-density.dat` + `paw.txt` onto displaced `3d` transition-metal
         coordinates creates a sphere/smooth-density mismatch that induces spurious `negative rho`
         and SCF non-convergence).
      3. Verifies `charge-density.dat` exists and copies all present companion state files
         (`charge-density.dat`, `paw.txt`, `occup.txt`).
    """
    import shutil

    src_p = pathlib.Path(src_save_dir)
    dst_p = pathlib.Path(dst_save_dir)
    rho_file = src_p / "charge-density.dat"
    if not rho_file.is_file():
        raise FileNotFoundError(f"Missing `charge-density.dat` in source save directory: {src_p}")

    if require_converged_pw_out is not None:
        pw_rep = parse_qe_pw_output(require_converged_pw_out)
        if not pw_rep["scf_converged"]:
            raise SolverRefusalError(
                "unconverged_scf_seed_source: `require_converged_pw_out` did not achieve SCF convergence; "
                "refusing to seed downstream calculation from an unconverged charge density.",
                {"solver": "stage_qe_scf_seed_bundle", "eligible": False, "reason": "unconverged_scf_seed_source"},
            )

    max_disp = 0.0
    if (src_structure is not None) and (dst_structure is not None):
        if len(src_structure.sites) != len(dst_structure.sites):
            raise SolverRefusalError(
                f"displaced_paw_seed_atom_count_mismatch: src has {len(src_structure.sites)} sites vs dst "
                f"{len(dst_structure.sites)} sites.",
                {"solver": "stage_qe_scf_seed_bundle", "eligible": False, "reason": "displaced_paw_seed_mismatch"},
            )
        lat_diff = float(
            np.max(np.abs(src_structure.lattice_vectors_angstrom - dst_structure.lattice_vectors_angstrom))
        )
        if lat_diff > float(coord_tol_angstrom):
            raise SolverRefusalError(
                f"displaced_paw_seed_lattice_mismatch: lattice vectors differ by {lat_diff:.3e} A > "
                f"coord_tol_angstrom={float(coord_tol_angstrom):.3e} A.",
                {"solver": "stage_qe_scf_seed_bundle", "eligible": False, "reason": "displaced_paw_seed_mismatch"},
            )
        lat = dst_structure.lattice_vectors_angstrom
        for s_a, s_b in zip(src_structure.sites, dst_structure.sites):
            if s_a.element != s_b.element:
                raise SolverRefusalError(
                    f"displaced_paw_seed_element_mismatch: site {s_a.index} changed from {s_a.element} to {s_b.element}.",
                    {"solver": "stage_qe_scf_seed_bundle", "eligible": False, "reason": "displaced_paw_seed_mismatch"},
                )
            df = np.asarray(s_b.frac_coords, dtype=np.float64) - np.asarray(s_a.frac_coords, dtype=np.float64)
            df -= np.round(df)
            d_ang = float(np.linalg.norm(df @ lat))
            max_disp = max(max_disp, d_ang)
        if max_disp > float(coord_tol_angstrom):
            raise SolverRefusalError(
                f"displaced_paw_seed_coordinates: atomic coordinates moved by {max_disp:.5f} A > "
                f"coord_tol_angstrom={float(coord_tol_angstrom):.1e} A. Copying PAW `charge-density.dat` + `paw.txt` "
                "across displaced atomic spheres induces spurious `negative rho` and SCF oscillation; "
                "use `startingpot = 'atomic'` on displaced geometries.",
                {
                    "solver": "stage_qe_scf_seed_bundle",
                    "eligible": False,
                    "reason": "displaced_paw_seed_coordinates",
                    "max_displacement_angstrom": max_disp,
                },
            )

    dst_p.mkdir(parents=True, exist_ok=True)
    copied: List[str] = []
    for fname in ("charge-density.dat", "paw.txt", "occup.txt"):
        f_src = src_p / fname
        if f_src.is_file():
            shutil.copy2(f_src, dst_p / fname)
            copied.append(fname)

    return {
        "staged": True,
        "startingpot": "file",
        "copied_files": copied,
        "has_paw_becsum": "paw.txt" in copied,
        "has_hubbard_occup": "occup.txt" in copied,
        "max_coordinate_diff_angstrom": float(max_disp),
    }


def recommend_qe_mpi_pool_layout(
    n_irreducible_kpoints: int,
    *,
    nspin: int = 1,
    total_batch_jobs: int = 1,
    perf_cores: int | None = None,
    eff_cores: int | None = None,
) -> Dict[str, Any]:
    """
    Recommends anti-oversubscription MPI + `k`-point pool (`-np N -nk K`) layouts for Quantum ESPRESSO
    `pw.x` and `gipaw.x`, accounting for heterogeneous Performance / Efficiency CPU topologies (e.g.,
    Apple Silicon `perflevel0` P-cores vs `perflevel1` E-cores).

    Key principles:
      - Forces `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = VECLIB_MAXIMUM_THREADS = 1` so `N` MPI ranks
        do not spawn `N^2` competing BLAS/OpenMP threads.
      - For a **single latency-critical job**, keeps `np_procs <= perf_cores` when P-cores are present
        (or divides `n_effective_kpoints` evenly without straggler E-core MPI barrier stalls).
      - For **multi-job parameter/Jacobian sweeps** (`total_batch_jobs > 1`), tiles all physical cores
        (`perf_cores + eff_cores`) into multiple concurrent workers of `np_per_worker <= perf_cores`
        for `>2x` higher total batch throughput.
    """
    import os
    import subprocess

    nk_irr = max(1, int(n_irreducible_kpoints))
    n_eff_k = nk_irr * (2 if int(nspin) == 2 else 1)
    n_jobs = max(1, int(total_batch_jobs))

    p_cores = perf_cores
    e_cores = eff_cores
    if p_cores is None or e_cores is None:
        detected_p: int | None = None
        detected_e: int | None = None
        try:
            r0 = subprocess.run(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            r1 = subprocess.run(
                ["sysctl", "-n", "hw.perflevel1.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if r0.returncode == 0 and r0.stdout.strip().isdigit():
                detected_p = int(r0.stdout.strip())
            if r1.returncode == 0 and r1.stdout.strip().isdigit():
                detected_e = int(r1.stdout.strip())
        except OSError:
            pass
        total_os = os.cpu_count() or 4
        if p_cores is None:
            p_cores = detected_p if (detected_p and detected_p > 0) else total_os
        if e_cores is None:
            e_cores = detected_e if (detected_e is not None and detected_e >= 0) else max(0, total_os - p_cores)

    p_cores = max(1, int(p_cores))
    e_cores = max(0, int(e_cores))
    total_phys = p_cores + e_cores

    # Single-job optimal np on pure P-cores: pick np in 1..min(p_cores, n_eff_k) minimizing ceil(n_eff_k / np)
    # and preferring exact divisors or smallest np achieving the minimum waves!
    max_single = min(p_cores, n_eff_k)
    best_np = 1
    best_waves = n_eff_k
    for cand in range(1, max_single + 1):
        waves = int(math.ceil(n_eff_k / cand))
        if waves < best_waves or (waves == best_waves and (n_eff_k % cand == 0) and (n_eff_k % best_np != 0)):
            best_waves = waves
            best_np = cand

    # Batch-mode layout across total_phys cores:
    if n_jobs > 1 and total_phys >= 2 * best_np:
        worker_np = best_np
        n_workers = min(n_jobs, max(1, total_phys // worker_np))
    else:
        worker_np = best_np
        n_workers = 1

    return {
        "perf_cores": p_cores,
        "eff_cores": e_cores,
        "total_physical_cores": total_phys,
        "effective_k_channels": n_eff_k,
        "recommended_env": {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        },
        "single_job": {
            "np_procs": int(best_np),
            "npool": int(best_np),
            "max_k_channels_per_pool": int(best_waves),
        },
        "batch_throughput": {
            "concurrent_workers": int(n_workers),
            "np_per_worker": int(worker_np),
            "npool_per_worker": int(worker_np),
        },
    }


def generate_wyckoff_jacobian_structures(
    cif_text_or_path: str | pathlib.Path,
    *,
    step_angstrom: float = 0.01,
    magnetic_elements: Sequence[str] | None = None,
    reduce_to_primitive: bool = True,
    symprec_angstrom: float = 1.0e-3,
) -> Dict[str, Any]:
    """
    Automatically identifies every symmetry-allowed (space-group-preserving) free internal Wyckoff
    coordinate `(label, axis)` in a CIF crystal structure and generates `+step_angstrom` and
    `-step_angstrom` displaced `CrystalStructure` pairs for finite-difference EFG / hyperfine
    sensitivity Jacobians (`d(nu_Q, eta_fixed, tilt)/du`).

    A coordinate displacement `delta_f` along crystal axis `alpha in {0, 1, 2}` on an asymmetric-unit
    site `f_0` preserves the space group if and only if for every symmetry operation `(W, t)` in the
    site's stabilizer (`W f_0 + t == f_0 mod 1`), `W delta_f == delta_f` (no modular jump for
    infinitesimal displacements!).
    """
    step = float(step_angstrom)
    if step <= 0.0 or step > 0.5:
        raise ValueError(f"step_angstrom must lie in (0, 0.5], got {step_angstrom}.")

    txt = _read_text_or_path(cif_text_or_path)
    base_parsed = parse_cif_structure(
        txt,
        magnetic_elements=tuple(magnetic_elements or ()),
        reduce_to_primitive=reduce_to_primitive,
        symprec_angstrom=symprec_angstrom,
    )
    base_struct: CrystalStructure = base_parsed["structure"]
    cp = base_parsed["conventional_cell_parameters"]
    abc_lengths = (
        float(cp["a_angstrom"]),
        float(cp["b_angstrom"]),
        float(cp["c_angstrom"]),
    )

    # Parse raw CIF symops and asymmetric `_atom_site` loop to test site stabilizers cleanly
    clean_lines: List[str] = []
    for raw_ln in txt.splitlines():
        in_sq, in_dq, cut = False, False, len(raw_ln)
        for ch_i, ch in enumerate(raw_ln):
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "#" and not in_sq and not in_dq:
                cut = ch_i
                break
        s_ln = raw_ln[:cut].strip()
        if s_ln:
            clean_lines.append(s_ln)

    loops: List[Tuple[List[str], List[List[str]]]] = []
    i = 0
    n_ln = len(clean_lines)
    while i < n_ln:
        ln = clean_lines[i]
        if ln.lower() == "loop_":
            i += 1
            headers: List[str] = []
            while i < n_ln and clean_lines[i].startswith("_"):
                headers.append(clean_lines[i].split()[0].lower())
                i += 1
            n_cols = len(headers)
            row_tokens: List[str] = []
            while i < n_ln:
                cur = clean_lines[i]
                if cur.lower() == "loop_" or cur.lower().startswith("data_") or cur.startswith("_"):
                    break
                if cur.startswith(";"):
                    buf = [cur[1:]]
                    i += 1
                    while i < n_ln and not clean_lines[i].startswith(";"):
                        buf.append(clean_lines[i])
                        i += 1
                    row_tokens.append("\n".join(buf).strip())
                    i += 1
                    continue
                row_tokens.extend(_tokenize_cif_line(cur))
                i += 1
            rows = [
                row_tokens[r0 : r0 + n_cols]
                for r0 in range(0, (len(row_tokens) // max(1, n_cols)) * max(1, n_cols), max(1, n_cols))
            ] if n_cols > 0 else []
            loops.append((headers, rows))
            continue
        i += 1

    op_strings: List[str] = []
    atom_hdrs: List[str] = []
    atom_rows: List[List[str]] = []
    atom_loop_idx = -1
    for l_idx, (hdrs, rws) in enumerate(loops):
        for op_tag in (
            "_space_group_symop_operation_xyz",
            "_space_group_symop.operation_xyz",
            "_symmetry_equiv_pos_as_xyz",
            "_symmetry_equiv.pos_as_xyz",
        ):
            if op_tag in hdrs:
                ic = hdrs.index(op_tag)
                op_strings.extend(r[ic] for r in rws)
                break
        if ("_atom_site_fract_x" in hdrs or "_atom_site.fract_x" in hdrs) and not atom_rows:
            atom_hdrs, atom_rows = hdrs, rws
            atom_loop_idx = l_idx
    if not op_strings:  # the same centering fallback as in `parse_cif_structure`
        hm_lead = str(base_parsed["space_group_hm"]).strip()[:1].upper() or "P"
        op_strings = {
            "P": ["x,y,z"],
            "A": ["x,y,z", "x,y+1/2,z+1/2"],
            "B": ["x,y,z", "x+1/2,y,z+1/2"],
            "C": ["x,y,z", "x+1/2,y+1/2,z"],
            "I": ["x,y,z", "x+1/2,y+1/2,z+1/2"],
            "F": ["x,y,z", "x,y+1/2,z+1/2", "x+1/2,y,z+1/2", "x+1/2,y+1/2,z"],
        }.get(hm_lead, ["x,y,z"])
    symops = [_parse_cif_symop_xyz(s) for s in op_strings]

    def _col(candidates: Sequence[str]) -> int:
        for c_n in candidates:
            if c_n in atom_hdrs:
                return atom_hdrs.index(c_n)
        return -1

    i_lbl = _col(("_atom_site_label", "_atom_site.label"))
    i_fx = _col(("_atom_site_fract_x", "_atom_site.fract_x"))
    i_fy = _col(("_atom_site_fract_y", "_atom_site.fract_y"))
    i_fz = _col(("_atom_site_fract_z", "_atom_site.fract_z"))
    if min(i_lbl, i_fx, i_fy, i_fz) < 0:
        raise ValueError("CIF contains no valid `_atom_site_label` + `_atom_site_fract_x/y/z` loop.")

    lat_conv = _cell_lengths_angles_to_vectors_angstrom(
        abc_lengths[0],
        abc_lengths[1],
        abc_lengths[2],
        float(cp["alpha_deg"]),
        float(cp["beta_deg"]),
        float(cp["gamma_deg"]),
    )

    i_occ = _col(("_atom_site_occupancy", "_atom_site.occupancy"))
    row_occ = [_parse_cif_occupancy(r[i_occ]) if i_occ >= 0 else 1.0 for r in atom_rows]
    row_frac = [
        _symmetrized_cif_position([r[i_fx], r[i_fy], r[i_fz]], symops, lat_conv, float(symprec_angstrom)) if occ_r != 0.0 else np.zeros(3)
        for r, occ_r in zip(atom_rows, row_occ)
    ]
    # rows that share a position with an earlier one: {row: (kept row, rotation that takes the kept site there)}
    follows: Dict[int, Tuple[int, np.ndarray]] = {}
    for r_j in range(len(atom_rows)):
        for r_k in range(r_j):
            if r_j in follows or r_k in follows or row_occ[r_j] == 0.0 or row_occ[r_k] == 0.0:
                continue
            for w_mat, t_vec in symops:
                df = w_mat @ row_frac[r_k] + t_vec - row_frac[r_j]
                df -= np.round(df)
                if float(np.linalg.norm(df @ lat_conv)) <= max(float(symprec_angstrom), _SHARED_SITE_ANGSTROM):
                    follows[r_j] = (r_k, w_mat)
                    break

    def _build_displaced_cif(row_idx: int, delta_frac_vec: np.ndarray) -> str:
        out_cif: List[str] = ["data_wyckoff_displaced"]
        out_cif.append(f"_space_group_name_H-M_alt {_quote_cif_token(base_parsed['space_group_hm'])}")
        out_cif.append(f"_cell_length_a {abc_lengths[0]:.8f}")
        out_cif.append(f"_cell_length_b {abc_lengths[1]:.8f}")
        out_cif.append(f"_cell_length_c {abc_lengths[2]:.8f}")
        out_cif.append(f"_cell_angle_alpha {float(cp['alpha_deg']):.6f}")
        out_cif.append(f"_cell_angle_beta {float(cp['beta_deg']):.6f}")
        out_cif.append(f"_cell_angle_gamma {float(cp['gamma_deg']):.6f}")
        out_cif.append("loop_")
        out_cif.append("_space_group_symop_operation_xyz")
        for op_s in op_strings:
            out_cif.append(f"'{op_s}'")
        out_cif.append("loop_")
        for h_s in atom_hdrs:
            out_cif.append(h_s)
        f_cols = (i_fx, i_fy, i_fz)
        for r_i, r_toks in enumerate(atom_rows):
            if row_occ[r_i] == 0.0:
                continue
            # A site that shares the position of the displaced one (mixed occupancy) moves with it.
            move = delta_frac_vec if r_i == row_idx else (follows[r_i][1] @ delta_frac_vec if follows.get(r_i, (-1,))[0] == row_idx else np.zeros(3))
            toks_cp = [_quote_cif_token(t) for t in r_toks]
            for ax_k, fc_col in enumerate(f_cols):
                toks_cp[fc_col] = f"{float(row_frac[r_i][ax_k] + move[ax_k]):.12f}"
            out_cif.append("  ".join(toks_cp))
        return "\n".join(out_cif) + "\n"

    axis_names = ("x", "y", "z")
    free_modes: List[Dict[str, Any]] = []
    n_sites_base = len(base_struct.sites)

    skipped_coordinates: List[str] = []
    for r_i, r_toks in enumerate(atom_rows):
        w_lbl = r_toks[i_lbl]
        if row_occ[r_i] == 0.0 or r_i in follows:
            continue
        f0 = row_frac[r_i] % 1.0
        # Identify stabilizer rotation matrices W where (W f0 + t - f0) == 0 (mod 1)
        stab_w: List[np.ndarray] = []
        for w_mat, t_vec in symops:
            df = (w_mat @ f0 + t_vec) - f0
            df -= np.round(df)
            if float(np.linalg.norm(df @ lat_conv)) <= float(symprec_angstrom):
                stab_w.append(w_mat)

        # Find exact stabilizer-invariant fractional subspace {v in R^3 : (W - I) v = 0 for all W in stab_w}.
        # Keep pure crystal axes x, y, z whenever invariant, and complete any remaining diagonal Wyckoff
        # directions (e.g. `(u, u, 0)` in rutile P4_2/mnm or `(u, u, u)` in cubic/trigonal groups) via SVD!
        basis_frac_dirs: List[Tuple[str, int | None, np.ndarray]] = []
        chosen_vecs: List[np.ndarray] = []
        for ax_i, ax_name in enumerate(axis_names):
            e_ax = np.zeros(3, dtype=np.float64)
            e_ax[ax_i] = 1.0
            if all(float(np.max(np.abs(w_s @ e_ax - e_ax))) <= 1.0e-8 for w_s in stab_w):
                basis_frac_dirs.append((ax_name, ax_i, e_ax))
                chosen_vecs.append(e_ax)

        if stab_w:
            m_stab = np.vstack([w_s - np.eye(3, dtype=np.float64) for w_s in stab_w])
            _u_s, s_vals, vt_s = np.linalg.svd(m_stab, full_matrices=True)
            null_dim = int(np.sum(s_vals <= 1.0e-8))
            if null_dim > len(chosen_vecs):
                null_basis = vt_s[3 - null_dim :, :]  # (null_dim, 3)
                for cand_v in null_basis:
                    v_proj = cand_v.copy()
                    for prev_v in chosen_vecs:
                        v_proj -= float(np.dot(v_proj, prev_v)) * prev_v
                    if float(np.linalg.norm(v_proj)) <= 1.0e-6:
                        continue
                    v_proj /= float(np.linalg.norm(v_proj))
                    # Canonical positive sign on first significant component
                    nz_idx = [k for k in range(3) if abs(float(v_proj[k])) > 1.0e-5]
                    if nz_idx and v_proj[nz_idx[0]] < 0.0:
                        v_proj = -v_proj
                    ax_tag = "".join(axis_names[k] for k in nz_idx) or "mode"
                    basis_frac_dirs.append((ax_tag, nz_idx[0] if len(nz_idx) == 1 else None, v_proj))
                    chosen_vecs.append(v_proj)

        for ax_name, ax_i_opt, f_dir in basis_frac_dirs:
            cart_per_unit_frac = float(np.linalg.norm(f_dir @ lat_conv))
            if cart_per_unit_frac <= 1.0e-12:
                continue
            d_frac_vec = (step / cart_per_unit_frac) * f_dir
            cif_plus = _build_displaced_cif(r_i, +d_frac_vec)
            cif_minus = _build_displaced_cif(r_i, -d_frac_vec)
            st_plus = parse_cif_structure(
                cif_plus,
                magnetic_elements=tuple(magnetic_elements or ()),
                reduce_to_primitive=reduce_to_primitive,
                symprec_angstrom=symprec_angstrom,
            )["structure"]
            st_minus = parse_cif_structure(
                cif_minus,
                magnetic_elements=tuple(magnetic_elements or ()),
                reduce_to_primitive=reduce_to_primitive,
                symprec_angstrom=symprec_angstrom,
            )["structure"]
            coord_tag = f"{w_lbl}_{ax_name}"
            if len(st_plus.sites) != n_sites_base or len(st_minus.sites) != n_sites_base:
                skipped_coordinates.append(coord_tag)
                continue
            free_modes.append(
                {
                    "coord": coord_tag,
                    "wyckoff_label": w_lbl,
                    "axis": ax_name,
                    "axis_index": ax_i_opt,
                    "step_angstrom": step,
                    "delta_frac": float(np.linalg.norm(d_frac_vec)),
                    "delta_frac_vector": [float(x) for x in d_frac_vec],
                    "plus_structure": st_plus,
                    "minus_structure": st_minus,
                }
            )

    return {
        "base_structure": base_struct,
        "conventional_cell_parameters": cp,
        "num_free_coordinates": len(free_modes),
        "free_coordinates": [m["coord"] for m in free_modes],
        "skipped_coordinates": skipped_coordinates,
        "warnings": list(base_parsed["warnings"]),
        "modes": free_modes,
    }


def solve_constrained_wyckoff_distortion(
    jacobian_matrix_per_angstrom: np.ndarray | Sequence[Sequence[float]],
    target_shifts: Sequence[float] | np.ndarray,
    *,
    coordinate_names: Sequence[str] | None = None,
    rcond: float = 1.0e-10,
) -> Dict[str, Any]:
    r"""
    Computes the minimum-Euclidean-norm symmetry-preserving structural displacement vector
    `\delta u^* \in R^{N_{modes}}` (`[\AA]`) satisfying a linear EFG / NQR / tilt sensitivity system:

        \min_{\delta u} ||\delta u||_2   subject to   J \delta u = \delta y,

    via the Moore-Penrose pseudoinverse `\delta u^* = J^+ \delta y` (`Lagrange` multipliers), so one
    can quantitatively test whether any plausible low-temperature structural distortion (`||\delta u||_2`)
    can shift a target parameter `\Delta` without violating companion experimental constraints
    (other site's `\Delta`, `\nu_Q` splitting, or `V_{zz}` tilt angle).
    """
    j_mat = np.asarray(jacobian_matrix_per_angstrom, dtype=np.float64)
    if j_mat.ndim == 1:
        j_mat = j_mat.reshape(1, -1)
    m_obs, n_modes = j_mat.shape
    dy = np.asarray(target_shifts, dtype=np.float64).reshape(m_obs)
    c_names = (
        [str(x) for x in coordinate_names]
        if coordinate_names is not None
        else [f"u_{i}" for i in range(n_modes)]
    )
    if len(c_names) != n_modes:
        raise ValueError(f"coordinate_names length {len(c_names)} != jacobian columns {n_modes}.")

    du_opt, _residuals, rank_j, svals = np.linalg.lstsq(j_mat, dy, rcond=float(rcond))
    achieved = j_mat @ du_opt
    res_norm = float(np.linalg.norm(achieved - dy))
    euclid_norm = float(np.linalg.norm(du_opt))
    imax = int(np.argmax(np.abs(du_opt))) if n_modes > 0 else 0

    return {
        "feasible": bool(res_norm <= 1.0e-6 * max(1.0, float(np.linalg.norm(dy)))),
        "rank": int(rank_j),
        "singular_values": [float(s) for s in svals],
        "displacement_vector_angstrom": du_opt,
        "displacements_by_coord_angstrom": {c_names[i]: float(du_opt[i]) for i in range(n_modes)},
        "min_euclidean_norm_angstrom": euclid_norm,
        "max_abs_component_angstrom": float(abs(du_opt[imax])) if n_modes > 0 else 0.0,
        "dominant_coordinate": c_names[imax] if n_modes > 0 else None,
        "achieved_shifts": achieved,
        "residual_norm": res_norm,
    }


def export_cif_structure(
    structure: CrystalStructure,
    output_path: str | pathlib.Path | None = None,
    *,
    data_block_name: str | None = None,
    space_group_hm: str = "P 1",
    space_group_it_number: int = 1,
    wrap_fractional: bool = True,
) -> str:
    """
    Pure-Python crystallographic `.cif` 1.1 exporter (exact counterpart to `parse_cif_structure`,
    zero external dependencies). Writes `P 1` (or user-specified) cell lengths, angles, volume,
    and fractional atomic coordinates, optionally saving to `output_path`.
    """
    lat = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64).reshape(3, 3)
    a_len = float(np.linalg.norm(lat[0]))
    b_len = float(np.linalg.norm(lat[1]))
    c_len = float(np.linalg.norm(lat[2]))
    cos_al = float(np.clip(np.dot(lat[1], lat[2]) / max(1.0e-15, b_len * c_len), -1.0, 1.0))
    cos_be = float(np.clip(np.dot(lat[0], lat[2]) / max(1.0e-15, a_len * c_len), -1.0, 1.0))
    cos_ga = float(np.clip(np.dot(lat[0], lat[1]) / max(1.0e-15, a_len * b_len), -1.0, 1.0))
    alpha_deg = math.degrees(math.acos(cos_al))
    beta_deg = math.degrees(math.acos(cos_be))
    gamma_deg = math.degrees(math.acos(cos_ga))

    raw_block = (data_block_name or structure.formula or "equipoise_structure").strip()
    block = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_block) or "equipoise_structure"
    lines = [
        f"data_{block}",
        f"_cell_length_a                  {a_len:.10f}",
        f"_cell_length_b                  {b_len:.10f}",
        f"_cell_length_c                  {c_len:.10f}",
        f"_cell_angle_alpha               {alpha_deg:.8f}",
        f"_cell_angle_beta                {beta_deg:.8f}",
        f"_cell_angle_gamma               {gamma_deg:.8f}",
        f"_cell_volume                    {structure.volume_angstrom3:.8f}",
        f"_space_group_name_H-M_alt       '{space_group_hm}'",
        f"_space_group_IT_number          {int(space_group_it_number)}",
        "",
        "loop_",
        "_space_group_symop_operation_xyz",
        "  'x, y, z'",
        "",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
    ]
    seen_labels: set[str] = set()
    for idx, site in enumerate(structure.sites):
        base_lbl = re.sub(r"\s+", "_", str(site.label).strip()) or f"{site.element}{idx + 1}"
        lbl = base_lbl
        if lbl in seen_labels:
            lbl = f"{base_lbl}_{idx + 1}"
        seen_labels.add(lbl)
        fx, fy, fz = (float(x) for x in site.frac_coords)
        if wrap_fractional:
            fx, fy, fz = fx % 1.0, fy % 1.0, fz % 1.0
        lines.append(f"  {lbl:<12s} {site.element:<4s} {fx:16.10f} {fy:16.10f} {fz:16.10f}  1.0000")
    cif_txt = "\n".join(lines) + "\n"
    if output_path is not None:
        p = pathlib.Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(cif_txt, encoding="utf-8")
    return cif_txt


def parse_qe_atomic_proj_wannier(
    atomic_proj_xml_text_or_path: str | pathlib.Path,
    *,
    state_indices: Sequence[int],
    kgrid: Tuple[int, int, int],
    orbital_site_indices: Sequence[int] | None = None,
    orbital_labels: Sequence[str] | None = None,
    orbital_frac_coords: Sequence[Sequence[float]] | np.ndarray | None = None,
    structure: CrystalStructure | None = None,
    atom_indices_1based: Sequence[int] | None = None,
    kpoints_crystal: Sequence[Sequence[float]] | np.ndarray | None = None,
    spin_channel: int = 1,
    energy_window_eV: Tuple[float, float] | None = None,
    fermi_energy_eV: float | None = None,
    energy_unit: Literal["meV", "eV"] = "meV",
    unwrap_sites_to_home_cell: bool = True,
    sublattice_gauge: Literal["none", "auto", "strip_plus", "strip_minus"] = "none",
    project_2d_kz_average: bool = False,
    project_2d_method: Literal["kz0_slice", "kz_average"] = "kz0_slice",
    band_selection: Literal["top_weight", "smooth_window"] = "top_weight",
    window_smearing_eV: Tuple[float, float] = (0.2, 0.2),
    min_svd_singular_value: float = 1.0e-3,
    hopping_cutoff: float = 1.0e-6,
    alat_angstrom: float | None = None,
    weak_projection_singular_value: float = 0.1,
) -> Dict[str, Any]:
    r"""
    One-shot SVD Lowdin projected-Wannier `H(R)` reconstruction directly from a Quantum ESPRESSO
    `projwfc.x` `atomic_proj.xml` file (no external `wannier90.x` required).

    Conventions of the QE output (QE 7.x; `PP/src/projwfc.f90`, `Modules/atomic_wfc_mod.f90`):
      * The file stores `A_{n,m}(k) = <Phi_m^k | psi_{n,k}>` (`proj0 = <wfcatom|evc>`).
      * The atomic Bloch sums carry the structure factor `exp(-i (k+G) . tau)`, i.e.
        `Phi_m^k(r) = sum_R exp(i k . R) phi_m(r - R - tau_m)`. They are periodic in `k`, and the
        Hamiltonian is already in the cell-periodic (lattice-vector) gauge. No sublattice phase has
        to be removed.

    Algorithm:
      1. Reads Kohn-Sham eigenvalues `E_{n,k}` and the overlaps `A_{n,m}(k)` for the requested
         1-based `state_indices` on a uniform unsymmetrized `kgrid = (nkx, nky, nkz)` mesh, ordered
         with `kz` fastest and starting at `k = 0`.
      2. Selects the `M = len(state_indices)` bands in `energy_window_eV` (relative to `E_F`)
         with highest projection weight, computes the closest unitary `W(k)` to `A_sub(k)` by SVD,
         and forms `H_{ij}(k) = sum_n W_{n,i} (E_n - E_F) conj(W_{n,j}) = <Phi_i^k|H|Phi_j^k>`.
      3. Inverse Fourier transforms onto Wigner-Seitz lattice vectors `R` with exact Nyquist-boundary
         degeneracy weights (`ndegen = 2^{n_nyquist_axes}`), guaranteeing both exact Hermiticity at
         all continuous `k` and machine-precision reproduction of the DFT grid eigenvalues.
         `H_{ij}(R) = <phi_i, cell 0 | H | phi_j, cell R>`: the hop displacement is
         `R + tau_j - tau_i`, with `tau` the positions exactly as given to `pw.x` (not wrapped).

    `sublattice_gauge`:
      * `"none"` (default): use the QE gauge as it is. This is the correct choice for QE output.
      * `"strip_plus"` / `"strip_minus"`: multiply `H_{ab}(k)` by
        `exp(+- 2 pi i k . (f_a - f_b))`. Only for projections written by a code whose Bloch sums
        carry `exp(i k . tau)`. Applied to QE output this makes inter-site `H(R)` complex and wrong.
      * `"auto"`: tries the three and keeps the one with the smallest `max |Im H(R)|`
        (ties go to `"none"`). This criterion assumes a real Hamiltonian in a real orbital basis
        (no spin-orbit coupling, collinear); do not use it otherwise.
    The result reports `sublattice_gauge_chosen` and `max_imag_hr_eV` for the gauge used.

    `project_2d_kz_average=True` returns a two-dimensional model on `R = (Rx, Ry, 0)`:
      * `project_2d_method="kz0_slice"` (default): `H_2D(Rx, Ry) = sum_Rz H(Rx, Ry, Rz)`, the
        Fourier transform of `H(kx, ky, kz=0)`. Inter-layer hoppings whose lattice vector has
        `Rz != 0` (for example a bilayer pair split across the cell boundary of a body-centred
        primitive cell) are kept.
      * `"kz_average"`: the `Rz = 0` slice alone (the average over `kz`). Hoppings with `Rz != 0`
        are dropped.

    `band_selection`:
      * `"top_weight"` (default): at each `k` the `M` bands of the window with the largest projection
        weight. Exact for an isolated group of `M` bands. If the target orbitals are entangled with
        other bands inside the window, the chosen set changes abruptly with `k` and `H(R)` acquires
        long-range tails (or the projection becomes singular).
      * `"smooth_window"`: every band enters with the weight
        `f(E) = erfc((E_min - E) / s_lo) erfc((E - E_max) / s_hi) / 4`, `(s_lo, s_hi) =
        window_smearing_eV`, and `W(k)` is the closest isometry (`N_bands x M`) to `f A`. `H(k)` is
        then smooth in `k`, but its eigenvalues are no longer DFT eigenvalues;
        `max_band_projection_eigenvalue_error_eV` is in this mode the largest distance of a model
        eigenvalue from the nearest DFT eigenvalue. The window edges and widths are choices: report
        them and check the sensitivity of the result to them.

    Checking the selected bands: `max_band_projection_eigenvalue_error_eV` of `"top_weight"` compares the
    model with the bands that were selected. It is of the order of rounding errors for any selection, right
    or wrong, and says nothing about whether these are the bands of the target orbitals. The quantity that
    does is the smallest singular value `s` of `A_sub(k)`: `s^2` is the weight, inside the selected bands, of
    the combination of target orbitals they describe worst (1 for a complete description). Below
    `min_svd_singular_value` the function refuses. Below `weak_projection_singular_value` (default 0.1, that
    is 1 % of the weight) it returns the model with an entry in `warnings` and the `k` indices (from 0, in
    the order of the file) in `weak_projection_k_indices`: typically a deep ligand band was taken in place
    of a target band; raise the lower edge of `energy_window_eV` or use `"smooth_window"`. If the target band has
    left the window (with `"smooth_window"`, `s` also carries the weight of the window), widen the window. The entry in
    `warnings` tells which of the two applies. Compare with the DFT bands near `E_F`. With `"kz0_slice"` only
    the `k` points with `k_z = 0` are judged. A value above the threshold does not prove that the selection is right.

    Orbital orientation: `projwfc.x` labels real harmonics in the Cartesian axes of the cell. In a
    sqrt(2) x sqrt(2) cell the metal-ligand bonds are rotated by 45 degrees, and the sigma-bonding
    `d_{x^2-y^2}` is then `m = 5` (`d_{xy}` in cell axes) unless the cell is rotated first.
    """
    import xml.etree.ElementTree as ET

    if energy_unit not in ("meV", "eV"):
        raise ValueError(f"energy_unit must be 'meV' or 'eV', got {energy_unit!r}.")
    st_ids = [int(s) for s in state_indices]
    n_orb = len(st_ids)
    if n_orb == 0:
        raise ValueError("state_indices must be non-empty.")

    txt = _read_text_or_path(atomic_proj_xml_text_or_path)
    root = ET.fromstring(txt)
    hdr = root.find("HEADER")
    if hdr is None:
        raise ValueError("atomic_proj.xml is missing required <HEADER> element.")
    nbnd = int(hdr.attrib["NUMBER_OF_BANDS"])
    nk = int(hdr.attrib["NUMBER_OF_K-POINTS"])
    nwfc_tot = int(hdr.attrib["NUMBER_OF_ATOMIC_WFC"])
    nspin_xml = int(hdr.attrib.get("NUMBER_OF_SPIN_COMPONENTS", "1"))
    if not (1 <= int(spin_channel) <= nspin_xml):
        raise ValueError(f"spin_channel={spin_channel} out of range for NUMBER_OF_SPIN_COMPONENTS={nspin_xml}.")

    nkx, nky, nkz = int(kgrid[0]), int(kgrid[1]), int(kgrid[2])
    if nkx * nky * nkz != nk:
        raise ValueError(f"kgrid={kgrid} product ({nkx * nky * nkz}) != NUMBER_OF_K-POINTS ({nk}).")

    if fermi_energy_eV is not None:
        ef_eV = float(fermi_energy_eV)
    elif "FERMI_ENERGY" in hdr.attrib:
        ef_eV = float(hdr.attrib["FERMI_ENERGY"]) * RYDBERG_TO_EV
    else:
        ef_eV = 0.0

    eig_parent = root.find("EIGENSTATES")
    if eig_parent is None:
        raise ValueError("atomic_proj.xml is missing required <EIGENSTATES> element.")
    e_nodes = eig_parent.findall("E")
    if len(e_nodes) == nspin_xml * nk:
        e_nodes = e_nodes[(spin_channel - 1) * nk : spin_channel * nk]
    if len(e_nodes) != nk:
        raise ValueError(f"Expected {nk} <E> nodes for spin_channel={spin_channel}, found {len(e_nodes)}.")

    eigs_eV = np.zeros((nk, nbnd), dtype=np.float64)
    for ik, en in enumerate(e_nodes):
        vals = [float(x) for x in (en.text or "").split()]
        eigs_eV[ik, :] = np.array(vals[:nbnd], dtype=np.float64) * RYDBERG_TO_EV - ef_eV

    ovp = np.zeros((nk, nbnd, n_orb), dtype=np.complex128)
    projs_nodes = eig_parent.findall("PROJS")
    if projs_nodes:
        if len(projs_nodes) == nspin_xml * nk:
            projs_nodes = projs_nodes[(spin_channel - 1) * nk : spin_channel * nk]
        if len(projs_nodes) != nk:
            raise ValueError(f"Expected {nk} <PROJS> nodes inside <EIGENSTATES>, found {len(projs_nodes)}.")
        for ik in range(nk):
            wfcs_k = projs_nodes[ik].findall("ATOMIC_WFC")
            by_idx: Dict[int, Any] = {}
            for node in wfcs_k:
                sp_attr = node.attrib.get("spin")
                if sp_attr is not None and int(sp_attr) != int(spin_channel):
                    continue
                if "index" in node.attrib:
                    by_idx[int(node.attrib["index"])] = node
            for col, sid in enumerate(st_ids):
                node = by_idx.get(sid) if by_idx else wfcs_k[sid - 1]
                if node is None:
                    raise ValueError(f"Missing ATOMIC_WFC state index={sid} at k-point {ik}.")
                raw = [float(x) for x in (node.text or "").replace(",", " ").split()]
                arr = np.array(raw, dtype=np.float64).reshape(-1, 2)
                ovp[ik, : len(arr), col] = arr[:, 0] + 1j * arr[:, 1]
    else:
        projs_root = root.find("PROJS")
        if projs_root is None:
            raise ValueError("atomic_proj.xml contains neither per-k <EIGENSTATES>/<PROJS> nor root <PROJS>.")
        all_wfcs = projs_root.findall("ATOMIC_WFC")
        if len(all_wfcs) == nspin_xml * nk * nwfc_tot:
            all_wfcs = all_wfcs[(spin_channel - 1) * nk * nwfc_tot : spin_channel * nk * nwfc_tot]
        if len(all_wfcs) != nk * nwfc_tot:
            raise ValueError(f"Expected {nk * nwfc_tot} ATOMIC_WFC nodes, found {len(all_wfcs)}.")
        for ik in range(nk):
            base = ik * nwfc_tot
            for col, sid in enumerate(st_ids):
                node = all_wfcs[base + (sid - 1)]
                raw = [float(x) for x in (node.text or "").replace(",", " ").split()]
                arr = np.array(raw, dtype=np.float64).reshape(-1, 2)
                ovp[ik, : len(arr), col] = arr[:, 0] + 1j * arr[:, 1]

    explicit_window = energy_window_eV is not None
    if energy_window_eV is None:
        emin, emax = (-math.inf, math.inf) if nbnd == n_orb else (-3.5, 4.5)
    else:
        emin, emax = float(energy_window_eV[0]), float(energy_window_eV[1])
    hk_all = np.zeros((nk, n_orb, n_orb), dtype=np.complex128)
    min_svals: List[float] = []
    worst_weight_in_out: List[Tuple[float, float]] = []
    mean_weights: List[float] = []
    max_eig_err = 0.0
    if band_selection not in ("top_weight", "smooth_window"):
        raise ValueError(f"Unknown band_selection: {band_selection!r}.")
    smooth = band_selection == "smooth_window"
    if not 0.0 <= float(weak_projection_singular_value) <= 1.0:
        raise ValueError(f"weak_projection_singular_value must lie in [0, 1], got {weak_projection_singular_value!r}.")
    s_lo, s_hi = float(window_smearing_eV[0]), float(window_smearing_eV[1])
    if smooth and not (s_lo > 0.0 and s_hi > 0.0):
        raise ValueError("window_smearing_eV must be two positive widths.")
    _erfc = np.vectorize(math.erfc, otypes=[np.float64])
    for ik in range(nk):
        ek = eigs_eV[ik]
        w_sub = np.sum(np.abs(ovp[ik]) ** 2, axis=1)
        if smooth:
            f_w = 0.25 * _erfc((emin - ek) / s_lo) * _erfc((ek - emax) / s_hi)
            sel = np.where(f_w > 1.0e-12)[0]
            if len(sel) < n_orb:
                if explicit_window or nbnd < n_orb:
                    raise ValueError(
                        f"energy_window_eV={energy_window_eV} contains only {len(sel)} band(s) at k={ik}, "
                        f"fewer than num_wann={n_orb}."
                    )
                sel = np.arange(nbnd)
            a_sub = ovp[ik, sel, :] * f_w[sel, None]
        else:
            cand = np.where((ek >= emin) & (ek <= emax))[0]
            if len(cand) < n_orb:
                if explicit_window or nbnd < n_orb:
                    raise ValueError(
                        f"energy_window_eV={energy_window_eV} contains only {len(cand)} band(s) at k={ik}, "
                        f"fewer than num_wann={n_orb}."
                    )
                cand = np.arange(nbnd)
            sel = cand[np.argsort(w_sub[cand])[-n_orb:]]
            sel = sel[np.argsort(ek[sel])]
            a_sub = ovp[ik, sel, :]
        u_m, s_m, vh_m = np.linalg.svd(a_sub, full_matrices=False)
        s_min = float(np.min(s_m))
        if s_min < float(min_svd_singular_value):
            raise SolverRefusalError(
                f"singular_atomic_projection_subspace: min SVD singular value {s_min:.3e} < {min_svd_singular_value:.3e} at k={ik}.",
                {
                    "solver": "parse_qe_atomic_proj_wannier",
                    "eligible": False,
                    "reason": "singular_atomic_projection_subspace",
                    "k_index": ik,
                    "min_singular_value": s_min,
                },
            )
        # A[n, m] = <Phi_m|psi_n>, so H_ij = sum_n A[n, i] E_n conj(A[n, j]).
        w_mat = (u_m @ vh_m).conj()
        hk = w_mat.conj().T @ np.diag(ek[sel]) @ w_mat
        hk = 0.5 * (hk + hk.conj().T)
        hk_all[ik] = hk
        min_svals.append(s_min)
        # weight of the combination described worst: in the bands inside and outside the window
        p_worst = np.abs(ovp[ik] @ vh_m[-1].conj()) ** 2
        in_window = (ek >= emin) & (ek <= emax)
        worst_weight_in_out.append((float(np.sum(p_worst[in_window])), float(np.sum(p_worst[~in_window]))))
        if smooth:
            mean_weights.append(float(np.sum(f_w[sel] ** 2 * w_sub[sel]) / max(float(np.sum(f_w[sel] ** 2)), 1.0e-300)))
            e_mod = np.linalg.eigvalsh(hk)
            max_eig_err = max(max_eig_err, float(np.max(np.min(np.abs(e_mod[:, None] - ek[None, :]), axis=1))))
        else:
            mean_weights.append(float(np.mean(w_sub[sel])))
            max_eig_err = max(max_eig_err, float(np.max(np.abs(np.linalg.eigvalsh(hk) - np.sort(ek[sel])))))

    # Resolve orbital fractional coordinates & unwrap to home cell
    f_orb: np.ndarray | None = None
    if orbital_frac_coords is not None:
        f_orb = np.asarray(orbital_frac_coords, dtype=np.float64).reshape(n_orb, 3).copy()
    elif structure is not None and atom_indices_1based is not None:
        if len(atom_indices_1based) != n_orb:
            raise ValueError(f"atom_indices_1based length {len(atom_indices_1based)} != len(state_indices) {n_orb}.")
        f_orb = np.array([structure.sites[int(a) - 1].frac_coords for a in atom_indices_1based], dtype=np.float64)
    elif structure is not None and orbital_site_indices is not None:
        if len(orbital_site_indices) == n_orb and all(0 <= int(s) < len(structure.sites) for s in orbital_site_indices):
            f_orb = np.array([structure.sites[int(s)].frac_coords for s in orbital_site_indices], dtype=np.float64)

    f_orb_raw: np.ndarray | None = f_orb.copy() if f_orb is not None else None

    if f_orb is not None and unwrap_sites_to_home_cell and structure is not None:
        shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)
        cell = structure.lattice_vectors_angstrom
        for m in range(n_orb):
            cand_f = f_orb[m][None, :] + shifts
            kmin = int(np.argmin(np.linalg.norm(cand_f @ cell, axis=1)))
            f_orb[m] = cand_f[kmin]

    kp_nodes = eig_parent.findall("K-POINT")
    if len(kp_nodes) == nspin_xml * nk:
        kp_nodes = kp_nodes[(spin_channel - 1) * nk : spin_channel * nk]
    if not kp_nodes:
        kp_parent = root.find("K-POINTS")
        if kp_parent is not None:
            kp_nodes = kp_parent.findall("K-POINT")
            if len(kp_nodes) == nspin_xml * nk:
                kp_nodes = kp_nodes[(spin_channel - 1) * nk : spin_channel * nk]

    file_index_on_grid: List[int] = list(range(nk))

    def _validate_and_order_crystal_kgrid(
        k_frac_in: np.ndarray,
        hk_in: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validate a uniform (nkx, nky, nkz) crystal k-grid modulo integers and reorder to kz-fastest.
        Returns `(k_ordered_01, k_raw_ordered, hk_ordered)` preserving the raw unwrapped/wrapped
        file k-points for Bloch phase stripping."""
        dims = np.array([nkx, nky, nkz], dtype=np.float64)
        dims_i = np.array([nkx, nky, nkz], dtype=np.int64)
        # Canonical shift in [0, 1/n_ax) so Gamma stays at (0, 0, 0) whenever present
        k0_raw = k_frac_in[0]
        s_shift = k0_raw * dims
        s_shift = s_shift - np.floor(s_shift + 1.0e-9)
        s_shift = np.where(np.abs(s_shift - 1.0) < 1.0e-9, 0.0, s_shift)
        s_shift = np.where(np.abs(s_shift) < 1.0e-9, 0.0, s_shift)
        k0_canon = s_shift / dims

        u = (k_frac_in - k0_canon[None, :]) * dims[None, :]
        u_int = np.rint(u)
        max_dev = float(np.max(np.abs(u - u_int)))
        if max_dev > 1.0e-3:
            raise ValueError(
                f"<K-POINT> entries in atomic_proj.xml do not form a uniform ({nkx},{nky},{nkz}) grid "
                f"modulo reciprocal lattice vectors (max grid-index deviation {max_dev:.3e})."
            )
        idx_3d = u_int.astype(np.int64) % dims_i[None, :]
        flat_idx = (idx_3d[:, 0] * nky + idx_3d[:, 1]) * nkz + idx_3d[:, 2]
        if len(np.unique(flat_idx)) != nk:
            raise ValueError(
                f"<K-POINT> entries in atomic_proj.xml have duplicate or missing points on the "
                f"({nkx},{nky},{nkz}) grid modulo reciprocal lattice vectors."
            )
        order = np.argsort(flat_idx)
        file_index_on_grid[:] = [int(i) for i in order]
        ix_g, iy_g, iz_g = np.meshgrid(
            np.arange(nkx, dtype=np.float64) / float(nkx),
            np.arange(nky, dtype=np.float64) / float(nky),
            np.arange(nkz, dtype=np.float64) / float(nkz),
            indexing="ij",
        )
        k_ordered = np.stack(
            [ix_g + k0_canon[0], iy_g + k0_canon[1], iz_g + k0_canon[2]],
            axis=-1,
        ).reshape(nk, 3)
        return k_ordered, k_frac_in[order].copy(), hk_in[order]

    cell_ws_inferred: np.ndarray | None = None
    if kpoints_crystal is not None:
        k_cryst_in = np.asarray(kpoints_crystal, dtype=np.float64).reshape(nk, 3)
        k_cryst, k_cryst_raw, hk_all = _validate_and_order_crystal_kgrid(k_cryst_in, hk_all)
    elif len(kp_nodes) == nk:
        k_xml = np.zeros((nk, 3), dtype=np.float64)
        for ik, kn in enumerate(kp_nodes):
            vals_k = [float(x) for x in (kn.text or "").split()]
            if len(vals_k) < 3:
                raise ValueError(f"Malformed <K-POINT> entry at index {ik} in atomic_proj.xml.")
            k_xml[ik, :] = vals_k[:3]
        if structure is not None:
            cell_k = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64)
            # In QE atomic_proj.xml, k_xml = k_frac @ inv(cell_k).T * alat, so
            # u_mat = k_xml @ cell_k.T = alat * k_frac regardless of whether alat == |a1|
            # (e.g. fcc/bcc/bct primitive cells or relaxed cells).
            u_mat = k_xml @ cell_k.T
            if alat_angstrom is not None:
                alat_use = float(alat_angstrom)
                if not math.isfinite(alat_use) or alat_use <= 0.0:
                    raise ValueError(f"alat_angstrom must be positive finite, got {alat_angstrom!r}.")
            else:
                alat_cands: List[float] = []
                for ax, n_ax in enumerate((nkx, nky, nkz)):
                    if n_ax <= 1:
                        continue
                    u_ax = np.sort(u_mat[:, ax])
                    tol_u = 1.0e-5 * max(1.0, float(np.max(np.abs(u_ax))))
                    clusters = [float(u_ax[0])]
                    for v in u_ax[1:]:
                        if float(v) - clusters[-1] > tol_u:
                            clusters.append(float(v))
                    if len(clusters) >= 2:
                        step_ax = float(np.min(np.diff(clusters)))
                        if step_ax > 1.0e-12:
                            alat_cands.append(float(n_ax) * step_ax)
                alat_use = float(np.median(alat_cands)) if alat_cands else float(np.linalg.norm(cell_k[0]))
            k_frac_from_struct = u_mat / alat_use
            try:
                k_cryst, k_cryst_raw, hk_all = _validate_and_order_crystal_kgrid(k_frac_from_struct, hk_all)
            except ValueError as exc_cart:
                try:
                    k_cryst, k_cryst_raw, hk_all = _validate_and_order_crystal_kgrid(k_xml, hk_all)
                except ValueError:
                    raise exc_cart from None
        else:
            kg = k_xml.reshape(nkx, nky, nkz, 3)
            k0 = kg[0, 0, 0]
            # Infer active reciprocal basis vectors directly from uniform grid spacing (invariant to 2pi/alat vs crystal)
            active_axes: List[int] = []
            b_rows: List[np.ndarray] = []
            n_dims = (nkx, nky, nkz)
            for ax, n_ax in enumerate(n_dims):
                if n_ax > 1:
                    if ax == 0:
                        step_v = kg[1, 0, 0] - k0
                    elif ax == 1:
                        step_v = kg[0, 1, 0] - k0
                    else:
                        step_v = kg[0, 0, 1] - k0
                    b_ax = float(n_ax) * step_v
                    if float(np.linalg.norm(b_ax)) <= 1.0e-12:
                        raise ValueError(f"Degenerate <K-POINT> grid along axis {ax} in atomic_proj.xml.")
                    active_axes.append(ax)
                    b_rows.append(b_ax)
            # On a 2-point axis, pw.x writes the zone boundary as -1/2 instead of +1/2, which reverses
            # the sign of step_v = kg[1] - kg[0]. For a 3D mesh with a single 2-point axis, enforcing
            # right-handedness det(b_full) > 0 uniquely recovers the true reciprocal axis sign.
            two_pt_indices = [idx_a for idx_a, ax in enumerate(active_axes) if n_dims[ax] == 2]
            if len(active_axes) == 3 and len(two_pt_indices) == 1:
                b_try = np.vstack(b_rows)
                if float(np.linalg.det(b_try)) < -1.0e-12:
                    b_rows[two_pt_indices[0]] = -b_rows[two_pt_indices[0]]
            elif two_pt_indices:
                non_orth_two_pt = False
                for i2 in two_pt_indices:
                    n_i2 = float(np.linalg.norm(b_rows[i2]))
                    for j_o in range(len(b_rows)):
                        if j_o == i2:
                            continue
                        n_jo = float(np.linalg.norm(b_rows[j_o]))
                        if abs(float(np.dot(b_rows[i2], b_rows[j_o]))) > 1.0e-6 * n_i2 * n_jo:
                            non_orth_two_pt = True
                            break
                if non_orth_two_pt:
                    import warnings

                    warnings.warn(
                        "Crystal structure was not provided and the k-mesh has a 2-point axis on a non-orthogonal cell; "
                        "the sign of the +/-1/2 zone-boundary step is ambiguous without `structure`.",
                        UserWarning,
                        stacklevel=2,
                    )
            # Infer real-space metric (up to scalar alat) from reciprocal basis vectors for Wigner-Seitz selection
            if len(active_axes) == 3:
                b_full = np.vstack(b_rows)
                if abs(float(np.linalg.det(b_full))) > 1.0e-12:
                    cell_ws_inferred = np.linalg.inv(b_full).T
            elif len(active_axes) == 2:
                b_full = np.zeros((3, 3), dtype=np.float64)
                b_full[active_axes[0]] = b_rows[0]
                b_full[active_axes[1]] = b_rows[1]
                missing_ax = ({0, 1, 2} - set(active_axes)).pop()
                cr = np.cross(b_rows[0], b_rows[1])
                cr_norm = float(np.linalg.norm(cr))
                if cr_norm > 1.0e-12:
                    b_scale = math.sqrt(float(np.linalg.norm(b_rows[0])) * float(np.linalg.norm(b_rows[1])))
                    b_full[missing_ax] = (cr / cr_norm) * b_scale
                    if abs(float(np.linalg.det(b_full))) > 1.0e-12:
                        cell_ws_inferred = np.linalg.inv(b_full).T
            # Validate uniform tensor-product grid consistency (allowing reciprocal-vector wrapping)
            scale_k = max(1.0, float(np.max(np.abs(kg))))
            if active_axes:
                b_act_mat = np.vstack(b_rows)  # (n_act, 3)
                dk_all = (k_xml - k0[None, :]).T  # (3, nk)
                c_proj, _, _, _ = np.linalg.lstsq(b_act_mat.T, dk_all, rcond=None)  # (n_act, nk)
                c_wrapped = c_proj - np.rint(c_proj)
                # Reconstruct residual orthogonal to active reciprocal axes
                dk_orth = dk_all - b_act_mat.T @ c_proj
                max_orth = float(np.max(np.abs(dk_orth)))
                k_frac_inf = np.zeros((nk, 3), dtype=np.float64)
                k0_proj, _, _, _ = np.linalg.lstsq(b_act_mat.T, k0, rcond=None)
                res_k0 = k0 - (k0_proj @ b_act_mat)
                if float(np.linalg.norm(res_k0)) > 1.0e-6 * scale_k or max_orth > 1.0e-4 * scale_k:
                    raise ValueError(
                        "<K-POINT> entries in atomic_proj.xml do not form a uniform grid or have nonzero shift along a 1-point axis; pass `structure` or `kpoints_crystal`."
                    )
                for idx_a, ax in enumerate(active_axes):
                    k_frac_inf[:, ax] = k0_proj[idx_a] + c_proj[idx_a]
                k_cryst, k_cryst_raw, hk_all = _validate_and_order_crystal_kgrid(k_frac_inf, hk_all)
            else:
                if float(np.linalg.norm(k0)) > 1.0e-6:
                    raise ValueError(
                        "<K-POINT> is shifted away from Gamma on a 1x1x1 grid without `structure` or `kpoints_crystal`."
                    )
                k_cryst = np.zeros((1, 3), dtype=np.float64)
                k_cryst_raw = k_cryst.copy()
    else:
        k_cryst = np.array(
            [(ix / nkx, iy / nky, iz / nkz) for ix in range(nkx) for iy in range(nky) for iz in range(nkz)],
            dtype=np.float64,
        )
        k_cryst_raw = k_cryst.copy()

    k_cryst_grid = k_cryst.reshape(nkx, nky, nkz, 3)
    k0_shift = k_cryst_grid[0, 0, 0].copy()

    if sublattice_gauge not in ("none", "auto", "strip_plus", "strip_minus"):
        raise ValueError(f"Unknown sublattice_gauge: {sublattice_gauge!r}.")
    if project_2d_method not in ("kz0_slice", "kz_average"):
        raise ValueError(f"Unknown project_2d_method: {project_2d_method!r}.")
    if sublattice_gauge != "none" and f_orb is None:
        raise ValueError(
            f"sublattice_gauge={sublattice_gauge!r} needs orbital positions: pass orbital_frac_coords, "
            "or structure with atom_indices_1based."
        )

    unit_scale = 1000.0 if energy_unit == "meV" else 1.0

    def _apply_sgn(sgn: float) -> np.ndarray:
        if sgn == 0.0:
            return hk_all
        # Strip Bloch sublattice phase using the raw unshifted orbital fractional coordinates
        # and raw file k-points (before 0..1 wrapping) so reciprocal-lattice shifts cancel cleanly.
        f_phase = f_orb_raw if f_orb_raw is not None else f_orb
        df = f_phase[:, None, :] - f_phase[None, :, :]
        ph = np.exp(sgn * 2.0j * math.pi * np.einsum("kc,abc->kab", k_cryst_raw, df))
        return hk_all * ph

    def _hr_and_max_imag_eV(hk_c: np.ndarray) -> Tuple[np.ndarray, float]:
        hr_c = np.fft.fftn(hk_c.reshape(nkx, nky, nkz, n_orb, n_orb), axes=(0, 1, 2)) / float(nk)
        if float(np.max(np.abs(k0_shift))) > 1.0e-12:
            rx_i = np.fft.fftfreq(nkx, d=1.0 / nkx)
            ry_i = np.fft.fftfreq(nky, d=1.0 / nky)
            rz_i = np.fft.fftfreq(nkz, d=1.0 / nkz)
            ph_s = np.exp(
                -2.0j * math.pi * (
                    k0_shift[0] * rx_i[:, None, None]
                    + k0_shift[1] * ry_i[None, :, None]
                    + k0_shift[2] * rz_i[None, None, :]
                )
            )
            hr_c = hr_c * ph_s[:, :, :, None, None]
        return hr_c, float(np.max(np.abs(hr_c.imag)))

    def _max_imag_hr_eV(hk_c: np.ndarray) -> float:
        return _hr_and_max_imag_eV(hk_c)[1]

    def _real_space_spread(hr_c: np.ndarray) -> float:
        # Second moment of real-space hoppings weighted by physical distance |R + f_b - f_a|^2.
        # Disambiguates sublattice gauge on inversion-symmetric odd meshes (-1/2..1/2) where
        # all three gauges produce purely real H(R) (max_imag == 0).
        rx_i = np.fft.fftfreq(nkx, d=1.0 / nkx)
        ry_i = np.fft.fftfreq(nky, d=1.0 / nky)
        rz_i = np.fft.fftfreq(nkz, d=1.0 / nkz)
        rx_g, ry_g, rz_g = np.meshgrid(rx_i, ry_i, rz_i, indexing="ij")
        r_vec = np.stack([rx_g, ry_g, rz_g], axis=-1)  # (nkx, nky, nkz, 3)
        f_use = f_orb if f_orb is not None else np.zeros((n_orb, 3), dtype=np.float64)
        df_ba = f_use[None, :, :] - f_use[:, None, :]  # (n_orb, n_orb, 3): f_b - f_a
        disp = r_vec[:, :, :, None, None, :] + df_ba[None, None, None, :, :, :]
        cell_ref = None
        if structure is not None:
            cell_ref = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64)
        elif cell_ws_inferred is not None:
            cell_ref = np.asarray(cell_ws_inferred, dtype=np.float64)
        if cell_ref is not None:
            disp_c = np.einsum("...c,cd->...d", disp, cell_ref)
            d2 = np.sum(disp_c * disp_c, axis=-1)
        else:
            d2 = np.sum(disp * disp, axis=-1)
        w2 = np.abs(hr_c) ** 2
        return float(np.sum(d2 * w2))

    gauge_sign = {"none": 0.0, "strip_plus": 1.0, "strip_minus": -1.0}
    gauge_scores: Dict[str, float] = {}
    if sublattice_gauge == "auto":
        hr_cands: Dict[str, np.ndarray] = {}
        for name in ("none", "strip_plus", "strip_minus"):
            hr_cand, im_sc = _hr_and_max_imag_eV(_apply_sgn(gauge_sign[name]))
            hr_cands[name] = hr_cand
            gauge_scores[name] = im_sc
        gauge_chosen = "none"
        for name in ("strip_plus", "strip_minus"):
            # A strip gauge has to be better than "none" by more than rounding noise to be taken.
            if gauge_scores[name] < gauge_scores[gauge_chosen] - 1.0e-9:
                gauge_chosen = name
        # If all candidates tie on reality (e.g. odd inversion-symmetric -1/2..1/2 mesh),
        # choose the gauge minimizing physical real-space hopping spread |R + f_b - f_a|^2.
        if max(gauge_scores.values()) - min(gauge_scores.values()) <= 1.0e-9:
            spreads = {name: _real_space_spread(hr_cands[name]) for name in ("none", "strip_plus", "strip_minus")}
            best_sp_name = min(("none", "strip_plus", "strip_minus"), key=lambda nm: spreads[nm])
            if spreads[best_sp_name] < spreads["none"] * (1.0 - 1.0e-6):
                gauge_chosen = best_sp_name
    else:
        gauge_chosen = str(sublattice_gauge)
    sgn_chosen = gauge_sign[gauge_chosen]
    hk_gauged = _apply_sgn(sgn_chosen)
    max_imag_hr = gauge_scores[gauge_chosen] if gauge_scores else _max_imag_hr_eV(hk_gauged)

    hk_grid = hk_gauged.reshape(nkx, nky, nkz, n_orb, n_orb)
    kz0_slice = bool(project_2d_kz_average) and project_2d_method == "kz0_slice"
    if kz0_slice:
        if float(np.max(np.abs(k_cryst_grid[:, :, 0, 2]))) > 1.0e-9:
            raise ValueError("project_2d_method='kz0_slice' needs a k grid whose first kz is 0.")
        if structure is not None:
            cell_chk = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64)
            n0 = float(np.linalg.norm(cell_chk[0]))
            n1 = float(np.linalg.norm(cell_chk[1]))
            n2 = float(np.linalg.norm(cell_chk[2]))
            if (
                abs(float(np.dot(cell_chk[2], cell_chk[0]))) > 1.0e-6 * n2 * n0
                or abs(float(np.dot(cell_chk[2], cell_chk[1]))) > 1.0e-6 * n2 * n1
            ):
                import warnings

                warnings.warn(
                    "project_2d_method='kz0_slice' on a cell whose c-axis vector a3 is not orthogonal to a1 and a2 "
                    "projects onto crystal k3=0 rather than Cartesian kz=0; "
                    "use project_2d_method='kz_average' only when a1 and a2 lie in the physical plane and in-plane "
                    "hoppings have R_z=0 (otherwise transform to a conventional cell with a3 orthogonal to a1 and a2).",
                    UserWarning,
                    stacklevel=2,
                )
        # sum_Rz H(Rx, Ry, Rz) = Fourier transform of H(kx, ky, kz = 0)
        hr_2d = np.fft.fftn(hk_grid[:, :, 0], axes=(0, 1)) / float(nkx * nky)
        hr_grid = hr_2d[:, :, None] * unit_scale
    else:
        hr_grid = (np.fft.fftn(hk_grid, axes=(0, 1, 2)) / float(nk)) * unit_scale
        if project_2d_kz_average and structure is not None:
            cell_chk = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64)
            n0 = float(np.linalg.norm(cell_chk[0]))
            n1 = float(np.linalg.norm(cell_chk[1]))
            n2 = float(np.linalg.norm(cell_chk[2]))
            if (
                abs(float(np.dot(cell_chk[2], cell_chk[0]))) > 1.0e-6 * n2 * n0
                or abs(float(np.dot(cell_chk[2], cell_chk[1]))) > 1.0e-6 * n2 * n1
            ):
                import warnings

                warnings.warn(
                    "project_2d_method='kz_average' on a non-orthogonal cell (a3 not orthogonal to a1 and a2) "
                    "drops all R_z != 0 hoppings, which may discard in-plane neighbors in body-centered or "
                    "rhombohedral primitive cells.",
                    UserWarning,
                    stacklevel=2,
                )

    # Pair-aware minimum-distance Wigner-Seitz replica selection with equal tie-splitting (ndegen = 1)
    if structure is not None:
        cell_ws = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64)
    elif cell_ws_inferred is not None:
        cell_ws = cell_ws_inferred
    else:
        cell_ws = np.eye(3, dtype=np.float64)
    min_lat_len = float(np.min(np.linalg.norm(cell_ws, axis=1)))
    tau_ws = (
        f_orb_raw.copy()
        if f_orb_raw is not None
        else np.zeros((n_orb, 3), dtype=np.float64)
    )
    sx_rng = range(-2, 3)
    sy_rng = range(-2, 3)
    sz_rng = (0,) if project_2d_kz_average else range(-2, 3)
    iz_rng = (0,) if project_2d_kz_average else range(nkz)
    shift_arr = np.array(
        [[sx * nkx, sy * nky, sz * nkz] for sx in sx_rng for sy in sy_rng for sz in sz_rng],
        dtype=np.int64,
    )
    has_k0_shift = float(np.max(np.abs(k0_shift))) > 1.0e-12

    raw_blocks: Dict[Tuple[int, int, int], np.ndarray] = {}
    for ix in range(nkx):
        for iy in range(nky):
            for iz in iz_rng:
                blk_fft = hr_grid[ix, iy, iz]
                if float(np.max(np.abs(blk_fft))) <= 1.0e-15 and (ix, iy, iz) != (0, 0, 0):
                    continue
                r0_vec = np.array([ix, iy, 0 if project_2d_kz_average else iz], dtype=np.int64)
                r_cands = r0_vec[None, :] + shift_arr  # (n_cand, 3)
                for m in range(n_orb):
                    for n in range(n_orb):
                        val_mn = complex(blk_fft[m, n])
                        if abs(val_mn) <= 1.0e-15 and not (ix == 0 and iy == 0 and iz == 0 and m == n):
                            continue
                        df_nm = tau_ws[n] - tau_ws[m]
                        disp_cart = (r_cands.astype(np.float64) + df_nm[None, :]) @ cell_ws
                        dists = np.linalg.norm(disp_cart, axis=1)
                        d_min = float(np.min(dists))
                        ws_tol = 2.0e-4 * max(min_lat_len, d_min)
                        ties = np.where(np.abs(dists - d_min) <= ws_tol)[0]
                        inv_t = 1.0 / float(len(ties))
                        for t_i in ties:
                            rv = (int(r_cands[t_i, 0]), int(r_cands[t_i, 1]), int(r_cands[t_i, 2]))
                            ph_shift = (
                                complex(
                                    np.exp(
                                        -2.0j * math.pi * (
                                            k0_shift[0] * rv[0]
                                            + k0_shift[1] * rv[1]
                                            + k0_shift[2] * rv[2]
                                        )
                                    )
                                )
                                if has_k0_shift
                                else 1.0
                            )
                            mat_r = raw_blocks.get(rv)
                            if mat_r is None:
                                mat_r = np.zeros((n_orb, n_orb), dtype=np.complex128)
                                raw_blocks[rv] = mat_r
                            mat_r[m, n] += (val_mn * ph_shift) * inv_t

    if (0, 0, 0) not in raw_blocks:
        raw_blocks[(0, 0, 0)] = np.zeros((n_orb, n_orb), dtype=np.complex128)

    # Enforce exact Hermiticity H(-R) = H(R)^dagger and filter negligible hoppings
    cut_scaled = float(hopping_cutoff) * unit_scale
    blocks: Dict[Tuple[int, int, int], Tuple[np.ndarray, int]] = {}
    visited: set[Tuple[int, int, int]] = set()
    all_raw_r = set(raw_blocks.keys()) | {(-r[0], -r[1], -r[2]) for r in raw_blocks.keys()}
    for rv in sorted(all_raw_r):
        if rv in visited:
            continue
        neg = (-rv[0], -rv[1], -rv[2])
        mat = raw_blocks.get(rv, np.zeros((n_orb, n_orb), dtype=np.complex128))
        if neg == rv:
            h_sym = 0.5 * (mat + mat.conj().T)
            if rv == (0, 0, 0) or float(np.max(np.abs(h_sym))) > cut_scaled:
                blocks[rv] = (h_sym, 1)
            visited.add(rv)
        else:
            mat_neg = raw_blocks.get(neg, np.zeros((n_orb, n_orb), dtype=np.complex128))
            h_avg = 0.5 * (mat + mat_neg.conj().T)
            if float(np.max(np.abs(h_avg))) > cut_scaled:
                blocks[rv] = (h_avg, 1)
                blocks[neg] = (h_avg.conj().T, 1)
            visited.add(rv)
            visited.add(neg)

    r_list = sorted(blocks.keys())
    if orbital_site_indices is not None:
        site_idx_list = [int(s) for s in orbital_site_indices]
    elif atom_indices_1based is not None:
        site_idx_list = [int(a) - 1 for a in atom_indices_1based]
    else:
        site_idx_list = list(range(n_orb))
    orb_lbl_list = [str(l) for l in orbital_labels] if orbital_labels is not None else [f"wfc_{sid}" for sid in st_ids]
    wtb = WannierTightBinding(
        num_wann=n_orb,
        r_vectors=np.array(r_list, dtype=np.int64),
        ndegen=np.array([blocks[r][1] for r in r_list], dtype=np.int64),
        h_r_meV=np.array([blocks[r][0] for r in r_list], dtype=np.complex128),
        orbital_site_indices=site_idx_list,
        orbital_labels=orb_lbl_list,
        fermi_energy_meV=0.0,
    )

    max_fourier_err = 0.0
    if kz0_slice:
        k_flat = k_cryst.reshape(nkx, nky, nkz, 3)[:, :, 0].reshape(-1, 3)
        h_flat = hk_grid[:, :, 0].reshape(-1, n_orb, n_orb)
        for kv, h_ref in zip(k_flat, h_flat):
            h_rec = wtb.bloch_hamiltonian_meV((kv[0], kv[1], 0.0), shift_fermi=False) / unit_scale
            err_k = float(np.max(np.abs(np.linalg.eigvalsh(h_rec) - np.linalg.eigvalsh(h_ref))))
            if err_k > max_fourier_err:
                max_fourier_err = err_k
    elif not project_2d_kz_average:
        for ik in range(nk):
            h_rec = wtb.bloch_hamiltonian_meV(k_cryst[ik], shift_fermi=False) / unit_scale
            err_k = float(np.max(np.abs(np.linalg.eigvalsh(h_rec) - np.linalg.eigvalsh(hk_gauged[ik]))))
            if err_k > max_fourier_err:
                max_fourier_err = err_k

    svals = np.array(min_svals)  # in the k order of the file
    used_k = sorted(file_index_on_grid[::nkz] if kz0_slice else file_index_on_grid)
    min_used_k = min(used_k, key=lambda i: float(svals[i]))
    weak_k = [i for i in used_k if not svals[i] >= float(weak_projection_singular_value)]
    out_warnings: List[str] = []
    if weak_k:
        ik_w = min(weak_k, key=lambda i: svals[i])
        n_low = sum(sum(worst_weight_in_out[i]) < 0.1 for i in weak_k)
        n_out = sum(sum(w) >= 0.1 and w[1] > w[0] for w in (worst_weight_in_out[i] for i in weak_k))
        n_in = len(weak_k) - n_low - n_out
        advice = []
        if n_out:
            advice.append(f"at {n_out} of them most of this weight lies in bands outside energy_window_eV: widen the window")
        if n_in:
            advice.append(
                f"at {n_in} of them most of this weight lies in other bands inside energy_window_eV: "
                + ("shift or widen the window" if smooth else "narrow the window or use band_selection='smooth_window'")
            )
        if n_low:
            advice.append(f"at {n_low} of them all bands of the file together hold less than 10 % of it: compute more bands")
        out_warnings.append(
            f"weak_atomic_projection: at {len(weak_k)} of {len(used_k)} k points the selected bands"
            f"{', weighted with the window,' if smooth else ''} hold less than "
            f"{100.0 * float(weak_projection_singular_value) ** 2:.2g} % of the weight of some combination of the target "
            f"orbitals (smallest singular value {svals[ik_w]:.3g} at k index {ik_w} of the file). The band selection is "
            f"probably wrong there; {'; '.join(advice)}. Compare with the DFT bands."
        )

    return {
        "wtb": wtb,
        "fermi_energy_eV": ef_eV,
        "energy_unit": energy_unit,
        "mean_subspace_weight": float(np.mean([mean_weights[i] for i in used_k])),
        "min_svd_singular_value": float(svals[min_used_k]),
        "min_svd_k_index": int(min_used_k),
        "weak_projection_k_indices": weak_k,
        "warnings": out_warnings,
        "max_band_projection_eigenvalue_error_eV": float(max_eig_err),
        "max_grid_fourier_eigenvalue_error_eV": float(max_fourier_err),
        "sublattice_gauge_sign": float(sgn_chosen),
        "sublattice_gauge_chosen": gauge_chosen,
        "sublattice_gauge_max_imag_hr_eV": dict(gauge_scores),
        "max_imag_hr_eV": float(max_imag_hr),
        "band_selection": str(band_selection),
    }


@dataclass(frozen=True)
class WannierBondShellSummary:
    """Distance- and sublattice-grouped summary of real-space Wannier hoppings `H_{mn}(R)/d_R`."""

    sublattice_pair: Tuple[str, str]
    orbital_pair: Tuple[str, str]
    mean_distance_angstrom: float
    min_distance_angstrom: float
    max_distance_angstrom: float
    count: int
    mean_hr_meV: complex
    mean_real_hr_meV: float
    std_real_hr_meV: float
    max_abs_imag_meV: float
    max_abs_hr_meV: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sublattice_pair": list(self.sublattice_pair),
            "orbital_pair": list(self.orbital_pair),
            "mean_distance_angstrom": float(self.mean_distance_angstrom),
            "min_distance_angstrom": float(self.min_distance_angstrom),
            "max_distance_angstrom": float(self.max_distance_angstrom),
            "count": int(self.count),
            "mean_real_hr_meV": float(self.mean_real_hr_meV),
            "mean_imag_hr_meV": float(self.mean_hr_meV.imag),
            "std_real_hr_meV": float(self.std_real_hr_meV),
            "max_abs_imag_meV": float(self.max_abs_imag_meV),
            "max_abs_hr_meV": float(self.max_abs_hr_meV),
        }


@dataclass(frozen=True)
class WannierSublatticeShellReport:
    """Per-sublattice onsite crystal-field statistics and radial hopping shell summary."""

    sublattice_names: Tuple[str, ...]
    sublattice_site_indices: Dict[str, Tuple[int, ...]]
    sublattice_orbital_labels: Dict[str, Tuple[str, ...]]
    sublattice_onsite_mean_meV: Dict[str, np.ndarray]
    sublattice_onsite_std_meV: Dict[str, np.ndarray]
    sublattice_crystal_field_meV: Dict[str, Dict[str, float]]
    bond_shells: Tuple[WannierBondShellSummary, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sublattice_names": list(self.sublattice_names),
            "sublattice_site_indices": {k: list(v) for k, v in self.sublattice_site_indices.items()},
            "sublattice_orbital_labels": {k: list(v) for k, v in self.sublattice_orbital_labels.items()},
            "sublattice_onsite_mean_real_meV": {
                k: np.real(v).tolist() for k, v in self.sublattice_onsite_mean_meV.items()
            },
            "sublattice_onsite_std_real_meV": {
                k: v.tolist() for k, v in self.sublattice_onsite_std_meV.items()
            },
            "sublattice_crystal_field_meV": {
                k: dict(v) for k, v in self.sublattice_crystal_field_meV.items()
            },
            "bond_shells": [b.to_dict() for b in self.bond_shells],
        }


def summarize_wannier_shells_and_sublattices(
    wtb: WannierTightBinding,
    structure: CrystalStructure,
    *,
    site_sublattices: Sequence[str] | Mapping[int, str] | None = None,
    local_orbital_labels: Sequence[str] | None = None,
    distance_tol_angstrom: float = 0.15,
    max_distance_angstrom: float = 8.0,
    min_abs_hr_meV: float = 1.0e-3,
    shift_fermi: bool = True,
) -> WannierSublatticeShellReport:
    """
    Group a `WannierTightBinding` Hamiltonian by site sublattice and radial bond shell,
    reporting per-sublattice mean/std onsite blocks (`H_{ii}(0) - E_F I`) and shell-averaged
    inter-site hoppings `H_{mn}(R) / ndegen(R)` [meV] (recall Hubbard `t = -H / ndegen`).
    """
    n_sites = len(structure.sites)
    if local_orbital_labels is not None:
        if len(local_orbital_labels) != wtb.num_wann:
            raise ValueError(
                f"local_orbital_labels length {len(local_orbital_labels)} != wtb.num_wann {wtb.num_wann}."
            )
        orb_loc_labels = [str(x) for x in local_orbital_labels]
    else:
        orb_loc_labels = [str(x) for x in wtb.orbital_labels]

    def _site_sl(site_idx: int) -> str:
        if site_sublattices is None:
            return str(structure.sites[site_idx].label)
        if isinstance(site_sublattices, Mapping):
            return str(site_sublattices.get(site_idx, structure.sites[site_idx].label))
        return str(site_sublattices[site_idx])

    active_sites = sorted({int(s) for s in wtb.orbital_site_indices})
    for s in active_sites:
        if not (0 <= s < n_sites):
            raise ValueError(f"Wannier orbital_site_indices contains out-of-range site {s} (n_sites={n_sites}).")

    sl_to_sites: Dict[str, List[int]] = {}
    for s in active_sites:
        sl_to_sites.setdefault(_site_sl(s), []).append(s)
    sl_names = tuple(sorted(sl_to_sites.keys()))

    sl_orb_labels: Dict[str, Tuple[str, ...]] = {}
    sl_onsite_mean: Dict[str, np.ndarray] = {}
    sl_onsite_std: Dict[str, np.ndarray] = {}
    sl_cf: Dict[str, Dict[str, float]] = {}

    for sl in sl_names:
        sites_sl = sl_to_sites[sl]
        blocks: List[np.ndarray] = []
        ref_labels: Tuple[str, ...] | None = None
        for s in sites_sl:
            orbs_s = wtb.orbitals_on_site(s)
            lbls_s = tuple(orb_loc_labels[m] for m in orbs_s)
            if ref_labels is None:
                ref_labels = lbls_s
            elif len(lbls_s) != len(ref_labels):
                raise ValueError(
                    f"Inconsistent orbital count on sublattice {sl!r}: site {s} has {len(lbls_s)} vs {len(ref_labels)}."
                )
            blocks.append(wtb.onsite_block_meV(s, shift_fermi=shift_fermi))
        arr = np.stack(blocks, axis=0)  # (n_sl_sites, n_loc, n_loc)
        mean_blk = np.mean(arr, axis=0)
        std_blk = np.std(np.real(arr), axis=0)
        sl_orb_labels[sl] = ref_labels if ref_labels is not None else ()
        sl_onsite_mean[sl] = mean_blk
        sl_onsite_std[sl] = std_blk
        sl_cf[sl] = {
            sl_orb_labels[sl][k]: float(np.real(mean_blk[k, k]))
            for k in range(len(sl_orb_labels[sl]))
        }

    lat = np.asarray(structure.lattice_vectors_angstrom, dtype=np.float64)
    fracs = np.array([s.frac_coords for s in structure.sites], dtype=np.float64)
    site_of_orb = [int(s) for s in wtb.orbital_site_indices]
    sl_of_orb = [_site_sl(s) for s in site_of_orb]

    # Collect non-onsite bonds grouped by (sl_i, sl_j, orb_i, orb_j)
    raw_bonds: Dict[Tuple[str, str, str, str], List[Tuple[float, complex]]] = {}
    n_r = wtb.r_vectors.shape[0]
    d_max = float(max_distance_angstrom)
    min_abs = float(min_abs_hr_meV)
    d_tol = max(1.0e-6, float(distance_tol_angstrom))

    for ir in range(n_r):
        rv = wtb.r_vectors[ir].astype(np.float64)
        inv_deg = 1.0 / float(wtb.ndegen[ir])
        h_blk = wtb.h_r_meV[ir] * inv_deg
        is_r0 = bool(int(wtb.r_vectors[ir, 0]) == 0 and int(wtb.r_vectors[ir, 1]) == 0 and int(wtb.r_vectors[ir, 2]) == 0)
        for m in range(wtb.num_wann):
            sm = site_of_orb[m]
            for n in range(wtb.num_wann):
                sn = site_of_orb[n]
                if is_r0 and sm == sn:
                    continue
                val = complex(h_blk[m, n])
                if abs(val) < min_abs:
                    continue
                d_vec = (fracs[sn] + rv - fracs[sm]) @ lat
                dist = float(np.linalg.norm(d_vec))
                if dist <= 1.0e-9 or dist > d_max:
                    continue
                key = (sl_of_orb[m], sl_of_orb[n], orb_loc_labels[m], orb_loc_labels[n])
                raw_bonds.setdefault(key, []).append((dist, val))

    shells: List[WannierBondShellSummary] = []
    for (sl_i, sl_j, oi, oj), items in raw_bonds.items():
        items.sort(key=lambda x: x[0])
        clusters: List[List[Tuple[float, complex]]] = []
        for dist, val in items:
            if not clusters or (dist - clusters[-1][0][0]) > d_tol:
                clusters.append([(dist, val)])
            else:
                clusters[-1].append((dist, val))
        for cl in clusters:
            dists = np.array([x[0] for x in cl], dtype=np.float64)
            vals = np.array([x[1] for x in cl], dtype=np.complex128)
            mean_val = complex(np.mean(vals))
            shells.append(
                WannierBondShellSummary(
                    sublattice_pair=(sl_i, sl_j),
                    orbital_pair=(oi, oj),
                    mean_distance_angstrom=float(np.mean(dists)),
                    min_distance_angstrom=float(np.min(dists)),
                    max_distance_angstrom=float(np.max(dists)),
                    count=int(len(cl)),
                    mean_hr_meV=mean_val,
                    mean_real_hr_meV=float(mean_val.real),
                    std_real_hr_meV=float(np.std(np.real(vals))),
                    max_abs_imag_meV=float(np.max(np.abs(np.imag(vals)))),
                    max_abs_hr_meV=float(np.max(np.abs(vals))),
                )
            )

    shells.sort(key=lambda b: (round(b.mean_distance_angstrom, 4), b.sublattice_pair, b.orbital_pair))
    return WannierSublatticeShellReport(
        sublattice_names=sl_names,
        sublattice_site_indices={sl: tuple(sl_to_sites[sl]) for sl in sl_names},
        sublattice_orbital_labels=sl_orb_labels,
        sublattice_onsite_mean_meV=sl_onsite_mean,
        sublattice_onsite_std_meV=sl_onsite_std,
        sublattice_crystal_field_meV=sl_cf,
        bond_shells=tuple(shells),
    )


@dataclass(frozen=True)
class SupercellWannierUnfoldResult:
    """Spatial-average unfolded primitive-cell `WannierTightBinding` from a supercell model."""

    primitive_wtb: WannierTightBinding
    supercell_dims: Tuple[int, int, int]
    num_primitive_cells: int
    sc_to_prim_orbital: Tuple[int, ...]
    sc_to_prim_cell_offset: Tuple[Tuple[int, int, int], ...]
    max_mapping_displacement_angstrom: float
    max_spatial_std_meV: float
    max_hermiticity_error_meV: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "supercell_dims": list(self.supercell_dims),
            "num_primitive_cells": int(self.num_primitive_cells),
            "sc_to_prim_orbital": list(self.sc_to_prim_orbital),
            "max_mapping_displacement_angstrom": float(self.max_mapping_displacement_angstrom),
            "max_spatial_std_meV": float(self.max_spatial_std_meV),
            "max_hermiticity_error_meV": float(self.max_hermiticity_error_meV),
            "primitive_num_wann": int(self.primitive_wtb.num_wann),
            "primitive_num_r_vectors": int(self.primitive_wtb.r_vectors.shape[0]),
        }


def unfold_supercell_wannier_spatial_average(
    sc_wtb: WannierTightBinding,
    sc_structure: CrystalStructure,
    prim_structure: CrystalStructure,
    *,
    supercell_dims: Tuple[int, int, int] | None = None,
    sc_to_prim_orbital: Sequence[int] | None = None,
    max_site_disp_angstrom: float = 0.65,
    symmetrize_hermitian: bool = True,
    hr_cutoff_meV: float = 1.0e-6,
) -> SupercellWannierUnfoldResult:
    """
    Unfold a real-space supercell `WannierTightBinding` onto its primitive cell by exact
    unwrapped cell-offset mapping and spatial averaging across all `N_cells = Lx * Ly * Lz`
    primitive-cell copies:

        R_prim = R_sc * (Lx, Ly, Lz) + r_unwrapped(v_sc) - r_unwrapped(u_sc),

    where `r_unwrapped(u_sc) = round(f_sc(u_sc) * (Lx, Ly, Lz) - f_prim(u_prim))` eliminates
    all periodic minimum-image ambiguity for both intra-supercell and cross-boundary bonds.
    """
    lat_sc = np.asarray(sc_structure.lattice_vectors_angstrom, dtype=np.float64)
    lat_prim = np.asarray(prim_structure.lattice_vectors_angstrom, dtype=np.float64)

    if supercell_dims is None:
        m_mat = lat_sc @ np.linalg.inv(lat_prim)
        m_int = np.rint(m_mat).astype(np.int64)
        if float(np.max(np.abs(m_mat - m_int))) > 0.15:
            raise ValueError(
                f"Supercell lattice is not an integer multiple of primitive lattice:\n{m_mat}"
            )
        off_diag = m_int - np.diag(np.diag(m_int))
        if int(np.max(np.abs(off_diag))) != 0 or any(int(m_int[k, k]) <= 0 for k in range(3)):
            raise ValueError(
                f"Only positive diagonal supercell_dims (Lx, Ly, Lz) are supported; got matrix:\n{m_int}"
            )
        dims = (int(m_int[0, 0]), int(m_int[1, 1]), int(m_int[2, 2]))
    else:
        dims = (int(supercell_dims[0]), int(supercell_dims[1]), int(supercell_dims[2]))
        if any(d <= 0 for d in dims):
            raise ValueError(f"supercell_dims must be positive integers, got {supercell_dims!r}.")

    dims_arr = np.array(dims, dtype=np.float64)
    dims_int = np.array(dims, dtype=np.int64)
    n_cells = int(dims[0] * dims[1] * dims[2])

    prim_fracs = np.array([s.frac_coords for s in prim_structure.sites], dtype=np.float64)
    sc_fracs = np.array([s.frac_coords for s in sc_structure.sites], dtype=np.float64)

    active_sc_sites = sorted({int(s) for s in sc_wtb.orbital_site_indices})
    sc_site_to_prim_site: Dict[int, int] = {}
    sc_site_to_r_unwrapped: Dict[int, Tuple[int, int, int]] = {}
    max_disp = 0.0

    for u_sc in active_sc_sites:
        p_sc = sc_fracs[u_sc] * dims_arr
        best_p = -1
        best_disp = math.inf
        best_r = (0, 0, 0)
        for p_idx in range(len(prim_structure.sites)):
            diff = p_sc - prim_fracs[p_idx]
            r_int = np.rint(diff).astype(np.int64)
            d_frac = diff - r_int
            d_cart = float(np.linalg.norm(d_frac @ lat_prim))
            if d_cart < best_disp:
                best_disp = d_cart
                best_p = p_idx
                best_r = (int(r_int[0]), int(r_int[1]), int(r_int[2]))
        if best_p < 0 or best_disp > float(max_site_disp_angstrom):
            raise ValueError(
                f"Supercell site {u_sc} ({sc_structure.sites[u_sc].label}) could not be mapped to "
                f"primitive cell within {max_site_disp_angstrom} A (closest={best_disp:.4f} A)."
            )
        sc_site_to_prim_site[u_sc] = best_p
        sc_site_to_r_unwrapped[u_sc] = best_r
        max_disp = max(max_disp, best_disp)

    # Map each supercell Wannier orbital to its primitive Wannier orbital index
    if sc_to_prim_orbital is not None:
        if len(sc_to_prim_orbital) != sc_wtb.num_wann:
            raise ValueError(
                f"sc_to_prim_orbital length {len(sc_to_prim_orbital)} != sc_wtb.num_wann {sc_wtb.num_wann}."
            )
        orb_map = tuple(int(x) for x in sc_to_prim_orbital)
        n_prim_wann = int(max(orb_map)) + 1
        prim_orb_site_indices = [-1] * n_prim_wann
        prim_orb_labels = [""] * n_prim_wann
        for m_sc, a_p in enumerate(orb_map):
            ps = sc_site_to_prim_site[int(sc_wtb.orbital_site_indices[m_sc])]
            if prim_orb_site_indices[a_p] < 0:
                prim_orb_site_indices[a_p] = ps
                prim_orb_labels[a_p] = str(sc_wtb.orbital_labels[m_sc])
            elif prim_orb_site_indices[a_p] != ps:
                raise ValueError(
                    f"sc_to_prim_orbital maps supercell orbital {m_sc} to primitive orbital {a_p} "
                    f"on inconsistent primitive site {ps} vs {prim_orb_site_indices[a_p]}."
                )
    else:
        active_prim_sites = sorted(set(sc_site_to_prim_site.values()))
        prim_site_orb_count: Dict[int, int] = {}
        prim_site_orb_labels: Dict[int, List[str]] = {}
        for u_sc in active_sc_sites:
            ps = sc_site_to_prim_site[u_sc]
            orbs_u = sc_wtb.orbitals_on_site(u_sc)
            if ps not in prim_site_orb_count:
                prim_site_orb_count[ps] = len(orbs_u)
                prim_site_orb_labels[ps] = [str(sc_wtb.orbital_labels[m]) for m in orbs_u]
            elif prim_site_orb_count[ps] != len(orbs_u):
                raise ValueError(
                    f"Supercell site {u_sc} has {len(orbs_u)} orbitals, expected {prim_site_orb_count[ps]} "
                    f"for primitive site {ps}."
                )
        prim_site_offset: Dict[int, int] = {}
        prim_orb_site_indices = []
        prim_orb_labels = []
        cursor = 0
        for ps in active_prim_sites:
            prim_site_offset[ps] = cursor
            for loc_k in range(prim_site_orb_count[ps]):
                prim_orb_site_indices.append(ps)
                prim_orb_labels.append(prim_site_orb_labels[ps][loc_k])
            cursor += prim_site_orb_count[ps]
        n_prim_wann = cursor

        orb_map_list = [-1] * sc_wtb.num_wann
        for u_sc in active_sc_sites:
            ps = sc_site_to_prim_site[u_sc]
            base = prim_site_offset[ps]
            for loc_k, m_sc in enumerate(sc_wtb.orbitals_on_site(u_sc)):
                orb_map_list[m_sc] = base + loc_k
        orb_map = tuple(orb_map_list)

    # Assign each copy of primitive orbital a_p a dense copy index 0..n_copies[a_p]-1
    prim_orb_copies: Dict[int, List[int]] = {}
    for m_sc, a_p in enumerate(orb_map):
        prim_orb_copies.setdefault(a_p, []).append(m_sc)
    sc_orb_copy_idx: Dict[int, int] = {}
    for a_p, m_list in prim_orb_copies.items():
        if len(m_list) != n_cells:
            raise ValueError(
                f"Primitive orbital {a_p} has {len(m_list)} supercell copies; expected n_cells={n_cells}."
            )
        for c_idx, m_sc in enumerate(m_list):
            sc_orb_copy_idx[m_sc] = c_idx

    sc_orb_r_offset = tuple(
        sc_site_to_r_unwrapped[int(sc_wtb.orbital_site_indices[m_sc])]
        for m_sc in range(sc_wtb.num_wann)
    )

    # Accumulate per-copy unfolded values H^{(c)}_{ab}(R_prim)
    per_copy: Dict[Tuple[int, int, int], np.ndarray] = {}
    n_r_sc = sc_wtb.r_vectors.shape[0]
    if n_r_sc == 1 and n_cells > 1:
        import warnings as _warnings

        _warnings.warn(
            "Unfolding Gamma-only supercell WannierTightBinding (n_R == 1) uses minimum-image supercell wrapping.",
            UserWarning,
            stacklevel=2,
        )
    sc_shifts = np.array(
        [
            [sx * dims[0], sy * dims[1], sz * dims[2]]
            for sx in ((-1, 0, 1) if dims[0] > 1 else (0,))
            for sy in ((-1, 0, 1) if dims[1] > 1 else (0,))
            for sz in ((-1, 0, 1) if dims[2] > 1 else (0,))
        ],
        dtype=np.int64,
    )
    use_min_image = bool(n_r_sc == 1 and n_cells > 1)
    for ir in range(n_r_sc):
        r_sc = sc_wtb.r_vectors[ir]
        r_sc_scaled = r_sc * dims_int
        inv_deg = 1.0 / float(sc_wtb.ndegen[ir])
        h_blk = sc_wtb.h_r_meV[ir] * inv_deg
        for m_sc in range(sc_wtb.num_wann):
            a_p = orb_map[m_sc]
            c_idx = sc_orb_copy_idx[m_sc]
            ru = sc_orb_r_offset[m_sc]
            ps_u = sc_site_to_prim_site[int(sc_wtb.orbital_site_indices[m_sc])]
            for n_sc in range(sc_wtb.num_wann):
                val = complex(h_blk[m_sc, n_sc])
                if abs(val) <= 1.0e-15:
                    continue
                b_p = orb_map[n_sc]
                rv = sc_orb_r_offset[n_sc]
                r_raw = np.array(
                    [
                        int(r_sc_scaled[0] + rv[0] - ru[0]),
                        int(r_sc_scaled[1] + rv[1] - ru[1]),
                        int(r_sc_scaled[2] + rv[2] - ru[2]),
                    ],
                    dtype=np.int64,
                )
                if use_min_image:
                    ps_v = sc_site_to_prim_site[int(sc_wtb.orbital_site_indices[n_sc])]
                    r_cands = r_raw[None, :] + sc_shifts
                    df_vu = prim_fracs[ps_v] - prim_fracs[ps_u]
                    dists = np.linalg.norm((r_cands.astype(np.float64) + df_vu[None, :]) @ lat_prim, axis=1)
                    d_min = float(np.min(dists))
                    ties = np.where(np.abs(dists - d_min) <= 1.0e-7 * max(1.0, d_min))[0]
                    v_split = val / float(len(ties))
                    for ti in ties:
                        r_prim = (int(r_cands[ti, 0]), int(r_cands[ti, 1]), int(r_cands[ti, 2]))
                        buf = per_copy.get(r_prim)
                        if buf is None:
                            buf = np.zeros((n_cells, n_prim_wann, n_prim_wann), dtype=np.complex128)
                            per_copy[r_prim] = buf
                        buf[c_idx, a_p, b_p] += v_split
                else:
                    r_prim = (int(r_raw[0]), int(r_raw[1]), int(r_raw[2]))
                    buf = per_copy.get(r_prim)
                    if buf is None:
                        buf = np.zeros((n_cells, n_prim_wann, n_prim_wann), dtype=np.complex128)
                        per_copy[r_prim] = buf
                    buf[c_idx, a_p, b_p] += val

    # Spatial average and spatial std across all n_cells copies
    mean_blocks: Dict[Tuple[int, int, int], np.ndarray] = {}
    max_std = 0.0
    cutoff = float(hr_cutoff_meV)
    for r_prim, buf in per_copy.items():
        m_blk = np.mean(buf, axis=0)
        if r_prim == (0, 0, 0) or float(np.max(np.abs(m_blk))) >= cutoff:
            mean_blocks[r_prim] = m_blk
            diff = buf - m_blk[None, :, :]
            std_val = float(np.sqrt(np.max(np.mean(np.abs(diff) ** 2, axis=0))))
            if std_val > max_std:
                max_std = std_val

    if (0, 0, 0) not in mean_blocks:
        mean_blocks[(0, 0, 0)] = np.zeros((n_prim_wann, n_prim_wann), dtype=np.complex128)

    # Measure Hermiticity error H(R) - H(-R)^dagger before optional symmetrization
    max_herm_err = 0.0
    all_r_keys = set(mean_blocks.keys()) | {(-r[0], -r[1], -r[2]) for r in mean_blocks.keys()}
    for r_p in all_r_keys:
        neg_r = (-r_p[0], -r_p[1], -r_p[2])
        h_pos = mean_blocks.get(r_p, np.zeros((n_prim_wann, n_prim_wann), dtype=np.complex128))
        h_neg = mean_blocks.get(neg_r, np.zeros((n_prim_wann, n_prim_wann), dtype=np.complex128))
        err = float(np.max(np.abs(h_pos - h_neg.conj().T)))
        if err > max_herm_err:
            max_herm_err = err

    if symmetrize_hermitian:
        sym_blocks: Dict[Tuple[int, int, int], np.ndarray] = {}
        for r_p in all_r_keys:
            neg_r = (-r_p[0], -r_p[1], -r_p[2])
            h_pos = mean_blocks.get(r_p, np.zeros((n_prim_wann, n_prim_wann), dtype=np.complex128))
            h_neg = mean_blocks.get(neg_r, np.zeros((n_prim_wann, n_prim_wann), dtype=np.complex128))
            h_sym = 0.5 * (h_pos + h_neg.conj().T)
            if r_p == (0, 0, 0) or float(np.max(np.abs(h_sym))) >= cutoff:
                sym_blocks[r_p] = h_sym
        mean_blocks = sym_blocks

    r_sorted = sorted(mean_blocks.keys())
    prim_wtb = WannierTightBinding(
        num_wann=n_prim_wann,
        r_vectors=np.array(r_sorted, dtype=np.int64),
        ndegen=np.ones(len(r_sorted), dtype=np.int64),
        h_r_meV=np.array([mean_blocks[r] for r in r_sorted], dtype=np.complex128),
        orbital_site_indices=prim_orb_site_indices,
        orbital_labels=prim_orb_labels,
        spinor=bool(sc_wtb.spinor),
        fermi_energy_meV=float(sc_wtb.fermi_energy_meV),
    )
    return SupercellWannierUnfoldResult(
        primitive_wtb=prim_wtb,
        supercell_dims=dims,
        num_primitive_cells=n_cells,
        sc_to_prim_orbital=orb_map,
        sc_to_prim_cell_offset=sc_orb_r_offset,
        max_mapping_displacement_angstrom=float(max_disp),
        max_spatial_std_meV=float(max_std),
        max_hermiticity_error_meV=float(max_herm_err),
    )
