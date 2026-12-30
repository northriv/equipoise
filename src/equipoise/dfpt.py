# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Quantum ESPRESSO density-functional perturbation theory (`ph.x`, `q = Gamma`) dielectric response in pure NumPy.

Readers
-------
  - `parse_qe_fildyn`: the text dynamical-matrix file of `ph.x` (first `q`, which must be `Gamma` for the dielectric
    analysis): lattice, species masses, positions, force constants `Phi` [Ry / bohr^2], and with `epsil = .true.`
    the electronic dielectric tensor `eps_inf` and Born effective charges `Z*` (`Z*[k, alpha, beta]` = dP_alpha / du_beta,
    rows = field / polarization direction, columns = displacement, as `dynmat.x` reads them).
  - `parse_qe_ph_dielectric`: `eps_inf` and `Z*` from the `ph.x` standard output (k-mesh convergence checks).
  - `parse_qe_dynmat_output`: the `dynmat.x` mode table and its `eps_inf` / `eps_0` blocks (cross-check).

Analysis (`analyze_gamma_dielectric`)
-------------------------------------
  - Acoustic sum rule: rigid translations projected out of `Phi`, the mean removed from `Z*`.
  - Gamma modes from the mass-weighted analytic (TO) dynamical matrix, labelled by the irreducible representations of
    the crystal's factor group: space-group operations from `discover_space_group_operations`, character table from
    the multiplication table, modes of (near-)degenerate clusters symmetry-adapted by irrep projectors and
    re-diagonalized inside each irrep block (exact eigenvectors, no accidental mixing of e.g. the acoustic triplet).
    IR / Raman activity follow from the vector and symmetric-tensor characters. Mulliken names are given where they
    are unambiguous (`C1, Ci, C2, Cs, C2h`, and `D2, D2h` with Cartesian two-fold axes); otherwise `G0, G1, ...`.
  - Static dielectric tensor, mode by mode and as a mass-independent check:
      `eps_0 = eps_inf + (4 pi e^2 / Omega) sum_m p_m p_m^T / omega_m^2`,  `p_m = sum_k Z*_k U_k,m / sqrt(M_k)`
      `eps_0 = eps_inf + (4 pi e^2 / Omega) Zmat^T Phi^+ Zmat`
    in Rydberg atomic units (`e^2 = 2`, masses in units of `2 m_e`).
  - `field_induced_displacements`: static ionic displacements per unit macroscopic field, `u = Phi^+ Z*^T e E`
    [Angstrom per MV/m], whose polarization rebuilds `eps_0 - eps_inf`.
  - `capacitance_relative_change`: `dC/C = n.d_eps.n / n.eps.n` for electrode-field directions `n`.

The static tensor feeds `compute_fnv_charge_correction(..., dielectric_tensor=result.eps0)` directly.
"""

from __future__ import annotations

import math
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .abinitio import CrystalSite, CrystalStructure
from .defect_candidates import discover_space_group_operations
from .symmetry import _compute_finite_group_character_table

__all__ = [
    "QEGammaDynamicalMatrix",
    "GammaDielectricAnalysis",
    "parse_qe_fildyn",
    "parse_qe_ph_dielectric",
    "parse_qe_dynmat_output",
    "impose_gamma_acoustic_sum_rule",
    "analyze_gamma_dielectric",
    "field_induced_displacements",
    "lattice_dielectric_from_displacements",
    "capacitance_relative_change",
    "dielectric_principal_axes",
]

# Quantum ESPRESSO constants (Modules/constants.f90)
RY_TO_CMM1 = 109737.31568160      # Ry -> cm^-1
AMU_RY = 911.44424310865645       # 1 amu in Rydberg mass units (2 m_e)
BOHR_A = 0.529177210903
RY_J = 2.1798723611035e-18
E_CHARGE_C = 1.602176634e-19
EPS_VAC = 8.8541878128e-12
_E2 = 2.0                         # e^2 in Rydberg atomic units

_FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?")


def _floats(line: str) -> List[float]:
    return [float(x.replace("D", "E").replace("d", "e")) for x in _FLOAT.findall(line)]


def _lines(text_or_path: str | pathlib.Path) -> List[str]:
    if isinstance(text_or_path, pathlib.Path):
        return text_or_path.read_text(encoding="utf-8", errors="replace").splitlines()
    s = str(text_or_path)
    if "\n" not in s and len(s) < 4096:
        p = pathlib.Path(s)
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace").splitlines()
    return s.splitlines()


# ============================================================================
# 1. Readers
# ============================================================================


@dataclass
class QEGammaDynamicalMatrix:
    """First dynamical matrix of a `ph.x` fildyn, with `eps_inf` and `Z*` when present."""

    alat_bohr: float
    lattice_alat: np.ndarray                  # (3, 3) rows = primitive vectors in units of alat
    species: List[str]
    species_masses_ry: np.ndarray             # (ntyp,) masses in Rydberg units (2 m_e)
    type_index: np.ndarray                    # (nat,) 0-based species index
    positions_alat: np.ndarray                # (nat, 3) Cartesian, units of alat
    force_constants: np.ndarray               # (3 nat, 3 nat) real part [Ry / bohr^2]
    force_constants_max_imag: float
    q_2pi_over_alat: np.ndarray
    eps_inf: Optional[np.ndarray] = None      # (3, 3)
    zstar: Optional[np.ndarray] = None        # (nat, 3, 3): Z*[k, alpha (E / P), beta (displacement)]

    @property
    def nat(self) -> int:
        return int(self.positions_alat.shape[0])

    @property
    def volume_bohr3(self) -> float:
        return float(abs(np.linalg.det(self.lattice_alat)) * self.alat_bohr ** 3)

    @property
    def atom_masses_ry(self) -> np.ndarray:
        return self.species_masses_ry[self.type_index]

    @property
    def atom_labels(self) -> List[str]:
        return [self.species[t] for t in self.type_index]

    @property
    def lattice_angstrom(self) -> np.ndarray:
        return self.lattice_alat * self.alat_bohr * BOHR_A

    @property
    def positions_angstrom(self) -> np.ndarray:
        return self.positions_alat * self.alat_bohr * BOHR_A

    def to_crystal_structure(self) -> CrystalStructure:
        """Sites labelled by species (types with the same element but different labels stay distinct)."""
        lat = self.lattice_angstrom
        inv = np.linalg.inv(lat)
        sites = []
        for k, (lab, r) in enumerate(zip(self.atom_labels, self.positions_angstrom)):
            f = r @ inv
            sites.append(CrystalSite(index=k, label=f"{lab}{k + 1}", element=lab, frac_coords=tuple(map(float, f)),
                                     cart_coords_angstrom=tuple(map(float, r))))
        return CrystalStructure(lat, sites)


def parse_qe_fildyn(text_or_path: str | pathlib.Path, *, lattice_alat: np.ndarray | None = None) -> QEGammaDynamicalMatrix:
    """
    Reads the first dynamical matrix of a `ph.x` text fildyn (and its `Dielectric Tensor` / `Effective Charges E-U`).

    `ibrav = 0` files carry their lattice; for `ibrav != 0` pass `lattice_alat` (rows in units of alat).
    """
    lines = _lines(text_or_path)
    if not lines or "Dynamical matrix file" not in lines[0]:
        raise ValueError("not a ph.x dynamical-matrix file (first line must contain 'Dynamical matrix file')")
    head = _floats(lines[2])
    ntyp, nat, ibrav = int(head[0]), int(head[1]), int(head[2])
    celldm = head[3:9]
    i = 3
    if ibrav == 0:
        if "Basis vectors" not in lines[i]:
            raise ValueError(f"expected 'Basis vectors' at line {i + 1}")
        at = np.array([_floats(lines[i + 1 + j])[:3] for j in range(3)], dtype=np.float64)
        i += 4
    else:
        if lattice_alat is None:
            raise NotImplementedError(f"fildyn with ibrav = {ibrav}: pass lattice_alat (rows in units of alat)")
        at = np.asarray(lattice_alat, dtype=np.float64).reshape(3, 3)
    species: List[str] = []
    amass: List[float] = []
    for _ in range(ntyp):
        m = re.match(r"^\s*\d+\s+'([^']*)'\s+(\S+)", lines[i])
        if m is None:
            raise ValueError(f"cannot parse species line {i + 1}: {lines[i]!r}")
        species.append(m.group(1).strip())
        amass.append(float(m.group(2).replace("D", "E").replace("d", "e")))
        i += 1
    ityp = np.zeros(nat, dtype=int)
    tau = np.zeros((nat, 3), dtype=np.float64)
    for na in range(nat):
        tok = lines[i].split()
        ityp[na] = int(tok[1]) - 1
        tau[na] = [float(x) for x in tok[2:5]]
        i += 1

    while i < len(lines) and not re.search(r"Dynamical\s+Matrix in cartesian axes", lines[i]):
        i += 1
    if i >= len(lines):
        raise ValueError("no 'Dynamical Matrix in cartesian axes' block")
    while "q = (" not in lines[i]:
        i += 1
    q = np.array(_floats(lines[i])[:3])
    i += 1
    phi_c = np.zeros((3 * nat, 3 * nat), dtype=np.complex128)
    for _ in range(nat * nat):
        while not re.match(r"^\s*\d+\s+\d+\s*$", lines[i]):
            i += 1
        na, nb = (int(x) - 1 for x in lines[i].split())
        for ic in range(3):
            v = _floats(lines[i + 1 + ic])
            if len(v) != 6:
                raise ValueError(f"bad force-constant line {i + 2 + ic}: {lines[i + 1 + ic]!r}")
            for jc in range(3):
                phi_c[3 * na + ic, 3 * nb + jc] = complex(v[2 * jc], v[2 * jc + 1])
        i += 4

    eps = None
    zstar = None
    rest = lines[i:]
    for j, line in enumerate(rest):
        if re.search(r"Dynamical\s+Matrix in cartesian axes", line):
            break  # next q: the dielectric blocks belong to the Gamma section only
        if "Dielectric Tensor" in line:
            rows = [r for r in (_floats(x) for x in rest[j + 1 : j + 8]) if len(r) == 3][:3]
            eps = np.array(rows, dtype=np.float64)
        if "Effective Charges E-U" in line:
            zstar = np.zeros((nat, 3, 3), dtype=np.float64)
            k = j + 1
            for na in range(nat):
                while "atom #" not in rest[k]:
                    k += 1
                zstar[na] = np.array([_floats(rest[k + 1 + r])[:3] for r in range(3)])
                k += 4
            break

    return QEGammaDynamicalMatrix(
        alat_bohr=float(celldm[0]),
        lattice_alat=at,
        species=species,
        species_masses_ry=np.array(amass, dtype=np.float64),
        type_index=ityp,
        positions_alat=tau,
        force_constants=np.real(phi_c),
        force_constants_max_imag=float(np.max(np.abs(np.imag(phi_c)))),
        q_2pi_over_alat=q,
        eps_inf=eps,
        zstar=zstar,
    )


def parse_qe_ph_dielectric(text_or_path: str | pathlib.Path) -> Dict[str, Any]:
    """`eps_inf` (last block) and Born charges (without ASR, `Ex` / `E*x` row labels) from a `ph.x` standard output."""
    lines = _lines(text_or_path)
    eps = None
    for j, line in enumerate(lines):
        if "Dielectric constant in cartesian axis" in line:
            rows = [r for r in (_floats(x) for x in lines[j + 1 : j + 8] if x.strip().startswith("(")) if len(r) == 3]
            if len(rows) >= 3:
                eps = np.array(rows[:3], dtype=np.float64)
    zstar: List[np.ndarray] = []
    for j, line in enumerate(lines):
        if "Effective charges (d Force / dE) in cartesian axis" in line and "without" in line:
            zstar = []
            cur: List[List[float]] = []
            for x in lines[j + 1 :]:
                if re.match(r"^\s*atom\s+\d+", x):
                    if len(cur) == 3:
                        zstar.append(np.array(cur))
                    cur = []
                    continue
                m = re.match(r"^\s*E\*?\s*[xyz]\s*\((.*)\)", x)
                if m:
                    cur.append(_floats(m.group(1))[:3])
                elif x.strip() and cur and len(cur) == 3:
                    break
            if len(cur) == 3:
                zstar.append(np.array(cur))
    return {"eps_inf": eps, "zstar_raw": np.array(zstar) if zstar else None, "job_done": any("JOB DONE" in x for x in lines)}


def parse_qe_dynmat_output(text_or_path: str | pathlib.Path) -> Dict[str, Any]:
    """`dynmat.x` output: mode table (`# mode [cm-1] [THz] IR`) and, with `lperm`, its `eps_inf` and `eps_0` blocks."""
    lines = _lines(text_or_path)
    freqs: List[float] = []
    ir: List[float] = []
    for j, line in enumerate(lines):
        if re.match(r"^\s*#\s*mode", line):
            freqs, ir = [], []
            for x in lines[j + 1 :]:
                v = _floats(x)
                if len(v) >= 4 and float(v[0]).is_integer():
                    freqs.append(v[1])
                    ir.append(v[3])
                elif freqs:
                    break

    def block_after(j: int) -> Optional[np.ndarray]:
        rows = [r for r in (_floats(x) for x in lines[j + 1 : j + 6]) if len(r) == 3]
        return np.array(rows[:3]) if len(rows) >= 3 else None

    eps_inf: Optional[np.ndarray] = None
    eps0: Optional[np.ndarray] = None
    for j, line in enumerate(lines):
        low = line.lower()
        if "polar mode contributions" in low:          # " ... with zone-center polar mode contributions"
            eps0 = block_after(j)
        elif "permittivity" in low:                     # "Electronic dielectric permittivity tensor ..."
            eps_inf = block_after(j)
    return {"freqs_cm1": np.array(freqs), "ir_activity": np.array(ir), "eps_inf": eps_inf, "eps0": eps0}


# ============================================================================
# 2. Acoustic sum rule, modes and factor-group symmetry
# ============================================================================


def _translation_basis(nat: int) -> np.ndarray:
    t = np.zeros((3 * nat, 3))
    for a in range(3):
        t[a::3, a] = 1.0 / math.sqrt(nat)
    return t


def impose_gamma_acoustic_sum_rule(force_constants: np.ndarray, zstar: np.ndarray | None = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Projects rigid translations out of the (symmetrized) force constants and the mean out of `Z*`."""
    nat = force_constants.shape[0] // 3
    t = _translation_basis(nat)
    proj = np.eye(3 * nat) - t @ t.T
    phi = proj @ (0.5 * (force_constants + force_constants.T)) @ proj
    z = None if zstar is None else np.asarray(zstar, dtype=np.float64) - np.mean(zstar, axis=0, keepdims=True)
    return 0.5 * (phi + phi.T), z


def _w2_to_cm1(w2: np.ndarray) -> np.ndarray:
    return np.sign(w2) * np.sqrt(np.abs(w2)) * RY_TO_CMM1


@dataclass
class _FactorGroup:
    reps: List[np.ndarray]           # displacement representation (3 nat x 3 nat) per element
    rotations: List[np.ndarray]      # Cartesian O(3) part per element (column-vector convention)
    dims: List[int]
    chi: np.ndarray                  # (n_irreps, |G|)
    real_groups: List[Tuple[int, ...]]  # physically irreducible real representations: (lam,) or (lam, conj(lam))
    names: List[str]                 # per real group
    ir_active: List[bool]            # per real group
    raman_active: List[bool]         # per real group
    is_point_group: bool


def _factor_group(dyn: QEGammaDynamicalMatrix, symprec_A: float) -> Optional[_FactorGroup]:
    ops = discover_space_group_operations(dyn.to_crystal_structure(), symprec_A=symprec_A)
    if not ops:
        return None
    nat = dyn.nat
    keys, reps, rots, perms = [], [], [], []
    for op in ops:
        r = np.asarray(op["R_cart"], dtype=np.float64)
        perm = tuple(int(x) for x in op["site_permutation"])
        key = (tuple(np.round(r, 6).ravel().tolist()), perm)
        if key in keys:
            continue
        g = np.zeros((3 * nat, 3 * nat))
        for k in range(nat):
            g[3 * perm[k] : 3 * perm[k] + 3, 3 * k : 3 * k + 3] = r
        keys.append(key)
        reps.append(g)
        rots.append(r)
        perms.append(perm)
    n = len(keys)
    index = {k: i for i, k in enumerate(keys)}
    mult = np.zeros((n, n), dtype=np.int64)
    for a in range(n):
        for b in range(n):
            r = rots[a] @ rots[b]
            p = tuple(perms[a][perms[b][k]] for k in range(nat))
            key = (tuple(np.round(r, 6).ravel().tolist()), p)
            if key not in index:
                return None  # not closed within symprec
            mult[a, b] = index[key]
    ident = next(i for i, (r, p) in enumerate(zip(rots, perms)) if np.allclose(r, np.eye(3)) and p == tuple(range(nat)))
    inv = np.array([int(np.where(mult[a] == ident)[0][0]) for a in range(n)])
    dims, chi, ok = _compute_finite_group_character_table(mult, inv)
    if not ok:
        return None
    # Complex irreps pair with their conjugates into one real (physically irreducible) representation.
    groups: List[Tuple[int, ...]] = []
    seen: set = set()
    for lam in range(len(dims)):
        if lam in seen:
            continue
        if float(np.max(np.abs(np.imag(chi[lam])))) < 1e-8:
            groups.append((lam,))
            seen.add(lam)
            continue
        partner = next(m for m in range(len(dims)) if m != lam and np.allclose(chi[m], np.conj(chi[lam]), atol=1e-8))
        groups.append((lam, partner))
        seen.update((lam, partner))
    chi_vec = np.array([np.trace(r) for r in rots])
    chi_sym = np.array([0.5 * (np.trace(r) ** 2 + np.trace(r @ r)) for r in rots])
    ir = [any(abs(np.vdot(chi[lam], chi_vec)) / n > 1e-6 for lam in grp) for grp in groups]
    raman = [any(abs(np.vdot(chi[lam], chi_sym)) / n > 1e-6 for lam in grp) for grp in groups]
    is_pg = len({tuple(np.round(r, 6).ravel().tolist()) for r in rots}) == n
    names = _mulliken_names(rots, chi, dims) if is_pg else None
    if names is None or any(len(grp) > 1 for grp in groups):
        names = ["+".join(f"G{lam}" for lam in grp) for grp in groups]
    else:
        names = [names[grp[0]] for grp in groups]
    return _FactorGroup(reps=reps, rotations=rots, dims=list(dims), chi=chi, real_groups=groups,
                        names=names, ir_active=ir, raman_active=raman, is_point_group=is_pg)


def _mulliken_names(rots: Sequence[np.ndarray], chi: np.ndarray, dims: Sequence[int]) -> Optional[List[str]]:
    """Mulliken labels for C1, Ci, C2, Cs, C2h, and D2 / D2h with Cartesian two-fold axes; None otherwise."""
    if any(d != 1 for d in dims):
        return None
    kinds: Dict[str, List[int]] = {"E": [], "i": [], "C2": [], "m": []}
    axes: Dict[int, int] = {}
    for g, r in enumerate(rots):
        det, tr = round(float(np.linalg.det(r))), float(np.trace(r))
        if np.allclose(r, np.eye(3)):
            kinds["E"].append(g)
        elif np.allclose(r, -np.eye(3)):
            kinds["i"].append(g)
        elif det == 1 and abs(tr + 1.0) < 1e-6:
            kinds["C2"].append(g)
            w, v = np.linalg.eig(r)
            ax = np.real(v[:, int(np.argmin(np.abs(w - 1.0)))])
            j = int(np.argmax(np.abs(ax)))
            axes[g] = j if abs(abs(ax[j]) - 1.0) < 1e-6 else -1
        elif det == -1 and abs(tr - 1.0) < 1e-6:
            kinds["m"].append(g)
        else:
            return None
    n_c2, n_i, n_m = len(kinds["C2"]), len(kinds["i"]), len(kinds["m"])
    order = len(rots)
    names = []
    for lam in range(chi.shape[0]):
        c = np.real(chi[lam])
        gu = ("g" if c[kinds["i"][0]] > 0 else "u") if n_i else ""
        if order == 1:
            names.append("A")
        elif n_c2 == 0 and n_m == 0 and n_i == 1:            # Ci
            names.append("A" + gu)
        elif n_c2 == 1 and n_i == 0 and n_m == 0:            # C2
            names.append("A" if c[kinds["C2"][0]] > 0 else "B")
        elif n_c2 == 0 and n_m == 1 and n_i == 0:            # Cs
            names.append("A'" if c[kinds["m"][0]] > 0 else "A''")
        elif n_c2 == 1 and n_i == 1:                         # C2h
            names.append(("A" if c[kinds["C2"][0]] > 0 else "B") + gu)
        elif n_c2 == 3 and (n_m == 0 or n_i == 1):           # D2, D2h
            if any(axes[g] < 0 for g in kinds["C2"]):
                return None
            sym = {axes[g]: c[g] > 0 for g in kinds["C2"]}
            if all(sym.values()):
                names.append("A" + gu)
            else:
                names.append("B" + {2: "1", 1: "2", 0: "3"}[next(a for a, s in sym.items() if s)] + gu)
        else:
            return None
    return names if len(set(names)) == len(names) else None


@dataclass
class GammaDielectricAnalysis:
    """Gamma TO modes, their symmetry, IR strengths and dielectric contributions."""

    freqs_cm1: np.ndarray                 # (3 nat,) after the ASR, ascending
    freqs_cm1_without_asr: np.ndarray     # (3 nat,) ascending
    irreps: List[str]                     # per mode ("?" if the decomposition failed)
    ir_active: np.ndarray                 # (3 nat,) bool, from the irrep (vector representation)
    raman_active: np.ndarray              # (3 nat,) bool, from the irrep (symmetric-tensor representation)
    acoustic: np.ndarray                  # (3 nat,) bool
    eigvecs_mass_weighted: np.ndarray     # (3 nat, 3 nat) columns
    displacements: np.ndarray             # (3 nat, nat, 3) Cartesian patterns, unit norm
    polarity: np.ndarray                  # (3 nat, 3) p_m [e / sqrt(M_Ry)]
    ir_strength_e2_per_amu: np.ndarray    # (3 nat,)
    mode_delta_eps: np.ndarray            # (3 nat, 3, 3)
    eps_inf: np.ndarray
    eps0: np.ndarray
    eps0_pinv: np.ndarray                 # eps_inf + (4 pi e^2 / Omega) Zmat^T Phi^+ Zmat
    zstar_asr: np.ndarray                 # (nat, 3, 3)
    zstar_asr_correction: float           # max |mean Z*| removed by the ASR
    irrep_counts: Dict[str, int]
    factor_group_order: int
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "freqs_cm1": self.freqs_cm1.tolist(),
            "freqs_cm1_without_asr": self.freqs_cm1_without_asr.tolist(),
            "irreps": list(self.irreps),
            "ir_active": self.ir_active.tolist(),
            "raman_active": self.raman_active.tolist(),
            "acoustic": self.acoustic.tolist(),
            "ir_strength_e2_per_amu": self.ir_strength_e2_per_amu.tolist(),
            "mode_delta_eps": self.mode_delta_eps.tolist(),
            "eps_inf": self.eps_inf.tolist(),
            "eps0": self.eps0.tolist(),
            "eps0_pinv": self.eps0_pinv.tolist(),
            "zstar_asr": self.zstar_asr.tolist(),
            "zstar_asr_correction": self.zstar_asr_correction,
            "irrep_counts": dict(self.irrep_counts),
            "factor_group_order": self.factor_group_order,
            "warnings": list(self.warnings),
        }


def _symmetry_adapted_modes(
    dmat: np.ndarray, w2: np.ndarray, u: np.ndarray, fg: _FactorGroup, cluster_tol_cm1: float
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Per cluster of close frequencies: irrep projectors, then diagonalization of D inside each irrep block."""
    f = _w2_to_cm1(w2)
    n = u.shape[1]
    order_g = len(fg.reps)
    w2_out, u_out, lab_out = [], [], []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(f[j] - f[j - 1]) < cluster_tol_cm1:
            j += 1
        s = u[:, i:j]
        reps_s = [s.T @ g @ s for g in fg.reps]
        chi_s = np.array([np.trace(r) for r in reps_s])
        counts = np.real(fg.chi.conj() @ chi_s) / order_g
        if np.max(np.abs(counts - np.round(counts))) > 1e-4:
            w2_out.extend(w2[i:j])
            u_out.append(s)
            lab_out.extend([-1] * (j - i))
            i = j
            continue
        for gi, grp in enumerate(fg.real_groups):
            if round(float(counts[grp[0]])) <= 0:
                continue
            # projector onto the real representation (lam, or lam + conj(lam)): real symmetric
            p = sum((fg.dims[lam] / order_g) * sum(np.conj(fg.chi[lam, g]) * reps_s[g] for g in range(order_g)) for lam in grp)
            p = np.real(0.5 * (p + p.conj().T))
            ev, vec = np.linalg.eigh(p)
            blk = s @ vec[:, ev > 0.5]
            dl = blk.T @ dmat @ blk
            e, c = np.linalg.eigh(0.5 * (dl + dl.T))
            w2_out.extend(e)
            u_out.append(blk @ c)
            lab_out.extend([gi] * len(e))
        i = j
    u_new = np.concatenate(u_out, axis=1)
    w2_new = np.array(w2_out)
    order = np.argsort(w2_new, kind="stable")
    return w2_new[order], u_new[:, order], [lab_out[k] for k in order]


def analyze_gamma_dielectric(
    dyn: QEGammaDynamicalMatrix,
    *,
    symprec_A: float = 1.0e-3,
    cluster_tol_cm1: float = 0.1,
    acoustic_tol: float = 0.5,
) -> GammaDielectricAnalysis:
    """Gamma modes, symmetry labels, IR strengths and `eps_0` (mode sum and pseudo-inverse) of a fildyn."""
    if dyn.eps_inf is None or dyn.zstar is None:
        raise ValueError("the fildyn has no dielectric tensor / effective charges (ph.x with epsil = .true.)")
    warnings: List[str] = []
    if np.linalg.norm(dyn.q_2pi_over_alat) > 1e-8:
        warnings.append(f"first q of the fildyn is not Gamma: {dyn.q_2pi_over_alat}")
    if dyn.force_constants_max_imag > 1e-6:
        warnings.append(f"force constants have imaginary parts up to {dyn.force_constants_max_imag:.2e} Ry/bohr^2")
    nat = dyn.nat
    masses = dyn.atom_masses_ry
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)

    def dyn_matrix(phi: np.ndarray) -> np.ndarray:
        d = phi * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
        return 0.5 * (d + d.T)

    w2_raw = np.linalg.eigvalsh(dyn_matrix(dyn.force_constants))
    phi, z = impose_gamma_acoustic_sum_rule(dyn.force_constants, dyn.zstar)
    assert z is not None
    dmat = dyn_matrix(phi)
    w2, u = np.linalg.eigh(dmat)

    fg = _factor_group(dyn, symprec_A)
    if fg is None:
        warnings.append("no closed factor group within symprec: modes are not labelled")
        labels = ["?"] * (3 * nat)
        ir_act = np.zeros(3 * nat, dtype=bool)
        raman_act = np.zeros(3 * nat, dtype=bool)
        order_g = 0
    else:
        w2, u, lam = _symmetry_adapted_modes(dmat, w2, u, fg, cluster_tol_cm1)
        labels = [fg.names[x] if x >= 0 else "?" for x in lam]
        ir_act = np.array([fg.ir_active[x] if x >= 0 else False for x in lam])
        raman_act = np.array([fg.raman_active[x] if x >= 0 else False for x in lam])
        order_g = len(fg.reps)
        if "?" in labels:
            warnings.append("some modes could not be decomposed into irreps (structure not symmetric within symprec?)")
    freqs = _w2_to_cm1(w2)

    sm = np.repeat(np.sqrt(masses), 3)
    t = np.zeros((3 * nat, 3))
    for a in range(3):
        t[a::3, a] = 1.0
    t, _ = np.linalg.qr(t * sm[:, None])
    acoustic = np.sum((t.T @ u) ** 2, axis=0) > acoustic_tol
    if int(acoustic.sum()) != 3:
        warnings.append(f"found {int(acoustic.sum())} acoustic modes instead of 3")

    disp = u * inv_sqrt_m[:, None]
    zmat = np.zeros((3 * nat, 3))
    for k in range(nat):
        zmat[3 * k : 3 * k + 3, :] = z[k].T
    polarity = disp.T @ zmat
    pref = 4.0 * math.pi * _E2 / dyn.volume_bohr3
    delta = np.zeros((3 * nat, 3, 3))
    for m in range(3 * nat):
        if acoustic[m]:
            continue
        if w2[m] <= 0.0:
            warnings.append(f"mode {m + 1} is unstable ({freqs[m]:.1f} cm^-1) and is left out of eps_0")
            continue
        delta[m] = pref * np.outer(polarity[m], polarity[m]) / w2[m]
    eps0 = dyn.eps_inf + delta.sum(axis=0)
    eps0_pinv = dyn.eps_inf + pref * zmat.T @ np.linalg.pinv(phi, rcond=1e-10) @ zmat
    dnorm = disp / np.linalg.norm(disp, axis=0, keepdims=True)
    counts: Dict[str, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    return GammaDielectricAnalysis(
        freqs_cm1=freqs,
        freqs_cm1_without_asr=_w2_to_cm1(w2_raw),
        irreps=labels,
        ir_active=ir_act,
        raman_active=raman_act,
        acoustic=acoustic,
        eigvecs_mass_weighted=u,
        displacements=dnorm.T.reshape(3 * nat, nat, 3),
        polarity=polarity,
        ir_strength_e2_per_amu=np.sum(polarity ** 2, axis=1) * AMU_RY,
        mode_delta_eps=delta,
        eps_inf=np.array(dyn.eps_inf, dtype=np.float64),
        eps0=eps0,
        eps0_pinv=eps0_pinv,
        zstar_asr=z,
        zstar_asr_correction=float(np.max(np.abs(np.mean(dyn.zstar, axis=0)))),
        irrep_counts=counts,
        factor_group_order=order_g,
        warnings=warnings,
    )


# ============================================================================
# 3. Field-induced displacements and capacitance
# ============================================================================


def field_induced_displacements(dyn: QEGammaDynamicalMatrix) -> np.ndarray:
    """Static ionic displacements per unit macroscopic field, `u = Phi^+ Z*^T e E`: (nat, 3 disp, 3 field) [A per MV/m]."""
    if dyn.zstar is None:
        raise ValueError("the fildyn has no effective charges")
    phi, z = impose_gamma_acoustic_sum_rule(dyn.force_constants, dyn.zstar)
    assert z is not None
    w_phi = np.linalg.eigvalsh(0.5 * (phi + phi.T))
    if float(np.min(w_phi)) < -1.0e-6:
        import warnings as _warnings

        _warnings.warn(
            f"Dynamical matrix has unstable (negative-curvature) modes (min eigenvalue {float(np.min(w_phi)):.2e} Ry/bohr^2); "
            "static pseudoinverse displacements include unstable directions.",
            RuntimeWarning,
            stacklevel=2,
        )
    nat = dyn.nat
    zmat = np.zeros((3 * nat, 3))
    for k in range(nat):
        zmat[3 * k : 3 * k + 3, :] = z[k].T
    phi_si = phi * RY_J / (BOHR_A * 1e-10) ** 2
    u = np.linalg.pinv(phi_si, rcond=1e-10) @ (zmat * E_CHARGE_C)  # m per V/m
    return (u * 1e10 * 1e6).reshape(nat, 3, 3)


def lattice_dielectric_from_displacements(dyn: QEGammaDynamicalMatrix, dudE_A_per_MVm: np.ndarray | None = None) -> np.ndarray:
    """`eps_0 - eps_inf` rebuilt from the polarization of the field-induced displacements."""
    dudE = field_induced_displacements(dyn) if dudE_A_per_MVm is None else np.asarray(dudE_A_per_MVm)
    _, z = impose_gamma_acoustic_sum_rule(dyn.force_constants, dyn.zstar)
    p = np.einsum("kab,kbc->ac", z, dudE)  # e A per (MV/m) per cell
    vol_m3 = dyn.volume_bohr3 * (BOHR_A * 1e-10) ** 3
    return p * E_CHARGE_C * 1e-10 / 1e6 / (vol_m3 * EPS_VAC)


def capacitance_relative_change(
    delta_eps: np.ndarray, eps_background: np.ndarray, directions: Sequence[Sequence[float]] | np.ndarray | None = None
) -> np.ndarray:
    """`dC/C = n.d_eps.n / n.eps.n` for electrode-field directions `n` (default the Cartesian axes); same units as `delta_eps`."""
    dirs = np.eye(3) if directions is None else np.asarray(directions, dtype=float).reshape(-1, 3)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    num = np.einsum("...ab,na,nb->...n", np.asarray(delta_eps, dtype=float), dirs, dirs)
    den = np.einsum("ab,na,nb->n", np.asarray(eps_background, dtype=float), dirs, dirs)
    return num / den


def dielectric_principal_axes(eps: np.ndarray) -> Dict[str, Any]:
    """Principal values (ascending) and axes (columns) of the symmetric part of a dielectric tensor."""
    s = 0.5 * (np.asarray(eps, dtype=float) + np.asarray(eps, dtype=float).T)
    w, v = np.linalg.eigh(s)
    return {"principal_values": w, "principal_axes": v}
