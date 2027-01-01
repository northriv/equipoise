# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Two-Site Cluster Downfolding & Configurable Microscopic-to-Lattice Pipeline (`equipoise.downfolding`)
====================================================================================================

Implements Stage 3 (`exchange`) and Stage 4 (`lattice` bridge) of Equipoise's staged
downfolding architecture in pure Python + NumPy:

1. **Non-Perturbative 2-Site Cluster ED + Löwdin Canonical Downfolding (`method="exact_lowdin"`)**:
   - Solves the exact 2-ion Fock-space Hamiltonian `H_12 = H_ion^(1) + H_ion^(2) + H_hop`
     (using dense `np.linalg.eigh` for `dim <= 600` such as `t2g^5 - t2g^5` `dim = 66` or
     `d^9 - d^9` `dim = 190`, and vectorized-bitmask sparse Block Krylov Lanczos initialized
     from the exact reference product space `V_0 = V_1 otimes V_2` for `600 < dim <= 50,000`
     such as `d^8 - d^8` `Ni2+` `dim = 4,845`).
   - Projects the lowest `d_1 * d_2` exact eigenstates `Psi_low` onto the gauge-fixed
     single-ion tensor-product reference `V_0 = V_1 otimes V_2` via overlap SVD
     `S = V_0^dag Psi_low = U_S Sigma_S W_S^dag`, forming the symmetric Löwdin canonical
     unitary `U_eff = U_S W_S^dag` and Hermitian effective bond Hamiltonian
     `H_eff^(12) = U_eff diag(E_low) U_eff^dag` (preserving point-group and time-reversal
     symmetries while matching the exact 2-site low-energy spectrum to machine precision).
   - Transforms bond observables via the dressed isometry `V_dressed = Psi_low U_eff^dag`
     and records `leakage_weight = 1 - ||S||_F^2 / (d_1 d_2)`, `min_singular_value = min(Sigma_S)`,
     and cluster excitation gap `Delta_gap = E_{d_1 d_2} - E_{d_1 d_2 - 1}` in a
     `ProjectionCertificate` (raising `ProjectionRefusalError` on charge-transfer/excitonic
     level crossings or excessive subspace leakage).

2. **Exact Full-Multiplet 2nd-Order Schrieffer-Wolff Resolvent (`method="second_order_sw"`)**:
   - Evaluates the exact 2nd-order Kato-Bloch-Schrieffer-Wolff superexchange resolvent over
     all exact single-ion eigenstates of the charge-transfer configurations
     `d^{n_1 + 1} otimes d^{n_2 - 1}` and `d^{n_1 - 1} otimes d^{n_2 + 1}` (`dim <= 252` each,
     solving full 5-orbital `d^5 - d^5` [`dim_2site = 184,756`] in `< 15 ms` with full `10Dq`,
     trigonal/tetragonal CEF, SOC `zeta`, and `SO(3)` Slater-Condon multiplets).
   - Serves both as an automatic `O(t^4 / U^3)` perturbative cross-check on `exact_lowdin`
     and as a fast controlled fallback when `dim_2site > max_exact_2site_dim`.

3. **Exchange Tensor Decomposition & Bond Geometry Presets**:
   - Separates partial-trace 1-body ZFS shifts from 2-body spin-spin interaction `H_int^(12)`,
     extracting the `3 x 3` bilinear exchange matrix `J_{ab}` (`sum_{a,b} J_{ab} S_1^a S_2^b`),
     Kitaev-Heisenberg-Gamma-Gamma' parameters `(J, K, Gamma, Gamma')` along bond axis
     `gamma in {'x', 'y', 'z'}`, antisymmetric Dzyaloshinskii-Moriya vector `D_DM`, and (for
     `S_eff >= 1` such as `d^8` `Ni2+`) biquadratic exchange `J_bq (S_1 . S_2)^2` (`beta_bq`).
   - Built-in octahedral hopping presets: `"edge_90"` (`angle=90`, Rau-Lee-Kee `t1, t2, t3, t4`
     cycled to `x, y, z` bonds) and `"corner_180"` (`angle=180`, `t_pi` on active `t_2g` pi
     orbitals and `t_sigma` on active `e_g` sigma orbitals rotated along `x, y, z`), plus
     analytical `rau_lee_kee_perturbative_jkgamma` reference formulas.

4. **Declarative Staged Pipeline (`run_downfolding_pipeline`)**:
   - Chains `single_ion -> project -> exchange -> lattice`, automatically wiring `meV`
     couplings, anisotropic `g`-tensors, `mu_B` in `meV / T`, and Tesla magnetic fields into
     `SpinModelSpec` (`jkgamma_j3`, `kitaev_heisenberg`, `kitaev_honeycomb`,
     `heisenberg_xyz_chain`, `spin1_haldane_chain`) and mapping solved lattice observables
     back through `OperatorDictionary` (including discarded-multiplet Van Vleck magnetization
     `chi_VV B`) into experimental units (`meV`, `K`, `GHz`, `mu_B / ion`, `emu / mol`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import functools
from itertools import combinations
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .ftlm import FTLMResult, run_ftlm_thermodynamics
from .jkgamma import CRYST_TO_CUBIC_MATRIX, uniaxial_g_tensor_cubic
from .lab import SpinModelSpec, _DefaultFloat, run_experiment
from .metts import METTSResult, run_metts_thermodynamics
from .purification import PurificationResult, run_purification_thermodynamics
from .thermo_dynamics import FiniteTDynamicsResult, run_finite_t_spin_dynamics
from .resonance import (
    ESRProbe,
    NMRProbe,
    ODMRProbe,
    knight_shift_from_susceptibility,
    point_dipole_field_tensor_T_per_muB,
)
from .single_ion import (
    ProjectedMultipletResult,
    ProjectionCertificate,
    ProjectionRefusalError,
    SingleIonResult,
    SingleIonSpec,
    StageKind,
    TransitionMetalIonCEF,
    _fermion_annihilate_sign_and_state,
    _fermion_create_sign_and_state,
    project_low_energy_multiplet,
    solve_single_ion,
    spin_matrices,
)
from .units import (
    CHI_ION_MEV_TO_EMU_PER_MOL,
    MEV_TO_GHZ,
    MEV_TO_K,
    MU_B_PER_ION_TO_EMU_PER_MOL,
    MUB_MEV_PER_T,
    energy_to_mev,
)


# ============================================================================
# 1. Analytical Perturbative Reference & Octahedral Hopping Presets
# ============================================================================


def rau_lee_kee_perturbative_jkgamma(
    *,
    t1: float = 0.0,
    t2: float = 0.0,
    t3: float = 0.0,
    t4: float = 0.0,
    U: float,
    J_hund: float,
) -> Dict[str, float]:
    """
    Closed-form 2nd-order atomic `j_eff = 1/2` superexchange couplings `(J, K, Gamma, Gamma')`
    on an ideal `90`-degree edge-sharing `t2g^5` `Z`-bond [Jackeli & Khaliullin, PRL 102, 017205
    (2009); Rau, Lee & Kee, PRL 112, 077204 (2014), Eq. (4); Winter et al., PRB 93, 214431 (2016),
    Eq. (8)]:

        T_z = [[t1, t2, t4],
               [t2, t1, t4],
               [t4, t4, t3]]   in {d_yz, d_zx, d_xy}.

    Note on applicability:
      This analytical formula assumes the strict atomic `j_eff = 1/2` hierarchy `t << zeta_soc << J_H, U`
      (ignoring spin-orbit splitting `(3/2) zeta_soc` inside the `d^4` / `t2g^4` intermediate
      charge-transfer denominators). At realistic `4d/5d` spin-orbit strengths (`zeta_soc ~ 150-400 meV`),
      use `downfold_two_site_exchange`, which retains the exact `d^{n+-1}` spin-orbit + CEF multiplet
      energies non-perturbatively.
    """
    u_f = float(U)
    jh = float(J_hund)
    if u_f - 3.0 * jh <= 0.0 or u_f - jh <= 0.0 or u_f + 2.0 * jh <= 0.0:
        raise ValueError(
            f"Kanamori denominators must be positive (U - 3 J_H > 0); got U={u_f}, J_H={jh}"
        )
    inv_t1 = 1.0 / (u_f - 3.0 * jh)  # ^3T_1 triplet
    inv_s1 = 1.0 / (u_f - jh)  # ^1T_2, ^1E singlets
    inv_a1 = 1.0 / (u_f + 2.0 * jh)  # ^1A_1 singlet
    eta_1 = inv_t1 - inv_s1  # 2 J_H / ((U - 3 J_H)(U - J_H))

    j_rlk = (4.0 / 27.0) * (
        6.0 * t1 * (t1 + 2.0 * t3) * inv_t1
        + 2.0 * ((t1 - t3) ** 2) * inv_s1
        + ((2.0 * t1 + t3) ** 2) * inv_a1
    ) - (4.0 / 3.0) * eta_1 * (t4 * t4)
    k_rlk = -(4.0 / 9.0) * eta_1 * (3.0 * (t2 * t2 - t4 * t4) - (t1 - t3) ** 2)
    gamma_rlk = (8.0 / 9.0) * eta_1 * (t2 * (t1 - t3) + 1.5 * t4 * t4)
    gammap_rlk = (4.0 / 9.0) * eta_1 * (t4 * (3.0 * t2 + t3 - t1))
    return {
        "J_meV": float(j_rlk),
        "K_meV": float(k_rlk),
        "Gamma_meV": float(gamma_rlk),
        "Gamma_prime_meV": float(gammap_rlk),
    }


def build_octahedral_hopping_matrix(
    bond_spec: Mapping[str, Any],
    *,
    n_orb: int,
    default_axis: str = "z",
    energy_unit: str = "meV",
) -> Tuple[np.ndarray, str]:
    """
    Constructs the `n_orb x n_orb` (`n_orb in {3, 5}`) inter-site orbital hopping matrix `T`
    [in `meV`, for `H_hop = -sum_{a,b,s} (T_{ab} c^+_{1,a,s} c_{2,b,s} + h.c.)`] and canonical
    bond axis `axis in {'x', 'y', 'z'}` from a declarative bond dictionary.

    `energy_unit` specifies the **input** unit of hopping amplitudes in `bond_spec`
    (`"matrix"`, `"t"`, `"t1".."t4"`, `"t_pi"`, `"t_sigma"`, `"t_eg"`), and is ignored for
    `"corundum_sk"` and `"wannier_tb"` (which construct hopping directly in `meV`).
    The returned matrix `T` is always in `meV`.

    Supported formats in `bond_spec`:
      1. Explicit matrix: `{"matrix": [[...]], "axis": "z"}`
      2. Corundum / CIF Slater-Koster `d-p-d` + direct `d-d` pair geometry (`F8`):
         `{"geometry": "corundum_sk", "shell_index": 1, "pressure_GPa": 0.0, ...}`
      3. Wannier90 `*_hr.dat` (`WannierTightBinding`) block (`F8`):
         `{"wannier_tb": tb, "R": (0, 0, 0), "site1_orbitals": [...], "site2_orbitals": [...]}`
      4. `90`-degree edge-sharing octahedra (`"geometry": "edge_90"` or `"angle": 90`):
         Rau-Lee-Kee parameters `t2` (or `t`, oxygen `d-p-d` pi hopping), `t1`, `t3`, `t4`
         on `{d_yz, d_zx, d_xy}`, cyclically permuted for `axis in {"x", "y", "z"}` (plus
         optional `t_eg` direct `e_g` overlap when `n_orb == 5`).
      5. `180`-degree corner-sharing octahedra (`"geometry": "corner_180"` or `"angle": 180`):
         `t_pi` (or `t` when `n_orb == 3`) on the two active `t_2g` pi-orbitals and `t_sigma`
         (or `t` when `n_orb == 5` and `t_pi` is omitted, or explicit `t_sigma`) on the active
         axial `e_g` sigma-orbital (`d_{3z^2-r^2}` for `z`, `(+-sqrt(3)/2 d_{x^2-y^2} - 1/2 d_{3z^2-r^2})`
         for `x` / `y`!).
    """
    if "axis" in bond_spec and bond_spec["axis"] is not None:
        axis = str(bond_spec["axis"]).strip().lower()
        if axis not in ("x", "y", "z"):
            raise ValueError(
                f"Unsupported octahedral bond axis {bond_spec['axis']!r}; expected 'x', 'y', or 'z'."
            )
    else:
        axis = str(default_axis).strip().lower()
        if axis not in ("x", "y", "z"):
            axis = "z"
    scale = energy_to_mev(1.0, str(bond_spec.get("energy_unit", energy_unit)))

    if "matrix" in bond_spec and bond_spec["matrix"] is not None:
        amp_conflict = [
            k for k in ("t", "t1", "t2", "t3", "t4", "t_eg", "t_pi", "t_sigma", "t_t2g")
            if k in bond_spec and bond_spec[k] is not None
        ]
        if amp_conflict:
            raise ValueError(
                f"Contradictory bond_spec: explicit 'matrix' cannot be combined with template amplitude(s) {amp_conflict}."
            )
        mat = np.asarray(bond_spec["matrix"], dtype=np.complex128) * scale
        if mat.shape != (n_orb, n_orb):
            raise ValueError(
                f"Explicit bond hopping matrix shape {mat.shape} does not match n_orb = {n_orb}."
            )
        if not np.all(np.isfinite(mat)):
            raise ValueError("Explicit bond hopping 'matrix' contains non-finite (NaN/Inf) entries.")
        return mat, axis

    if "wannier_tb" in bond_spec or "wannier_hr_text" in bond_spec:
        mat_w = extract_wannier_pair_hopping_matrix(bond_spec, n_orb=n_orb)
        return mat_w, axis

    geom_chk = str(bond_spec.get("geometry", "")).strip().lower()
    if geom_chk in ("corundum", "corundum_sk", "cif_sk", "slater_koster") or (
        "shell_index" in bond_spec and ("cif" in bond_spec or "structure" in bond_spec or not geom_chk)
    ):
        valid_cor_keys = {
            "geometry", "axis", "energy_unit", "structure", "cif", "shell_index",
            "center_element", "anion_element", "pressure_GPa", "anion_bond_cutoff_A",
            "V_pds_eV", "V_pdp_eV", "delta_pd_eV", "V_dds_eV", "V_ddp_eV", "V_ddd_eV",
            "r0_pd_A", "r0_dd_A",
        }
        unk_cor = sorted(set(bond_spec.keys()) - valid_cor_keys)
        if unk_cor:
            raise ValueError(
                f"Unknown key(s) in corundum/CIF Slater-Koster bond_spec: {unk_cor}; "
                f"supported keys: {sorted(valid_cor_keys)}."
            )
        sk_info = build_corundum_pair_hopping_matrix(
            structure_or_cif=bond_spec.get("structure", bond_spec.get("cif", "corundum")),
            shell_index=int(bond_spec.get("shell_index", 1)),
            center_element=str(bond_spec.get("center_element", "Al")),
            anion_element=str(bond_spec.get("anion_element", "O")),
            pressure_GPa=float(bond_spec.get("pressure_GPa", 0.0)),
            n_orb=n_orb,
            V_pds_eV=float(bond_spec.get("V_pds_eV", -1.85)),
            V_pdp_eV=float(bond_spec.get("V_pdp_eV", 0.95)),
            delta_pd_eV=float(bond_spec.get("delta_pd_eV", 5.5)),
            V_dds_eV=float(bond_spec.get("V_dds_eV", -0.55)),
            V_ddp_eV=float(bond_spec.get("V_ddp_eV", 0.30)),
            V_ddd_eV=float(bond_spec.get("V_ddd_eV", -0.06)),
            r0_pd_A=float(bond_spec.get("r0_pd_A", 1.91)),
            r0_dd_A=float(bond_spec.get("r0_dd_A", 2.654)),
            anion_bond_cutoff_A=float(bond_spec.get("anion_bond_cutoff_A", 2.25)),
        )
        return np.asarray(sk_info["hopping_matrix_meV"], dtype=np.complex128), axis

    # Also allow `t` to be passed directly as a nested 2D list/matrix (matching YAML `t: [[...]]`)
    t_raw = bond_spec.get("t")
    if isinstance(t_raw, (list, tuple, np.ndarray)) and len(t_raw) == n_orb:
        mat = np.asarray(t_raw, dtype=np.complex128) * scale
        if mat.shape == (n_orb, n_orb):
            return mat, axis

    # Validate analytic octahedral bond_spec keys, geometry, and angle
    valid_oct_keys = {
        "axis", "energy_unit", "geometry", "angle",
        "t", "t1", "t2", "t3", "t4", "t_eg", "t_pi", "t_sigma", "t_t2g",
    }
    unk_bk = sorted(set(bond_spec.keys()) - valid_oct_keys)
    if unk_bk:
        raise ValueError(
            f"Unknown key(s) in octahedral bond_spec: {unk_bk}; supported keys: {sorted(valid_oct_keys)}."
        )

    geom = str(bond_spec.get("geometry", "")).strip().lower()
    valid_oct_geoms = {"", "edge_90", "edge", "edge_sharing", "90", "corner_180", "corner", "corner_sharing", "180"}
    if geom not in valid_oct_geoms:
        raise ValueError(
            f"Unsupported octahedral bond geometry {bond_spec.get('geometry')!r}; "
            "expected 'edge_90'/'edge_sharing', 'corner_180'/'corner_sharing', or 'corundum_sk'."
        )
    if "angle" in bond_spec and bond_spec["angle"] is not None:
        angle = float(bond_spec["angle"])
        if not math.isfinite(angle):
            raise ValueError(f"Octahedral bond angle must be finite, got {bond_spec['angle']!r}.")
        if abs(angle - 90.0) >= 15.0 and abs(angle - 180.0) >= 15.0:
            raise ValueError(
                f"Unsupported octahedral bond angle {angle} deg; analytic templates only support ~90 deg "
                "(edge-sharing) and ~180 deg (corner-sharing). Use 'corundum_sk' or an explicit 'matrix' for general angles."
            )
        if geom:
            geom_is_90 = geom in ("edge_90", "edge", "edge_sharing", "90")
            geom_is_180 = geom in ("corner_180", "corner", "corner_sharing", "180")
            if (geom_is_90 and abs(angle - 90.0) >= 15.0) or (geom_is_180 and abs(angle - 180.0) >= 15.0):
                raise ValueError(
                    f"Contradictory octahedral bond_spec: geometry={bond_spec.get('geometry')!r} conflicts with angle={angle} deg."
                )
    else:
        angle = 90.0 if ("180" not in geom and "corner" not in geom) else 180.0
    is_180 = ("180" in geom) or ("corner" in geom) or (abs(angle - 180.0) < 15.0)

    all_amp_keys = ("t", "t1", "t2", "t3", "t4", "t_eg", "t_pi", "t_sigma", "t_t2g")
    present_amp_keys = [k for k in all_amp_keys if k in bond_spec and bond_spec[k] is not None]
    if not present_amp_keys:
        raise ValueError(
            "Octahedral bond_spec must specify at least one hopping amplitude "
            "(e.g., 't2'/'t'/'t1'..'t4' for edge_90, or 't_pi'/'t_sigma'/'t' for corner_180)."
        )
    for ak in present_amp_keys:
        val_a = float(bond_spec[ak])
        if not math.isfinite(val_a):
            raise ValueError(f"Hopping amplitude {ak!r} must be finite, got {bond_spec[ak]!r}.")

    unused_keys = (
        ("t1", "t2", "t3", "t4") + (("t_sigma", "t_eg") if n_orb == 3 else ())
        if is_180
        else ("t_pi", "t_sigma", "t_t2g") + (("t_eg",) if n_orb == 3 else ())
    )
    for uk in unused_keys:
        if uk in bond_spec and bond_spec[uk] is not None and abs(float(bond_spec[uk])) > 0.0:
            geom_desc = "180-degree corner-sharing" if is_180 else "90-degree edge-sharing"
            raise ValueError(
                f"Hopping amplitude {uk!r}={bond_spec[uk]!r} is not used by {geom_desc} octahedral geometry (n_orb={n_orb})."
            )

    if not is_180:
        if "t" in bond_spec and bond_spec["t"] is not None and "t2" in bond_spec and bond_spec["t2"] is not None:
            raise ValueError(
                f"Contradictory 90-degree edge-sharing bond_spec: both 't'={bond_spec['t']!r} and "
                f"'t2'={bond_spec['t2']!r} refer to the same oxygen-pi hopping amplitude."
            )
    else:
        for k_a, k_b in (("t", "t_pi"), ("t", "t_t2g"), ("t_pi", "t_t2g")):
            if (
                k_a in bond_spec and bond_spec[k_a] is not None
                and k_b in bond_spec and bond_spec[k_b] is not None
            ):
                raise ValueError(
                    f"Contradictory 180-degree corner-sharing bond_spec: both {k_a!r} and {k_b!r} are set."
                )

    t_mat = np.zeros((n_orb, n_orb), dtype=np.complex128)
    # Cyclic index permutation mapping z-bond {0:yz, 1:zx, 2:xy} -> x-bond {1:zx, 2:xy, 0:yz} or y-bond {2:xy, 0:yz, 1:zx}
    # Wait: verify! On a z-bond (gamma=2 -> xy), active oxygen-pi pair is (yz=0, zx=1) and third orbital is xy=2!
    # On an x-bond (gamma=0 -> yz), active oxygen-pi pair in yz-plane is (zx=1, xy=2) and third orbital is yz=0!
    # On a y-bond (gamma=1 -> zx), active oxygen-pi pair in zx-plane is (xy=2, yz=0) and third orbital is zx=1!
    if axis == "z":
        idx_a, idx_b, idx_c = 0, 1, 2
    elif axis == "x":
        idx_a, idx_b, idx_c = 1, 2, 0
    else:  # "y"
        idx_a, idx_b, idx_c = 2, 0, 1

    t_scalar = float(t_raw) * scale if isinstance(t_raw, (int, float)) else None

    if not is_180:
        # 90-degree edge-sharing bond
        t2 = (
            float(bond_spec["t2"]) * scale
            if "t2" in bond_spec
            else (t_scalar if t_scalar is not None else 0.0)
        )
        t1 = float(bond_spec.get("t1", 0.0)) * scale
        t3 = float(bond_spec.get("t3", 0.0)) * scale
        t4 = float(bond_spec.get("t4", 0.0)) * scale

        t_mat[idx_a, idx_a] = t1
        t_mat[idx_b, idx_b] = t1
        t_mat[idx_a, idx_b] = t2
        t_mat[idx_b, idx_a] = t2
        t_mat[idx_c, idx_c] = t3
        t_mat[idx_a, idx_c] = t4
        t_mat[idx_c, idx_a] = t4
        t_mat[idx_b, idx_c] = t4
        t_mat[idx_c, idx_b] = t4

        if n_orb == 5 and "t_eg" in bond_spec:
            teg = float(bond_spec["t_eg"]) * scale
            t_mat[3, 3] = teg
            t_mat[4, 4] = teg
    else:
        # 180-degree corner-sharing bond along cubic axis `axis`
        if "t_pi" in bond_spec:
            t_pi = float(bond_spec["t_pi"]) * scale
        elif n_orb == 3 and t_scalar is not None:
            t_pi = t_scalar
        else:
            t_pi = float(bond_spec.get("t_t2g", t_scalar if (t_scalar is not None and "t_sigma" in bond_spec) else (t_scalar or 0.0))) * (1.0 if t_scalar is not None else scale)
            # Clean explicit branching for t_pi vs t_sigma when n_orb == 5:
        if (
            n_orb == 5
            and "t_sigma" in bond_spec
            and bond_spec["t_sigma"] is not None
            and "t_eg" in bond_spec
            and bond_spec["t_eg"] is not None
            and abs(float(bond_spec["t_sigma"]) - float(bond_spec["t_eg"])) > 1.0e-12
        ):
            raise ValueError(
                f"Conflicting 't_sigma'={bond_spec['t_sigma']!r} and 't_eg'={bond_spec['t_eg']!r} "
                "on 180-degree corner-sharing octahedral bond."
            )
        if "t_pi" in bond_spec:
            t_pi = float(bond_spec["t_pi"]) * scale
        elif "t_sigma" in bond_spec or (n_orb == 5 and "t_eg" in bond_spec):
            t_pi = float(bond_spec.get("t_t2g", 0.0)) * scale
        else:
            t_pi = t_scalar if t_scalar is not None else 0.0

        t_mat[idx_a, idx_a] = t_pi
        t_mat[idx_b, idx_b] = t_pi

        if n_orb == 5:
            if "t_sigma" in bond_spec:
                t_sig = float(bond_spec["t_sigma"]) * scale
            elif "t_eg" in bond_spec:
                t_sig = float(bond_spec["t_eg"]) * scale
            elif "t_pi" not in bond_spec and t_scalar is not None:
                # Default for 5-orbital corner_180 with bare `t`: include e_g sigma hopping t_sigma = t
                # (and t_pi = 0 unless t_pi also specified, or if t_pi was set above keep standard p-d ratio?
                # Better: if user passes bare `t` on 5-orbital d^8/d^9, active e_g sigma orbital gets `t` AND t2g gets `-0.5 * t` or `0`?
                # Keep uncoupled & transparent: bare `t` sets BOTH t_pi = t (if t_sigma absent) or let explicit `t_sigma` / `t_pi` control each;
                # for bare `t` on 5-orbital, setting t_sigma = t and t_pi = 0 when n_elec >= 8 would surprise d^1!
                # Cleanest rule: bare `t` sets t_pi = t on 3-orbital t2g; on 5-orbital d^n, bare `t` sets t_pi = t AND t_sigma = t unless overridden!)
                t_sig = t_scalar
            else:
                t_sig = 0.0

            if abs(t_sig) > 1e-15:
                # Active axial e_g orbital |e_sigma(axis)> in {3: d_{x^2-y^2}, 4: d_{3z^2-r^2}}:
                #   z-axis: |3z^2 - r^2> = (0, 1)
                #   x-axis: |3x^2 - r^2> = (+sqrt(3)/2 |x^2-y^2> - 1/2 |3z^2-r^2>)
                #   y-axis: |3y^2 - r^2> = (-sqrt(3)/2 |x^2-y^2> - 1/2 |3z^2-r^2>)
                if axis == "z":
                    v_eg = np.array([0.0, 1.0], dtype=np.float64)
                elif axis == "x":
                    v_eg = np.array([0.5 * math.sqrt(3.0), -0.5], dtype=np.float64)
                else:
                    v_eg = np.array([-0.5 * math.sqrt(3.0), -0.5], dtype=np.float64)
                t_mat[3:5, 3:5] += t_sig * np.outer(v_eg, v_eg)

    return t_mat, axis


# ============================================================================
# 2. Vectorized 2-Site Fock Hamiltonian & Block Krylov / Exact SW Solvers
# ============================================================================


@functools.lru_cache(maxsize=2)
def _popcount_parity_lut(max_bits: int) -> np.ndarray:
    """Returns `int8` LUT of `popcount(x) & 1` for `0 <= x < (1 << max_bits)` (`max_bits <= 20`)."""
    size = 1 << int(max_bits)
    lut = np.zeros(size, dtype=np.int8)
    for b in range(int(max_bits)):
        step = 1 << b
        lut[step : 2 * step] = lut[:step] ^ 1
    return lut


def _build_two_site_sparse_coo(
    m1: TransitionMetalIonCEF,
    m2: TransitionMetalIonCEF,
    t_orb_meV: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs the exact 2-site Fock basis `states` (`uint32`, length `D2`) and deduplicated
    sparse matrix `(rows, cols, vals)` for `H_12 = H_ion^(1) + H_ion^(2) + H_hop` using
    vectorized NumPy bitwise operations (`< 25 ms` even for `d^8 - d^8`, `D2 = 4,845`).
    """
    if m1.n_orb != m2.n_orb:
        raise ValueError(f"Mismatched orbital counts on 2-site bond: {m1.n_orb} vs {m2.n_orb}")
    n_o = m1.n_orb
    m_modes = 2 * n_o
    tot_modes = 2 * m_modes
    tot_elec = m1.n_elec + m2.n_elec

    states_list = [sum(1 << b for b in comb) for comb in combinations(range(tot_modes), tot_elec)]
    states_list.sort()
    states = np.asarray(states_list, dtype=np.int32)
    d2 = int(states.size)

    idx_lut = np.full(1 << tot_modes, -1, dtype=np.int32)
    idx_lut[states] = np.arange(d2, dtype=np.int32)
    par_lut = _popcount_parity_lut(tot_modes)

    row_chunks: List[np.ndarray] = []
    col_chunks: List[np.ndarray] = []
    val_chunks: List[np.ndarray] = []
    diag_accum = np.zeros(d2, dtype=np.complex128)
    all_cols = np.arange(d2, dtype=np.int32)

    def _add_one_body(p: int, q: int, coeff: complex) -> None:
        if abs(coeff) <= 1.0e-15:
            return
        bit_q = 1 << q
        if p == q:
            occ = (states & bit_q) != 0
            diag_accum[occ] += coeff
            return
        bit_p = 1 << p
        mask_active = ((states & bit_q) != 0) & ((states & bit_p) == 0)
        cols = all_cols[mask_active]
        if cols.size == 0:
            return
        st_sub = states[mask_active]
        # Fermion sign of c^+_p c_q |st>: parity of occupied bits strictly between min(p, q) and max(p, q)
        lo, hi = (p, q) if p < q else (q, p)
        between_mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
        par = par_lut[st_sub & between_mask]
        signs = np.where(par == 1, -1.0, 1.0)
        new_st = (st_sub ^ bit_q) | bit_p
        rows = idx_lut[new_st]
        row_chunks.append(rows)
        col_chunks.append(cols)
        val_chunks.append(signs * coeff)

    def _add_two_body_site(off: int, v_orb: np.ndarray) -> None:
        for a in range(n_o):
            for b in range(n_o):
                for c in range(n_o):
                    for d in range(n_o):
                        vv = float(v_orb[a, b, c, d])
                        if abs(vv) <= 1.0e-15:
                            continue
                        for s1 in (0, 1):
                            p = off + 2 * a + s1
                            r = off + 2 * c + s1
                            for s2 in (0, 1):
                                q = off + 2 * b + s2
                                u = off + 2 * d + s2
                                if p == q or r == u:
                                    continue
                                coeff = 0.5 * vv
                                bit_r = 1 << r
                                bit_u = 1 << u
                                bit_p = 1 << p
                                bit_q = 1 << q
                                # Diagonal terms: {p, q} == {r, u}
                                if p == r and q == u:
                                    # c^+_p c^+_q c_q c_p = n_p n_q (+1)
                                    occ = ((states & bit_r) != 0) & ((states & bit_u) != 0)
                                    diag_accum[occ] += coeff
                                    continue
                                if p == u and q == r:
                                    # c^+_p c^+_q c_p c_q = -n_p n_q (-1)
                                    occ = ((states & bit_r) != 0) & ((states & bit_u) != 0)
                                    diag_accum[occ] -= coeff
                                    continue
                                # General off-diagonal 2-body move: apply c_r, c_u, c^+_q, c^+_p sequentially on valid states
                                has_ru = ((states & bit_r) != 0) & ((states & bit_u) != 0)
                                st_after_ru = states & ~(bit_r | bit_u)
                                can_pq = ((st_after_ru & bit_p) == 0) & ((st_after_ru & bit_q) == 0)
                                mask_ok = has_ru & can_pq
                                cols = all_cols[mask_ok]
                                if cols.size == 0:
                                    continue
                                st0 = states[mask_ok]
                                par_r = par_lut[st0 & (bit_r - 1)]
                                st1 = st0 ^ bit_r
                                par_u = par_lut[st1 & (bit_u - 1)]
                                st2 = st1 ^ bit_u
                                par_q = par_lut[st2 & (bit_q - 1)]
                                st3 = st2 | bit_q
                                par_p = par_lut[st3 & (bit_p - 1)]
                                st4 = st3 | bit_p
                                tot_par = par_r ^ par_u ^ par_q ^ par_p
                                signs = np.where(tot_par == 1, -1.0, 1.0)
                                row_chunks.append(idx_lut[st4])
                                col_chunks.append(cols)
                                val_chunks.append(signs * coeff)

    # Site 1 (offset 0) and Site 2 (offset m_modes)
    for off, mod in ((0, m1), (m_modes, m2)):
        h1 = mod.h1_spin_orbital_meV
        for p in range(m_modes):
            for q in range(m_modes):
                if abs(h1[p, q]) > 1.0e-15:
                    _add_one_body(off + p, off + q, complex(h1[p, q]))
        if np.any(np.abs(mod.v2_orb_meV) > 1.0e-15):
            _add_two_body_site(off, mod.v2_orb_meV)

    # Inter-site hopping: H_hop = -sum_{a,b,s} (T[a,b] c^+_{1,a,s} c_{2,b,s} + T[a,b]^* c^+_{2,b,s} c_{1,a,s})
    t_so = (
        np.asarray(t_orb_meV, dtype=np.complex128)
        if np.asarray(t_orb_meV).shape == (m_modes, m_modes)
        else np.kron(np.asarray(t_orb_meV, dtype=np.complex128), np.eye(2, dtype=np.complex128))
    )
    for p1 in range(m_modes):
        for p2 in range(m_modes):
            t_val = complex(t_so[p1, p2])
            if abs(t_val) <= 1.0e-15:
                continue
            _add_one_body(p1, m_modes + p2, -t_val)
            _add_one_body(m_modes + p2, p1, -np.conj(t_val))

    row_chunks.append(all_cols)
    col_chunks.append(all_cols)
    val_chunks.append(diag_accum)

    rows_all = np.concatenate(row_chunks)
    cols_all = np.concatenate(col_chunks)
    vals_all = np.concatenate(val_chunks)
    return states, idx_lut, rows_all, cols_all, vals_all


def _block_krylov_lowest_eigenpairs(
    dim: int,
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    v0_init: np.ndarray,
    n_eig: int,
    *,
    n_extra_rand: int = 3,
    max_block_steps: int = 18,
    tol: float = 1.0e-11,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Finds the lowest `n_eig` eigenpairs of sparse Hermitian `H` (`dim x dim`) using
    full-reorthogonalized Block Krylov / Block Lanczos seeded with `[V_0, random_probe]`
    so degenerate spin multiplets are resolved simultaneously without missing multiplicity.
    """
    # Center diagonal by mean diagonal for numerical precision
    diag_mask = rows == cols
    mean_d = float(np.sum(np.real(vals[diag_mask]))) / float(max(1, dim))
    vals_c = vals.copy()
    vals_c[diag_mask] -= mean_d

    def _matvec_block(x_blk: np.ndarray) -> np.ndarray:
        # x_blk shape: (dim, b)
        out = np.zeros_like(x_blk, dtype=np.complex128)
        np.add.at(out, rows, vals_c[:, None] * x_blk[cols])
        return out

    rng = np.random.default_rng(seed)
    r_extra = rng.standard_normal((dim, n_extra_rand)) + 1j * rng.standard_normal(
        (dim, n_extra_rand)
    )
    seed_blk = np.hstack([v0_init, r_extra])
    q_basis, _ = np.linalg.qr(seed_blk)
    b_width = q_basis.shape[1]

    basis_blocks: List[np.ndarray] = [q_basis]
    hq_blocks: List[np.ndarray] = []
    q_all = q_basis

    w_best = np.zeros(n_eig, dtype=np.float64)
    v_best = q_all[:, :n_eig]

    for step in range(max_block_steps):
        cur_q = basis_blocks[-1]
        hq = _matvec_block(cur_q)
        hq_blocks.append(hq)

        # Project H onto current Krylov subspace Q_all: H_proj = Q_all^dag @ [HQ_0, HQ_1, ...]
        hq_all = np.hstack(hq_blocks)
        h_proj = q_all.conj().T @ hq_all
        h_proj = 0.5 * (h_proj + h_proj.conj().T)
        ew, ev = np.linalg.eigh(h_proj)
        k_use = min(n_eig, ew.size)
        r_vecs = q_all @ ev[:, :k_use]
        hr_vecs = hq_all @ ev[:, :k_use]
        res_vecs = hr_vecs - r_vecs * ew[None, :k_use]
        max_res = float(np.max(np.linalg.norm(res_vecs, axis=0)))
        w_best = ew[:k_use] + mean_d
        v_best = r_vecs
        if max_res <= tol and k_use >= n_eig:
            break
        if q_all.shape[1] + b_width >= dim:
            break

        # Two-pass Classical Gram-Schmidt + QR against q_all to expand Krylov basis cleanly
        w_next = hq - q_all @ (q_all.conj().T @ hq)
        w_next = w_next - q_all @ (q_all.conj().T @ w_next)
        q_next, r_mat = np.linalg.qr(w_next)
        # Keep non-degenerate columns above machine noise
        keep_cols = [
            j for j in range(q_next.shape[1]) if abs(r_mat[j, j]) > 1.0e-12
        ]
        if not keep_cols:
            break
        q_next = q_next[:, keep_cols]
        basis_blocks.append(q_next)
        q_all = np.hstack([q_all, q_next])

    return w_best, v_best


def _solve_closed_or_open_tm_sector(
    ref_model: TransitionMetalIonCEF, n_target: int
) -> Tuple[Tuple[int, ...], Dict[int, int], np.ndarray, np.ndarray]:
    """
    Returns `(basis_states, state_to_idx, eigvals_meV, eigvecs)` for `n_target` electrons
    (`0 <= n_target <= 2 * n_orb`) sharing the exact 1-body & 2-body integrals of `ref_model`.
    """
    n_o = ref_model.n_orb
    n_m = 2 * n_o
    if n_target == 0:
        return (0,), {0: 0}, np.array([0.0], dtype=np.float64), np.ones((1, 1), dtype=np.complex128)
    if n_target == n_m:
        full_mask = (1 << n_m) - 1
        e_tot = float(np.real(np.trace(ref_model.h1_spin_orbital_meV)))
        v_orb = ref_model.v2_orb_meV
        for a in range(n_o):
            for b in range(n_o):
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        if (a, s1) == (b, s2):
                            continue
                        e_tot += 0.5 * float(v_orb[a, b, a, b])
                        if s1 == s2 and a != b:
                            e_tot -= 0.5 * float(v_orb[a, b, b, a])
        return (
            (full_mask,),
            {full_mask: 0},
            np.array([e_tot], dtype=np.float64),
            np.ones((1, 1), dtype=np.complex128),
        )

    sub_str = f"{ref_model.subshell}{n_target}"
    # Build sector directly with identical h_cef_1body_meV and v2_orb_meV
    sec = TransitionMetalIonCEF(
        sub_str,
        one_body_cef_matrix_meV=ref_model.h_cef_1body_meV,
        soc_meV=ref_model.soc_meV,
        U_meV=ref_model.U_meV,
        J_hund_meV=ref_model.J_hund_meV,
        g_spin=ref_model.g_spin,
        orbital_reduction_k=ref_model.orbital_reduction_k,
    )
    # Guarantee exact 2-body tensor match even if custom F2/F4 were supplied on ref_model
    if not np.allclose(sec.v2_orb_meV, ref_model.v2_orb_meV, atol=1e-13):
        sec.v2_orb_meV = ref_model.v2_orb_meV.copy()
        h_many = sec._lift_one_body(sec.h1_spin_orbital_meV)
        if n_target >= 2:
            h_many = h_many + sec._lift_two_body_orbital(sec.v2_orb_meV)
        sec.H_ion_meV = 0.5 * (h_many + h_many.conj().T)

    mean_d = float(np.real(np.trace(sec.H_ion_meV))) / float(sec.dim)
    w_c, v_c = np.linalg.eigh(sec.H_ion_meV - mean_d * np.eye(sec.dim, dtype=np.complex128))
    return sec.basis_states, sec._state_to_idx, np.asarray(w_c + mean_d, dtype=np.float64), v_c


def _second_order_sw_superexchange(
    proj1: ProjectedMultipletResult,
    proj2: ProjectedMultipletResult,
    t_orb_meV: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    Exact full-multiplet 2nd-order Kato-Bloch-Schrieffer-Wolff superexchange Hamiltonian
    `H_eff^(SW2)` (`d1*d2 x d1*d2`), perturbative leakage weight `w_leak`, and minimum
    charge-transfer excitation gap `Delta_CT_meV`, factored through exact single-ion
    charge-transfer eigenstates `d^{n1 +- 1} otimes d^{n2 -+ 1}` (`dim <= 252` per ion).
    """
    m1 = proj1.ion_result.model
    m2 = proj2.ion_result.model
    if not isinstance(m1, TransitionMetalIonCEF) or not isinstance(m2, TransitionMetalIonCEF):
        raise ValueError(
            "Microscopic hopping superexchange downfolding requires transition-metal Fock-space "
            "SingleIonResult (e.g. shell='t2g5', 'd5', 'd7', 'd8', 'd9')."
        )
    n_o = m1.n_orb
    n_m = 2 * n_o
    v1 = proj1.operator_dictionary.isometry
    v2 = proj2.operator_dictionary.isometry
    d1, d2 = v1.shape[1], v2.shape[1]
    d12 = d1 * d2

    # Unperturbed low-energy diagonal energies E_a^(1) + E_b^(2)
    e1_raw = proj1.ion_result.ground_energy_raw_meV + proj1.ion_result.energies_meV[:d1]
    e2_raw = proj2.ion_result.ground_energy_raw_meV + proj2.ion_result.energies_meV[:d2]
    # Note: e1_raw / e2_raw are in eigenbasis v_raw, whereas v1 / v2 are gauge-rotated by u_gauge!
    # Unperturbed 2-site H_0 in gauge-fixed V_1 otimes V_2 basis:
    h0_1 = proj1.operator_dictionary.effective_operators["H_eff_meV"]
    h0_2 = proj2.operator_dictionary.effective_operators["H_eff_meV"]
    h_sw = np.kron(h0_1, np.eye(d2, dtype=np.complex128)) + np.kron(
        np.eye(d1, dtype=np.complex128), h0_2
    )
    off1_arr = proj1.operator_dictionary.effective_operators.get("H_eff_abs_offset_meV")
    off2_arr = proj2.operator_dictionary.effective_operators.get("H_eff_abs_offset_meV")
    off1 = float(np.real(off1_arr[0, 0])) if off1_arr is not None else 0.0
    off2 = float(np.real(off2_arr[0, 0])) if off2_arr is not None else 0.0
    e0_ground_sum = float(
        proj1.ion_result.ground_energy_raw_meV
        + off1
        + proj2.ion_result.ground_energy_raw_meV
        + off2
    )
    # Diagonal energy approximation for denominators: E_base^(1) + E_base^(2) + diag(h_sw)
    e_ref_diag = e0_ground_sum + np.real(np.diag(h_sw))

    leak_sum = 0.0
    min_ct_gap = float("inf")

    def _build_creation_and_annihilation_mats(
        mod_base: TransitionMetalIonCEF,
        v_low: np.ndarray,
    ) -> Tuple[List[np.ndarray] | None, np.ndarray | None, List[np.ndarray] | None, np.ndarray | None]:
        c_eigs: List[np.ndarray] | None = None
        w_plus: np.ndarray | None = None
        if mod_base.n_elec + 1 <= n_m:
            _, s2i_p, wp, vp = _solve_closed_or_open_tm_sector(mod_base, mod_base.n_elec + 1)
            dp = len(wp)
            c_raw = np.zeros((n_m, dp, mod_base.dim), dtype=np.complex128)
            for col, st in enumerate(mod_base.basis_states):
                for mode in range(n_m):
                    sg, st_n = _fermion_create_sign_and_state(st, mode)
                    if sg:
                        c_raw[mode, s2i_p[st_n], col] = float(sg)
            c_eigs = [vp.conj().T @ c_raw[p] @ v_low for p in range(n_m)]
            w_plus = wp

        a_eigs: List[np.ndarray] | None = None
        w_minus: np.ndarray | None = None
        if mod_base.n_elec - 1 >= 0:
            _, s2i_m, wm, vm = _solve_closed_or_open_tm_sector(mod_base, mod_base.n_elec - 1)
            dm = len(wm)
            a_raw = np.zeros((n_m, dm, mod_base.dim), dtype=np.complex128)
            for col, st in enumerate(mod_base.basis_states):
                for mode in range(n_m):
                    sg, st_n = _fermion_annihilate_sign_and_state(st, mode)
                    if sg:
                        a_raw[mode, s2i_m[st_n], col] = float(sg)
            a_eigs = [vm.conj().T @ a_raw[p] @ v_low for p in range(n_m)]
            w_minus = wm

        return c_eigs, w_plus, a_eigs, w_minus

    c1, wp1, a1, wm1 = _build_creation_and_annihilation_mats(m1, v1)
    if m1 is m2 and np.allclose(v1, v2, atol=1e-14):
        c2, wp2, a2, wm2 = c1, wp1, a1, wm1
    else:
        c2, wp2, a2, wm2 = _build_creation_and_annihilation_mats(m2, v2)

    t_so = (
        np.asarray(t_orb_meV, dtype=np.complex128)
        if np.asarray(t_orb_meV).shape == (n_m, n_m)
        else np.kron(np.asarray(t_orb_meV, dtype=np.complex128), np.eye(2, dtype=np.complex128))
    )

    # Channel A (2 -> 1): N1 + 1 on Site 1, N2 - 1 on Site 2; fermion sign (-1)^N1
    if c1 is not None and wp1 is not None and a2 is not None and wm2 is not None:
        sign_2to1 = -1.0 if (m1.n_elec & 1) else 1.0
        w_mat = np.zeros((wp1.size * wm2.size, d12), dtype=np.complex128)
        for p in range(n_m):
            for q in range(n_m):
                tpq = complex(t_so[p, q])
                if abs(tpq) <= 1.0e-15:
                    continue
                w_mat += (-tpq * sign_2to1) * np.kron(c1[p], a2[q])
        e_inter = (wp1[:, None] + wm2[None, :]).reshape(-1)
        # Denominator matrix Delta[inter, m] = E_inter - E_m^(0)
        denom = e_inter[:, None] - e_ref_diag[None, :]
        min_ct_gap = min(min_ct_gap, float(np.min(denom)))
        if np.min(denom) <= 1.0e-6:
            raise ProjectionRefusalError(
                f"2nd-order superexchange denominator collapsed (min charge-transfer gap = {float(np.min(denom)):.4e} meV <= 0)."
            )
        w_div = w_mat / denom
        h_sw = h_sw - 0.5 * (w_mat.conj().T @ w_div + w_div.conj().T @ w_mat)
        leak_sum += float(np.sum(np.abs(w_div) ** 2)) / float(d12)

    # Channel B (1 -> 2): N1 - 1 on Site 1, N2 + 1 on Site 2; fermion sign (-1)^(N1 - 1)
    if a1 is not None and wm1 is not None and c2 is not None and wp2 is not None:
        sign_1to2 = -1.0 if ((m1.n_elec - 1) & 1) else 1.0
        w_mat = np.zeros((wm1.size * wp2.size, d12), dtype=np.complex128)
        for p in range(n_m):
            for q in range(n_m):
                tpq = complex(t_so[p, q])
                if abs(tpq) <= 1.0e-15:
                    continue
                w_mat += (-np.conj(tpq) * sign_1to2) * np.kron(a1[p], c2[q])
        e_inter = (wm1[:, None] + wp2[None, :]).reshape(-1)
        denom = e_inter[:, None] - e_ref_diag[None, :]
        min_ct_gap = min(min_ct_gap, float(np.min(denom)))
        if np.min(denom) <= 1.0e-6:
            raise ProjectionRefusalError(
                f"2nd-order superexchange denominator collapsed (min charge-transfer gap = {float(np.min(denom)):.4e} meV <= 0)."
            )
        w_div = w_mat / denom
        h_sw = h_sw - 0.5 * (w_mat.conj().T @ w_div + w_div.conj().T @ w_mat)
        leak_sum += float(np.sum(np.abs(w_div) ** 2)) / float(d12)

    h_sw = 0.5 * (h_sw + h_sw.conj().T)
    return h_sw, float(leak_sum), float(min_ct_gap)


# ============================================================================
# 3. Exchange Tensor Decomposition & `downfold_two_site_exchange`
# ============================================================================


def _decompose_two_site_spin_hamiltonian(
    h_eff_meV: np.ndarray,
    s1: float,
    s2: float,
    bond_axis: str = "z",
) -> Dict[str, Any]:
    """
    Decomposes a `(2 S_1 + 1)(2 S_2 + 1)` effective bond Hamiltonian `h_eff_meV` into:
      - scalar constant `E_const_meV`,
      - partial-trace 1-body single-ion Hamiltonians `H_1body_site1_meV`, `H_1body_site2_meV`,
      - `3 x 3` bilinear exchange matrix `J_tensor_meV` (`sum_{a,b} J_{ab} S_1^a S_2^b`),
      - bond-frame `(J_meV, K_meV, Gamma_meV, Gamma_prime_meV, delta_J_perp_meV)` along `bond_axis`,
      - antisymmetric Dzyaloshinskii-Moriya vector `dm_vector_meV = (Dx, Dy, Dz)`,
      - isotropic biquadratic exchange `J_biquadratic_meV` & `beta_bq = J_bq / J` (when `S_1, S_2 >= 1`),
      - residual Frobenius norm `higher_multipolar_residual_meV` not captured by bilinear (+ biquadratic).
    """
    d1 = int(round(2.0 * s1 + 1.0))
    d2 = int(round(2.0 * s2 + 1.0))
    eye1 = np.eye(d1, dtype=np.complex128)
    eye2 = np.eye(d2, dtype=np.complex128)
    eye12 = np.eye(d1 * d2, dtype=np.complex128)

    e_const = float(np.real(np.trace(h_eff_meV))) / float(d1 * d2)
    h_shift = h_eff_meV - e_const * eye12
    h_tens = h_shift.reshape(d1, d2, d1, d2)
    # Partial traces: Tr_2(H_shift) / d2 and Tr_1(H_shift) / d1
    h1_1b = np.einsum("aibj,ij->ab", h_tens, eye2) / float(d2)
    h2_1b = np.einsum("iajb,ij->ab", h_tens, eye1) / float(d1)
    h_int = h_shift - np.kron(h1_1b, eye2) - np.kron(eye1, h2_1b)

    sm1 = spin_matrices(s1)
    sm2 = spin_matrices(s2)
    s1_ops = (sm1["Sx"], sm1["Sy"], sm1["Sz"])
    s2_ops = (sm2["Sx"], sm2["Sy"], sm2["Sz"])
    tr1 = s1 * (s1 + 1.0) * (2.0 * s1 + 1.0) / 3.0
    tr2 = s2 * (s2 + 1.0) * (2.0 * s2 + 1.0) / 3.0
    denom_bilin = tr1 * tr2

    j_mat = np.zeros((3, 3), dtype=np.float64)
    h_bilin = np.zeros_like(h_int)
    if denom_bilin > 1.0e-15:
        for a in range(3):
            for b in range(3):
                op_ab = np.kron(s1_ops[a], s2_ops[b])
                jab = float(np.real(np.trace(h_int @ op_ab))) / denom_bilin
                j_mat[a, b] = jab
                h_bilin = h_bilin + jab * op_ab

    h_rem = h_int - h_bilin

    # Optional isotropic biquadratic term J_bq (S_1 . S_2)^2 for S_1, S_2 >= 1
    j_bq = 0.0
    if d1 >= 3 and d2 >= 3:
        s1_dot_s2 = (
            np.kron(s1_ops[0], s2_ops[0])
            + np.kron(s1_ops[1], s2_ops[1])
            + np.kron(s1_ops[2], s2_ops[2])
        )
        sq_op = s1_dot_s2 @ s1_dot_s2
        # Orthogonalize sq_op against I and S_1 . S_2!
        # Wait: (S_1 . S_2)^2 has non-zero overlap with S_1 . S_2 because Tr((S_1.S_2)^3) != 0!
        # Specifically, for S=1: eigenvalues of S_1.S_2 on S_tot=0, 1, 2 are -2, -1, +1 (multiplicities 1, 3, 5).
        # Tr(S_1.S_2) = -2 - 3 + 5 = 0; Tr((S_1.S_2)^2) = 4 + 3 + 5 = 12;
        # Tr((S_1.S_2)^3) = -8 - 3 + 5 = -6 != 0!!
        # Because H = J_Heis (S_1.S_2) + J_bq (S_1.S_2)^2 has (S_1.S_2)^2 containing -1/2 (S_1.S_2) + 4/3 I,
        # extracting J_bq from h_rem (which is ALREADY orthogonal to S_1.S_2!) gives J_bq, AND in the
        # convention H = J_bl (S_1.S_2) + J_bq (S_1.S_2)^2, J_bl = J_trace - (Tr((S_1.S_2)^3)/Tr((S_1.S_2)^2)) * J_bq
        # = J_trace + 0.5 * J_bq!!
        c0 = float(np.real(np.trace(sq_op))) / float(d1 * d2)
        c1 = float(np.real(np.trace(sq_op @ s1_dot_s2))) / float(
            np.real(np.trace(s1_dot_s2 @ s1_dot_s2))
        )
        sq_orth = sq_op - c0 * eye12 - c1 * s1_dot_s2
        norm_sq_orth = float(np.real(np.trace(sq_orth @ sq_orth)))
        if norm_sq_orth > 1.0e-12:
            j_bq = float(np.real(np.trace(h_rem @ sq_orth))) / norm_sq_orth
            h_rem = h_rem - j_bq * sq_orth
            # Adjust isotropic diagonal of j_mat if converting to literal J (S_1.S_2 + beta_bq (S_1.S_2)^2):
            # Keep j_mat as exact orthogonal Hilbert-Schmidt bilinear tensor, and report
            # `J_bilinear_biquadratic_meV = J_iso - c1 * J_bq` specifically for Spin1HaldaneChain!
        c1_shift = c1
    else:
        c1_shift = 0.0

    residual_norm = float(np.linalg.norm(h_rem, ord="fro"))

    j_sym = 0.5 * (j_mat + j_mat.T)
    j_anti = 0.5 * (j_mat - j_mat.T)
    dm_vec = (float(j_anti[1, 2]), float(j_anti[2, 0]), float(j_anti[0, 1]))

    ax_map = {"x": (0, 1, 2), "y": (1, 2, 0), "z": (2, 0, 1)}
    g_idx, a_idx, b_idx = ax_map.get(bond_axis.lower(), (2, 0, 1))

    j_val = 0.5 * float(j_sym[a_idx, a_idx] + j_sym[b_idx, b_idx])
    dj_perp = 0.5 * float(j_sym[a_idx, a_idx] - j_sym[b_idx, b_idx])
    k_val = float(j_sym[g_idx, g_idx]) - j_val
    gamma_val = float(j_sym[a_idx, b_idx])
    gammap_val = 0.5 * float(j_sym[a_idx, g_idx] + j_sym[b_idx, g_idx])

    j_iso_avg = float(np.trace(j_sym) / 3.0)
    j_bbq = j_iso_avg - c1_shift * j_bq
    beta_bq = (j_bq / j_bbq) if abs(j_bbq) > 1.0e-12 else 0.0

    return {
        "bond_axis": bond_axis.lower(),
        "constant_shift_meV": e_const,
        "one_body_site1_meV": h1_1b,
        "one_body_site2_meV": h2_1b,
        "exchange_tensor_meV": j_mat,
        "J_meV": j_val,
        "J_isotropic_trace_meV": j_iso_avg,
        "K_meV": k_val,
        "Gamma_meV": gamma_val,
        "Gamma_prime_meV": gammap_val,
        "delta_J_perp_meV": dj_perp,
        "dm_vector_meV": dm_vec,
        "J_biquadratic_meV": float(j_bq),
        "J_spin1_haldane_meV": float(j_bbq),
        "beta_bq": float(beta_bq),
        "higher_multipolar_residual_meV": residual_norm,
    }


@dataclass
class BondExchangeResult:
    """
    Output of Stage 3 (`exchange`) on a single 2-ion bond: effective Hamiltonian,
    `3 x 3` exchange tensor, dressed operator dictionary, perturbative cross-check,
    and `ProjectionCertificate`.
    """

    bond_label: str
    bond_axis: str
    method_used: str  # "exact_lowdin" or "second_order_sw"
    cluster_hilbert_dim: int
    hopping_matrix_meV: np.ndarray
    effective_hamiltonian_meV: np.ndarray
    cluster_low_energies_meV: np.ndarray
    exchange_tensor_meV: np.ndarray
    J_meV: float
    K_meV: float
    Gamma_meV: float
    Gamma_prime_meV: float
    delta_J_perp_meV: float
    dm_vector_meV: Tuple[float, float, float]
    J_biquadratic_meV: float
    J_spin1_haldane_meV: float
    beta_bq: float
    higher_multipolar_residual_meV: float
    second_order_sw_tensor_meV: np.ndarray | None
    higher_order_t4_correction_meV: float | None
    dressed_bond_moment_renormalization: float
    certificate: ProjectionCertificate
    mean_energy_shift_meV: float = 0.0

    def in_unit(self, energy_unit: str = "cm-1") -> Dict[str, Any]:
        """Returns all energetic bond-exchange quantities converted from `meV` to `energy_unit`."""
        from .units import convert_energy

        scale = float(convert_energy(1.0, "meV", energy_unit))
        return {
            "energy_unit": str(energy_unit),
            "bond_label": self.bond_label,
            "bond_axis": self.bond_axis,
            "method_used": self.method_used,
            "hopping_matrix": self.hopping_matrix_meV * scale,
            "effective_hamiltonian": self.effective_hamiltonian_meV * scale,
            "cluster_low_energies": self.cluster_low_energies_meV * scale,
            "exchange_tensor": self.exchange_tensor_meV * scale,
            "J": float(self.J_meV) * scale,
            "K": float(self.K_meV) * scale,
            "Gamma": float(self.Gamma_meV) * scale,
            "Gamma_prime": float(self.Gamma_prime_meV) * scale,
            "delta_J_perp": float(self.delta_J_perp_meV) * scale,
            "dm_vector": tuple(float(x) * scale for x in self.dm_vector_meV),
            "J_biquadratic": float(self.J_biquadratic_meV) * scale,
            "J_spin1_haldane": float(self.J_spin1_haldane_meV) * scale,
            "beta_bq": float(self.beta_bq),
            "higher_multipolar_residual": float(self.higher_multipolar_residual_meV) * scale,
            "second_order_sw_tensor": (
                self.second_order_sw_tensor_meV * scale
                if self.second_order_sw_tensor_meV is not None
                else None
            ),
            "higher_order_t4_correction": (
                float(self.higher_order_t4_correction_meV) * scale
                if self.higher_order_t4_correction_meV is not None
                else None
            ),
        }

    def to_summary_dict(self, *, energy_unit: str = "meV") -> Dict[str, Any]:
        out = {
            "bond_label": self.bond_label,
            "bond_axis": self.bond_axis,
            "method_used": self.method_used,
            "cluster_hilbert_dim": int(self.cluster_hilbert_dim),
            "J_meV": float(self.J_meV),
            "K_meV": float(self.K_meV),
            "Gamma_meV": float(self.Gamma_meV),
            "Gamma_prime_meV": float(self.Gamma_prime_meV),
            "delta_J_perp_meV": float(self.delta_J_perp_meV),
            "dm_vector_meV": [float(x) for x in self.dm_vector_meV],
            "J_biquadratic_meV": float(self.J_biquadratic_meV),
            "J_spin1_haldane_meV": float(self.J_spin1_haldane_meV),
            "beta_bq": float(self.beta_bq),
            "exchange_tensor_meV": np.round(self.exchange_tensor_meV, 10).tolist(),
            "higher_multipolar_residual_meV": float(self.higher_multipolar_residual_meV),
            "higher_order_t4_correction_meV": (
                float(self.higher_order_t4_correction_meV)
                if self.higher_order_t4_correction_meV is not None
                else None
            ),
            "dressed_bond_moment_renormalization": float(self.dressed_bond_moment_renormalization),
            "certificate": self.certificate.to_dict(),
        }
        if str(energy_unit).strip().lower() != "mev":
            conv = self.in_unit(energy_unit)
            out["energy_unit"] = conv["energy_unit"]
            out["J"] = conv["J"]
            out["K"] = conv["K"]
            out["Gamma"] = conv["Gamma"]
            out["Gamma_prime"] = conv["Gamma_prime"]
            out["delta_J_perp"] = conv["delta_J_perp"]
            out["dm_vector"] = list(conv["dm_vector"])
            out["J_biquadratic"] = conv["J_biquadratic"]
            out["J_spin1_haldane"] = conv["J_spin1_haldane"]
            out["exchange_tensor"] = np.round(conv["exchange_tensor"], 10).tolist()
            out["higher_multipolar_residual"] = conv["higher_multipolar_residual"]
            out["higher_order_t4_correction"] = conv["higher_order_t4_correction"]
        return out


def _su2_from_so3(r_mat: np.ndarray) -> np.ndarray:
    """
    Returns the 2x2 SU(2) spin-1/2 rotation matrix `U` corresponding to a 3x3 orthogonal
    relative frame transformation `R = R_1^T R_2` (taking improper rotations to `det(R) * R`
    since spin is an axial vector), satisfying `U sigma_b U^dag = sum_a R_proper[a, b] sigma_a`.
    """
    r = np.asarray(r_mat, dtype=np.float64).reshape(3, 3)
    if float(np.linalg.det(r)) < 0.0:
        r = -r
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(max(0.0, tr + 1.0)) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] >= r[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    nrm = math.sqrt(w * w + x * x + y * y + z * z)
    if nrm > 0.0:
        w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    return np.array(
        [[complex(w, -z), complex(-y, -x)], [complex(y, -x), complex(w, z)]],
        dtype=np.complex128,
    )


def _spin_rotation_from_so3(
    r_mat: np.ndarray, spin_ops: Sequence[np.ndarray]
) -> np.ndarray:
    """
    Returns the unitary operator `W = exp(-i theta n . S)` for a 3x3 orthogonal
    relative frame transformation `R = R_1^T R_2` (taking improper rotations to
    `det(R) * R` since spin is an axial vector), satisfying
    `W S_b W^dag = sum_a R_proper[a, b] S_a`.
    """
    r = np.asarray(r_mat, dtype=np.float64).reshape(3, 3)
    if float(np.linalg.det(r)) < 0.0:
        r = -r
    d = int(spin_ops[0].shape[0])
    if float(np.linalg.norm(r - np.eye(3))) <= 1.0e-12:
        return np.eye(d, dtype=np.complex128)
    u2 = _su2_from_so3(r)
    cos_half = float(np.clip(np.real(u2[0, 0]), -1.0, 1.0))
    nx = -float(np.imag(u2[0, 1]))
    ny = -float(np.real(u2[0, 1]))
    nz = -float(np.imag(u2[0, 0]))
    sin_half = math.sqrt(nx * nx + ny * ny + nz * nz)
    if sin_half <= 1.0e-15:
        return np.eye(d, dtype=np.complex128)
    theta = 2.0 * math.atan2(sin_half, cos_half)
    gen = (
        (nx / sin_half) * np.asarray(spin_ops[0], dtype=np.complex128)
        + (ny / sin_half) * np.asarray(spin_ops[1], dtype=np.complex128)
        + (nz / sin_half) * np.asarray(spin_ops[2], dtype=np.complex128)
    )
    gen = 0.5 * (gen + gen.conj().T)
    w_eig, v_eig = np.linalg.eigh(gen)
    return (v_eig * np.exp(-1j * theta * w_eig)[None, :]) @ v_eig.conj().T


def _build_spin_orbital_hopping_matrix(
    bond_spec: Mapping[str, Any],
    *,
    n_orb: int,
    default_axis: str = "z",
    energy_unit: str = "meV",
    return_r_rel: bool = False,
) -> Tuple[Any, ...]:
    """
    Shared two-site frame-rotation helper: builds both the `(n_orb, n_orb)` orbital hopping
    matrix `T_orb` and the `(2*n_orb, 2*n_orb)` spin-orbital hopping matrix
    `T_so = T_orb (x) U_SU2(R_1^T R_2)` incorporating the relative SU(2) spin rotation between
    rotated local octahedra (`t2g` and full `d` shells alike, preserving pre-rotation level
    indices/labels and handling explicit `proj2`).
    """
    t_orb, axis = build_octahedral_hopping_matrix(
        bond_spec, n_orb=n_orb, default_axis=default_axis, energy_unit=energy_unit
    )
    u_spin = np.eye(2, dtype=np.complex128)
    r_rel = np.eye(3, dtype=np.float64)
    geom_b = str(bond_spec.get("geometry", "")).strip().lower()
    if (
        "matrix" not in bond_spec
        and "wannier_tb" not in bond_spec
        and "wannier_hr_text" not in bond_spec
        and (
            geom_b in ("corundum", "corundum_sk", "cif_sk", "slater_koster")
            or ("shell_index" in bond_spec and ("cif" in bond_spec or "structure" in bond_spec or not geom_b))
        )
    ):
        sk_meta = build_corundum_pair_hopping_matrix(
            structure_or_cif=bond_spec.get("structure", bond_spec.get("cif", "corundum")),
            shell_index=int(bond_spec.get("shell_index", 1)),
            center_element=str(bond_spec.get("center_element", "Al")),
            anion_element=str(bond_spec.get("anion_element", "O")),
            pressure_GPa=float(bond_spec.get("pressure_GPa", 0.0)),
            n_orb=n_orb,
            V_pds_eV=float(bond_spec.get("V_pds_eV", -1.85)),
            V_pdp_eV=float(bond_spec.get("V_pdp_eV", 0.95)),
            delta_pd_eV=float(bond_spec.get("delta_pd_eV", 5.5)),
            V_dds_eV=float(bond_spec.get("V_dds_eV", -0.55)),
            V_ddp_eV=float(bond_spec.get("V_ddp_eV", 0.30)),
            V_ddd_eV=float(bond_spec.get("V_ddd_eV", -0.06)),
            r0_pd_A=float(bond_spec.get("r0_pd_A", 1.91)),
            r0_dd_A=float(bond_spec.get("r0_dd_A", 2.654)),
            anion_bond_cutoff_A=float(bond_spec.get("anion_bond_cutoff_A", 2.25)),
        )
        r_f1 = np.asarray(sk_meta["site1_local_cubic_frame"], dtype=np.float64)
        r_f2 = np.asarray(sk_meta["site2_local_cubic_frame"], dtype=np.float64)
        r_rel = r_f1.T @ r_f2
        if float(np.linalg.det(r_rel)) < 0.0:
            r_rel = -r_rel
        if float(np.linalg.norm(r_rel - np.eye(3))) > 1.0e-10:
            u_spin = _su2_from_so3(r_rel)
        else:
            r_rel = np.eye(3, dtype=np.float64)
    t_so = np.kron(t_orb, u_spin)
    if return_r_rel:
        return t_orb, t_so, axis, r_rel
    return t_orb, t_so, axis


def _block_krylov_two_site_sector_factored(
    m1: TransitionMetalIonCEF,
    m2: TransitionMetalIonCEF,
    t_orb_meV: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    n_eig: int,
    *,
    n_extra_rand: int = 4,
    max_block_steps: int = 36,
    tol: float = 1.0e-10,
    seed: int = 42,
    return_diagnostics: bool = False,
) -> Tuple[Any, ...]:
    """
    Exact 2-site Fock-space Block Krylov eigensolver factored across charge sectors
    `(n_1, n_2 = N_tot - n_1)`. Algebraically identical to `_build_two_site_sparse_coo`
    to machine precision (`1e-14`) while avoiding `2.5M`-element `np.add.at` scatter loops
    and solving `38,760`-dimensional `d^3 - d^3` (`Cr^3+ - Cr^3+`) on 1 CPU in `< 0.4 s`.

    Returns `(w_low_ext, v_low_ext, v0_embedded)` in the concatenated charge-sector Fock basis.
    """
    n_o = m1.n_orb
    m_modes = 2 * n_o
    tot_elec = m1.n_elec + m2.n_elec
    n1_min = max(0, tot_elec - m_modes)
    n1_max = min(m_modes, tot_elec)
    n1_list = list(range(n1_min, n1_max + 1))

    def _build_site_sector_h(
        ref_mod: TransitionMetalIonCEF, n_target: int
    ) -> Tuple[Tuple[int, ...], Dict[int, int], np.ndarray]:
        if n_target == 0:
            return (0,), {0: 0}, np.zeros((1, 1), dtype=np.complex128)
        if n_target == m_modes:
            bs, s2i, w_closed, _ = _solve_closed_or_open_tm_sector(ref_mod, m_modes)
            return bs, s2i, np.array([[complex(w_closed[0])]], dtype=np.complex128)
        if n_target == ref_mod.n_elec:
            return ref_mod.basis_states, ref_mod._state_to_idx, ref_mod.H_ion_meV
        sec = TransitionMetalIonCEF(
            f"{ref_mod.subshell}{n_target}",
            one_body_cef_matrix_meV=ref_mod.h_cef_1body_meV,
            soc_meV=ref_mod.soc_meV,
            U_meV=ref_mod.U_meV,
            J_hund_meV=ref_mod.J_hund_meV,
            g_spin=ref_mod.g_spin,
            orbital_reduction_k=ref_mod.orbital_reduction_k,
        )
        if not np.allclose(sec.v2_orb_meV, ref_mod.v2_orb_meV, atol=1e-13):
            sec.v2_orb_meV = ref_mod.v2_orb_meV.copy()
            h_many = sec._lift_one_body(sec.h1_spin_orbital_meV)
            if n_target >= 2:
                h_many = h_many + sec._lift_two_body_orbital(sec.v2_orb_meV)
            sec.H_ion_meV = 0.5 * (h_many + h_many.conj().T)
        return sec.basis_states, sec._state_to_idx, sec.H_ion_meV

    def _build_creation_tensor(
        bs_lo: Tuple[int, ...], s2i_hi: Dict[int, int], d_hi: int
    ) -> np.ndarray:
        c_arr = np.zeros((m_modes, d_hi, len(bs_lo)), dtype=np.float64)
        for col, st in enumerate(bs_lo):
            for mode in range(m_modes):
                sg, st_n = _fermion_create_sign_and_state(st, mode)
                if sg:
                    c_arr[mode, s2i_hi[st_n], col] = float(sg)
        return c_arr

    site1_h: Dict[int, Tuple[Tuple[int, ...], Dict[int, int], np.ndarray]] = {}
    site2_h: Dict[int, Tuple[Tuple[int, ...], Dict[int, int], np.ndarray]] = {}
    for n1 in n1_list:
        site1_h[n1] = _build_site_sector_h(m1, n1)
    if m1 is m2:
        for n1 in n1_list:
            n2 = tot_elec - n1
            site2_h[n2] = site1_h[n2] if n2 in site1_h else _build_site_sector_h(m2, n2)
    else:
        for n1 in n1_list:
            n2 = tot_elec - n1
            site2_h[n2] = _build_site_sector_h(m2, n2)

    # Offsets and dimensions of each (n1, n2) sector
    sectors: List[Tuple[int, int, int, int, int]] = []  # (n1, n2, d1, d2, offset)
    off = 0
    trace_sum = 0.0
    for n1 in n1_list:
        n2 = tot_elec - n1
        h1_mat = site1_h[n1][2]
        h2_mat = site2_h[n2][2]
        d1_s, d2_s = h1_mat.shape[0], h2_mat.shape[0]
        sectors.append((n1, n2, d1_s, d2_s, off))
        trace_sum += float(np.real(np.trace(h1_mat))) * d2_s + float(np.real(np.trace(h2_mat))) * d1_s
        off += d1_s * d2_s
    d_cluster = off
    mean_d = trace_sum / float(max(1, d_cluster))

    # Build creation operators C_1[n1 -> n1+1] and pre-contracted hopping operators A2_tilde[n2 -> n2-1]
    hop_links: List[Tuple[int, int, float, np.ndarray, np.ndarray]] = []
    # Each link: (k_lo, k_hi, coeff_sign, C1_modes [active_p, d1_hi, d1_lo], A2_tilde [active_p, d2_hi_for_lo_n1=n2-1, d2_lo=n2])
    c1_cache: Dict[int, np.ndarray] = {}
    c2_cache: Dict[int, np.ndarray] = {}
    for k in range(len(sectors) - 1):
        n1_lo, n2_lo, d1_lo, d2_lo, _ = sectors[k]
        n1_hi, n2_hi, d1_hi, d2_hi, _ = sectors[k + 1]
        # Note: n1_hi == n1_lo + 1 and n2_hi == n2_lo - 1
        if n1_lo not in c1_cache:
            c1_cache[n1_lo] = _build_creation_tensor(site1_h[n1_lo][0], site1_h[n1_hi][1], d1_hi)
        if m1 is m2 and n2_hi in c1_cache:
            c2_n2hi = c1_cache[n2_hi]
        else:
            if n2_hi not in c2_cache:
                c2_cache[n2_hi] = _build_creation_tensor(site2_h[n2_hi][0], site2_h[n2_lo][1], d2_lo)
            c2_n2hi = c2_cache[n2_hi]

        c1_arr = c1_cache[n1_lo]  # (m_modes, d1_hi, d1_lo)
        # Annihilation on site 2 from n2_lo -> n2_hi = n2_lo - 1 is transpose of creation n2_hi -> n2_lo:
        a2_arr = np.transpose(c2_n2hi, (0, 2, 1))  # (m_modes, d2_hi, d2_lo)

        t_so = (
            np.asarray(t_orb_meV, dtype=np.complex128)
            if np.asarray(t_orb_meV).shape == (m_modes, m_modes)
            else np.kron(np.asarray(t_orb_meV, dtype=np.complex128), np.eye(2, dtype=np.complex128))
        )
        c1_active: List[np.ndarray] = []
        a2_tilde_active: List[np.ndarray] = []
        for p in range(m_modes):
            row_t = t_so[p, :]
            if np.max(np.abs(row_t)) <= 1.0e-15:
                continue
            a2_comb = np.zeros((d2_hi, d2_lo), dtype=np.complex128)
            for q in range(m_modes):
                tpq = complex(row_t[q])
                if abs(tpq) > 1.0e-15:
                    a2_comb += tpq * a2_arr[q]
            if np.max(np.abs(a2_comb)) > 1.0e-15:
                c1_active.append(c1_arr[p])
                a2_tilde_active.append(a2_comb)

        if c1_active:
            # H_hop^(2->1) = sum_{a,b,s} (-T_{ab}) c^+_{1, 2a+s} c_{2, 2b+s}; acting on |n1_lo, n2_lo> picks up (-1)^{n1_lo}
            ferm_sign = -1.0 if (n1_lo & 1) else 1.0
            coeff_fwd = -ferm_sign
            hop_links.append(
                (
                    k,
                    k + 1,
                    coeff_fwd,
                    np.asarray(c1_active, dtype=np.complex128),
                    np.asarray(a2_tilde_active, dtype=np.complex128),
                )
            )

    h1_mats = [site1_h[s[0]][2] for s in sectors]
    h2_mats_T = [site2_h[s[1]][2].T for s in sectors]

    def _matvec_block(x_blk: np.ndarray) -> np.ndarray:
        b_w = x_blk.shape[1]
        out = -mean_d * x_blk
        # 1. Exact intra-sector single-ion Hamiltonians H_1^(n1) otimes I + I otimes H_2^(n2)
        for k, (_, _, d1_s, d2_s, off_s) in enumerate(sectors):
            sl = slice(off_s, off_s + d1_s * d2_s)
            psi = x_blk[sl, :].reshape(d1_s, d2_s, b_w)
            # H1 @ psi: (d1_s, d1_s) @ (d1_s, d2_s * b_w)
            y1 = (h1_mats[k] @ psi.reshape(d1_s, d2_s * b_w)).reshape(d1_s, d2_s, b_w)
            # psi @_2 H2^T: permute (d1_s, b_w, d2_s) @ H2^T -> permute back
            psi_p = psi.transpose(0, 2, 1).reshape(d1_s * b_w, d2_s)
            y2 = (psi_p @ h2_mats_T[k]).reshape(d1_s, b_w, d2_s).transpose(0, 2, 1)
            out[sl, :] += (y1 + y2).reshape(d1_s * d2_s, b_w)

        # 2. Exact inter-sector hopping (2 -> 1 and exact Hermitian adjoint 1 -> 2)
        for k_lo, k_hi, c_fwd, c1_act, a2_act in hop_links:
            _, _, d1_lo, d2_lo, off_lo = sectors[k_lo]
            _, _, d1_hi, d2_hi, off_hi = sectors[k_hi]
            sl_lo = slice(off_lo, off_lo + d1_lo * d2_lo)
            sl_hi = slice(off_hi, off_hi + d1_hi * d2_hi)
            psi_lo = x_blk[sl_lo, :].reshape(d1_lo, d2_lo, b_w)
            psi_hi = x_blk[sl_hi, :].reshape(d1_hi, d2_hi, b_w)

            acc_hi = np.zeros((d1_hi, d2_hi, b_w), dtype=np.complex128)
            acc_lo = np.zeros((d1_lo, d2_lo, b_w), dtype=np.complex128)
            for idx_p in range(c1_act.shape[0]):
                c1_p = c1_act[idx_p]  # (d1_hi, d1_lo), real
                a2_p = a2_act[idx_p]  # (d2_hi, d2_lo), complex
                # Forward: c_fwd * C1_p @ psi_lo @ A2_p^T
                tmp_f = (c1_p @ psi_lo.reshape(d1_lo, d2_lo * b_w)).reshape(d1_hi, d2_lo, b_w)
                tmp_f2 = (
                    tmp_f.transpose(0, 2, 1).reshape(d1_hi * b_w, d2_lo) @ a2_p.T
                ).reshape(d1_hi, b_w, d2_hi).transpose(0, 2, 1)
                acc_hi += c_fwd * tmp_f2

                # Exact Hermitian conjugate: c_fwd * C1_p^T @ psi_hi @ A2_p^*
                tmp_b = (c1_p.conj().T @ psi_hi.reshape(d1_hi, d2_hi * b_w)).reshape(d1_lo, d2_hi, b_w)
                tmp_b2 = (
                    tmp_b.transpose(0, 2, 1).reshape(d1_lo * b_w, d2_hi) @ np.conj(a2_p)
                ).reshape(d1_lo, b_w, d2_lo).transpose(0, 2, 1)
                acc_lo += c_fwd * tmp_b2

            out[sl_hi, :] += acc_hi.reshape(d1_hi * d2_hi, b_w)
            out[sl_lo, :] += acc_lo.reshape(d1_lo * d2_lo, b_w)
        return out

    # Embed reference V_0 = V_1 otimes V_2 directly into the neutral (m1.n_elec, m2.n_elec) block
    # Also seed lowest excited neutral product states (1st excited ion state on site 1 or 2) so
    # the first excluded eigenstate (index d12) converges rapidly and reliably for excitation_gap_meV!
    d1, d2 = v1.shape[1], v2.shape[1]
    d12 = d1 * d2
    v0 = np.zeros((d_cluster, d12), dtype=np.complex128)
    exc_seeds: List[np.ndarray] = []
    for n1_s, n2_s, d1_s, d2_s, off_s in sectors:
        if n1_s == m1.n_elec and n2_s == m2.n_elec:
            v0[off_s : off_s + d1_s * d2_s, :] = np.kron(v1, v2)
            # Construct lowest excited single-ion vectors orthogonal to v1 / v2
            w_i1, u_i1 = np.linalg.eigh(m1.H_ion_meV)
            w_i2, u_i2 = (w_i1, u_i1) if m1 is m2 else np.linalg.eigh(m2.H_ion_meV)
            u_e1 = u_i1[:, d1 : min(d1_s, d1 + 2)]
            u_e2 = u_i2[:, d2 : min(d2_s, d2 + 2)]
            if u_e1.shape[1] > 0:
                blk1 = np.zeros((d_cluster, u_e1.shape[1] * min(d2, 2)), dtype=np.complex128)
                blk1[off_s : off_s + d1_s * d2_s, :] = np.kron(u_e1, v2[:, : min(d2, 2)])
                exc_seeds.append(blk1)
            if u_e2.shape[1] > 0:
                blk2 = np.zeros((d_cluster, min(d1, 2) * u_e2.shape[1]), dtype=np.complex128)
                blk2[off_s : off_s + d1_s * d2_s, :] = np.kron(v1[:, : min(d1, 2)], u_e2)
                exc_seeds.append(blk2)
            break

    rng = np.random.default_rng(seed)
    r_extra = rng.standard_normal((d_cluster, n_extra_rand)) + 1j * rng.standard_normal(
        (d_cluster, n_extra_rand)
    )
    seed_parts = [v0] + exc_seeds + [r_extra]
    seed_blk = np.hstack(seed_parts)
    q_basis, r_seed = np.linalg.qr(seed_blk)
    keep_s = [j for j in range(q_basis.shape[1]) if abs(r_seed[j, j]) > 1.0e-12]
    q_basis = q_basis[:, keep_s]
    b_width = q_basis.shape[1]

    basis_blocks: List[np.ndarray] = [q_basis]
    hq_blocks: List[np.ndarray] = []
    q_all = q_basis

    w_best = np.zeros(n_eig, dtype=np.float64)
    v_best = q_all[:, :n_eig]
    res_norms = np.full(n_eig, float("inf"), dtype=np.float64)
    prev_gap = float("nan")
    gap_rel_change = float("inf")
    krylov_converged = False
    n_check = min(n_eig, d12 + 1)

    for _ in range(max_block_steps):
        cur_q = basis_blocks[-1]
        hq = _matvec_block(cur_q)
        hq_blocks.append(hq)

        hq_all = np.hstack(hq_blocks)
        h_proj = q_all.conj().T @ hq_all
        h_proj = 0.5 * (h_proj + h_proj.conj().T)
        ew, ev = np.linalg.eigh(h_proj)
        k_use = min(n_eig, ew.size)
        r_vecs = q_all @ ev[:, :k_use]
        hr_vecs = hq_all @ ev[:, :k_use]
        res_vecs = hr_vecs - r_vecs * ew[None, :k_use]
        res_norms = np.linalg.norm(res_vecs, axis=0)
        w_best = ew[:k_use] + mean_d
        v_best = r_vecs
        if k_use > d12:
            cur_gap = float(w_best[d12] - w_best[d12 - 1])
            if math.isfinite(prev_gap):
                gap_rel_change = abs(cur_gap - prev_gap) / max(1.0, abs(cur_gap))
            prev_gap = cur_gap
        else:
            cur_gap = float("inf")
            gap_rel_change = 0.0
        k_chk = min(n_check, k_use)
        ret_res = float(np.max(res_norms[: min(d12, k_use)]))
        gap_res_now = float(res_norms[d12]) if k_use > d12 else 0.0
        if (
            k_use >= n_eig
            and ret_res <= max(tol, 1.0e-7)
            and (
                gap_res_now <= max(tol, 1.0e-4 * max(1.0, abs(cur_gap)))
                or (gap_res_now <= 1.0e-2 * max(1.0, abs(cur_gap)) and gap_rel_change <= 1.0e-5)
            )
        ):
            krylov_converged = True
            break
        if q_all.shape[1] + b_width >= d_cluster:
            krylov_converged = True
            break

        w_next = hq - q_all @ (q_all.conj().T @ hq)
        w_next = w_next - q_all @ (q_all.conj().T @ w_next)
        u_n, s_n, _ = np.linalg.svd(w_next, full_matrices=False)
        s_thresh = 1.0e-10 * max(1.0, float(np.linalg.norm(hq, ord="fro")))
        q_next = u_n[:, s_n > s_thresh]
        if q_next.shape[1] == 0:
            krylov_converged = True
            break
        q_next = q_next - q_all @ (q_all.conj().T @ q_next)
        u_n2, s_n2, _ = np.linalg.svd(q_next, full_matrices=False)
        q_next = u_n2[:, s_n2 > 0.5]
        if q_next.shape[1] == 0:
            krylov_converged = True
            break
        basis_blocks.append(q_next)
        q_all = np.hstack([q_all, q_next])

    if return_diagnostics:
        gap_res = float(res_norms[d12]) if res_norms.size > d12 else 0.0
        return w_best, v_best, v0, {
            "converged": krylov_converged,
            "gap_residual_meV": gap_res,
            "gap_rel_change": gap_rel_change,
            "max_block_steps": max_block_steps,
        }
    return w_best, v_best, v0


def downfold_two_site_exchange(
    proj1: ProjectedMultipletResult | SingleIonResult,
    bond_spec: Mapping[str, Any] | np.ndarray,
    *,
    proj2: ProjectedMultipletResult | SingleIonResult | None = None,
    keep: Any = None,
    keep1: Any = None,
    keep2: Any = None,
    bond_label: str = "z",
    energy_unit: str = "meV",
    method: str = "auto",
    max_exact_2site_dim: int = 10000,
    max_leakage_weight: float = 0.15,
    min_overlap_sv: float = 0.85,
    min_gap_meV: float = 1.0e-3,
    strict: bool = True,
) -> BondExchangeResult:
    """
    Executes Stage 3 (`exchange`) on a 2-ion bond `(proj1, proj2)` coupled by `bond_spec`
    (an explicit `n_orb x n_orb` matrix, octahedral `edge_90` / `corner_180` dict, corundum/CIF
    Slater-Koster `{"geometry": "corundum_sk", "shell_index": 1, ...}` dict, or Wannier90 block).
    Also accepts raw `SingleIonResult` objects together with `F4` multiplet selectors `keep` /
    `keep1` / `keep2` (e.g. `keep={"label": "4A2"}` or `keep={"label": "2E"}`).

    `energy_unit` specifies the **input** unit of hopping amplitudes in `bond_spec`
    (an explicit `np.ndarray` or `"matrix"`, `"t"`, `"t1".."t4"`, `"t_pi"`, `"t_sigma"`, `"t_eg"`),
    and is ignored for `"corundum_sk"` and `"wannier_tb"` (which construct hopping directly in `meV`).
    All `*_meV` attributes on the returned `BondExchangeResult` are always stored in `meV`;
    use `result.in_unit("cm-1")` or `result.to_summary_dict(energy_unit="cm-1")` for converted outputs.
    """
    if isinstance(proj1, SingleIonResult):
        sel1 = keep1 if keep1 is not None else (keep if keep is not None else "lowest_multiplet")
        p1 = project_low_energy_multiplet(proj1, keep=sel1, strict=strict)
    else:
        p1 = proj1

    if proj2 is None:
        if keep2 is not None and keep2 != (keep1 if keep1 is not None else keep):
            p2 = project_low_energy_multiplet(p1.ion_result, keep=keep2, strict=strict)
        else:
            p2 = p1
    elif isinstance(proj2, SingleIonResult):
        sel2 = keep2 if keep2 is not None else (keep if keep is not None else "lowest_multiplet")
        p2 = project_low_energy_multiplet(proj2, keep=sel2, strict=strict)
    else:
        p2 = proj2

    m1 = p1.ion_result.model
    m2 = p2.ion_result.model
    if not isinstance(m1, TransitionMetalIonCEF) or not isinstance(m2, TransitionMetalIonCEF):
        raise ValueError(
            "2-site superexchange downfolding requires transition-metal Fock-space models "
            "(TransitionMetalIonCEF: 't2g1'..'t2g5' or 'd1'..'d9')."
        )
    if m1.n_orb != m2.n_orb:
        raise ValueError(f"Mismatched orbital dimensions {m1.n_orb} vs {m2.n_orb}")

    if isinstance(bond_spec, np.ndarray):
        b_dict: Mapping[str, Any] = {"matrix": bond_spec, "axis": bond_label}
    else:
        b_dict = bond_spec
    default_ax = bond_label.strip().lower() if bond_label.strip().lower() in ("x", "y", "z") else "z"
    t_mat_meV, t_so_meV, axis, r_rel = _build_spin_orbital_hopping_matrix(
        b_dict, n_orb=m1.n_orb, default_axis=default_ax, energy_unit=energy_unit, return_r_rel=True
    )

    tot_modes = 2 * (2 * m1.n_orb)
    tot_elec = m1.n_elec + m2.n_elec
    d_cluster = math.comb(tot_modes, tot_elec)
    v1 = p1.operator_dictionary.isometry
    v2 = p2.operator_dictionary.isometry
    d1, d2 = v1.shape[1], v2.shape[1]
    d12 = d1 * d2
    s1 = p1.effective_spin
    s2 = p2.effective_spin

    meth = str(method).strip().lower()
    if meth == "auto":
        use_exact_lowdin = d_cluster <= int(max_exact_2site_dim)
    elif meth in ("exact", "lowdin", "exact_lowdin"):
        if d_cluster > max(int(max_exact_2site_dim), 60000):
            raise ProjectionRefusalError(
                f"2-site Fock dimension {d_cluster} exceeds exact_lowdin safety cap; "
                f"use shell='t2g5' or method='second_order_sw'."
            )
        use_exact_lowdin = True
    elif meth in ("sw", "sw2", "second_order", "second_order_sw", "perturbative"):
        use_exact_lowdin = False
    else:
        raise ValueError(
            f"Unknown exchange downfolding method {method!r}; expected 'auto', 'exact_lowdin', or 'second_order_sw'."
        )

    # Always compute exact full-multiplet 2nd-order SW resolvent (< 15 ms even for d^5-d^5)
    h_sw, leak_sw, ct_gap_sw = _second_order_sw_superexchange(p1, p2, t_so_meV)
    # Rotate site 2's spin basis back into site 1's frame so both spins share one common frame!
    u_site2_common: np.ndarray | None = None
    if float(np.linalg.norm(r_rel - np.eye(3))) > 1.0e-10:
        sm2_rot = spin_matrices(s2)
        w2_rot = _spin_rotation_from_so3(r_rel, (sm2_rot["Sx"], sm2_rot["Sy"], sm2_rot["Sz"]))
        u_site2_common = np.kron(np.eye(d1, dtype=np.complex128), w2_rot)
        h_sw = u_site2_common @ h_sw @ u_site2_common.conj().T
        h_sw = 0.5 * (h_sw + h_sw.conj().T)
    dec_sw = _decompose_two_site_spin_hamiltonian(h_sw, s1, s2, bond_axis=axis)
    j_sw_mat = dec_sw["exchange_tensor_meV"]

    krylov_gap_warn: str | None = None
    if use_exact_lowdin:
        is_ground_pair = (
            len(p1.certificate.selected_indices) > 0
            and p1.certificate.selected_indices[0] == 0
            and len(p2.certificate.selected_indices) > 0
            and p2.certificate.selected_indices[0] == 0
        )
        if not is_ground_pair and d_cluster > 1500:
            raise ProjectionRefusalError(
                "exact_lowdin on excited single-ion multiplets requires d_cluster <= 1500 (e.g. shell='t2g3'); "
                "use method='second_order_sw' or downfold_excited_pair_exchange for full 5-orbital excited pairs."
            )
        n_target_eig = min(d_cluster, d12 + 2)
        if d_cluster <= 1500 and not is_ground_pair:
            states, idx_lut, rows, cols, vals = _build_two_site_sparse_coo(m1, m2, t_so_meV)
            m_modes = 2 * m1.n_orb
            b1 = np.asarray(m1.basis_states, dtype=np.int32)
            b2 = np.asarray(m2.basis_states, dtype=np.int32)
            prod_masks = (b1[:, None] | (b2[None, :] << m_modes)).reshape(-1)
            prod_rows = idx_lut[prod_masks]
            v0 = np.zeros((d_cluster, d12), dtype=np.complex128)
            v0[prod_rows, :] = np.kron(v1, v2)
            h_dense = np.zeros((d_cluster, d_cluster), dtype=np.complex128)
            np.add.at(h_dense, (rows, cols), vals)
            h_dense = 0.5 * (h_dense + h_dense.conj().T)
            mean_d = float(np.real(np.trace(h_dense))) / float(d_cluster)
            w_all, v_all = np.linalg.eigh(
                h_dense - mean_d * np.eye(d_cluster, dtype=np.complex128)
            )
            w_all = np.asarray(w_all + mean_d, dtype=np.float64)
            # State-specific target-subspace selection by maximum overlap with V_0
            ov_weights = np.sum(np.abs(v0.conj().T @ v_all) ** 2, axis=0)
            sel_cols = np.sort(np.argsort(ov_weights)[-d12:])
            e_rel_low = np.asarray(w_all[sel_cols] - float(w_all[sel_cols[0]]), dtype=np.float64)
            psi_low = v_all[:, sel_cols]
            other_idx = [idx for idx in range(d_cluster) if idx not in set(int(x) for x in sel_cols)]
            gap_mev = (
                min(min(abs(float(w_all[idx] - ev)) for ev in w_all[sel_cols]) for idx in other_idx)
                if other_idx
                else float("inf")
            )
        elif d_cluster <= 1500:
            states, idx_lut, rows, cols, vals = _build_two_site_sparse_coo(m1, m2, t_so_meV)
            m_modes = 2 * m1.n_orb
            b1 = np.asarray(m1.basis_states, dtype=np.int32)
            b2 = np.asarray(m2.basis_states, dtype=np.int32)
            prod_masks = (b1[:, None] | (b2[None, :] << m_modes)).reshape(-1)
            prod_rows = idx_lut[prod_masks]
            v0 = np.zeros((d_cluster, d12), dtype=np.complex128)
            v0[prod_rows, :] = np.kron(v1, v2)
            h_dense = np.zeros((d_cluster, d_cluster), dtype=np.complex128)
            np.add.at(h_dense, (rows, cols), vals)
            h_dense = 0.5 * (h_dense + h_dense.conj().T)
            mean_d = float(np.real(np.trace(h_dense))) / float(d_cluster)
            w_all, v_all = np.linalg.eigh(
                h_dense - mean_d * np.eye(d_cluster, dtype=np.complex128)
            )
            w_low_ext = np.asarray(w_all[:n_target_eig] + mean_d, dtype=np.float64)
            v_low_ext = v_all[:, :n_target_eig]
            e_rel_low = np.asarray(w_low_ext[:d12] - float(w_low_ext[0]), dtype=np.float64)
            gap_mev = (
                float(w_low_ext[d12] - w_low_ext[d12 - 1])
                if w_low_ext.size > d12
                else float("inf")
            )
            psi_low = v_low_ext[:, :d12]
        else:
            w_low_ext, v_low_ext, v0, k_diag = _block_krylov_two_site_sector_factored(
                m1, m2, t_so_meV, v1, v2, n_target_eig, return_diagnostics=True
            )
            e_rel_low = np.asarray(w_low_ext[:d12] - float(w_low_ext[0]), dtype=np.float64)
            gap_mev = (
                float(w_low_ext[d12] - w_low_ext[d12 - 1])
                if w_low_ext.size > d12
                else float("inf")
            )
            psi_low = v_low_ext[:, :d12]
            gap_res_rel = float(k_diag["gap_residual_meV"]) / max(1.0, abs(gap_mev))
            if (not k_diag["converged"]) and (
                float(k_diag["gap_rel_change"]) > 5.0e-4 or gap_res_rel > 0.05
            ):
                krylov_gap_warn = (
                    f"Bond {bond_label!r}: Block Krylov excitation_gap_meV={gap_mev:.3g} meV "
                    f"did not converge within {k_diag['max_block_steps']} steps "
                    f"(first excluded state residual={k_diag['gap_residual_meV']:.3g} meV, "
                    f"last step rel change={k_diag['gap_rel_change']:.3g})."
                )

        # Löwdin symmetric canonical projection: S = V_0^dag Psi_low = U_S Sigma_S W_S^dag
        s_ov = v0.conj().T @ psi_low
        u_s, sig_s, wt_s = np.linalg.svd(s_ov)
        sigma_min = float(np.min(sig_s))
        leak_w = max(0.0, float(1.0 - np.sum(sig_s * sig_s) / float(d12)))
        u_eff = u_s @ wt_s
        h_eff = u_eff @ np.diag(e_rel_low.astype(np.complex128)) @ u_eff.conj().T
        if u_site2_common is not None:
            h_eff = u_site2_common @ h_eff @ u_site2_common.conj().T
        h_eff = 0.5 * (h_eff + h_eff.conj().T)

        # Measure covalent bond magnetic-moment dressing: compare dressed V_tilde = Psi_low U_eff^dag
        # total magnetic moment M_1 + M_2 against bare V_0 total magnetic moment!
        v_dressed = psi_low @ u_eff.conj().T
        # Lift M_z^(1) + M_z^(2) onto V_dressed vs V_0 using leakage/covalency norm:
        # Note V_0^dag V_dressed = U_S Sigma_S U_S^dag => mean singular value Tr(Sigma_S)/d12 measures covalent dressing!
        moment_renorm = float(np.mean(sig_s))
        dec = _decompose_two_site_spin_hamiltonian(h_eff, s1, s2, bond_axis=axis)
        t4_diff = float(np.max(np.abs(dec["exchange_tensor_meV"] - j_sw_mat)))
        mean_shift_mev = float(np.real(np.trace(h_sw))) / float(d12)
        used_method = "exact_lowdin"
    else:
        w_sw = np.linalg.eigvalsh(h_sw)
        mean_shift_mev = float(np.real(np.trace(h_sw))) / float(d12)
        e_rel_low = np.asarray(w_sw - float(w_sw[0]), dtype=np.float64)
        h_eff = h_sw - float(w_sw[0]) * np.eye(d12, dtype=np.complex128)
        gap_mev = ct_gap_sw
        leak_w = max(0.0, leak_sw)
        sigma_min = math.sqrt(max(0.0, 1.0 - leak_w))
        moment_renorm = sigma_min
        dec = dec_sw
        t4_diff = None
        used_method = "second_order_sw"

    spread = float(e_rel_low[-1] - e_rel_low[0])
    ratio = 0.0 if math.isinf(gap_mev) else (spread / max(gap_mev, 1.0e-15))
    warnings: List[str] = []
    if krylov_gap_warn is not None:
        warnings.append(krylov_gap_warn)
    passed = True

    if gap_mev < float(min_gap_meV):
        passed = False
        msg = (
            f"Bond {bond_label!r}: 2-site low-energy manifold collided with excited/charge-transfer state "
            f"(Delta_gap = {gap_mev:.3e} meV < {min_gap_meV:.3e} meV)."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    if leak_w > float(max_leakage_weight) or sigma_min < float(min_overlap_sv):
        passed = False
        msg = (
            f"Bond {bond_label!r}: covalent/charge-transfer leakage weight w_leak = {leak_w:.4f} "
            f"(sigma_min = {sigma_min:.4f}) exceeds localized-spin guardrail "
            f"(max_leakage_weight = {max_leakage_weight:.2f}, min_overlap_sv = {min_overlap_sv:.2f})."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    gap_k = float("inf") if math.isinf(gap_mev) else (gap_mev * MEV_TO_K)
    cert = ProjectionCertificate(
        stage_kind=StageKind.SUBSPACE_PROJECTION,
        source_dim=d_cluster,
        target_dim=d12,
        effective_spin=s1,
        subspace_energy_spread_meV=spread,
        excitation_gap_meV=gap_mev,
        excitation_gap_K=gap_k,
        spread_to_gap_ratio=ratio,
        min_singular_value=sigma_min,
        leakage_weight=leak_w,
        valid_below_temperature_K=(float("inf") if math.isinf(gap_k) else 0.20 * gap_k),
        passed_guardrail=passed,
        warnings=tuple(warnings),
    )

    return BondExchangeResult(
        bond_label=str(bond_label),
        bond_axis=axis,
        method_used=used_method,
        cluster_hilbert_dim=d_cluster,
        hopping_matrix_meV=t_mat_meV,
        effective_hamiltonian_meV=h_eff,
        cluster_low_energies_meV=e_rel_low,
        exchange_tensor_meV=dec["exchange_tensor_meV"],
        J_meV=float(dec["J_meV"]),
        K_meV=float(dec["K_meV"]),
        Gamma_meV=float(dec["Gamma_meV"]),
        Gamma_prime_meV=float(dec["Gamma_prime_meV"]),
        delta_J_perp_meV=float(dec["delta_J_perp_meV"]),
        dm_vector_meV=dec["dm_vector_meV"],
        J_biquadratic_meV=float(dec["J_biquadratic_meV"]),
        J_spin1_haldane_meV=float(dec["J_spin1_haldane_meV"]),
        beta_bq=float(dec["beta_bq"]),
        higher_multipolar_residual_meV=float(dec["higher_multipolar_residual_meV"]),
        second_order_sw_tensor_meV=j_sw_mat,
        higher_order_t4_correction_meV=t4_diff,
        dressed_bond_moment_renormalization=moment_renorm,
        certificate=cert,
        mean_energy_shift_meV=mean_shift_mev,
    )


# ============================================================================
# 4. Stage 4 (`lattice`) Bridge & Declarative Staged Pipeline Runner
# ============================================================================


def _rotate_g_metadata_to_lattice_spin_frame(meta: Dict[str, Any], r_spin: np.ndarray) -> None:
    """
    Records the spin-frame rotation `S = R S'` of a lattice spec and rewrites its g tensors to `g R`, so that every solver
    that forms moments as `g <S'>` or `g chi_S' g^T` returns them in the crystal (cubic) frame.
    """
    r = np.asarray(r_spin, dtype=np.float64).reshape(3, 3)
    od = dict(meta["operator_dictionary"])
    for key in ("g_tensor", "g_tensor_signed"):
        if od.get(key) is not None:
            od[key] = (np.asarray(od[key], dtype=np.float64).reshape(3, 3) @ r).tolist()
    meta["operator_dictionary"] = od
    if meta.get("moment_g_tensor") is not None:
        meta["moment_g_tensor"] = (np.asarray(meta["moment_g_tensor"], dtype=np.float64) @ r).tolist()
    meta["spin_frame_rotation"] = r.tolist()


def build_lattice_spec_from_downfolding(
    projection: ProjectedMultipletResult,
    bonds: Mapping[str, BondExchangeResult],
    lattice_stage: Mapping[str, Any],
) -> SpinModelSpec:
    """
    Translates Stage 2 (`projection`) and Stage 3 (`bonds`) outputs [in `meV`] plus a
    declarative Stage 4 (`lattice_stage`) configuration (with magnetic fields in **Tesla**)
    into a `SpinModelSpec` preserving anisotropic `g`-tensors, `mu_B` (`meV / T`), ZFS,
    and full provenance metadata.
    """
    if not bonds:
        raise ValueError("At least one downfolded bond is required to construct a lattice SpinModelSpec.")

    valid_lat_keys = {
        "stage", "family", "solver", "l1", "l2", "l3", "n_sites", "sites",
        "boundary", "bc_x", "bc_y", "vacancy_sites", "sz_target",
        "B_cubic_T", "B_T", "B_cubic", "B_cryst_T", "B_cryst",
        "B_spherical_cryst_T", "B_spherical_cryst", "J3", "energy_unit",
        "chi_max", "n_sweeps", "n_trials", "compute_gap", "use_cpp", "seed",
        "local_multiplet_expansion", "d_keep", "keep", "energy_window_meV",
        "bonds", "bond_j_tensors_meV", "J_exchange_meV", "J", "exchange_generator",
        "lattice_vectors_angstrom", "positions_angstrom",
    }
    unk_lat = sorted(set(lattice_stage.keys()) - valid_lat_keys)
    if unk_lat:
        raise ValueError(
            f"Unknown key(s) in lattice stage: {unk_lat}; supported keys: {sorted(valid_lat_keys)}."
        )

    fam_raw = str(lattice_stage.get("family", "jkgamma_j3")).strip().lower()
    od = projection.operator_dictionary
    s_eff = od.effective_spin
    g_ab, g_c = od.g_honeycomb_ab_c
    lat_warnings: List[str] = []

    # Extract external magnetic field in Tesla (supports B_cubic_T / B_T / B_cryst_T / B_spherical_cryst_T)
    field_specs: List[Tuple[str, np.ndarray]] = []
    for fk in ("B_cubic_T", "B_T", "B_cubic"):
        if fk in lattice_stage and lattice_stage[fk] is not None:
            field_specs.append((fk, np.asarray(lattice_stage[fk], dtype=np.float64).reshape(3)))
    for fk in ("B_cryst_T", "B_cryst"):
        if fk in lattice_stage and lattice_stage[fk] is not None:
            field_specs.append((fk, CRYST_TO_CUBIC_MATRIX @ np.asarray(lattice_stage[fk], dtype=np.float64).reshape(3)))
    for fk in ("B_spherical_cryst_T", "B_spherical_cryst"):
        if fk in lattice_stage and lattice_stage[fk] is not None:
            b_sph_v = lattice_stage[fk]
            bm, th_d, ph_d = float(b_sph_v[0]), float(b_sph_v[1]), float(b_sph_v[2])
            th, ph = math.radians(th_d), math.radians(ph_d)
            bc = bm * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
            field_specs.append((fk, CRYST_TO_CUBIC_MATRIX @ bc))
    if len(field_specs) > 1:
        ref_k, ref_v = field_specs[0]
        for fk, fv in field_specs[1:]:
            if float(np.linalg.norm(fv - ref_v)) > 1.0e-9:
                raise ValueError(
                    f"Conflicting magnetic field specifications in lattice stage: "
                    f"{ref_k}={ref_v.tolist()} vs {fk}={fv.tolist()} (cubic frame, T)."
                )
    b_cubic_vec_T = field_specs[0][1] if field_specs else np.zeros(3, dtype=np.float64)

    # Common geometry args forwarded to SpinModelSpec
    geom_kwargs: Dict[str, Any] = {}
    for k in ("l1", "l2", "l3", "n_sites", "boundary", "bc_x", "bc_y", "vacancy_sites", "sz_target"):
        if k in lattice_stage and lattice_stage[k] is not None:
            geom_kwargs[k] = lattice_stage[k]

    nn_bonds = {k: v for k, v in bonds.items() if k.lower() not in ("j3", "third", "3rd")}
    j3_bond = bonds.get("j3", bonds.get("third", bonds.get("3rd")))
    j3_mev = (
        float(j3_bond.J_isotropic_trace_meV if hasattr(j3_bond, "J_isotropic_trace_meV") else j3_bond.J_meV)
        if j3_bond is not None
        else energy_to_mev(
            float(lattice_stage.get("J3", 0.0)),
            str(lattice_stage.get("energy_unit", "meV")),
        )
    )

    rep_bonds = list(nn_bonds.values()) if nn_bonds else list(bonds.values())
    b_rep = rep_bonds[0]

    provenance_meta: Dict[str, Any] = {
        "downfolded_pipeline": True,
        "energy_unit": "meV",
        "field_unit": "T",
        "B_cubic_T": [float(x) for x in b_cubic_vec_T],
        "single_ion_shell": projection.ion_result.spec.shell,
        "projection_certificate": projection.certificate.to_dict(),
        "operator_dictionary": od.to_summary_dict(),
        "exchange_bonds": {k: v.to_summary_dict() for k, v in bonds.items()},
        "pipeline_warnings": lat_warnings,
    }
    if "lattice_vectors_angstrom" in lattice_stage:
        provenance_meta["lattice_vectors_angstrom"] = lattice_stage["lattice_vectors_angstrom"]
    if "positions_angstrom" in lattice_stage:
        provenance_meta["positions_angstrom"] = lattice_stage["positions_angstrom"]

    if len(rep_bonds) > 1:
        j_vals = [float(b.J_meV) for b in rep_bonds]
        k_vals = [float(b.K_meV) for b in rep_bonds]
        g_vals = [float(b.Gamma_meV) for b in rep_bonds]
        is_kh_xyz = fam_raw in ("kitaev_honeycomb", "kitaev", "kitaev_2d") and all(ax in nn_bonds for ax in ("x", "y", "z"))
        if (
            (max(j_vals) - min(j_vals) > 1.0e-4)
            or (not is_kh_xyz and (max(k_vals) - min(k_vals) > 1.0e-4))
            or (max(g_vals) - min(g_vals) > 1.0e-4)
        ):
            lat_warnings.append(
                f"inequivalent_bonds_averaged: {len(rep_bonds)} inequivalent nearest-neighbor bonds "
                f"(J={j_vals}, K={k_vals}) are mapped onto a uniform {fam_raw!r} lattice model."
            )

    if fam_raw in (
        "jkgamma_j3",
        "jkgamma",
        "jk_gamma",
        "kitaev_heisenberg",
        "kh",
        "kitaev_honeycomb",
        "kitaev",
        "kitaev_2d",
    ):
        if abs(s_eff - 0.5) > 1.0e-9:
            raise ProjectionRefusalError(
                f"Honeycomb family {fam_raw!r} requires effective spin S_eff = 1/2, got S_eff = {s_eff}."
            )
        j_avg = float(np.mean([b.J_meV for b in rep_bonds]))
        k_avg = float(np.mean([b.K_meV for b in rep_bonds]))
        g_avg = float(np.mean([b.Gamma_meV for b in rep_bonds]))
        gp_max = float(np.max([abs(b.Gamma_prime_meV) for b in rep_bonds]))
        dm_max = float(np.max([float(np.linalg.norm(b.dm_vector_meV)) for b in rep_bonds]))

        is_kh_fam = fam_raw in ("kitaev_heisenberg", "kh")
        is_kitaev_only = fam_raw in ("kitaev_honeycomb", "kitaev", "kitaev_2d")
        if is_kh_fam and abs(g_avg) > 1.0e-4:
            lat_warnings.append(
                f"dropped_exchange_terms: family {fam_raw!r} does not include off-diagonal Gamma={g_avg:.4g} meV; "
                "use family='jkgamma_j3' to retain Gamma."
            )
        if (is_kh_fam or is_kitaev_only) and abs(j3_mev) > 1.0e-4:
            lat_warnings.append(
                f"dropped_exchange_terms: family {fam_raw!r} does not include J3={j3_mev:.4g} meV; "
                "use family='jkgamma_j3' to retain J3."
            )
        if is_kitaev_only and abs(j_avg) > 1.0e-4:
            lat_warnings.append(
                f"dropped_exchange_terms: family {fam_raw!r} does not include Heisenberg J={j_avg:.4g} meV; "
                "use family='kitaev_heisenberg' or 'jkgamma_j3' to retain J."
            )
        if is_kitaev_only and abs(g_avg) > 1.0e-4:
            lat_warnings.append(
                f"dropped_exchange_terms: family {fam_raw!r} does not include off-diagonal Gamma={g_avg:.4g} meV; "
                "use family='jkgamma_j3' to retain Gamma."
            )
        if gp_max > 1.0e-4 or dm_max > 1.0e-4:
            lat_warnings.append(
                f"dropped_exchange_terms: family {fam_raw!r} drops Gamma' (max {gp_max:.4g} meV) / DM (max {dm_max:.4g} meV)."
            )

        spec_kwargs: Dict[str, Any] = {
            "family": fam_raw,
            "J": 0.0 if is_kitaev_only else j_avg,
            "K": k_avg,
            "Gamma": 0.0 if (is_kh_fam or is_kitaev_only) else g_avg,
            "J3": 0.0 if (is_kh_fam or is_kitaev_only) else j3_mev,
            "g_ab": float(g_ab),
            "g_c": float(g_c),
            "mu_b": float(MUB_MEV_PER_T),
            "metadata": provenance_meta,
            **geom_kwargs,
        }
        if np.max(np.abs(uniaxial_g_tensor_cubic(float(g_ab), float(g_c)) - od.g_tensor)) > 1.0e-6 * np.max(np.abs(od.g_tensor)):
            # `g_ab`, `g_c` hold only the part that is uniaxial about [111]: the field term needs the whole tensor, as the moments do.
            provenance_meta["g_tensor_override"] = [[float(x) for x in g_row] for g_row in od.g_tensor]
            del spec_kwargs["g_ab"], spec_kwargs["g_c"]
        # Support bond-directional Kx, Ky, Kz if x, y, z bonds were individually downfolded on kitaev_honeycomb
        if fam_raw in ("kitaev_honeycomb", "kitaev", "kitaev_2d") and all(
            ax in nn_bonds for ax in ("x", "y", "z")
        ):
            spec_kwargs["Kx"] = float(nn_bonds["x"].K_meV)
            spec_kwargs["Ky"] = float(nn_bonds["y"].K_meV)
            spec_kwargs["Kz"] = float(nn_bonds["z"].K_meV)

        if field_specs:
            spec_kwargs["B_cubic"] = tuple(float(x) for x in b_cubic_vec_T)
        return SpinModelSpec(**spec_kwargs)

    if fam_raw in ("heisenberg_xyz_chain", "heisenberg", "xyz", "heisenberg_chain"):
        if abs(s_eff - 0.5) > 1.0e-9:
            raise ProjectionRefusalError(
                f"Spin-1/2 chain {fam_raw!r} requires S_eff = 1/2, got S_eff = {s_eff}."
            )
        j_ten = np.mean([np.asarray(b.exchange_tensor_meV, dtype=np.float64) for b in rep_bonds], axis=0)
        dm_vec = np.mean([np.asarray(b.dm_vector_meV, dtype=np.float64) for b in rep_bonds], axis=0)
        j_sym = 0.5 * (j_ten + j_ten.T)
        off_diag_sym = float(np.max(np.abs(j_sym - np.diag(np.diag(j_sym)))))
        # The field term below holds the signed g tensor, so the moment does too: `M = -g_signed S` is along the field for either sign of det(g).
        provenance_meta["moment_g_tensor"] = (-np.asarray(od.g_tensor_signed)).tolist()
        if off_diag_sym > 1.0e-12:
            j_eigs, r_spin = np.linalg.eigh(j_sym)
            if float(np.linalg.det(r_spin)) < 0.0:
                r_spin[:, -1] *= -1.0
            jx_val, jy_val, jz_val = float(j_eigs[0]), float(j_eigs[1]), float(j_eigs[2])
            dm_rot = r_spin.T @ dm_vec
            _rotate_g_metadata_to_lattice_spin_frame(provenance_meta, r_spin)
        else:
            r_spin = np.eye(3, dtype=np.float64)
            jx_val, jy_val, jz_val = float(j_sym[0, 0]), float(j_sym[1, 1]), float(j_sym[2, 2])
            dm_rot = dm_vec
        h_eff_mev = -MUB_MEV_PER_T * (b_cubic_vec_T @ od.g_tensor_signed)
        h_eff_rot = r_spin.T @ h_eff_mev
        b_cub_arg = (
            (float(h_eff_rot[0]), float(h_eff_rot[1]), float(h_eff_rot[2]))
            if float(np.linalg.norm(h_eff_rot)) > 1.0e-15
            else None
        )
        return SpinModelSpec(
            family="heisenberg_xyz_chain",
            Jx=jx_val,
            Jy=jy_val,
            Jz=jz_val,
            Dm=(float(dm_rot[0]), float(dm_rot[1]), float(dm_rot[2])),
            B_cubic=b_cub_arg,
            mu_b=1.0,
            metadata=provenance_meta,
            **geom_kwargs,
        )

    if fam_raw in ("spin1_haldane_chain", "spin1", "haldane", "aklt"):
        if abs(s_eff - 1.0) > 1.0e-9:
            raise ProjectionRefusalError(
                f"Spin-1 chain {fam_raw!r} requires S_eff = 1.0 (triplet projection), got S_eff = {s_eff}."
            )
        r_spin = np.eye(3, dtype=np.float64)
        d_aniso_val = float(od.zfs_D_meV)
        # Rotate spin frame to align the single-ion uniaxial ZFS principal axis with local z'
        if "H_eff_meV" in od.effective_operators:
            h_ion_eff = np.asarray(od.effective_operators["H_eff_meV"], dtype=np.complex128)
            h_ion_tr = h_ion_eff - (np.trace(h_ion_eff) / 3.0) * np.eye(3, dtype=np.complex128)
            if float(np.linalg.norm(h_ion_tr)) > 1.0e-10:
                sm1 = spin_matrices(1.0)
                s_ops = [sm1["Sx"], sm1["Sy"], sm1["Sz"]]
                d_ten = np.zeros((3, 3), dtype=np.float64)
                for a in range(3):
                    d_ten[a, a] = float(np.real(np.trace(h_ion_tr @ (s_ops[a] @ s_ops[a]))))
                    for b in range(a + 1, 3):
                        ab = 0.5 * float(np.real(np.trace(h_ion_tr @ (s_ops[a] @ s_ops[b] + s_ops[b] @ s_ops[a]))))
                        d_ten[a, b] = d_ten[b, a] = ab
                d_evals, d_vecs = np.linalg.eigh(d_ten)
                # Identify the unique principal axis (eigenvalue farthest from the other two)
                gaps_p = [
                    abs(d_evals[0] - 0.5 * (d_evals[1] + d_evals[2])),
                    abs(d_evals[1] - 0.5 * (d_evals[0] + d_evals[2])),
                    abs(d_evals[2] - 0.5 * (d_evals[0] + d_evals[1])),
                ]
                i_ax = int(np.argmax(gaps_p))
                perp_idx = [k for k in range(3) if k != i_ax]
                d_par = float(d_evals[i_ax])
                d_perp = 0.5 * float(d_evals[perp_idx[0]] + d_evals[perp_idx[1]])
                d_aniso_val = d_par - d_perp
                e_rhomb = 0.5 * abs(float(d_evals[perp_idx[0]] - d_evals[perp_idx[1]]))
                if e_rhomb > 1.0e-3 * max(1.0, abs(d_aniso_val)):
                    raise ProjectionRefusalError(
                        f"spin1_haldane_chain supports only uniaxial ZFS (D), but projected single-ion "
                        f"ZFS tensor has non-negligible rhombic term E = {e_rhomb:.4g} meV (D = {d_aniso_val:.4g} meV)."
                    )
                r_spin = np.column_stack([d_vecs[:, perp_idx[0]], d_vecs[:, perp_idx[1]], d_vecs[:, i_ax]])
                if float(np.linalg.det(r_spin)) < 0.0:
                    r_spin[:, 0] *= -1.0
                if float(np.linalg.norm(r_spin - np.eye(3))) > 1.0e-10:
                    _rotate_g_metadata_to_lattice_spin_frame(provenance_meta, r_spin)

        j_s1_avg = float(np.mean([float(b.J_spin1_haldane_meV) for b in rep_bonds]))
        jbq_avg = float(np.mean([float(b.J_spin1_haldane_meV) * float(b.beta_bq) for b in rep_bonds]))
        beta_s1_avg = (jbq_avg / j_s1_avg) if abs(j_s1_avg) > 1.0e-15 else 0.0

        # Warn if non-negligible exchange anisotropy or DM interaction is dropped by isotropic spin1_haldane_chain
        max_aniso_dropped = 0.0
        max_dm_dropped = 0.0
        for b in rep_bonds:
            j_ten_b = np.asarray(b.exchange_tensor_meV, dtype=np.float64)
            j_iso_b = float(np.trace(j_ten_b)) / 3.0
            max_aniso_dropped = max(max_aniso_dropped, float(np.linalg.norm(j_ten_b - j_iso_b * np.eye(3))))
            max_dm_dropped = max(max_dm_dropped, float(np.linalg.norm(np.asarray(b.dm_vector_meV, dtype=np.float64))))
        if max(max_aniso_dropped, max_dm_dropped) > 1.0e-3 * max(1.0e-6, abs(j_s1_avg)):
            lat_warnings.append(
                f"spin1_haldane_chain supports only isotropic bilinear/biquadratic exchange (J={j_s1_avg:.4g} meV); "
                f"dropped anisotropic exchange (||J_aniso||_F={max_aniso_dropped:.4g} meV) and DM vector "
                f"(||D||={max_dm_dropped:.4g} meV)."
            )

        h_eff_mev = MUB_MEV_PER_T * (b_cubic_vec_T @ od.g_tensor)
        h_eff_rot = r_spin.T @ h_eff_mev
        b_cub_s1 = (
            (float(h_eff_rot[0]), float(h_eff_rot[1]), float(h_eff_rot[2]))
            if float(np.linalg.norm(h_eff_rot)) > 1.0e-15
            else None
        )
        return SpinModelSpec(
            family="spin1_haldane_chain",
            J=j_s1_avg,
            beta_bq=beta_s1_avg,
            D_aniso=d_aniso_val,
            B_cubic=b_cub_s1,
            g_ab=1.0,
            g_c=1.0,
            mu_b=1.0,
            metadata=provenance_meta,
            **geom_kwargs,
        )

    raise ValueError(
        f"Unsupported downfolding target lattice family {fam_raw!r}; supported spin families: "
        f"'jkgamma_j3', 'kitaev_heisenberg', 'kitaev_honeycomb', 'heisenberg_xyz_chain', 'spin1_haldane_chain'."
    )


@dataclass
class DownfoldingPipelineResult:
    """
    Complete multi-stage execution record for `single_ion -> project -> exchange [-> lattice] [-> observe]`,
    keeping exact stages (`exact_solver`) separated from projections (`subspace_projection`)
    and mapping many-body observables back into physical experimental units via `OperatorDictionary`.
    """

    single_ion: SingleIonResult
    projection: ProjectedMultipletResult
    exchange_bonds: Dict[str, BondExchangeResult]
    lattice_spec: SpinModelSpec | None
    lattice_result: Dict[str, Any] | None
    experimental_observables: Dict[str, Any]
    stage_ledger: List[Dict[str, Any]]
    all_certificates_valid: bool
    warnings: Tuple[str, ...] = ()
    ftlm_result: FTLMResult | None = None
    thermo_result: FTLMResult | PurificationResult | METTSResult | None = None
    observations: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "all_certificates_valid": bool(self.all_certificates_valid),
            "warnings": list(self.warnings),
            "stage_ledger": self.stage_ledger,
            "projection": self.projection.to_summary_dict(),
            "exchange_bonds": {k: v.to_summary_dict() for k, v in self.exchange_bonds.items()},
            "experimental_observables": self.experimental_observables,
            "observations": self.observations,
        }


def _run_stage5_lattice_thermodynamics(
    spec: SpinModelSpec,
    temps_arr: np.ndarray,
    *,
    obs_cfg: Mapping[str, Any],
    compute_susceptibility: bool,
) -> FTLMResult | PurificationResult | METTSResult:
    """
    Dispatches Stage-5 finite-temperature lattice thermodynamics across:
      - `'exact_full'` / `'ftlm'` (Kubo FTLM for `P <= 18` spin-1/2 or `L_active <= 9` Spin-1),
      - `'purification'` (sign-problem-free `d = 2, 3` super-site MPS Purification with Hauschild
        ancilla gauges & bilateral Choi-conjugate frames, automatically chosen by `'auto'` whenever
        `P > 18` or `L_active > 9` exceeds FTLM's statevector ceiling),
      - `'metts'` (pure-state Minimally Entangled Typical Thermal States with Wootters-Fields /
        Pauli MUB collapse and CRN Boltzmann-reweighted Kubo susceptibility).
    """
    ft_cfg = dict(obs_cfg.get("ftlm", {}) or {})
    pu_cfg = dict(obs_cfg.get("purification", {}) or {})
    mt_cfg = dict(obs_cfg.get("metts", {}) or {})

    if "thermo_method" in obs_cfg and obs_cfg["thermo_method"] is not None:
        raw_m = str(obs_cfg["thermo_method"]).strip().lower()
    elif "purification" in obs_cfg and obs_cfg["purification"] is not None:
        raw_m = "purification"
    elif "metts" in obs_cfg and obs_cfg["metts"] is not None:
        raw_m = "metts"
    else:
        raw_m = str(ft_cfg.get("method", obs_cfg.get("ftlm_method", "auto"))).strip().lower()

    if spec.is_spin1:
        n_act = int(spec.resolved_n_sites()) - len(set(int(v) for v in spec.vacancy_sites))
        exceeds_ftlm = n_act > 9
    else:
        exceeds_ftlm = int(spec.P) > 18

    if raw_m == "auto":
        chosen = "purification" if exceeds_ftlm else "ftlm_auto"
    elif raw_m in ("exact_full", "exact", "ftlm"):
        chosen = raw_m
    elif raw_m in ("purification", "mps_purification", "tfd"):
        chosen = "purification"
    elif raw_m == "metts":
        chosen = "metts"
    elif raw_m in ("sector_ftlm", "exact_sector_lehmann", "sector_lehmann", "sector_auto", "sectors"):
        chosen = raw_m
    else:
        raise ValueError(
            f"Unknown Stage-5 thermo_method {raw_m!r}; expected 'auto', 'exact_full', 'ftlm', "
            f"'sector_ftlm', 'exact_sector_lehmann', 'purification', or 'metts'."
        )

    if chosen in ("sector_ftlm", "exact_sector_lehmann", "sector_lehmann", "sector_auto", "sectors"):
        from .sectors import SectorDecomposition, SectorResolvedThermalSolver

        sec_cfg = dict(obs_cfg.get("sector", obs_cfg.get("sectors", {})) or {})
        sym_req = str(sec_cfg.get("symmetry", "auto")).strip().lower()
        if sym_req in ("kitaev_z2_flux", "kitaev_flux", "z2_flux") or (
            sym_req == "auto" and spec.family == "kitaev_honeycomb"
        ):
            decomp = SectorDecomposition.from_kitaev_flux(spec)
        else:
            decomp = SectorDecomposition.from_u1_sz(spec)
        sec_m = (
            "exact_sector_lehmann"
            if chosen in ("exact_sector_lehmann", "sector_lehmann")
            else ("sector_ftlm" if chosen == "sector_ftlm" else "auto")
        )
        return SectorResolvedThermalSolver(decomp).solve(
            temps_arr,
            method=sec_m,
            compute_susceptibility=compute_susceptibility,
            include_van_vleck=True,
            exact_sector_dim_cutoff=int(sec_cfg.get("exact_sector_dim_cutoff", ft_cfg.get("exact_dim_threshold", 128))),
            krylov_dim=int(sec_cfg.get("krylov_dim", ft_cfg.get("n_krylov", 40))),
            n_samples_per_sector=int(sec_cfg.get("n_samples_per_sector", ft_cfg.get("n_samples", 12))),
            n_deflate=int(sec_cfg.get("n_deflate", ft_cfg.get("n_deflate", 4))),
            seed=int(sec_cfg.get("seed", ft_cfg.get("seed", 42))),
        )

    if chosen == "purification":
        chi_p = int(pu_cfg.get("chi_max", obs_cfg.get("thermo_chi_max", 24)))
        gauge_p = str(pu_cfg.get("ancilla_gauge", obs_cfg.get("ancilla_gauge", "auto"))).strip().lower()
        if gauge_p == "auto":
            # Respect U(1) block speedup on U(1)-conserving 1D chains; use Hauschild U(4) on frustrated/2D models
            gauge_p = "hauschild_u1" if (spec.family in ("heisenberg_xyz_chain", "spin1_haldane_chain")) else "hauschild_u4"
            # Fall back cleanly if transverse/DM terms break U(1)
            if spec.family == "heisenberg_xyz_chain" and (
                (spec.Jx is not None and spec.Jy is not None and abs(float(spec.Jx) - float(spec.Jy)) > 1.0e-12)
                or (spec.Dm is not None and any(abs(float(x)) > 1.0e-12 for x in spec.Dm[:2]))
            ):
                gauge_p = "hauschild_u4"
            if spec.family == "spin1_haldane_chain" and spec.hx is not None and abs(float(spec.hx)) > 1.0e-12:
                gauge_p = "hauschild_u4"
        p_frame = pu_cfg.get("physical_frame", obs_cfg.get("physical_frame", None))
        return run_purification_thermodynamics(
            spec,
            temps_arr,
            chi_max=chi_p,
            ancilla_gauge=gauge_p,
            physical_frame=p_frame,
            use_u1_symmetry=pu_cfg.get("use_u1_symmetry", "auto"),
            evolver=str(pu_cfg.get("evolver", "auto")),
            dbeta_max=pu_cfg.get("dbeta_max", None),
            compute_susceptibility=compute_susceptibility,
            use_cpp=bool(pu_cfg.get("use_cpp", obs_cfg.get("use_cpp", True))),
        )

    if chosen == "metts":
        chi_m = int(mt_cfg.get("chi_max", obs_cfg.get("thermo_chi_max", 16)))
        return run_metts_thermodynamics(
            spec,
            temps_arr,
            chi_max=chi_m,
            n_samples=int(mt_cfg.get("n_samples", obs_cfg.get("metts_n_samples", 20))),
            n_warmup=int(mt_cfg.get("n_warmup", obs_cfg.get("metts_n_warmup", 4))),
            n_jackknife_blocks=int(mt_cfg.get("n_jackknife_blocks", 5)),
            evolver=str(mt_cfg.get("evolver", "auto")),
            dbeta_max=mt_cfg.get("dbeta_max", None),
            compute_susceptibility=compute_susceptibility,
            seed=int(mt_cfg.get("seed", 42)),
            use_cpp=bool(mt_cfg.get("use_cpp", obs_cfg.get("use_cpp", True))),
        )

    ft_method = "auto" if chosen == "ftlm_auto" else chosen
    return run_ftlm_thermodynamics(
        spec,
        temps_arr,
        compute_susceptibility=compute_susceptibility,
        method=ft_method,
        exact_dim_threshold=int(ft_cfg.get("exact_dim_threshold", 1024)),
        n_samples=int(ft_cfg.get("n_samples", 20)),
        n_krylov=int(ft_cfg.get("n_krylov", 45)),
        n_deflate=int(ft_cfg.get("n_deflate", 8)),
        seed=int(ft_cfg.get("seed", 42)),
    )


def _couplings_of_a_relaxing_nucleus(dynamics: Mapping[str, Any], nmr: Mapping[str, Any]) -> Dict[str, Any]:
    """
    The hyperfine couplings of 1 / T1: each of the two from the settings of the dynamics, else from those of the NMR. There `hyperfine_T_per_muB`
    also belongs to the static internal field, and beside `hyperfine_bonds` only to it. The run refuses both, also one from each of the two.
    """
    bonds = dynamics.get("hyperfine_bonds", nmr.get("hyperfine_bonds"))
    of_own_site = dynamics.get("hyperfine_T_per_muB", nmr.get("hyperfine_T_per_muB") if bonds is None else None)
    return {"hyperfine_bonds": bonds, "hyperfine_T_per_muB": of_own_site}


def _execute_observe_stage(
    obs_cfg: Mapping[str, Any],
    *,
    ion_res: SingleIonResult,
    proj_res: ProjectedMultipletResult,
    bonds_out: Mapping[str, BondExchangeResult],
    lat_cfg: Mapping[str, Any] | None,
    lat_spec: SpinModelSpec | None,
    lme_model: Any | None = None,
    exp_obs: Dict[str, Any],
    all_warnings: List[str],
    strict: bool = True,
) -> Tuple[Dict[str, Any], Any | None, Dict[str, Any]]:
    """
    Executes Stage 5 (`stage: "observe"`), converting single-ion or downfolded lattice solutions
    into forward experimental probes:
      - Finite-temperature bulk thermodynamics (`chi_T` + `chi_VV`, `C_T`, `S_T`) via `equipoise.ftlm`
        (or exact full single-ion CEF thermodynamics when no `lattice` stage is requested),
      - Field-swept magnetization `M_H` (`mu_B / ion` and `emu / mol`, including `chi_VV B`),
      - `NMR` / `NQR` Knight-shift `K(T)`, quadrupolar/internal-field lines & Redfield `T_1` modes,
      - `ESR` / `THz-ESR` CW field-swept and frequency-swept spectra,
      - `ODMR` defect quantum-sensor (`NV^-` / `V_B^-`) `Delta PL` contrast spectra.
    """
    valid_obs_keys = {
        "stage", "quantities", "temperatures_K", "fields_T", "field_temperature_K",
        "field_direction", "field_frame", "molecular_field_K",
        "thermo_method", "thermo_chi_max", "ftlm", "ftlm_method", "purification",
        "metts", "metts_n_samples", "metts_n_warmup", "sector", "sectors",
        "ancilla_gauge", "physical_frame", "unkept_cef_thermal_mode", "use_cpp",
        "nmr", "esr", "odmr", "dynamics",
    }
    unk_obs = sorted(set(obs_cfg.keys()) - valid_obs_keys)
    if unk_obs:
        raise ValueError(
            f"Unknown key(s) in observe stage: {unk_obs}; supported keys: {sorted(valid_obs_keys)}."
        )

    valid_quants = {
        "chi_t", "chi", "susceptibility", "thermodynamics",
        "c_t", "s_t", "specific_heat", "entropy",
        "m_h", "magnetization",
        "nmr", "esr", "odmr",
        "dynamics", "sqw", "s_qw", "spin_dynamics", "t1", "nmr_t1",
    }
    raw_quants = obs_cfg.get("quantities", None)
    if raw_quants is not None:
        quants = {str(q).strip().lower() for q in raw_quants}
        unk_quants = sorted(quants - valid_quants)
        if unk_quants:
            raise ValueError(
                f"Unknown quantity name(s) in observe stage 'quantities': {unk_quants}; "
                f"supported quantities: {sorted(valid_quants)}."
            )
    else:
        quants = set()
        if "temperatures_K" in obs_cfg or any(k in obs_cfg for k in ("ftlm", "purification", "metts", "thermo_method")):
            quants.update({"chi_t", "c_t", "s_t"})
        if "fields_T" in obs_cfg:
            quants.add("m_h")
        for k_sub in ("nmr", "esr", "odmr", "dynamics"):
            if k_sub in obs_cfg and obs_cfg[k_sub] is not None:
                quants.add(k_sub)

    # Validate nested sub-dictionary keys in nmr, esr, odmr, dynamics
    _nested_valid = {
        "nmr": {
            "isotope", "knight_shift_tensor", "hyperfine_T_per_muB", "hyperfine_bonds",
            "K_orbital", "temperature_index", "b_ext_T", "b_int_T",
            "nu_Q_MHz", "eta", "K_iso", "K_ax", "K_aniso", "efg_rotation",
            "freqs_MHz", "powder_orientations", "fwhm_MHz",
            "compute_t1", "larmor_freq_MHz",
        },
        "esr": {
            "full_ion", "temperature_K", "freq_GHz", "freq_MHz", "fields_T",
            "direction", "powder_orientations", "fwhm_T", "freqs_GHz", "freqs_MHz",
            "b_ext_T", "fwhm_MHz",
        },
        "odmr": {
            "defect", "host_nitrogen", "zfs_E_GHz", "zfs_D_GHz", "spin", "g_tensor",
            "b_ext_T", "b_int_T", "dipole_displacement_angstrom",
            "freqs_GHz", "freqs_MHz", "fwhm_MHz",
            "standoff_distance_angstrom", "compute_t1",
        },
        "dynamics": {
            "temperatures_K", "omegas_meV", "t_max_meV_inv", "dt_meV_inv",
            "eta_broadening_meV", "chi_cool", "chi_dyn", "method",
            "exact_dim_threshold", "evolver", "q_vectors", "source_sites",
            "nmr_isotope", "hyperfine_bonds", "hyperfine_T_per_muB",
            "field_direction", "larmor_freq_MHz", "nv_standoff_angstrom",
            "use_off_diagonal_correlations", "use_cpp",
        },
    }
    for sub_name, sub_valid in _nested_valid.items():
        sub_dict = obs_cfg.get(sub_name)
        if isinstance(sub_dict, Mapping):
            unk_sub = sorted(set(sub_dict.keys()) - sub_valid)
            if unk_sub:
                raise ValueError(
                    f"Unknown key(s) in observe stage '{sub_name}': {unk_sub}; "
                    f"supported keys: {sorted(sub_valid)}."
                )

    want_chi = bool(
        {"chi_t", "chi", "susceptibility", "thermodynamics"} & quants
        or ("nmr" in obs_cfg and obs_cfg.get("nmr") and "hyperfine_T_per_muB" in obs_cfg["nmr"])
    )
    want_thermo = bool(
        want_chi or ({"c_t", "s_t", "specific_heat", "entropy"} & quants) or "temperatures_K" in obs_cfg
    )
    want_mh = bool(({"m_h", "magnetization"} & quants) or "fields_T" in obs_cfg)

    obs_out: Dict[str, Any] = {}
    thermo_res: Any | None = None
    chi_tensors_vs_T: np.ndarray | None = None
    temps_arr: np.ndarray | None = None
    is_exact_obs = True
    lme_solved: Any | None = None

    from .multiplet_lattice import audit_cef_projection_cutoff, single_ion_cef_lehmann_response

    # Estimate per-site exchange scale [meV] for Condition D dual CEF cutoff audit
    if lme_model is not None:
        ex_scale_audit = float(lme_model.exchange_scale_per_site_meV)
        retained_d_audit = int(lme_model.d_keep)
    else:
        retained_d_audit = int(proj_res.certificate.target_dim)
        if bonds_out:
            max_bond_norm = max(
                float(np.linalg.norm(b.exchange_tensor_meV, ord=2)) * float(max(0.25, proj_res.effective_spin ** 2))
                for b in bonds_out.values()
            )
            z_est = 3.0 if (lat_spec is not None and lat_spec.family in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3")) else 2.0
            ex_scale_audit = z_est * max_bond_norm
        elif lat_spec is not None:
            j_raw = max(
                abs(float(lat_spec.J or 0.0)),
                abs(float(lat_spec.K or 0.0)),
                abs(float(lat_spec.Jx or 0.0)),
                abs(float(lat_spec.Jz or 0.0)),
            )
            ex_scale_audit = 2.0 * j_raw * float(max(0.25, proj_res.effective_spin ** 2))
        else:
            ex_scale_audit = 0.0

    nmr_cfg_peek = dict(obs_cfg.get("nmr", {}) or {})
    odmr_cfg_peek = dict(obs_cfg.get("odmr", {}) or {})
    want_nmr_t1 = bool(
        nmr_cfg_peek.get("compute_t1", False)
        or nmr_cfg_peek.get("hyperfine_bonds") is not None
        or "t1" in quants
        or "nmr_t1" in quants
    )
    want_dyn = bool(
        ({"dynamics", "sqw", "s_qw", "spin_dynamics"} & quants)
        or ("dynamics" in obs_cfg and obs_cfg["dynamics"] is not None)
        or want_nmr_t1
        or (odmr_cfg_peek.get("standoff_distance_angstrom") is not None and bool(odmr_cfg_peek.get("compute_t1", False)))
    )

    if want_thermo or (lme_model is not None and want_dyn):
        temps_arr = np.asarray(
            obs_cfg.get("temperatures_K", [2.0, 10.0, 50.0, 150.0, 300.0]),
            dtype=np.float64,
        ).reshape(-1)
        cef_audit = audit_cef_projection_cutoff(
            ion_res,
            retained_d_audit if (lat_spec is not None or lme_model is not None) else ion_res.dim,
            temperatures_K=temps_arr,
            exchange_scale_meV=ex_scale_audit,
            offdiag_mixing_meV=(lme_model.offdiag_mixing_meV if lme_model is not None else None),
        )
        obs_out["cef_cutoff_audit"] = cef_audit.to_dict()
        if (lat_spec is not None or lme_model is not None) and cef_audit.warnings:
            for w_msg in cef_audit.warnings:
                all_warnings.append(f"Stage 'observe': {w_msg}")

        if lme_model is not None:
            dyn_cfg_lme = dict(obs_cfg.get("dynamics", {}) or {})
            pu_cfg_lme = dict(obs_cfg.get("purification", {}) or {})
            mt_cfg_lme = dict(obs_cfg.get("metts", {}) or {})
            ft_cfg_lme = dict(obs_cfg.get("ftlm", {}) or {})
            if "thermo_method" in obs_cfg and obs_cfg["thermo_method"] is not None:
                lme_m = str(obs_cfg["thermo_method"])
            elif "purification" in obs_cfg and obs_cfg["purification"] is not None:
                lme_m = "purification"
            elif "metts" in obs_cfg and obs_cfg["metts"] is not None:
                lme_m = "metts"
            else:
                lme_m = "auto"
            chi_lme = int(
                pu_cfg_lme.get(
                    "chi_max",
                    mt_cfg_lme.get("chi_max", obs_cfg.get("thermo_chi_max", 24)),
                )
            )
            iso_lme = (
                str(dyn_cfg_lme.get("nmr_isotope", nmr_cfg_peek.get("isotope", "35Cl")))
                if (want_nmr_t1 or "nmr_isotope" in dyn_cfg_lme)
                else None
            )
            b_dir_lme = np.asarray(
                dyn_cfg_lme.get("field_direction", nmr_cfg_peek.get("b_ext_T", (0.0, 0.0, 1.0))),
                dtype=np.float64,
            ).reshape(3)
            if float(np.linalg.norm(b_dir_lme)) <= 1.0e-12:
                b_dir_lme = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            lme_solved = lme_model.solve(
                temps_arr,
                method=lme_m,
                chi_max=chi_lme,
                ancilla_gauge=str(pu_cfg_lme.get("ancilla_gauge", obs_cfg.get("ancilla_gauge", "hauschild_u4"))),
                evolver=str(pu_cfg_lme.get("evolver", mt_cfg_lme.get("evolver", "auto"))),
                dbeta_max=pu_cfg_lme.get("dbeta_max", mt_cfg_lme.get("dbeta_max", None)),
                krylov_dim=int(ft_cfg_lme.get("n_krylov", 40)),
                n_samples=int(mt_cfg_lme.get("n_samples", ft_cfg_lme.get("n_samples", 16))),
                metts_n_warmup=int(mt_cfg_lme.get("n_warmup", 4)),
                seed=int(mt_cfg_lme.get("seed", ft_cfg_lme.get("seed", 42))),
                unkept_cef_thermal_mode=str(obs_cfg.get("unkept_cef_thermal_mode", "residual_vv_only")),
                strict=strict,
                compute_dynamics=want_dyn,
                dynamics_method=str(dyn_cfg_lme.get("method", "auto")),
                chi_cool=int(dyn_cfg_lme.get("chi_cool", chi_lme)),
                chi_dyn=int(dyn_cfg_lme.get("chi_dyn", max(24, chi_lme))),
                t_max_meV_inv=dyn_cfg_lme.get("t_max_meV_inv", _DefaultFloat(6.0)),
                dt_meV_inv=dyn_cfg_lme.get("dt_meV_inv", _DefaultFloat(0.08)),
                source_sites=dyn_cfg_lme.get("source_sites", "auto"),
                q_vectors=dyn_cfg_lme.get("q_vectors", None),
                omegas_meV=dyn_cfg_lme.get("omegas_meV", None),
                eta_broadening_meV=dyn_cfg_lme.get("eta_broadening_meV", None),
                nmr_isotope=iso_lme,
                **_couplings_of_a_relaxing_nucleus(dyn_cfg_lme, nmr_cfg_peek),
                field_direction=b_dir_lme,
                larmor_freq_MHz=float(dyn_cfg_lme.get("larmor_freq_MHz", nmr_cfg_peek.get("larmor_freq_MHz", 0.0))),
                use_off_diagonal_correlations=bool(dyn_cfg_lme.get("use_off_diagonal_correlations", True)),
                use_cpp=bool(obs_cfg.get("use_cpp", True)),
            )
            thermo_res = lme_solved
            obs_out["thermodynamics"] = lme_solved.to_summary_dict()
            # Zero chi_VV double-counting: lme_solved.chi_kubo_tensor_emu_per_mol == chi_retained + chi_unkept_residual_vv!
            chi_tensors_vs_T = lme_solved.chi_kubo_tensor_emu_per_mol
            if not lme_solved.is_exact:
                is_exact_obs = False
        elif lat_spec is not None:
            thermo_res = _run_stage5_lattice_thermodynamics(
                lat_spec,
                temps_arr,
                obs_cfg=obs_cfg,
                compute_susceptibility=want_chi,
            )
            th_dict = thermo_res.to_summary_dict()
            th_dict["cef_cutoff_audit"] = cef_audit.to_dict()
            obs_out["thermodynamics"] = th_dict
            chi_tensors_vs_T = thermo_res.chi_kubo_tensor_emu_per_mol
            if getattr(thermo_res, "is_exact", thermo_res.method_used == "exact_full") is False:
                is_exact_obs = False
        else:
            # Exact full multi-level single-ion CEF thermodynamics
            chi_ion_d = ion_res.susceptibility_tensor_vs_T(
                temps_arr,
                molecular_field_K=obs_cfg.get("molecular_field_K"),
            )
            cs_ion_d = ion_res.thermodynamics_vs_T(temps_arr)
            chi_tensors_vs_T = chi_ion_d["chi_tensor_emu_per_mol"]
            obs_out["thermodynamics"] = {
                "method_used": "single_ion_exact_cef",
                "temperatures_K": temps_arr.tolist(),
                "chi_iso_emu_per_mol": chi_ion_d["chi_iso_emu_per_mol"].tolist(),
                "chi_xx_emu_per_mol": chi_ion_d["chi_xx_emu_per_mol"].tolist(),
                "chi_yy_emu_per_mol": chi_ion_d["chi_yy_emu_per_mol"].tolist(),
                "chi_zz_emu_per_mol": chi_ion_d["chi_zz_emu_per_mol"].tolist(),
                "specific_heat_J_per_mol_K": cs_ion_d["specific_heat_J_per_mol_K"].tolist(),
                "entropy_J_per_mol_K": cs_ion_d["entropy_J_per_mol_K"].tolist(),
                "cef_cutoff_audit": cef_audit.to_dict(),
            }

    if want_mh:
        fields_arr = np.asarray(obs_cfg.get("fields_T", [0.0, 1.0, 3.0, 7.0]), dtype=np.float64).reshape(-1)
        t_mh = float(obs_cfg.get("field_temperature_K", 2.0))
        d_raw = np.asarray(obs_cfg.get("field_direction", (0.0, 0.0, 1.0)), dtype=np.float64).reshape(3)
        if str(obs_cfg.get("field_frame", "cubic")).strip().lower().startswith("cryst"):
            d_raw = CRYST_TO_CUBIC_MATRIX @ d_raw
        u_dir = d_raw / max(float(np.linalg.norm(d_raw)), 1.0e-15)

        if lme_model is not None:
            from .multiplet_lattice import LocalMultipletExpansion

            m_proj_muB_lme: List[float] = []
            m_vecs_muB_lme: List[List[float]] = []
            for b_val in fields_arr:
                b_vec_cur = float(b_val) * u_dir
                lme_b = LocalMultipletExpansion(
                    lme_model.ion_result,
                    d_keep=lme_model.d_keep,
                    num_sites=lme_model.num_sites,
                    bonds=lme_model.bonds,
                    bond_exchange_ops_meV=lme_model.bond_exchange_ops_meV,
                    site_positions=lme_model.site_positions,
                    applied_field_cubic_T=b_vec_cur,
                    offdiag_mixing_meV=lme_model.offdiag_mixing_meV,
                    degeneracy_tol_meV=lme_model.degeneracy_tol_meV,
                )
                rb_lme = lme_b.solve(
                    np.asarray([t_mh], dtype=np.float64),
                    method=str(obs_cfg.get("thermo_method", "auto")),
                    chi_max=int(obs_cfg.get("thermo_chi_max", 24)),
                    use_cpp=bool(obs_cfg.get("use_cpp", True)),
                )
                if not rb_lme.is_exact:
                    is_exact_obs = False
                # Notice: rb_lme.magnetization_per_site_muB already includes unkept residual VV moment when
                # solved via _solve_mps_multilevel; only add vv_ion_unkept when method_used is exact/ftlm!
                if rb_lme.method_used in ("multilevel_purification", "multilevel_metts"):
                    mv_tot = rb_lme.magnetization_per_site_muB[0]
                else:
                    vv_ion_unkept = rb_lme.chi_unkept_residual_vv_emu_per_mol[0] / CHI_ION_MEV_TO_EMU_PER_MOL
                    mv_tot = rb_lme.magnetization_per_site_muB[0] + vv_ion_unkept @ (MUB_MEV_PER_T * b_vec_cur)
                m_vecs_muB_lme.append([float(mv_tot[0]), float(mv_tot[1]), float(mv_tot[2])])
                m_proj_muB_lme.append(float(np.dot(mv_tot, u_dir)))
            obs_out["magnetization_vs_field"] = {
                "temperature_K": t_mh,
                "direction_cubic": [float(x) for x in u_dir],
                "fields_T": fields_arr.tolist(),
                "M_parallel_muB_per_site": m_proj_muB_lme,
                "M_parallel_emu_per_mol": [x * MU_B_PER_ION_TO_EMU_PER_MOL for x in m_proj_muB_lme],
                "M_vector_muB_per_site": m_vecs_muB_lme,
            }
        elif lat_spec is not None and lat_cfg is not None:
            m_proj_muB: List[float] = []
            m_vecs_muB: List[List[float]] = []
            for b_val in fields_arr:
                l_cfg_b = dict(lat_cfg)
                for k_rm in ("B_cryst_T", "B_cryst", "B_spherical_cryst_T", "B_spherical_cryst", "B_T", "B_cubic"):
                    l_cfg_b.pop(k_rm, None)
                l_cfg_b["B_cubic_T"] = tuple(float(x) for x in (float(b_val) * u_dir))
                sp_b = build_lattice_spec_from_downfolding(proj_res, bonds_out, l_cfg_b)
                th_b = _run_stage5_lattice_thermodynamics(
                    sp_b,
                    np.asarray([t_mh], dtype=np.float64),
                    obs_cfg=obs_cfg,
                    compute_susceptibility=False,
                )
                if th_b.method_used != "exact_full":
                    is_exact_obs = False
                mv = th_b.magnetization_per_site_muB[0]
                m_vecs_muB.append([float(mv[0]), float(mv[1]), float(mv[2])])
                m_proj_muB.append(float(np.dot(mv, u_dir)))
            obs_out["magnetization_vs_field"] = {
                "temperature_K": t_mh,
                "direction_cubic": [float(x) for x in u_dir],
                "fields_T": fields_arr.tolist(),
                "M_parallel_muB_per_site": m_proj_muB,
                "M_parallel_emu_per_mol": [x * MU_B_PER_ION_TO_EMU_PER_MOL for x in m_proj_muB],
                "M_vector_muB_per_site": m_vecs_muB,
            }
        else:
            mh_ion = ion_res.magnetization_vs_field(fields_arr, temperature_K=t_mh, direction=u_dir)
            obs_out["magnetization_vs_field"] = {
                "temperature_K": t_mh,
                "direction_cubic": [float(x) for x in u_dir],
                "fields_T": fields_arr.tolist(),
                "M_parallel_muB_per_site": mh_ion["moment_parallel_muB"].tolist(),
                "M_parallel_emu_per_mol": mh_ion["moment_parallel_emu_per_mol"].tolist(),
                "M_vector_muB_per_site": mh_ion["moment_vector_muB"].tolist(),
            }

    # Resolve static site magnetic moment [mu_B] from Stage 4 (if any) for internal hyperfine / stray fields
    m_raw_muB = exp_obs.get("magnetic_moment_total_muB", None)
    m_site_muB = (
        np.zeros(3, dtype=np.float64)
        if m_raw_muB is None
        else np.asarray(m_raw_muB, dtype=np.float64).reshape(3)
    )

    if ("nmr" in obs_cfg and obs_cfg["nmr"] is not None) or ("nmr" in quants):
        nmr_cfg = dict(obs_cfg.get("nmr", {}) or {})
        iso_sym = str(nmr_cfg.get("isotope", "35Cl"))
        k_ten_active: np.ndarray | None = None
        k_vs_t_list: List[float] | None = None
        k_ten_vs_t_list: List[List[List[float]]] | None = None

        has_explicit_temp_or_chi = (
            ("temperatures_K" in obs_cfg and obs_cfg["temperatures_K"] is not None)
            or bool({"chi_t", "chi", "susceptibility", "thermodynamics"} & quants)
        )
        knight_from_chi = False
        if "knight_shift_tensor" in nmr_cfg and nmr_cfg["knight_shift_tensor"] is not None:
            k_ten_active = np.asarray(nmr_cfg["knight_shift_tensor"], dtype=np.float64)
        elif (
            "hyperfine_T_per_muB" in nmr_cfg
            and nmr_cfg["hyperfine_T_per_muB"] is not None
            and chi_tensors_vs_T is not None
            and has_explicit_temp_or_chi
        ):
            a_hf_raw = nmr_cfg["hyperfine_T_per_muB"]
            a_hf_arr = np.asarray(a_hf_raw, dtype=np.float64)
            a_hf_mat = (
                float(a_hf_arr) * np.eye(3)
                if a_hf_arr.ndim == 0
                else (np.diag(a_hf_arr) if a_hf_arr.shape == (3,) else a_hf_arr.reshape(3, 3))
            )
            k_ten_t = knight_shift_from_susceptibility(
                chi_tensors_vs_T,
                a_hf_mat,
                K_orbital=nmr_cfg.get("K_orbital", 0.0),
            )
            k_vs_t_list = (np.trace(k_ten_t, axis1=1, axis2=2) / 3.0).tolist()
            k_ten_vs_t_list = k_ten_t.tolist()
            t_idx = int(nmr_cfg.get("temperature_index", 0))
            k_ten_active = k_ten_t[max(0, min(t_idx, k_ten_t.shape[0] - 1))]
            knight_from_chi = True

        b_ext_nmr = np.asarray(
            nmr_cfg.get("b_ext_T", exp_obs.get("applied_field_cubic_T", (0.0, 0.0, 0.0))),
            dtype=np.float64,
        ).reshape(3)

        if "b_int_T" in nmr_cfg and nmr_cfg["b_int_T"] is not None:
            b_int_nmr = np.asarray(nmr_cfg["b_int_T"], dtype=np.float64).reshape(3)
        elif knight_from_chi:
            # Induced paramagnetic field A chi(T) B_ext is already encoded in K(T);
            # do not double-count with the T=0 ground-state moment m_site_muB.
            b_int_nmr = np.zeros(3, dtype=np.float64)
        elif "hyperfine_T_per_muB" in nmr_cfg and nmr_cfg["hyperfine_T_per_muB"] is not None:
            if m_raw_muB is None:
                if float(np.linalg.norm(b_ext_nmr)) > 1.0e-12:
                    raise ProjectionRefusalError(
                        "NMR internal hyperfine field requested via 'hyperfine_T_per_muB', "
                        "but Stage 4 did not compute 'magnetic_moment_total_muB'; "
                        "provide 'b_int_T' explicitly, supply 'temperatures_K' for finite-T Knight shift K(T), "
                        "or use a solver that computes the static magnetic moment."
                    )
                b_int_nmr = np.zeros(3, dtype=np.float64)
            else:
                a_arr = np.asarray(nmr_cfg["hyperfine_T_per_muB"], dtype=np.float64)
                a_mat = (
                    float(a_arr) * np.eye(3)
                    if a_arr.ndim == 0
                    else (np.diag(a_arr) if a_arr.shape == (3,) else a_arr.reshape(3, 3))
                )
                b_int_nmr = a_mat @ m_site_muB
        else:
            b_int_nmr = np.zeros(3, dtype=np.float64)

        nmr_probe = NMRProbe(
            iso_sym,
            nu_Q_MHz=float(nmr_cfg.get("nu_Q_MHz", 0.0)),
            eta=float(nmr_cfg.get("eta", 0.0)),
            K_iso=float(nmr_cfg.get("K_iso", 0.0)),
            K_ax=float(nmr_cfg.get("K_ax", 0.0)),
            K_aniso=float(nmr_cfg.get("K_aniso", 0.0)),
            knight_shift_tensor=k_ten_active,
            efg_rotation=(
                np.asarray(nmr_cfg["efg_rotation"], dtype=np.float64)
                if nmr_cfg.get("efg_rotation") is not None
                else None
            ),
        )
        nmr_trs = nmr_probe.system.transitions(b_ext_T=b_ext_nmr, b_int_T=b_int_nmr)
        t1_info = nmr_probe.system.spin_lattice_relaxation_modes(
            b_ext_T=b_ext_nmr, b_int_T=b_int_nmr
        )
        nmr_summary: Dict[str, Any] = {
            "isotope": nmr_probe.isotope.symbol,
            "spin_I": nmr_probe.isotope.spin,
            "gamma_MHz_per_T": nmr_probe.isotope.gamma_MHz_per_T,
            "natural_abundance": nmr_probe.isotope.natural_abundance,
            "b_ext_T": b_ext_nmr.tolist(),
            "b_int_T": b_int_nmr.tolist(),
            "knight_shift_iso_vs_T": k_vs_t_list,
            "knight_shift_tensor_vs_T": k_ten_vs_t_list,
            "transitions": nmr_trs,
            "t1_relaxation_modes": t1_info["modes"],
        }
        if "freqs_MHz" in nmr_cfg and nmr_cfg["freqs_MHz"] is not None:
            sp_nmr = nmr_probe.system.frequency_spectrum(
                nmr_cfg["freqs_MHz"],
                b_ext_T=b_ext_nmr,
                b_int_T=b_int_nmr,
                powder_orientations=int(nmr_cfg.get("powder_orientations", 0)),
                fwhm_MHz=float(nmr_cfg.get("fwhm_MHz", 0.12)),
            )
            nmr_summary["spectrum"] = {
                "freqs_MHz": sp_nmr["freqs_MHz"].tolist(),
                "intensity": sp_nmr["intensity"].tolist(),
            }
        obs_out["nmr"] = nmr_summary

    if ("esr" in obs_cfg and obs_cfg["esr"] is not None) or ("esr" in quants):
        esr_cfg = dict(obs_cfg.get("esr", {}) or {})
        use_full_esr = bool(esr_cfg.get("full_ion", lme_model is not None))
        esr_probe = (
            ESRProbe.from_full_single_ion(ion_res)
            if use_full_esr
            else ESRProbe.from_projected_multiplet(proj_res)
        )
        t_esr = float(esr_cfg.get("temperature_K", 4.2))
        esr_summary: Dict[str, Any] = {
            "effective_spin": esr_probe.system.primary_spin,
            "temperature_K": t_esr,
        }
        if "freq_GHz" in esr_cfg or "freq_MHz" in esr_cfg or "fields_T" in esr_cfg:
            f_mhz = (
                float(esr_cfg["freq_MHz"])
                if "freq_MHz" in esr_cfg
                else float(esr_cfg.get("freq_GHz", 9.4)) * 1.0e3
            )
            b_sweep = np.asarray(
                esr_cfg.get("fields_T", np.linspace(0.01, 1.20, 160)), dtype=np.float64
            )
            cw = esr_probe.system.field_swept_spectrum(
                f_mhz,
                b_sweep,
                direction=esr_cfg.get("direction", (0.0, 0.0, 1.0)),
                powder_orientations=int(esr_cfg.get("powder_orientations", 0)),
                fwhm_T=float(esr_cfg.get("fwhm_T", 0.01)),
                temperature_K=t_esr,
            )
            esr_summary["field_swept"] = {
                "freq_GHz": cw["freq_GHz"],
                "fields_T": cw["fields_T"].tolist(),
                "intensity": cw["intensity"].tolist(),
                "resonances": cw["resonances"],
            }
        if "freqs_GHz" in esr_cfg or "freqs_MHz" in esr_cfg:
            f_grid_mhz = (
                np.asarray(esr_cfg["freqs_MHz"], dtype=np.float64)
                if "freqs_MHz" in esr_cfg and esr_cfg["freqs_MHz"] is not None
                else np.asarray(esr_cfg["freqs_GHz"], dtype=np.float64) * 1.0e3
            )
            fw = esr_probe.system.frequency_spectrum(
                f_grid_mhz,
                b_ext_T=esr_cfg.get("b_ext_T", (0.0, 0.0, 0.0)),
                powder_orientations=int(esr_cfg.get("powder_orientations", 0)),
                fwhm_MHz=float(esr_cfg.get("fwhm_MHz", 50.0)),
                temperature_K=t_esr,
            )
            esr_summary["frequency_swept"] = {
                "freqs_GHz": fw["freqs_GHz"].tolist(),
                "intensity": fw["intensity"].tolist(),
                "transitions": fw["transitions"],
            }
        obs_out["esr"] = esr_summary

    if ("odmr" in obs_cfg and obs_cfg["odmr"] is not None) or ("odmr" in quants):
        odmr_cfg = dict(obs_cfg.get("odmr", {}) or {})
        defect = str(odmr_cfg.get("defect", "diamond_nv_minus")).strip().lower()
        if defect in ("diamond_nv_minus", "nv_minus", "nv"):
            odmr_probe = ODMRProbe.diamond_nv_minus(
                host_nitrogen=odmr_cfg.get("host_nitrogen", "14N"),
                zfs_E_GHz=float(odmr_cfg.get("zfs_E_GHz", 0.0)),
            )
        elif defect in ("hbn_vb_minus", "vb_minus", "vb"):
            odmr_probe = ODMRProbe.hbn_vb_minus(
                zfs_E_GHz=float(odmr_cfg.get("zfs_E_GHz", 0.050))
            )
        else:
            odmr_probe = ODMRProbe(
                spin=float(odmr_cfg.get("spin", 1.0)),
                zfs_D_GHz=float(odmr_cfg.get("zfs_D_GHz", 2.870)),
                zfs_E_GHz=float(odmr_cfg.get("zfs_E_GHz", 0.0)),
                g_tensor=odmr_cfg.get("g_tensor", 2.0028),
                host_nitrogen=odmr_cfg.get("host_nitrogen", None),
            )
        b_ext_odmr = np.asarray(odmr_cfg.get("b_ext_T", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        if "b_int_T" in odmr_cfg and odmr_cfg["b_int_T"] is not None:
            b_int_odmr = np.asarray(odmr_cfg["b_int_T"], dtype=np.float64).reshape(3)
        elif "dipole_displacement_angstrom" in odmr_cfg and odmr_cfg["dipole_displacement_angstrom"] is not None:
            if m_raw_muB is None:
                raise ProjectionRefusalError(
                    "ODMR internal dipole field requested via 'dipole_displacement_angstrom', "
                    "but Stage 4 did not compute 'magnetic_moment_total_muB'; "
                    "provide 'b_int_T' explicitly or use a solver that computes the static magnetic moment."
                )
            d_ten = point_dipole_field_tensor_T_per_muB(odmr_cfg["dipole_displacement_angstrom"])
            b_int_odmr = d_ten @ m_site_muB
        else:
            b_int_odmr = np.zeros(3, dtype=np.float64)

        if "freqs_GHz" in odmr_cfg and odmr_cfg["freqs_GHz"] is not None:
            f_odmr_mhz = np.asarray(odmr_cfg["freqs_GHz"], dtype=np.float64) * 1.0e3
        elif "freqs_MHz" in odmr_cfg and odmr_cfg["freqs_MHz"] is not None:
            f_odmr_mhz = np.asarray(odmr_cfg["freqs_MHz"], dtype=np.float64)
        else:
            f_odmr_mhz = np.linspace(2750.0, 2990.0, 241)

        sp_odmr = odmr_probe.system.frequency_spectrum(
            f_odmr_mhz,
            b_ext_T=b_ext_odmr,
            b_int_T=b_int_odmr,
            fwhm_MHz=float(odmr_cfg.get("fwhm_MHz", 1.8)),
        )
        obs_out["odmr"] = {
            "defect": defect,
            "b_ext_T": b_ext_odmr.tolist(),
            "b_stray_int_T": b_int_odmr.tolist(),
            "freqs_GHz": sp_odmr["freqs_GHz"].tolist(),
            "odmr_delta_pl": sp_odmr["odmr_delta_pl"].tolist(),
            "odmr_normalized_pl": sp_odmr["odmr_normalized_pl"].tolist(),
            "transitions": sp_odmr["transitions"],
        }

    dyn_res: Any | None = None
    if lme_solved is not None and want_dyn:
        dyn_res = lme_solved
        obs_out["dynamics"] = {
            "method_used": lme_solved.dynamics_method_used or lme_solved.method_used,
            "is_exact": lme_solved.is_exact,
            "d_keep": lme_solved.d_keep,
            "num_sites": lme_solved.num_sites,
            "temperatures_K": lme_solved.temperatures_K.tolist(),
            "omegas_meV": lme_solved.omegas_meV.tolist() if lme_solved.omegas_meV is not None else [],
            "q_vectors": lme_solved.q_vectors.tolist() if lme_solved.q_vectors is not None else [],
            "eta_broadening_meV": lme_solved.eta_broadening_meV,
            "nmr_eta_broadening_meV": lme_solved.nmr_eta_broadening_meV,
            "sqw_total": lme_solved.sqw_total.tolist() if lme_solved.sqw_total is not None else [],
            "has_full_3x3_sqw_tensor": lme_solved.sqw_tensor is not None,
            "zeroth_moment_sum_rule_rel_error": lme_solved.zeroth_moment_sum_rule_rel_error,
            "kms_detailed_balance_rel_error": lme_solved.kms_detailed_balance_rel_error,
        }
        if "nmr" in obs_out and lme_solved.nmr_inv_t1_s_inv is not None:
            obs_out["nmr"]["t1_temperatures_K"] = lme_solved.temperatures_K.tolist()
            obs_out["nmr"]["inv_t1_vs_T_s_inv"] = lme_solved.nmr_inv_t1_s_inv.tolist()
            obs_out["nmr"]["inv_t1_T_vs_T_s_inv_K_inv"] = (
                lme_solved.nmr_inv_t1_T_s_inv_K_inv.tolist()
                if lme_solved.nmr_inv_t1_T_s_inv_K_inv is not None
                else None
            )
            if lme_solved.nmr_inv_t1_diagonal_only_s_inv is not None:
                obs_out["nmr"]["inv_t1_diagonal_only_vs_T_s_inv"] = (
                    lme_solved.nmr_inv_t1_diagonal_only_s_inv.tolist()
                )
            if lme_solved.nmr_off_diagonal_t1_contribution_s_inv is not None:
                obs_out["nmr"]["inv_t1_off_diagonal_contribution_vs_T_s_inv"] = (
                    lme_solved.nmr_off_diagonal_t1_contribution_s_inv.tolist()
                )
    elif want_dyn and lat_spec is None and lme_model is None:
        dyn_cfg_ion = dict(obs_cfg.get("dynamics", {}) or {})
        t_ion_dyn = (
            temps_arr
            if temps_arr is not None
            else np.asarray(obs_cfg.get("temperatures_K", [5.0, 25.0, 100.0]), dtype=np.float64).reshape(-1)
        )
        ion_leh = single_ion_cef_lehmann_response(
            ion_res,
            t_ion_dyn,
            omegas_meV=dyn_cfg_ion.get("omegas_meV", None),
            eta_broadening_meV=dyn_cfg_ion.get("eta_broadening_meV", None),
        )
        dyn_res = ion_leh
        obs_out["dynamics"] = {
            "method_used": "single_ion_cef_lehmann",
            "is_exact": True,
            "temperatures_K": ion_leh.temperatures_K.tolist(),
            "omegas_meV": ion_leh.omegas_meV.tolist(),
            "sqw_total": ion_leh.sqw_total.tolist(),
            "cef_transitions": list(ion_leh.cef_transitions),
            "zeroth_moment_sum_rule_rel_error": ion_leh.zeroth_moment_sum_rule_rel_error,
            "kms_detailed_balance_rel_error": ion_leh.kms_detailed_balance_rel_error,
        }
    elif want_dyn and lat_spec is not None:
        dyn_cfg = dict(obs_cfg.get("dynamics", {}) or {})
        temps_dyn = (
            np.asarray(dyn_cfg["temperatures_K"], dtype=np.float64).reshape(-1)
            if "temperatures_K" in dyn_cfg and dyn_cfg["temperatures_K"] is not None
            else (
                temps_arr
                if temps_arr is not None
                else np.asarray(obs_cfg.get("temperatures_K", [5.0, 20.0, 80.0]), dtype=np.float64).reshape(-1)
            )
        )
        iso_dyn = (
            str(dyn_cfg.get("nmr_isotope", nmr_cfg_peek.get("isotope", "35Cl")))
            if (want_nmr_t1 or "nmr_isotope" in dyn_cfg or "nmr" in obs_out)
            else None
        )
        b_dir_dyn = dyn_cfg.get("field_direction", nmr_cfg_peek.get("b_ext_T", (0.0, 0.0, 1.0)))
        b_dir_arr = np.asarray(b_dir_dyn, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(b_dir_arr)) <= 1.0e-12:
            b_dir_arr = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        larmor_mhz = float(dyn_cfg.get("larmor_freq_MHz", nmr_cfg_peek.get("larmor_freq_MHz", 0.0)))
        if larmor_mhz <= 0.0 and iso_dyn is not None and "nmr" in obs_out:
            b_ext_mag = float(np.linalg.norm(obs_out["nmr"]["b_ext_T"]))
            larmor_mhz = abs(float(obs_out["nmr"]["gamma_MHz_per_T"])) * b_ext_mag
        nv_standoff = dyn_cfg.get("nv_standoff_angstrom", odmr_cfg_peek.get("standoff_distance_angstrom", None))

        dyn_res = run_finite_t_spin_dynamics(
            lat_spec,
            temps_dyn,
            omegas_meV=dyn_cfg.get("omegas_meV", None),
            t_max_meV_inv=dyn_cfg.get("t_max_meV_inv", _DefaultFloat(6.0)),
            dt_meV_inv=dyn_cfg.get("dt_meV_inv", _DefaultFloat(0.08)),
            eta_broadening_meV=dyn_cfg.get("eta_broadening_meV", None),
            chi_cool=int(dyn_cfg.get("chi_cool", obs_cfg.get("thermo_chi_max", 24))),
            chi_dyn=int(dyn_cfg.get("chi_dyn", max(24, int(obs_cfg.get("thermo_chi_max", 24))))),
            method=str(dyn_cfg.get("method", "auto")),
            exact_dim_threshold=int(dyn_cfg.get("exact_dim_threshold", 1024)),
            evolver=str(dyn_cfg.get("evolver", "auto")),
            q_vectors=dyn_cfg.get("q_vectors", None),
            source_sites=dyn_cfg.get("source_sites", "auto"),
            nmr_isotope=iso_dyn,
            **_couplings_of_a_relaxing_nucleus(dyn_cfg, nmr_cfg_peek),
            field_direction=b_dir_arr,
            larmor_freq_MHz=larmor_mhz,
            nv_standoff_angstrom=(float(nv_standoff) if nv_standoff is not None else None),
            use_cpp=bool(dyn_cfg.get("use_cpp", obs_cfg.get("use_cpp", True))),
        )
        if dyn_res.method_used != "exact_lehmann":
            is_exact_obs = False
        obs_out["dynamics"] = dyn_res.to_summary_dict()
        if "nmr" in obs_out and dyn_res.nmr_inv_t1_s_inv is not None:
            obs_out["nmr"]["t1_temperatures_K"] = dyn_res.temperatures_K.tolist()
            obs_out["nmr"]["larmor_freq_MHz"] = dyn_res.nmr_larmor_freq_MHz
            obs_out["nmr"]["inv_t1_vs_T_s_inv"] = dyn_res.nmr_inv_t1_s_inv.tolist()
            obs_out["nmr"]["inv_t1_T_vs_T_s_inv_K_inv"] = (
                dyn_res.nmr_inv_t1_T_s_inv_K_inv.tolist()
                if dyn_res.nmr_inv_t1_T_s_inv_K_inv is not None
                else None
            )
            obs_out["nmr"]["moriya_form_factor_perp"] = (
                dyn_res.nmr_form_factor_perp.tolist()
                if dyn_res.nmr_form_factor_perp is not None
                else None
            )
        if "odmr" in obs_out and dyn_res.nv_relaxation_rate_index is not None:
            obs_out["odmr"]["nv_relaxation_temperatures_K"] = dyn_res.temperatures_K.tolist()
            obs_out["odmr"]["nv_relaxation_rate_index_vs_T"] = dyn_res.nv_relaxation_rate_index.tolist()

    ledger_entry = {
        "stage": "observe",
        "stage_kind": StageKind.OBSERVABLE_FORWARD.value,
        "is_exact": is_exact_obs,
        "thermo_method_used": (getattr(thermo_res, "method_used", None) if thermo_res is not None else None),
        "dynamics_method_used": (getattr(dyn_res, "method_used", "single_ion_cef_lehmann") if dyn_res is not None else None),
        "computed_probes": sorted(obs_out.keys()),
    }
    return obs_out, thermo_res, ledger_entry


def run_downfolding_pipeline(
    stages: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    strict: bool = True,
) -> DownfoldingPipelineResult:
    """
    Executes a declarative list of stages (`single_ion`, `project`, `exchange`, optional `lattice`)
    from a list of stage dicts or `{"pipeline": [...]}` mapping.
    """
    if isinstance(stages, Mapping):
        if "pipeline" not in stages:
            raise ValueError("Mapping argument to run_downfolding_pipeline must contain key 'pipeline'.")
        stage_list = list(stages["pipeline"])
    else:
        stage_list = list(stages)

    valid_stages = {"single_ion", "project", "exchange", "lattice", "observe"}
    by_name: Dict[str, Mapping[str, Any]] = {}
    for st in stage_list:
        nm = str(st.get("stage", "")).strip().lower()
        if not nm:
            raise ValueError(f"Each pipeline entry must specify 'stage', got {st!r}")
        if nm not in valid_stages:
            raise ValueError(
                f"Unknown pipeline stage {st.get('stage')!r}; expected one of {sorted(valid_stages)}."
            )
        by_name[nm] = st

    if "single_ion" not in by_name:
        raise ValueError("Pipeline must include a 'single_ion' stage.")

    s_ion_cfg = dict(by_name["single_ion"])
    s_ion_cfg.pop("stage", None)
    ex_cfg = dict(by_name["exchange"]) if "exchange" in by_name else None
    # Convenience: if `U` or `hund` was supplied on `stage: exchange` while omitted on `single_ion`
    # (as in compact YAML pipelines), propagate `(U, hund)` consistently to `single_ion`!
    if ex_cfg is not None:
        ex_unit = str(ex_cfg.get("energy_unit", s_ion_cfg.get("energy_unit", "meV")))
        ion_unit = str(s_ion_cfg.get("energy_unit", "meV"))
        if float(s_ion_cfg.get("U", 0.0)) == 0.0 and "U" in ex_cfg:
            u_mev = energy_to_mev(float(ex_cfg["U"]), ex_unit)
            s_ion_cfg["U"] = u_mev / energy_to_mev(1.0, ion_unit)
        if (
            float(s_ion_cfg.get("J_hund", s_ion_cfg.get("hund", 0.0))) == 0.0
            and ("hund" in ex_cfg or "J_hund" in ex_cfg)
        ):
            jh_mev = energy_to_mev(float(ex_cfg.get("J_hund", ex_cfg.get("hund", 0.0))), ex_unit)
            s_ion_cfg["J_hund"] = jh_mev / energy_to_mev(1.0, ion_unit)

    ledger: List[Dict[str, Any]] = []
    all_warnings: List[str] = []

    # Stage 1: single_ion (EXACT_SOLVER)
    ion_res = solve_single_ion(s_ion_cfg)
    ledger.append(
        {
            "stage": "single_ion",
            "stage_kind": StageKind.EXACT_SOLVER.value,
            "is_exact": True,
            "shell": ion_res.spec.shell,
            "hilbert_dim": ion_res.dim,
            "ground_degeneracy": ion_res.ground_degeneracy(),
        }
    )

    # Stage 2: project (SUBSPACE_PROJECTION)
    proj_cfg = dict(by_name.get("project", {"keep": "lowest_multiplet"}))
    valid_proj_keys = {
        "stage", "keep", "degeneracy_tol_meV", "min_gap_meV",
        "max_spread_to_gap_ratio", "energy_window_meV",
    }
    unk_proj = sorted(set(proj_cfg.keys()) - valid_proj_keys)
    if unk_proj:
        raise ValueError(
            f"Unknown key(s) in project stage: {unk_proj}; supported keys: {sorted(valid_proj_keys)}."
        )
    lat_peek = dict(by_name["lattice"]) if "lattice" in by_name else None
    is_multilevel_cef_lat = bool(
        lat_peek is not None
        and (
            str(lat_peek.get("family", "")).strip().lower() in ("multilevel_cef", "local_multiplet_expansion", "cef_lattice")
            or bool(lat_peek.get("local_multiplet_expansion", False))
        )
    )
    raw_keep = proj_cfg.get("keep", "lowest_kramers_doublet")
    # When Stage 4 uses LocalMultipletExpansion across multiple split CEF multiplets, Stage 2 keeps
    # the ground single multiplet for reference pseudospin diagnostics while Stage 4 retains `raw_keep`
    # explicitly as a multi-level CEF + exchange space!
    stage2_keep = "lowest_multiplet" if is_multilevel_cef_lat else raw_keep
    proj_res = project_low_energy_multiplet(
        ion_res,
        keep=stage2_keep,
        degeneracy_tol_meV=float(proj_cfg.get("degeneracy_tol_meV", 1.0e-4)),
        min_gap_meV=float(proj_cfg.get("min_gap_meV", 1.0e-4)),
        max_spread_to_gap_ratio=float(proj_cfg.get("max_spread_to_gap_ratio", 0.25)),
        strict=strict,
    )
    all_warnings.extend(proj_res.certificate.warnings)
    ledger.append(
        {
            "stage": "project",
            "stage_kind": proj_res.certificate.stage_kind.value,
            "is_exact": proj_res.certificate.stage_kind == StageKind.EXACT_UNITARY,
            "target_dim": proj_res.certificate.target_dim,
            "effective_spin": proj_res.effective_spin,
            "excitation_gap_meV": proj_res.certificate.excitation_gap_meV,
            "passed_guardrail": proj_res.certificate.passed_guardrail,
        }
    )

    # Stage 3: exchange (SUBSPACE_PROJECTION via 2-site downfolding)
    bonds_out: Dict[str, BondExchangeResult] = {}
    if ex_cfg is not None:
        valid_ex_keys = {
            "stage", "bonds", "energy_unit", "method", "max_exact_2site_dim",
            "max_leakage_weight", "min_overlap_sv", "min_gap_meV",
            "U", "hund", "J_hund",
        }
        unk_ex = sorted(set(ex_cfg.keys()) - valid_ex_keys)
        if unk_ex:
            raise ValueError(
                f"Unknown key(s) in exchange stage: {unk_ex}; supported keys: {sorted(valid_ex_keys)}."
            )
        ex_unit = str(ex_cfg.get("energy_unit", ion_res.spec.energy_unit))
        raw_bonds = ex_cfg.get("bonds", {})
        if not isinstance(raw_bonds, Mapping) or not raw_bonds:
            raise ValueError("Stage 'exchange' must specify a non-empty 'bonds' mapping.")
        for b_lbl, b_spec in raw_bonds.items():
            b_res = downfold_two_site_exchange(
                proj_res,
                b_spec,
                bond_label=str(b_lbl),
                energy_unit=ex_unit,
                method=str(ex_cfg.get("method", "auto")),
                max_exact_2site_dim=int(ex_cfg.get("max_exact_2site_dim", 10000)),
                max_leakage_weight=float(ex_cfg.get("max_leakage_weight", 0.15)),
                min_overlap_sv=float(ex_cfg.get("min_overlap_sv", 0.85)),
                min_gap_meV=float(ex_cfg.get("min_gap_meV", 1.0e-3)),
                strict=strict,
            )
            bonds_out[str(b_lbl)] = b_res
            all_warnings.extend(b_res.certificate.warnings)
        ledger.append(
            {
                "stage": "exchange",
                "stage_kind": StageKind.SUBSPACE_PROJECTION.value,
                "is_exact": False,
                "bonds": {
                    k: {
                        "method": v.method_used,
                        "J_meV": v.J_meV,
                        "K_meV": v.K_meV,
                        "Gamma_meV": v.Gamma_meV,
                        "leakage_weight": v.certificate.leakage_weight,
                        "min_singular_value": v.certificate.min_singular_value,
                    }
                    for k, v in bonds_out.items()
                },
            }
        )

    # Stage 4: lattice (EXACT_SOLVER / CERTIFIED VARIATIONAL) + physical observable pullback
    lat_spec: SpinModelSpec | None = None
    lat_res: Dict[str, Any] | None = None
    exp_obs: Dict[str, Any] = {
        "g_tensor": proj_res.g_tensor.tolist(),
        "g_honeycomb_ab_c": list(proj_res.operator_dictionary.g_honeycomb_ab_c),
        "zfs_D_meV": proj_res.operator_dictionary.zfs_D_meV,
        "zfs_E_meV": proj_res.operator_dictionary.zfs_E_meV,
        "van_vleck_chi_iso_emu_per_mol": float(
            np.trace(proj_res.operator_dictionary.van_vleck_chi_emu_per_mol) / 3.0
        ),
    }

    lat_cfg: Dict[str, Any] | None = None
    lme_model: Any | None = None
    if "lattice" in by_name:
        lat_cfg = dict(by_name["lattice"])
        if is_multilevel_cef_lat:
            from .multiplet_lattice import LocalMultipletExpansion

            lme_keep = lat_cfg.get("d_keep", lat_cfg.get("keep", raw_keep))
            n_sites_lme = int(lat_cfg.get("n_sites", lat_cfg.get("sites", 2)))
            bc_lme = str(lat_cfg.get("boundary", "open")).strip().lower()
            b_field_lme = lat_cfg.get("B_cubic_T", lat_cfg.get("B_cubic", lat_cfg.get("B_T", (0.0, 0.0, 0.0))))
            if "bonds" in lat_cfg and lat_cfg["bonds"] is not None:
                bonds_lme = [tuple(b) for b in lat_cfg["bonds"]]
            else:
                default_lbl = next(iter(ex_cfg.get("bonds", {"b": None}).keys())) if (ex_cfg and ex_cfg.get("bonds")) else "b"
                bonds_lme = [(i, i + 1, default_lbl) for i in range(max(0, n_sites_lme - 1))]
                if bc_lme in ("periodic", "pbc", "ring", "torus") and n_sites_lme > 2:
                    bonds_lme.append((n_sites_lme - 1, 0, default_lbl))

            if ex_cfg is not None and ex_cfg.get("bonds") and isinstance(ion_res.model, TransitionMetalIonCEF):
                lme_model = LocalMultipletExpansion.from_fock_downfolding(
                    ion_res,
                    keep=lme_keep,
                    energy_window_meV=lat_cfg.get("energy_window_meV", proj_cfg.get("energy_window_meV", None)),
                    num_sites=n_sites_lme,
                    bonds=bonds_lme,
                    bond_hopping_specs=ex_cfg["bonds"],
                    energy_unit=str(ex_cfg.get("energy_unit", ion_res.spec.energy_unit)),
                    downfold_method=str(ex_cfg.get("method", "auto")),
                    applied_field_cubic_T=b_field_lme,
                )
            else:
                if "bond_j_tensors_meV" in lat_cfg and lat_cfg["bond_j_tensors_meV"] is not None:
                    j_map = dict(lat_cfg["bond_j_tensors_meV"])
                elif "J_exchange_meV" in lat_cfg:
                    lbl0 = bonds_lme[0][2] if bonds_lme else "b"
                    j_map = {lbl0: lat_cfg["J_exchange_meV"]}
                elif bonds_out:
                    j_map = {k: v.exchange_tensor_meV for k, v in bonds_out.items()}
                else:
                    lbl0 = bonds_lme[0][2] if bonds_lme else "b"
                    j_map = {lbl0: float(lat_cfg.get("J", 0.0))}
                lme_model = LocalMultipletExpansion.from_angular_momentum_exchange(
                    ion_res,
                    keep=lme_keep,
                    energy_window_meV=lat_cfg.get("energy_window_meV", proj_cfg.get("energy_window_meV", None)),
                    num_sites=n_sites_lme,
                    bonds=bonds_lme,
                    bond_j_tensors_meV=j_map,
                    generator=str(lat_cfg.get("exchange_generator", "J")),
                    applied_field_cubic_T=b_field_lme,
                )

            exp_obs.update(
                {
                    "lattice_family": "multilevel_cef",
                    "d_keep": lme_model.d_keep,
                    "source_ion_dim": ion_res.dim,
                    "num_sites_or_spins": lme_model.num_sites,
                    "lattice_hilbert_dim": lme_model.lattice_hilbert_dim,
                    "retained_cef_multiplet_commutator_norm_meV": lme_model.retained_cef_multiplet_commutator_norm_meV,
                    "applied_field_cubic_T": lme_model.applied_field_cubic_T.tolist(),
                }
            )
            ledger.append(
                {
                    "stage": "lattice",
                    "stage_kind": (
                        StageKind.EXACT_SOLVER.value
                        if lme_model.d_keep == ion_res.dim
                        else StageKind.SUBSPACE_PROJECTION.value
                    ),
                    "is_exact": bool(lme_model.d_keep == ion_res.dim),
                    "family": "multilevel_cef",
                    "d_keep": lme_model.d_keep,
                    "source_ion_dim": ion_res.dim,
                    "lattice_hilbert_dim": lme_model.lattice_hilbert_dim,
                    "retained_cef_multiplet_commutator_norm_meV": lme_model.retained_cef_multiplet_commutator_norm_meV,
                }
            )
        else:
            lat_spec = build_lattice_spec_from_downfolding(proj_res, bonds_out, lat_cfg)
            all_warnings.extend(lat_spec.metadata.get("pipeline_warnings", []))
            if "solver" in lat_cfg and lat_cfg["solver"] is not None:
                solver_name = str(lat_cfg["solver"]).strip()
            else:
                # Default to exact ED for small clusters, automatically upgrading to variational "auto" beyond ED ceiling
                exceeds_ed = (lat_spec.is_spin1 and lat_spec.resolved_n_sites() > 10) or (not lat_spec.is_spin1 and lat_spec.P > 16)
                solver_name = "auto" if exceeds_ed else "ed"
            if solver_name.lower() not in ("none", "skip", "thermo_only"):
                solver_kw: Dict[str, Any] = {
                    "solver": solver_name,
                    "chi_max": int(lat_cfg.get("chi_max", 24)),
                    "n_sweeps": int(lat_cfg.get("n_sweeps", 8)),
                    "n_trials": int(lat_cfg.get("n_trials", 2)),
                    "compute_gap": bool(lat_cfg.get("compute_gap", True)),
                    "use_cpp": bool(lat_cfg.get("use_cpp", True)),
                    "seed": int(lat_cfg.get("seed", 42)),
                }
                lat_res = run_experiment(lat_spec, **solver_kw)
                lowest = lat_res["observables"].get("lowest_sz_sector")
                if lat_cfg.get("sz_target") is None and lowest not in (None, lat_spec.sz_target):
                    # no sector was asked for: the ground state in the field, which the solver found in another sector than S^z = 0
                    lat_spec = replace(lat_spec, sz_target=int(lowest))
                    lat_res = run_experiment(lat_spec, **solver_kw)
                ob = lat_res["observables"]
                if ob.get("ground_state_warning"):
                    all_warnings.append(f"Stage 'lattice': {ob['ground_state_warning']}")
                e_mev = float(ob["energy"])
                ep_mev = float(ob.get("energy_per_spin", e_mev / max(1, lat_spec.P)))
                gap_mev = ob.get("gap", ob.get("spin_gap"))

                # Reconstruct physical magnetic moment per ion [mu_B] = mu_spin + mu_Van_Vleck(B)!
                od = proj_res.operator_dictionary
                b_vec_T = np.asarray(lat_spec.metadata.get("B_cubic_T", [0.0, 0.0, 0.0]), dtype=np.float64)
                s_exp = np.zeros(3, dtype=np.float64)
                s_found = False
                for m_key in ("magnetization_cubic", "magnetization_xyz", "magnetization", "mag_xyz"):
                    if isinstance(ob.get(m_key), (list, tuple)) and len(ob[m_key]) == 3:
                        s_exp = np.asarray(ob[m_key], dtype=np.float64)
                        s_found = True
                        break
                else:
                    if isinstance(ob.get("mean_sz"), (int, float)):
                        s_exp = np.array([0.0, 0.0, float(ob["mean_sz"])], dtype=np.float64)
                        s_found = True

                if s_found:
                    r_rot_meta = lat_spec.metadata.get("spin_frame_rotation")
                    if r_rot_meta is not None:
                        s_exp = np.asarray(r_rot_meta, dtype=np.float64).reshape(3, 3) @ s_exp
                    if lat_spec.family == "heisenberg_xyz_chain":
                        mu_spin_muB = -(od.g_tensor_signed @ s_exp)
                    else:
                        mu_spin_muB = od.g_tensor @ s_exp
                    mu_vv_muB = od.van_vleck_chi_ion_muB2_per_meV @ (MUB_MEV_PER_T * b_vec_T)
                    mu_tot_muB = mu_spin_muB + mu_vv_muB
                    mu_spin_out: Any = [float(x) for x in mu_spin_muB]
                    mu_vv_out: Any = [float(x) for x in mu_vv_muB]
                    mu_tot_out: Any = [float(x) for x in mu_tot_muB]
                    mag_emu_out: Any = [float(x * MU_B_PER_ION_TO_EMU_PER_MOL) for x in mu_tot_muB]
                else:
                    mu_vv_muB = od.van_vleck_chi_ion_muB2_per_meV @ (MUB_MEV_PER_T * b_vec_T)
                    mu_spin_out = None
                    mu_vv_out = [float(x) for x in mu_vv_muB]
                    mu_tot_out = None
                    mag_emu_out = None

                exp_obs.update(
                    {
                        "lattice_family": lat_spec.family,
                        "solver": lat_res["solver"],
                        "num_sites_or_spins": int(lat_spec.P),
                        "ground_energy_meV": e_mev,
                        "energy_per_site_meV": ep_mev,
                        "energy_per_site_K": ep_mev * MEV_TO_K,
                        "gap_meV": float(gap_mev) if isinstance(gap_mev, (int, float)) else None,
                        "gap_K": float(gap_mev) * MEV_TO_K if isinstance(gap_mev, (int, float)) else None,
                        "gap_GHz": float(gap_mev) * MEV_TO_GHZ if isinstance(gap_mev, (int, float)) else None,
                        "applied_field_cubic_T": [float(x) for x in b_vec_T],
                        "pseudospin_expectation": [float(x) for x in s_exp] if s_found else None,
                        "magnetic_moment_spin_muB": mu_spin_out,
                        "magnetic_moment_van_vleck_muB": mu_vv_out,
                        "magnetic_moment_total_muB": mu_tot_out,
                        "magnetization_total_emu_per_mol": mag_emu_out,
                    }
                )
                ledger.append(
                    {
                        "stage": "lattice",
                        "stage_kind": StageKind.EXACT_SOLVER.value if lat_res["solver"] == "ed" else "certified_variational",
                        "is_exact": bool(lat_res["solver"] == "ed"),
                        "family": lat_spec.family,
                        "solver": lat_res["solver"],
                        "energy_per_site_meV": ep_mev,
                        "gap_meV": exp_obs["gap_meV"],
                    }
                )
            else:
                b_vec_T = np.asarray(lat_spec.metadata.get("B_cubic_T", [0.0, 0.0, 0.0]), dtype=np.float64)
                exp_obs.update(
                    {
                        "lattice_family": lat_spec.family,
                        "solver": "skipped_for_thermo",
                        "num_sites_or_spins": int(lat_spec.P),
                        "applied_field_cubic_T": [float(x) for x in b_vec_T],
                    }
                )
                ledger.append(
                    {
                        "stage": "lattice",
                        "stage_kind": "spec_construction_only",
                        "is_exact": True,
                        "family": lat_spec.family,
                        "solver": "none",
                    }
                )

    # Stage 5: observe (OBSERVABLE_FORWARD — FTLM / Sector / MultiLevelCEF / Purification / METTS, M(H), NMR/NQR, ESR, ODMR)
    obs_out: Dict[str, Any] = {}
    thermo_res: Any | None = None
    if "observe" in by_name:
        obs_out, thermo_res, obs_ledger = _execute_observe_stage(
            by_name["observe"],
            ion_res=ion_res,
            proj_res=proj_res,
            bonds_out=bonds_out,
            lat_cfg=lat_cfg,
            lat_spec=lat_spec,
            lme_model=lme_model,
            exp_obs=exp_obs,
            all_warnings=all_warnings,
            strict=strict,
        )
        ledger.append(obs_ledger)

    certs_ok = proj_res.certificate.passed_guardrail and all(
        b.certificate.passed_guardrail for b in bonds_out.values()
    )
    ftlm_compat = thermo_res if isinstance(thermo_res, FTLMResult) else None
    return DownfoldingPipelineResult(
        single_ion=ion_res,
        projection=proj_res,
        exchange_bonds=bonds_out,
        lattice_spec=lat_spec,
        lattice_result=lat_res,
        experimental_observables=exp_obs,
        stage_ledger=ledger,
        all_certificates_valid=certs_ok,
        warnings=tuple(all_warnings),
        ftlm_result=ftlm_compat,
        thermo_result=thermo_res,
        observations=obs_out,
    )


# ============================================================================
# 6. F8: Corundum/CIF Slater-Koster, Wannier90 Pair Hopping, Resource Estimator
#    & Resonant Excited-Pair (`^2E x ^4A_2 (+) ^4A_2 x ^2E`) Downfolding
# ============================================================================


@functools.lru_cache(maxsize=1)
def _real_d_quadrupole_tensors() -> np.ndarray:
    """
    Returns the 5 orthonormal `3 x 3` symmetric traceless Cartesian tensors `Q_alpha`
    (`Tr(Q_a Q_b) = delta_{ab}`) for real cubic `d`-orbitals ordered as
    `(0: d_yz, 1: d_zx, 2: d_xy, 3: d_{x^2-y^2}, 4: d_{3z^2-r^2})`.
    """
    q = np.zeros((5, 3, 3), dtype=np.float64)
    s2 = 1.0 / math.sqrt(2.0)
    s6 = 1.0 / math.sqrt(6.0)
    # 0: d_yz
    q[0, 1, 2] = q[0, 2, 1] = s2
    # 1: d_zx
    q[1, 0, 2] = q[1, 2, 0] = s2
    # 2: d_xy
    q[2, 0, 1] = q[2, 1, 0] = s2
    # 3: d_{x^2 - y^2}
    q[3, 0, 0] = s2
    q[3, 1, 1] = -s2
    # 4: d_{3z^2 - r^2}
    q[4, 0, 0] = -s6
    q[4, 1, 1] = -s6
    q[4, 2, 2] = 2.0 * s6
    return q


def _d_orbital_rotation_matrix(rot_3x3: np.ndarray) -> np.ndarray:
    """
    Exact `SO(5)` Wigner `l = 2` rotation matrix `D^(2)(R)` (`5 x 5`) mapping local real cubic
    `d`-orbitals (oriented by `R in SO(3)`, `r_global = R @ r_local`) into global real `d`-orbitals:
    `D^(2)_{a, b}(R) = Tr(Q_a R Q_b R^T)`.
    """
    r = np.asarray(rot_3x3, dtype=np.float64).reshape(3, 3)
    q = _real_d_quadrupole_tensors()
    # Rotated local tensors in global frame: Q_rot[b, i, j] = sum_{m,n} R[i,m] Q[b,m,n] R[j,n]
    q_rot = np.einsum("im,bmn,jn->bij", r, q, r)
    return np.einsum("aij,bij->ab", q, q_rot)


def slater_koster_dp_matrix(
    bond_vec_d_to_p_A: Sequence[float],
    *,
    V_pds_meV: float,
    V_pdp_meV: float,
) -> np.ndarray:
    """
    Exact `SO(3)`-covariant Slater-Koster (1954, Table I) `5 x 3` `d-p` hopping matrix
    `<d_alpha(0) | H | p_j(r)>` along `r = r_p - r_d` for real `d = (yz, zx, xy, x^2-y^2, 3z^2-r^2)`
    and real `p = (p_x, p_y, p_z)`.
    """
    rv = np.asarray(bond_vec_d_to_p_A, dtype=np.float64).reshape(3)
    dist = float(np.linalg.norm(rv))
    if dist <= 1.0e-12:
        raise ValueError("Zero-length d-p bond vector in slater_koster_dp_matrix.")
    u = rv / dist
    q = _real_d_quadrupole_tensors()
    q_sig = math.sqrt(1.5) * (np.outer(u, u) - np.eye(3, dtype=np.float64) / 3.0)
    v_sig = np.einsum("aij,ij->a", q, q_sig)  # (5,)
    proj_perp = np.eye(3, dtype=np.float64) - np.outer(u, u)
    qu = np.einsum("aij,j->ai", q, u)  # (5, 3)
    t_sig = float(V_pds_meV) * np.outer(v_sig, u)
    t_pi = float(V_pdp_meV) * math.sqrt(2.0) * (qu @ proj_perp)
    return t_sig + t_pi


def slater_koster_dd_matrix(
    bond_vec_1_to_2_A: Sequence[float],
    *,
    V_dds_meV: float,
    V_ddp_meV: float,
    V_ddd_meV: float,
) -> np.ndarray:
    """
    Exact `SO(3)`-covariant Slater-Koster (1954, Table I) `5 x 5` `d-d` hopping matrix
    `<d_alpha(r_1) | H | d_beta(r_2)>` along `r = r_2 - r_1`.
    """
    rv = np.asarray(bond_vec_1_to_2_A, dtype=np.float64).reshape(3)
    dist = float(np.linalg.norm(rv))
    if dist <= 1.0e-12:
        raise ValueError("Zero-length d-d bond vector in slater_koster_dd_matrix.")
    u = rv / dist
    q = _real_d_quadrupole_tensors()
    q_sig = math.sqrt(1.5) * (np.outer(u, u) - np.eye(3, dtype=np.float64) / 3.0)
    v_sig = np.einsum("aij,ij->a", q, q_sig)
    p_sig = np.outer(v_sig, v_sig)

    proj_perp = np.eye(3, dtype=np.float64) - np.outer(u, u)
    qu = np.einsum("aij,j->ai", q, u)  # (5, 3)
    p_pi = 2.0 * (qu @ proj_perp @ qu.T)
    p_del = np.eye(5, dtype=np.float64) - p_sig - p_pi
    return float(V_dds_meV) * p_sig + float(V_ddp_meV) * p_pi + float(V_ddd_meV) * p_del


def apply_hydrostatic_pressure_to_structure(
    structure_or_cif: Any = "corundum",
    pressure_GPa: float = 0.0,
    *,
    linear_compressibility_ab_per_GPa: float = 1.22e-3,
    linear_compressibility_c_per_GPa: float = 1.36e-3,
) -> Any:
    """
    Applies anisotropic hydrostatic compression to a crystal structure (defaulting to
    experimental `alpha-Al2O3` linear compressibilities `beta_a = 1.22e-3 GPa^-1`,
    `beta_c = 1.36e-3 GPa^-1` [Finger & Hazen, J. Appl. Phys. 49, 5823 (1978)] for `2 GPa`
    exchange-trend studies in `F8`).

    In-plane vectors `a` and `b` scale by the `ab` compressibility while the spacing between
    `ab` planes scales by the `c` compressibility (using the `ab`-plane normal `a x b` so
    monoclinic and triclinic layers are compressed without in-plane distortion or layer tilt;
    supply rhombohedral or body-centered crystals in their conventional cell so `a` and `b`
    span the basal plane).
    """
    from dataclasses import replace as _dc_replace
    from .substitutional_lattice import resolve_crystal_structure

    struct = resolve_crystal_structure(structure_or_cif)
    p = float(pressure_GPa)
    if abs(p) <= 1.0e-15:
        return struct

    # Murnaghan-like positive scaling (1 + 3 * beta * P)^(-1/3) ~ 1 - beta * P at low pressure
    if (
        1.0 + 3.0 * float(linear_compressibility_ab_per_GPa) * p <= 0.05
        or 1.0 + 3.0 * float(linear_compressibility_c_per_GPa) * p <= 0.05
    ):
        raise ValueError(f"Unphysical tensile/negative volume at pressure_GPa={p}.")
    s_ab = (1.0 + 3.0 * float(linear_compressibility_ab_per_GPa) * p) ** (-1.0 / 3.0)
    s_c = (1.0 + 3.0 * float(linear_compressibility_c_per_GPa) * p) ** (-1.0 / 3.0)

    # Unique compression axis is the ab-plane normal a x b (parallel to c for orthogonal/hexagonal cells,
    # and perpendicular to the ab plane for monoclinic/triclinic cells).
    c_vec = np.cross(
        np.asarray(struct.lattice_vectors_angstrom[0], dtype=np.float64),
        np.asarray(struct.lattice_vectors_angstrom[1], dtype=np.float64),
    ).astype(np.float64)
    c_norm = float(np.linalg.norm(c_vec))
    if c_norm <= 1.0e-15:
        raise ValueError("Degenerate ab plane in apply_hydrostatic_pressure_to_structure.")
    u_c = c_vec / c_norm
    strain_mat = s_ab * np.eye(3, dtype=np.float64) + (s_c - s_ab) * np.outer(u_c, u_c)

    new_lat = struct.lattice_vectors_angstrom @ strain_mat
    new_sites = tuple(
        _dc_replace(s, cart_coords_angstrom=(s.frac_coords @ new_lat)) for s in struct.sites
    )
    return _dc_replace(struct, lattice_vectors_angstrom=new_lat, sites=new_sites)


def _fit_local_trigonal_octahedral_frame(ligand_vecs_A: Sequence[np.ndarray]) -> np.ndarray:
    """
    Fits a right-handed local octahedral cubic frame `R in SO(3)` (`r_cryst = R @ r_local_cubic`)
    whose three axes `(+x, +y, +z)` lie along the actual `M-O` octahedral ligand bonds.
    For trigonal corundum-like octahedra (where all 6 bonds have `|z| > 0.2 |v|` and `[1,1,1] || +c`),
    orients `(+x, +y, +z)` along the 3 upper (`z > 0`) bonds with canonical right-handed ordering
    around `+c`, preserving exact compatibility with `CRYST_TO_CUBIC_MATRIX`.
    """
    vecs = [np.asarray(v, dtype=np.float64).reshape(3) for v in ligand_vecs_A if float(np.linalg.norm(v)) > 1.0e-12]
    if len(vecs) in (4, 5, 6):
        n_lig = len(vecs)
        unit_v = [v / float(np.linalg.norm(v)) for v in vecs]
        # Pair opposite ligands (u_i . u_j < -0.5) to extract octahedral / equatorial axes
        used = [False] * n_lig
        axes_raw: List[np.ndarray] = []
        for i in range(n_lig):
            if used[i]:
                continue
            best_j = -1
            best_dot = 1.0
            for j in range(i + 1, n_lig):
                if used[j]:
                    continue
                d_ij = float(np.dot(unit_v[i], unit_v[j]))
                if d_ij < best_dot:
                    best_dot = d_ij
                    best_j = j
            if best_j >= 0 and best_dot < -0.5:
                used[i] = used[best_j] = True
                ax = unit_v[i] - unit_v[best_j]
                ax /= float(np.linalg.norm(ax))
                axes_raw.append(ax)
        if len(axes_raw) == 2:
            # Square-planar (4-coord) or elongated/pyramidal (4/5-coord):
            # the 2 opposite pairs define local equatorial (x, y) and their cross product defines apical z!
            ax_z = np.cross(axes_raw[0], axes_raw[1])
            nrm_z = float(np.linalg.norm(ax_z))
            if nrm_z > 0.2:
                ax_z /= nrm_z
                if float(ax_z[2]) < 0.0:
                    ax_z = -ax_z
                # Pick equatorial x closest to global +x, y = z x x (then SVD-orthogonalize to SO(3))
                a0, a1 = axes_raw[0], axes_raw[1]
                if abs(float(a1[0])) > abs(float(a0[0])):
                    a0, a1 = a1, a0
                if float(a0[0]) < 0.0:
                    a0 = -a0
                if float(np.dot(np.cross(ax_z, a0), a1)) < 0.0:
                    a1 = -a1
                m_mat = np.column_stack([a0, a1, ax_z])
                u_s, _, vt_s = np.linalg.svd(m_mat)
                r_so3 = u_s @ vt_s
                if float(np.linalg.det(r_so3)) < 0.0:
                    u_s[:, 1] *= -1.0
                    r_so3 = u_s @ vt_s
                return r_so3
        if len(axes_raw) == 3:
            # Check if this is a corundum-like trigonal octahedron with [1,1,1] || +c
            # (all 3 axes have |z| > 0.25) vs a general/cubic perovskite octahedron
            all_tilted_c = all(abs(float(ax[2])) > 0.25 for ax in axes_raw)
            if all_tilted_c:
                # Orient all 3 axes into upper hemisphere z > 0 and sort by azimuth around +c
                axes_up = [ax if float(ax[2]) >= 0.0 else -ax for ax in axes_raw]
                # Check if [1,1,1] is closely aligned with +c
                c_sum = axes_up[0] + axes_up[1] + axes_up[2]
                c_sum /= float(np.linalg.norm(c_sum))
                if abs(float(c_sum[2])) > 0.95:
                    # Use canonical trigonal frame (matching CRYST_TO_CUBIC_MATRIX azimuth)
                    r_base = CRYST_TO_CUBIC_MATRIX.T
                    def _c3_dir(vs: Sequence[np.ndarray]) -> complex:
                        acc = 0.0 + 0.0j
                        for vv in vs:
                            rho = math.hypot(float(vv[0]), float(vv[1]))
                            if rho <= 1.0e-12:
                                continue
                            ang = math.atan2(float(vv[1]), float(vv[0]))
                            if float(vv[2]) < 0.0:
                                ang += math.pi
                            acc += complex(math.cos(3.0 * ang), math.sin(3.0 * ang))
                        return acc
                    z_b = _c3_dir([r_base[:, 0], r_base[:, 1], r_base[:, 2], -r_base[:, 0], -r_base[:, 1], -r_base[:, 2]])
                    z_s = _c3_dir(vecs)
                    if abs(z_s) > 1.0e-12 and abs(z_b) > 1.0e-12:
                        dphi = (math.atan2(z_s.imag, z_s.real) - math.atan2(z_b.imag, z_b.real)) / 3.0
                        cp, sp_a = math.cos(dphi), math.sin(dphi)
                        rz = np.array([[cp, -sp_a, 0.0], [sp_a, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                        return rz @ r_base
            # General / cubic octahedron: align closest to global (x, y, z) and polar-orthogonalize to SO(3)
            assigned: List[np.ndarray] = []
            rem = list(axes_raw)
            for coord in range(3):
                best_k = int(np.argmax([abs(float(a[coord])) for a in rem]))
                ax = rem.pop(best_k)
                if float(ax[coord]) < 0.0:
                    ax = -ax
                assigned.append(ax)
            m_mat = np.column_stack(assigned)
            u_s, _, vt_s = np.linalg.svd(m_mat)
            r_so3 = u_s @ vt_s
            if float(np.linalg.det(r_so3)) < 0.0:
                u_s[:, -1] *= -1.0
                r_so3 = u_s @ vt_s
            return r_so3

    raise ValueError(
        f"Cannot determine local octahedral/planar axes from {len(vecs)} ligand(s) within anion_bond_cutoff_A; "
        "adjust 'anion_bond_cutoff_A' or provide an explicit hopping matrix."
    )


def build_corundum_pair_hopping_matrix(
    structure_or_cif: Any = "corundum",
    shell_index: int = 1,
    *,
    center_element: str = "Al",
    anion_element: str = "O",
    pressure_GPa: float = 0.0,
    n_orb: int = 5,
    V_pds_eV: float = -1.85,
    V_pdp_eV: float = 0.95,
    delta_pd_eV: float = 5.5,
    V_dds_eV: float = -0.55,
    V_ddp_eV: float = 0.30,
    V_ddd_eV: float = -0.06,
    r0_pd_A: float = 1.91,
    r0_dd_A: float = 2.654,
    anion_bond_cutoff_A: float = 2.25,
) -> Dict[str, Any]:
    """
    Constructs the microscopic inter-site `d-d` + oxygen-mediated `d-p-d` Slater-Koster hopping
    matrix `T` [in `meV`, for `H_hop = -sum_{a,b,s} (T_{ab} c^+_{1,a,s} c_{2,b,s} + h.c.)`] for
    neighbor shell `shell_index` (`1 = face-sharing 1nn`, `2 = edge-sharing 2nn`, `3 = corner-sharing 3nn`,
    `4 = corner-sharing 4nn`) directly from a corundum or general oxide CIF (`F8` + `F11`).

    Handles non-ideal bond angles (`~84.6 deg` face-sharing `1nn`, `~93.6 deg` edge-sharing `2nn`,
    `~120.4 deg` / `~132.2 deg` corner-sharing `3nn`/`4nn`), sublattice octahedral rotations around
    the trigonal `c`-axis, and hydrostatic pressure compression (`pressure_GPa`, e.g. `2.0 GPa`)
    via Harrison power-law scaling `V_pd ~ (r0_pd / r)^3.5` and `V_dd ~ (r0_dd / r)^5.0`.
    """
    from .substitutional_lattice import _lattice_search_bounds, enumerate_neighbor_shells

    if n_orb not in (3, 5):
        raise ValueError(f"n_orb must be 3 ('t2g') or 5 ('d'), got {n_orb}.")
    if float(delta_pd_eV) <= 0.0:
        raise ValueError(f"Charge-transfer gap delta_pd_eV must be positive, got {delta_pd_eV}.")

    struct = apply_hydrostatic_pressure_to_structure(structure_or_cif, pressure_GPa=pressure_GPa)
    shell_data = enumerate_neighbor_shells(
        struct,
        center_element=center_element,
        anion_element=anion_element,
        max_distance_A=4.5,
        anion_bond_cutoff_A=anion_bond_cutoff_A,
    )
    shells = shell_data["shells"]
    sh_match = [s for s in shells if int(s.shell_index) == int(shell_index)]
    if not sh_match:
        raise ValueError(
            f"Requested shell_index={shell_index} not found within 4.5 A; available shells: "
            f"{[int(s.shell_index) for s in shells]}."
        )
    sh_info = sh_match[0]

    cat_sites = [s for s in struct.sites if s.element.lower() == center_element.strip().lower()]
    anion_sites = [s for s in struct.sites if s.element.lower() == anion_element.strip().lower()]
    lat = struct.lattice_vectors_angstrom

    r1 = np.asarray(cat_sites[0].cart_coords_angstrom, dtype=np.float64)
    dr = np.asarray(sh_info.representative_vector_A, dtype=np.float64)
    r2 = r1 + dr
    r_mm = float(np.linalg.norm(dr))

    # Locate first-shell anion ligands around r1 and r2
    b1, b2, b3 = _lattice_search_bounds(lat, float(anion_bond_cutoff_A) + r_mm + 0.2)
    anion_carts = np.array([s.cart_coords_angstrom for s in anion_sites], dtype=np.float64)

    lig1_map: Dict[Tuple[int, int, int, int], np.ndarray] = {}
    lig2_map: Dict[Tuple[int, int, int, int], np.ndarray] = {}
    for i1 in range(-b1, b1 + 1):
        for i2 in range(-b2, b2 + 1):
            for i3 in range(-b3, b3 + 1):
                sh_c = i1 * lat[0] + i2 * lat[1] + i3 * lat[2]
                pts = anion_carts + sh_c[None, :]
                d1 = np.linalg.norm(pts - r1[None, :], axis=1)
                d2 = np.linalg.norm(pts - r2[None, :], axis=1)
                for ia in np.where((d1 > 1.0e-5) & (d1 <= float(anion_bond_cutoff_A)))[0]:
                    lig1_map[(int(ia), i1, i2, i3)] = pts[int(ia)]
                for ia in np.where((d2 > 1.0e-5) & (d2 <= float(anion_bond_cutoff_A)))[0]:
                    lig2_map[(int(ia), i1, i2, i3)] = pts[int(ia)]

    r_frame1 = _fit_local_trigonal_octahedral_frame([p - r1 for p in lig1_map.values()])
    r_frame2 = _fit_local_trigonal_octahedral_frame([p - r2 for p in lig2_map.values()])
    d_rot1 = _d_orbital_rotation_matrix(r_frame1)  # global <- local_1
    d_rot2 = _d_orbital_rotation_matrix(r_frame2)  # global <- local_2

    # 1. Direct metal-metal d-d hopping (Harrison r^-5 scaling)
    scale_dd = (float(r0_dd_A) / r_mm) ** 5.0
    t_dd_glob = slater_koster_dd_matrix(
        dr,
        V_dds_meV=1000.0 * float(V_dds_eV) * scale_dd,
        V_ddp_meV=1000.0 * float(V_ddp_eV) * scale_dd,
        V_ddd_meV=1000.0 * float(V_ddd_eV) * scale_dd,
    )
    # Convention: H_hop = -T c_1^+ c_2 => T = -<d_1 | H_1body | d_2>
    t_direct_local = -(d_rot1.T @ t_dd_glob @ d_rot2)

    # 2. Oxygen-mediated d-p-d super-hopping across all shared bridging anions:
    #    H_eff(1<-2) = -sum_k <d_1|H|p_k><p_k|H|d_2> / Delta_pd => T_dpd = +sum_k V_{1,p_k} V_{2,p_k}^T / Delta_pd
    shared_keys = sorted(set(lig1_map.keys()).intersection(lig2_map.keys()))
    delta_pd_mev = 1000.0 * float(delta_pd_eV)
    t_dpd_glob = np.zeros((5, 5), dtype=np.float64)
    bridging_details: List[Dict[str, float]] = []
    for k_sh in shared_keys:
        ro = lig1_map[k_sh]
        v_1o = ro - r1
        v_2o = ro - r2
        d_1o = float(np.linalg.norm(v_1o))
        d_2o = float(np.linalg.norm(v_2o))
        sc1 = (float(r0_pd_A) / d_1o) ** 3.5
        sc2 = (float(r0_pd_A) / d_2o) ** 3.5
        v1_dp = slater_koster_dp_matrix(
            v_1o,
            V_pds_meV=1000.0 * float(V_pds_eV) * sc1,
            V_pdp_meV=1000.0 * float(V_pdp_eV) * sc1,
        )
        v2_dp = slater_koster_dp_matrix(
            v_2o,
            V_pds_meV=1000.0 * float(V_pds_eV) * sc2,
            V_pdp_meV=1000.0 * float(V_pdp_eV) * sc2,
        )
        t_dpd_glob += (v1_dp @ v2_dp.T) / delta_pd_mev
        cos_ang = float(np.clip(np.dot(-v_1o, -v_2o) / max(1.0e-15, d_1o * d_2o), -1.0, 1.0))
        bridging_details.append(
            {
                "d1_O_A": d_1o,
                "d2_O_A": d_2o,
                "angle_M_O_M_deg": math.degrees(math.acos(cos_ang)),
            }
        )

    t_dpd_local = d_rot1.T @ t_dpd_glob @ d_rot2
    t_tot_5 = np.asarray(t_direct_local + t_dpd_local, dtype=np.float64)
    t_out = np.asarray(t_tot_5[:3, :3] if n_orb == 3 else t_tot_5, dtype=np.float64).copy()
    t_dir_out = np.asarray(t_direct_local[:3, :3] if n_orb == 3 else t_direct_local, dtype=np.float64).copy()
    t_dpd_out = np.asarray(t_dpd_local[:3, :3] if n_orb == 3 else t_dpd_local, dtype=np.float64).copy()

    return {
        "shell_index": int(shell_index),
        "pressure_GPa": float(pressure_GPa),
        "distance_A": r_mm,
        "sharing_topology": sh_info.sharing_topology,
        "shared_anion_count": len(shared_keys),
        "bridging_angles_deg": list(sh_info.bridging_angles_deg),
        "bridging_bonds": bridging_details,
        "hopping_matrix_meV": t_out,
        "direct_dd_matrix_meV": t_dir_out,
        "oxygen_dpd_matrix_meV": t_dpd_out,
        "site1_local_cubic_frame": r_frame1,
        "site2_local_cubic_frame": r_frame2,
    }


def extract_wannier_pair_hopping_matrix(
    bond_spec: Mapping[str, Any],
    *,
    n_orb: int = 5,
) -> np.ndarray:
    """
    Extracts the `n_orb x n_orb` inter-site hopping matrix `T` [in `meV`, following the
    Equipoise convention `H_hop = -T c_1^+ c_2 + h.c.` => `T = -H_Wannier(R)[orb1, orb2]`]
    from a `WannierTightBinding` object or `*_hr.dat` text (`F8`).
    """
    from .abinitio import WannierTightBinding, parse_wannier90_hr

    valid_wan_keys = {
        "wannier_tb", "wannier_hr_text", "R", "cell_offset",
        "site_u", "site_v", "site1_orbitals", "site2_orbitals",
        "wannier_sign", "axis", "energy_unit", "geometry",
    }
    unk_wan = sorted(set(bond_spec.keys()) - valid_wan_keys)
    if unk_wan:
        raise ValueError(
            f"Unknown key(s) in Wannier bond_spec: {unk_wan}; supported keys: {sorted(valid_wan_keys)}."
        )

    if "wannier_tb" in bond_spec and isinstance(bond_spec["wannier_tb"], WannierTightBinding):
        tb = bond_spec["wannier_tb"]
    elif "wannier_hr_text" in bond_spec:
        tb = parse_wannier90_hr(str(bond_spec["wannier_hr_text"]))
    else:
        raise ValueError("Expected 'wannier_tb' (WannierTightBinding) or 'wannier_hr_text' in bond_spec.")

    r_cell_raw = bond_spec.get("R", bond_spec.get("cell_offset", (0, 0, 0)))
    r_cell = (int(r_cell_raw[0]), int(r_cell_raw[1]), int(r_cell_raw[2]))
    if tb._find_r_index(r_cell) is None:
        raise KeyError(
            f"Requested cell vector R={r_cell} not found in WannierTightBinding model "
            f"(available R vectors: {[tuple(int(x) for x in rv) for rv in tb.r_vectors[:12]]})."
        )
    if "site_u" in bond_spec and "site_v" in bond_spec:
        t_blk = tb.hopping_block_meV(int(bond_spec["site_u"]), int(bond_spec["site_v"]), r_cell)
        if t_blk.shape != (n_orb, n_orb):
            raise ValueError(f"Wannier site hopping block shape {t_blk.shape} does not match n_orb={n_orb}.")
        return np.asarray(t_blk, dtype=np.complex128)

    orb1 = list(bond_spec.get("site1_orbitals", list(range(n_orb))))
    orb2 = list(
        bond_spec.get(
            "site2_orbitals",
            list(range(n_orb, 2 * n_orb)) if tb.num_wann >= 2 * n_orb else list(range(n_orb)),
        )
    )
    if len(orb1) != n_orb or len(orb2) != n_orb:
        raise ValueError(
            f"Wannier orbital index slices ({len(orb1)}, {len(orb2)}) must match n_orb={n_orb}."
        )
    idx = tb._find_r_index(r_cell)
    if idx is None:
        raise KeyError(
            f"Requested cell vector R={r_cell} not found in WannierTightBinding model "
            f"(available R vectors: {[tuple(int(x) for x in rv) for rv in tb.r_vectors[:12]]})."
        )
    sign_conv = float(bond_spec.get("wannier_sign", -1.0))
    h_slice = tb.h_r_meV[idx][np.ix_(orb1, orb2)] / float(tb.ndegen[idx])
    return (sign_conv * np.asarray(h_slice, dtype=np.complex128)).reshape(n_orb, n_orb)


def estimate_two_site_downfolding_resources(
    spec: Any,
    *,
    method: str = "auto",
    max_exact_2site_dim: int = 10000,
) -> Dict[str, Any]:
    """
    Predicts Hilbert-space dimension (e.g. `38,760` for `5`-orbital `d^3 - d^3` `Cr^3+` pairs),
    charge-sector decomposition, memory footprint (`MiB`), and 1-CPU wall-clock runtime (`s`)
    before launching `downfold_two_site_exchange` or `downfold_excited_pair_exchange` (`F8`).
    """
    from .single_ion import _TM_ION_PRESETS

    def _infer_norb_nelec_tdim(obj: Any) -> Tuple[int, int, int, str]:
        if isinstance(obj, ProjectedMultipletResult):
            mod = obj.ion_result.model
            if not isinstance(mod, TransitionMetalIonCEF):
                raise ValueError("2-site downfolding resource estimator requires a transition-metal ion.")
            return mod.n_orb, mod.n_elec, obj.certificate.target_dim, obj.ion_result.spec.shell
        if isinstance(obj, SingleIonResult):
            mod = obj.model
            if not isinstance(mod, TransitionMetalIonCEF):
                raise ValueError("2-site downfolding resource estimator requires a transition-metal ion.")
            return mod.n_orb, mod.n_elec, 4, obj.spec.shell
        if isinstance(obj, SingleIonSpec):
            sh = obj.shell.strip().lower()
            if sh in _TM_ION_PRESETS:
                sub, nel = _TM_ION_PRESETS[sh]
                return (3 if sub == "t2g" else 5), nel, 4, obj.shell
        if isinstance(obj, Mapping):
            sh_raw = str(obj.get("shell", obj.get("ion", "d3"))).strip().lower()
            if sh_raw in _TM_ION_PRESETS:
                sub, nel = _TM_ION_PRESETS[sh_raw]
                n_o = 3 if sub == "t2g" else 5
            elif sh_raw.startswith("t2g") and sh_raw[3:].isdigit():
                n_o, nel = 3, int(sh_raw[3:])
            elif sh_raw.startswith("d") and sh_raw[1:].isdigit():
                n_o, nel = 5, int(sh_raw[1:])
            else:
                raise ValueError(f"Unrecognized transition-metal shell {sh_raw!r} in resource estimate.")
            t_dim = int(obj.get("site_target_dim", 4))
            return n_o, nel, t_dim, sh_raw
        raise TypeError(f"Unsupported spec type {type(obj).__name__} for estimate_two_site_downfolding_resources.")

    req_method = str(method).strip().lower()
    target_dim_override: int | None = None
    excited_pair = False
    if isinstance(spec, tuple) and len(spec) == 2:
        n_o1, nel1, td1, sh1 = _infer_norb_nelec_tdim(spec[0])
        n_o2, nel2, td2, _ = _infer_norb_nelec_tdim(spec[1])
        if n_o1 != n_o2:
            raise ValueError(f"Mismatched orbital counts {n_o1} vs {n_o2}.")
        n_orb = n_o1
        d12 = td1 * td2
        sh_label = sh1
    elif isinstance(spec, Mapping):
        n_orb, nel1, td1, sh_label = _infer_norb_nelec_tdim(spec)
        nel2 = int(spec.get("n_elec_2", nel1))
        excited_pair = bool(spec.get("excited_pair", False))
        if "method" in spec and req_method == "auto":
            req_method = str(spec["method"]).strip().lower()
        if "max_exact_2site_dim" in spec:
            max_exact_2site_dim = int(spec["max_exact_2site_dim"])
        if "target_dim" in spec:
            target_dim_override = int(spec["target_dim"])
        d12 = target_dim_override if target_dim_override is not None else ((2 * td1 * td1) if excited_pair else (td1 * td1))
    else:
        n_orb, nel1, td1, sh_label = _infer_norb_nelec_tdim(spec)
        nel2 = nel1
        d12 = td1 * td1

    m_modes = 2 * n_orb
    tot_modes = 2 * m_modes
    tot_elec = nel1 + nel2
    d_cluster = math.comb(tot_modes, tot_elec)
    d_site1 = math.comb(m_modes, nel1)
    d_site2 = math.comb(m_modes, nel2)

    sectors_info: List[Dict[str, int]] = []
    op_bytes = 0
    for n1 in range(max(0, tot_elec - m_modes), min(m_modes, tot_elec) + 1):
        n2 = tot_elec - n1
        ds1 = math.comb(m_modes, n1)
        ds2 = math.comb(m_modes, n2)
        sectors_info.append({"n1": n1, "n2": n2, "dim1": ds1, "dim2": ds2, "sector_dim": ds1 * ds2})
        op_bytes += (ds1 * ds1 + ds2 * ds2) * 16 + m_modes * ds1 * max(1, ds2) * 8

    if req_method in ("auto", ""):
        chosen = "exact_lowdin" if (d_cluster <= int(max_exact_2site_dim) and not (excited_pair and d_cluster > 1500)) else "second_order_sw"
    elif req_method in ("exact", "lowdin", "exact_lowdin", "ed"):
        chosen = "exact_lowdin"
    elif req_method in ("sw", "sw2", "second_order", "second_order_sw", "perturbative"):
        chosen = "second_order_sw"
    else:
        chosen = req_method

    hard_cap = max(int(max_exact_2site_dim), 60000)
    if chosen == "exact_lowdin":
        eligible = (d_cluster <= hard_cap) and not (excited_pair and d_cluster > 1500)
        reason = (
            f"Exact charge-sector-factored 2-site Block Krylov + Löwdin projection (dim = {d_cluster})."
            if eligible
            else f"2-site Fock dimension {d_cluster} (excited_pair={excited_pair}) exceeds exact_lowdin limit; use 'second_order_sw'."
        )
        if d_cluster <= 600:
            est_mem_mib = max(0.5, (d_cluster * d_cluster * 16.0 * 2.5) / (1024.0 * 1024.0))
            est_time_s = 0.008 + 2.5e-9 * (d_cluster ** 3)
        else:
            b_width = d12 + 3
            n_steps_est = 10
            krylov_cols = b_width * n_steps_est
            # Q_all + HQ_all + working buffers (complex128 = 16 B) + sector operators
            vec_bytes = 2.6 * float(d_cluster) * float(krylov_cols) * 16.0
            est_mem_mib = (vec_bytes + float(op_bytes)) / (1024.0 * 1024.0)
            est_time_s = 0.05 + 1.95e-4 * float(d_cluster) * (float(b_width) / 19.0)
    else:
        eligible = True
        reason = f"Exact full-multiplet 2nd-order Schrieffer-Wolff charge-transfer resolvent (cluster dim = {d_cluster})."
        ct_dim = math.comb(m_modes, min(m_modes, nel1 + 1)) * math.comb(m_modes, max(0, nel2 - 1))
        est_mem_mib = max(1.0, (2.5 * float(ct_dim) * float(d12) * 16.0 + float(op_bytes)) / (1024.0 * 1024.0))
        est_time_s = 0.01 + 1.6e-5 * float(ct_dim) * (float(d12) / 16.0)

    return {
        "family": "two_site_downfolding",
        "shell": sh_label,
        "solver": chosen,
        "method": chosen,
        "eligible": bool(eligible),
        "reason": reason,
        "cluster_hilbert_dim": int(d_cluster),
        "single_site_dims": (int(d_site1), int(d_site2)),
        "target_subspace_dim": int(d12),
        "charge_sectors": sectors_info,
        "estimated_memory_mib": round(float(est_mem_mib), 3),
        "estimated_wall_time_s": round(float(est_time_s), 3),
    }


@dataclass
class ExcitedPairExchangeResult:
    """
    Output of `F8` microscopic downfolding onto the 32-dimensional resonant excited-pair
    direct-sum subspace `(^2E otimes ^4A_2) (+) (^4A_2 otimes ^2E)` (or general `(E_1 x G_2) (+) (G_1 x E_2)`).
    """

    bond_label: str
    method_used: str
    cluster_hilbert_dim: int
    sector_dim: int  # 16 for ^2E (4) x ^4A_2 (4)
    total_target_dim: int  # 32 for (^2E x ^4A_2) (+) (^4A_2 x ^2E)
    hopping_matrix_meV: np.ndarray
    effective_hamiltonian_meV: np.ndarray  # (32, 32)
    block_EG_meV: np.ndarray  # H_{AA} (16, 16): site 1 excited, site 2 ground
    block_GE_meV: np.ndarray  # H_{BB} (16, 16): site 1 ground, site 2 excited
    resonant_transfer_block_meV: np.ndarray  # H_{AB} (16, 16): exciton transfer
    eigenvalues_rel_meV: np.ndarray  # 32 relative eigenvalues [meV]
    excitation_origin_meV: float  # bare E(^2E) - E(^4A_2) + diagonal superexchange shift [meV]
    delta_2E_meV: float  # single-ion ^2E Kramers splitting [meV]
    J_exc_isotropic_meV: float  # isotropic excited-ground spin exchange J_a [meV]
    J_exc_orbital_diff_meV: float  # orbital-dependent exchange J_b [meV]
    V_res_scalar_meV: float  # scalar exciton-swap amplitude Tr(P_swap^dag H_AB) / 16 [meV]
    V_res_rms_meV: float  # total RMS exciton-transfer coupling ||H_AB||_F / sqrt(16) [meV]
    certificate: ProjectionCertificate

    def in_unit(self, energy_unit: str = "cm-1") -> Dict[str, Any]:
        """Returns all energetic excited-pair quantities converted from `meV` to `energy_unit`."""
        from .units import convert_energy

        scale = float(convert_energy(1.0, "meV", energy_unit))
        return {
            "energy_unit": str(energy_unit),
            "bond_label": self.bond_label,
            "method_used": self.method_used,
            "hopping_matrix": self.hopping_matrix_meV * scale,
            "effective_hamiltonian": self.effective_hamiltonian_meV * scale,
            "eigenvalues_rel": self.eigenvalues_rel_meV * scale,
            "excitation_origin": float(self.excitation_origin_meV) * scale,
            "delta_2E": float(self.delta_2E_meV) * scale,
            "J_exc_isotropic": float(self.J_exc_isotropic_meV) * scale,
            "J_exc_orbital_diff": float(self.J_exc_orbital_diff_meV) * scale,
            "V_res_scalar": float(self.V_res_scalar_meV) * scale,
            "V_res_rms": float(self.V_res_rms_meV) * scale,
            "excited_span": float(np.ptp(self.eigenvalues_rel_meV)) * scale,
        }

    def to_summary_dict(self, *, energy_unit: str = "meV") -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "bond_label": self.bond_label,
            "method_used": self.method_used,
            "cluster_hilbert_dim": int(self.cluster_hilbert_dim),
            "sector_dim": int(self.sector_dim),
            "total_target_dim": int(self.total_target_dim),
            "excitation_origin_meV": float(self.excitation_origin_meV),
            "delta_2E_meV": float(self.delta_2E_meV),
            "J_exc_isotropic_meV": float(self.J_exc_isotropic_meV),
            "J_exc_orbital_diff_meV": float(self.J_exc_orbital_diff_meV),
            "V_res_scalar_meV": float(self.V_res_scalar_meV),
            "V_res_rms_meV": float(self.V_res_rms_meV),
            "excited_span_meV": float(np.ptp(self.eigenvalues_rel_meV)),
            "certificate": self.certificate.to_dict(),
        }
        if str(energy_unit).strip().lower() != "mev":
            conv = self.in_unit(energy_unit)
            out["energy_unit"] = conv["energy_unit"]
            out["excitation_origin"] = conv["excitation_origin"]
            out["delta_2E"] = conv["delta_2E"]
            out["J_exc_isotropic"] = conv["J_exc_isotropic"]
            out["J_exc_orbital_diff"] = conv["J_exc_orbital_diff"]
            out["V_res_scalar"] = conv["V_res_scalar"]
            out["V_res_rms"] = conv["V_res_rms"]
            out["excited_span"] = conv["excited_span"]
        return out

    def to_ruby_pair_spec(
        self,
        ground_exchange: BondExchangeResult,
        *,
        pair_type: str = "1nn",
    ) -> Any:
        """Bridges microscopic `F8` ground + excited pair results directly into an `F7` `RubyPairSpec`."""
        from .ruby_pair import RubyPairSpec
        from .units import convert_energy

        mev_to_cm = float(convert_energy(1.0, "meV", "cm^-1"))
        j_gnd_iso = float(np.trace(ground_exchange.exchange_tensor_meV) / 3.0)
        gnd_mean_shift = float(getattr(ground_exchange, "mean_energy_shift_meV", 0.0))
        is_2nn = str(pair_type).strip().lower() == "2nn"
        return RubyPairSpec(
            pair_type=str(pair_type),
            J_cm_inv=j_gnd_iso * mev_to_cm,
            j_cm_inv=float(ground_exchange.J_biquadratic_meV) * mev_to_cm,
            D1_cm_inv=0.0,
            E0_cm_inv=(float(self.excitation_origin_meV) - gnd_mean_shift) * mev_to_cm,
            Delta_2E_cm_inv=float(self.delta_2E_meV) * mev_to_cm,
            J_a_cm_inv=float(self.J_exc_isotropic_meV) * mev_to_cm,
            J_b_cm_inv=float(self.J_exc_orbital_diff_meV) * mev_to_cm,
            V_res_cm_inv=float(self.V_res_scalar_meV) * mev_to_cm,
            homonuclear_resonance=True,
            dipole_weight_sym=0.0 if is_2nn else 1.0,
            dipole_weight_antisym=2.0 if is_2nn else 1.0,
            source="downfolded_f8",
            reference="Microscopic two-site Slater-Koster / Schrieffer-Wolff downfolding (F8)",
        )


def downfold_excited_pair_exchange(
    ion_or_excited_proj: SingleIonResult | ProjectedMultipletResult,
    bond_spec: Mapping[str, Any] | np.ndarray,
    *,
    ground_proj: ProjectedMultipletResult | None = None,
    ground_keep: Any = None,
    excited_keep: Any = None,
    bond_label: str = "corundum_pair",
    energy_unit: str = "meV",
    method: str = "second_order_sw",
    max_leakage_weight: float = 0.15,
    min_overlap_sv: float = 0.85,
    strict: bool = True,
) -> ExcitedPairExchangeResult:
    """
    Constructs the microscopic effective Hamiltonian in the 32-dimensional resonant excited-pair
    direct-sum subspace `(^2E otimes ^4A_2) (+) (^4A_2 otimes ^2E)` (`F8`), extracting both the
    excited-ground superexchange `(J_a, J_b)` and the off-diagonal superexchange-mediated resonant
    exciton transfer block `H_{AB}` (`V_res`).

    Supports `method="second_order_sw"` (`< 25 ms` on 5-orbital `d^3 - d^3`, `dim = 38,760`) and
    `method="exact_lowdin"` (exact target-subspace Löwdin projection for `d_cluster <= 1,500`,
    such as `t2g^3 - t2g^3` `dim = 924`, for non-perturbative cross-verification).

    `energy_unit` specifies the **input** unit of hopping amplitudes in `bond_spec`
    (an explicit `np.ndarray` or `"matrix"`, `"t"`, `"t1".."t4"`, `"t_pi"`, `"t_sigma"`, `"t_eg"`),
    and is ignored for `"corundum_sk"` and `"wannier_tb"` (which construct hopping directly in `meV`).
    All `*_meV` attributes on the returned `ExcitedPairExchangeResult` are always stored in `meV`;
    use `result.in_unit("cm-1")` or `result.to_summary_dict(energy_unit="cm-1")` for converted outputs.
    """
    if isinstance(ion_or_excited_proj, SingleIonResult):
        ion_res = ion_or_excited_proj
        g_sel = ground_keep if ground_keep is not None else {"label": "4A2"}
        e_sel = excited_keep if excited_keep is not None else {"label": "2E"}
        p_gnd = ground_proj if ground_proj is not None else project_low_energy_multiplet(ion_res, keep=g_sel, strict=strict)
        p_exc = project_low_energy_multiplet(ion_res, keep=e_sel, strict=strict)
    else:
        p_exc = ion_or_excited_proj
        ion_res = p_exc.ion_result
        g_sel = ground_keep if ground_keep is not None else "lowest_multiplet"
        p_gnd = ground_proj if ground_proj is not None else project_low_energy_multiplet(ion_res, keep=g_sel, strict=strict)

    m = ion_res.model
    if not isinstance(m, TransitionMetalIonCEF):
        raise ValueError("downfold_excited_pair_exchange requires a TransitionMetalIonCEF model (e.g. 'Cr3+', 'd3', 't2g3').")

    if isinstance(bond_spec, np.ndarray):
        b_dict: Mapping[str, Any] = {"matrix": bond_spec, "axis": "z"}
    else:
        b_dict = bond_spec
    t_mat_meV, t_so_meV, _, r_rel_exc = _build_spin_orbital_hopping_matrix(
        b_dict, n_orb=m.n_orb, default_axis="z", energy_unit=energy_unit, return_r_rel=True
    )

    n_o = m.n_orb
    n_m = 2 * n_o
    tot_modes = 2 * n_m
    tot_elec = 2 * m.n_elec
    d_cluster = math.comb(tot_modes, tot_elec)

    v_e = p_exc.operator_dictionary.isometry  # (D_ion, d_e)
    v_g = p_gnd.operator_dictionary.isometry  # (D_ion, d_g)
    d_e = v_e.shape[1]
    d_g = v_g.shape[1]
    d_sec = d_e * d_g  # 16
    d_tot = 2 * d_sec  # 32

    if float(np.linalg.norm(v_e.conj().T @ v_g)) > 1.0e-8:
        raise ValueError("Excited and ground multiplets must be orthogonal subspaces of the single-ion Hamiltonian.")

    h0_e = p_exc.operator_dictionary.effective_operators["H_eff_meV"]
    h0_g = p_gnd.operator_dictionary.effective_operators["H_eff_meV"]
    off_e_arr = p_exc.operator_dictionary.effective_operators.get("H_eff_abs_offset_meV")
    off_g_arr = p_gnd.operator_dictionary.effective_operators.get("H_eff_abs_offset_meV")
    off_e = float(np.real(off_e_arr[0, 0])) if off_e_arr is not None else 0.0
    off_g = float(np.real(off_g_arr[0, 0])) if off_g_arr is not None else 0.0

    # Unperturbed 32x32 block-diagonal Hamiltonian (relative to E_0(ground) + E_0(excited))
    h0_aa = np.kron(h0_e, np.eye(d_g, dtype=np.complex128)) + np.kron(np.eye(d_e, dtype=np.complex128), h0_g)
    h0_bb = np.kron(h0_g, np.eye(d_e, dtype=np.complex128)) + np.kron(np.eye(d_g, dtype=np.complex128), h0_e)
    h_sw_32 = np.zeros((d_tot, d_tot), dtype=np.complex128)
    h_sw_32[:d_sec, :d_sec] = h0_aa
    h_sw_32[d_sec:, d_sec:] = h0_bb

    e_base_pair = 2.0 * float(ion_res.ground_energy_raw_meV) + off_e + off_g
    e_ref_32 = e_base_pair + np.real(np.diag(h_sw_32))

    # Build creation/annihilation matrices onto exact d^{n+1} and d^{n-1} eigenstates once for [V_e, V_g]
    v_eg_cat = np.hstack([v_e, v_g])  # (D_ion, d_e + d_g)
    _, s2i_p, wp, vp = _solve_closed_or_open_tm_sector(m, m.n_elec + 1)
    _, s2i_m, wm, vm = _solve_closed_or_open_tm_sector(m, m.n_elec - 1)
    dp, dm = len(wp), len(wm)

    c_raw = np.zeros((n_m, dp, m.dim), dtype=np.complex128)
    a_raw = np.zeros((n_m, dm, m.dim), dtype=np.complex128)
    for col, st in enumerate(m.basis_states):
        for mode in range(n_m):
            sg_c, st_c = _fermion_create_sign_and_state(st, mode)
            if sg_c:
                c_raw[mode, s2i_p[st_c], col] = float(sg_c)
            sg_a, st_a = _fermion_annihilate_sign_and_state(st, mode)
            if sg_a:
                a_raw[mode, s2i_m[st_a], col] = float(sg_a)

    c_cat = [vp.conj().T @ c_raw[p] @ v_eg_cat for p in range(n_m)]
    a_cat = [vm.conj().T @ a_raw[p] @ v_eg_cat for p in range(n_m)]
    c_e = [x[:, :d_e] for x in c_cat]
    c_g = [x[:, d_e:] for x in c_cat]
    a_e = [x[:, :d_e] for x in a_cat]
    a_g = [x[:, d_e:] for x in a_cat]

    leak_sum = 0.0
    min_ct_gap = float("inf")
    e_inter_pm = (wp[:, None] + wm[None, :]).reshape(-1)
    e_inter_mp = (wm[:, None] + wp[None, :]).reshape(-1)

    # Channel A (2 -> 1): N+1 on site 1, N-1 on site 2
    sign_2to1 = -1.0 if (m.n_elec & 1) else 1.0
    w_a_21 = np.zeros((dp * dm, d_sec), dtype=np.complex128)
    w_b_21 = np.zeros((dp * dm, d_sec), dtype=np.complex128)
    for p_idx in range(n_m):
        for q_idx in range(n_m):
            tpq = complex(t_so_meV[p_idx, q_idx])
            if abs(tpq) <= 1.0e-15:
                continue
            w_a_21 += (-tpq * sign_2to1) * np.kron(c_e[p_idx], a_g[q_idx])
            w_b_21 += (-tpq * sign_2to1) * np.kron(c_g[p_idx], a_e[q_idx])
    w_21 = np.hstack([w_a_21, w_b_21])  # (dp*dm, 32)
    denom_21 = e_inter_pm[:, None] - e_ref_32[None, :]
    min_ct_gap = min(min_ct_gap, float(np.min(denom_21)))
    if np.min(denom_21) <= 1.0e-6:
        raise ProjectionRefusalError(
            f"Excited-pair 2nd-order superexchange denominator collapsed (min gap = {float(np.min(denom_21)):.4e} meV)."
        )
    w_21_div = w_21 / denom_21
    h_sw_32 = h_sw_32 - 0.5 * (w_21.conj().T @ w_21_div + w_21_div.conj().T @ w_21)
    leak_sum += float(np.sum(np.abs(w_21_div) ** 2)) / float(d_tot)

    # Channel B (1 -> 2): N-1 on site 1, N+1 on site 2
    sign_1to2 = -1.0 if ((m.n_elec - 1) & 1) else 1.0
    w_a_12 = np.zeros((dm * dp, d_sec), dtype=np.complex128)
    w_b_12 = np.zeros((dm * dp, d_sec), dtype=np.complex128)
    for p_idx in range(n_m):
        for q_idx in range(n_m):
            tpq = complex(t_so_meV[p_idx, q_idx])
            if abs(tpq) <= 1.0e-15:
                continue
            w_a_12 += (-np.conj(tpq) * sign_1to2) * np.kron(a_e[p_idx], c_g[q_idx])
            w_b_12 += (-np.conj(tpq) * sign_1to2) * np.kron(a_g[p_idx], c_e[q_idx])
    w_12 = np.hstack([w_a_12, w_b_12])  # (dm*dp, 32)
    denom_12 = e_inter_mp[:, None] - e_ref_32[None, :]
    min_ct_gap = min(min_ct_gap, float(np.min(denom_12)))
    if np.min(denom_12) <= 1.0e-6:
        raise ProjectionRefusalError(
            f"Excited-pair 2nd-order superexchange denominator collapsed (min gap = {float(np.min(denom_12)):.4e} meV)."
        )
    w_12_div = w_12 / denom_12
    h_sw_32 = h_sw_32 - 0.5 * (w_12.conj().T @ w_12_div + w_12_div.conj().T @ w_12)
    leak_sum += float(np.sum(np.abs(w_12_div) ** 2)) / float(d_tot)
    h_sw_32 = 0.5 * (h_sw_32 + h_sw_32.conj().T)

    meth = str(method).strip().lower()
    if meth in ("auto", ""):
        use_exact = d_cluster <= 1500
    elif meth in ("exact", "lowdin", "exact_lowdin"):
        if d_cluster > 1500:
            raise ProjectionRefusalError(
                f"exact_lowdin on excited-pair subspace requires d_cluster <= 1500 (got {d_cluster}); "
                "use shell='t2g3' for exact_lowdin verification or method='second_order_sw' for full d^3."
            )
        use_exact = True
    elif meth in ("sw", "sw2", "second_order", "second_order_sw", "perturbative"):
        use_exact = False
    else:
        raise ValueError(f"Unknown method {method!r} in downfold_excited_pair_exchange.")

    if use_exact:
        _, idx_lut, rows, cols, vals = _build_two_site_sparse_coo(m, m, t_so_meV)
        b_ion = np.asarray(m.basis_states, dtype=np.int32)
        prod_masks = (b_ion[:, None] | (b_ion[None, :] << n_m)).reshape(-1)
        prod_rows = idx_lut[prod_masks]
        v0_32 = np.zeros((d_cluster, d_tot), dtype=np.complex128)
        v0_32[prod_rows, :d_sec] = np.kron(v_e, v_g)
        v0_32[prod_rows, d_sec:] = np.kron(v_g, v_e)

        h_dense = np.zeros((d_cluster, d_cluster), dtype=np.complex128)
        np.add.at(h_dense, (rows, cols), vals)
        h_dense = 0.5 * (h_dense + h_dense.conj().T)
        mean_d = float(np.real(np.trace(h_dense))) / float(d_cluster)
        w_all, v_all = np.linalg.eigh(h_dense - mean_d * np.eye(d_cluster, dtype=np.complex128))
        w_all = np.asarray(w_all + mean_d, dtype=np.float64)

        ov_w = np.sum(np.abs(v0_32.conj().T @ v_all) ** 2, axis=0)
        sel_cols = np.sort(np.argsort(ov_w)[-d_tot:])
        psi_32 = v_all[:, sel_cols]
        s_ov = v0_32.conj().T @ psi_32
        u_s, sig_s, wt_s = np.linalg.svd(s_ov)
        sigma_min = float(np.min(sig_s))
        leak_w = max(0.0, float(1.0 - np.sum(sig_s * sig_s) / float(d_tot)))
        u_eff = u_s @ wt_s
        # Express H_eff relative to bare e_base_pair so diagonal shift matches h_sw_32 convention!
        w_shifted = w_all[sel_cols] - e_base_pair
        h_eff_32 = u_eff @ np.diag(w_shifted.astype(np.complex128)) @ u_eff.conj().T
        h_eff_32 = 0.5 * (h_eff_32 + h_eff_32.conj().T)
        other_idx = [i for i in range(d_cluster) if i not in set(int(x) for x in sel_cols)]
        gap_mev = (
            min(min(abs(float(w_all[i] - ev)) for ev in w_all[sel_cols]) for i in other_idx)
            if other_idx
            else float("inf")
        )
        used_method = "exact_lowdin"
    else:
        h_eff_32 = h_sw_32
        leak_w = max(0.0, leak_sum)
        sigma_min = math.sqrt(max(0.0, 1.0 - leak_w))
        gap_mev = min_ct_gap
        used_method = "second_order_sw"

    # Extract isotropic excited-ground spin exchange J_a and orbital anisotropy J_b using projected physical spins
    se_ops = [
        p_exc.operator_dictionary.effective_operators["S_phys_x"],
        p_exc.operator_dictionary.effective_operators["S_phys_y"],
        p_exc.operator_dictionary.effective_operators["S_phys_z"],
    ]
    sg_ops = [
        p_gnd.operator_dictionary.effective_operators["S_phys_x"],
        p_gnd.operator_dictionary.effective_operators["S_phys_y"],
        p_gnd.operator_dictionary.effective_operators["S_phys_z"],
    ]
    # Rotate site 2's spin basis back into site 1's frame across both (E_1 x G_2) and (G_1 x E_2) blocks
    if float(np.linalg.norm(r_rel_exc - np.eye(3))) > 1.0e-10:
        w2_g = _spin_rotation_from_so3(r_rel_exc, sg_ops)
        w2_e = _spin_rotation_from_so3(r_rel_exc, se_ops)
        u_32 = np.zeros((d_tot, d_tot), dtype=np.complex128)
        u_32[:d_sec, :d_sec] = np.kron(np.eye(d_e, dtype=np.complex128), w2_g)
        u_32[d_sec:, d_sec:] = np.kron(np.eye(d_g, dtype=np.complex128), w2_e)
        h_eff_32 = u_32 @ h_eff_32 @ u_32.conj().T
        h_eff_32 = 0.5 * (h_eff_32 + h_eff_32.conj().T)

    w_32 = np.linalg.eigvalsh(h_eff_32)
    e_rel_32 = np.asarray(w_32 - float(w_32[0]), dtype=np.float64)
    h_aa = h_eff_32[:d_sec, :d_sec]
    h_bb = h_eff_32[d_sec:, d_sec:]
    h_ab = h_eff_32[:d_sec, d_sec:]
    se_dot_sg = (
        np.kron(se_ops[0], sg_ops[0])
        + np.kron(se_ops[1], sg_ops[1])
        + np.kron(se_ops[2], sg_ops[2])
    )
    # Remove 1-body partial traces from H_AA before projecting onto s_e . s_g
    e_c_aa = float(np.real(np.trace(h_aa))) / float(d_sec)
    h_aa_sh = h_aa - e_c_aa * np.eye(d_sec, dtype=np.complex128)
    t_aa = h_aa_sh.reshape(d_e, d_g, d_e, d_g)
    h1_e = np.einsum("aibj,ij->ab", t_aa, np.eye(d_g)) / float(d_g)
    h1_g = np.einsum("iajb,ij->ab", t_aa, np.eye(d_e)) / float(d_e)
    h_aa_int = h_aa_sh - np.kron(h1_e, np.eye(d_g, dtype=np.complex128)) - np.kron(np.eye(d_e, dtype=np.complex128), h1_g)

    denom_eg = float(np.real(np.trace(se_dot_sg @ se_dot_sg)))
    j_a_mev = float(np.real(np.trace(h_aa_int @ se_dot_sg))) / denom_eg if denom_eg > 1.0e-12 else 0.0

    # If d_e == 4 (two Kramers sub-doublets Ebar and 2Abar), measure orbital difference J_b along tau_z
    j_b_mev = 0.0
    if d_e == 4:
        # Project onto lower 2 states vs upper 2 states of h0_e
        _, u_e_eig = np.linalg.eigh(h0_e)
        tau_z_e = u_e_eig @ np.diag([-0.5, -0.5, 0.5, 0.5]).astype(np.complex128) @ u_e_eig.conj().T
        op_jb = np.kron(tau_z_e, np.eye(d_g, dtype=np.complex128)) @ se_dot_sg
        op_jb = 0.5 * (op_jb + op_jb.conj().T)
        denom_jb = float(np.real(np.trace(op_jb @ op_jb)))
        if denom_jb > 1.0e-12:
            j_b_mev = float(np.real(np.trace(h_aa_int @ op_jb))) / denom_jb

    # Resonant exciton-swap amplitude P_swap |g_1, e_2>_B = |e_1, g_2>_A
    p_swap = np.zeros((d_sec, d_sec), dtype=np.complex128)
    for ie in range(d_e):
        for ig in range(d_g):
            p_swap[ie * d_g + ig, ig * d_e + ie] = 1.0
    v_res_scalar = float(np.real(np.trace(p_swap.conj().T @ h_ab))) / float(d_sec)
    v_res_rms = float(np.linalg.norm(h_ab, ord="fro")) / math.sqrt(float(d_sec))

    w_e_loc = np.linalg.eigvalsh(h0_e)
    delta_2e_mev = float(w_e_loc[-1] - w_e_loc[0])
    exc_origin_mev = float((off_e - off_g) + e_c_aa)

    spread = float(e_rel_32[-1] - e_rel_32[0])
    ratio = 0.0 if math.isinf(gap_mev) else (spread / max(gap_mev, 1.0e-15))
    warnings: List[str] = []
    passed = True
    if leak_w > float(max_leakage_weight) or sigma_min < float(min_overlap_sv):
        passed = False
        msg = (
            f"Excited pair {bond_label!r}: leakage weight {leak_w:.4f} (sigma_min={sigma_min:.4f}) "
            f"exceeds guardrail ({max_leakage_weight:.2f})."
        )
        warnings.append(msg)
        if strict:
            raise ProjectionRefusalError(msg)

    gap_k = float("inf") if math.isinf(gap_mev) else (gap_mev * MEV_TO_K)
    cert = ProjectionCertificate(
        stage_kind=StageKind.SUBSPACE_PROJECTION,
        source_dim=d_cluster,
        target_dim=d_tot,
        effective_spin=p_gnd.effective_spin,
        subspace_energy_spread_meV=spread,
        excitation_gap_meV=gap_mev,
        excitation_gap_K=gap_k,
        spread_to_gap_ratio=ratio,
        min_singular_value=sigma_min,
        leakage_weight=leak_w,
        valid_below_temperature_K=(float("inf") if math.isinf(gap_k) else 0.20 * gap_k),
        passed_guardrail=passed,
        warnings=tuple(warnings),
    )

    return ExcitedPairExchangeResult(
        bond_label=str(bond_label),
        method_used=used_method,
        cluster_hilbert_dim=d_cluster,
        sector_dim=d_sec,
        total_target_dim=d_tot,
        hopping_matrix_meV=t_mat_meV,
        effective_hamiltonian_meV=h_eff_32,
        block_EG_meV=h_aa,
        block_GE_meV=h_bb,
        resonant_transfer_block_meV=h_ab,
        eigenvalues_rel_meV=e_rel_32,
        excitation_origin_meV=exc_origin_mev,
        delta_2E_meV=delta_2e_mev,
        J_exc_isotropic_meV=j_a_mev,
        J_exc_orbital_diff_meV=j_b_mev,
        V_res_scalar_meV=v_res_scalar,
        V_res_rms_meV=v_res_rms,
        certificate=cert,
    )
