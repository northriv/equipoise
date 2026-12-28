# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Unified Driven-Dissipative Rate-Equation & Lindblad Optical-Cycle Engine (`equipoise.open_system`)
==================================================================================================

Implements the two shared non-equilibrium open-system layers of Equipoise in pure Python + NumPy
(zero `scipy` dependencies):

1. **Occupancy / Rate-Equation Layer (`RateEquationEngine`, F9)**:
   - Declarative graph of single levels and fast-thermalized internal manifolds (`levels`,
     `transfers`, `pump`, `observables`, `normalize_at_K`) for inter-level optical/phonon energy
     transfer (e.g. ruby `Cr^3+` isolated `^2E(Ebar, 2Abar)` <-> `N_1, N_2` pair / cluster
     Jamison-Imbusch rate equations and non-equilibrium defect populations).
   - Built-in rate-law library (`'constant'`, `'one_phonon'`, `'power_law'`, `'arrhenius'`,
     `'orbach'`, or user `Callable`) with automatic pairwise detailed balance:
       * `'strict_manifold'` (default): multiplies reverse rates by the internal manifold
         partition-function ratio `Z_from(T) / Z_to(T)` so `pump -> 0, A_rad -> 0` converges
         identically to the microstate Boltzmann distribution, while auditing and reporting
         parameter-translation differences against single-level literature conventions.
       * `'ji_single_level'` (compatibility mode): reproduces Jamison-Imbusch (`jimodel.py`
         `basic` and `2A` variants) to machine precision (`< 10^-14`).
   - Exact steady-state solver, pulsed-excitation eigenmode / Padé `expm` time-domain rise & decay
     time-constant extraction, parameter-distribution averaging (Gauss-Hermite quadrature and
     seeded Monte Carlo with Leave-One-Out Jackknife errors), adiabatic elimination of fast
     equilibrating level clusters, and automatic log-Jacobian SVD parameter identifiability audit
     (detecting inactive parameters and `f_0 * gamma` product degeneracies).

2. **Density-Matrix / GKSL Lindblad Layer (`OpticalCycleModel`, F14)**:
   - Direct-sum electronic manifold + nuclear spin tensor-product space
     `(\bigoplus_k \mathcal{H}_k) \otimes \mathcal{H}_{I_1} \otimes \dots \otimes \mathcal{H}_{I_n}`
     in Barthel TFD row-major vectorization (`\mathcal{L}_{coh} = -i (H \otimes I - I \otimes H^*)`).
   - Universal `SO(3)`-covariant eigenbasis Rotating-Wave Approximation (RWA) CW ODMR nullspace
     solver, piecewise-constant pulsed propagator cache, electronic fast-manifold Schur-complement
     adiabatic elimination, and secular projection onto `RateEquationEngine`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple
import warnings

import numpy as np

from .lab import SolverRefusalError
from .resonance import (
    MUB_MHZ_PER_T,
    CoupledHyperfineSpin,
    ParameterProvenance,
    ZeroFieldSplittingData,
    _build_zfs_matrix_MHz,
)
from .single_ion import spin_matrices
from .units import KB_MEV_PER_K, MEV_TO_MHZ, convert_energy

MHZ_TO_K: float = (1.0 / MEV_TO_MHZ) / KB_MEV_PER_K


# ============================================================================
# 1. Safe Pure-Python AST Arithmetic Expression Evaluator & Matrix Exponential
# ============================================================================


_SAFE_FUNCS: Dict[str, Callable[[Any], Any]] = {
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
}


def _eval_expr(
    expr: Any,
    params: Mapping[str, Any],
    *,
    channels_I: Mapping[str, Any] | None = None,
    populations_P: Mapping[str, Any] | None = None,
) -> Any:
    """
    Safely evaluates a scalar or vectorized arithmetic expression (float/int or string formula such
    as `'-D2'`, `'1+a2'`, `'I(N1)/I(R)'`, `'P(S)'`) against `params` without Python `eval()`.
    """
    if isinstance(expr, (int, float, np.floating, np.integer)):
        return float(expr)
    if not isinstance(expr, str):
        raise ValueError(f"Unsupported expression type {type(expr).__name__}: {expr!r}")
    s = expr.strip()
    try:
        return float(s)
    except ValueError:
        pass
    if s in params:
        return params[s]

    tree = ast.parse(s, mode="eval")

    def _walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in params:
                return params[node.id]
            raise KeyError(f"Unknown parameter symbol {node.id!r} in expression {s!r}.")
        if isinstance(node, ast.UnaryOp):
            val = _walk(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            raise ValueError(f"Unsupported unary operator in {s!r}.")
        if isinstance(node, ast.BinOp):
            left = _walk(node.left)
            right = _walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if isinstance(right, (int, float, np.floating, np.integer)) and float(right) == 0.0:
                    return float("nan")
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
            raise ValueError(f"Unsupported binary operator in {s!r}.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn_name = node.func.id
            if fn_name == "I" and channels_I is not None and len(node.args) == 1:
                arg0 = node.args[0]
                ch_key = arg0.id if isinstance(arg0, ast.Name) else (
                    str(arg0.value) if isinstance(arg0, ast.Constant) else None
                )
                if ch_key is None or ch_key not in channels_I:
                    raise KeyError(
                        f"Unknown emission channel {ch_key!r} in I(...); available: {sorted(channels_I.keys())}"
                    )
                return channels_I[ch_key]
            if fn_name in ("P", "n") and populations_P is not None and len(node.args) == 1:
                arg0 = node.args[0]
                nd_key = arg0.id if isinstance(arg0, ast.Name) else (
                    str(arg0.value) if isinstance(arg0, ast.Constant) else None
                )
                if nd_key is None or nd_key not in populations_P:
                    raise KeyError(
                        f"Unknown level node {nd_key!r} in {fn_name}(...); available: {sorted(populations_P.keys())}"
                    )
                return populations_P[nd_key]
            if fn_name in _SAFE_FUNCS and len(node.args) == 1:
                return _SAFE_FUNCS[fn_name](_walk(node.args[0]))
        raise ValueError(f"Unsupported syntax in expression {s!r}.")

    return _walk(tree)


def _referenced_symbols_in_expr(expr: Any) -> set[str]:
    """Extracts parameter identifier names referenced inside `expr` (excluding `I(...)`, `P(...)`, functions)."""
    if not isinstance(expr, str):
        return set()
    s = expr.strip()
    try:
        float(s)
        return set()
    except ValueError:
        pass
    out: set[str] = set()
    tree = ast.parse(s, mode="eval")

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("I", "P", "n"):
                return
            if node.func.id in _SAFE_FUNCS:
                for a in node.args:
                    _visit(a)
                return
        if isinstance(node, ast.Name):
            out.add(node.id)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return out


def matrix_expm(mat: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy Higham `[6/6]` scaling-and-squaring Padé matrix exponential `exp(A)`, exact to
    machine precision (`< 10^-15`) across non-normal / defective rate matrices and Lindblad Liouvillians.
    """
    a = np.asarray(mat)
    n = a.shape[0]
    eye = np.eye(n, dtype=a.dtype)
    norm1 = float(np.max(np.sum(np.abs(a), axis=0))) if n > 0 else 0.0
    if norm1 == 0.0:
        return eye
    # Scale by 2^s so ||A / 2^s||_1 <= 0.25 (guarantees [6/6] truncation error < (0.25)^13 / (12! * 13!) << 10^-16)
    s = max(0, int(math.ceil(math.log2(max(1.0, norm1 / 0.25)))))
    if s > 16 and 0 < n <= 64:
        try:
            evals, v_mat = np.linalg.eig(a)
            cond_v = float(np.linalg.cond(v_mat))
            if (
                math.isfinite(cond_v)
                and cond_v < 1.0e6
                and np.all(np.isfinite(evals))
                and float(np.max(np.real(evals))) <= 1.0e-9 * norm1
            ):
                v_inv = np.linalg.inv(v_mat)
                recon_err = float(np.max(np.sum(np.abs((v_mat * evals[None, :]) @ v_inv - a), axis=0)))
                if recon_err <= 1.0e-11 * norm1:
                    tol_op = 8.0 * float(n) * float(np.finfo(np.float64).eps)
                    abs_a = np.abs(a)
                    ev_adj = evals.copy()
                    for k_ev in range(n):
                        vk = v_mat[:, k_ev]
                        wk = v_inv[k_ev, :]
                        if (
                            np.all(np.abs(a @ vk) <= tol_op * (abs_a @ np.abs(vk)))
                            and np.all(np.abs(wk @ a) <= tol_op * (np.abs(wk) @ abs_a))
                        ):
                            ev_adj[k_ev] = 0.0
                    res_eig = (v_mat * np.exp(ev_adj)[None, :]) @ v_inv
                    if np.all(np.isfinite(res_eig)):
                        return np.real(res_eig).astype(a.dtype, copy=False) if not np.iscomplexobj(a) else res_eig
        except np.linalg.LinAlgError:
            pass
    a_s = a / float(1 << s)
    # Exact [6/6] Padé coefficients c_k = (12 - k)! 6! / (12! k! (6 - k)!)
    b = (
        1.0,
        0.5,
        5.0 / 44.0,
        1.0 / 66.0,
        1.0 / 792.0,
        1.0 / 15840.0,
        1.0 / 665280.0,
    )
    a2 = a_s @ a_s
    a4 = a2 @ a2
    a6 = a4 @ a2
    u = a_s @ (b[1] * eye + b[3] * a2 + b[5] * a4)
    v = b[0] * eye + b[2] * a2 + b[4] * a4 + b[6] * a6
    res = np.linalg.solve(v - u, v + u)
    for _ in range(s):
        res = res @ res
    return res


def _rref_nullspace_clean(vh_null: np.ndarray, tol: float = 1.0e-7) -> np.ndarray:
    """
    Row-reduces a `(k x p)` nullspace basis matrix `vh_null` into canonical sparse form so
    disjoint pairwise degeneracies (such as `(f12, g2)` and `(f13, g3)`) separate cleanly.
    """
    r = np.asarray(vh_null, dtype=np.float64).copy()
    k_rows, p_cols = r.shape
    piv_row = 0
    for col in range(p_cols):
        if piv_row >= k_rows:
            break
        best = piv_row + int(np.argmax(np.abs(r[piv_row:, col])))
        if abs(r[best, col]) <= tol:
            continue
        if best != piv_row:
            r[[piv_row, best]] = r[[best, piv_row]]
        r[piv_row] /= r[piv_row, col]
        for rr in range(k_rows):
            if rr != piv_row and abs(r[rr, col]) > tol:
                r[rr] -= r[rr, col] * r[piv_row]
        piv_row += 1
    # Normalize each row to unit L2 norm
    for rr in range(k_rows):
        nrm = float(np.linalg.norm(r[rr]))
        if nrm > tol:
            r[rr] /= nrm
    return r


# ============================================================================
# 2. Layer 1 (F9): Declarative Rate-Equation Population Engine
# ============================================================================


class RateEquationEngine:
    r"""
    Declarative inter-level energy-transfer rate-equation engine (Layer 1 of Equipoise's
    open-system suite, F9).

    Example declarative specification (Jamison-Imbusch 4-level ruby model with `2\bar{A}` channel):
    ```python
    spec = {
        "unit": "K",
        "levels": {
            "S":       {"manifold": {"Ebar": 0.0, "2Abar": 42.0}, "A_rad": 300.0, "emits": "R"},
            "pair2nn": {"E": "-D2", "A_rad": 770.0, "emits": "N1"},
            "pair4nn": {"E": "-D3", "A_rad": 900.0, "emits": "N2"},
            "cluster": {"E": "-D4", "A_rad": 2.0e4},
        },
        "pump": {"S": 1.0},
        "transfers": [
            {
                "from": "S", "to": "pair2nn", "law": "one_phonon", "f0": "f12",
                "channel_weight": {"Ebar": 1.0, "2Abar": "1+a2"},
                "reverse": {"detailed_balance": True, "density_ratio": "g2"},
            },
            ...
        ],
        "observables": {"N1/R": "I(N1)/I(R)", "N2/R": "I(N2)/I(R)", "N2/N1": "I(N2)/I(N1)"},
        "normalize_at_K": 20.0,
    }
    ```
    """

    def __init__(
        self,
        spec: Mapping[str, Any],
        *,
        detailed_balance_convention: str | None = None,
        sources: Mapping[str, ParameterProvenance | Mapping[str, Any]] | None = None,
    ) -> None:
        self.spec: Dict[str, Any] = dict(spec)
        self.energy_unit: str = str(self.spec.get("unit", self.spec.get("energy_unit", "K")))
        conv_raw = (
            detailed_balance_convention
            if detailed_balance_convention is not None
            else str(self.spec.get("detailed_balance_convention", "strict_manifold"))
        )
        conv_low = conv_raw.strip().lower()
        if conv_low in ("strict", "strict_manifold", "manifold_z", "boltzmann_exact"):
            self.detailed_balance_convention = "strict_manifold"
        elif conv_low in ("ji", "ji_single_level", "jimodel", "omit_manifold_z", "compat"):
            self.detailed_balance_convention = "ji_single_level"
        else:
            raise ValueError(
                f"Unknown detailed_balance_convention {conv_raw!r}; expected 'strict_manifold' or 'ji_single_level'."
            )

        _KNOWN_TOP_KEYS = {
            "unit",
            "energy_unit",
            "detailed_balance_convention",
            "levels",
            "pump",
            "transfers",
            "observables",
            "normalize_at_K",
            "parameters",
            "params",
            "sources",
            "nonlinear_terms",
            "ground_capacity",
            "name",
            "description",
            "notes",
        }
        unk_top = sorted(set(self.spec.keys()) - _KNOWN_TOP_KEYS)
        if unk_top:
            raise ValueError(
                f"Unknown top-level key(s) in RateEquationEngine spec: {unk_top}. "
                f"Allowed keys: {sorted(_KNOWN_TOP_KEYS)}."
            )

        raw_levels = self.spec.get("levels")
        if not isinstance(raw_levels, Mapping) or len(raw_levels) == 0:
            raise ValueError("RateEquationEngine spec['levels'] must be a non-empty mapping.")
        self.node_names: Tuple[str, ...] = tuple(str(k) for k in raw_levels.keys())
        self.node_to_idx: Dict[str, int] = {nm: i for i, nm in enumerate(self.node_names)}
        self.n_nodes: int = len(self.node_names)
        self.levels_cfg: Dict[str, Dict[str, Any]] = {
            str(k): dict(v) for k, v in raw_levels.items()
        }
        _KNOWN_LEVEL_KEYS = {
            "E",
            "degeneracy",
            "A_rad",
            "A_nonrad",
            "emits",
            "manifold",
            "ground_partition_function",
            "label",
            "notes",
        }
        _KNOWN_SUBLEVEL_KEYS = {"E", "degeneracy", "A_rad", "emits", "label", "notes"}
        for lv_nm, lv_cfg in self.levels_cfg.items():
            unk_lv = sorted(set(lv_cfg.keys()) - _KNOWN_LEVEL_KEYS)
            if unk_lv:
                raise ValueError(
                    f"Unknown key(s) in RateEquationEngine level {lv_nm!r}: {unk_lv}. "
                    f"Allowed keys: {sorted(_KNOWN_LEVEL_KEYS)}."
                )
            if "manifold" in lv_cfg and isinstance(lv_cfg["manifold"], Mapping):
                for s_nm, s_spec in lv_cfg["manifold"].items():
                    if isinstance(s_spec, Mapping):
                        unk_sub = sorted(set(s_spec.keys()) - _KNOWN_SUBLEVEL_KEYS)
                        if unk_sub:
                            raise ValueError(
                                f"Unknown key(s) in RateEquationEngine sublevel {lv_nm!r}.{s_nm!r}: {unk_sub}. "
                                f"Allowed keys: {sorted(_KNOWN_SUBLEVEL_KEYS)}."
                            )
        self.pump_cfg: Dict[str, Any] = dict(self.spec.get("pump", {}) or {})
        self.transfers_cfg: List[Dict[str, Any]] = [
            dict(t) for t in (self.spec.get("transfers", []) or [])
        ]
        self.observables_cfg: Dict[str, Any] = dict(self.spec.get("observables", {}) or {})
        self.normalize_at_K: float | None = (
            float(self.spec["normalize_at_K"])
            if self.spec.get("normalize_at_K") is not None
            else None
        )
        raw_params_cfg = self.spec.get("parameters")
        if raw_params_cfg is None:
            raw_params_cfg = self.spec.get("params")
        self.default_params: Dict[str, float] = {
            str(k): float(v) for k, v in (raw_params_cfg or {}).items()
        }

        self.sources: Dict[str, ParameterProvenance] = {}
        raw_sources = dict(self.spec.get("sources", {}) or {})
        if sources:
            raw_sources.update(sources)
        for k_s, v_s in raw_sources.items():
            if isinstance(v_s, ParameterProvenance):
                self.sources[str(k_s)] = v_s
            elif isinstance(v_s, Mapping):
                self.sources[str(k_s)] = ParameterProvenance(
                    source=str(v_s.get("source", "assumed")),
                    convention=str(v_s.get("convention", "rate_equation_parameter")),
                    reference=v_s.get("reference"),
                    unit=v_s.get("unit"),
                    notes=v_s.get("notes"),
                )

        # Validate node references in pump, transfers, and optional F13 nonlinear_terms
        for p_nd in self.pump_cfg.keys():
            if str(p_nd) not in self.node_to_idx:
                raise ValueError(f"Pump target level {p_nd!r} is not defined in spec['levels'].")
        for tr in self.transfers_cfg:
            u_nd, v_nd = str(tr.get("from", "")), str(tr.get("to", ""))
            if u_nd not in self.node_to_idx or v_nd not in self.node_to_idx:
                raise ValueError(
                    f"Transfer ({u_nd!r} -> {v_nd!r}) references undefined level(s); defined: {self.node_names}."
                )
            if u_nd == v_nd:
                raise ValueError(f"Self-transfer ({u_nd!r} -> {v_nd!r}) is invalid.")

        self.nonlinear_terms_cfg: List[Dict[str, Any]] = [
            dict(nt) for nt in (spec.get("nonlinear_terms", []) or [])
        ]
        self.saturable_ground_capacity: Any = spec.get("ground_capacity", None)
        _KNOWN_NONLINEAR_KEYS = {
            "species_a",
            "from_a",
            "species_b",
            "from_b",
            "rate",
            "k_auger",
            "loss_a",
            "loss_b",
            "survivor",
            "product",
            "label",
            "notes",
        }
        for nt in self.nonlinear_terms_cfg:
            if str(nt.get("kind", "auger")).strip().lower() != "auger":
                raise ValueError(f"RateEquationEngine nonlinear_terms supports kind='auger' only, got {nt['kind']!r}.")
            unk_nt = sorted(set(nt.keys()) - _KNOWN_NONLINEAR_KEYS - {"kind"})
            if unk_nt:
                raise ValueError(
                    f"Unknown key(s) in RateEquationEngine nonlinear_terms entry: {unk_nt}. "
                    f"Allowed keys: {sorted(_KNOWN_NONLINEAR_KEYS)}."
                )
            sa = str(nt.get("species_a", nt.get("from_a", "")))
            sb = str(nt.get("species_b", nt.get("from_b", sa)))
            if sa not in self.node_to_idx or sb not in self.node_to_idx:
                raise ValueError(
                    f"Nonlinear term {nt!r} references undefined species ({sa!r}, {sb!r}); defined: {self.node_names}."
                )
            surv = nt.get("survivor", nt.get("product", "__default__"))
            if surv not in (None, "__default__", "none") and str(surv) not in self.node_to_idx:
                raise ValueError(
                    f"Nonlinear term {nt!r} references undefined survivor/product node {surv!r}."
                )

    def referenced_parameter_names(self) -> set[str]:
        """Returns the set of symbolic parameter identifiers referenced anywhere in `self.spec`."""
        refs: set[str] = set()

        def _scan(obj: Any) -> None:
            if isinstance(obj, str):
                refs.update(_referenced_symbols_in_expr(obj))
            elif isinstance(obj, Mapping):
                for kk, vv in obj.items():
                    if kk not in ("from", "to", "law", "emits", "unit", "energy_unit", "detailed_balance_convention"):
                        _scan(vv)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _scan(item)

        _scan(self.levels_cfg)
        _scan(self.pump_cfg)
        _scan(self.transfers_cfg)
        _scan(self.observables_cfg)
        _scan(self.nonlinear_terms_cfg)
        if self.saturable_ground_capacity is not None:
            _scan(self.saturable_ground_capacity)
        return refs

    def _resolve_params(self, params: Mapping[str, float] | None) -> Dict[str, float]:
        merged = dict(self.default_params)
        if params is not None:
            for k, v in params.items():
                merged[str(k)] = float(v)
        return merged

    def _evaluate_node_properties(
        self,
        t_k: float,
        prm: Mapping[str, float],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Evaluates base energy `E_base_K`, internal partition function `Z_int(T)`, sublevel weights
        `sub_probs`, radiative decay `A_rad`, non-radiative loss `A_nonrad`, and emission channels
        for each node at scalar temperature `t_k` [in `Kelvin`].
        """
        if t_k <= 0.0:
            raise ValueError(f"Temperature must be strictly positive [K], got {t_k}.")
        e_scale_to_k = convert_energy(1.0, self.energy_unit, "K")
        out: Dict[str, Dict[str, Any]] = {}

        def _eval_gnd_z(gnd_z_spec: Any, lvl_nm: str) -> float:
            if gnd_z_spec is None:
                return 1.0
            if callable(gnd_z_spec):
                z_val = float(gnd_z_spec(float(t_k), prm))
            elif isinstance(gnd_z_spec, Mapping):
                _known_gz = {"energies_K", "levels_K", "degeneracies", "g0", "normalize_at_zero_T"}
                unk_gz = sorted(set(gnd_z_spec.keys()) - _known_gz)
                if unk_gz:
                    raise ValueError(
                        f"Unknown key(s) in ground_partition_function for level {lvl_nm!r}: {unk_gz}."
                    )
                raw_e = gnd_z_spec.get("energies_K", gnd_z_spec.get("levels_K"))
                if raw_e is None:
                    raise ValueError(
                        f"Mapping ground_partition_function for level {lvl_nm!r} requires 'energies_K' or 'levels_K'."
                    )
                e_g = np.asarray(raw_e, dtype=np.float64).reshape(-1)
                if e_g.size == 0:
                    raise ValueError(f"Empty energies_K in ground_partition_function for level {lvl_nm!r}.")
                raw_d = gnd_z_spec.get("degeneracies")
                d_g = np.ones(e_g.size, dtype=np.float64) if raw_d is None else np.asarray(raw_d, dtype=np.float64).reshape(-1)
                if d_g.size != e_g.size:
                    raise ValueError(
                        f"Mismatched degeneracies length in ground_partition_function for level {lvl_nm!r}."
                    )
                e_g0 = float(np.min(e_g))
                z_raw = float(np.sum(d_g * np.exp(-np.minimum(700.0, (e_g - e_g0) / float(t_k)))))
                if gnd_z_spec.get("g0") is not None:
                    g0_v = max(1.0e-30, float(gnd_z_spec["g0"]))
                elif bool(gnd_z_spec.get("normalize_at_zero_T", True)):
                    g0_v = max(1.0e-30, float(np.sum(d_g[(e_g - e_g0) <= 1.0e-9])))
                else:
                    g0_v = 1.0
                z_val = z_raw / g0_v
            else:
                z_val = float(_eval_expr(gnd_z_spec, prm))
            if not math.isfinite(z_val) or z_val <= 0.0:
                raise ValueError(
                    f"ground_partition_function on level {lvl_nm!r} must be finite and > 0, got {z_val!r}."
                )
            return max(1.0e-30, z_val)

        for nm in self.node_names:
            cfg = self.levels_cfg[nm]
            a_nonrad = float(_eval_expr(cfg.get("A_nonrad", 0.0), prm))
            if a_nonrad < -1.0e-15:
                raise ValueError(f"Negative non-radiative decay rate A_nonrad={a_nonrad} on level {nm!r}.")

            if "manifold" in cfg and cfg["manifold"] is not None:
                man_raw = dict(cfg["manifold"])
                if not man_raw:
                    raise ValueError(f"Level {nm!r} has an empty 'manifold'.")
                base_offset_k = (
                    float(_eval_expr(cfg["E"], prm)) * e_scale_to_k
                    if "E" in cfg and cfg["E"] is not None
                    else 0.0
                )
                sub_names: List[str] = []
                sub_e_k: List[float] = []
                sub_deg: List[float] = []
                sub_arad_override: List[float | None] = []
                sub_emits_override: List[str | None] = []
                for s_nm, s_spec in man_raw.items():
                    sub_names.append(str(s_nm))
                    if isinstance(s_spec, Mapping):
                        e_val_k = base_offset_k + float(_eval_expr(s_spec.get("E", 0.0), prm)) * e_scale_to_k
                        d_val = float(_eval_expr(s_spec.get("degeneracy", 1.0), prm))
                        ar_ov = (
                            float(_eval_expr(s_spec["A_rad"], prm))
                            if "A_rad" in s_spec and s_spec["A_rad"] is not None
                            else None
                        )
                        em_ov = str(s_spec["emits"]) if "emits" in s_spec and s_spec["emits"] is not None else None
                    else:
                        e_val_k = base_offset_k + float(_eval_expr(s_spec, prm)) * e_scale_to_k
                        d_val = 1.0
                        ar_ov = None
                        em_ov = None
                    if d_val <= 0.0:
                        raise ValueError(f"Sublevel {s_nm!r} in {nm!r} must have positive degeneracy, got {d_val}.")
                    sub_e_k.append(e_val_k)
                    sub_deg.append(d_val)
                    sub_arad_override.append(ar_ov)
                    sub_emits_override.append(em_ov)

                e_arr = np.asarray(sub_e_k, dtype=np.float64)
                d_arr = np.asarray(sub_deg, dtype=np.float64)
                e_base_k = float(np.min(e_arr))
                # Shift by base energy so Z_int(T -> 0) == ground sublevel degeneracy (1.0 when d_0 == 1)
                boltz = d_arr * np.exp(-np.minimum(700.0, (e_arr - e_base_k) / float(t_k)))
                z_int = float(np.sum(boltz))
                p_sub = boltz / z_int
                gnd_z_spec = cfg.get("ground_partition_function")
                if gnd_z_spec is not None:
                    z_int = z_int / _eval_gnd_z(gnd_z_spec, nm)
                sub_prob_map = {sn: float(pv) for sn, pv in zip(sub_names, p_sub)}
                sub_e_map = {sn: float(ev) for sn, ev in zip(sub_names, e_arr)}

                # Radiative decay (node-level scalar, per-sublevel dict, or per-sublevel override)
                arad_cfg = cfg.get("A_rad", 0.0)
                emits_cfg = cfg.get("emits")
                emits_channels: Dict[str, float] = {}
                a_rad_tot = 0.0
                for idx_s, sn in enumerate(sub_names):
                    if sub_arad_override[idx_s] is not None:
                        ar_s = float(sub_arad_override[idx_s])
                    elif isinstance(arad_cfg, Mapping):
                        ar_s = float(_eval_expr(arad_cfg.get(sn, 0.0), prm))
                    else:
                        ar_s = float(_eval_expr(arad_cfg, prm))
                    if ar_s < -1.0e-15:
                        raise ValueError(f"Negative radiative rate A_rad={ar_s} on {nm!r}.{sn!r}.")
                    contrib = float(p_sub[idx_s]) * max(0.0, ar_s)
                    a_rad_tot += contrib
                    em_lbl = sub_emits_override[idx_s]
                    if em_lbl is None:
                        if isinstance(emits_cfg, Mapping):
                            em_lbl = str(emits_cfg[sn]) if sn in emits_cfg else None
                        elif emits_cfg is not None:
                            em_lbl = str(emits_cfg)
                    if em_lbl:
                        emits_channels[em_lbl] = emits_channels.get(em_lbl, 0.0) + contrib
                        # If sublevels emit R1/R2 and node also declares group_emits, accumulate both
                if isinstance(emits_cfg, str) and emits_cfg not in emits_channels:
                    emits_channels[emits_cfg] = a_rad_tot

                out[nm] = {
                    "is_manifold": True,
                    "E_base_K": e_base_k,
                    "Z_int": z_int,
                    "degeneracy_ground": float(np.sum(d_arr[np.abs(e_arr - e_base_k) <= 1.0e-12])),
                    "sublevel_probs": sub_prob_map,
                    "sublevel_energies_K": sub_e_map,
                    "A_rad": a_rad_tot,
                    "A_nonrad": a_nonrad,
                    "A_loss": a_rad_tot + a_nonrad,
                    "emits_rate_by_channel": emits_channels,
                }
            else:
                e_base_k = float(_eval_expr(cfg.get("E", 0.0), prm)) * e_scale_to_k
                deg_val = float(_eval_expr(cfg.get("degeneracy", 1.0), prm))
                if deg_val <= 0.0:
                    raise ValueError(f"Level {nm!r} must have positive degeneracy, got {deg_val}.")
                z_int_single = deg_val
                gnd_z_spec = cfg.get("ground_partition_function")
                if gnd_z_spec is not None:
                    z_int_single = z_int_single / _eval_gnd_z(gnd_z_spec, nm)
                a_rad = float(_eval_expr(cfg.get("A_rad", 0.0), prm))
                if a_rad < -1.0e-15:
                    raise ValueError(f"Negative radiative rate A_rad={a_rad} on level {nm!r}.")
                a_rad = max(0.0, a_rad)
                emits_channels = {}
                if cfg.get("emits") is not None:
                    emits_channels[str(cfg["emits"])] = a_rad
                out[nm] = {
                    "is_manifold": False,
                    "E_base_K": e_base_k,
                    "Z_int": z_int_single,
                    "degeneracy_ground": deg_val,
                    "sublevel_probs": {nm: 1.0},
                    "sublevel_energies_K": {nm: e_base_k},
                    "A_rad": a_rad,
                    "A_nonrad": a_nonrad,
                    "A_loss": a_rad + a_nonrad,
                    "emits_rate_by_channel": emits_channels,
                }
        return out

    def _evaluate_base_law_rate(
        self,
        tr: Mapping[str, Any],
        t_k: float,
        delta_e_k: float,
        prm: Mapping[str, float],
    ) -> float:
        """Evaluates the bare forward rate law `f_law(T)` [in `s^-1`] at temperature `t_k` [in `K`]."""
        law = tr.get("law", "constant")
        if callable(law):
            val = float(law(t_k, prm))
        elif callable(tr.get("func")):
            val = float(tr["func"](t_k, prm))
        else:
            law_s = str(law).strip().lower()
            f0 = float(_eval_expr(tr.get("f0", tr.get("rate", tr.get("rate_per_s", 0.0))), prm))
            if f0 < -1.0e-15:
                raise ValueError(
                    f"Negative base rate f0={f0} on transfer ({tr.get('from')} -> {tr.get('to')})."
                )
            f0 = max(0.0, f0)
            if law_s in ("constant", "const"):
                val = f0
            elif law_s in ("one_phonon", "phonon_1"):
                if "delta" in tr and tr["delta"] is not None:
                    d_use = float(_eval_expr(tr["delta"], prm)) * convert_energy(1.0, self.energy_unit, "K")
                else:
                    d_use = float(delta_e_k)
                if abs(d_use) <= 1.0e-12:
                    raise ValueError(
                        f"one_phonon law on ({tr.get('from')} -> {tr.get('to')}) requires non-zero energy gap Delta."
                    )
                x = abs(d_use) / float(t_k)
                if d_use > 0.0:
                    # Downhill 1-phonon spontaneous + stimulated emission: f0 * (n(Delta) + 1) = f0 / (1 - exp(-Delta/T))
                    val = f0 if x > 700.0 else (f0 / (-math.expm1(-x)))
                else:
                    # Uphill 1-phonon absorption: f0 * n(|Delta|) = f0 / (exp(|Delta|/T) - 1)
                    val = 0.0 if x > 700.0 else (f0 / math.expm1(x))
            elif law_s == "power_law":
                p_exp = float(_eval_expr(tr.get("exponent", tr.get("p", 1.0)), prm))
                t_ref = float(_eval_expr(tr.get("T_ref", 1.0), prm))
                val = f0 * ((float(t_k) / t_ref) ** p_exp)
            elif law_s == "arrhenius":
                if "Ea" in tr or "activation_energy" in tr or "delta" in tr:
                    ea_raw = tr.get("Ea", tr.get("activation_energy", tr.get("delta")))
                    ea_k = float(_eval_expr(ea_raw, prm)) * convert_energy(1.0, self.energy_unit, "K")
                else:
                    ea_k = max(0.0, -float(delta_e_k))
                x = ea_k / float(t_k)
                val = 0.0 if x > 700.0 else (0.0 if x < -700.0 else f0 * math.exp(-x))
            elif law_s == "orbach":
                d_orb = (
                    float(_eval_expr(tr["delta"], prm)) * convert_energy(1.0, self.energy_unit, "K")
                    if "delta" in tr and tr["delta"] is not None
                    else abs(float(delta_e_k))
                )
                x = d_orb / float(t_k)
                val = 0.0 if x > 700.0 else (f0 / math.expm1(max(1.0e-12, x)))
            else:
                raise ValueError(
                    f"Unsupported transfer rate law {law!r}; expected 'constant', 'one_phonon', "
                    "'power_law', 'arrhenius', 'orbach', or a Python callable."
                )

        if val < -1.0e-15:
            raise ValueError(
                f"Transfer ({tr.get('from')} -> {tr.get('to')}) evaluated to negative rate {val}."
            )
        return max(0.0, val)

    def build_rate_matrix(
        self,
        temperature_K: float,
        params: Mapping[str, float] | None = None,
        *,
        convention_override: str | None = None,
    ) -> Dict[str, Any]:
        """
        Constructs the `N_nodes x N_nodes` rate generator `M(T)` (`dn / dt = M(T) n + pump`),
        auditing non-negativity, column-sum conservation, pairwise detailed balance, and stiffness.
        """
        t_k = float(temperature_K)
        prm = self._resolve_params(params)
        conv = convention_override or self.detailed_balance_convention
        node_props = self._evaluate_node_properties(t_k, prm)

        w_mat = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float64)  # w_mat[dst, src]
        explicit_edges: Dict[Tuple[int, int], float] = {}
        db_expected_ratios: Dict[Tuple[int, int], float] = {}
        warnings: List[str] = []

        _valid_tr_keys = {
            "from", "to", "law", "func", "f0", "rate", "rate_per_s", "delta",
            "exponent", "p", "T_ref", "Ea", "activation_energy",
            "channel_weight", "acceptor_thermal_factor", "reverse",
            "source", "reference", "notes",
        }
        _valid_rev_keys = {
            "detailed_balance", "density_ratio", "degeneracy_ratio",
            "law", "func", "f0", "rate", "rate_per_s", "delta",
            "exponent", "p", "T_ref", "Ea", "activation_energy",
        }

        for tr in self.transfers_cfg:
            unk_tr = sorted(set(tr.keys()) - _valid_tr_keys)
            if unk_tr:
                raise ValueError(f"Unknown key(s) in RateEquationEngine transfer {tr.get('from')}->{tr.get('to')}: {unk_tr}.")
            u_nm = str(tr["from"])
            v_nm = str(tr["to"])
            iu = self.node_to_idx[u_nm]
            iv = self.node_to_idx[v_nm]
            pu = node_props[u_nm]
            pv = node_props[v_nm]
            # Energy drop Delta = E_from - E_to (> 0 when moving downhill in energy)
            delta_k = float(pu["E_base_K"] - pv["E_base_K"])
            f_fwd = self._evaluate_base_law_rate(tr, t_k, delta_k, prm)

            # Optional donor sublevel channel weights (e.g. {"Ebar": 1, "2Abar": "1+a2"})
            ch_w_cfg = tr.get("channel_weight")
            if ch_w_cfg is not None:
                if not isinstance(ch_w_cfg, Mapping):
                    raise ValueError(f"'channel_weight' on ({u_nm} -> {v_nm}) must be a mapping.")
                sub_p = pu["sublevel_probs"]
                unk_cw = sorted(set(str(k) for k in ch_w_cfg.keys()) - set(sub_p.keys()))
                if unk_cw:
                    raise ValueError(
                        f"Unknown sublevel key(s) in channel_weight on ({u_nm} -> {v_nm}): {unk_cw}; "
                        f"valid sublevels: {sorted(sub_p.keys())}."
                    )
                w_eff = 0.0
                for s_nm, p_s in sub_p.items():
                    c_s = float(_eval_expr(ch_w_cfg.get(s_nm, 1.0), prm))
                    if c_s < -1.0e-15:
                        raise ValueError(
                            f"Negative channel_weight {c_s} for sublevel {s_nm!r} on ({u_nm} -> {v_nm})."
                        )
                    w_eff += p_s * c_s
                f_fwd *= w_eff

            # Optional acceptor thermal factor hook (for F7 pair sublevel occupancy coupling)
            acc_fn = tr.get("acceptor_thermal_factor")
            if acc_fn is not None:
                acc_mult = float(acc_fn(t_k, prm)) if callable(acc_fn) else float(_eval_expr(acc_fn, prm))
                if acc_mult < -1.0e-15:
                    raise ValueError(f"Negative acceptor_thermal_factor {acc_mult} on ({u_nm} -> {v_nm}).")
                f_fwd *= acc_mult

            w_mat[iv, iu] += f_fwd
            explicit_edges[(iu, iv)] = explicit_edges.get((iu, iv), 0.0) + f_fwd

            rev_cfg = tr.get("reverse")
            if rev_cfg:
                if isinstance(rev_cfg, bool):
                    rev_dict: Dict[str, Any] = {"detailed_balance": True}
                else:
                    rev_dict = dict(rev_cfg)
                unk_rev = sorted(set(rev_dict.keys()) - _valid_rev_keys)
                if unk_rev:
                    raise ValueError(f"Unknown key(s) in transfer reverse spec ({v_nm} -> {u_nm}): {unk_rev}.")
                gamma_ratio = float(
                    _eval_expr(rev_dict.get("density_ratio", rev_dict.get("degeneracy_ratio", 1.0)), prm)
                )
                if gamma_ratio < 0.0:
                    raise ValueError(f"Negative density_ratio {gamma_ratio} on ({v_nm} -> {u_nm}).")

                # Boltzmann factor exp(-(E_from - E_to) / T) = exp(-delta_k / T)
                x_db = delta_k / t_k
                boltz_db = 0.0 if x_db > 700.0 else (math.exp(-x_db) if x_db > -700.0 else float("inf"))
                if conv == "strict_manifold":
                    z_ratio = float(pu["Z_int"]) / float(pv["Z_int"])
                else:
                    # Jamison-Imbusch single-level compatibility mode: omits internal manifold Z_S / Z_P
                    z_ratio = 1.0
                expected_rev_over_fwd = gamma_ratio * z_ratio * boltz_db
                db_expected_ratios[(iu, iv)] = expected_rev_over_fwd

                has_manual_rev = any(k in rev_dict for k in ("rate", "f0", "rate_per_s", "law", "func"))
                use_db = bool(rev_dict.get("detailed_balance", not has_manual_rev))
                if use_db:
                    f_rev = f_fwd * expected_rev_over_fwd
                    w_mat[iu, iv] += f_rev
                elif has_manual_rev:
                    f_rev_manual = self._evaluate_base_law_rate(rev_dict, t_k, -delta_k, prm)
                    w_mat[iu, iv] += f_rev_manual
                    explicit_edges[(iv, iu)] = explicit_edges.get((iv, iu), 0.0) + f_rev_manual

        # Audit manual forward + reverse pairs against detailed balance if both were given explicitly
        detailed_balance_audit: List[Dict[str, Any]] = []
        for (iu, iv), w_uv in sorted(explicit_edges.items()):
            if iu < iv and (iv, iu) in explicit_edges:
                w_vu = explicit_edges[(iv, iu)]
                pu = node_props[self.node_names[iu]]
                pv = node_props[self.node_names[iv]]
                delta_k = float(pu["E_base_K"] - pv["E_base_K"])
                z_ratio = (float(pu["Z_int"]) / float(pv["Z_int"])) if conv == "strict_manifold" else 1.0
                expected_ratio = db_expected_ratios.get(
                    (iu, iv),
                    z_ratio * math.exp(-max(-700.0, min(700.0, delta_k / t_k))),
                )
                actual_ratio = (w_vu / w_uv) if w_uv > 1.0e-30 else 0.0
                rel_mismatch = abs(actual_ratio - expected_ratio) / max(1.0e-30, abs(expected_ratio))
                passed_db = rel_mismatch <= 1.0e-4
                detailed_balance_audit.append(
                    {
                        "pair": (self.node_names[iu], self.node_names[iv]),
                        "actual_reverse_to_forward": actual_ratio,
                        "expected_boltzmann_ratio": expected_ratio,
                        "relative_mismatch": rel_mismatch,
                        "satisfies_detailed_balance": passed_db,
                    }
                )
                if not passed_db:
                    warnings.append(
                        f"detailed_balance_violation on ({self.node_names[iu]} <-> {self.node_names[iv]}) "
                        f"at T={t_k:g} K: W_rev/W_fwd = {actual_ratio:.6g} != Boltzmann {expected_ratio:.6g}."
                    )

        a_loss = np.array([node_props[nm]["A_loss"] for nm in self.node_names], dtype=np.float64)
        outflow = np.sum(w_mat, axis=0) + a_loss
        m_mat = w_mat - np.diag(outflow)

        # Column-sum guardrail: sum_dst M[dst, src] + A_loss[src] == 0
        col_residual = float(np.max(np.abs(np.sum(m_mat, axis=0) + a_loss)))
        if col_residual > 1.0e-9 * max(1.0, float(np.max(outflow))):
            raise RuntimeError(f"Rate-matrix column-sum conservation check failed: residual = {col_residual:.3e}")

        # Stiffness check
        pos_diag = outflow[outflow > 0.0]
        if pos_diag.size >= 2:
            stiff = float(np.max(pos_diag) / np.min(pos_diag))
            if stiff > 1.0e8:
                warnings.append(
                    f"extreme_timescale_separation at T={t_k:g} K: max/min diagonal rate ratio = {stiff:.2e} > 10^8."
                )
        else:
            stiff = 1.0

        pump_vec = np.zeros(self.n_nodes, dtype=np.float64)
        for p_nm, p_expr in self.pump_cfg.items():
            pv_val = float(_eval_expr(p_expr, prm))
            if pv_val < -1.0e-15:
                raise ValueError(f"Negative optical pump rate {pv_val} on level {p_nm!r}.")
            pump_vec[self.node_to_idx[str(p_nm)]] = max(0.0, pv_val)

        return {
            "temperature_K": t_k,
            "generator_M": m_mat,
            "transfer_W": w_mat,
            "loss_rates": a_loss,
            "pump_vector": pump_vec,
            "node_properties": node_props,
            "column_sum_residual": col_residual,
            "stiffness_ratio": stiff,
            "detailed_balance_audit": detailed_balance_audit,
            "warnings": warnings,
        }

    def _solve_single_temperature_steady_state(
        self,
        t_k: float,
        prm: Mapping[str, float],
        *,
        convention_override: str | None = None,
    ) -> Dict[str, Any]:
        rm = self.build_rate_matrix(t_k, prm, convention_override=convention_override)
        m_mat = rm["generator_M"]
        pump_vec = rm["pump_vector"]
        a_loss = rm["loss_rates"]
        pump_sum = float(np.sum(pump_vec))

        if pump_sum > 0.0:
            try:
                pops = np.linalg.solve(m_mat, -pump_vec)
            except np.linalg.LinAlgError as exc:
                raise SolverRefusalError(
                    f"Singular steady-state rate matrix under non-zero pump at T={t_k:g} K (disconnected lossless trap).",
                    {"solver": "RateEquationEngine.solve_steady_state", "eligible": False},
                ) from exc
            pops = np.maximum(0.0, pops)
            flux_out = float(np.dot(a_loss, pops))
            flux_err = abs(flux_out - pump_sum) / max(1.0e-30, pump_sum)
        else:
            if float(np.max(a_loss)) > 0.0:
                # Open system with radiative/nonradiative loss and zero optical pump:
                # the unique steady state is identically zero (no excitations).
                pops = np.zeros(self.n_nodes, dtype=np.float64)
                flux_err = 0.0
                rm["warnings"].append(
                    f"zero_pump_open_system at T={t_k:g} K: pump is zero while loss rates > 0; steady-state populations are identically zero."
                )
            else:
                # Closed system (zero loss): equilibrium nullspace M n = 0 with sum_i n_i = 1
                m_scale = float(np.max(np.abs(m_mat))) if m_mat.size > 0 else 0.0
                if self.n_nodes > 1 and (not math.isfinite(m_scale) or m_scale <= 0.0):
                    raise SolverRefusalError(
                        f"Identically zero or non-finite unpumped rate matrix at T={t_k:g} K "
                        "(disconnected levels with no unique steady state).",
                        {"solver": "RateEquationEngine.solve_steady_state", "eligible": False},
                    )
                m_scaled = (m_mat / m_scale) if m_scale > 0.0 else m_mat
                if self.n_nodes >= 2:
                    sv_m = np.linalg.svd(m_scaled, compute_uv=False)
                    if float(sv_m[-2]) <= 1.0e-10 * max(1.0, float(sv_m[0])):
                        msg_nu = (
                            f"non_unique_steady_state at T={t_k:g} K: closed rate matrix has nullspace "
                            "dimension >= 2 (disconnected blocks); steady-state populations depend on initial conditions."
                        )
                        rm["warnings"].append(msg_nu)
                        warnings.warn(msg_nu, UserWarning, stacklevel=2)
                aug_a = np.vstack([m_scaled, np.ones((1, self.n_nodes), dtype=np.float64)])
                aug_b = np.zeros(self.n_nodes + 1, dtype=np.float64)
                aug_b[-1] = 1.0
                pops, _, _, _ = np.linalg.lstsq(aug_a, aug_b, rcond=None)
                pops = np.maximum(0.0, pops)
                s_p = float(np.sum(pops))
                if s_p > 0.0:
                    pops /= s_p
                flux_err = float(np.linalg.norm(m_scaled @ pops))

        # Compute emission channel intensities I(ch)
        node_props = rm["node_properties"]
        intensities: Dict[str, float] = {}
        for idx_n, nm in enumerate(self.node_names):
            for ch_lbl, rate_ch in node_props[nm]["emits_rate_by_channel"].items():
                intensities[ch_lbl] = intensities.get(ch_lbl, 0.0) + rate_ch * float(pops[idx_n])

        pop_map = {nm: float(pops[i]) for i, nm in enumerate(self.node_names)}
        obs_vals: Dict[str, float] = {}
        for obs_name, obs_expr in self.observables_cfg.items():
            if callable(obs_expr):
                obs_vals[obs_name] = float(obs_expr(pop_map, intensities, prm))
            else:
                obs_vals[obs_name] = float(
                    _eval_expr(obs_expr, prm, channels_I=intensities, populations_P=pop_map)
                )

        return {
            "populations": pops,
            "intensities": intensities,
            "observables": obs_vals,
            "flux_conservation_error": flux_err,
            "warnings": rm["warnings"],
            "detailed_balance_audit": rm["detailed_balance_audit"],
        }

    def _evaluate_raw_and_normalized(
        self,
        t_arr: np.ndarray,
        prm: Mapping[str, float],
        *,
        convention_override: str | None = None,
    ) -> Dict[str, Any]:
        n_t = t_arr.size
        pops_all = np.zeros((n_t, self.n_nodes), dtype=np.float64)
        all_channels: set[str] = set()
        per_t: List[Dict[str, Any]] = []
        warnings_all: List[str] = []
        max_flux_err = 0.0

        for idx_t, tv in enumerate(t_arr):
            st = self._solve_single_temperature_steady_state(
                float(tv), prm, convention_override=convention_override
            )
            pops_all[idx_t] = st["populations"]
            all_channels.update(st["intensities"].keys())
            per_t.append(st)
            max_flux_err = max(max_flux_err, float(st["flux_conservation_error"]))
            for w in st["warnings"]:
                if w not in warnings_all:
                    warnings_all.append(w)

        intens_arrays: Dict[str, np.ndarray] = {
            ch: np.array([st["intensities"].get(ch, 0.0) for st in per_t], dtype=np.float64)
            for ch in sorted(all_channels)
        }
        raw_obs: Dict[str, np.ndarray] = {
            ob: np.array([st["observables"][ob] for st in per_t], dtype=np.float64)
            for ob in self.observables_cfg.keys()
        }

        norm_obs: Dict[str, np.ndarray] | None = None
        ref_obs_at_norm_T: Dict[str, float] | None = None
        if self.normalize_at_K is not None and self.observables_cfg:
            st_norm = self._solve_single_temperature_steady_state(
                float(self.normalize_at_K), prm, convention_override=convention_override
            )
            ref_obs_at_norm_T = dict(st_norm["observables"])
            norm_obs = {}
            for ob, arr in raw_obs.items():
                denom = float(ref_obs_at_norm_T[ob])
                norm_obs[ob] = arr / denom if abs(denom) > 1.0e-30 else np.full_like(arr, np.nan)

        return {
            "populations": pops_all,
            "intensities": intens_arrays,
            "observables": raw_obs,
            "raw_observables": raw_obs,
            "normalized_observables": norm_obs,
            "effective_observables": norm_obs if norm_obs is not None else raw_obs,
            "reference_at_normalize_K": ref_obs_at_norm_T,
            "max_flux_conservation_error": max_flux_err,
            "warnings": warnings_all,
        }

    def audit_parameter_sensitivity(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        params: Mapping[str, float] | None = None,
        *,
        use_normalized: bool | None = None,
        rel_step: float = 1.0e-6,
        null_tol: float = 1.0e-8,
    ) -> Dict[str, Any]:
        """
        Evaluates the dimensionless log-parameter Jacobian `J_{k, alpha} = theta_alpha * d y_k / d theta_alpha`
        across `temperatures_K`, automatically identifying:
          1. `inactive_parameters`: parameters with zero sensitivity (`||J_{:, alpha}|| == 0`, e.g.
             cluster parameters `f14, D4, g4` on steady-state intensity ratios `N1/R, N2/R, N2/N1`),
          2. `product_degeneracies` & `quotient_degeneracies`: parameter pairs `(a, b)` that only enter
             through `a * b` (nullvector `[+1, -1]` in log-space, e.g. `f12 * g2` and `f13 * g3`
             in `20 K`-normalized ratios) or `a / b` (nullvector `[+1, +1]` in log-space),
          3. Full SVD singular values and unidentifiable log-space nullvectors (shared with F6).
        """
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        prm = self._resolve_params(params)
        p_names = sorted(prm.keys())
        use_norm = (self.normalize_at_K is not None) if use_normalized is None else bool(use_normalized)

        def _vec_y(p_cur: Mapping[str, float]) -> np.ndarray:
            ev = self._evaluate_raw_and_normalized(t_arr, p_cur)
            src_dict = (
                ev["normalized_observables"]
                if (use_norm and ev["normalized_observables"] is not None)
                else ev["observables"]
            )
            if not src_dict:
                return ev["populations"].reshape(-1)
            return np.concatenate([src_dict[k] for k in sorted(src_dict.keys())])

        y0 = _vec_y(prm)
        n_y = y0.size
        n_p = len(p_names)
        j_log = np.zeros((n_y, n_p), dtype=np.float64)

        for j_idx, pn in enumerate(p_names):
            v0 = float(prm[pn])
            scale_p = abs(v0) if abs(v0) > 1.0e-12 else 1.0
            dp = float(rel_step) * scale_p
            p_plus = dict(prm)
            p_minus = dict(prm)
            p_plus[pn] = v0 + dp
            # Keep strictly positive parameters positive if v0 > 0; fall back to forward step at v0 == 0 boundary
            if v0 > 0.0 and v0 - dp <= 0.0:
                dp = 0.25 * v0
                p_plus[pn] = v0 + dp
            p_minus[pn] = v0 - dp
            yp = _vec_y(p_plus)
            try:
                ym = _vec_y(p_minus)
                dy_dp = (yp - ym) / (2.0 * dp)
            except ValueError:
                dy_dp = (yp - y0) / dp
            j_log[:, j_idx] = (v0 if abs(v0) > 1.0e-12 else 1.0) * dy_dp

        col_norms = np.linalg.norm(j_log, axis=0)
        max_col = float(np.max(col_norms)) if col_norms.size > 0 else 0.0
        inactive_thresh = float(null_tol) * max(1.0, max_col)
        inactive_params = [p_names[i] for i in range(n_p) if col_norms[i] <= inactive_thresh]
        active_indices = [i for i in range(n_p) if col_norms[i] > inactive_thresh]
        active_params = [p_names[i] for i in active_indices]

        product_degeneracies: List[Tuple[str, str]] = []
        quotient_degeneracies: List[Tuple[str, str]] = []
        null_combinations: List[Dict[str, float]] = []
        singular_values: List[float] = []

        if active_indices:
            j_act = j_log[:, active_indices]
            _, s_vals, vh = np.linalg.svd(j_act, full_matrices=True)
            singular_values = [float(x) for x in s_vals]
            s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
            rank_act = int(np.sum(s_vals > float(null_tol) * max(1.0, s_max)))
            if rank_act < len(active_indices):
                vh_null = _rref_nullspace_clean(vh[rank_act:, :])
                for row_v in vh_null:
                    nz = [(active_params[k], float(row_v[k])) for k in range(len(active_params)) if abs(row_v[k]) > 1.0e-4]
                    null_combinations.append({k: round(v, 6) for k, v in nz})
                    if len(nz) == 2:
                        (n1, c1), (n2, c2) = nz[0], nz[1]
                        if abs(abs(c1) - abs(c2)) <= 1.0e-3 * max(abs(c1), abs(c2)):
                            pair_sorted = (min(n1, n2), max(n1, n2))
                            if c1 * c2 < 0.0:
                                # d(ln theta_1) - d(ln theta_2) == 0 => invariant along theta_1 * theta_2 == const!
                                if pair_sorted not in product_degeneracies:
                                    product_degeneracies.append(pair_sorted)
                            else:
                                if pair_sorted not in quotient_degeneracies:
                                    quotient_degeneracies.append(pair_sorted)

        return {
            "Target_observable_mode": "normalized" if use_norm else "raw",
            "parameter_names": p_names,
            "column_log_norms": {p_names[i]: float(col_norms[i]) for i in range(n_p)},
            "active_parameters": active_params,
            "inactive_parameters": inactive_params,
            "active_singular_values": singular_values,
            "product_degeneracies": product_degeneracies,
            "quotient_degeneracies": quotient_degeneracies,
            "unidentifiable_log_nullvectors": null_combinations,
        }

    def solve_steady_state(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        params: Mapping[str, float] | None = None,
        *,
        audit_sensitivity: bool = True,
        audit_conventions: bool = True,
    ) -> Dict[str, Any]:
        """
        Solves the steady-state populations, emission intensities, and raw/normalized observables
        across `temperatures_K`, automatically auditing `Z_S` detailed-balance convention differences
        and log-Jacobian parameter identifiability / inactive parameters.

        Observable dictionary keys returned:
          - `"observables"` (alias `"raw_observables"`): unnormalized raw observables at `temperatures_K`.
          - `"normalized_observables"`: observables divided by their value at `self.normalize_at_K`
            (`None` when `self.normalize_at_K is None`).
          - `"effective_observables"`: `"normalized_observables"` when `self.normalize_at_K is not None`,
            otherwise `"observables"` — matching the target fitted by `run_declarative_fit` and
            audited by `audit_parameter_sensitivity`.
        """
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        prm = self._resolve_params(params)
        main_ev = self._evaluate_raw_and_normalized(t_arr, prm)
        if self.nonlinear_terms_cfg:
            msg_nl = (
                "RateEquationEngine.solve_steady_state solves the linear rate equations and ignores "
                "spec['nonlinear_terms']; call solve_nonlinear_steady_state() to include nonlinear loss/upconversion."
            )
            main_ev["warnings"].append(msg_nl)
            warnings.warn(msg_nl, UserWarning, stacklevel=2)

        # Convention difference audit between 'strict_manifold' (with Z_S) and 'ji_single_level' (without Z_S)
        convention_audit: Dict[str, Any] | None = None
        has_manifold_db = any(
            ("manifold" in self.levels_cfg[str(tr["from"])] or "manifold" in self.levels_cfg[str(tr["to"])])
            and bool(tr.get("reverse"))
            for tr in self.transfers_cfg
        )
        if audit_conventions and has_manifold_db:
            alt_conv = (
                "ji_single_level"
                if self.detailed_balance_convention == "strict_manifold"
                else "strict_manifold"
            )
            alt_ev = self._evaluate_raw_and_normalized(t_arr, prm, convention_override=alt_conv)
            max_rel_diffs: Dict[str, float] = {}
            src_m = (
                main_ev["normalized_observables"]
                if main_ev["normalized_observables"] is not None
                else main_ev["observables"]
            )
            src_a = (
                alt_ev["normalized_observables"]
                if alt_ev["normalized_observables"] is not None
                else alt_ev["observables"]
            )
            for ob_k in src_m.keys():
                denom = np.maximum(1.0e-30, np.abs(src_a[ob_k]))
                max_rel_diffs[ob_k] = float(np.max(np.abs(src_m[ob_k] - src_a[ob_k]) / denom))

            # Summarize high-T analytical parameter translation for each manifold node
            translations: List[str] = []
            for nm in self.node_names:
                cfg = self.levels_cfg[nm]
                if "manifold" in cfg and cfg["manifold"]:
                    props_hi = self._evaluate_node_properties(1.0e5, prm)[nm]
                    z_inf = float(props_hi["Z_int"])
                    e_vals = list(props_hi["sublevel_energies_K"].values())
                    mean_split_k = float(np.mean(e_vals) - np.min(e_vals))
                    translations.append(
                        f"Node {nm!r}: internal Z_inf = {z_inf:.4g}, high-T mean splitting = {mean_split_k:.2f} K "
                        f"-> including Z_{nm}(T) in reverse detailed balance corresponds at high T to "
                        f"Delta_strict ~ Delta_JI - {mean_split_k:.1f} K and (f0 * gamma)_strict ~ (f0 * gamma)_JI / {z_inf:.4g}."
                    )

            convention_audit = {
                "active_convention": self.detailed_balance_convention,
                "compared_against": alt_conv,
                "max_relative_observable_difference_at_fixed_params": max_rel_diffs,
                "parameter_reinterpretation_notes": translations,
            }

        sens_audit = (
            self.audit_parameter_sensitivity(t_arr, prm)
            if (audit_sensitivity and len(prm) > 0)
            else None
        )

        return {
            "temperatures_K": t_arr,
            "node_names": self.node_names,
            "detailed_balance_convention": self.detailed_balance_convention,
            "populations": main_ev["populations"],
            "populations_by_level": {
                nm: main_ev["populations"][:, i] for i, nm in enumerate(self.node_names)
            },
            "intensities": main_ev["intensities"],
            "observables": main_ev["observables"],
            "raw_observables": main_ev["raw_observables"],
            "normalized_observables": main_ev["normalized_observables"],
            "effective_observables": main_ev["effective_observables"],
            "normalize_at_K": self.normalize_at_K,
            "reference_at_normalize_K": main_ev["reference_at_normalize_K"],
            "max_flux_conservation_error": main_ev["max_flux_conservation_error"],
            "convention_audit": convention_audit,
            "sensitivity_audit": sens_audit,
            "sources": {k: v.to_dict() for k, v in self.sources.items()},
            "warnings": main_ev["warnings"],
        }

    def solve_pulse_response(
        self,
        temperature_K: float,
        times_s: Sequence[float] | np.ndarray,
        params: Mapping[str, float] | None = None,
        *,
        initial_populations: Mapping[str, float] | Sequence[float] | None = None,
    ) -> Dict[str, Any]:
        """
        Computes the transient population `n(t) = exp(M(T) t) n(0)` and emission-line rise & decay
        curves `I_ch(t)` following a short optical excitation pulse at `t = 0`, extracting the
        exact eigenmode decay rates and `N`-line rise / decay time constants (`rise_tau_s`, `decay_tau_s`).
        """
        t_k = float(temperature_K)
        t_grid = np.asarray(times_s, dtype=np.float64).reshape(-1)
        if np.any(t_grid < 0.0):
            raise ValueError("All times_s in solve_pulse_response must be non-negative.")
        prm = self._resolve_params(params)
        rm = self.build_rate_matrix(t_k, prm)
        m_mat = rm["generator_M"]
        node_props = rm["node_properties"]

        if initial_populations is None:
            p_vec = rm["pump_vector"].copy()
            p_sum = float(np.sum(p_vec))
            if p_sum <= 0.0:
                p_vec = np.zeros(self.n_nodes, dtype=np.float64)
                p_vec[0] = 1.0
            else:
                p_vec /= p_sum
            n0 = p_vec
        elif isinstance(initial_populations, Mapping):
            unk_init = sorted(set(str(k) for k in initial_populations.keys()) - set(self.node_names))
            if unk_init:
                raise ValueError(
                    f"Unknown level name(s) in initial_populations: {unk_init}; "
                    f"valid levels: {list(self.node_names)}."
                )
            n0 = np.array(
                [float(initial_populations.get(nm, 0.0)) for nm in self.node_names],
                dtype=np.float64,
            )
        else:
            n0 = np.asarray(initial_populations, dtype=np.float64).reshape(self.n_nodes)

        # Eigenmode decomposition of M(T) for analytical rate & rise/decay extraction
        eigvals, vr = np.linalg.eig(m_mat)
        decay_rates = np.maximum(0.0, -np.real(eigvals))
        order = np.argsort(decay_rates)
        eigvals = eigvals[order]
        vr = vr[:, order]
        decay_rates = decay_rates[order]

        # Compute exact trajectory n(t) via spectral decomposition when well-conditioned, fallback to matrix_expm
        cond_vr = float(np.linalg.cond(vr))
        n_traj = np.zeros((t_grid.size, self.n_nodes), dtype=np.float64)
        mode_coeffs_nodes: np.ndarray | None = None
        if cond_vr < 1.0e8:
            c_modes = np.linalg.solve(vr, n0.astype(np.complex128))
            mode_coeffs_nodes = vr * c_modes[None, :]  # shape (n_nodes, n_modes): sum_m mode_coeffs_nodes[:, m] * exp(eig_m t)
            exp_factors = np.exp(t_grid[:, None] * eigvals[None, :])
            n_traj = np.maximum(0.0, np.real(exp_factors @ mode_coeffs_nodes.T))
        else:
            for idx_t, tv in enumerate(t_grid):
                n_traj[idx_t] = np.maximum(0.0, np.real(matrix_expm(m_mat * float(tv)) @ n0))

        # Assemble emission channels and extract rise / decay time constants
        all_channels: set[str] = set()
        for nm in self.node_names:
            all_channels.update(node_props[nm]["emits_rate_by_channel"].keys())

        intens_traj: Dict[str, np.ndarray] = {}
        channel_kinetics: Dict[str, Dict[str, Any]] = {}
        for ch in sorted(all_channels):
            w_ch = np.array(
                [node_props[nm]["emits_rate_by_channel"].get(ch, 0.0) for nm in self.node_names],
                dtype=np.float64,
            )
            curve = n_traj @ w_ch
            intens_traj[ch] = curve

            modes_ch: List[Dict[str, float]] = []
            rise_tau: float | None = None
            decay_tau: float | None = None
            t_peak_s = float(t_grid[int(np.argmax(curve))]) if t_grid.size > 0 else 0.0

            if mode_coeffs_nodes is not None:
                amps_ch = np.real(w_ch @ mode_coeffs_nodes)
                for r_val, a_val in zip(decay_rates, amps_ch):
                    if abs(float(a_val)) > 1.0e-12 * max(1.0, float(np.max(np.abs(amps_ch)))):
                        modes_ch.append(
                            {
                                "rate_s_inv": float(r_val),
                                "tau_s": (1.0 / float(r_val)) if r_val > 1.0e-30 else float("inf"),
                                "amplitude": float(a_val),
                            }
                        )
                # Negative-amplitude modes (a_m < 0) govern the initial rise from 0; positive modes govern decay
                neg_modes = [(m["rate_s_inv"], abs(m["amplitude"])) for m in modes_ch if m["amplitude"] < -1.0e-10 and m["rate_s_inv"] > 0.0]
                pos_modes = [(m["rate_s_inv"], m["amplitude"]) for m in modes_ch if m["amplitude"] > 1.0e-10 and m["rate_s_inv"] > 0.0]
                if neg_modes:
                    w_neg = sum(w for _, w in neg_modes)
                    eff_rise_rate = sum(r * w for r, w in neg_modes) / w_neg
                    rise_tau = 1.0 / eff_rise_rate
                    # Exact analytical peak time when 1 dominant rise + 1 dominant decay mode exist
                    if len(neg_modes) == 1 and len(pos_modes) == 1:
                        r_fast, a_fast = neg_modes[0]
                        r_slow, a_slow = pos_modes[0]
                        if r_fast > r_slow and a_fast * r_fast > a_slow * r_slow:
                            t_peak_s = math.log((a_fast * r_fast) / (a_slow * r_slow)) / (r_fast - r_slow)
                if pos_modes:
                    # Longest-lived significant positive decay mode
                    slowest_rate = min(r for r, _ in pos_modes)
                    decay_tau = 1.0 / slowest_rate

            channel_kinetics[ch] = {
                "rise_tau_s": rise_tau,
                "decay_tau_s": decay_tau,
                "t_peak_s": t_peak_s,
                "modes": modes_ch,
            }

        return {
            "temperature_K": t_k,
            "times_s": t_grid,
            "node_names": self.node_names,
            "populations": n_traj,
            "intensities": intens_traj,
            "eigenmode_rates_s_inv": decay_rates,
            "channel_kinetics": channel_kinetics,
        }

    # ------------------------------------------------------------------
    # F13: Nonlinear Pair-Pair Auger & Excitation-Density Quenching ODEs
    # ------------------------------------------------------------------

    def _compile_nonlinear_reactions(
        self, prm: Mapping[str, float]
    ) -> Tuple[List[Tuple[int, int, float, np.ndarray]], float | None]:
        """
        Compiles quadratic Auger / upconversion terms into `(idx_a, idx_b, k_rate, stoich_vec)`
        where `dn / dt |_nl = sum_r k_r * n[a_r] * n[b_r] * stoich_vec_r`, plus optional ground
        saturation capacity `N_cap` (`p_eff(n) = p_0 * max(0, 1 - sum(n) / N_cap)`).
        """
        compiled: List[Tuple[int, int, float, np.ndarray]] = []
        for nt in self.nonlinear_terms_cfg:
            sa = str(nt.get("species_a", nt.get("from_a")))
            sb = str(nt.get("species_b", nt.get("from_b", sa)))
            ia = self.node_to_idx[sa]
            ib = self.node_to_idx[sb]
            k_val = float(_eval_expr(nt.get("rate", nt.get("k_auger", 0.0)), prm))
            if k_val < -1.0e-15:
                raise ValueError(f"Negative nonlinear Auger rate {k_val} in {nt!r}.")
            if k_val <= 0.0:
                continue

            st_vec = np.zeros(self.n_nodes, dtype=np.float64)
            if "loss_a" in nt or "loss_b" in nt:
                st_vec[ia] -= float(nt.get("loss_a", 1.0))
                st_vec[ib] -= float(nt.get("loss_b", 0.0 if ia == ib else 1.0))
                prod_nd = nt.get("product")
                if prod_nd is not None and str(prod_nd).lower() != "none":
                    st_vec[self.node_to_idx[str(prod_nd)]] += 1.0
            else:
                surv = nt.get("survivor", nt.get("product", "__default__"))
                if ia == ib:
                    if surv in (None, "none"):
                        st_vec[ia] = -2.0
                    elif surv == "__default__" or str(surv) == sa:
                        # Standard homospecies Auger E* + E* -> E* + gnd + heat: net -1 excitation per event
                        st_vec[ia] = -1.0
                    else:
                        st_vec[ia] = -2.0
                        st_vec[self.node_to_idx[str(surv)]] += 1.0
                else:
                    st_vec[ia] -= 1.0
                    st_vec[ib] -= 1.0
                    if surv == "__default__":
                        # Default cross-Auger donor(a) + acceptor(b) -> acceptor(b)* + donor_gnd + heat
                        st_vec[ib] += 1.0
                    elif surv not in (None, "none"):
                        st_vec[self.node_to_idx[str(surv)]] += 1.0
            compiled.append((ia, ib, k_val, st_vec))

        n_cap: float | None = None
        if self.saturable_ground_capacity is not None and self.saturable_ground_capacity is not False:
            if self.saturable_ground_capacity is True:
                n_cap = 1.0
            else:
                n_cap = float(_eval_expr(self.saturable_ground_capacity, prm))
                if n_cap <= 0.0:
                    raise ValueError(f"ground_capacity must be > 0, got {n_cap}.")
        return compiled, n_cap

    def _eval_nonlinear_rhs_and_jacobian(
        self,
        n_vec: np.ndarray,
        m_mat: np.ndarray,
        base_pump: np.ndarray,
        pump_scale: float,
        reactions: Sequence[Tuple[int, int, float, np.ndarray]],
        n_cap: float | None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Returns `(rhs_vec, jac_mat, auger_loss_flux)` at population state `n_vec`."""
        p_scaled = float(pump_scale) * base_pump
        jac = m_mat.copy()
        if n_cap is not None:
            tot_n = float(np.sum(n_vec))
            depl = max(0.0, 1.0 - tot_n / n_cap)
            p_eff = p_scaled * depl
            if tot_n < n_cap:
                jac -= np.outer(p_scaled / n_cap, np.ones(self.n_nodes, dtype=np.float64))
        else:
            p_eff = p_scaled

        rhs = m_mat @ n_vec + p_eff
        auger_loss = 0.0
        for ia, ib, k_r, st_v in reactions:
            na = float(n_vec[ia])
            nb = float(n_vec[ib])
            rate_ev = k_r * na * nb
            rhs += rate_ev * st_v
            auger_loss += -float(np.sum(st_v)) * rate_ev
            if ia == ib:
                jac[:, ia] += (2.0 * k_r * na) * st_v
            else:
                jac[:, ia] += (k_r * nb) * st_v
                jac[:, ib] += (k_r * na) * st_v
        return rhs, jac, auger_loss

    def solve_nonlinear_steady_state(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        params: Mapping[str, float] | None = None,
        *,
        pump_power_scale: float = 1.0,
        pump_power_grid: Sequence[float] | np.ndarray | None = None,
        max_newton_iter: int = 80,
        tol: float = 1.0e-11,
    ) -> Dict[str, Any]:
        """
        Solves the nonlinear steady-state rate equations (`F13`: pair-pair / exciton-pair Auger
        quenching and optional ground-state saturation) across `temperatures_K` (and optionally
        across a `pump_power_grid` sweep of excitation intensities) via analytic-Jacobian damped
        Newton-Raphson initialized from the exact linear `F9` steady state.

        Converges smoothly to `solve_steady_state` as `pump_power_scale -> 0` or Auger rates `-> 0`.
        """
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        prm = self._resolve_params(params)
        reactions, n_cap = self._compile_nonlinear_reactions(prm)

        def _solve_one_power(p_scale: float) -> Dict[str, Any]:
            ps = float(p_scale)
            if ps < 0.0:
                raise ValueError(f"pump_power_scale must be >= 0, got {ps}.")
            n_t = t_arr.size
            pops_all = np.zeros((n_t, self.n_nodes), dtype=np.float64)
            auger_frac = np.zeros(n_t, dtype=np.float64)
            all_channels: set[str] = set()
            per_t_int: List[Dict[str, float]] = []
            per_t_obs: List[Dict[str, float]] = []
            max_res = 0.0

            def _solve_single_T(tv: float) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float], float, float]:
                rm = self.build_rate_matrix(tv, prm)
                m_mat = rm["generator_M"]
                p_base = rm["pump_vector"]
                a_loss = rm["loss_rates"]
                node_props = rm["node_properties"]
                p_tot_0 = ps * float(np.sum(p_base))

                if p_tot_0 <= 0.0:
                    n_zero = np.zeros(self.n_nodes, dtype=np.float64)
                    intens_zero: Dict[str, float] = {}
                    for nm in self.node_names:
                        for ch_lbl in node_props[nm]["emits_rate_by_channel"].keys():
                            intens_zero[ch_lbl] = 0.0
                    pop_map0 = {nm: 0.0 for nm in self.node_names}
                    obs_zero: Dict[str, float] = {}
                    for obs_name, obs_expr in self.observables_cfg.items():
                        if callable(obs_expr):
                            obs_zero[obs_name] = float(obs_expr(pop_map0, intens_zero, prm))
                        else:
                            obs_zero[obs_name] = float(
                                _eval_expr(obs_expr, prm, channels_I=intens_zero, populations_P=pop_map0)
                            )
                    return n_zero, intens_zero, obs_zero, 0.0, 0.0

                # Start from exact linear steady-state solution, scaled down if ground_capacity is exceeded
                n_cur = np.maximum(0.0, np.linalg.solve(m_mat, -(ps * p_base)))
                if n_cap is not None and float(np.sum(n_cur)) > 0.9 * n_cap:
                    n_cur *= (0.9 * n_cap) / float(np.sum(n_cur))

                # Homotopy continuation in 3 steps if initial nonlinear term is huge relative to linear outflow
                _, _, aug0 = self._eval_nonlinear_rhs_and_jacobian(n_cur, m_mat, p_base, ps, reactions, n_cap)
                homotopy_alphas = [0.1, 0.35, 1.0] if aug0 > 2.0 * p_tot_0 else [1.0]

                res_norm = 0.0
                aug_flux_final = 0.0
                for alpha_h in homotopy_alphas:
                    scaled_reac = [(ia, ib, alpha_h * kr, sv) for (ia, ib, kr, sv) in reactions]
                    for _it in range(max_newton_iter):
                        rhs, jac, aug_fl = self._eval_nonlinear_rhs_and_jacobian(
                            n_cur, m_mat, p_base, ps, scaled_reac, n_cap
                        )
                        res_norm = float(np.linalg.norm(rhs))
                        aug_flux_final = aug_fl
                        if res_norm <= float(tol) * max(1.0, p_tot_0):
                            break
                        try:
                            dn = np.linalg.solve(jac, -rhs)
                        except np.linalg.LinAlgError:
                            dn, _, _, _ = np.linalg.lstsq(jac, -rhs, rcond=1.0e-12)
                        # Backtracking line search preserving non-negativity and decreasing ||rhs||
                        step = 1.0
                        for _ls in range(20):
                            cand = np.maximum(0.0, n_cur + step * dn)
                            rhs_c, _, aug_c = self._eval_nonlinear_rhs_and_jacobian(
                                cand, m_mat, p_base, ps, scaled_reac, n_cap
                            )
                            if float(np.linalg.norm(rhs_c)) < res_norm or step <= 1.0e-5:
                                n_cur = cand
                                res_norm = float(np.linalg.norm(rhs_c))
                                aug_flux_final = aug_c
                                break
                            step *= 0.5

                lin_loss = float(np.dot(a_loss, n_cur))
                tot_sink = lin_loss + aug_flux_final
                q_frac = (aug_flux_final / tot_sink) if tot_sink > 1.0e-30 else 0.0

                intensities: Dict[str, float] = {}
                for idx_n, nm in enumerate(self.node_names):
                    for ch_lbl, rate_ch in node_props[nm]["emits_rate_by_channel"].items():
                        intensities[ch_lbl] = intensities.get(ch_lbl, 0.0) + rate_ch * float(n_cur[idx_n])
                pop_map = {nm: float(n_cur[i]) for i, nm in enumerate(self.node_names)}
                obs_vals: Dict[str, float] = {}
                for obs_name, obs_expr in self.observables_cfg.items():
                    if callable(obs_expr):
                        obs_vals[obs_name] = float(obs_expr(pop_map, intensities, prm))
                    else:
                        obs_vals[obs_name] = float(
                            _eval_expr(obs_expr, prm, channels_I=intensities, populations_P=pop_map)
                        )
                return n_cur, intensities, obs_vals, q_frac, res_norm

            for idx_t, tv in enumerate(t_arr):
                nc, ints, obvs, qf, rn = _solve_single_T(float(tv))
                pops_all[idx_t] = nc
                auger_frac[idx_t] = qf
                all_channels.update(ints.keys())
                per_t_int.append(ints)
                per_t_obs.append(obvs)
                max_res = max(max_res, rn)

            intens_arrays = {
                ch: np.array([d.get(ch, 0.0) for d in per_t_int], dtype=np.float64)
                for ch in sorted(all_channels)
            }
            raw_obs = {
                ob: np.array([d[ob] for d in per_t_obs], dtype=np.float64)
                for ob in self.observables_cfg.keys()
            }
            norm_obs: Dict[str, np.ndarray] | None = None
            if self.normalize_at_K is not None and self.observables_cfg:
                _, _, ref_ob, _, _ = _solve_single_T(float(self.normalize_at_K))
                norm_obs = {
                    ob: (arr / float(ref_ob[ob]) if abs(float(ref_ob[ob])) > 1.0e-30 else np.full_like(arr, np.nan))
                    for ob, arr in raw_obs.items()
                }
            return {
                "temperatures_K": t_arr,
                "pump_power_scale": ps,
                "node_names": self.node_names,
                "populations": pops_all,
                "populations_by_level": {nm: pops_all[:, i] for i, nm in enumerate(self.node_names)},
                "intensities": intens_arrays,
                "observables": raw_obs,
                "normalized_observables": norm_obs,
                "auger_quenched_fraction": auger_frac,
                "max_newton_residual": max_res,
            }

        if pump_power_grid is None:
            return _solve_one_power(float(pump_power_scale))

        p_grid = np.asarray(pump_power_grid, dtype=np.float64).reshape(-1)
        runs = [_solve_one_power(float(pv)) for pv in p_grid]
        obs_2d = {
            ob: np.stack([r["observables"][ob] for r in runs], axis=0)
            for ob in self.observables_cfg.keys()
        }
        auger_2d = np.stack([r["auger_quenched_fraction"] for r in runs], axis=0)
        return {
            "temperatures_K": t_arr,
            "pump_power_grid": p_grid,
            "observables_vs_power_and_T": obs_2d,
            "auger_quenched_fraction_vs_power_and_T": auger_2d,
            "runs_by_power": runs,
        }

    def solve_nonlinear_transient(
        self,
        temperature_K: float,
        times_s: Sequence[float] | np.ndarray,
        params: Mapping[str, float] | None = None,
        *,
        initial_populations: Mapping[str, float] | Sequence[float] | None = None,
        pump_power_scale: float = 0.0,
        substeps_per_interval: int = 8,
    ) -> Dict[str, Any]:
        """
        Integrates the stiff nonlinear rate ODE `dn / dt = M(T) n + P p_eff(n) + g_nl(n)` (`F13`)
        using A-stable implicit Trapezoidal (Crank-Nicolson) Newton stepping across `times_s`.
        """
        t_k = float(temperature_K)
        t_grid = np.asarray(times_s, dtype=np.float64).reshape(-1)
        if t_grid.size == 0 or np.any(t_grid < 0.0) or np.any(np.diff(t_grid) < 0.0):
            raise ValueError("times_s in solve_nonlinear_transient must be non-empty, non-negative, and sorted.")
        prm = self._resolve_params(params)
        rm = self.build_rate_matrix(t_k, prm)
        m_mat = rm["generator_M"]
        p_base = rm["pump_vector"]
        node_props = rm["node_properties"]
        reactions, n_cap = self._compile_nonlinear_reactions(prm)
        ps = float(pump_power_scale)

        if initial_populations is None:
            p_vec = p_base.copy()
            p_sum = float(np.sum(p_vec))
            n_cur = (p_vec / p_sum) if p_sum > 0.0 else np.eye(1, self.n_nodes, 0, dtype=np.float64).reshape(-1)
        elif isinstance(initial_populations, Mapping):
            unk_init = sorted(set(str(k) for k in initial_populations.keys()) - set(self.node_names))
            if unk_init:
                raise ValueError(
                    f"Unknown level name(s) in initial_populations: {unk_init}; "
                    f"valid levels: {list(self.node_names)}."
                )
            n_cur = np.array([float(initial_populations.get(nm, 0.0)) for nm in self.node_names], dtype=np.float64)
        else:
            n_cur = np.asarray(initial_populations, dtype=np.float64).reshape(self.n_nodes).copy()

        n_sub = max(1, int(substeps_per_interval))
        eye_n = np.eye(self.n_nodes, dtype=np.float64)

        def _advance(n_start: np.ndarray, dt_tot: float) -> np.ndarray:
            if dt_tot <= 0.0:
                return n_start.copy()
            if not reactions and n_cap is None:
                # Exact matrix-exponential propagation for linear ODE dn/dt = M n + ps * p_base
                if ps <= 0.0 or float(np.sum(p_base)) <= 0.0:
                    return np.maximum(0.0, matrix_expm(m_mat * dt_tot) @ n_start)
                aug = np.zeros((self.n_nodes + 1, self.n_nodes + 1), dtype=np.float64)
                aug[: self.n_nodes, : self.n_nodes] = m_mat * dt_tot
                aug[: self.n_nodes, self.n_nodes] = (ps * p_base) * dt_tot
                v0 = np.concatenate([n_start, [1.0]])
                return np.maximum(0.0, (matrix_expm(aug) @ v0)[: self.n_nodes])
            _, j_init, _ = self._eval_nonlinear_rhs_and_jacobian(
                n_start, m_mat, p_base, ps, reactions, n_cap
            )
            max_rate = max(
                float(np.max(np.abs(np.diag(m_mat)))) if m_mat.size > 0 else 0.0,
                float(np.max(np.sum(np.abs(j_init), axis=0))) if j_init.size > 0 else 0.0,
            )
            # Build a geometrically graded step schedule when stiff (dt_tot * max_rate > 16)
            # and advance with 2-stage L-stable SDIRK2 (Alexander, gamma = 1 - 1/sqrt(2)) so
            # both fast transients (1/max_rate) and slow decay are resolved without oscillations.
            gamma_rk = 1.0 - 1.0 / math.sqrt(2.0)
            stiff_prod = dt_tot * max_rate
            if stiff_prod > 16.0:
                h_cur = min(dt_tot / float(max(n_sub, 16)), 0.05 / max(1.0e-30, max_rate))
                h_max = dt_tot / float(max(n_sub, 128))
                step_sizes: List[float] = []
                t_acc = 0.0
                while t_acc < dt_tot - 1.0e-15 * dt_tot:
                    rem = dt_tot - t_acc
                    if h_cur >= rem:
                        step_sizes.append(rem)
                        t_acc = dt_tot
                    else:
                        step_sizes.append(h_cur)
                        t_acc += h_cur
                        h_cur = min(h_max, h_cur * 1.12)
            else:
                n_sub_eff = max(n_sub, min(512, int(math.ceil(stiff_prod / 0.25))))
                step_sizes = [dt_tot / float(n_sub_eff)] * n_sub_eff

            n_s = n_start.copy()
            for h in step_sizes:
                # Stage 1: y1 - n_s - gamma * h * f(y1) = 0
                f0, j0, _ = self._eval_nonlinear_rhs_and_jacobian(n_s, m_mat, p_base, ps, reactions, n_cap)
                y1 = np.maximum(0.0, n_s + np.linalg.solve(eye_n - gamma_rk * h * j0, gamma_rk * h * f0))
                for _it in range(4):
                    f1, j1, _ = self._eval_nonlinear_rhs_and_jacobian(y1, m_mat, p_base, ps, reactions, n_cap)
                    g1 = y1 - n_s - gamma_rk * h * f1
                    if float(np.linalg.norm(g1)) <= 1.0e-13 * max(1.0, float(np.sum(y1))):
                        break
                    y1 = np.maximum(0.0, y1 + np.linalg.solve(eye_n - gamma_rk * h * j1, -g1))
                f1, _, _ = self._eval_nonlinear_rhs_and_jacobian(y1, m_mat, p_base, ps, reactions, n_cap)
                # Stage 2: y2 - (n_s + (1 - gamma) * h * f1) - gamma * h * f(y2) = 0
                rhs_base = n_s + (1.0 - gamma_rk) * h * f1
                y2 = np.maximum(0.0, y1 + np.linalg.solve(eye_n - gamma_rk * h * j0, rhs_base - y1 + gamma_rk * h * f1))
                for _it in range(4):
                    f2, j2, _ = self._eval_nonlinear_rhs_and_jacobian(y2, m_mat, p_base, ps, reactions, n_cap)
                    g2 = y2 - rhs_base - gamma_rk * h * f2
                    if float(np.linalg.norm(g2)) <= 1.0e-13 * max(1.0, float(np.sum(y2))):
                        break
                    y2 = np.maximum(0.0, y2 + np.linalg.solve(eye_n - gamma_rk * h * j2, -g2))
                n_s = y2
            return n_s

        n_traj = np.zeros((t_grid.size, self.n_nodes), dtype=np.float64)
        t_prev = 0.0
        for idx_t, tv in enumerate(t_grid):
            dt_step = float(tv) - t_prev
            if dt_step > 0.0:
                n_cur = _advance(n_cur, dt_step)
            n_traj[idx_t] = n_cur
            t_prev = float(tv)

        all_channels: set[str] = set()
        for nm in self.node_names:
            all_channels.update(node_props[nm]["emits_rate_by_channel"].keys())
        intens_traj = {
            ch: n_traj
            @ np.array([node_props[nm]["emits_rate_by_channel"].get(ch, 0.0) for nm in self.node_names], dtype=np.float64)
            for ch in sorted(all_channels)
        }
        return {
            "temperature_K": t_k,
            "times_s": t_grid,
            "node_names": self.node_names,
            "populations": n_traj,
            "intensities": intens_traj,
        }

    def average_over_distribution(
        self,
        temperatures_K: Sequence[float] | np.ndarray,
        base_params: Mapping[str, float],
        distributions: Mapping[str, Mapping[str, Any]],
        *,
        method: str = "auto",  # "gauss_hermite" (for <=2 Gaussians) or "monte_carlo"
        n_quadrature: int = 9,
        n_samples: int = 128,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Averages steady-state intensities and observables over inhomogeneous parameter distributions
        (e.g. Gaussian distribution of trap depth `Delta` or transfer rate `f0`), supporting both
        deterministic Gauss-Hermite quadrature (1-2 Gaussian parameters) and seeded Monte Carlo
        with Leave-One-Out Jackknife 1-sigma uncertainty estimates (reused by F20).
        """
        t_arr = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
        prm0 = self._resolve_params(base_params)
        dist_items = list(distributions.items())
        valid_dist_keys = {"kind", "dist", "mean", "sigma", "std", "sigma_log", "min", "max"}
        known_params = set(prm0.keys()) | self.referenced_parameter_names()
        for p_nm, d_cfg in dist_items:
            if str(p_nm) not in known_params:
                raise ValueError(
                    f"Unknown parameter {p_nm!r} in distributions; known parameters: {sorted(known_params)}."
                )
            unk_dk = sorted(set(d_cfg.keys()) - valid_dist_keys)
            if unk_dk:
                raise ValueError(f"Unknown key(s) in distribution spec for {p_nm!r}: {unk_dk}.")
        if not dist_items:
            res0 = self.solve_steady_state(t_arr, prm0, audit_sensitivity=False, audit_conventions=False)
            return {
                "method": "deterministic_zero_width",
                "temperatures_K": t_arr,
                "observables_mean": res0["observables"],
                "normalized_observables_mean": res0["normalized_observables"],
                "observables_jackknife_err": {k: np.zeros_like(v) for k, v in res0["observables"].items()},
            }

        all_gaussian = all(
            str(d.get("kind", d.get("dist", "gaussian"))).strip().lower() in ("gaussian", "normal")
            for _, d in dist_items
        )
        m_low = str(method).strip().lower()
        if m_low not in ("auto", "gauss_hermite", "monte_carlo", "mc"):
            raise ValueError(f"Unsupported distribution averaging method {method!r}; expected 'auto', 'gauss_hermite', or 'monte_carlo'.")
        if m_low == "gauss_hermite" and not all_gaussian:
            raise ValueError("method='gauss_hermite' requires all distributions to be Gaussian/normal.")
        use_gh = (m_low == "gauss_hermite") or (m_low == "auto" and all_gaussian and len(dist_items) <= 2)

        if use_gh:
            # Exact Gauss-Hermite quadrature on exp(-x^2): Z = mean + sqrt(2) * sigma * x, weight = w / sqrt(pi)
            gh_x, gh_w = np.polynomial.hermite.hermgauss(max(3, int(n_quadrature)))
            gh_w = gh_w / math.sqrt(math.pi)
            grid_pts: List[Tuple[float, Dict[str, float]]] = [(1.0, dict(prm0))]
            for p_nm, d_cfg in dist_items:
                mu = float(d_cfg.get("mean", prm0.get(p_nm, 0.0)))
                sig = float(d_cfg.get("sigma", d_cfg.get("std", 0.0)))
                min_v = d_cfg.get("min")
                max_v = d_cfg.get("max")
                if abs(sig) <= 1.0e-15:
                    for _, d_p in grid_pts:
                        d_p[p_nm] = mu
                    continue
                new_pts: List[Tuple[float, Dict[str, float]]] = []
                for wt_prev, p_prev in grid_pts:
                    for x_i, w_i in zip(gh_x, gh_w):
                        val_i = mu + math.sqrt(2.0) * sig * float(x_i)
                        if min_v is not None:
                            val_i = max(float(min_v), val_i)
                        if max_v is not None:
                            val_i = min(float(max_v), val_i)
                        p_next = dict(p_prev)
                        p_next[p_nm] = val_i
                        new_pts.append((wt_prev * float(w_i), p_next))
                grid_pts = new_pts

            obs_acc: Dict[str, np.ndarray] = {}
            norm_acc: Dict[str, np.ndarray] | None = {} if self.normalize_at_K is not None else None
            for wt, p_sample in grid_pts:
                ev = self._evaluate_raw_and_normalized(t_arr, p_sample)
                for k, arr in ev["observables"].items():
                    obs_acc[k] = obs_acc.get(k, np.zeros_like(arr)) + wt * arr
                if norm_acc is not None and ev["normalized_observables"] is not None:
                    for k, arr in ev["normalized_observables"].items():
                        norm_acc[k] = norm_acc.get(k, np.zeros_like(arr)) + wt * arr
            return {
                "method": "gauss_hermite",
                "n_evaluations": len(grid_pts),
                "temperatures_K": t_arr,
                "observables_mean": obs_acc,
                "normalized_observables_mean": norm_acc,
                "observables_jackknife_err": {k: np.zeros_like(v) for k, v in obs_acc.items()},
            }

        # Seeded Monte Carlo + Leave-One-Out Jackknife error bars
        rng = np.random.default_rng(int(seed))
        ns = max(4, int(n_samples))
        samples_obs: Dict[str, List[np.ndarray]] = {k: [] for k in self.observables_cfg.keys()}
        samples_norm: Dict[str, List[np.ndarray]] = {k: [] for k in self.observables_cfg.keys()}

        for _ in range(ns):
            p_cur = dict(prm0)
            for p_nm, d_cfg in dist_items:
                kind = str(d_cfg.get("kind", d_cfg.get("dist", "gaussian"))).strip().lower()
                if kind in ("gaussian", "normal"):
                    mu = float(d_cfg.get("mean", prm0.get(p_nm, 0.0)))
                    sig = float(d_cfg.get("sigma", d_cfg.get("std", 0.0)))
                    val = mu if sig <= 0.0 else float(rng.normal(mu, sig))
                elif kind == "uniform":
                    if "min" in d_cfg and "max" in d_cfg:
                        lo = float(d_cfg["min"])
                        hi = float(d_cfg["max"])
                    else:
                        mu = float(d_cfg.get("mean", prm0.get(p_nm, 0.0)))
                        sd = abs(float(d_cfg.get("sigma", d_cfg.get("std", 0.0))))
                        hw = math.sqrt(3.0) * sd
                        lo = float(d_cfg.get("min", mu - hw))
                        hi = float(d_cfg.get("max", mu + hw))
                    val = lo if abs(hi - lo) <= 0.0 else float(rng.uniform(lo, hi))
                elif kind == "lognormal":
                    mu = float(d_cfg.get("mean", prm0.get(p_nm, 1.0)))
                    if "sigma_log" in d_cfg:
                        sig_log = float(d_cfg["sigma_log"])
                    elif "std" in d_cfg and mu > 0.0:
                        sd = abs(float(d_cfg["std"]))
                        sig_log = math.sqrt(math.log(1.0 + (sd / mu) ** 2))
                    else:
                        sig_log = float(d_cfg.get("sigma", 0.0))
                    val = mu if sig_log <= 0.0 else float(mu * np.exp(rng.normal(-0.5 * sig_log * sig_log, sig_log)))
                else:
                    raise ValueError(f"Unsupported parameter distribution kind {kind!r}.")
                if d_cfg.get("min") is not None:
                    val = max(float(d_cfg["min"]), val)
                if d_cfg.get("max") is not None:
                    val = min(float(d_cfg["max"]), val)
                p_cur[p_nm] = val

            ev = self._evaluate_raw_and_normalized(t_arr, p_cur)
            for k, arr in ev["observables"].items():
                samples_obs[k].append(arr)
            if ev["normalized_observables"] is not None:
                for k, arr in ev["normalized_observables"].items():
                    samples_norm[k].append(arr)

        def _jackknife_mean_err(mat_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
            arr2d = np.asarray(mat_list, dtype=np.float64)  # (ns, n_T)
            mean_v = np.mean(arr2d, axis=0)
            # Leave-one-out jackknife variance = ((ns - 1) / ns) * sum_i (theta_{(-i)} - mean)^2 = Var(sample) / ns!
            err_v = np.sqrt(np.sum((arr2d - mean_v[None, :]) ** 2, axis=0) / float(ns * (ns - 1)))
            return mean_v, err_v

        obs_mean: Dict[str, np.ndarray] = {}
        obs_err: Dict[str, np.ndarray] = {}
        for k, ml in samples_obs.items():
            obs_mean[k], obs_err[k] = _jackknife_mean_err(ml)

        norm_mean: Dict[str, np.ndarray] | None = None
        norm_err: Dict[str, np.ndarray] | None = None
        if self.normalize_at_K is not None:
            norm_mean = {}
            norm_err = {}
            for k, ml in samples_norm.items():
                norm_mean[k], norm_err[k] = _jackknife_mean_err(ml)

        return {
            "method": "monte_carlo_jackknife",
            "seed": int(seed),
            "n_samples": ns,
            "temperatures_K": t_arr,
            "observables_mean": obs_mean,
            "observables_jackknife_err": obs_err,
            "normalized_observables_mean": norm_mean,
            "normalized_observables_jackknife_err": norm_err,
        }


def average_callable_over_distributions(
    eval_fn: Callable[[Mapping[str, float]], Mapping[str, float | np.ndarray]],
    base_params: Mapping[str, float],
    distributions: Mapping[str, Mapping[str, Any]],
    *,
    method: str = "auto",
    n_quadrature: int = 7,
    n_samples: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Shared `F9` / `F20` parameter-distribution averaging engine supporting exact Gauss-Hermite
    product quadrature (`method='gauss_hermite'`) and seeded Monte Carlo (`'gaussian'`, `'uniform'`,
    `'lognormal'`) with Leave-One-Out Jackknife 1-sigma uncertainties and empirical quantiles.
    """
    prm0 = {str(k): float(v) for k, v in base_params.items()}
    dist_items = list(distributions.items())
    valid_keys_by_kind = {
        "gaussian": {"kind", "dist", "mean", "sigma", "std", "min", "max"},
        "normal": {"kind", "dist", "mean", "sigma", "std", "min", "max"},
        "uniform": {"kind", "dist", "mean", "sigma", "std", "min", "max"},
        "lognormal": {"kind", "dist", "mean", "sigma", "std", "sigma_log", "min", "max"},
    }
    for p_nm, d_cfg in dist_items:
        if str(p_nm) not in prm0:
            raise ValueError(
                f"Unknown parameter {p_nm!r} in distributions; not present in base_params ({sorted(prm0.keys())})."
            )
        kind_chk = str(d_cfg.get("kind", d_cfg.get("dist", "gaussian"))).strip().lower()
        if kind_chk not in valid_keys_by_kind:
            raise ValueError(f"Unsupported parameter distribution kind {kind_chk!r}.")
        unk_dk = sorted(set(d_cfg.keys()) - valid_keys_by_kind[kind_chk])
        if unk_dk:
            raise ValueError(
                f"Unknown or unsupported key(s) {unk_dk} for {kind_chk!r} distribution on parameter {p_nm!r}."
            )

    # Check if all distributions have zero width (exact deterministic limit)
    def _is_zero_width(p_nm: str, cfg: Mapping[str, Any]) -> Tuple[bool, float]:
        kind = str(cfg.get("kind", cfg.get("dist", "gaussian"))).strip().lower()
        if kind in ("gaussian", "normal"):
            mu = float(cfg.get("mean", prm0.get(p_nm, 0.0)))
            sig = abs(float(cfg.get("sigma", cfg.get("std", 0.0))))
            return sig <= 1.0e-15, mu
        if kind == "uniform":
            if "min" in cfg and "max" in cfg:
                lo = float(cfg["min"])
                hi = float(cfg["max"])
            else:
                mu = float(cfg.get("mean", prm0.get(p_nm, 0.0)))
                sd = abs(float(cfg.get("sigma", cfg.get("std", 0.0))))
                hw = math.sqrt(3.0) * sd
                lo = float(cfg.get("min", mu - hw))
                hi = float(cfg.get("max", mu + hw))
            return abs(hi - lo) <= 1.0e-15, 0.5 * (lo + hi)
        if kind == "lognormal":
            mu = float(cfg.get("mean", prm0.get(p_nm, 1.0)))
            if "sigma_log" in cfg:
                sig = abs(float(cfg["sigma_log"]))
            elif "std" in cfg and mu > 0.0:
                sd = abs(float(cfg["std"]))
                sig = math.sqrt(math.log(1.0 + (sd / mu) ** 2))
            else:
                sig = abs(float(cfg.get("sigma", 0.0)))
            return sig <= 1.0e-15, mu
        raise ValueError(f"Unsupported parameter distribution kind {kind!r}.")

    p_det = dict(prm0)
    all_zero = True
    for p_nm, d_cfg in dist_items:
        iz, c_val = _is_zero_width(p_nm, d_cfg)
        p_det[p_nm] = c_val
        if not iz:
            all_zero = False

    if not dist_items or all_zero:
        ev0 = eval_fn(p_det)
        means0 = {str(k): np.asarray(v, dtype=np.float64) for k, v in ev0.items()}
        zeros0 = {k: np.zeros_like(v) for k, v in means0.items()}
        return {
            "method": "deterministic_zero_width",
            "n_evaluations": 1,
            "means": means0,
            "stds": zeros0,
            "jackknife_se": zeros0,
            "quantiles": {
                k: {"q05": v.copy(), "q16": v.copy(), "q50": v.copy(), "q84": v.copy(), "q95": v.copy()}
                for k, v in means0.items()
            },
            "samples": {k: v[None, ...] for k, v in means0.items()},
            "sample_weights": np.array([1.0], dtype=np.float64),
        }

    all_gaussian = all(
        str(d.get("kind", d.get("dist", "gaussian"))).strip().lower() in ("gaussian", "normal")
        for _, d in dist_items
    )
    m_low = str(method).strip().lower()
    if m_low not in ("auto", "gauss_hermite", "monte_carlo", "mc"):
        raise ValueError(f"Unsupported distribution averaging method {method!r}; expected 'auto', 'gauss_hermite', or 'monte_carlo'.")
    if m_low == "gauss_hermite" and not all_gaussian:
        raise ValueError("method='gauss_hermite' requires all distributions to be Gaussian/normal.")
    use_gh = (m_low == "gauss_hermite") or (m_low == "auto" and all_gaussian and len(dist_items) <= 2)

    if use_gh:
        gh_x, gh_w = np.polynomial.hermite.hermgauss(max(3, int(n_quadrature)))
        gh_w = gh_w / math.sqrt(math.pi)
        grid_pts: List[Tuple[float, Dict[str, float]]] = [(1.0, dict(prm0))]
        for p_nm, d_cfg in dist_items:
            mu = float(d_cfg.get("mean", prm0.get(p_nm, 0.0)))
            sig = float(d_cfg.get("sigma", d_cfg.get("std", 0.0)))
            min_v = d_cfg.get("min")
            max_v = d_cfg.get("max")
            if abs(sig) <= 1.0e-15:
                for _, d_p in grid_pts:
                    d_p[p_nm] = mu
                continue
            new_pts: List[Tuple[float, Dict[str, float]]] = []
            for wt_prev, p_prev in grid_pts:
                for x_i, w_i in zip(gh_x, gh_w):
                    val_i = mu + math.sqrt(2.0) * sig * float(x_i)
                    if min_v is not None:
                        val_i = max(float(min_v), val_i)
                    if max_v is not None:
                        val_i = min(float(max_v), val_i)
                    p_next = dict(p_prev)
                    p_next[p_nm] = val_i
                    new_pts.append((wt_prev * float(w_i), p_next))
            grid_pts = new_pts

        evals_gh: List[Tuple[float, Dict[str, np.ndarray]]] = []
        for wt, p_sample in grid_pts:
            ev = {str(k): np.asarray(v, dtype=np.float64) for k, v in eval_fn(p_sample).items()}
            evals_gh.append((wt, ev))

        keys = list(evals_gh[0][1].keys())
        means_gh: Dict[str, np.ndarray] = {}
        stds_gh: Dict[str, np.ndarray] = {}
        for k in keys:
            m_k = sum(wt * ev[k] for wt, ev in evals_gh)
            var_k = np.maximum(0.0, sum(wt * ((ev[k] - m_k) ** 2) for wt, ev in evals_gh))
            means_gh[k] = np.asarray(m_k, dtype=np.float64)
            stds_gh[k] = np.sqrt(var_k)
        return {
            "method": "gauss_hermite",
            "n_evaluations": len(grid_pts),
            "means": means_gh,
            "stds": stds_gh,
            "jackknife_se": {k: np.zeros_like(v) for k, v in means_gh.items()},
            "quantiles": None,
            "samples": {k: np.stack([ev[k] for _, ev in evals_gh], axis=0) for k in keys},
            "sample_weights": np.array([float(wt) for wt, _ in evals_gh], dtype=np.float64),
        }

    rng = np.random.default_rng(int(seed))
    ns = max(4, int(n_samples))
    samples_by_k: Dict[str, List[np.ndarray]] = {}

    for _ in range(ns):
        p_cur = dict(prm0)
        for p_nm, d_cfg in dist_items:
            kind = str(d_cfg.get("kind", d_cfg.get("dist", "gaussian"))).strip().lower()
            if kind in ("gaussian", "normal"):
                mu = float(d_cfg.get("mean", prm0.get(p_nm, 0.0)))
                sig = float(d_cfg.get("sigma", d_cfg.get("std", 0.0)))
                val = mu if sig <= 0.0 else float(rng.normal(mu, sig))
            elif kind == "uniform":
                if "min" in d_cfg and "max" in d_cfg:
                    lo = float(d_cfg["min"])
                    hi = float(d_cfg["max"])
                else:
                    mu = float(d_cfg.get("mean", prm0.get(p_nm, 0.0)))
                    sd = abs(float(d_cfg.get("sigma", d_cfg.get("std", 0.0))))
                    hw = math.sqrt(3.0) * sd
                    lo = float(d_cfg.get("min", mu - hw))
                    hi = float(d_cfg.get("max", mu + hw))
                val = lo if abs(hi - lo) <= 0.0 else float(rng.uniform(lo, hi))
            elif kind == "lognormal":
                mu = float(d_cfg.get("mean", prm0.get(p_nm, 1.0)))
                if "sigma_log" in d_cfg:
                    sig_log = float(d_cfg["sigma_log"])
                elif "std" in d_cfg and mu > 0.0:
                    sd = abs(float(d_cfg["std"]))
                    sig_log = math.sqrt(math.log(1.0 + (sd / mu) ** 2))
                else:
                    sig_log = float(d_cfg.get("sigma", 0.0))
                val = mu if sig_log <= 0.0 else float(mu * np.exp(rng.normal(-0.5 * sig_log * sig_log, sig_log)))
            else:
                raise ValueError(f"Unsupported parameter distribution kind {kind!r}.")
            if d_cfg.get("min") is not None:
                val = max(float(d_cfg["min"]), val)
            if d_cfg.get("max") is not None:
                val = min(float(d_cfg["max"]), val)
            p_cur[p_nm] = val

        ev = eval_fn(p_cur)
        for k, v in ev.items():
            samples_by_k.setdefault(str(k), []).append(np.asarray(v, dtype=np.float64))

    means_mc: Dict[str, np.ndarray] = {}
    stds_mc: Dict[str, np.ndarray] = {}
    jk_mc: Dict[str, np.ndarray] = {}
    quants_mc: Dict[str, Dict[str, np.ndarray]] = {}
    stacked_mc: Dict[str, np.ndarray] = {}

    for k, lst in samples_by_k.items():
        arr = np.stack(lst, axis=0)
        stacked_mc[k] = arr
        m_v = np.mean(arr, axis=0)
        means_mc[k] = m_v
        stds_mc[k] = np.std(arr, axis=0, ddof=1)
        jk_mc[k] = np.sqrt(np.sum((arr - m_v[None, ...]) ** 2, axis=0) / float(ns * (ns - 1)))
        quants_mc[k] = {
            "q05": np.quantile(arr, 0.05, axis=0),
            "q16": np.quantile(arr, 0.16, axis=0),
            "q50": np.quantile(arr, 0.50, axis=0),
            "q84": np.quantile(arr, 0.84, axis=0),
            "q95": np.quantile(arr, 0.95, axis=0),
        }

    return {
        "method": "monte_carlo_jackknife",
        "seed": int(seed),
        "n_evaluations": ns,
        "means": means_mc,
        "stds": stds_mc,
        "jackknife_se": jk_mc,
        "quantiles": quants_mc,
        "samples": stacked_mc,
        "sample_weights": np.full(ns, 1.0 / float(ns), dtype=np.float64),
    }


def adiabatic_eliminate_rate_generator(
    generator_M: np.ndarray,
    keep_indices: Sequence[int],
    eliminate_indices: Sequence[int],
    pump_vector: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """
    Shared Schur-complement adiabatic elimination `d n_Q / dt = 0 => n_Q = -M_{QQ}^{-1} (M_{QP} n_P + pump_Q)`
    used identically by `RateEquationEngine` (fast thermal manifold lumping) and `OpticalCycleModel`
    (fast optical / ISC manifold elimination):
        `M_eff = M_{PP} - M_{PQ} M_{QQ}^{-1} M_{QP}`,
        `pump_eff = pump_P - M_{PQ} M_{QQ}^{-1} pump_Q`.
    """
    m = np.asarray(generator_M)
    idx_p = np.asarray(keep_indices, dtype=np.int64)
    idx_q = np.asarray(eliminate_indices, dtype=np.int64)
    m_pp = m[np.ix_(idx_p, idx_p)]
    if idx_q.size == 0:
        out = {"generator_eff": m_pp.copy(), "reconstruction_Q_from_P": np.zeros((0, idx_p.size), dtype=m.dtype)}
        if pump_vector is not None:
            out["pump_eff"] = np.asarray(pump_vector)[idx_p].copy()
        return out

    m_pq = m[np.ix_(idx_p, idx_q)]
    m_qp = m[np.ix_(idx_q, idx_p)]
    m_qq = m[np.ix_(idx_q, idx_q)]
    # Solve -M_QQ * R_QP = M_QP => R_QP = -M_QQ^{-1} M_QP
    r_qp = np.linalg.solve(-m_qq, m_qp)
    m_eff = m_pp + m_pq @ r_qp
    out = {
        "generator_eff": m_eff,
        "reconstruction_Q_from_P": r_qp,
    }
    if pump_vector is not None:
        pv = np.asarray(pump_vector)
        q_pump_offset = np.linalg.solve(-m_qq, pv[idx_q])
        out["pump_eff"] = pv[idx_p] + m_pq @ q_pump_offset
        out["reconstruction_Q_pump_offset"] = q_pump_offset
    return out


def build_jamison_imbusch_ruby_spec(
    *,
    include_2Abar_channel: bool = True,
    normalize_at_K: float | None = 20.0,
    detailed_balance_convention: str = "strict_manifold",
    f7_excited_models: Mapping[str, Any] | None = None,
    zpl_window_cm_inv: float | None = None,
    A_rad_R_per_s: float = 300.0,
    A_rad_N1_per_s: float = 770.0,
    A_rad_N2_per_s: float = 900.0,
    A_rad_cluster_per_s: float = 2.0e4,
) -> Dict[str, Any]:
    """
    Constructs the declarative `RateEquationEngine` specification for the Jamison-Imbusch 4-level
    ruby (`Cr^3+:alpha-Al_2O_3`) energy-transfer model (`S` [`Ebar`, `2Abar` at `+42 K`], `pair2nn`
    [`N_1`], `pair4nn` [`N_2`], `cluster`), with literature radiative decay rates
    `f10 = 300`, `f20 = 770`, `f30 = 900`, `f40 = 2e4 s^-1`.

    When `f7_excited_models` is provided (e.g. `{"N1": "3nn", "N2": "4nn"}` or keyed by
    `"pair2nn"` / `"pair4nn"`), the corresponding pair level is expanded into its internal
    excited-pair thermal manifold via `RubyPairModel.to_rate_engine_excited_manifold(...)`
    with zero-T-normalized excited and ground partition functions (`Z_exc(T)/g0_exc` divided by
    `Z_gnd(T)/g0_gnd`); setting `zpl_window_cm_inv` additionally separates narrow ZPL emission
    (`"N1"` / `"N2"`) from thermally populated upper pair sublevels (`"N1_hot"` / `"N2_hot"`).
    """
    ch_w2 = {"Ebar": 1.0, "2Abar": "1+a2"} if include_2Abar_channel else {"Ebar": 1.0, "2Abar": 1.0}
    ch_w3 = {"Ebar": 1.0, "2Abar": "1+a3"} if include_2Abar_channel else {"Ebar": 1.0, "2Abar": 1.0}
    levels: Dict[str, Any] = {
        "S": {"manifold": {"Ebar": 0.0, "2Abar": 42.0}, "A_rad": float(A_rad_R_per_s), "emits": "R"},
        "pair2nn": {"E": "-D2", "A_rad": float(A_rad_N1_per_s), "emits": "N1"},
        "pair4nn": {"E": "-D3", "A_rad": float(A_rad_N2_per_s), "emits": "N2"},
        "cluster": {"E": "-D4", "A_rad": float(A_rad_cluster_per_s)},
    }
    if f7_excited_models:
        from .ruby_pair import RubyPairModel

        key_cfg = {
            "pair2nn": (("-D2", float(A_rad_N1_per_s), "N1"), ("N1", "pair2nn", "3nn")),
            "pair4nn": (("-D3", float(A_rad_N2_per_s), "N2"), ("N2", "pair4nn", "4nn")),
        }
        win = float(zpl_window_cm_inv) if zpl_window_cm_inv is not None else 2.0
        for node_nm, ((base_e, a_rad, em_ch), aliases) in key_cfg.items():
            m_src = None
            for ak in aliases:
                if ak in f7_excited_models and f7_excited_models[ak] is not None:
                    m_src = f7_excited_models[ak]
                    break
            if m_src is not None:
                p_mod = m_src if isinstance(m_src, RubyPairModel) else RubyPairModel(m_src)
                man_raw = p_mod.to_rate_engine_excited_manifold(
                    base_energy_expr=base_e,
                    A_rad_per_s=a_rad,
                    zpl_channel=em_ch,
                    hot_channel=(f"{em_ch}_hot" if zpl_window_cm_inv is not None else None),
                    zpl_window_cm_inv=win,
                    energy_unit="K",
                )
                # Normalize excited manifold degeneracies by lowest-sublevel degeneracy g0_exc so Z_exc(0+) = 1
                g0_exc = max(1.0, float(man_raw["exc_0"]["degeneracy"])) if "exc_0" in man_raw else 1.0
                for sub_d in man_raw.values():
                    sub_d["degeneracy"] = float(sub_d["degeneracy"]) / g0_exc

                gnd_ev = p_mod.solve()["ground_evals_cm_inv"]
                rel_gnd_cm = gnd_ev - float(gnd_ev[0])
                g0_gnd = float(max(1, int(np.sum(rel_gnd_cm <= 1.0e-3))))
                cm_to_k = float(convert_energy(1.0, "cm-1", "K"))
                levels[node_nm] = {
                    "manifold": man_raw,
                    "ground_partition_function": {
                        "energies_K": [float(x * cm_to_k) for x in rel_gnd_cm],
                        "degeneracies": [1.0] * int(rel_gnd_cm.size),
                        "g0": g0_gnd,
                    },
                }
    return {
        "unit": "K",
        "detailed_balance_convention": detailed_balance_convention,
        "levels": levels,
        "pump": {"S": 1.0},
        "transfers": [
            {
                "from": "S",
                "to": "pair2nn",
                "law": "one_phonon",
                "f0": "f12",
                "channel_weight": ch_w2,
                "reverse": {"detailed_balance": True, "density_ratio": "g2"},
            },
            {
                "from": "S",
                "to": "pair4nn",
                "law": "one_phonon",
                "f0": "f13",
                "channel_weight": ch_w3,
                "reverse": {"detailed_balance": True, "density_ratio": "g3"},
            },
            {
                "from": "S",
                "to": "cluster",
                "law": "one_phonon",
                "f0": "f14",
                "reverse": {"detailed_balance": True, "density_ratio": "g4"},
            },
        ],
        "observables": {
            "N1/R": "I(N1)/I(R)",
            "N2/R": "I(N2)/I(R)",
            "N2/N1": "I(N2)/I(N1)",
        },
        "normalize_at_K": normalize_at_K,
        "sources": {
            "A_rad_literature": {
                "source": "literature",
                "convention": "Radiative rates f10=300, f20=770, f30=900, f40=2e4 s^-1",
                "reference": "Jamison & Imbusch, J. Lumin. 75, 143 (1997); Imbusch, Phys. Rev. 153, 326 (1967)",
            }
        },
    }


# ============================================================================
# 3. Layer 2 (F14): Open-System GKSL Lindblad Layer & OpticalCycleModel
# ============================================================================


def _resolve_3x3_tensor(val: Any, default_iso: float = 0.0) -> np.ndarray:
    if val is None:
        return float(default_iso) * np.eye(3, dtype=np.float64)
    if isinstance(val, (int, float, np.floating, np.integer)):
        return float(val) * np.eye(3, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr) * np.eye(3, dtype=np.float64)
    if arr.shape == (3,):
        return np.diag(arr)
    if arr.shape == (3, 3):
        return arr.copy()
    raise ValueError(f"Expected scalar, (3,), or (3, 3) tensor, got shape {arr.shape}.")


def barthel_tfd_coherent_liouvillian(h_ang_per_us: np.ndarray) -> np.ndarray:
    r"""
    Barthel TFD row-major (`vec(rho) = rho.reshape(-1)`) coherent Liouvillian superoperator:
        `\mathcal{L}_{\mathrm{coh}} = -i (H \otimes I - I \otimes H^*)`  [in `\mu s^{-1}`].
    """
    h = np.asarray(h_ang_per_us, dtype=np.complex128)
    d = h.shape[0]
    eye = np.eye(d, dtype=np.complex128)
    return -1.0j * (np.kron(h, eye) - np.kron(eye, h.conj()))


def barthel_tfd_dissipator(jump_c: np.ndarray) -> np.ndarray:
    r"""
    Barthel TFD row-major GKSL dissipator `\mathcal{D}[C](\rho) = C \rho C^\dagger - \frac{1}{2}\{C^\dagger C, \rho\}`:
        `\mathcal{D}[C] = C \otimes C^* - \frac{1}{2}((C^\dagger C) \otimes I + I \otimes (C^\dagger C)^*)`.
    """
    c = np.asarray(jump_c, dtype=np.complex128)
    d = c.shape[0]
    eye = np.eye(d, dtype=np.complex128)
    cdc = c.conj().T @ c
    return np.kron(c, c.conj()) - 0.5 * (np.kron(cdc, eye) + np.kron(eye, cdc.conj()))


def _solve_liouvillian_steady_state(
    l_mat: np.ndarray,
    trace_bra: np.ndarray | None = None,
) -> np.ndarray:
    r"""
    Solves `\mathcal{L} |\rho\rangle\rangle = 0` subject to `\langle\langle \mathrm{Tr} | \rho \rangle\rangle = 1`
    in a single exact square `(N + 1) x (N + 1)` bordered LU solve without perturbing `\mathcal{L}`'s
    small relaxation entries (preserving full 53-bit mantissa across `10^8` optical-to-`T_1` stiffness!):
        `[[L, c^*], [c^T, 0]] [x; mu] = [0; 1]`  (since `c^T L == 0 => mu == 0`),
    falling back to SVD/QR least-squares if near-singular.
    """
    n = l_mat.shape[0]
    if trace_bra is None:
        d = int(round(math.sqrt(n)))
        c_vec = np.eye(d, dtype=np.complex128).reshape(-1)
    else:
        c_vec = np.asarray(trace_bra, dtype=np.complex128).reshape(n)
    c_conj = c_vec.conj()

    l_scale = float(np.max(np.abs(l_mat))) if l_mat.size > 0 else 0.0
    if n > 1 and (not math.isfinite(l_scale) or l_scale <= 0.0):
        raise SolverRefusalError(
            "Identically zero or non-finite Liouvillian superoperator has no unique steady state.",
            {"solver": "OpticalCycleModel", "eligible": False},
        )
    l_scaled = (l_mat / l_scale) if (math.isfinite(l_scale) and l_scale > 0.0) else l_mat

    bordered = np.zeros((n + 1, n + 1), dtype=np.complex128)
    bordered[:n, :n] = l_scaled
    bordered[:n, n] = c_conj
    bordered[n, :n] = c_vec
    rhs = np.zeros(n + 1, dtype=np.complex128)
    rhs[n] = 1.0
    try:
        sol_ext = np.linalg.solve(bordered, rhs)
        sol = sol_ext[:n]
        tr_val = complex(np.dot(c_vec, sol))
        if abs(tr_val) > 1.0e-8 and np.all(np.isfinite(sol)):
            return sol / tr_val
    except np.linalg.LinAlgError:
        pass

    aug_a = np.vstack([l_scaled, c_vec[None, :]])
    aug_b = np.zeros(n + 1, dtype=np.complex128)
    aug_b[-1] = 1.0
    sol, _, _, _ = np.linalg.lstsq(aug_a, aug_b, rcond=None)
    tr_val = complex(np.dot(c_vec, sol))
    if abs(tr_val) <= 1.0e-12 or not np.all(np.isfinite(sol)):
        raise SolverRefusalError(
            "Failed to resolve a normalizable steady-state density matrix from Liouvillian nullspace.",
            {"solver": "OpticalCycleModel", "eligible": False},
        )
    return sol / tr_val


def _spectral_shells_and_projectors(
    h_mhz: np.ndarray,
    deg_tol_MHz: float = 1.0e-6,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Diagonalizes Hermitian `h_mhz` and groups eigenvalues within `deg_tol_MHz` into canonical
    basis-independent spectral projectors `Pi_g` (`sum_g Pi_g = I`), guaranteeing strict `SO(3)`
    rotational invariance even across degenerate eigenspaces (such as `B = 0, E = 0`).
    """
    evals, evecs = np.linalg.eigh(0.5 * (h_mhz + h_mhz.conj().T))
    d = evals.size
    shells_e: List[float] = []
    projectors: List[np.ndarray] = []
    idx = 0
    while idx < d:
        j = idx + 1
        while j < d and abs(float(evals[j] - evals[idx])) <= deg_tol_MHz:
            j += 1
        v_block = evecs[:, idx:j]
        shells_e.append(float(np.mean(evals[idx:j])))
        projectors.append(v_block @ v_block.conj().T)
        idx = j
    return np.asarray(shells_e, dtype=np.float64), projectors, evals, evecs


def _assign_rwa_shell_quanta(
    shell_freqs_MHz: np.ndarray,
    mw_freq_MHz: float,
    *,
    rel_window: float = 0.25,
    abs_window_MHz: float = 150.0,
) -> np.ndarray:
    """
    Assigns integer rotating-frame quanta `q_g in Z` across energy shells `shell_freqs_MHz` for a
    monochromatic drive/LO at `mw_freq_MHz > 0`, prioritizing near-resonant shell pairs `(a -> b)` in
    increasing order of `|(nu_b - nu_a) - mw_freq_MHz|` via a cycle-consistent spanning forest.
    """
    n_sh = shell_freqs_MHz.size
    q = np.zeros(n_sh, dtype=np.int64)
    if mw_freq_MHz <= 0.0 or n_sh <= 1:
        return q

    f_mw = float(mw_freq_MHz)
    lo_f = max(0.0, min((1.0 - rel_window) * f_mw, f_mw - float(abs_window_MHz)))
    hi_f = max((1.0 + rel_window) * f_mw, f_mw + float(abs_window_MHz))
    cand_edges: List[Tuple[float, int, int]] = []
    for a in range(n_sh):
        for b in range(a + 1, n_sh):
            gap = float(shell_freqs_MHz[b] - shell_freqs_MHz[a])
            if lo_f <= gap <= hi_f:
                cand_edges.append((abs(gap - float(mw_freq_MHz)), a, b))
    cand_edges.sort(key=lambda t: t[0])

    # Union-find with relative integer potential q[u]
    parent = list(range(n_sh))
    pot = [0] * n_sh  # pot[u] = q[u] - q[parent[u]]

    def _find(u: int) -> Tuple[int, int]:
        if parent[u] == u:
            return u, 0
        r, p_par = _find(parent[u])
        parent[u] = r
        pot[u] += p_par
        return r, pot[u]

    for _, a, b in cand_edges:
        ra, qa = _find(a)
        rb, qb = _find(b)
        if ra != rb:
            # Enforce q[b] - q[a] == +1 => (pot[rb] + qb) - qa == 1 => pot[rb] = 1 + qa - qb
            parent[rb] = ra
            pot[rb] = 1 + qa - qb

    for u in range(n_sh):
        _, qu = _find(u)
        q[u] = qu
    # Shift each connected component so its minimum q is 0
    comp_min: Dict[int, int] = {}
    for u in range(n_sh):
        ru, _ = _find(u)
        comp_min[ru] = min(comp_min.get(ru, int(q[u])), int(q[u]))
    for u in range(n_sh):
        ru, _ = _find(u)
        q[u] -= comp_min[ru]
    return q


def _estimate_peak_fwhm_MHz(freqs_MHz: np.ndarray, contrast: np.ndarray) -> Tuple[float | None, List[float]]:
    """Extracts the dominant resonance FWHM [in `MHz`] and individual resolved peak FWHMs from a CW sweep."""
    f = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)
    y = np.abs(np.asarray(contrast, dtype=np.float64).reshape(-1))
    if f.size < 3:
        return None, []
    ymax = float(np.max(y))
    if ymax <= 1.0e-12:
        return None, []

    # Sort ascending by frequency
    ord_f = np.argsort(f)
    fs = f[ord_f]
    ys = y[ord_f]

    def _single_peak_fwhm(pk_idx: int) -> float | None:
        half = 0.5 * float(ys[pk_idx])
        # Search left
        xl: float | None = None
        for i in range(pk_idx, 0, -1):
            if ys[i - 1] <= half <= ys[i]:
                dy = float(ys[i] - ys[i - 1])
                frac = (half - float(ys[i - 1])) / dy if abs(dy) > 1.0e-30 else 0.5
                xl = float(fs[i - 1]) + frac * float(fs[i] - fs[i - 1])
                break
            if i < pk_idx and ys[i - 1] > ys[i] + 0.15 * float(ys[pk_idx]):
                # Hit neighboring peak valley above half-max
                break
        xr: float | None = None
        for i in range(pk_idx, fs.size - 1):
            if ys[i + 1] <= half <= ys[i]:
                dy = float(ys[i] - ys[i + 1])
                frac = (float(ys[i]) - half) / dy if abs(dy) > 1.0e-30 else 0.5
                xr = float(fs[i]) + frac * float(fs[i + 1] - fs[i])
                break
            if i > pk_idx and ys[i + 1] > ys[i] + 0.15 * float(ys[pk_idx]):
                break
        if xl is not None and xr is not None and xr > xl:
            return float(xr - xl)
        return None

    dom_idx = int(np.argmax(ys))
    dom_fwhm = _single_peak_fwhm(dom_idx)
    peak_indices = [
        i
        for i in range(1, fs.size - 1)
        if ys[i] >= ys[i - 1] and ys[i] > ys[i + 1] and ys[i] >= 0.20 * ymax
    ]
    all_fwhms = [w for i in peak_indices if (w := _single_peak_fwhm(i)) is not None]
    if dom_fwhm is None and all_fwhms:
        dom_fwhm = all_fwhms[0]
    return dom_fwhm, all_fwhms


@dataclass
class ElectronicManifold:
    r"""
    Single electronic spin manifold `H_k` inside the direct-sum optical-cycle space
    `(\bigoplus_k H_k) \otimes H_{I_1} \otimes \dots \otimes H_{I_n}` (F14).
    """

    name: str
    spin: float
    zfs: ZeroFieldSplittingData | None = None
    zfs_D_GHz: float = 0.0
    zfs_E_GHz: float = 0.0
    zfs_tensor_MHz: np.ndarray | None = None
    g_tensor: np.ndarray | Sequence[float] | float = 2.0028
    hyperfine_MHz: Sequence[Any] | Mapping[str | int, Any] | None = None
    energy_offset_K: float = 0.0
    role: str = "excited"  # "ground", "excited", or "metastable"
    mw_drive: bool | None = None
    quantization_axis: np.ndarray | Sequence[float] | None = None
    source: str = "assumed"
    reference: str | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.spin = float(self.spin)
        two_s = int(round(2.0 * self.spin))
        if two_s < 0 or abs(2.0 * self.spin - two_s) > 1.0e-9:
            raise ValueError(f"Manifold {self.name!r} spin must be a non-negative half-integer, got {self.spin}.")
        self.dim_spin = two_s + 1
        self.role = str(self.role).strip().lower()
        if self.mw_drive is None:
            self.mw_drive = self.role == "ground" and self.dim_spin >= 2
        self.g_matrix = _resolve_3x3_tensor(self.g_tensor, default_iso=2.0028)
        if self.zfs is None:
            if self.zfs_tensor_MHz is not None:
                self.zfs = ZeroFieldSplittingData.from_tensor(
                    self.zfs_tensor_MHz,
                    unit="MHz",
                    spin=self.spin,
                    source=self.source,
                    reference=self.reference,
                )
            else:
                self.zfs = ZeroFieldSplittingData.from_D_E(
                    self.zfs_D_GHz,
                    self.zfs_E_GHz,
                    unit="GHz",
                    spin=self.spin,
                    source=self.source,
                    reference=self.reference,
                )
        if self.quantization_axis is not None:
            qa = np.asarray(self.quantization_axis, dtype=np.float64).reshape(3)
            qn = float(np.linalg.norm(qa))
            if qn <= 1.0e-15:
                raise ValueError(f"quantization_axis on manifold {self.name!r} must be non-zero.")
            self.axis_unit = qa / qn
        else:
            # Principal Z-axis of ZFS tensor (transforms covariantly as R @ e_Z under SO(3) rotations!)
            self.axis_unit = self.zfs.R_pas_so3[:, 2].copy()

    @classmethod
    def from_spec(cls, obj: "ElectronicManifold | Mapping[str, Any]", default_role: str = "excited") -> "ElectronicManifold":
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, Mapping):
            raise TypeError(f"Expected ElectronicManifold or dict, got {type(obj).__name__}.")
        d = dict(obj)
        valid_man_keys = {
            "name", "spin", "zfs", "zfs_D_GHz", "zfs_E_GHz", "zfs_D_MHz", "zfs_E_MHz",
            "zfs_tensor_MHz", "g_tensor", "hyperfine_MHz", "hyperfine", "energy_offset_K",
            "E", "unit", "role", "mw_drive", "quantization_axis", "source", "reference",
        }
        unk_mk = sorted(set(d.keys()) - valid_man_keys)
        if unk_mk:
            raise ValueError(f"Unknown key(s) in ElectronicManifold spec {d.get('name')!r}: {unk_mk}.")
        e_off_k = float(d.get("energy_offset_K", 0.0))
        if "E" in d and "energy_offset_K" not in d:
            u_e = str(d.get("unit", "K"))
            e_off_k = convert_energy(float(d["E"]), u_e, "K")
        zfs_d_ghz = float(d.get("zfs_D_GHz", 0.0))
        zfs_e_ghz = float(d.get("zfs_E_GHz", 0.0))
        if "zfs_D_MHz" in d:
            zfs_d_ghz = float(d["zfs_D_MHz"]) * 1.0e-3
        if "zfs_E_MHz" in d:
            zfs_e_ghz = float(d["zfs_E_MHz"]) * 1.0e-3
        return cls(
            name=str(d["name"]),
            spin=float(d.get("spin", 0.0)),
            zfs=d.get("zfs"),
            zfs_D_GHz=zfs_d_ghz,
            zfs_E_GHz=zfs_e_ghz,
            zfs_tensor_MHz=d.get("zfs_tensor_MHz"),
            g_tensor=d.get("g_tensor", 2.0028),
            hyperfine_MHz=d.get("hyperfine_MHz", d.get("hyperfine")),
            energy_offset_K=e_off_k,
            role=str(d.get("role", default_role)),
            mw_drive=d.get("mw_drive"),
            quantization_axis=d.get("quantization_axis"),
            source=str(d.get("source", "assumed")),
            reference=d.get("reference"),
        )

    def hyperfine_for_nucleus(self, nuc_idx: int, nuc: CoupledHyperfineSpin) -> np.ndarray:
        """Resolves the `3x3` hyperfine matrix `A^{(k, m)}` [in `MHz`] between this manifold and nucleus `m`."""
        if self.dim_spin <= 1:
            return np.zeros((3, 3), dtype=np.float64)
        if self.hyperfine_MHz is None:
            # Default: ground manifold inherits nucleus's primary hyperfine_MHz; excited manifolds default to 0 unless specified
            if self.role == "ground":
                return nuc.resolved_hyperfine_matrix_MHz()
            return np.zeros((3, 3), dtype=np.float64)
        if isinstance(self.hyperfine_MHz, Mapping):
            if nuc.label and nuc.label in self.hyperfine_MHz:
                return _resolve_3x3_tensor(self.hyperfine_MHz[nuc.label])
            if nuc_idx in self.hyperfine_MHz:
                return _resolve_3x3_tensor(self.hyperfine_MHz[nuc_idx])
            if str(nuc_idx) in self.hyperfine_MHz:
                return _resolve_3x3_tensor(self.hyperfine_MHz[str(nuc_idx)])
            return np.zeros((3, 3), dtype=np.float64)
        seq = list(self.hyperfine_MHz)
        if nuc_idx < len(seq) and seq[nuc_idx] is not None:
            return _resolve_3x3_tensor(seq[nuc_idx])
        return np.zeros((3, 3), dtype=np.float64)

    def rotated(self, rotation_so3: np.ndarray, nuclei: Sequence[CoupledHyperfineSpin]) -> "ElectronicManifold":
        r_mat = np.asarray(rotation_so3, dtype=np.float64).reshape(3, 3)
        assert self.zfs is not None
        d_rot = r_mat @ self.zfs.D_tensor_MHz @ r_mat.T
        r_pas_rot = r_mat @ self.zfs.R_pas_so3
        zfs_rot = ZeroFieldSplittingData(
            D_tensor_MHz=0.5 * (d_rot + d_rot.T),
            D_principal_MHz=self.zfs.D_principal_MHz,
            R_pas_so3=r_pas_rot,
            D_MHz=self.zfs.D_MHz,
            E_MHz=self.zfs.E_MHz,
            spin=self.zfs.spin,
            source=self.zfs.source,
            convention=self.zfs.convention,
            reference=self.zfs.reference,
            raw_trace_residual_MHz=self.zfs.raw_trace_residual_MHz,
        )
        g_rot = r_mat @ self.g_matrix @ r_mat.T
        hf_rot = [r_mat @ self.hyperfine_for_nucleus(i, nc) @ r_mat.T for i, nc in enumerate(nuclei)]
        ax_rot = r_mat @ self.axis_unit
        return ElectronicManifold(
            name=self.name,
            spin=self.spin,
            zfs=zfs_rot,
            g_tensor=g_rot,
            hyperfine_MHz=hf_rot,
            energy_offset_K=self.energy_offset_K,
            role=self.role,
            mw_drive=self.mw_drive,
            quantization_axis=ax_rot,
            source=self.source,
            reference=self.reference,
        )


class OpticalCycleModel:
    r"""
    Driven-dissipative GKSL Lindblad open-system & optical-cycle engine over the direct-sum
    electronic + nuclear spin Hilbert space `(\bigoplus_k H_k) \otimes (\bigotimes_m H_{I_m})`
    (Layer 2 of Equipoise's open-system suite, F14).

    Key guarantees:
      - Defect-agnostic declarative manifold + jump topology (supports diamond `NV^-`, hBN `V_B^-`,
        SiC `V_Si^-` [`S = 3/2`], ruby `Cr^3+` [`^4A_2 -> ^4T_2 -> ^2E(\bar{E}, 2\bar{A}) -> R_1, R_2`],
        or user-defined optical spin centers without hardcoded 7-level matrices).
      - Fluorescence strictly evaluated from radiative jump operators
        `I = \sum_{r \in \mathrm{radiative}} \mathrm{Tr}(C_r^\dagger C_r \rho)` (never `P_{m_S=0}`).
      - Barthel TFD row-major Liouvillian vectorization (`\mathcal{L}_{\mathrm{coh}} = -i(H \otimes I - I \otimes H^*)`)
        with `SO(3)`-covariant canonical-projector RWA nullspace CW solver (zero ODE integration).
      - Electronic fast-manifold Schur-complement adiabatic elimination (`189 -> 81` Hilbert dim for
        `V_B^- + 3 x 14N`, refusing dense full-space allocation above `max_liouvillian_dim = 6561`).
      - Cached piecewise-constant Liouvillian propagators `exp(L * dt)` for pulsed sensing protocols (F16).
      - Exact Pauli-master-equation secular projection onto `RateEquationEngine` (F9).
    """

    def __init__(
        self,
        *,
        manifolds: Sequence[ElectronicManifold | Mapping[str, Any]],
        nuclei: Sequence[CoupledHyperfineSpin | Mapping[str, Any]] = (),
        transitions: Sequence[Mapping[str, Any]] = (),
        relaxation: Mapping[str, Any] | None = None,
        temperature_K: float = 300.0,
        rate_unit: str = "per_us",
        max_liouvillian_dim: int = 6561,
        sources: Mapping[str, ParameterProvenance | Mapping[str, Any]] | None = None,
    ) -> None:
        if not manifolds:
            raise ValueError("OpticalCycleModel requires at least one electronic manifold.")
        parsed_mans: List[ElectronicManifold] = []
        for idx_m, m_spec in enumerate(manifolds):
            def_role = "ground" if idx_m == 0 else "excited"
            parsed_mans.append(ElectronicManifold.from_spec(m_spec, default_role=def_role))
        self.manifolds: Tuple[ElectronicManifold, ...] = tuple(parsed_mans)
        self.manifold_by_name: Dict[str, ElectronicManifold] = {m.name: m for m in self.manifolds}
        if len(self.manifold_by_name) != len(self.manifolds):
            raise ValueError("Duplicate electronic manifold names in OpticalCycleModel.")
        self.manifold_index: Dict[str, int] = {m.name: i for i, m in enumerate(self.manifolds)}

        parsed_nuc: List[CoupledHyperfineSpin] = []
        for nc in nuclei:
            if isinstance(nc, CoupledHyperfineSpin):
                parsed_nuc.append(nc)
            elif isinstance(nc, Mapping):
                d_nc = dict(nc)
                valid_nuc_keys = {
                    "spin", "hyperfine_MHz", "gamma_MHz_per_T", "quadrupole_P_MHz", "eta",
                    "quadrupole_tensor_MHz", "efg_rotation", "label", "source", "reference",
                }
                unk_nk = sorted(set(d_nc.keys()) - valid_nuc_keys)
                if unk_nk:
                    raise ValueError(f"Unknown key(s) in nucleus spec {d_nc.get('label', '')!r}: {unk_nk}.")
                parsed_nuc.append(
                    CoupledHyperfineSpin(
                        spin=float(d_nc["spin"]),
                        hyperfine_MHz=d_nc.get("hyperfine_MHz", 0.0),
                        gamma_MHz_per_T=float(d_nc.get("gamma_MHz_per_T", 0.0)),
                        quadrupole_P_MHz=float(d_nc.get("quadrupole_P_MHz", 0.0)),
                        eta=float(d_nc.get("eta", 0.0)),
                        quadrupole_tensor_MHz=d_nc.get("quadrupole_tensor_MHz"),
                        efg_rotation=d_nc.get("efg_rotation"),
                        label=str(d_nc.get("label", "")),
                        source=str(d_nc.get("source", "assumed")),
                        reference=d_nc.get("reference"),
                    )
                )
            else:
                raise TypeError(f"Expected CoupledHyperfineSpin or dict in nuclei, got {type(nc).__name__}.")
        self.nuclei: Tuple[CoupledHyperfineSpin, ...] = tuple(parsed_nuc)

        ru = str(rate_unit).strip().lower()
        if ru in ("per_us", "1/us", "us-1", "mhz_rate"):
            self.rate_unit = "per_us"
            self._rate_scale_to_per_us = 1.0
        elif ru in ("per_s", "1/s", "s-1", "hz_rate"):
            self.rate_unit = "per_s"
            self._rate_scale_to_per_us = 1.0e-6
        else:
            raise ValueError(f"Unsupported rate_unit {rate_unit!r}; expected 'per_us' or 'per_s'.")

        self.transitions_cfg: List[Dict[str, Any]] = [dict(t) for t in transitions]
        valid_oc_tr_keys = {
            "from", "to", "kind", "rate", "rate_per_us", "rate_per_s", "f0", "law",
            "delta_K", "Ea_K", "rate_multiplier", "radiative", "emits",
            "rates_by_ms", "channel_rates", "spin_conserving", "reverse",
            "source", "reference", "notes",
        }
        valid_oc_kinds = {
            "optical_pump", "pump", "laser", "radiative", "isc",
            "nonradiative", "phonon", "thermal", "relaxation", "decay",
        }
        valid_oc_laws = {"constant", "one_phonon", "phonon_1", "arrhenius"}
        for tr in self.transitions_cfg:
            unk_tk = sorted(set(tr.keys()) - valid_oc_tr_keys)
            if unk_tk:
                raise ValueError(
                    f"Unknown key(s) in OpticalCycleModel transition ({tr.get('from')!r} -> {tr.get('to')!r}): {unk_tk}."
                )
            u_nm, v_nm = str(tr.get("from", "")), str(tr.get("to", ""))
            if u_nm not in self.manifold_by_name or v_nm not in self.manifold_by_name:
                raise ValueError(
                    f"OpticalCycleModel transition ({u_nm!r} -> {v_nm!r}) references unknown manifold."
                )
            kind_tr = str(tr.get("kind", "nonradiative")).strip().lower()
            if kind_tr not in valid_oc_kinds:
                raise ValueError(
                    f"Unknown OpticalCycleModel transition kind {tr.get('kind')!r}; expected one of {sorted(valid_oc_kinds)}."
                )
            law_tr = str(tr.get("law", "constant")).strip().lower()
            if law_tr not in valid_oc_laws:
                raise ValueError(
                    f"Unsupported transition rate law {tr.get('law')!r} in OpticalCycleModel; expected one of {sorted(valid_oc_laws)}."
                )
        self.relaxation_cfg: Dict[str, Any] = dict(relaxation or {})
        valid_rel_keys = {
            "t1_rate_per_us", "gamma_1_per_us", "nuclear_t1_rate_per_us",
            "dephasing_rate_per_us", "gamma_phi_per_us",
        }
        for rk, rv in self.relaxation_cfg.items():
            if rk in valid_rel_keys:
                continue
            if rk in self.manifold_by_name and isinstance(rv, Mapping):
                unk_sub = sorted(set(rv.keys()) - valid_rel_keys)
                if unk_sub:
                    raise ValueError(f"Unknown relaxation key(s) for manifold {rk!r}: {unk_sub}.")
            else:
                raise ValueError(
                    f"Unknown relaxation key {rk!r} in OpticalCycleModel; expected one of {sorted(valid_rel_keys)} or a manifold name."
                )
        self.temperature_K: float = float(temperature_K)
        self.max_liouvillian_dim: int = int(max_liouvillian_dim)

        # Electronic direct-sum offsets and nuclear tensor-product dimensions
        offsets: List[Tuple[int, int]] = []
        cur = 0
        for m in self.manifolds:
            offsets.append((cur, cur + m.dim_spin))
            cur += m.dim_spin
        self.elec_slices: Tuple[Tuple[int, int], ...] = tuple(offsets)
        self.dim_elec: int = cur
        self.nuc_dims: Tuple[int, ...] = tuple(int(round(2.0 * nc.spin + 1.0)) for nc in self.nuclei)
        self.dim_nuc: int = int(math.prod(self.nuc_dims)) if self.nuc_dims else 1
        self.dim_full: int = self.dim_elec * self.dim_nuc

        # Provenance dictionary
        self.sources: Dict[str, ParameterProvenance] = {}
        for m in self.manifolds:
            assert m.zfs is not None
            self.sources[f"manifold_{m.name}_zfs"] = m.zfs.provenance
        for idx_nc, nc in enumerate(self.nuclei):
            lbl = nc.label or f"nucleus_{idx_nc}"
            self.sources[f"nucleus_{lbl}"] = nc.provenance
        if sources:
            for k_s, v_s in sources.items():
                if isinstance(v_s, ParameterProvenance):
                    self.sources[str(k_s)] = v_s
                elif isinstance(v_s, Mapping):
                    self.sources[str(k_s)] = ParameterProvenance(
                        source=str(v_s.get("source", "assumed")),
                        convention=str(v_s.get("convention", "optical_cycle_parameter")),
                        reference=v_s.get("reference"),
                        unit=v_s.get("unit"),
                        notes=v_s.get("notes"),
                    )

        # Precompute single-manifold electronic spin operators & nuclear spin operators
        self._elec_spin_ops: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for m in self.manifolds:
            sm = spin_matrices(m.spin)
            self._elec_spin_ops[m.name] = (sm["Sx"], sm["Sy"], sm["Sz"])

        self._nuc_ops: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._h_nuc_quad_MHz = np.zeros((self.dim_nuc, self.dim_nuc), dtype=np.complex128)
        for idx_n, nc in enumerate(self.nuclei):
            sm_n = spin_matrices(nc.spin)
            ix = self._embed_nuclear_op(idx_n, sm_n["Sx"])
            iy = self._embed_nuclear_op(idx_n, sm_n["Sy"])
            iz = self._embed_nuclear_op(idx_n, sm_n["Sz"])
            self._nuc_ops.append((ix, iy, iz))
            q_ten = nc.resolved_quadrupole_zfs_tensor_MHz()
            if float(np.max(np.abs(q_ten))) > 1.0e-15 and int(round(2.0 * nc.spin)) >= 2:
                hq = _build_zfs_matrix_MHz(nc.spin, zfs_tensor_MHz=q_ten)
                self._h_nuc_quad_MHz += self._embed_nuclear_op(idx_n, hq)

        # Cache for pulsed segment eigendecompositions & propagators exp(L * dt)
        self._eig_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._propagator_cache: Dict[Tuple[Any, ...], np.ndarray] = {}

    @property
    def ground_manifold(self) -> ElectronicManifold:
        for m in self.manifolds:
            if m.role == "ground":
                return m
        return self.manifolds[0]

    def coupled_spins_for_manifold(self, manifold_name: str) -> Tuple[CoupledHyperfineSpin, ...]:
        m = self.manifold_by_name[str(manifold_name)]
        out: List[CoupledHyperfineSpin] = []
        for idx_n, nc in enumerate(self.nuclei):
            a_mat = m.hyperfine_for_nucleus(idx_n, nc)
            out.append(
                CoupledHyperfineSpin(
                    spin=nc.spin,
                    hyperfine_MHz=a_mat,
                    gamma_MHz_per_T=nc.gamma_MHz_per_T,
                    quadrupole_P_MHz=nc.quadrupole_P_MHz,
                    eta=nc.eta,
                    quadrupole_tensor_MHz=nc.quadrupole_tensor_MHz,
                    efg_rotation=nc.efg_rotation,
                    label=nc.label,
                    source=nc.source,
                    convention=nc.convention,
                    reference=nc.reference,
                )
            )
        return tuple(out)

    def rotated(self, rotation_so3: np.ndarray) -> "OpticalCycleModel":
        """Returns an `SO(3)`-rotated copy of this `OpticalCycleModel` (`x' = R x`)."""
        r_mat = np.asarray(rotation_so3, dtype=np.float64).reshape(3, 3)
        if float(np.max(np.abs(r_mat.T @ r_mat - np.eye(3)))) > 1.0e-8 or abs(
            float(np.linalg.det(r_mat)) - 1.0
        ) > 1.0e-8:
            raise ValueError("rotation_so3 must be a proper SO(3) rotation matrix.")
        mans_rot = [m.rotated(r_mat, self.nuclei) for m in self.manifolds]
        nucs_rot = [nc.rotated(r_mat) for nc in self.nuclei]
        return OpticalCycleModel(
            manifolds=mans_rot,
            nuclei=nucs_rot,
            transitions=self.transitions_cfg,
            relaxation=self.relaxation_cfg,
            temperature_K=self.temperature_K,
            rate_unit=self.rate_unit,
            max_liouvillian_dim=self.max_liouvillian_dim,
            sources=self.sources,
        )

    def _embed_nuclear_op(self, slot: int, op_mat: np.ndarray) -> np.ndarray:
        cur = np.array([[1.0]], dtype=np.complex128)
        for idx, d_i in enumerate(self.nuc_dims):
            cur = np.kron(cur, op_mat if idx == slot else np.eye(d_i, dtype=np.complex128))
        return cur

    def _axis_sublevel_vectors(self, man: ElectronicManifold) -> Tuple[List[float], np.ndarray]:
        """
        Returns eigenvalues `[+S, S-1, ..., -S]` and corresponding eigenvectors `(dim_spin, dim_spin)`
        of `S_parallel = axis_unit . S` along the manifold's covariant principal symmetry axis.
        Note: rank-1 jump superoperators `D[|v, m'><u, m|]` depend solely on the canonical rank-1
        projectors `|u, m><u, m|` and `|v, m'><v, m'|`, so complex eigenvector phases cancel identically!
        """
        if man.dim_spin == 1:
            return [0.0], np.ones((1, 1), dtype=np.complex128)
        sx, sy, sz = self._elec_spin_ops[man.name]
        ax = man.axis_unit
        s_par = ax[0] * sx + ax[1] * sy + ax[2] * sz
        evals, evecs = np.linalg.eigh(0.5 * (s_par + s_par.conj().T))
        # Order descending: +S, S-1, ..., -S (matching standard spin_matrices Sz basis at axis = +z!)
        order = np.argsort(-evals)
        ms_vals = [round(2.0 * float(evals[i])) / 2.0 for i in order]
        return ms_vals, evecs[:, order]

    def _manifold_electronic_hamiltonian_MHz(
        self,
        man: ElectronicManifold,
        b_ext_T: np.ndarray,
    ) -> np.ndarray:
        """`d_k x d_k` electronic ZFS + Zeeman Hamiltonian [in `MHz`] of manifold `man`."""
        d_k = man.dim_spin
        if d_k <= 1:
            return np.zeros((d_k, d_k), dtype=np.complex128)
        assert man.zfs is not None
        h_e = _build_zfs_matrix_MHz(man.spin, zfs_tensor_MHz=man.zfs.D_tensor_MHz)
        sx, sy, sz = self._elec_spin_ops[man.name]
        c_zeeman = MUB_MHZ_PER_T * (b_ext_T @ man.g_matrix)
        h_e = h_e + c_zeeman[0] * sx + c_zeeman[1] * sy + c_zeeman[2] * sz
        return 0.5 * (h_e + h_e.conj().T)

    def _manifold_spin_nuclear_hamiltonian_MHz(
        self,
        man: ElectronicManifold,
        b_ext_T: np.ndarray,
    ) -> np.ndarray:
        """`(d_k * d_nuc) x (d_k * d_nuc)` spin + hyperfine + nuclear quadrupole + Zeeman Hamiltonian [in `MHz`]."""
        h_e = self._manifold_electronic_hamiltonian_MHz(man, b_ext_T)
        eye_e = np.eye(man.dim_spin, dtype=np.complex128)
        eye_n = np.eye(self.dim_nuc, dtype=np.complex128)
        h_tot = np.kron(h_e, eye_n) + np.kron(eye_e, self._h_nuc_quad_MHz)

        # Nuclear Zeeman -sum_m gamma_m B . I_m
        if float(np.linalg.norm(b_ext_T)) > 1.0e-15:
            for idx_n, nc in enumerate(self.nuclei):
                if abs(nc.gamma_MHz_per_T) > 1.0e-15:
                    ix, iy, iz = self._nuc_ops[idx_n]
                    h_nz = -(nc.gamma_MHz_per_T) * (
                        b_ext_T[0] * ix + b_ext_T[1] * iy + b_ext_T[2] * iz
                    )
                    h_tot = h_tot + np.kron(eye_e, h_nz)

        # Manifold-specific hyperfine S^{(k)} . A^{(k, m)} . I_m
        if man.dim_spin >= 2 and self.nuclei:
            sx, sy, sz = self._elec_spin_ops[man.name]
            s_ops = (sx, sy, sz)
            for idx_n, nc in enumerate(self.nuclei):
                a_mat = man.hyperfine_for_nucleus(idx_n, nc)
                if float(np.max(np.abs(a_mat))) <= 1.0e-15:
                    continue
                i_ops = self._nuc_ops[idx_n]
                for a in range(3):
                    for b in range(3):
                        if abs(a_mat[a, b]) > 1.0e-15:
                            h_tot = h_tot + float(a_mat[a, b]) * np.kron(s_ops[a], i_ops[b])

        return 0.5 * (h_tot + h_tot.conj().T)

    def _manifold_drive_operator(
        self,
        man: ElectronicManifold,
        coil_unit: np.ndarray,
    ) -> np.ndarray:
        """
        Dimensionless `SO(3)`-covariant dipole drive operator `(1/2) u_coil . (g_k . S_k) x I_nuc`
        normalized so `S = 1/2, g = 2` yields standard Rabi frequency `Omega_Rabi == mw_rabi_MHz`.
        """
        d_kn = man.dim_spin * self.dim_nuc
        if not man.mw_drive or man.dim_spin <= 1:
            return np.zeros((d_kn, d_kn), dtype=np.complex128)
        sx, sy, sz = self._elec_spin_ops[man.name]
        v_vec = 0.5 * (coil_unit @ man.g_matrix)
        v_e = v_vec[0] * sx + v_vec[1] * sy + v_vec[2] * sz
        return np.kron(v_e, np.eye(self.dim_nuc, dtype=np.complex128))

    def _covariant_default_coil_directions(self, b_ext_T: np.ndarray) -> List[np.ndarray]:
        """
        Constructs `SO(3)`-covariant transverse (or 3D zero-field PAS) coil basis directions when
        `coil_direction is None`, anchoring to the intrinsic geometry of `(B_ext, D_ground)` so
        coordinate rotations `x' = R x` leave unpolarized CW spectra invariant to machine precision!
        """
        g_man = self.ground_manifold
        assert g_man.zfs is not None
        d_ten = g_man.zfs.D_tensor_MHz
        r_pas = g_man.zfs.R_pas_so3
        bn = float(np.linalg.norm(b_ext_T))
        zfs_scale_mhz = max(abs(g_man.zfs.D_MHz), abs(g_man.zfs.E_MHz))
        if zfs_scale_mhz > 1.0e-6:
            return [r_pas[:, 0].copy(), r_pas[:, 1].copy()]
        if bn <= 1.0e-9:
            return [r_pas[:, 0].copy(), r_pas[:, 1].copy(), r_pas[:, 2].copy()]

        b_hat = b_ext_T / bn
        # 1. Intrinsic cross product B_hat x (D_ground @ B_hat): strictly covariant when B_hat is not a D eigenvector
        w_cross = np.cross(b_hat, d_ten @ b_hat)
        wn = float(np.linalg.norm(w_cross))
        if wn > 1.0e-8 * max(1.0, float(np.max(np.abs(d_ten)))):
            e1 = w_cross / wn
            e2 = np.cross(b_hat, e1)
            return [e1, e2]

        # 2. B_hat is aligned with a principal axis of D_ground: project PAS axes perpendicular to B_hat
        for col in range(3):
            v_perp = r_pas[:, col] - float(np.dot(b_hat, r_pas[:, col])) * b_hat
            vn = float(np.linalg.norm(v_perp))
            if vn > 0.2:
                e1 = v_perp / vn
                e2 = np.cross(b_hat, e1)
                return [e1, e2]

        ref = np.array([1.0, 0.0, 0.0]) if abs(b_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(b_hat, ref)
        e1 /= float(np.linalg.norm(e1))
        return [e1, np.cross(b_hat, e1)]

    def _evaluate_transition_rate_per_us(
        self,
        tr: Mapping[str, Any],
        laser_rate_per_us: float,
        t_k: float,
    ) -> float:
        kind = str(tr.get("kind", "nonradiative")).strip().lower()
        if "rate_per_us" in tr and tr["rate_per_us"] is not None:
            base = float(tr["rate_per_us"])
        elif "rate_per_s" in tr and tr["rate_per_s"] is not None:
            base = float(tr["rate_per_s"]) * 1.0e-6
        else:
            base = float(tr.get("rate", tr.get("f0", 1.0 if kind == "optical_pump" else 0.0))) * self._rate_scale_to_per_us

        if base < -1.0e-15:
            raise ValueError(f"Negative rate {base} in OpticalCycleModel transition {tr!r}.")
        base = max(0.0, base)

        law = str(tr.get("law", "constant")).strip().lower()
        u_man = self.manifold_by_name[str(tr["from"])]
        v_man = self.manifold_by_name[str(tr["to"])]
        delta_k = float(
            tr["delta_K"]
            if "delta_K" in tr and tr["delta_K"] is not None
            else (u_man.energy_offset_K - v_man.energy_offset_K)
        )
        if law in ("one_phonon", "phonon_1"):
            if abs(delta_k) <= 1.0e-12:
                raise ValueError(f"one_phonon transition ({u_man.name} -> {v_man.name}) requires delta_K != 0.")
            x = abs(delta_k) / max(1.0e-4, t_k)
            if delta_k > 0.0:
                val = base if x > 700.0 else (base / (-math.expm1(-x)))
            else:
                val = 0.0 if x > 700.0 else (base / math.expm1(x))
        elif law == "arrhenius":
            ea_k = float(tr.get("Ea_K", max(0.0, -delta_k)))
            x = ea_k / max(1.0e-4, t_k)
            val = 0.0 if x > 700.0 else base * math.exp(-x)
        elif law == "constant":
            val = base
        else:
            raise ValueError(f"Unsupported transition rate law {law!r} in OpticalCycleModel.")

        mult = float(tr.get("rate_multiplier", 1.0))
        if mult < -1.0e-15:
            raise ValueError(f"Negative rate_multiplier {mult} in OpticalCycleModel transition {tr!r}.")
        if kind in ("optical_pump", "pump", "laser"):
            if "rate_per_us" not in tr and "rate" not in tr and "f0" not in tr:
                val = max(0.0, float(laser_rate_per_us)) * mult
            else:
                val = max(0.0, float(laser_rate_per_us)) * val * mult
        else:
            val = val * mult
        return max(0.0, val)

    def _build_electronic_intermanifold_jumps(
        self,
        laser_rate_per_us: float,
        t_k: float,
    ) -> List[Dict[str, Any]]:
        """
        Builds all inter-manifold electronic jump operators `ell_r` of shape `(dim_elec, dim_elec)`
        (already scaled by `sqrt(rate_per_us)`), tagged with `from_idx`, `to_idx`, `is_radiative`,
        and `emits` channel name.
        """
        jumps: List[Dict[str, Any]] = []
        sub_vecs_cache = {m.name: self._axis_sublevel_vectors(m) for m in self.manifolds}

        def _append_jump(
            ell_mat: np.ndarray,
            iu: int,
            iv: int,
            is_rad: bool,
            emits: str | None,
        ) -> None:
            if float(np.max(np.abs(ell_mat))) <= 1.0e-16:
                return
            jumps.append(
                {
                    "ell": ell_mat,
                    "from_idx": iu,
                    "to_idx": iv,
                    "is_radiative": is_rad,
                    "emits": emits,
                }
            )

        for tr in self.transitions_cfg:
            u_nm = str(tr["from"])
            v_nm = str(tr["to"])
            iu = self.manifold_index[u_nm]
            iv = self.manifold_index[v_nm]
            u_man = self.manifolds[iu]
            v_man = self.manifolds[iv]
            u0, u1 = self.elec_slices[iu]
            v0, v1 = self.elec_slices[iv]
            kind = str(tr.get("kind", "nonradiative")).strip().lower()
            is_rad = bool(tr.get("radiative", kind == "radiative" or (tr.get("emits") is not None)))
            emits_lbl = str(tr["emits"]) if tr.get("emits") is not None else ("PL" if is_rad else None)

            ms_u, vecs_u = sub_vecs_cache[u_nm]
            ms_v, vecs_v = sub_vecs_cache[v_nm]

            if "rates_by_ms" in tr and tr["rates_by_ms"] is not None:
                # Spin-selective ISC (e.g. ^3E [S=1] -> singlet [S=0] or singlet [S=0] -> ^3A_2 [S=1] or S_u == S_v)
                rmap_raw = dict(tr["rates_by_ms"])
                law_ms = str(tr.get("law", "constant")).strip().lower()
                delta_k_ms = float(
                    tr["delta_K"]
                    if "delta_K" in tr and tr["delta_K"] is not None
                    else (u_man.energy_offset_K - v_man.energy_offset_K)
                )
                if law_ms == "constant":
                    law_scale_ms = 1.0
                elif law_ms == "arrhenius":
                    ea_k_ms = float(tr.get("Ea_K", max(0.0, -delta_k_ms)))
                    x_ms = ea_k_ms / max(1.0e-4, t_k)
                    law_scale_ms = 0.0 if x_ms > 700.0 else math.exp(-x_ms)
                elif law_ms in ("one_phonon", "phonon_1"):
                    if abs(delta_k_ms) <= 1.0e-12:
                        raise ValueError(f"one_phonon transition ({u_nm} -> {v_nm}) requires delta_K != 0.")
                    x_ms = abs(delta_k_ms) / max(1.0e-4, t_k)
                    law_scale_ms = (
                        (1.0 if x_ms > 700.0 else (1.0 / (-math.expm1(-x_ms))))
                        if delta_k_ms > 0.0
                        else (0.0 if x_ms > 700.0 else (1.0 / math.expm1(x_ms)))
                    )
                else:
                    raise ValueError(f"Unsupported transition rate law {law_ms!r} in OpticalCycleModel.")
                mult_ms = float(tr.get("rate_multiplier", 1.0))
                pump_scale = max(0.0, float(laser_rate_per_us)) if kind in ("optical_pump", "pump", "laser") else 1.0
                total_scale_ms = self._rate_scale_to_per_us * pump_scale * mult_ms * law_scale_ms
                rmap: Dict[float, float] = {
                    round(2.0 * float(k)) / 2.0: float(v) * total_scale_ms
                    for k, v in rmap_raw.items()
                }
                for r_val in rmap.values():
                    if r_val < -1.0e-15:
                        raise ValueError(f"Negative rate in rates_by_ms on ({u_nm} -> {v_nm}).")
                rev_ms_cfg = tr.get("reverse")
                rev_boltz_ms = 0.0
                if rev_ms_cfg:
                    x_db_ms = delta_k_ms / max(1.0e-4, t_k)
                    rev_boltz_ms = 0.0 if x_db_ms > 700.0 else math.exp(-max(-700.0, x_db_ms))
                if v_man.dim_spin == 1:
                    ket_v = vecs_v[:, 0]
                    for idx_a, m_val in enumerate(ms_u):
                        gam = max(0.0, rmap.get(m_val, 0.0))
                        if gam > 0.0:
                            ell = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                            ell[v0:v1, u0:u1] = math.sqrt(gam) * np.outer(ket_v, vecs_u[:, idx_a].conj())
                            _append_jump(ell, iu, iv, is_rad, emits_lbl)
                            if rev_boltz_ms > 0.0:
                                ell_r = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                                ell_r[u0:u1, v0:v1] = math.sqrt(gam * rev_boltz_ms) * np.outer(vecs_u[:, idx_a], ket_v.conj())
                                _append_jump(ell_r, iv, iu, False, None)
                elif u_man.dim_spin == 1:
                    bra_u = vecs_u[:, 0].conj()
                    for idx_b, m_val in enumerate(ms_v):
                        gam = max(0.0, rmap.get(m_val, 0.0))
                        if gam > 0.0:
                            ell = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                            ell[v0:v1, u0:u1] = math.sqrt(gam) * np.outer(vecs_v[:, idx_b], bra_u)
                            _append_jump(ell, iu, iv, is_rad, emits_lbl)
                            if rev_boltz_ms > 0.0:
                                ell_r = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                                ell_r[u0:u1, v0:v1] = math.sqrt(gam * rev_boltz_ms) * np.outer(vecs_u[:, 0], vecs_v[:, idx_b].conj())
                                _append_jump(ell_r, iv, iu, False, None)
                elif u_man.dim_spin == v_man.dim_spin:
                    for idx_a, m_val in enumerate(ms_u):
                        gam = max(0.0, rmap.get(m_val, 0.0))
                        if gam > 0.0:
                            ell = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                            ell[v0:v1, u0:u1] = math.sqrt(gam) * np.outer(vecs_v[:, idx_a], vecs_u[:, idx_a].conj())
                            _append_jump(ell, iu, iv, is_rad, emits_lbl)
                            if rev_boltz_ms > 0.0:
                                ell_r = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                                ell_r[u0:u1, v0:v1] = math.sqrt(gam * rev_boltz_ms) * np.outer(vecs_u[:, idx_a], vecs_v[:, idx_a].conj())
                                _append_jump(ell_r, iv, iu, False, None)
                else:
                    raise ValueError(
                        f"rates_by_ms on ({u_nm} [S={u_man.spin}] -> {v_nm} [S={v_man.spin}]) requires a singlet endpoint or equal spins; use channel_rates for custom (m_from, m_to) pairs."
                    )
                continue

            if "channel_rates" in tr and tr["channel_rates"] is not None:
                # Explicit (m_from, m_to): rate mapping for arbitrary spin pairs (e.g. Ruby 2E S=1/2 -> 4A2 S=3/2)
                idx_u_map = {m: i for i, m in enumerate(ms_u)}
                idx_v_map = {m: i for i, m in enumerate(ms_v)}
                law_ch = str(tr.get("law", "constant")).strip().lower()
                delta_k_ch = float(
                    tr["delta_K"]
                    if "delta_K" in tr and tr["delta_K"] is not None
                    else (u_man.energy_offset_K - v_man.energy_offset_K)
                )
                if law_ch == "constant":
                    law_scale_ch = 1.0
                elif law_ch == "arrhenius":
                    ea_k_ch = float(tr.get("Ea_K", max(0.0, -delta_k_ch)))
                    x_ch = ea_k_ch / max(1.0e-4, t_k)
                    law_scale_ch = 0.0 if x_ch > 700.0 else math.exp(-x_ch)
                elif law_ch in ("one_phonon", "phonon_1"):
                    if abs(delta_k_ch) <= 1.0e-12:
                        raise ValueError(f"one_phonon transition ({u_nm} -> {v_nm}) requires delta_K != 0.")
                    x_ch = abs(delta_k_ch) / max(1.0e-4, t_k)
                    law_scale_ch = (
                        (1.0 if x_ch > 700.0 else (1.0 / (-math.expm1(-x_ch))))
                        if delta_k_ch > 0.0
                        else (0.0 if x_ch > 700.0 else (1.0 / math.expm1(x_ch)))
                    )
                else:
                    raise ValueError(f"Unsupported transition rate law {law_ch!r} in OpticalCycleModel.")
                mult_ch = float(tr.get("rate_multiplier", 1.0))
                pump_scale_ch = max(0.0, float(laser_rate_per_us)) if kind in ("optical_pump", "pump", "laser") else 1.0
                total_scale_ch = self._rate_scale_to_per_us * pump_scale_ch * mult_ch * law_scale_ch
                rev_ch_cfg = tr.get("reverse")
                rev_boltz_ch = 0.0
                if rev_ch_cfg:
                    x_db_ch = delta_k_ch / max(1.0e-4, t_k)
                    rev_boltz_ch = 0.0 if x_db_ch > 700.0 else math.exp(-max(-700.0, x_db_ch))
                for pair_k, r_raw in dict(tr["channel_rates"]).items():
                    mf, mt = (round(2.0 * float(pair_k[0])) / 2.0, round(2.0 * float(pair_k[1])) / 2.0)
                    gam = float(r_raw) * total_scale_ch
                    if gam < -1.0e-15:
                        raise ValueError(f"Negative rate {gam} in channel_rates on ({u_nm} -> {v_nm}).")
                    if gam > 0.0:
                        ell = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                        ell[v0:v1, u0:u1] = math.sqrt(gam) * np.outer(
                            vecs_v[:, idx_v_map[mt]], vecs_u[:, idx_u_map[mf]].conj()
                        )
                        _append_jump(ell, iu, iv, is_rad, emits_lbl)
                        if rev_boltz_ch > 0.0:
                            ell_r = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                            ell_r[u0:u1, v0:v1] = math.sqrt(gam * rev_boltz_ch) * np.outer(
                                vecs_u[:, idx_u_map[mf]], vecs_v[:, idx_v_map[mt]].conj()
                            )
                            _append_jump(ell_r, iv, iu, False, None)
                continue

            gam_fwd = self._evaluate_transition_rate_per_us(tr, laser_rate_per_us, t_k)
            spin_conserving = bool(tr.get("spin_conserving", u_man.dim_spin == v_man.dim_spin))
            if spin_conserving and u_man.dim_spin == v_man.dim_spin:
                if gam_fwd > 0.0:
                    ell = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                    ell[v0:v1, u0:u1] = math.sqrt(gam_fwd) * np.eye(u_man.dim_spin, dtype=np.complex128)
                    _append_jump(ell, iu, iv, is_rad, emits_lbl)
            else:
                # Uniform branching from each source sublevel m_u across all target sublevels m_v (total outflow rate == gam_fwd)
                if gam_fwd > 0.0:
                    per_pair = gam_fwd / float(v_man.dim_spin)
                    for ia in range(u_man.dim_spin):
                        for ib in range(v_man.dim_spin):
                            ell = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                            ell[v0:v1, u0:u1] = math.sqrt(per_pair) * np.outer(
                                vecs_v[:, ib], vecs_u[:, ia].conj()
                            )
                            _append_jump(ell, iu, iv, is_rad, emits_lbl)

            # Optional thermal detailed-balance reverse jump (shared syntax with F9!)
            rev_cfg = tr.get("reverse")
            if rev_cfg and gam_fwd > 0.0:
                rev_dict = {"detailed_balance": True} if isinstance(rev_cfg, bool) else dict(rev_cfg)
                if rev_dict.get("detailed_balance", True):
                    delta_k = float(
                        tr["delta_K"]
                        if "delta_K" in tr and tr["delta_K"] is not None
                        else (u_man.energy_offset_K - v_man.energy_offset_K)
                    )
                    x_db = delta_k / max(1.0e-4, t_k)
                    boltz = 0.0 if x_db > 700.0 else math.exp(-max(-700.0, x_db))
                    if spin_conserving and u_man.dim_spin == v_man.dim_spin:
                        gam_rev = gam_fwd * boltz
                        if gam_rev > 0.0:
                            ell_r = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                            ell_r[u0:u1, v0:v1] = math.sqrt(gam_rev) * np.eye(u_man.dim_spin, dtype=np.complex128)
                            _append_jump(ell_r, iv, iu, False, None)
                    else:
                        gam_rev_tot = gam_fwd * (float(u_man.dim_spin) / float(v_man.dim_spin)) * boltz
                        if gam_rev_tot > 0.0:
                            per_pair_r = gam_rev_tot / float(u_man.dim_spin)
                            for ib in range(v_man.dim_spin):
                                for ia in range(u_man.dim_spin):
                                    ell_r = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                                    ell_r[u0:u1, v0:v1] = math.sqrt(per_pair_r) * np.outer(
                                        vecs_u[:, ia], vecs_v[:, ib].conj()
                                    )
                                    _append_jump(ell_r, iv, iu, False, None)

        return jumps

    def _manifold_intramanifold_jump_ops(
        self,
        man: ElectronicManifold,
        h_man_MHz: np.ndarray,
        t_k: float,
    ) -> List[np.ndarray]:
        """
        Builds `SO(3)`-covariant intra-manifold relaxation jump operators `C` of shape `(d_kn, d_kn)`:
          1. Davies quantum-detailed-balance magnetic-dipole `T_1` jumps (`S_x, S_y, S_z` projected
             onto canonical spectral shells `Pi_alpha` of `h_man_MHz`, exact stationary Gibbs state),
          2. Ergodic thermal-bath Gibbs jumps (`nuclear_t1_rate_per_us`, ensuring a unique 1D thermal
             Gibbs steady state across all nuclear spin sectors even when `A_perp == 0`),
          3. Pure spin dephasing `T_2^*` (`dephasing_rate_per_us` along covariant `S_parallel`).
        """
        d_kn = man.dim_spin * self.dim_nuc
        if d_kn <= 1:
            return []

        # Resolve per-manifold or global relaxation config
        rcfg = self.relaxation_cfg
        if man.name in rcfg and isinstance(rcfg[man.name], Mapping):
            m_rel = dict(rcfg[man.name])
        elif man.role == "ground":
            m_rel = rcfg
        else:
            m_rel = {}

        t1_rate = float(m_rel.get("t1_rate_per_us", m_rel.get("gamma_1_per_us", 2.0e-4 if man.role == "ground" else 0.0)))
        nuc_t1_rate = float(
            m_rel.get(
                "nuclear_t1_rate_per_us",
                max(1.0e-6, 0.05 * t1_rate) if (t1_rate > 0.0 and self.dim_nuc > 1) else (1.0e-5 if (man.role == "ground" and t1_rate == 0.0) else 0.0),
            )
        )
        deph_rate = float(m_rel.get("dephasing_rate_per_us", m_rel.get("gamma_phi_per_us", 1.5 if man.role == "ground" else 0.0)))

        ops_out: List[np.ndarray] = []
        shells_mhz, projs, evals_mhz, evecs = _spectral_shells_and_projectors(h_man_MHz)
        beta_mhz = MHZ_TO_K / max(1.0e-4, float(t_k))

        # 1. Davies magnetic-dipole T_1 jumps across distinct spectral shells
        if t1_rate > 0.0 and man.dim_spin >= 2:
            sx, sy, sz = self._elec_spin_ops[man.name]
            eye_n = np.eye(self.dim_nuc, dtype=np.complex128)
            s_full = [np.kron(sx, eye_n), np.kron(sy, eye_n), np.kron(sz, eye_n)]
            # For S=1/2, |<+|S_x|->|^2 + |<+|S_y|->|^2 = 1/2 so W(+->-) + W(-->+) = rate_pair;
            # for S=1, W(0->+1) + W(0->-1) + W(+1->0) = 3 * rate_pair.
            t1_pref = t1_rate if man.dim_spin == 2 else (t1_rate / 3.0)
            n_sh = len(projs)
            if n_sh == 1:
                # Completely degenerate manifold (e.g. B = 0, D = 0): isotropic spin jumps
                for sa in s_full:
                    ops_out.append(math.sqrt(t1_pref) * sa)
            else:
                for g_from in range(n_sh):
                    for g_to in range(n_sh):
                        if g_from == g_to:
                            continue
                        # Energy change E_to - E_from [MHz]: positive when jumping uphill!
                        d_freq = float(shells_mhz[g_to] - shells_mhz[g_from])
                        x_b = beta_mhz * d_freq
                        # Glauber / Davies detailed-balance weight 2 / (1 + exp(beta * (E_to - E_from))):
                        # w(to<-from) / w(from<-to) == exp(-beta * (E_to - E_from))!
                        w_db = 0.0 if x_b > 700.0 else (2.0 / (1.0 + math.exp(max(-700.0, x_b))))
                        rate_pair = t1_pref * w_db
                        if rate_pair <= 1.0e-20:
                            continue
                        p_to = projs[g_to]
                        p_from = projs[g_from]
                        for sa in s_full:
                            op_jump = p_to @ sa @ p_from
                            if float(np.max(np.abs(op_jump))) > 1.0e-15:
                                ops_out.append(math.sqrt(rate_pair) * op_jump)

        # 2. Ergodic thermal-bath Gibbs jump operators L_{m<-n} = sqrt(gamma_erg * p_m^Gibbs) |m><n|
        # Note: sum_{m,n} p_m^Gibbs D[|m><n|](rho) == rho_Gibbs * Tr(rho) - rho (100% basis-independent & SO(3)-covariant!)
        eff_erg = nuc_t1_rate if self.dim_nuc > 1 else (0.05 * t1_rate if (t1_rate > 0.0 and len(projs) == 1) else 0.0)
        if t1_rate > 0.0 and man.dim_spin == 1:
            eff_erg = max(eff_erg, t1_rate)
        if eff_erg > 0.0:
            e_shift = evals_mhz - float(evals_mhz[0])
            boltz_p = np.exp(-np.minimum(700.0, beta_mhz * e_shift))
            boltz_p /= float(np.sum(boltz_p))
            for m_to in range(d_kn):
                pm = float(boltz_p[m_to])
                if pm <= 1.0e-20:
                    continue
                ket_m = evecs[:, m_to]
                for n_from in range(d_kn):
                    ops_out.append(math.sqrt(eff_erg * pm) * np.outer(ket_m, evecs[:, n_from].conj()))

        # 3. Davies omega = 0 pure dephasing T_2^*: S_a(0) = sum_alpha Pi_alpha S_a Pi_alpha
        # Commutes identically with H_0(B) so pure dephasing never induces false T = inf spin flips at tilted B!
        if deph_rate > 0.0 and man.dim_spin >= 2:
            sx, sy, sz = self._elec_spin_ops[man.name]
            eye_n = np.eye(self.dim_nuc, dtype=np.complex128)
            assert man.zfs is not None
            if abs(man.zfs.D_MHz) > 1.0e-6 or abs(man.zfs.E_MHz) > 1.0e-6:
                ax = man.axis_unit
                s_par_full = np.kron(ax[0] * sx + ax[1] * sy + ax[2] * sz, eye_n)
                s_par_zero = sum((p_sh @ s_par_full @ p_sh for p_sh in projs), np.zeros_like(s_par_full))
                ops_out.append(math.sqrt(deph_rate) * s_par_zero)
            else:
                sc_zeros = []
                tr_sum = 0.0
                for s_comp in (sx, sy, sz):
                    sc_full = np.kron(s_comp, eye_n)
                    sc_zero = sum((p_sh @ sc_full @ p_sh for p_sh in projs), np.zeros_like(sc_full))
                    sc_zeros.append(sc_zero)
                    tr_sum += float(np.real(np.trace(sc_zero.conj().T @ sc_zero)))
                sz_full = np.kron(sz, eye_n)
                tr_ref = float(np.real(np.trace(sz_full.conj().T @ sz_full)))
                norm_scale = (tr_ref / tr_sum) if tr_sum > 1.0e-15 else (1.0 / 3.0)
                for sc_zero in sc_zeros:
                    if float(np.max(np.abs(sc_zero))) > 1.0e-15:
                        ops_out.append(math.sqrt(deph_rate * norm_scale) * sc_zero)

        return ops_out

    def _assemble_full_liouvillian_and_readout(
        self,
        *,
        b_ext_T: np.ndarray,
        laser_rate_per_us: float,
        mw_rabi_MHz: float,
        mw_freq_MHz: float,
        mw_phase_rad: float,
        coil_unit: np.ndarray,
        t_k: float,
    ) -> Dict[str, Any]:
        """Builds the full-space `(dim_full^2 x dim_full^2)` RWA Liouvillian and radiative readout bras."""
        l_dim = self.dim_full * self.dim_full
        if l_dim > self.max_liouvillian_dim:
            raise SolverRefusalError(
                f"Full OpticalCycleModel Liouvillian dimension {l_dim} (Hilbert dim {self.dim_full}) exceeds "
                f"max_liouvillian_dim={self.max_liouvillian_dim}. Re-run with adiabatic_elimination=True or "
                "use cycle.to_secular_rate_engine(...) for secular population dynamics.",
                {
                    "solver": "OpticalCycleModel.full_liouvillian",
                    "eligible": False,
                    "hilbert_dim": self.dim_full,
                    "liouvillian_dim": l_dim,
                    "max_liouvillian_dim": self.max_liouvillian_dim,
                    "recommended": ["adiabatic_elimination=True", "to_secular_rate_engine"],
                },
            )

        # Assemble block-diagonal static spin-nuclear Hamiltonian H_0 [MHz], drive operator V_drive,
        # and per-manifold RWA rotating-frame projectors Pi_{k, g} with quanta q_{k, g}
        h0_full = np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
        h_rwa_full = np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
        q_projectors_full: Dict[int, np.ndarray] = {}
        intra_jumps_full: List[np.ndarray] = []

        use_rwa = float(mw_freq_MHz) > 0.0
        has_drive = abs(float(mw_rabi_MHz)) > 0.0
        phase_fac = complex(math.cos(mw_phase_rad), -math.sin(mw_phase_rad))

        for idx_k, man in enumerate(self.manifolds):
            e0, e1 = self.elec_slices[idx_k]
            s0, s1 = e0 * self.dim_nuc, e1 * self.dim_nuc
            h_k = self._manifold_spin_nuclear_hamiltonian_MHz(man, b_ext_T)
            h0_full[s0:s1, s0:s1] = h_k

            for c_intra in self._manifold_intramanifold_jump_ops(man, h_k, t_k):
                c_emb = np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
                c_emb[s0:s1, s0:s1] = c_intra
                intra_jumps_full.append(c_emb)

            if use_rwa and man.mw_drive and man.dim_spin >= 2:
                shells_k, projs_k, _, _ = _spectral_shells_and_projectors(h_k)
                q_k = _assign_rwa_shell_quanta(shells_k, mw_freq_MHz)
                q_op_k = np.zeros_like(h_k)
                for q_val, p_sh in zip(q_k, projs_k):
                    if q_val != 0:
                        q_op_k = q_op_k + float(q_val) * p_sh
                    p_emb = np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
                    p_emb[s0:s1, s0:s1] = p_sh
                    q_projectors_full[int(q_val)] = q_projectors_full.get(int(q_val), np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)) + p_emb

                h_drv_rwa_k = np.zeros_like(h_k)
                if has_drive:
                    v_drv_k = self._manifold_drive_operator(man, coil_unit)
                    for ga in range(len(projs_k)):
                        for gb in range(len(projs_k)):
                            if int(q_k[gb] - q_k[ga]) == 1:
                                blk = projs_k[gb] @ v_drv_k @ projs_k[ga]
                                h_drv_rwa_k = h_drv_rwa_k + float(mw_rabi_MHz) * (
                                    phase_fac * blk + phase_fac.conjugate() * blk.conj().T
                                )
                h_rwa_full[s0:s1, s0:s1] = (h_k - float(mw_freq_MHz) * q_op_k) + h_drv_rwa_k
            else:
                h_rwa_full[s0:s1, s0:s1] = h_k
                p_id = np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
                p_id[s0:s1, s0:s1] = np.eye(s1 - s0, dtype=np.complex128)
                q_projectors_full[0] = q_projectors_full.get(
                    0, np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
                ) + p_id

        l_mat = barthel_tfd_coherent_liouvillian(2.0 * math.pi * h_rwa_full)

        # Inter-manifold electronic jumps lifted via kron(ell, I_nuc)
        eye_n = np.eye(self.dim_nuc, dtype=np.complex128)
        inter_jumps = self._build_electronic_intermanifold_jumps(laser_rate_per_us, t_k)
        rad_op_total = np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
        rad_ops_by_ch: Dict[str, np.ndarray] = {}

        all_jumps_full: List[np.ndarray] = list(intra_jumps_full)
        for jd in inter_jumps:
            c_full = np.kron(jd["ell"], eye_n)
            all_jumps_full.append(c_full)
            if jd["is_radiative"]:
                cdc = c_full.conj().T @ c_full
                rad_op_total = rad_op_total + cdc
                ch = str(jd["emits"] or "PL")
                rad_ops_by_ch[ch] = rad_ops_by_ch.get(ch, np.zeros_like(cdc)) + cdc

        distinct_qs = sorted(q_projectors_full.keys())
        if len(distinct_qs) <= 1:
            for c_op in all_jumps_full:
                l_mat += barthel_tfd_dissipator(c_op)
        else:
            # RWA secularized GKSL jump sectors L_r^{(Delta q)} = sum_{q' - q = Delta q} Pi_{q'} L_r Pi_q
            for c_op in all_jumps_full:
                by_dq: Dict[int, np.ndarray] = {}
                for qa in distinct_qs:
                    pa = q_projectors_full[qa]
                    c_pa = c_op @ pa
                    if float(np.max(np.abs(c_pa))) <= 1.0e-16:
                        continue
                    for qb in distinct_qs:
                        blk = q_projectors_full[qb] @ c_pa
                        if float(np.max(np.abs(blk))) > 1.0e-16:
                            dq = qb - qa
                            by_dq[dq] = by_dq.get(dq, np.zeros_like(c_op)) + blk
                for c_dq in by_dq.values():
                    l_mat += barthel_tfd_dissipator(c_dq)

        trace_bra = np.eye(self.dim_full, dtype=np.complex128).reshape(-1)
        # Note: Tr(M @ rho) = sum_{i,j} M_{ji} rho_{ij} = (M.T).reshape(-1) . rho.reshape(-1)!
        pl_bra = rad_op_total.T.reshape(-1)
        pl_bras_by_ch = {ch: op.T.reshape(-1) for ch, op in rad_ops_by_ch.items()}
        return {
            "liouvillian": l_mat,
            "trace_bra": trace_bra,
            "pl_bra": pl_bra,
            "pl_bras_by_channel": pl_bras_by_ch,
            "dim_hilbert": self.dim_full,
        }

    def _assemble_adiabatic_eliminated_liouvillian_and_readout(
        self,
        *,
        b_ext_T: np.ndarray,
        laser_rate_per_us: float,
        mw_rabi_MHz: float,
        mw_freq_MHz: float,
        mw_phase_rad: float,
        coil_unit: np.ndarray,
        t_k: float,
    ) -> Dict[str, Any]:
        """
        Eliminates fast excited & metastable electronic manifolds (`role != 'ground'`) via electronic
        Schur-complement adiabatic elimination (`adiabatic_eliminate_rate_generator` on the tiny
        `d_Q^2 x d_Q^2` electronic superoperator lifted via `kron(..., I_{nuc^2})`), NEVER allocating
        the full `(d_elec * d_nuc)^2` Liouvillian (e.g. reducing `V_B^- + 3 x 14N` from `35,721` to `6,561`).
        """
        g_man = self.ground_manifold
        ig = self.manifold_index[g_man.name]
        dim_p_elec = g_man.dim_spin
        dim_p_full = dim_p_elec * self.dim_nuc
        l_dim_red = dim_p_full * dim_p_full
        if l_dim_red > self.max_liouvillian_dim:
            raise SolverRefusalError(
                f"Adiabatically eliminated Liouvillian dimension {l_dim_red} (ground Hilbert dim {dim_p_full}) "
                f"still exceeds max_liouvillian_dim={self.max_liouvillian_dim}.",
                {
                    "solver": "OpticalCycleModel.adiabatic_elimination",
                    "eligible": False,
                    "hilbert_dim": dim_p_full,
                    "liouvillian_dim": l_dim_red,
                    "max_liouvillian_dim": self.max_liouvillian_dim,
                },
            )

        q_man_indices = [i for i in range(len(self.manifolds)) if i != ig]
        if not q_man_indices:
            return self._assemble_full_liouvillian_and_readout(
                b_ext_T=b_ext_T,
                laser_rate_per_us=laser_rate_per_us,
                mw_rabi_MHz=mw_rabi_MHz,
                mw_freq_MHz=mw_freq_MHz,
                mw_phase_rad=mw_phase_rad,
                coil_unit=coil_unit,
                t_k=t_k,
            )

        # 1. Build pure-electronic optical + fast-internal Liouvillian on H_elec (tiny dim_elec^2 <= ~144!)
        h_elec_fast = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
        for iq in q_man_indices:
            mq = self.manifolds[iq]
            q0, q1 = self.elec_slices[iq]
            h_q_elec = self._manifold_electronic_hamiltonian_MHz(mq, b_ext_T)
            h_elec_fast[q0:q1, q0:q1] = h_q_elec
        l_elec = barthel_tfd_coherent_liouvillian(2.0 * math.pi * h_elec_fast)

        # Retain intra-manifold relaxation (T_1, dephasing) inside eliminated excited/metastable manifolds
        for iq in q_man_indices:
            mq = self.manifolds[iq]
            if mq.name in self.relaxation_cfg and isinstance(self.relaxation_cfg[mq.name], Mapping):
                q0, q1 = self.elec_slices[iq]
                h_q_elec = h_elec_fast[q0:q1, q0:q1]
                m_rel_q = dict(self.relaxation_cfg[mq.name])
                t1_q = float(m_rel_q.get("t1_rate_per_us", m_rel_q.get("gamma_1_per_us", 0.0)))
                deph_q = float(m_rel_q.get("dephasing_rate_per_us", m_rel_q.get("gamma_phi_per_us", 0.0)))
                if (t1_q > 0.0 or deph_q > 0.0) and mq.dim_spin >= 2:
                    sh_q, pr_q, _, _ = _spectral_shells_and_projectors(h_q_elec)
                    beta_q = MHZ_TO_K / max(1.0e-4, float(t_k))
                    sx_q, sy_q, sz_q = self._elec_spin_ops[mq.name]
                    if t1_q > 0.0:
                        t1_pref_q = t1_q if mq.dim_spin == 2 else (t1_q / 3.0)
                        if len(pr_q) == 1:
                            for sa_q in (sx_q, sy_q, sz_q):
                                c_emb = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                                c_emb[q0:q1, q0:q1] = math.sqrt(t1_pref_q) * sa_q
                                l_elec += barthel_tfd_dissipator(c_emb)
                        else:
                            for gf in range(len(pr_q)):
                                for gt in range(len(pr_q)):
                                    if gf == gt:
                                        continue
                                    xb_q = beta_q * float(sh_q[gt] - sh_q[gf])
                                    w_db_q = 0.0 if xb_q > 700.0 else (2.0 / (1.0 + math.exp(max(-700.0, xb_q))))
                                    rp_q = t1_pref_q * w_db_q
                                    if rp_q <= 1.0e-20:
                                        continue
                                    for sa_q in (sx_q, sy_q, sz_q):
                                        op_j = pr_q[gt] @ sa_q @ pr_q[gf]
                                        if float(np.max(np.abs(op_j))) > 1.0e-15:
                                            c_emb = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                                            c_emb[q0:q1, q0:q1] = math.sqrt(rp_q) * op_j
                                            l_elec += barthel_tfd_dissipator(c_emb)
                    if deph_q > 0.0:
                        ax_q = mq.axis_unit
                        sp_q = ax_q[0] * sx_q + ax_q[1] * sy_q + ax_q[2] * sz_q
                        sp_zero = sum((p_s @ sp_q @ p_s for p_s in pr_q), np.zeros_like(sp_q))
                        if float(np.max(np.abs(sp_zero))) > 1.0e-15:
                            c_emb = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
                            c_emb[q0:q1, q0:q1] = math.sqrt(deph_q) * sp_zero
                            l_elec += barthel_tfd_dissipator(c_emb)

        inter_jumps = self._build_electronic_intermanifold_jumps(laser_rate_per_us, t_k)
        rad_op_elec_tot = np.zeros((self.dim_elec, self.dim_elec), dtype=np.complex128)
        rad_ops_elec_ch: Dict[str, np.ndarray] = {}
        for jd in inter_jumps:
            ell = jd["ell"]
            l_elec += barthel_tfd_dissipator(ell)
            if jd["is_radiative"]:
                cdc = ell.conj().T @ ell
                rad_op_elec_tot += cdc
                ch = str(jd["emits"] or "PL")
                rad_ops_elec_ch[ch] = rad_ops_elec_ch.get(ch, np.zeros_like(cdc)) + cdc

        # Partition electronic Liouvillian indices into P = (ground x ground) and Q = (fast x fast)
        p0, p1 = self.elec_slices[ig]
        idx_pp: List[int] = [r * self.dim_elec + c for r in range(p0, p1) for c in range(p0, p1)]
        q_elec_states: List[int] = []
        for iq in q_man_indices:
            q0, q1 = self.elec_slices[iq]
            q_elec_states.extend(range(q0, q1))
        idx_qq: List[int] = [r * self.dim_elec + c for r in q_elec_states for c in q_elec_states]

        l_sub = l_elec[np.ix_(idx_pp + idx_qq, idx_pp + idx_qq)]
        n_pp = len(idx_pp)
        n_qq = len(idx_qq)
        ae = adiabatic_eliminate_rate_generator(
            l_sub,
            keep_indices=list(range(n_pp)),
            eliminate_indices=list(range(n_pp, n_pp + n_qq)),
        )
        l_opt_pp_elec = ae["generator_eff"]  # shape (d_P^2, d_P^2)
        r_qp_elec = ae["reconstruction_Q_from_P"]  # shape (d_Q^2, d_P^2): vec(rho_QQ) = R_QP @ vec(rho_PP)

        # Lift electronic effective optical superoperator L_opt_pp_elec to (H_P x H_nuc)^2!
        # Careful tensor-permutation bookkeeping:
        # Full P-space row-major index is ((e_r, n_r), (e_c, n_c)), whereas kron(L_elec, I_{nuc^2})
        # is indexed by ((e_r, e_c), (n_r, n_c))! Reshape & transpose axes (0, 2, 1, 3) -> exact!
        if self.dim_nuc == 1:
            l_opt_full_pp = l_opt_pp_elec
        else:
            eye_n2 = np.eye(self.dim_nuc * self.dim_nuc, dtype=np.complex128)
            l_4d = l_opt_pp_elec.reshape(dim_p_elec, dim_p_elec, dim_p_elec, dim_p_elec)
            en_2d = eye_n2.reshape(self.dim_nuc, self.dim_nuc, self.dim_nuc, self.dim_nuc)
            # L_lift[(e_r, n_r, e_c, n_c), (e_r', n_r', e_c', n_c')] = L_elec[e_r, e_c, e_r', e_c'] * delta_{n_r, n_r'} * delta_{n_c, n_c'}
            l_opt_full_pp = np.einsum("abcd,ijkl->aibjckdl", l_4d, en_2d).reshape(l_dim_red, l_dim_red)

        # Reconstruct total trace constraint Tr(rho_P) + Tr(rho_Q) == 1 and radiative PL functional on vec(rho_P)!
        tr_q_elec = np.array(
            [1.0 if r == c else 0.0 for r in q_elec_states for c in q_elec_states],
            dtype=np.complex128,
        )
        tr_p_elec = np.eye(dim_p_elec, dtype=np.complex128).reshape(-1) + (tr_q_elec @ r_qp_elec)
        tr_nuc_vec = np.eye(self.dim_nuc, dtype=np.complex128).reshape(-1)
        # Convert (e_r, e_c) x (n_r, n_c) bra to ((e_r, n_r), (e_c, n_c)) row-major bra:
        trace_bra_red = np.einsum(
            "ab,ij->aibj",
            tr_p_elec.reshape(dim_p_elec, dim_p_elec),
            tr_nuc_vec.reshape(self.dim_nuc, self.dim_nuc),
        ).reshape(-1)

        def _pullback_elec_observable(op_elec: np.ndarray) -> np.ndarray:
            bra_p0 = op_elec[p0:p1, p0:p1].T.reshape(-1)
            bra_q0 = np.array(
                [op_elec[c, r] for r in q_elec_states for c in q_elec_states],
                dtype=np.complex128,
            )
            bra_p_eff = bra_p0 + (bra_q0 @ r_qp_elec)
            return np.einsum(
                "ab,ij->aibj",
                bra_p_eff.reshape(dim_p_elec, dim_p_elec),
                tr_nuc_vec.reshape(self.dim_nuc, self.dim_nuc),
            ).reshape(-1)

        pl_bra_red = _pullback_elec_observable(rad_op_elec_tot)
        pl_bras_ch_red = {ch: _pullback_elec_observable(op) for ch, op in rad_ops_elec_ch.items()}

        # 2. Ground-manifold coherent RWA Hamiltonian + intra-manifold T_1 / T_2^*
        h_g = self._manifold_spin_nuclear_hamiltonian_MHz(g_man, b_ext_T)
        use_rwa = float(mw_freq_MHz) > 0.0
        has_drive = abs(float(mw_rabi_MHz)) > 0.0
        phase_fac = complex(math.cos(mw_phase_rad), -math.sin(mw_phase_rad))
        q_projs_g: Dict[int, np.ndarray] = {}

        if use_rwa and g_man.mw_drive and g_man.dim_spin >= 2:
            shells_g, projs_g, _, _ = _spectral_shells_and_projectors(h_g)
            q_g = _assign_rwa_shell_quanta(shells_g, mw_freq_MHz)
            q_op_g = np.zeros_like(h_g)
            for qv, p_sh in zip(q_g, projs_g):
                if qv != 0:
                    q_op_g = q_op_g + float(qv) * p_sh
                q_projs_g[int(qv)] = q_projs_g.get(int(qv), np.zeros_like(h_g)) + p_sh
            h_drv_g = np.zeros_like(h_g)
            if has_drive:
                v_drv_g = self._manifold_drive_operator(g_man, coil_unit)
                for ga in range(len(projs_g)):
                    for gb in range(len(projs_g)):
                        if int(q_g[gb] - q_g[ga]) == 1:
                            blk = projs_g[gb] @ v_drv_g @ projs_g[ga]
                            h_drv_g = h_drv_g + float(mw_rabi_MHz) * (
                                phase_fac * blk + phase_fac.conjugate() * blk.conj().T
                            )
            h_rwa_g = (h_g - float(mw_freq_MHz) * q_op_g) + h_drv_g
        else:
            h_rwa_g = h_g

        l_red = barthel_tfd_coherent_liouvillian(2.0 * math.pi * h_rwa_g)

        # Secularize l_opt_full_pp and intra-manifold jumps across distinct_qs if use_rwa
        distinct_qs = sorted(q_projs_g.keys())
        intra_g = self._manifold_intramanifold_jump_ops(g_man, h_g, t_k)
        if len(distinct_qs) <= 1:
            l_red += l_opt_full_pp
            for c_op in intra_g:
                l_red += barthel_tfd_dissipator(c_op)
        else:
            # Secular projection of effective optical superoperator: sum_q (Pi_q x Pi_q^*) L_opt (Pi_q x Pi_q^*)?
            # Careful! Optical pumping + ISC resets |q=1> -> |q=0>, which in TFD superoperator space is
            # sum_{qa, qb} (Pi_{qb} x Pi_{qb}^*) L_opt (Pi_{qa} x Pi_{qa}^*) (diagonal density-block map
            # plus coherence damping sum_{qa != qa'} 0.5 * ...)! Even better: project input & output
            # superoperator sectors with equal Delta q == (qb_ket - qb_bra) - (qa_ket - qa_bra) == 0!
            sec_projs_super: Dict[int, np.ndarray] = {}
            for qa in distinct_qs:
                pa = q_projs_g[qa]
                for qb in distinct_qs:
                    dq = qa - qb
                    p_sup = np.kron(pa, q_projs_g[qb].conj())
                    sec_projs_super[dq] = sec_projs_super.get(
                        dq, np.zeros((l_dim_red, l_dim_red), dtype=np.complex128)
                    ) + p_sup
            for p_sup in sec_projs_super.values():
                l_red += p_sup @ l_opt_full_pp @ p_sup

            for c_op in intra_g:
                by_dq: Dict[int, np.ndarray] = {}
                for qa in distinct_qs:
                    c_pa = c_op @ q_projs_g[qa]
                    if float(np.max(np.abs(c_pa))) <= 1.0e-16:
                        continue
                    for qb in distinct_qs:
                        blk = q_projs_g[qb] @ c_pa
                        if float(np.max(np.abs(blk))) > 1.0e-16:
                            by_dq[qb - qa] = by_dq.get(qb - qa, np.zeros_like(c_op)) + blk
                for c_dq in by_dq.values():
                    l_red += barthel_tfd_dissipator(c_dq)

        return {
            "liouvillian": l_red,
            "trace_bra": trace_bra_red,
            "pl_bra": pl_bra_red,
            "pl_bras_by_channel": pl_bras_ch_red,
            "dim_hilbert": dim_p_full,
            "r_qp_elec": r_qp_elec,
            "q_elec_states": q_elec_states,
        }

    def solve_cw_steady_state(
        self,
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        laser_rate_per_us: float = 1.0,
        mw_rabi_MHz: float = 0.0,
        mw_freq_MHz: float = 0.0,
        mw_phase_rad: float = 0.0,
        coil_direction: Sequence[float] | None = None,
        adiabatic_elimination: bool = False,
        temperature_K: float | None = None,
    ) -> Dict[str, Any]:
        """
        Solves the exact single-point steady-state density matrix `rho_ss` (`L |rho_ss>> = 0`,
        `Tr(rho_ss) = 1`), radiative fluorescence rate `pl_rate_per_us`, ground spin polarization,
        and density-matrix CPTP diagnostics (Hermiticity, PSD minimum eigenvalue, trace error).
        """
        be = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
        t_k = float(self.temperature_K if temperature_K is None else temperature_K)
        if coil_direction is not None:
            cv = np.asarray(coil_direction, dtype=np.float64).reshape(3)
            cn = float(np.linalg.norm(cv))
            if cn <= 1.0e-15:
                raise ValueError("coil_direction must be non-zero.")
            u_coil = cv / cn
        else:
            u_coil = self._covariant_default_coil_directions(be)[0]

        asm = (
            self._assemble_adiabatic_eliminated_liouvillian_and_readout(
                b_ext_T=be,
                laser_rate_per_us=laser_rate_per_us,
                mw_rabi_MHz=mw_rabi_MHz,
                mw_freq_MHz=mw_freq_MHz,
                mw_phase_rad=mw_phase_rad,
                coil_unit=u_coil,
                t_k=t_k,
            )
            if adiabatic_elimination
            else self._assemble_full_liouvillian_and_readout(
                b_ext_T=be,
                laser_rate_per_us=laser_rate_per_us,
                mw_rabi_MHz=mw_rabi_MHz,
                mw_freq_MHz=mw_freq_MHz,
                mw_phase_rad=mw_phase_rad,
                coil_unit=u_coil,
                t_k=t_k,
            )
        )

        d_h = int(asm["dim_hilbert"])
        cw_warnings: List[str] = []
        cw_approx: List[str] = ["markovian_gksl_lindblad"]
        if adiabatic_elimination:
            cw_approx.append("electronic_schur_adiabatic_elimination")
            has_exc_hf = bool(self.nuclei) and any(
                float(np.max(np.abs(m.hyperfine_for_nucleus(idx_n, nc)))) > 1.0e-12
                for m in self.manifolds
                if m.role != "ground"
                for idx_n, nc in enumerate(self.nuclei)
            )
            if has_exc_hf:
                msg_hf = (
                    "adiabatic_elimination=True omits excited-state hyperfine couplings "
                    "(e.g. ESLAC nuclear polarization); set adiabatic_elimination=False for exact excited-state hyperfine physics."
                )
                cw_warnings.append(msg_hf)
                cw_approx.append("excited_state_hyperfine_omitted")
                warnings.warn(msg_hf, UserWarning, stacklevel=2)

        l_mat = asm["liouvillian"]
        if l_mat.shape[0] >= 2 and l_mat.shape[0] <= 400:
            sv_l = np.linalg.svd(l_mat, compute_uv=False)
            if float(sv_l[-2]) <= 1.0e-11 * max(1.0, float(sv_l[0])):
                msg_nu_l = (
                    "non_unique_steady_state: Liouvillian has nullspace dimension >= 2 "
                    "(disconnected or spin-conserving blocks with zero spin relaxation); "
                    "steady-state density matrix depends on initial conditions."
                )
                cw_warnings.append(msg_nu_l)
                warnings.warn(msg_nu_l, UserWarning, stacklevel=2)

        rho_vec = _solve_liouvillian_steady_state(l_mat, asm["trace_bra"])
        rho_raw = rho_vec.reshape(d_h, d_h)
        raw_herm_res = float(np.max(np.abs(rho_raw - rho_raw.conj().T)))
        rho_herm = 0.5 * (rho_raw + rho_raw.conj().T)
        herm_err = raw_herm_res
        liouv_res = float(np.max(np.abs(asm["liouvillian"] @ rho_herm.reshape(-1))))
        tr_tot_err = abs(float(np.real(np.dot(asm["trace_bra"], rho_herm.reshape(-1)))) - 1.0)
        eig_rho = np.linalg.eigvalsh(rho_herm)
        min_eig = float(np.min(eig_rho))

        pl_val = max(0.0, float(np.real(np.dot(asm["pl_bra"], rho_herm.reshape(-1)))))
        pl_by_ch = {
            ch: max(0.0, float(np.real(np.dot(bra, rho_herm.reshape(-1)))))
            for ch, bra in asm["pl_bras_by_channel"].items()
        }

        # Extract ground-manifold sublevel & eigenstate populations
        g_man = self.ground_manifold
        ig = self.manifold_index[g_man.name]
        if adiabatic_elimination:
            rho_g_full = rho_herm
        else:
            e0, e1 = self.elec_slices[ig]
            s0, s1 = e0 * self.dim_nuc, e1 * self.dim_nuc
            rho_g_full = rho_herm[s0:s1, s0:s1]

        tr_g = float(np.real(np.trace(rho_g_full)))
        rho_g_norm = (rho_g_full / tr_g) if tr_g > 1.0e-15 else rho_g_full
        # Partial trace over nuclear spins -> (d_g x d_g) electronic ground density matrix
        rho_g_4d = rho_g_norm.reshape(g_man.dim_spin, self.dim_nuc, g_man.dim_spin, self.dim_nuc)
        rho_g_elec = np.einsum("aibi->ab", rho_g_4d)
        ms_vals, vecs_ms = self._axis_sublevel_vectors(g_man)
        ms_pops = np.array(
            [max(0.0, float(np.real(vecs_ms[:, i].conj() @ rho_g_elec @ vecs_ms[:, i]))) for i in range(g_man.dim_spin)],
            dtype=np.float64,
        )
        h_g = self._manifold_spin_nuclear_hamiltonian_MHz(g_man, be)
        _, evecs_g = np.linalg.eigh(h_g)
        eig_pops_g = np.maximum(0.0, np.real(np.einsum("in,ij,jn->n", evecs_g.conj(), rho_g_norm, evecs_g)))

        if g_man.dim_spin >= 2 and tr_g > 1.0e-12:
            pol = max(0.0, float(g_man.dim_spin * np.max(ms_pops) - 1.0) / float(g_man.dim_spin - 1))
        else:
            pol = 0.0

        return {
            "rho": rho_herm,
            "pl_rate_per_us": pl_val,
            "pl_by_channel_per_us": pl_by_ch,
            "ground_population_total": tr_g,
            "ground_ms_labels": ms_vals,
            "ground_ms_populations": ms_pops,
            "ground_eigen_populations": eig_pops_g,
            "steady_state_polarization": pol,
            "hermiticity_error": herm_err,
            "raw_solver_hermiticity_residual": raw_herm_res,
            "liouvillian_residual": liouv_res,
            "min_eigenvalue": min_eig,
            "trace_error": tr_tot_err,
            "hilbert_dim": d_h,
            "warnings": cw_warnings,
            "approximations_used": cw_approx,
            "liouvillian_dim": d_h * d_h,
        }

    def cw_spectrum(
        self,
        freqs_MHz: Sequence[float] | np.ndarray,
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        laser_rate_per_us: float = 1.0,
        mw_rabi_MHz: float = 0.25,
        coil_direction: Sequence[float] | None = None,
        adiabatic_elimination: bool = False,
        temperature_K: float | None = None,
    ) -> Dict[str, Any]:
        """
        Computes the steady-state CW ODMR contrast spectrum `C(omega) = (I_off - I_on(omega)) / I_off`
        across `freqs_MHz`, returning fluorescence on/off rates, FWHM linewidth, steady-state spin
        polarization, CPTP density-matrix diagnostics, and an explicit record of approximations used.
        """
        f_grid = np.asarray(freqs_MHz, dtype=np.float64).reshape(-1)
        be = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
        t_k = float(self.temperature_K if temperature_K is None else temperature_K)

        if coil_direction is not None:
            cv = np.asarray(coil_direction, dtype=np.float64).reshape(3)
            cn = float(np.linalg.norm(cv))
            if cn <= 1.0e-15:
                raise ValueError("coil_direction must be non-zero.")
            coil_dirs = [cv / cn]
            used_coil_avg = False
        else:
            coil_dirs = self._covariant_default_coil_directions(be)
            used_coil_avg = len(coil_dirs) > 1

        # 1. Microwave-off steady state (exact reference I_off & polarization)
        st_off = self.solve_cw_steady_state(
            b_ext_T=be,
            laser_rate_per_us=laser_rate_per_us,
            mw_rabi_MHz=0.0,
            mw_freq_MHz=0.0,
            coil_direction=coil_dirs[0],
            adiabatic_elimination=adiabatic_elimination,
            temperature_K=t_k,
        )
        pl_off = float(st_off["pl_rate_per_us"])
        max_herm_err = float(st_off["hermiticity_error"])
        min_eig_all = float(st_off["min_eigenvalue"])
        max_tr_err = float(st_off["trace_error"])

        if abs(float(mw_rabi_MHz)) <= 1.0e-15 or pl_off <= 1.0e-30:
            pl_on = np.full_like(f_grid, pl_off, dtype=np.float64)
            contrast = np.zeros_like(f_grid, dtype=np.float64)
            fwhm_dom, fwhm_all = None, []
        else:
            pl_on = np.zeros_like(f_grid, dtype=np.float64)
            wt_c = 1.0 / float(len(coil_dirs))

            # Precompute driven-manifold spectral shells once for fast RWA sector caching across f_grid
            if adiabatic_elimination:
                g_man = self.ground_manifold
                d_tot = g_man.dim_spin * self.dim_nuc
                h_g = self._manifold_spin_nuclear_hamiltonian_MHz(g_man, be)
                sh_g, pr_g, _, _ = _spectral_shells_and_projectors(h_g)
                driven_shells = [(sh_g, pr_g, 0, d_tot)] if (g_man.mw_drive and g_man.dim_spin >= 2) else []
            else:
                d_tot = self.dim_full
                driven_shells = []
                for idx_k, man in enumerate(self.manifolds):
                    if man.mw_drive and man.dim_spin >= 2:
                        e0, e1 = self.elec_slices[idx_k]
                        s0, s1 = e0 * self.dim_nuc, e1 * self.dim_nuc
                        h_k = self._manifold_spin_nuclear_hamiltonian_MHz(man, be)
                        sh_k, pr_k, _, _ = _spectral_shells_and_projectors(h_k)
                        driven_shells.append((sh_k, pr_k, s0, s1))

            for u_c in coil_dirs:
                sector_cache: Dict[Tuple[Tuple[int, ...], ...], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = {}
                for idx_f, fq_raw in enumerate(f_grid):
                    fq = float(fq_raw)
                    if fq > 0.0 and driven_shells:
                        q_vecs = [_assign_rwa_shell_quanta(sh_k, fq) for sh_k, _, _, _ in driven_shells]
                        q_sig = tuple(tuple(int(x) for x in qv) for qv in q_vecs)
                    else:
                        q_vecs = []
                        q_sig = ()

                    if q_sig not in sector_cache:
                        asm_ref = (
                            self._assemble_adiabatic_eliminated_liouvillian_and_readout(
                                b_ext_T=be,
                                laser_rate_per_us=laser_rate_per_us,
                                mw_rabi_MHz=mw_rabi_MHz,
                                mw_freq_MHz=fq,
                                mw_phase_rad=0.0,
                                coil_unit=u_c,
                                t_k=t_k,
                            )
                            if adiabatic_elimination
                            else self._assemble_full_liouvillian_and_readout(
                                b_ext_T=be,
                                laser_rate_per_us=laser_rate_per_us,
                                mw_rabi_MHz=mw_rabi_MHz,
                                mw_freq_MHz=fq,
                                mw_phase_rad=0.0,
                                coil_unit=u_c,
                                t_k=t_k,
                            )
                        )
                        q_op_tot = np.zeros((d_tot, d_tot), dtype=np.complex128)
                        for qv, (_, pr_k, s0, s1) in zip(q_vecs, driven_shells):
                            for q_int, p_sh in zip(qv, pr_k):
                                if q_int != 0:
                                    q_op_tot[s0:s1, s0:s1] += float(q_int) * p_sh
                        l_detune_unit = barthel_tfd_coherent_liouvillian(2.0 * math.pi * q_op_tot)
                        l_base0 = asm_ref["liouvillian"] + fq * l_detune_unit
                        sector_cache[q_sig] = (
                            l_base0,
                            l_detune_unit,
                            asm_ref["trace_bra"],
                            asm_ref["pl_bra"],
                            int(asm_ref["dim_hilbert"]),
                        )

                    l_base0, l_det_u, tr_bra, pl_bra, d_h = sector_cache[q_sig]
                    l_cur = l_base0 - fq * l_det_u
                    rho_vec = _solve_liouvillian_steady_state(l_cur, tr_bra)
                    rho_raw = rho_vec.reshape(d_h, d_h)
                    rho_herm = 0.5 * (rho_raw + rho_raw.conj().T)
                    pl_pt = max(0.0, float(np.real(np.dot(pl_bra, rho_herm.reshape(-1)))))
                    pl_on[idx_f] += wt_c * pl_pt
                    max_herm_err = max(max_herm_err, float(np.max(np.abs(rho_herm - rho_herm.conj().T))))
                    min_eig_all = min(min_eig_all, float(np.min(np.linalg.eigvalsh(rho_herm))))
                    max_tr_err = max(max_tr_err, abs(float(np.real(np.dot(tr_bra, rho_herm.reshape(-1)))) - 1.0))

            contrast = (pl_off - pl_on) / pl_off
            fwhm_dom, fwhm_all = _estimate_peak_fwhm_MHz(f_grid, contrast)

        approx_list: List[str] = ["markovian_gksl_lindblad"]
        if abs(float(mw_rabi_MHz)) > 1.0e-15:
            approx_list.append("canonical_projector_eigenbasis_rwa")
        if adiabatic_elimination:
            approx_list.append("electronic_schur_adiabatic_elimination")
            has_exc_hf_cw = bool(self.nuclei) and any(
                float(np.max(np.abs(m.hyperfine_for_nucleus(idx_n, nc)))) > 1.0e-12
                for m in self.manifolds
                if m.role != "ground"
                for idx_n, nc in enumerate(self.nuclei)
            )
            if has_exc_hf_cw:
                approx_list.append("excited_state_hyperfine_omitted")
        if used_coil_avg:
            approx_list.append(
                "transverse_2axis_coil_average" if len(coil_dirs) == 2 else "isotropic_3axis_pas_coil_average"
            )

        return {
            "freqs_MHz": f_grid,
            "freqs_GHz": f_grid * 1.0e-3,
            "contrast": contrast,
            "pl_on": pl_on,
            "pl_off": pl_off,
            "pl_by_channel_off": st_off["pl_by_channel_per_us"],
            "fwhm_MHz": fwhm_dom,
            "peak_fwhms_MHz": fwhm_all,
            "steady_state_polarization": float(st_off["steady_state_polarization"]),
            "ground_ms_labels": st_off["ground_ms_labels"],
            "ground_ms_populations": st_off["ground_ms_populations"],
            "ground_eigen_populations": st_off["ground_eigen_populations"],
            "steady_state_rho_off": st_off["rho"],
            "density_matrix_diagnostics": {
                "max_hermiticity_error": max_herm_err,
                "min_eigenvalue": min_eig_all,
                "max_trace_error": max_tr_err,
            },
            "approximations_used": approx_list,
            "hilbert_dim": int(st_off["hilbert_dim"]),
            "liouvillian_dim": int(st_off["liouvillian_dim"]),
            "sources": {k: v.to_dict() for k, v in self.sources.items()},
        }

    def segment_propagator(
        self,
        *,
        duration_us: float,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        laser_rate_per_us: float = 0.0,
        mw_rabi_MHz: float = 0.0,
        mw_freq_MHz: float = 0.0,
        mw_phase_rad: float = 0.0,
        coil_direction: Sequence[float] = (1.0, 0.0, 0.0),
        adiabatic_elimination: bool = False,
        temperature_K: float | None = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Computes and caches the piecewise-constant Liouvillian propagator `exp(L * duration_us)`
        via cached spectral eigendecomposition `V diag(exp(lambda * dt)) V^{-1}` (with Higham Padé
        `matrix_expm` fallback when `V` is ill-conditioned), enabling zero-ODE pulsed simulations (F16).
        """
        dt = float(duration_us)
        if dt < 0.0:
            raise ValueError(f"Segment duration_us must be non-negative, got {dt}.")
        be = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
        cv = np.asarray(coil_direction, dtype=np.float64).reshape(3)
        u_c = cv / float(np.linalg.norm(cv))
        t_k = float(self.temperature_K if temperature_K is None else temperature_K)

        gen_key = (
            tuple(np.round(be, 10)),
            round(float(laser_rate_per_us), 10),
            round(float(mw_rabi_MHz), 10),
            round(float(mw_freq_MHz), 10),
            round(float(mw_phase_rad), 10),
            tuple(np.round(u_c, 10)),
            bool(adiabatic_elimination),
            round(t_k, 8),
        )
        prop_key = (*gen_key, round(dt, 12))

        if gen_key not in self._eig_cache:
            asm = (
                self._assemble_adiabatic_eliminated_liouvillian_and_readout(
                    b_ext_T=be,
                    laser_rate_per_us=laser_rate_per_us,
                    mw_rabi_MHz=mw_rabi_MHz,
                    mw_freq_MHz=mw_freq_MHz,
                    mw_phase_rad=mw_phase_rad,
                    coil_unit=u_c,
                    t_k=t_k,
                )
                if adiabatic_elimination
                else self._assemble_full_liouvillian_and_readout(
                    b_ext_T=be,
                    laser_rate_per_us=laser_rate_per_us,
                    mw_rabi_MHz=mw_rabi_MHz,
                    mw_freq_MHz=mw_freq_MHz,
                    mw_phase_rad=mw_phase_rad,
                    coil_unit=u_c,
                    t_k=t_k,
                )
            )
            l_mat = asm["liouvillian"]
            eigvals, vr = np.linalg.eig(l_mat)
            cond_v = float(np.linalg.cond(vr)) if l_mat.shape[0] > 0 else 1.0
            self._eig_cache[gen_key] = {
                "asm": asm,
                "eigvals": eigvals if cond_v < 1.0e6 else None,
                "vr": vr if cond_v < 1.0e6 else None,
            }

        cached = self._eig_cache[gen_key]
        asm = cached["asm"]
        if prop_key not in self._propagator_cache:
            if dt == 0.0:
                prop = np.eye(asm["liouvillian"].shape[0], dtype=np.complex128)
            elif cached["vr"] is not None:
                vr = cached["vr"]
                exp_d = np.exp(cached["eigvals"] * dt)
                # Solve V^T X^T = (V diag(exp_d))^T => P = V diag(exp_d) V^{-1} without explicit matrix inv!
                prop = np.linalg.solve(vr.T, (vr * exp_d[None, :]).T).T
            else:
                prop = matrix_expm(asm["liouvillian"] * dt)
            self._propagator_cache[prop_key] = prop

        return self._propagator_cache[prop_key], asm

    def propagate_pulse_sequence(
        self,
        segments: Sequence[Mapping[str, Any]],
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        coil_direction: Sequence[float] = (1.0, 0.0, 0.0),
        initial_rho: np.ndarray | None = None,
        init_laser_rate_per_us: float = 1.0,
        adiabatic_elimination: bool = False,
        temperature_K: float | None = None,
    ) -> Dict[str, Any]:
        """
        Propagates `rho` across a sequence of piecewise-constant laser / MW / free-evolution /
        readout segments using cached `exp(L * dt)` propagators, integrating radiative photon counts
        over segments tagged `readout=True`.
        """
        t_k = float(self.temperature_K if temperature_K is None else temperature_K)
        if adiabatic_elimination and len(self.manifolds) > 1:
            raise SolverRefusalError(
                "Adiabatic elimination of excited/metastable electronic manifolds is not valid for "
                "time-dependent pulsed sequences (laser switching violates quasi-steady-state trace conservation). "
                "Re-run propagate_pulse_sequence with adiabatic_elimination=False.",
                {
                    "solver": "OpticalCycleModel.propagate_pulse_sequence",
                    "eligible": False,
                    "adiabatic_elimination": True,
                },
            )
        if initial_rho is None:
            st0 = self.solve_cw_steady_state(
                b_ext_T=b_ext_T,
                laser_rate_per_us=init_laser_rate_per_us,
                mw_rabi_MHz=0.0,
                coil_direction=coil_direction,
                adiabatic_elimination=adiabatic_elimination,
                temperature_K=t_k,
            )
            rho_cur = st0["rho"].reshape(-1)
            d_h = int(st0["hilbert_dim"])
        else:
            r0 = np.asarray(initial_rho, dtype=np.complex128)
            d_h = r0.shape[0]
            rho_cur = r0.reshape(-1)

        readout_photons = 0.0
        segment_records: List[Dict[str, Any]] = []
        for seg in segments:
            dt = float(seg.get("duration_us", 0.0))
            las = float(seg.get("laser_rate_per_us", 0.0))
            mw_rabi = float(seg.get("mw_rabi_MHz", 0.0))
            mw_freq = float(seg.get("mw_freq_MHz", 0.0))
            mw_phase = float(seg.get("mw_phase_rad", 0.0))
            is_ro = bool(seg.get("readout", False))

            if is_ro and dt > 0.0:
                if "readout_substeps" in seg and seg["readout_substeps"] is not None:
                    n_sub = max(4, int(seg["readout_substeps"]))
                    dt_sub = dt / float(n_sub)
                    prop_sub, asm_s = self.segment_propagator(
                        duration_us=dt_sub,
                        b_ext_T=b_ext_T,
                        laser_rate_per_us=las,
                        mw_rabi_MHz=mw_rabi,
                        mw_freq_MHz=mw_freq,
                        mw_phase_rad=mw_phase,
                        coil_direction=coil_direction,
                        adiabatic_elimination=adiabatic_elimination,
                        temperature_K=t_k,
                    )
                    pl_bra = asm_s["pl_bra"]
                    p_prev = max(0.0, float(np.real(np.dot(pl_bra, rho_cur))))
                    seg_counts = 0.0
                    for _ in range(n_sub):
                        rho_cur = prop_sub @ rho_cur
                        p_now = max(0.0, float(np.real(np.dot(pl_bra, rho_cur))))
                        seg_counts += 0.5 * (p_prev + p_now) * dt_sub
                        p_prev = p_now
                else:
                    # Exact block-matrix-exponential readout integration when Liouvillian is compact,
                    # or adaptive substepping (||L|| * dt_sub <= 0.05) for large Hilbert spaces.
                    _, asm_s = self.segment_propagator(
                        duration_us=0.0,
                        b_ext_T=b_ext_T,
                        laser_rate_per_us=las,
                        mw_rabi_MHz=mw_rabi,
                        mw_freq_MHz=mw_freq,
                        mw_phase_rad=mw_phase,
                        coil_direction=coil_direction,
                        adiabatic_elimination=adiabatic_elimination,
                        temperature_K=t_k,
                    )
                    l_mat = asm_s["liouvillian"]
                    pl_bra = asm_s["pl_bra"]
                    dim_l = l_mat.shape[0]
                    if dim_l <= 256:
                        aug = np.zeros((dim_l + 1, dim_l + 1), dtype=np.complex128)
                        aug[:dim_l, :dim_l] = l_mat * dt
                        aug[dim_l, :dim_l] = pl_bra * dt
                        e_aug = matrix_expm(aug)
                        seg_counts = max(0.0, float(np.real(e_aug[dim_l, :dim_l] @ rho_cur)))
                        rho_cur = e_aug[:dim_l, :dim_l] @ rho_cur
                    else:
                        l_norm = float(np.max(np.abs(np.diag(l_mat)))) if dim_l > 0 else 1.0
                        n_sub = max(16, min(4096, int(math.ceil(dt * max(1.0, l_norm) / 0.05))))
                        dt_sub = dt / float(n_sub)
                        prop_sub, _ = self.segment_propagator(
                            duration_us=dt_sub,
                            b_ext_T=b_ext_T,
                            laser_rate_per_us=las,
                            mw_rabi_MHz=mw_rabi,
                            mw_freq_MHz=mw_freq,
                            mw_phase_rad=mw_phase,
                            coil_direction=coil_direction,
                            adiabatic_elimination=adiabatic_elimination,
                            temperature_K=t_k,
                        )
                        p_prev = max(0.0, float(np.real(np.dot(pl_bra, rho_cur))))
                        seg_counts = 0.0
                        for _ in range(n_sub):
                            rho_cur = prop_sub @ rho_cur
                            p_now = max(0.0, float(np.real(np.dot(pl_bra, rho_cur))))
                            seg_counts += 0.5 * (p_prev + p_now) * dt_sub
                            p_prev = p_now
                readout_photons += seg_counts
            else:
                prop, asm_s = self.segment_propagator(
                    duration_us=dt,
                    b_ext_T=b_ext_T,
                    laser_rate_per_us=las,
                    mw_rabi_MHz=mw_rabi,
                    mw_freq_MHz=mw_freq,
                    mw_phase_rad=mw_phase,
                    coil_direction=coil_direction,
                    adiabatic_elimination=adiabatic_elimination,
                    temperature_K=t_k,
                )
                rho_cur = prop @ rho_cur
                seg_counts = 0.0

            segment_records.append({"duration_us": dt, "readout": is_ro, "photons": seg_counts})

        rho_mat = rho_cur.reshape(d_h, d_h)
        rho_mat = 0.5 * (rho_mat + rho_mat.conj().T)
        return {
            "final_rho": rho_mat,
            "readout_photons": readout_photons,
            "segments": segment_records,
            "cached_propagators": len(self._propagator_cache),
        }

    def to_secular_rate_engine(
        self,
        *,
        b_ext_T: Sequence[float] = (0.0, 0.0, 0.0),
        laser_rate_per_us: float = 1.0,
        temperature_K: float | None = None,
    ) -> Tuple[RateEquationEngine, Dict[str, Any]]:
        r"""
        Projects this `OpticalCycleModel` (at `MW = 0`) onto its exact Pauli-master-equation secular
        `RateEquationEngine` (`F9`) in the static eigenbasis `H_0^{(k)}(B) |A> = E_A |A>`:
            `W_{B <- A} = \sum_r |<B | C_r | A>|^2`  (`B != A`),
            `I_{\mathrm{ch}}(A) = \sum_{r \in \mathrm{ch}} <A | C_r^\dagger C_r | A>`.
        """
        be = np.asarray(b_ext_T, dtype=np.float64).reshape(3)
        t_k = float(self.temperature_K if temperature_K is None else temperature_K)

        # Diagonalize each manifold block of H_0(B)
        u_eig = np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
        node_names: List[str] = []
        levels_spec: Dict[str, Dict[str, Any]] = {}
        for idx_k, man in enumerate(self.manifolds):
            e0, e1 = self.elec_slices[idx_k]
            s0, s1 = e0 * self.dim_nuc, e1 * self.dim_nuc
            h_k = self._manifold_spin_nuclear_hamiltonian_MHz(man, be)
            evals_k, evecs_k = np.linalg.eigh(h_k)
            u_eig[s0:s1, s0:s1] = evecs_k
            for a_loc in range(s1 - s0):
                nm = f"{man.name}_{a_loc}"
                node_names.append(nm)
                e_tot_k = float(man.energy_offset_K) + float(evals_k[a_loc]) * MHZ_TO_K
                levels_spec[nm] = {"E": e_tot_k}

        # Collect all static jump operators C_r in full space
        all_jumps: List[Tuple[np.ndarray, bool, str | None]] = []
        for idx_k, man in enumerate(self.manifolds):
            e0, e1 = self.elec_slices[idx_k]
            s0, s1 = e0 * self.dim_nuc, e1 * self.dim_nuc
            h_k = self._manifold_spin_nuclear_hamiltonian_MHz(man, be)
            for c_in in self._manifold_intramanifold_jump_ops(man, h_k, t_k):
                c_emb = np.zeros((self.dim_full, self.dim_full), dtype=np.complex128)
                c_emb[s0:s1, s0:s1] = c_in
                all_jumps.append((c_emb, False, None))

        eye_n = np.eye(self.dim_nuc, dtype=np.complex128)
        for jd in self._build_electronic_intermanifold_jumps(laser_rate_per_us, t_k):
            all_jumps.append((np.kron(jd["ell"], eye_n), bool(jd["is_radiative"]), jd["emits"]))

        w_pauli = np.zeros((self.dim_full, self.dim_full), dtype=np.float64)  # w_pauli[dst, src]
        rad_weights_tot = np.zeros(self.dim_full, dtype=np.float64)
        rad_weights_ch: Dict[str, np.ndarray] = {}
        for c_op, is_rad, emits_lbl in all_jumps:
            c_eig = u_eig.conj().T @ c_op @ u_eig
            probs = np.abs(c_eig) ** 2
            w_pauli += probs
            if is_rad:
                col_r = np.sum(probs, axis=0)
                rad_weights_tot += col_r
                ch = str(emits_lbl or "PL")
                rad_weights_ch[ch] = rad_weights_ch.get(ch, np.zeros(self.dim_full, dtype=np.float64)) + col_r

        np.fill_diagonal(w_pauli, 0.0)
        transfers_spec: List[Dict[str, Any]] = []
        for src in range(self.dim_full):
            for dst in range(self.dim_full):
                if src != dst and w_pauli[dst, src] > 1.0e-18:
                    transfers_spec.append(
                        {
                            "from": node_names[src],
                            "to": node_names[dst],
                            "law": "constant",
                            "f0": float(w_pauli[dst, src]),
                        }
                    )

        def _make_obs_fn(weights: np.ndarray) -> Callable[[Mapping[str, float], Mapping[str, float], Mapping[str, float]], float]:
            w_copy = weights.copy()
            names_copy = tuple(node_names)

            def _fn(pop_map: Mapping[str, float], _intens: Mapping[str, float], _prm: Mapping[str, float]) -> float:
                return float(sum(w_copy[i] * pop_map[names_copy[i]] for i in range(len(names_copy))))

            return _fn

        obs_spec: Dict[str, Any] = {"PL": _make_obs_fn(rad_weights_tot)}
        for ch, w_ch in rad_weights_ch.items():
            obs_spec[ch] = _make_obs_fn(w_ch)

        spec_f9 = {
            "unit": "K",
            "levels": levels_spec,
            "pump": {},  # closed probability-conserving optical cycle (sum_A p_A == 1)
            "transfers": transfers_spec,
            "observables": obs_spec,
        }
        return RateEquationEngine(spec_f9, sources=self.sources), {
            "eigenbasis_unitary": u_eig,
            "node_names": tuple(node_names),
        }

    # ------------------------------------------------------------------------
    # Declarative Literature Optical-Cycle Presets (NV^-, hBN V_B^-, Ruby Cr^3+)
    # ------------------------------------------------------------------------

    @classmethod
    def nv_minus_preset(
        cls,
        *,
        host_nitrogen: str | None = "14N",
        zfs_D_GHz: float = 2.870,
        zfs_E_GHz: float = 0.0,
        excited_D_GHz: float = 1.420,
        g_tensor: Any = 2.0028,
        coupled_spins: Sequence[CoupledHyperfineSpin] = (),
        t1_rate_per_us: float = 2.0e-4,
        dephasing_rate_per_us: float = 1.2,
        temperature_K: float = 300.0,
        max_liouvillian_dim: int = 6561,
        stress_GPa: Any = None,
        nv_orientation: int = 0,
        stress_parameters: Any = "experiment",
        ground_zfs: ZeroFieldSplittingData | None = None,
        ground_zfs_reference_stress_GPa: Any = None,
    ) -> "OpticalCycleModel":
        """
        Room-temperature diamond `NV^-` optical cycle (`^3A_2` [`S=1`] + `^3E` [`S=1`] + metastable
        singlet [`S=0`], `7` electronic states `x` nuclear spin space) with provenance-tagged literature
        parameters (Robledo et al. 2011; Tetienne et al. 2012; Doherty et al. 2013; Felton et al. 2009).

        `stress_GPa` (crystal frame, tensile +) adds the ground-state spin-stress coupling of NV
        orientation `nv_orientation` (`equipoise.nv_stress`); the excited state is left unstressed.
        A supplied `ground_zfs` (e.g. DFT) needs `ground_zfs_reference_stress_GPa` when stress is
        applied: only the stress increment is added, so nothing is counted twice.
        """
        ref_nv = (
            "Robledo et al., New J. Phys. 13, 025013 (2011); "
            "Tetienne et al., New J. Phys. 14, 103033 (2012); "
            "Doherty et al., Phys. Rep. 528, 1 (2013); "
            "Felton et al., Phys. Rev. B 79, 075203 (2009)"
        )
        nucs = list(coupled_spins)
        if host_nitrogen is not None:
            hn = str(host_nitrogen).strip().upper()
            if hn == "14N":
                nucs.insert(
                    0,
                    CoupledHyperfineSpin(
                        spin=1.0,
                        hyperfine_MHz=(-2.70, -2.70, -2.16),
                        gamma_MHz_per_T=3.0777,
                        quadrupole_P_MHz=-4.95,
                        label="14N",
                        source="literature",
                        reference="Felton et al., Phys. Rev. B 79, 075203 (2009)",
                    ),
                )
            elif hn == "15N":
                nucs.insert(
                    0,
                    CoupledHyperfineSpin(
                        spin=0.5,
                        hyperfine_MHz=(3.65, 3.65, 3.03),
                        gamma_MHz_per_T=-4.3173,
                        label="15N",
                        source="literature",
                        reference="Felton et al., Phys. Rev. B 79, 075203 (2009)",
                    ),
                )
            else:
                raise ValueError(f"Unsupported host_nitrogen {host_nitrogen!r}; expected '14N', '15N', or None.")

        ground_zfs_obj = None
        if stress_GPa is not None or ground_zfs is not None:
            from .nv_stress import stressed_nv_zfs

            ground_zfs_obj = stressed_nv_zfs(
                stress_GPa, nv_orientation, stress_parameters, base_zfs=ground_zfs,
                base_reference_stress_GPa=ground_zfs_reference_stress_GPa,
                zfs_D_GHz=zfs_D_GHz, zfs_E_GHz=zfs_E_GHz,
            )
        mans = [
            ElectronicManifold(
                name="3A2",
                spin=1.0,
                zfs=ground_zfs_obj,
                zfs_D_GHz=zfs_D_GHz,
                zfs_E_GHz=zfs_E_GHz,
                g_tensor=g_tensor,
                role="ground",
                mw_drive=True,
                source="literature",
                reference=ref_nv,
            ),
            ElectronicManifold(
                name="3E",
                spin=1.0,
                zfs_D_GHz=excited_D_GHz,
                zfs_E_GHz=0.0,
                g_tensor=g_tensor,
                energy_offset_K=22580.0,  # 637 nm ZPL (~1.946 eV)
                role="excited",
                mw_drive=False,
                source="literature",
                reference=ref_nv,
            ),
            ElectronicManifold(
                name="singlet",
                spin=0.0,
                energy_offset_K=12000.0,
                role="metastable",
                mw_drive=False,
                source="literature",
                reference=ref_nv,
            ),
        ]
        transitions = [
            {"from": "3A2", "to": "3E", "kind": "optical_pump", "spin_conserving": True},
            {
                "from": "3E",
                "to": "3A2",
                "kind": "radiative",
                "rate_per_us": 65.0,
                "emits": "ZPL+PSB",
                "spin_conserving": True,
            },
            {
                "from": "3E",
                "to": "singlet",
                "kind": "isc",
                "rates_by_ms": {0.0: 7.0, 1.0: 80.0, -1.0: 80.0},
            },
            {
                "from": "singlet",
                "to": "3A2",
                "kind": "isc",
                "rates_by_ms": {0.0: 3.0, 1.0: 0.35, -1.0: 0.35},
            },
        ]
        sources = {
            "nv_optical_isc_rates": ParameterProvenance(
                source="literature",
                convention="Room-T 7-sublevel NV^- cycle rates [us^-1]: k_rad=65, k_ISC(0)=7, k_ISC(+-1)=80, k_s0=3.0, k_s+-1=0.35",
                reference=ref_nv,
                unit="1/us",
            )
        }
        if ground_zfs_obj is not None:
            sources["nv_ground_zfs_with_stress"] = ground_zfs_obj.provenance
        return cls(
            manifolds=mans,
            nuclei=nucs,
            transitions=transitions,
            relaxation={"t1_rate_per_us": t1_rate_per_us, "dephasing_rate_per_us": dephasing_rate_per_us},
            temperature_K=temperature_K,
            max_liouvillian_dim=max_liouvillian_dim,
            sources=sources,
        )

    @classmethod
    def hbn_vb_minus_preset(
        cls,
        *,
        n_host_14N: int = 3,
        zfs_D_GHz: float = 3.470,
        zfs_E_GHz: float = 0.050,
        hyperfine_14N_MHz: float = 47.0,
        t1_rate_per_us: float = 0.05,
        dephasing_rate_per_us: float = 18.0,
        temperature_K: float = 300.0,
        max_liouvillian_dim: int = 6561,
        stress_GPa: Any = None,
        spin_stress: Any = None,
        defect_orientation: int = 0,
        ground_zfs: ZeroFieldSplittingData | None = None,
        ground_zfs_reference_stress_GPa: Any = None,
    ) -> "OpticalCycleModel":
        """
        Hexagonal boron nitride `V_B^-` negatively charged boron-vacancy optical cycle (`^3A_2'` +
        `^3E'` + singlet, coupled to `n_host_14N` nearest-neighbor `14N` nuclei; for `n_host_14N=3`,
        Hilbert `dim = 7 x 27 = 189` -> `81` after adiabatic elimination; Gottscholl et al. 2020).
        """
        ref_vb = "Gottscholl et al., Nat. Mater. 19, 540 (2020); Ivady et al., npj Comput. Mater. 6, 41 (2020)"
        from .spin_stress import stressed_ground_zfs

        # stress: ground state only, via spin_stress (spin_stress.hbn_vb_defect); see stressed_ground_zfs
        ground_zfs_obj = stressed_ground_zfs(
            spin=1.0, zfs_D_GHz=zfs_D_GHz, zfs_E_GHz=zfs_E_GHz, stress_GPa=stress_GPa, spin_stress=spin_stress,
            orientation=defect_orientation, ground_zfs=ground_zfs,
            ground_zfs_reference_stress_GPa=ground_zfs_reference_stress_GPa, reference=ref_vb,
        )
        nucs = [
            CoupledHyperfineSpin(
                spin=1.0,
                hyperfine_MHz=hyperfine_14N_MHz,
                gamma_MHz_per_T=3.0777,
                label=f"14N_{k+1}",
                source="literature",
                reference=ref_vb,
            )
            for k in range(int(n_host_14N))
        ]
        mans = [
            ElectronicManifold(
                name="3A2p",
                spin=1.0,
                zfs=ground_zfs_obj,
                zfs_D_GHz=zfs_D_GHz,
                zfs_E_GHz=zfs_E_GHz,
                g_tensor=2.000,
                role="ground",
                mw_drive=True,
                source="literature",
                reference=ref_vb,
            ),
            ElectronicManifold(
                name="3Ep",
                spin=1.0,
                zfs_D_GHz=2.100,
                g_tensor=2.000,
                energy_offset_K=18000.0,
                role="excited",
                mw_drive=False,
                source="literature",
                reference=ref_vb,
            ),
            ElectronicManifold(
                name="singlet",
                spin=0.0,
                energy_offset_K=9000.0,
                role="metastable",
                mw_drive=False,
                source="literature",
                reference=ref_vb,
            ),
        ]
        transitions = [
            {"from": "3A2p", "to": "3Ep", "kind": "optical_pump", "spin_conserving": True},
            {"from": "3Ep", "to": "3A2p", "kind": "radiative", "rate_per_us": 90.0, "emits": "PL", "spin_conserving": True},
            {"from": "3Ep", "to": "singlet", "kind": "isc", "rates_by_ms": {0.0: 500.0, 1.0: 950.0, -1.0: 950.0}},
            {"from": "singlet", "to": "3A2p", "kind": "isc", "rates_by_ms": {0.0: 35.0, 1.0: 12.0, -1.0: 12.0}},
        ]
        return cls(
            manifolds=mans,
            nuclei=nucs,
            transitions=transitions,
            relaxation={"t1_rate_per_us": t1_rate_per_us, "dephasing_rate_per_us": dephasing_rate_per_us},
            temperature_K=temperature_K,
            max_liouvillian_dim=max_liouvillian_dim,
            sources={
                "vb_minus_optical_cycle": ParameterProvenance(
                    source="literature",
                    convention="hBN V_B^- triplet-singlet ISC optical cycle with nearest-neighbor 14N hyperfine A ~ 47 MHz",
                    reference=ref_vb,
                    unit="1/us",
                )
            },
        )

    @classmethod
    def ruby_cr3_preset(
        cls,
        *,
        temperature_K: float = 100.0,
        zfs_4A2_2D_cm_inv: float = -0.38,
        splitting_2E_K: float = 42.0,
        radiative_R1_per_s: float = 300.0,
        radiative_R2_per_s: float = 300.0,
        phonon_2E_f0_per_s: float = 1.0e8,
        t1_rate_per_us: float = 1.0e-3,
        dephasing_rate_per_us: float = 0.8,
        stress_GPa: Any = None,
        spin_stress: Any = None,
        defect_orientation: int = 0,
        ground_zfs: ZeroFieldSplittingData | None = None,
        ground_zfs_reference_stress_GPa: Any = None,
    ) -> "OpticalCycleModel":
        r"""
        Ruby (`Cr^3+ : \alpha-Al_2O_3`) optical cycle (`^4A_2` [`S = 3/2`] -> `^4T_2` pump band
        [`S = 3/2`] -> `^2E(\bar{E} = R_1, 2\bar{A} = R_2)` Kramers doublets -> `R_1, R_2` emission)
        expressed declaratively in the exact same `OpticalCycleModel` engine as `NV^-` (Acceptance #8).
        """
        ref_ruby = (
            "Sugano, Tanabe & Kamimura (1970); Geschwind et al., Phys. Rev. Lett. 3, 545 (1959); "
            "Imbusch, Phys. Rev. 153, 326 (1967)"
        )
        # H_ZFS = D [S_z^2 - 5/4] => E(+-3/2) - E(+-1/2) = 2 D => D = (2D) / 2
        d_4a2_ghz = convert_energy(0.5 * float(zfs_4A2_2D_cm_inv), "cm-1", "GHz")
        from .spin_stress import stressed_ground_zfs

        # stress: 4A2 ground-state ZFS only, via spin_stress (spin_stress.ruby_cr3_defect); the R lines
        # (2E) are not stress-shifted here
        ground_zfs_obj = stressed_ground_zfs(
            spin=1.5, zfs_D_GHz=d_4a2_ghz, zfs_E_GHz=0.0, stress_GPa=stress_GPa, spin_stress=spin_stress,
            orientation=defect_orientation, ground_zfs=ground_zfs,
            ground_zfs_reference_stress_GPa=ground_zfs_reference_stress_GPa, reference=ref_ruby,
        )
        mans = [
            ElectronicManifold(
                name="4A2",
                spin=1.5,
                zfs=ground_zfs_obj,
                zfs_D_GHz=d_4a2_ghz,
                g_tensor=1.984,
                role="ground",
                mw_drive=True,
                source="literature",
                reference=ref_ruby,
            ),
            ElectronicManifold(
                name="4T2",
                spin=1.5,
                g_tensor=1.984,
                energy_offset_K=25900.0,  # ~18,000 cm^-1 green pump band
                role="excited",
                mw_drive=False,
                source="literature",
                reference=ref_ruby,
            ),
            ElectronicManifold(
                name="2E_Ebar",
                spin=0.5,
                g_tensor=(0.05, 0.05, 2.445),
                energy_offset_K=0.0,  # relative to R_1 baseline inside ^2E thermal pair
                role="metastable",
                mw_drive=False,
                source="literature",
                reference=ref_ruby,
            ),
            ElectronicManifold(
                name="2E_2Abar",
                spin=0.5,
                g_tensor=(0.05, 0.05, 1.470),
                energy_offset_K=float(splitting_2E_K),  # +42 K (~29 cm^-1) above Ebar
                role="metastable",
                mw_drive=False,
                source="literature",
                reference=ref_ruby,
            ),
        ]
        # Geschwind et al. (1959): R_1 / R_2 optical branching & feeding exhibits mild +-3/2 vs +-1/2 selectivity,
        # enabling optically detected EPR of ^4A_2 / ^2E while conserving total radiative rate 300 s^-1!
        r1_us = float(radiative_R1_per_s) * 1.0e-6
        r2_us = float(radiative_R2_per_s) * 1.0e-6
        transitions = [
            {"from": "4A2", "to": "4T2", "kind": "optical_pump", "spin_conserving": True},
            {"from": "4T2", "to": "2E_Ebar", "kind": "nonradiative", "rate_per_us": 50.0, "spin_conserving": False},
            {"from": "4T2", "to": "2E_2Abar", "kind": "nonradiative", "rate_per_us": 50.0, "spin_conserving": False},
            {
                "from": "2E_2Abar",
                "to": "2E_Ebar",
                "kind": "nonradiative",
                "law": "one_phonon",
                "delta_K": float(splitting_2E_K),
                "rate_per_s": float(phonon_2E_f0_per_s),
                "spin_conserving": True,
                "reverse": {"detailed_balance": True},
            },
            {
                "from": "2E_Ebar",
                "to": "4A2",
                "kind": "radiative",
                "emits": "R1",
                "rate_per_us": r1_us,
                "spin_conserving": False,
            },
            {
                "from": "2E_2Abar",
                "to": "4A2",
                "kind": "radiative",
                "emits": "R2",
                "rate_per_us": r2_us,
                "spin_conserving": False,
            },
        ]
        return cls(
            manifolds=mans,
            nuclei=(),
            transitions=transitions,
            relaxation={"t1_rate_per_us": t1_rate_per_us, "dephasing_rate_per_us": dephasing_rate_per_us},
            temperature_K=temperature_K,
            sources={
                "ruby_optical_cycle": ParameterProvenance(
                    source="literature",
                    convention="Ruby Cr^3+ 4A2 (S=3/2, 2D=-0.38 cm^-1) -> 4T2 -> 2E(Ebar, 2Abar, Delta=42 K) -> R1, R2 (A_rad=300 s^-1)",
                    reference=ref_ruby,
                    unit="1/us",
                )
            },
        )

    @classmethod
    def from_odmr_probe_ground_system(cls, probe: Any) -> "OpticalCycleModel":
        """Auto-constructs a triplet-singlet `OpticalCycleModel` from a legacy `S = 1` `ODMRProbe`."""
        sys = probe.system
        if abs(sys.primary_spin - 1.0) > 1.0e-9:
            raise ValueError(
                f"Automatic OpticalCycleModel synthesis requires S = 1 or explicit ODMRProbe.from_optical_cycle(cycle); got S = {sys.primary_spin}."
            )
        mans = [
            ElectronicManifold(
                name="ground",
                spin=1.0,
                zfs=probe.zfs_data,
                g_tensor=sys.g_tensor,
                role="ground",
                mw_drive=True,
                source=probe.zfs_data.source if probe.zfs_data is not None else "assumed",
                reference=probe.zfs_data.reference if probe.zfs_data is not None else None,
            ),
            ElectronicManifold(name="excited", spin=1.0, zfs_D_GHz=1.420, g_tensor=sys.g_tensor, role="excited", mw_drive=False),
            ElectronicManifold(name="singlet", spin=0.0, role="metastable", mw_drive=False),
        ]
        transitions = [
            {"from": "ground", "to": "excited", "kind": "optical_pump", "spin_conserving": True},
            {"from": "excited", "to": "ground", "kind": "radiative", "rate_per_us": 65.0, "emits": "PL", "spin_conserving": True},
            {"from": "excited", "to": "singlet", "kind": "isc", "rates_by_ms": {0.0: 7.0, 1.0: 80.0, -1.0: 80.0}},
            {"from": "singlet", "to": "ground", "kind": "isc", "rates_by_ms": {0.0: 3.0, 1.0: 0.35, -1.0: 0.35}},
        ]
        return cls(
            manifolds=mans,
            nuclei=sys.coupled_spins,
            transitions=transitions,
            sources=probe.parameter_provenance,
        )

