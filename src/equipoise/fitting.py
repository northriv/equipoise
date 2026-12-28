# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Experimental Dataset Ingestion (`F12`) & Declarative Multi-Dataset Fitter (`F6`) (`equipoise.fitting`)
======================================================================================================

Provides the shared pure-Python + NumPy (zero `scipy` dependencies) experimental data ingestion,
declarative parameter fitting, identifiability SVD auditing, and single-crystal tensor inversion
infrastructure used across both ruby optical spectroscopy (`F1-F13`) and NMR/ODMR (`F14-F22`):

1. **Experimental Dataset Loader & Validator (`load_dataset`, `LoadedDataset`, F12)**:
   - Reads standard 1-header-row CSV files paired with a declarative JSON manifest (`manifest.json`
     or Python `dict`), explicitly rejecting binary/opaque formats (`.xlsx`, `.xls`, `.pkl`,
     `.parquet`).
   - Validates column presence, unit consistency, and wavelength medium (`'air'` vs `'vacuum'`,
     with Edlén 1966 standard-air refractive index conversion), applies declarative exclusion rules
     (such as detector saturation `"N2_val > 10000"` or sweep direction `"tdown"`), and populates
     Equipoise's `assumption_checklist`.

2. **Declarative Multi-Dataset Levenberg-Marquardt Fitter & `FitCertificate` (`run_declarative_fit`, F6)**:
   - Supports global (`scope="global"`), per-dataset/per-sweep (`scope="per_dataset"`), fixed
     (`fixed=True`), box-bounded (`min`, `max`), log-scaled (`log_scale=True`), and algebraically
     tied (`tie="expr"`) parameters across linear or logarithmic residuals.
   - Fits user Python callables, `RateEquationEngine` (`F9`), symmetry-label-matched `SingleIonSpec`
     level tables (`F1-F3`, warning on parameter-induced level crossings), `RubyPairModel` (`F7`),
     and `NMRProbe` single-crystal rotation patterns (`F15` / `F22`).
   - Audits Jacobian rank and right singular vectors to detect inactive parameters and product/linear
     parameter degeneracies, raising `FitRefusalError` with suggested parameters to fix whenever
     `n_data < n_free` or `rank(J) < n_free` (or solving in the identifiable subspace for tensor
     tomography via `fit_rotation_pattern_tensors`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .open_system import RateEquationEngine, _eval_expr, _rref_nullspace_clean
from .resonance import NMRProbe
from .single_ion import SingleIonResult, SingleIonSpec, solve_single_ion
from .units import convert_energy


# ============================================================================
# 1. Standard-Air Birch & Downs (1993/1994) Wavelength <-> Vacuum Wavenumber Conversion
# ============================================================================


def edlen_air_refractive_index(wavelength_vac_nm: float | np.ndarray) -> float | np.ndarray:
    r"""
    Standard dry-air refractive index `n_{\mathrm{air}}` at `15 degC`, `101.325 kPa` (updated
    Edlén equation: Birch & Downs, *Metrologia* **30**, 155 (1993); erratum *Metrologia* **31**,
    315 (1994)), valid across `200 - 2000 nm`:
        `(n - 1) * 10^8 = 8342.54 + 2406147 / (130 - sigma^2) + 15998 / (38.9 - sigma^2)`,
    where `sigma = 1 / lambda_{\mathrm{vac, \mu m}}` [`\mu m^{-1}`].
    """
    lam_um = np.asarray(wavelength_vac_nm, dtype=np.float64) * 1.0e-3
    sig2 = 1.0 / np.maximum(1.0e-12, lam_um * lam_um)
    n_minus_1 = 1.0e-8 * (8342.54 + 2406147.0 / (130.0 - sig2) + 15998.0 / (38.9 - sig2))
    out = 1.0 + n_minus_1
    if np.ndim(wavelength_vac_nm) == 0:
        return float(out)
    return out


def wavelength_nm_to_vacuum_cm_inv(
    wavelength_nm: float | np.ndarray,
    *,
    medium: str | None = None,
) -> float | np.ndarray:
    """
    Converts wavelength [in `nm`] to vacuum wavenumber [in `cm^-1`], strictly requiring
    `medium='air'` or `medium='vacuum'` (refusing ambiguous unspecified media).
    """
    if medium is None or not str(medium).strip():
        raise ValueError(
            "Wavelength conversion from 'nm' requires explicit medium='air' or medium='vacuum'."
        )
    m_low = str(medium).strip().lower()
    lam = np.asarray(wavelength_nm, dtype=np.float64)
    if np.any(lam <= 0.0):
        raise ValueError("wavelength_nm must be strictly positive.")
    if m_low in ("vacuum", "vac"):
        lam_vac = lam
    elif m_low in ("air", "standard_air", "dry_air"):
        # 3 fixed-point iterations converge lambda_vac = n_air(lambda_vac) * lambda_air to < 10^-15 nm
        lam_vac = lam * edlen_air_refractive_index(lam)
        for _ in range(3):
            lam_vac = lam * edlen_air_refractive_index(lam_vac)
    else:
        raise ValueError(f"Unsupported optical medium {medium!r}; expected 'air' or 'vacuum'.")

    wn = 1.0e7 / lam_vac
    return float(wn) if np.ndim(wavelength_nm) == 0 else wn


def vacuum_cm_inv_to_wavelength_nm(
    wavenumber_cm_inv: float | np.ndarray,
    *,
    medium: str | None = None,
) -> float | np.ndarray:
    """
    Converts vacuum wavenumber [in `cm^-1`] to wavelength [in `nm`] in `medium='air'` or `'vacuum'`,
    strictly refusing unspecified media.
    """
    if medium is None or not str(medium).strip():
        raise ValueError(
            "Wavelength conversion to 'nm' requires explicit medium='air' or medium='vacuum'."
        )
    m_low = str(medium).strip().lower()
    wn = np.asarray(wavenumber_cm_inv, dtype=np.float64)
    if np.any(wn <= 0.0):
        raise ValueError("wavenumber_cm_inv must be strictly positive.")
    lam_vac = 1.0e7 / wn
    if m_low in ("vacuum", "vac"):
        lam_out = lam_vac
    elif m_low in ("air", "standard_air", "dry_air"):
        lam_out = lam_vac / edlen_air_refractive_index(lam_vac)
    else:
        raise ValueError(f"Unsupported optical medium {medium!r}; expected 'air' or 'vacuum'.")
    return float(lam_out) if np.ndim(wavenumber_cm_inv) == 0 else lam_out


# ============================================================================
# 2. F12: Experimental Dataset Ingestion & Validation (`load_dataset`)
# ============================================================================

_FORBIDDEN_DATASET_EXTENSIONS = (".xlsx", ".xls", ".pkl", ".pickle", ".parquet", ".feather", ".h5", ".hdf5")

_RECOMMENDED_CONVENTION_KEYS = (
    "intensity",
    "T_K",
    "wavelength",
    "normalization",
    "direction",
    "power",
    "units",
    "medium",
)


def _evaluate_row_predicate(row: Mapping[str, Any], rule_col: str, expr: Any) -> bool:
    """
    Evaluates a simple declarative exclusion/inclusion rule on a CSV row dictionary:
      - `bool`: `bool(row[rule_col]) == expr` (handles `'true'`, `'1'`, `1`, `True`),
      - comparison string on `rule_col` or arbitrary column: e.g. `'N2_val > 10000'`, `'> 10000'`,
        `'!= tdown'`, `'== tup'`, `'<= 0'`.
    Returns `True` if the predicate matches the row.
    """
    def _to_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return float(v) != 0.0 and not math.isnan(float(v))
        s = str(v).strip().lower()
        return s in ("1", "true", "yes", "y", "t", "saturated")

    if isinstance(expr, bool):
        if rule_col not in row:
            raise ValueError(
                f"Row predicate on unknown column {rule_col!r}; available columns: {sorted(row.keys())}."
            )
        return _to_bool(row[rule_col]) == expr
    if isinstance(expr, (int, float)):
        if rule_col not in row:
            raise ValueError(
                f"Row predicate on unknown column {rule_col!r}; available columns: {sorted(row.keys())}."
            )
        try:
            return float(row[rule_col]) == float(expr)
        except (TypeError, ValueError):
            return False
    if callable(expr):
        return bool(expr(row))
    if not isinstance(expr, str):
        raise ValueError(
            f"Unsupported row predicate type {type(expr).__name__} ({expr!r}) on column {rule_col!r}; "
            "expected bool, number, comparison string, or callable."
        )

    s_expr = expr.strip()
    # Reject malformed operators (e.g. '=>', '=<'), compound boolean predicates, or unsupported 'in (...)' syntax
    if re.search(r"(=>|=<|\band\b|\bor\b)", s_expr, flags=re.IGNORECASE) or re.match(
        r"^(?:not\s+)?in\s*[\(\[]", s_expr, flags=re.IGNORECASE
    ):
        raise ValueError(
            f"Unparseable or unsupported row predicate {expr!r} on column {rule_col!r}; "
            "use a single comparison such as '> 2000', '>= 2', '== tup', or '!= true'."
        )
    # Match "[col_name] <op> <rhs>" or "<op> <rhs>" or exact string match
    m_full = re.match(r"^([A-Za-z_][A-Za-z0-9_/\+\-\(\)]*)\s*(>=|<=|!=|==|>|<)\s*(.+)$", s_expr)
    if m_full:
        col_use = m_full.group(1)
        op_s = m_full.group(2)
        rhs_s = m_full.group(3).strip().strip("'\"")
    else:
        m_short = re.match(r"^(>=|<=|!=|==|>|<)\s*(.+)$", s_expr)
        if m_short:
            col_use = rule_col
            op_s = m_short.group(1)
            rhs_s = m_short.group(2).strip().strip("'\"")
        else:
            if re.search(r"(>=|<=|!=|==|>|<|=)", s_expr):
                raise ValueError(
                    f"Unparseable row predicate {expr!r} on column {rule_col!r}."
                )
            if rule_col not in row:
                raise ValueError(
                    f"Row predicate on unknown column {rule_col!r}; available columns: {sorted(row.keys())}."
                )
            # Bare value equality on rule_col (e.g. "true" or "tup")
            if s_expr.lower() in ("true", "false"):
                return _to_bool(row[rule_col]) == (s_expr.lower() == "true")
            return str(row[rule_col]).strip() == s_expr.strip("'\"")

    if re.search(r"(>=|<=|!=|==|>|<)", rhs_s):
        raise ValueError(
            f"Compound row predicate {expr!r} on column {rule_col!r} is not supported."
        )
    if op_s in (">", ">=", "<", "<="):
        try:
            rhs_num_chk = float(rhs_s)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Non-numeric right-hand side {rhs_s!r} in ordering predicate {expr!r} on column {rule_col!r}."
            ) from exc
        if not math.isfinite(rhs_num_chk):
            raise ValueError(
                f"Non-finite right-hand side {rhs_s!r} in ordering predicate {expr!r} on column {rule_col!r}."
            )

    if col_use not in row:
        # Allow the documented fallback to a boolean 'saturated' column when the raw intensity column
        # (e.g. 'N2_val' or 'I2') was already aggregated out of the CSV.
        if rule_col in row and (rule_col.lower() == "saturated" or isinstance(row[rule_col], bool)):
            return _to_bool(row[rule_col])
        raise ValueError(
            f"Row predicate {expr!r} references unknown column {col_use!r}; available columns: {sorted(row.keys())}."
        )

    lhs_raw = row[col_use]
    try:
        lhs_f = float(lhs_raw)
        rhs_f = float(rhs_s)
        if math.isnan(lhs_f):
            return False
        if op_s == ">":
            return lhs_f > rhs_f
        if op_s == ">=":
            return lhs_f >= rhs_f
        if op_s == "<":
            return lhs_f < rhs_f
        if op_s == "<=":
            return lhs_f <= rhs_f
        if op_s == "==":
            return lhs_f == rhs_f
        if op_s == "!=":
            return lhs_f != rhs_f
    except (TypeError, ValueError):
        if isinstance(lhs_raw, bool) or rhs_s.lower() in ("true", "false"):
            lhs_b = _to_bool(lhs_raw)
            rhs_b = _to_bool(rhs_s)
            if op_s == "==":
                return lhs_b == rhs_b
            if op_s == "!=":
                return lhs_b != rhs_b
        lhs_str = str(lhs_raw).strip()
        if op_s == "==":
            return lhs_str == rhs_s
        if op_s == "!=":
            return lhs_str != rhs_s
    return False


@dataclass
class LoadedDataset:
    """
    Validated experimental dataset loaded from a CSV + JSON manifest or level-list JSON (`F12`),
    carrying column/unit metadata, exclusion audit counts, and `assumption_checklist`.
    """

    name: str
    kind: str  # "tabular_csv" or "level_list"
    columns: Tuple[str, ...]
    rows: List[Dict[str, Any]]
    units: Dict[str, str]
    manifest: Dict[str, Any]
    n_rows_raw: int
    n_rows_kept: int
    n_rows_excluded: int
    excluded_breakdown: Dict[str, int]
    assumption_checklist: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)

    def column_array(self, col: str, *, dtype: Any = np.float64) -> np.ndarray:
        if col not in self.columns and not (self.rows and col in self.rows[0]):
            raise KeyError(f"Column {col!r} not found in dataset {self.name!r}; available: {self.columns}")
        return np.array([r[col] for r in self.rows], dtype=dtype)

    def filter_rows(self, **equals_filters: Any) -> "LoadedDataset":
        """Returns a filtered view of `self` keeping rows where `row[k] == v` for all `equals_filters`."""
        kept = [
            r
            for r in self.rows
            if all(str(r.get(k, "")) == str(v) or r.get(k) == v for k, v in equals_filters.items())
        ]
        return LoadedDataset(
            name=f"{self.name}[filtered]",
            kind=self.kind,
            columns=self.columns,
            rows=kept,
            units=dict(self.units),
            manifest=dict(self.manifest),
            n_rows_raw=self.n_rows_kept,
            n_rows_kept=len(kept),
            n_rows_excluded=self.n_rows_kept - len(kept),
            excluded_breakdown={"filter_rows": self.n_rows_kept - len(kept)},
            assumption_checklist=list(self.assumption_checklist),
            warnings=list(self.warnings),
        )

    def group_values(self, group_col: str) -> Tuple[str, ...]:
        seen: List[str] = []
        for r in self.rows:
            gv = str(r[group_col])
            if gv not in seen:
                seen.append(gv)
        return tuple(seen)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "columns": list(self.columns),
            "units": dict(self.units),
            "n_rows_raw": self.n_rows_raw,
            "n_rows_kept": self.n_rows_kept,
            "n_rows_excluded": self.n_rows_excluded,
            "excluded_breakdown": dict(self.excluded_breakdown),
            "assumption_checklist": list(self.assumption_checklist),
            "warnings": list(self.warnings),
        }


def load_dataset(
    manifest_or_path: str | Path | Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> LoadedDataset:
    """
    Loads and validates an experimental dataset from a declarative JSON manifest (`manifest.json`
    or `dict`) + 1-header-row CSV (or level-table JSON, §4 F12 & §5).

    Enforces:
      - Plain 1-header-row CSV only (rejects `.xlsx`, `.xls`, `.pkl`, `.parquet`, etc.).
      - Column & unit consistency checks (including explicit `'air'` vs `'vacuum'` medium whenever
        optical wavelengths in `'nm'` are declared).
      - Propagates manifest conventions (`intensity`, `T_K`, `wavelength`, `normalization`,
        `direction`, `power`, etc.) into `assumption_checklist`.
      - Applies declarative `exclude` rules (e.g. `{"saturated": "N2_val > 10000"}`) and `include`
        filters (e.g. `direction="tdown のみ"` when `"direction"` column exists).
    """
    resolved_base: Path | None = Path(base_dir) if base_dir is not None else None
    if isinstance(manifest_or_path, (str, Path)):
        m_path = Path(manifest_or_path)
        if m_path.suffix.lower() in _FORBIDDEN_DATASET_EXTENSIONS:
            raise ValueError(
                f"Forbidden binary/spreadsheet format {m_path.suffix!r} in load_dataset; use plain 1-header-row CSV + JSON manifest."
            )
        if m_path.suffix.lower() == ".csv":
            raise ValueError(
                f"load_dataset expects a declarative JSON manifest (not a bare CSV {m_path.name!r}) so units and conventions are audited."
            )
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        if resolved_base is None:
            resolved_base = m_path.parent
        ds_name = str(manifest.get("name", m_path.stem))
    elif isinstance(manifest_or_path, Mapping):
        manifest = dict(manifest_or_path)
        ds_name = str(manifest.get("name", manifest.get("file", "inline_dataset")))
    else:
        raise TypeError(f"Expected manifest path or dict in load_dataset, got {type(manifest_or_path).__name__}.")

    warnings: List[str] = []
    checklist: List[Dict[str, Any]] = []

    # Audit wavelength medium if wavelength in nm is declared
    wl_decl = manifest.get("wavelength")
    unit_decl = manifest.get("unit")
    medium_decl = manifest.get("medium")
    if wl_decl is not None:
        wl_s = str(wl_decl).strip().lower()
        if "nm" in wl_s and not any(tok in wl_s for tok in ("air", "vac")) and not medium_decl:
            raise ValueError(
                f"Manifest declares wavelength={wl_decl!r} in nm without specifying 'air' or 'vacuum' medium."
            )
    if unit_decl is not None and str(unit_decl).strip().lower() == "nm" and not medium_decl:
        if wl_decl is None or not any(tok in str(wl_decl).lower() for tok in ("air", "vac")):
            raise ValueError(
                "Manifest declares unit='nm' without specifying medium='air' or medium='vacuum'."
            )

    # Record all declared conventions into assumption_checklist
    meta_skip = {"file", "files", "csv_text", "rows", "levels", "exclude", "include", "required_columns", "name"}
    for k_m, v_m in manifest.items():
        if k_m in meta_skip:
            continue
        checklist.append(
            {
                "parameter": f"dataset_convention:{k_m}",
                "resolved_value": v_m if isinstance(v_m, str) else json.dumps(v_m, ensure_ascii=False),
                "explicitly_specified": True,
                "confirm_if_ambiguous": f"Experimental dataset convention declared in manifest[{k_m!r}].",
            }
        )

    # Mode A: Experimental spectroscopic level list JSON (§5 (3))
    if "levels" in manifest and isinstance(manifest["levels"], Sequence):
        top_unit = str(manifest.get("unit", "cm-1"))
        top_med = manifest.get("medium")
        lvl_rows: List[Dict[str, Any]] = []
        for idx_l, item in enumerate(manifest["levels"]):
            d_l = dict(item)
            if "label" not in d_l or "value" not in d_l:
                raise ValueError(f"Level entry #{idx_l} in dataset {ds_name!r} must contain 'label' and 'value'.")
            u_l = str(d_l.get("unit", top_unit))
            m_l = d_l.get("medium", top_med)
            val_f = float(d_l["value"])
            if u_l.strip().lower() == "nm":
                cm_val = float(wavelength_nm_to_vacuum_cm_inv(val_f, medium=m_l))
            else:
                cm_val = convert_energy(val_f, u_l, "cm-1")
            sig_raw = d_l.get("sigma")
            sig_cm: float | None = None
            if sig_raw is not None:
                sig_f = float(sig_raw)
                if u_l.strip().lower() == "nm":
                    # |d(10^7 / lambda)| = (10^7 / lambda^2) d_lambda
                    sig_cm = abs(cm_val / val_f) * sig_f
                else:
                    sig_cm = abs(convert_energy(sig_f, u_l, "cm-1"))
            lvl_rows.append(
                {
                    **d_l,
                    "value": val_f,
                    "unit": u_l,
                    "medium": m_l,
                    "energy_cm_inv": cm_val,
                    "sigma_cm_inv": sig_cm,
                }
            )
        cols_lvl = ("label", "value", "unit", "medium", "energy_cm_inv", "sigma_cm_inv", "src")
        return LoadedDataset(
            name=ds_name,
            kind="level_list",
            columns=cols_lvl,
            rows=lvl_rows,
            units={"energy_cm_inv": "cm-1", "value": top_unit},
            manifest=manifest,
            n_rows_raw=len(lvl_rows),
            n_rows_kept=len(lvl_rows),
            n_rows_excluded=0,
            excluded_breakdown={},
            assumption_checklist=checklist,
            warnings=warnings,
        )

    # Mode B: Standard 1-header-row CSV + JSON manifest (§4 F12 & §5 (1)-(2))
    csv_text: str | None = manifest.get("csv_text")
    raw_rows_in: Sequence[Mapping[str, Any]] | None = manifest.get("rows")
    file_ref = manifest.get("file")

    if file_ref is not None:
        f_path = Path(str(file_ref))
        if f_path.suffix.lower() in _FORBIDDEN_DATASET_EXTENSIONS:
            raise ValueError(
                f"Forbidden non-CSV dataset file {f_path.name!r}; F12 requires plain 1-header-row CSV."
            )
        if not f_path.is_absolute() and resolved_base is not None:
            f_path = resolved_base / f_path
        csv_text = f_path.read_text(encoding="utf-8")

    if csv_text is not None:
        lines_nonempty = [ln for ln in csv_text.splitlines() if ln.strip()]
        if not lines_nonempty:
            raise ValueError(f"CSV for dataset {ds_name!r} is empty.")
        reader = csv.DictReader(lines_nonempty)
        if not reader.fieldnames:
            raise ValueError(f"CSV for dataset {ds_name!r} has no header row.")
        columns = tuple(str(h).strip() for h in reader.fieldnames)
        if any(c == "" for c in columns) or len(set(columns)) != len(columns):
            raise ValueError(f"CSV header in {ds_name!r} contains empty or duplicate column names: {columns}")
        parsed_raw_rows: List[Dict[str, Any]] = []
        for row_idx, r_dict in enumerate(reader):
            if None in r_dict:
                raise ValueError(f"CSV row #{row_idx + 1} in {ds_name!r} has extra unheaded columns.")
            clean_r: Dict[str, Any] = {}
            for col_k in columns:
                v_str = (r_dict.get(col_k) or "").strip()
                if v_str == "":
                    clean_r[col_k] = None
                    continue
                if v_str.lower() in ("true", "false"):
                    clean_r[col_k] = v_str.lower() == "true"
                    continue
                try:
                    clean_r[col_k] = float(v_str)
                except ValueError:
                    clean_r[col_k] = v_str
            parsed_raw_rows.append(clean_r)
    elif raw_rows_in is not None:
        parsed_raw_rows = [dict(r) for r in raw_rows_in]
        if not parsed_raw_rows:
            raise ValueError(f"Inline 'rows' in dataset {ds_name!r} is empty.")
        columns = tuple(str(k) for k in parsed_raw_rows[0].keys())
    else:
        raise ValueError(f"Manifest for {ds_name!r} must specify 'file', 'csv_text', 'rows', or 'levels'.")

    # Check required columns & unit map
    req_cols = list(manifest.get("required_columns", []) or [])
    units_map: Dict[str, str] = {str(k): str(v) for k, v in dict(manifest.get("units", {}) or {}).items()}
    # Infer standard physical column units from column suffixes if not explicitly in `units`
    for col_k in columns:
        if col_k not in units_map:
            if col_k == "T_K" or col_k.endswith("_K"):
                units_map[col_k] = "K"
            elif col_k.endswith("_GPa"):
                units_map[col_k] = "GPa"
            elif col_k.endswith("_mW"):
                units_map[col_k] = "mW"
            elif col_k.endswith("_MHz"):
                units_map[col_k] = "MHz"
            elif col_k.endswith("_GHz"):
                units_map[col_k] = "GHz"
            elif col_k.endswith("_deg"):
                units_map[col_k] = "deg"
            elif col_k.endswith("_T"):
                units_map[col_k] = "T"
            elif col_k.endswith("_pct"):
                units_map[col_k] = "%"

    for uk in units_map.keys():
        if uk not in columns:
            raise ValueError(f"Manifest 'units' references missing column {uk!r}; CSV columns: {columns}")
    for rc in req_cols:
        if str(rc) not in columns:
            raise ValueError(f"Required column {rc!r} missing from CSV {ds_name!r}; CSV columns: {columns}")

    # Check whether key experimental conventions are documented
    has_any_conv = any(k in manifest for k in _RECOMMENDED_CONVENTION_KEYS)
    if not has_any_conv:
        warnings.append(
            f"missing_conventions: manifest for {ds_name!r} does not document any standard convention keys "
            f"({_RECOMMENDED_CONVENTION_KEYS}); add units/conventions so assumption_checklist is complete."
        )
        checklist.append(
            {
                "parameter": "dataset_conventions",
                "resolved_value": "unspecified",
                "explicitly_specified": False,
                "confirm_if_ambiguous": "Confirm physical units, normalization, and saturation/exclusion criteria.",
            }
        )

    # Apply declarative exclude & include filters
    exclude_cfg = dict(manifest.get("exclude", {}) or {})
    include_cfg = dict(manifest.get("include", {}) or {})
    # Support manifest shorthand `"direction": "tdown のみ"` when column `"direction"` exists
    if "direction" in columns and isinstance(manifest.get("direction"), str):
        dir_s = str(manifest["direction"]).strip()
        if "tdown" in dir_s and "tup" not in dir_s and "direction" not in include_cfg:
            if "のみ" in dir_s or "only" in dir_s.lower() or dir_s == "tdown":
                include_cfg["direction"] = "tdown"

    kept_rows: List[Dict[str, Any]] = []
    excl_counts: Dict[str, int] = {}

    for r in parsed_raw_rows:
        excluded_reason: str | None = None
        for ex_key, ex_rule in exclude_cfg.items():
            if _evaluate_row_predicate(r, str(ex_key), ex_rule):
                excluded_reason = str(ex_key)
                break
        if excluded_reason is None:
            for in_key, in_rule in include_cfg.items():
                if not _evaluate_row_predicate(r, str(in_key), in_rule):
                    excluded_reason = f"not_{in_key}"
                    break
        if excluded_reason is not None:
            excl_counts[excluded_reason] = excl_counts.get(excluded_reason, 0) + 1
        else:
            kept_rows.append(r)

    return LoadedDataset(
        name=ds_name,
        kind="tabular_csv",
        columns=columns,
        rows=kept_rows,
        units=units_map,
        manifest=manifest,
        n_rows_raw=len(parsed_raw_rows),
        n_rows_kept=len(kept_rows),
        n_rows_excluded=len(parsed_raw_rows) - len(kept_rows),
        excluded_breakdown=excl_counts,
        assumption_checklist=checklist,
        warnings=warnings,
    )


# ============================================================================
# 3. F6: Shared Pure-NumPy Levenberg-Marquardt, FitCertificate & Refusals
# ============================================================================


class FitRefusalError(ValueError):
    """
    Raised when a declarative fit is mathematically underdetermined (`n_data < n_free`) or
    rank-deficient (`rank(J) < n_free`), carrying actionable diagnostics (`inactive_parameters`,
    `unidentifiable_combinations`, `product_degeneracies`, `suggested_parameters_to_fix`).
    """

    def __init__(self, message: str, diagnostics: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.diagnostics: Dict[str, Any] = dict(diagnostics or {})


@dataclass
class FitCertificate:
    """
    Machine-checked scientific certificate for a completed multi-dataset fit (`F6`), mirroring
    Equipoise's `ValidationCertificate` philosophy with full covariance, rank/SVD identifiability,
    temperature-band RMS breakdown, and multi-start dispersion diagnostics.
    """

    parameters: Dict[str, float]
    standard_errors: Dict[str, float]
    relative_standard_errors: Dict[str, float]
    free_parameter_names: Tuple[str, ...]
    fixed_or_tied_parameters: Dict[str, float]
    covariance_matrix: np.ndarray
    correlation_matrix: np.ndarray
    n_data: int
    n_free: int
    dof: int
    rss: float
    rms_residual: float
    chi2: float
    chi2_red: float
    aic: float
    bic: float
    residual_mode: str
    jacobian_singular_values: Tuple[float, ...]
    jacobian_right_singular_vectors: np.ndarray  # rows = right singular vectors V^T in scaled parameter space
    condition_number: float
    inactive_parameters: Tuple[str, ...]
    unidentifiable_combinations: List[Dict[str, float]]
    product_degeneracies: List[Tuple[str, str]]
    band_rms_by_dataset: Dict[str, Dict[str, float]]
    multistart_dispersion: Dict[str, float]
    n_starts_converged: int
    converged: bool
    n_iterations: int
    assumption_checklist: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    prior_pulls: Dict[str, float] = field(default_factory=dict)
    prior_provenance: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    data_only_unidentifiable_combinations: List[Dict[str, float]] = field(default_factory=list)
    data_only_inactive_parameters: Tuple[str, ...] = ()

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "parameters": dict(self.parameters),
            "standard_errors": dict(self.standard_errors),
            "relative_standard_errors": dict(self.relative_standard_errors),
            "free_parameter_names": list(self.free_parameter_names),
            "fixed_or_tied_parameters": dict(self.fixed_or_tied_parameters),
            "covariance_matrix": self.covariance_matrix.tolist(),
            "correlation_matrix": self.correlation_matrix.tolist(),
            "n_data": self.n_data,
            "n_free": self.n_free,
            "dof": self.dof,
            "rss": self.rss,
            "rms_residual": self.rms_residual,
            "chi2": self.chi2,
            "chi2_red": self.chi2_red,
            "aic": self.aic,
            "bic": self.bic,
            "residual_mode": self.residual_mode,
            "jacobian_singular_values": list(self.jacobian_singular_values),
            "condition_number": self.condition_number,
            "inactive_parameters": list(self.inactive_parameters),
            "unidentifiable_combinations": list(self.unidentifiable_combinations),
            "product_degeneracies": [list(p) for p in self.product_degeneracies],
            "band_rms_by_dataset": dict(self.band_rms_by_dataset),
            "multistart_dispersion": dict(self.multistart_dispersion),
            "n_starts_converged": self.n_starts_converged,
            "converged": self.converged,
            "n_iterations": self.n_iterations,
            "warnings": list(self.warnings),
        }


def _resolved_step_scale(
    resid_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    scale: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    roundoff_scale: np.ndarray | None,
    *,
    step_fac: float = 1.0e-6,
) -> np.ndarray:
    """
    Enlarges the step scale of every parameter until the centered difference moves the residuals by more than
    1e5 rounding units. A fitted value close to zero (1e-11 instead of 0) says nothing about the scale of the parameter.
    """
    out = np.maximum(np.abs(np.asarray(scale, dtype=np.float64)), np.abs(x)).copy()
    if roundoff_scale is None:
        return out
    ref = max(1.0e-300, float(np.linalg.norm(np.asarray(roundoff_scale, dtype=np.float64))))
    r0 = np.asarray(resid_fn(x.copy()), dtype=np.float64)
    for k in range(x.size):
        if float(upper[k]) - float(lower[k]) <= 0.0:
            continue

        def changes(h: float) -> Tuple[float, float]:
            xp, xm = x.copy(), x.copy()
            xp[k], xm[k] = min(float(upper[k]), x[k] + h), max(float(lower[k]), x[k] - h)
            rp, rm = np.asarray(resid_fn(xp), dtype=np.float64), np.asarray(resid_fn(xm), dtype=np.float64)
            if not (np.all(np.isfinite(rp)) and np.all(np.isfinite(rm))):
                return math.inf, math.inf
            return float(np.linalg.norm(rp - rm)), float(np.linalg.norm(rp - r0) + np.linalg.norm(rm - r0))

        scale_k = float(out[k])
        for _ in range(60):
            centered, one_sided = changes(step_fac * scale_k)
            if one_sided >= 2.0e-11 * ref:
                # A direction with an even effect only (no slope) stays unidentifiable: its step is not enlarged.
                if math.isfinite(one_sided) and centered >= 0.1 * one_sided:
                    out[k] = scale_k
                break
            scale_k *= 10.0
    return out


def _finite_difference_jacobian(
    resid_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    r0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    centered: bool = False,
    rel_step: float | None = None,
    x_scale: np.ndarray | None = None,
    r_roundoff_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Computes bounded forward (`O(h)`) or centered (`O(h^2)`) finite-difference Jacobian `dr / dx`."""
    p = x.size
    n = r0.size
    j_mat = np.zeros((n, p), dtype=np.float64)
    step_fac = float(rel_step if rel_step is not None else (1.0e-6 if centered else 1.4901161193847656e-8))
    ref_r = (
        np.maximum(1.0e-300, np.maximum(np.asarray(r_roundoff_scale, dtype=np.float64).reshape(-1), np.abs(r0)))
        if (r_roundoff_scale is not None and n > 0)
        else None
    )
    for k in range(p):
        xk = float(x[k])
        ref_mag = abs(xk)
        if x_scale is not None and k < x_scale.size:
            ref_mag = max(ref_mag, abs(float(x_scale[k])))
        h = step_fac * ref_mag if ref_mag > 1.0e-30 else max(step_fac, 1.0e-6)
        lo_k, hi_k = float(lower[k]), float(upper[k])
        dr: np.ndarray | None = None
        denom = 1.0
        if centered and (xk - h >= lo_k) and (xk + h <= hi_k):
            xp = x.copy()
            xm = x.copy()
            xp[k] = xk + h
            xm[k] = xk - h
            dr = resid_fn(xp) - resid_fn(xm)
            denom = 2.0 * h
        else:
            if xk + h <= hi_k:
                xp = x.copy()
                xp[k] = xk + h
                dr = resid_fn(xp) - r0
                denom = h
            elif xk - h >= lo_k:
                xm = x.copy()
                xm[k] = xk - h
                dr = r0 - resid_fn(xm)
                denom = h
            else:
                span = hi_k - lo_k
                if span > 1.0e-15:
                    xp = x.copy()
                    xm = x.copy()
                    xp[k] = hi_k
                    xm[k] = lo_k
                    dr = resid_fn(xp) - resid_fn(xm)
                    denom = span
        if dr is not None:
            if ref_r is not None and float(np.max(np.abs(dr) / ref_r)) <= 5.0e-15:
                j_mat[:, k] = 0.0
            else:
                j_mat[:, k] = dr / denom
    return j_mat


@dataclass
class NelderMeadResult:
    """Result of `nelder_mead_minimize`."""

    x: np.ndarray
    fun: float
    n_iter: int
    n_eval: int
    converged: bool


def nelder_mead_minimize(
    fn: Callable[[np.ndarray], float],
    x0: Sequence[float] | np.ndarray,
    step: float | Sequence[float] | np.ndarray = 0.1,
    *,
    bounds: Tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray] | None = None,
    max_iter: int = 200,
    tol: float = 1.0e-7,
    callback: Callable[[int, np.ndarray, float], None] | None = None,
) -> NelderMeadResult:
    """
    Deterministic bounded Nelder-Mead simplex minimizer (pure NumPy), for objectives without usable derivatives:
    noisy or piecewise ones, or ones that are expensive and only need a few dozen evaluations.

    The initial simplex is `x0` plus `step` along each axis (stepping back instead where that would leave the box).
    Reflection 1, expansion 2, inside and outside contraction 1/2, shrink 1/2 toward the best vertex; every trial
    point is clipped into `bounds = (lo, hi)` (unbounded by default). Stops after `max_iter` iterations or when both
    the spread of the function values and the simplex size fall below `tol`. `callback(iteration, x_best, f_best)`
    is called after each iteration, e.g. to print progress. Fit in transformed variables (logarithms of positive
    parameters, for example) when the scales differ by orders of magnitude.
    """
    x_start = np.asarray(x0, dtype=np.float64).reshape(-1)
    n_dim = int(x_start.size)
    if n_dim == 0:
        raise ValueError("x0 must not be empty")
    steps = np.broadcast_to(np.asarray(step, dtype=np.float64), (n_dim,)).copy()
    if bounds is None:
        lo = np.full(n_dim, -np.inf)
        hi = np.full(n_dim, np.inf)
    else:
        lo = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (n_dim,)).copy()
        hi = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (n_dim,)).copy()
        if np.any(lo > hi):
            raise ValueError("bounds must satisfy lo <= hi")
    n_eval = 0

    def _f(x: np.ndarray) -> float:
        nonlocal n_eval
        n_eval += 1
        return float(fn(x))

    def _make_simplex(center: np.ndarray, step_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        simp = np.zeros((n_dim + 1, n_dim), dtype=np.float64)
        simp[0] = np.clip(center, lo, hi)
        for k in range(n_dim):
            xk = simp[0].copy()
            delta = float(step_vec[k])
            if xk[k] + delta <= hi[k]:
                xk[k] += delta
            elif xk[k] - delta >= lo[k]:
                xk[k] -= delta
            else:
                # Pick whichever boundary is farther
                xk[k] = hi[k] if (hi[k] - xk[k]) >= (xk[k] - lo[k]) else lo[k]
            simp[k + 1] = np.clip(xk, lo, hi)
        fv = np.array([_f(v) for v in simp], dtype=np.float64)
        return simp, fv

    x_init = np.clip(x_start, lo, hi)
    simplex, f_vals = _make_simplex(x_init, steps)
    converged = False
    n_done = 0
    has_bounds = bounds is not None and (bool(np.any(np.isfinite(lo))) or bool(np.any(np.isfinite(hi))))
    box_scale = np.where(
        np.isfinite(lo) & np.isfinite(hi),
        np.maximum(hi - lo, 0.0),
        np.maximum(np.abs(steps), np.maximum(np.abs(x_init), 1.0)),
    )
    box_scale = np.where(box_scale > 0.0, box_scale, 1.0)

    for it in range(int(max_iter)):
        order = np.argsort(f_vals)
        simplex = simplex[order]
        f_vals = f_vals[order]
        if float(np.max(np.abs(f_vals - f_vals[0]))) <= tol and float(np.max(np.abs(simplex[1:] - simplex[0]))) <= tol:
            if has_bounds:
                # Guard against boundary simplex collapse: probe feasible coordinate directions
                # using box-span-relative step sizes, restarting until no further descent exists.
                xb = simplex[0].copy()
                fb = float(f_vals[0])
                improved = False
                for k in range(n_dim):
                    bk = float(box_scale[k])
                    move_tol_k = 1.0e-12 * bk
                    probe_scales = (max(1.0e-5 * bk, 10.0 * tol), max(1.0e-8 * bk, 0.5 * tol))
                    for sgn in (1.0, -1.0):
                        found_dir = False
                        for ph in probe_scales:
                            xk_val = float(np.clip(xb[k] + sgn * ph, lo[k], hi[k]))
                            if abs(xk_val - xb[k]) <= move_tol_k:
                                continue
                            xt = xb.copy()
                            xt[k] = xk_val
                            ft = _f(xt)
                            if ft < fb - 1.0e-12 * max(1.0, abs(fb)):
                                xb, fb = xt, ft
                                step_ls = sgn * max(ph, 0.1 * abs(float(steps[k])))
                                min_ls = max(0.5 * tol, 1.0e-10 * bk)
                                while abs(step_ls) >= min_ls:
                                    xt2 = xb.copy()
                                    xt2[k] = float(np.clip(xb[k] + step_ls, lo[k], hi[k]))
                                    if abs(xt2[k] - xb[k]) > move_tol_k:
                                        ft2 = _f(xt2)
                                        if ft2 < fb:
                                            xb, fb = xt2, ft2
                                            step_ls *= 1.5
                                            continue
                                    step_ls *= 0.4
                                improved = True
                                found_dir = True
                                break
                        if found_dir:
                            break
                if improved:
                    cur_steps = np.maximum(1.0e-3 * box_scale, 0.25 * np.abs(steps))
                    simplex, f_vals = _make_simplex(xb, cur_steps)
                    n_done += 1
                    continue
            converged = True
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = np.clip(centroid + (centroid - simplex[-1]), lo, hi)
        fr = _f(xr)
        if fr < f_vals[0]:
            xe = np.clip(centroid + 2.0 * (xr - centroid), lo, hi)
            fe = _f(xe)
            if fe < fr:
                simplex[-1], f_vals[-1] = xe, fe
            else:
                simplex[-1], f_vals[-1] = xr, fr
        elif fr < f_vals[-2]:
            simplex[-1], f_vals[-1] = xr, fr
        else:
            if fr < f_vals[-1]:
                xc = np.clip(centroid + 0.5 * (xr - centroid), lo, hi)
            else:
                xc = np.clip(centroid + 0.5 * (simplex[-1] - centroid), lo, hi)
            fc = _f(xc)
            if fc < f_vals[-1]:
                simplex[-1], f_vals[-1] = xc, fc
            else:
                for k in range(1, n_dim + 1):
                    simplex[k] = np.clip(0.5 * (simplex[0] + simplex[k]), lo, hi)
                    f_vals[k] = _f(simplex[k])
        n_done += 1
        if callback is not None:
            ib = int(np.argmin(f_vals))
            callback(it, simplex[ib].copy(), float(f_vals[ib]))
    best_i = int(np.argmin(f_vals))
    return NelderMeadResult(x=simplex[best_i].copy(), fun=float(f_vals[best_i]), n_iter=n_done,
                            n_eval=n_eval, converged=converged)


def levenberg_marquardt_least_squares(
    resid_fn: Callable[[np.ndarray], np.ndarray],
    x0: Sequence[float] | np.ndarray,
    *,
    lower: Sequence[float] | np.ndarray | None = None,
    upper: Sequence[float] | np.ndarray | None = None,
    max_iter: int = 150,
    ftol: float = 1.0e-11,
    xtol: float = 1.0e-11,
    gtol: float = 1.0e-11,
    subspace_svd_tol: float | None = None,
    r_roundoff_scale: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Shared pure-NumPy box-constrained damped Levenberg-Marquardt nonlinear least-squares solver
    (Nielsen smooth damping schedule + final `O(h^2)` centered-difference Jacobian polish).
    If `subspace_svd_tol` is provided, steps strictly orthogonal to any rank-deficient Jacobian
    nullspace (`sigma_k <= subspace_svd_tol * sigma_max`, minimum-norm Gauss-Newton step).
    """
    x = np.asarray(x0, dtype=np.float64).reshape(-1).copy()
    p = x.size
    lo = np.full(p, -np.inf, dtype=np.float64) if lower is None else np.asarray(lower, dtype=np.float64).reshape(p)
    hi = np.full(p, +np.inf, dtype=np.float64) if upper is None else np.asarray(upper, dtype=np.float64).reshape(p)
    if np.any(lo > hi):
        raise ValueError("Invalid parameter bounds: lower > upper.")
    x = np.clip(x, lo, hi)

    r = np.asarray(resid_fn(x), dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(r)):
        raise ValueError("Initial residual vector contains NaN or Inf.")
    cost = 0.5 * float(np.dot(r, r))
    if p == 0:
        return {
            "x": x,
            "fun": r,
            "jac": np.zeros((r.size, 0), dtype=np.float64),
            "cost": cost,
            "converged": True,
            "n_iter": 0,
        }

    x_init_ref = x.copy()
    x_scale = np.abs(x_init_ref)
    j_mat = _finite_difference_jacobian(
        resid_fn, x, r, lo, hi, centered=(subspace_svd_tol is not None), x_scale=x_scale,
        r_roundoff_scale=r_roundoff_scale,
    )
    lam = 1.0e-3
    nu = 2.0
    converged = False
    it_used = 0

    for it in range(1, int(max_iter) + 1):
        it_used = it
        x_scale = np.maximum(x_scale, np.abs(x))
        grad = j_mat.T @ r
        col_norms = np.linalg.norm(j_mat, axis=0)
        r_norm = float(np.linalg.norm(r))

        # Active-bound KKT projected gradient (parameter-scale-relative, never absolute 1e-12)
        lo_fin = np.isfinite(lo)
        hi_fin = np.isfinite(hi)
        lo_safe = np.where(lo_fin, lo, 0.0)
        hi_safe = np.where(hi_fin, hi, 0.0)
        bound_scale_lo = np.maximum(np.abs(lo_safe), x_scale)
        bound_scale_hi = np.maximum(np.abs(hi_safe), x_scale)
        at_lo = lo_fin & ((x <= lo_safe) | (x <= lo_safe + 1.0e-12 * bound_scale_lo))
        at_hi = hi_fin & ((x >= hi_safe) | (x >= hi_safe - 1.0e-12 * bound_scale_hi))
        pinned = (at_lo & (grad >= 0.0)) | (at_hi & (grad <= 0.0))
        free_mask = ~pinned
        g_proj = np.where(free_mask, grad, 0.0)

        if r_norm <= 1.0e-30:
            converged = True
            break
        # Scale column norms by parameter scale so active-column pruning is invariant to parameter/data units
        raw_pscale = np.maximum(np.abs(x), x_scale)
        param_scales = np.where(raw_pscale > 0.0, raw_pscale, 1.0)
        scaled_col_norms = col_norms * param_scales
        max_scaled_col = float(np.max(scaled_col_norms[free_mask])) if np.any(free_mask) else 0.0
        col_thresh = (1.0e-8 * max(1.0e-300, max_scaled_col)) if subspace_svd_tol is not None else 0.0
        active_cols = free_mask & (col_norms > 0.0) & (scaled_col_norms > col_thresh)
        if not np.any(active_cols):
            converged = True
            break
        rel_grad = np.max(np.abs(g_proj[active_cols]) / (col_norms[active_cols] * r_norm))
        if float(rel_grad) <= gtol:
            converged = True
            break

        # Column-equilibrated LM step on free (non-pinned) variables: J_eq = J_free @ D^{-1}
        free_idx = np.where(active_cols)[0]
        d_sub = col_norms[free_idx]
        j_eq = j_mat[:, free_idx] / d_sub[None, :]
        g_eq = j_eq.T @ r

        if subspace_svd_tol is not None:
            u_s, s_vals, vt_s = np.linalg.svd(j_eq, full_matrices=False)
            s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
            keep_m = s_vals > float(subspace_svd_tol) * max(1.0e-15, s_max)
            if not np.any(keep_m):
                converged = True
                break
            s_k = s_vals[keep_m]
            ut_r = u_s[:, keep_m].T @ r
            step_eq = -(vt_s[keep_m, :].T @ ((s_k / (s_k * s_k + lam)) * ut_r))
            step = np.zeros(p, dtype=np.float64)
            step[free_idx] = step_eq / d_sub
        else:
            jtj_eq = j_eq.T @ j_eq
            try:
                step_eq = np.linalg.solve(jtj_eq + lam * np.eye(free_idx.size, dtype=np.float64), -g_eq)
            except np.linalg.LinAlgError:
                u_s, s_vals, vt_s = np.linalg.svd(j_eq, full_matrices=False)
                step_eq = -(vt_s.T @ ((s_vals / (s_vals * s_vals + max(lam, 1.0e-12))) * (u_s.T @ r)))

            step = np.zeros(p, dtype=np.float64)
            step[free_idx] = step_eq / d_sub

        x_cand = np.clip(x + step, lo, hi)
        d_eff = x_cand - x
        rel_step = (
            float(np.max(np.abs(d_eff) / np.maximum(1.0e-300, np.maximum(np.abs(x), x_scale))))
            if p > 0
            else 0.0
        )
        if float(np.linalg.norm(d_eff)) <= xtol * max(1.0e-300, float(np.linalg.norm(x))) and rel_step <= xtol:
            converged = True
            break

        try:
            r_cand = np.asarray(resid_fn(x_cand), dtype=np.float64).reshape(-1)
            cand_ok = bool(np.all(np.isfinite(r_cand)))
        except Exception:
            cand_ok = False
            r_cand = r

        if not cand_ok:
            lam *= nu
            nu = min(64.0, nu * 2.0)
            continue

        cost_cand = 0.5 * float(np.dot(r_cand, r_cand))
        actual_red = cost - cost_cand
        j_deff = j_mat @ d_eff
        pred_red = -float(np.dot(grad, d_eff) + 0.5 * np.dot(j_deff, j_deff))

        if actual_red > 0.0 and pred_red > 0.0:
            rho_gain = actual_red / pred_red
            x = x_cand
            r = r_cand
            prev_cost = cost
            cost = cost_cand
            if actual_red <= ftol * max(1.0e-30, prev_cost) and rel_step <= 10.0 * xtol:
                converged = True
                break
            lam = max(1.0e-13, lam * max(1.0 / 3.0, 1.0 - (2.0 * rho_gain - 1.0) ** 3))
            nu = 2.0
            # Switch to centered Jacobian when close to optimum for superlinear final polish
            use_cent = (subspace_svd_tol is not None) or (actual_red < 1.0e-5 * max(1.0e-30, prev_cost))
            x_scale = np.maximum(x_scale, np.abs(x))
            j_mat = _finite_difference_jacobian(
                resid_fn, x, r, lo, hi, centered=use_cent, x_scale=x_scale,
                r_roundoff_scale=r_roundoff_scale,
            )
        else:
            lam *= nu
            nu = min(64.0, nu * 2.0)
            if lam > 1.0e16:
                break

    # Final O(h^2) centered Jacobian at optimum using fitted parameter magnitudes (not start-value history)
    x_scale_final = np.where(np.abs(x) > 1.0e-30, np.abs(x), x_scale)
    x_scale_final = _resolved_step_scale(
        resid_fn,
        x,
        x_scale_final,
        lo,
        hi,
        r_roundoff_scale
        if r_roundoff_scale is not None
        else np.full(r.size, max(1.0e-300, float(np.max(np.abs(r))) if r.size else 0.0)),
    )
    j_final = _finite_difference_jacobian(
        resid_fn, x, r, lo, hi, centered=True, x_scale=x_scale_final, r_roundoff_scale=r_roundoff_scale
    )
    return {
        "x": x,
        "fun": r,
        "jac": j_final,
        "cost": cost,
        "converged": converged,
        "n_iter": it_used,
    }


def _audit_jacobian_identifiability(
    j_phys: np.ndarray,
    free_names: Sequence[str],
    x_phys: np.ndarray,
    *,
    rank_tol: float = 1.0e-7,
) -> Dict[str, Any]:
    """
    Audits the `N x P` physical Jacobian `dr / d theta` in scale-normalized coordinates
    `s_k = |theta_k|` (when `|theta_k| > 1e-4`, else `1.0`), separating:
      - `inactive_parameters`: columns with zero norm (`||J_scaled[:, k]|| <= rank_tol * max_col`),
      - `active_rank`, `singular_values`, `right_singular_vectors`,
      - `unidentifiable_combinations` & `product_degeneracies` (via RREF-cleaned nullvectors),
      - `suggested_parameters_to_fix`: concrete subset of parameters whose fixation restores full rank!
    """
    p = len(free_names)
    if p == 0:
        return {
            "scales": np.zeros(0, dtype=np.float64),
            "singular_values": (),
            "right_singular_vectors": np.zeros((0, 0), dtype=np.float64),
            "rank": 0,
            "is_full_rank": True,
            "condition_number": 1.0,
            "inactive_parameters": (),
            "unidentifiable_combinations": [],
            "product_degeneracies": [],
            "suggested_parameters_to_fix": [],
        }

    scales = np.where(np.abs(x_phys) > 1.0e-30, np.abs(x_phys), 1.0)
    raw_col_norms = np.linalg.norm(j_phys, axis=0)
    # A column is inactive only when its derivative is genuinely zero / buried in numerical roundoff,
    # NEVER because |x_phys[k]| is near zero or because another parameter has different physical units!
    inactive_idx = [i for i in range(p) if not math.isfinite(float(raw_col_norms[i])) or float(raw_col_norms[i]) <= 1.0e-300]
    active_idx = [i for i in range(p) if i not in set(inactive_idx)]
    inactive_names = tuple(free_names[i] for i in inactive_idx)

    # Column-normalize active columns directly by their own physical norm for unit- & zero-invariant collinearity audit
    j_colnorm = np.zeros_like(j_phys)
    if active_idx:
        j_colnorm[:, active_idx] = j_phys[:, active_idx] / raw_col_norms[active_idx][None, :]
    _, s_all, vh_all = np.linalg.svd(j_colnorm, full_matrices=True)
    s_max = float(s_all[0]) if s_all.size > 0 else 0.0
    rank_tot = int(np.sum(s_all > float(rank_tol) * max(1.0e-15, s_max)))
    cond_num = (s_max / float(s_all[-1])) if (s_all.size > 0 and float(s_all[-1]) > 1.0e-30) else float("inf")

    unidentifiable: List[Dict[str, float]] = []
    prod_deg: List[Tuple[str, str]] = []
    suggested_fix: List[str] = list(inactive_names)

    if active_idx:
        j_act = j_colnorm[:, active_idx]
        _, s_act, vh_act = np.linalg.svd(j_act, full_matrices=True)
        s_act_max = float(s_act[0]) if s_act.size > 0 else 0.0
        rank_act = int(np.sum(s_act > float(rank_tol) * max(1.0e-15, s_act_max)))
        if rank_act < len(active_idx):
            cn_act = raw_col_norms[active_idx]
            scales_act = scales[active_idx]
            # Convert unit-column nullvectors u (with sum_k u_k J_k / ||J_k|| = 0) to physical d theta_k = u_k / ||J_k||
            vh_phys_raw = vh_act[rank_act:, :] / cn_act[None, :]
            # 1) Relative-perturbation RREF (d theta_k / s_k) cleanly isolates product degeneracies theta_i * theta_j
            vh_rel_raw = vh_phys_raw / scales_act[None, :]
            rel_norms = np.maximum(1.0e-300, np.linalg.norm(vh_rel_raw, axis=1, keepdims=True))
            vh_null_rel = _rref_nullspace_clean(vh_rel_raw / rel_norms, tol=1.0e-3)
            for row_v in vh_null_rel:
                nz_rel = [
                    (free_names[active_idx[k]], float(row_v[k]), abs(float(x_phys[active_idx[k]])) > 1.0e-4)
                    for k in range(len(active_idx))
                    if abs(float(row_v[k])) > 1.0e-3
                ]
                if len(nz_rel) == 2 and nz_rel[0][2] and nz_rel[1][2]:
                    (n1, c1, _), (n2, c2, _) = nz_rel[0], nz_rel[1]
                    if abs(abs(c1) - abs(c2)) <= 1.0e-2 * max(abs(c1), abs(c2)) and (c1 * c2 < 0.0):
                        pair_s = (min(n1, n2), max(n1, n2))
                        if pair_s not in prod_deg:
                            prod_deg.append(pair_s)

            # 2) Physical-perturbation RREF (d theta_k) cleanly isolates additive/trace & component degeneracies
            row_norms = np.maximum(1.0e-300, np.linalg.norm(vh_phys_raw, axis=1, keepdims=True))
            vh_null_phys = _rref_nullspace_clean(vh_phys_raw / row_norms, tol=1.0e-3)
            for row_p in vh_null_phys:
                nz = [
                    (free_names[active_idx[k]], float(row_p[k]))
                    for k in range(len(active_idx))
                    if abs(float(row_p[k])) > 1.0e-3
                ]
                if not nz:
                    continue
                unidentifiable.append({nm: round(val, 6) for nm, val in nz})
                cand_fix = nz[-1][0]
                if cand_fix not in suggested_fix:
                    suggested_fix.append(cand_fix)

    for nm_in in inactive_names:
        unidentifiable.append({nm_in: 1.0})

    return {
        "scales": scales,
        "singular_values": tuple(float(x) for x in s_all),
        "right_singular_vectors": vh_all,
        "rank": rank_tot,
        "is_full_rank": (rank_tot == p),
        "condition_number": cond_num,
        "inactive_parameters": inactive_names,
        "unidentifiable_combinations": unidentifiable,
        "product_degeneracies": prod_deg,
        "suggested_parameters_to_fix": suggested_fix,
    }


def _compute_band_rms(
    x_vals: np.ndarray | None,
    res_vec: np.ndarray,
    bands: Sequence[Tuple[str, float, float]],
) -> Dict[str, float]:
    out: Dict[str, float] = {"all": float(np.sqrt(np.mean(res_vec * res_vec)))} if res_vec.size > 0 else {"all": 0.0}
    if x_vals is None or x_vals.size != res_vec.size:
        return out
    for lbl, lo, hi in bands:
        if math.isinf(hi):
            m = x_vals >= lo
        else:
            m = (x_vals >= lo) & (x_vals < hi)
        if np.any(m):
            out[lbl] = float(np.sqrt(np.mean(res_vec[m] ** 2)))
    return out


_DEFAULT_TEMP_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("1.8-5", 1.8, 5.0),
    ("T<20", 0.0, 20.0),
    ("20-60", 20.0, 60.0),
    ("60-150", 60.0, 150.0),
    (">150", 150.0, float("inf")),
)


def _match_single_ion_level_by_label(
    ion_res: SingleIonResult,
    target_label: str,
    *,
    unit: str = "cm-1",
) -> Tuple[float, int]:
    """
    Matches an experimental level or splitting label (e.g. `'2E(Ebar)'`, `'2E(2Abar)'`, `'R1'`,
    `'R2'`, `'4T2'`, `'4A2 ZFS 2D'`) against `SingleIonResult.level_table()` **by F3 symmetry label**
    rather than raw eigenvalue index, returning `(predicted_value_in_unit, matched_multiplet_index)`.
    """
    lt = ion_res.level_table()
    s = str(target_label).strip()
    s_low = s.lower()

    # Special ground-state ZFS 2D observable: E(+-3/2) - E(+-1/2) along the principal axis
    # of the projected S = 3/2 ^4A_2 ZFS tensor (refusing non-^4A_2 ground multiplets).
    if "zfs" in s_low or "2d" in s_low:
        evals_mev = np.asarray(ion_res.energies_meV, dtype=np.float64)
        if evals_mev.size < 4:
            raise ValueError(
                f"Label {target_label!r} requires a 4-state S = 3/2 (^4A_2) ground quartet, "
                f"got Hilbert dimension {evals_mev.size}."
            )
        # Verify the ground manifold is an isolated S = 3/2 (^4A_2) quartet
        quartet_spread = float(evals_mev[3] - evals_mev[0])
        if evals_mev.size > 4:
            gap_above = float(evals_mev[4] - evals_mev[3])
            if gap_above <= 5.0 * max(1.0e-4, quartet_spread):
                raise ValueError(
                    f"Label {target_label!r} requires an isolated 4-state ^4A_2 (S = 3/2) ground quartet, "
                    f"but the 5th level lies only {gap_above:.4g} meV above the 4th (quartet spread {quartet_spread:.4g} meV)."
                )
        v4 = np.asarray(ion_res.eigenvectors[:, :4], dtype=np.complex128)
        s_full = getattr(ion_res.model, "spin_operators", None)
        if s_full is None and all(hasattr(ion_res.model, ax) for ax in ("Sx", "Sy", "Sz")):
            s_full = (ion_res.model.Sx, ion_res.model.Sy, ion_res.model.Sz)
        if s_full is None:
            raise ValueError(
                f"Label {target_label!r} requires physical spin operators on the single-ion model to identify S = 3/2 (^4A_2)."
            )
        s4 = [0.5 * ((v4.conj().T @ s_full[a] @ v4) + (v4.conj().T @ s_full[a] @ v4).conj().T) for a in range(3)]
        s2_op = s4[0] @ s4[0] + s4[1] @ s4[1] + s4[2] @ s4[2]
        s2_evals = np.linalg.eigvalsh(0.5 * (s2_op + s2_op.conj().T))
        if float(np.max(np.abs(s2_evals - 3.75))) > 0.35:
            raise ValueError(
                f"Label {target_label!r} requires a ^4A_2 (S = 3/2, S(S+1) = 3.75) ground multiplet, "
                f"got projected S^2 eigenvalues {np.round(s2_evals, 3).tolist()}."
            )
        # Check C3 label match first if present, otherwise extract signed 2D from the projected S = 3/2 ZFS tensor
        eb_row = next((r for r in lt[:3] if r.get("cubic_parent") == "4A2" and r.get("c3_irrep") == "Ebar"), None)
        ab_row = next((r for r in lt[:3] if r.get("cubic_parent") == "4A2" and r.get("c3_irrep") == "2Abar"), None)
        if eb_row is not None and ab_row is not None:
            de_mev = float(ab_row["energy_meV"] - eb_row["energy_meV"])
            return convert_energy(de_mev, "meV", unit), int(ab_row["multiplet_index"])

        h4 = np.diag(evals_mev[:4].astype(np.complex128))
        h4_tr = h4 - (np.trace(h4) / 4.0) * np.eye(4, dtype=np.complex128)
        d_ten = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            d_ten[a, a] = float(np.real(np.trace(h4_tr @ (s4[a] @ s4[a])))) / 6.0
            for b in range(a + 1, 3):
                ab = float(np.real(np.trace(h4_tr @ (s4[a] @ s4[b] + s4[b] @ s4[a])))) / 12.0
                d_ten[a, b] = d_ten[b, a] = ab
        if float(np.linalg.norm(d_ten)) <= 1.0e-15:
            return 0.0, 1
        d_evals, d_vecs = np.linalg.eigh(d_ten)
        gaps_p = [
            abs(d_evals[0] - 0.5 * (d_evals[1] + d_evals[2])),
            abs(d_evals[1] - 0.5 * (d_evals[0] + d_evals[2])),
            abs(d_evals[2] - 0.5 * (d_evals[0] + d_evals[1])),
        ]
        n_ax = d_vecs[:, int(np.argmax(gaps_p))]
        sn = n_ax[0] * s4[0] + n_ax[1] * s4[1] + n_ax[2] * s4[2]
        sn2_diag = np.real(np.diag(sn @ sn))
        ord_sn2 = np.argsort(sn2_diag)
        e_half = 0.5 * float(evals_mev[ord_sn2[0]] + evals_mev[ord_sn2[1]])
        e_three_half = 0.5 * float(evals_mev[ord_sn2[2]] + evals_mev[ord_sn2[3]])
        de_mev = e_three_half - e_half
        return convert_energy(de_mev, "meV", unit), 1

    # Parse target (cubic_parent, optional c3_irrep, optional occurrence rank)
    want_parent: str | None = None
    want_c3: str | None = None
    if "r1" in s_low or "2e(ebar)" in s_low:
        want_parent, want_c3 = "2E", "Ebar"
    elif "r2" in s_low or "2e(2abar)" in s_low:
        want_parent, want_c3 = "2E", "2Abar"
    else:
        m_lbl = re.match(r"^([0-9][A-Za-z0-9_]+)(?:\(([A-Za-z0-9_+\-\s]+)\))?", s)
        if m_lbl:
            want_parent = m_lbl.group(1)
            want_c3 = m_lbl.group(2).strip() if m_lbl.group(2) else None

    for row in lt:
        if row.get("label") == s:
            return convert_energy(float(row["energy_meV"]), "meV", unit), int(row["multiplet_index"])
        if want_parent and row.get("cubic_parent") == want_parent:
            if want_c3 is None or row.get("c3_irrep") == want_c3:
                return convert_energy(float(row["energy_meV"]), "meV", unit), int(row["multiplet_index"])

    raise KeyError(
        f"Could not match symmetry label {target_label!r} in SingleIonResult.level_table(); "
        f"available labels: {[r.get('label') for r in lt[:12]]}"
    )


def run_declarative_fit(
    spec: Mapping[str, Any],
    *,
    n_starts: int | None = None,
    seed: int = 42,
    rank_tol: float = 1.0e-7,
    refuse_on_rank_deficiency: bool = True,
    max_iter: int = 150,
    x_bands: Sequence[Tuple[str, float, float]] = _DEFAULT_TEMP_BANDS,
) -> FitCertificate:
    """
    Executes a declarative multi-dataset nonlinear least-squares fit (`F6`) and emits a verified
    `FitCertificate` (or raises `FitRefusalError` with parameter-fix suggestions when underdetermined
    or rank-deficient).

    Declarative `spec` schema:
    ```python
    {
        "parameters": {
            "p1": {"init": 0.4, "min": 0.0, "max": 2.0},
            "B1": {"init": 37.0, "min": 1e-3, "log_scale": True},
            "Delta1": {"init": 267.6168, "fixed": True},
            "alpha": {"init": 1.0, "min": 0.01, "scope": "per_dataset"},
            "two_p1": {"tie": "2 * p1"},
        },
        "datasets": [
            {
                "name": "N1/R",
                "data": loaded_dataset_or_manifest_or_dict,
                "x_col": "T_K", "y_col": "value", "sigma_col": "sigma",
                "group_col": "sweep",  # optional: expands into per-group sub-datasets for scope="per_dataset"
                "model": callable_or_rate_engine_or_single_ion_spec_dict,
                "observable": "N1/R",
            },
            ...
        ],
        "residual": "log",  # "linear" or "log" (or dict {"mode": "log", "scale_cov": "auto"})
    }
    ```
    """
    valid_top_keys = {
        "parameters", "datasets", "residual", "priors",
        "n_starts", "initial_guesses", "name", "description", "metadata",
    }
    unk_top = sorted(set(spec.keys()) - valid_top_keys)
    if unk_top:
        raise ValueError(
            f"Unknown top-level key(s) in run_declarative_fit spec: {unk_top}; "
            f"supported keys: {sorted(valid_top_keys)}."
        )
    raw_params = spec.get("parameters")
    if not isinstance(raw_params, Mapping) or len(raw_params) == 0:
        raise ValueError("run_declarative_fit spec['parameters'] must be a non-empty mapping.")
    raw_datasets = spec.get("datasets")
    if not isinstance(raw_datasets, Sequence) or len(raw_datasets) == 0:
        raise ValueError("run_declarative_fit spec['datasets'] must be a non-empty sequence.")

    def _parse_residual_mode(val: Any, context: str) -> Tuple[str, str | None]:
        if isinstance(val, Mapping):
            valid_res_keys = {"mode", "cov_scaling", "scale_cov"}
            unk_rk = sorted(set(val.keys()) - valid_res_keys)
            if unk_rk:
                raise ValueError(f"Unknown key(s) in {context}: {unk_rk}; expected {sorted(valid_res_keys)}.")
            mode_s = str(val.get("mode", "linear")).strip().lower()
            cov_s = str(val.get("cov_scaling", val.get("scale_cov", "auto"))).strip().lower()
        else:
            mode_s = str(val).strip().lower()
            cov_s = None
        if mode_s not in ("linear", "log"):
            raise ValueError(f"Unsupported residual mode {mode_s!r} in {context}; expected 'linear' or 'log'.")
        return mode_s, cov_s

    res_cfg = spec.get("residual", "linear")
    res_mode, cov_s_opt = _parse_residual_mode(res_cfg, "spec['residual']")
    cov_scaling = cov_s_opt if cov_s_opt is not None else "auto"
    if cov_scaling not in ("auto", "none", "mean", "chi2_red"):
        raise ValueError(f"Unsupported cov_scaling {cov_scaling!r}; expected 'auto', 'none', 'mean', or 'chi2_red'.")

    # 1. Normalize & expand datasets (splitting by `group_col` when per-sweep / per-group scope is used)
    checklist_all: List[Dict[str, Any]] = []
    warnings_all: List[str] = []
    expanded_ds: List[Dict[str, Any]] = []
    any_explicit_sigma = False

    valid_ds_keys = {
        "name", "data", "x", "y", "value", "T_K", "sigma", "weights", "labels",
        "x_col", "y_col", "sigma_col", "group_col", "scope_key", "filter",
        "model", "observable", "residual",
    }
    for idx_d, ds_entry_raw in enumerate(raw_datasets):
        dse = dict(ds_entry_raw)
        unk_ds = sorted(set(dse.keys()) - valid_ds_keys)
        if unk_ds:
            raise ValueError(
                f"Unknown key(s) in dataset {idx_d}: {unk_ds}; supported keys: {sorted(valid_ds_keys)}."
            )
        ds_res_raw = dse.get("residual", res_mode)
        if isinstance(ds_res_raw, Mapping) and ("cov_scaling" in ds_res_raw or "scale_cov" in ds_res_raw):
            raise ValueError(
                f"datasets[{idx_d}]['residual'] does not support 'cov_scaling'/'scale_cov'; "
                "specify 'cov_scaling' in the top-level spec['residual'] dictionary."
            )
        ds_res_mode, _ = _parse_residual_mode(ds_res_raw, f"datasets[{idx_d}]['residual']")
        data_src = dse.get("data")
        loaded_obj: LoadedDataset | None = None
        if isinstance(data_src, LoadedDataset):
            loaded_obj = data_src
        elif isinstance(data_src, (str, Path)):
            loaded_obj = load_dataset(data_src)
        elif isinstance(data_src, Mapping) and ("file" in data_src or "csv_text" in data_src or "levels" in data_src or "rows" in data_src):
            loaded_obj = load_dataset(data_src)

        if loaded_obj is not None:
            for ci in loaded_obj.assumption_checklist:
                if ci not in checklist_all:
                    checklist_all.append(ci)
            for w in loaded_obj.warnings:
                if w not in warnings_all:
                    warnings_all.append(w)

        base_name = str(dse.get("name", loaded_obj.name if loaded_obj is not None else f"dataset_{idx_d}"))
        group_col = dse.get("group_col")

        if loaded_obj is not None and loaded_obj.kind == "level_list":
            labels_l = [str(r["label"]) for r in loaded_obj.rows]
            y_arr = np.array([float(r["energy_cm_inv"]) for r in loaded_obj.rows], dtype=np.float64)
            has_sig = all(r.get("sigma_cm_inv") is not None for r in loaded_obj.rows)
            sig_arr = (
                np.array([float(r["sigma_cm_inv"]) for r in loaded_obj.rows], dtype=np.float64)
                if has_sig
                else None
            )
            if has_sig:
                any_explicit_sigma = True
            expanded_ds.append(
                {
                    "name": base_name,
                    "scope_key": str(dse.get("scope_key", base_name)),
                    "is_level_list": True,
                    "labels": labels_l,
                    "x": None,
                    "y": y_arr,
                    "sigma": sig_arr,
                    "weights": dse.get("weights"),
                    "model": dse["model"],
                    "observable": dse.get("observable"),
                    "residual": ds_res_mode,
                }
            )
            continue

        if loaded_obj is not None:
            sub_datasets: List[Tuple[str, LoadedDataset]] = []
            rs_filter = dse.get("filter")
            ds_work = loaded_obj.filter_rows(**rs_filter) if isinstance(rs_filter, Mapping) else loaded_obj
            if group_col:
                if str(group_col) not in ds_work.columns:
                    raise KeyError(
                        f"Declared group_col {group_col!r} not found in dataset {base_name!r}; "
                        f"available columns: {list(ds_work.columns)}."
                    )
                for gv in ds_work.group_values(str(group_col)):
                    sub_datasets.append((str(gv), ds_work.filter_rows(**{str(group_col): gv})))
            else:
                sub_datasets.append((str(dse.get("scope_key", base_name)), ds_work))

            x_col = str(dse.get("x_col", "T_K"))
            y_col = str(dse.get("y_col", "value"))
            explicit_sig_col = dse.get("sigma_col")
            if explicit_sig_col is not None and str(explicit_sig_col) not in ds_work.columns:
                raise KeyError(
                    f"Declared sigma_col {explicit_sig_col!r} not found in dataset {base_name!r}; "
                    f"available columns: {list(ds_work.columns)}."
                )
            sig_col = explicit_sig_col if explicit_sig_col is not None else ("sigma" if "sigma" in ds_work.columns else None)
            for sk, sub_ds in sub_datasets:
                if sub_ds.n_rows_kept == 0:
                    continue
                x_a = sub_ds.column_array(x_col)
                y_a = sub_ds.column_array(y_col)
                sig_a: np.ndarray | None = None
                if sig_col and sig_col in sub_ds.columns:
                    raw_s = [r.get(sig_col) for r in sub_ds.rows]
                    if all(v is not None and math.isfinite(float(v)) and float(v) > 0.0 for v in raw_s):
                        sig_a = np.array([float(v) for v in raw_s], dtype=np.float64)
                        any_explicit_sigma = True
                    else:
                        warnings_all.append(
                            f"non_positive_or_missing_sigma: dataset {base_name!r} column {sig_col!r} contains "
                            "missing, non-finite, or <= 0 uncertainty values; weights cannot be applied cleanly."
                        )
                expanded_ds.append(
                    {
                        "name": f"{base_name}:{sk}" if sk != base_name else base_name,
                        "scope_key": sk,
                        "is_level_list": False,
                        "labels": None,
                        "x": x_a,
                        "y": y_a,
                        "sigma": sig_a,
                        "weights": dse.get("weights"),
                        "model": dse["model"],
                        "observable": dse.get("observable"),
                        "residual": ds_res_mode,
                    }
                )
        else:
            # Inline x / y arrays (either top-level on dse or inside dse["data"] mapping,
            # honoring explicit x_col / y_col / sigma_col / group_col as documented)
            src_map = dict(data_src) if isinstance(data_src, Mapping) else dse
            y_key = (
                str(dse["y_col"])
                if dse.get("y_col") is not None
                else ("y" if "y" in src_map else ("value" if "value" in src_map else "y"))
            )
            x_key = (
                str(dse["x_col"])
                if dse.get("x_col") is not None
                else ("x" if "x" in src_map else ("T_K" if "T_K" in src_map else "x"))
            )
            explicit_sig_key = dse.get("sigma_col")
            if explicit_sig_key is not None and str(explicit_sig_key) not in src_map:
                raise KeyError(
                    f"Declared sigma_col {explicit_sig_key!r} not found in inline dataset {base_name!r}; "
                    f"available keys: {sorted(src_map.keys())}."
                )
            sig_key = str(explicit_sig_key) if explicit_sig_key is not None else "sigma"
            if y_key not in src_map or src_map[y_key] is None:
                raise KeyError(
                    f"Inline dataset {base_name!r} missing y-array key {y_key!r} (available keys: {sorted(src_map.keys())})."
                )
            y_a = np.asarray(src_map[y_key], dtype=np.float64).reshape(-1)
            x_a = (
                np.asarray(src_map[x_key], dtype=np.float64).reshape(-1)
                if src_map.get(x_key) is not None
                else None
            )
            labels_in = (
                list(src_map["labels"])
                if src_map.get("labels") is not None
                else (list(dse["labels"]) if dse.get("labels") is not None else None)
            )
            sig_a = (
                np.asarray(src_map[sig_key], dtype=np.float64).reshape(-1)
                if src_map.get(sig_key) is not None
                else None
            )
            if sig_a is not None:
                if np.any(~np.isfinite(sig_a)) or np.any(sig_a <= 0.0):
                    raise ValueError(
                        f"Inline dataset {base_name!r} contains non-positive or non-finite sigma values."
                    )
                any_explicit_sigma = True
            weights_raw = src_map.get("weights", dse.get("weights"))
            if group_col and labels_in is None:
                if str(group_col) not in src_map:
                    raise KeyError(
                        f"Declared group_col {group_col!r} not found in inline dataset {base_name!r}; "
                        f"available keys: {sorted(src_map.keys())}."
                    )
                g_col_arr = np.asarray([str(v) for v in src_map[str(group_col)]])
                g_vals = list(dict.fromkeys(g_col_arr.tolist()))
                w_arr = (
                    np.asarray(weights_raw, dtype=np.float64).reshape(-1)
                    if weights_raw is not None and np.ndim(weights_raw) > 0
                    else None
                )
                for gv in g_vals:
                    g_mask = g_col_arr == gv
                    if not np.any(g_mask):
                        continue
                    w_sub = (
                        w_arr[g_mask]
                        if (w_arr is not None and w_arr.size == y_a.size)
                        else weights_raw
                    )
                    expanded_ds.append(
                        {
                            "name": f"{base_name}:{gv}" if gv != base_name else base_name,
                            "scope_key": gv,
                            "is_level_list": False,
                            "labels": None,
                            "x": x_a[g_mask] if x_a is not None else None,
                            "y": y_a[g_mask],
                            "sigma": sig_a[g_mask] if sig_a is not None else None,
                            "weights": w_sub,
                            "model": dse["model"],
                            "observable": dse.get("observable"),
                            "residual": ds_res_mode,
                        }
                    )
            else:
                sk = str(dse.get("scope_key", base_name))
                expanded_ds.append(
                    {
                        "name": base_name,
                        "scope_key": sk,
                        "is_level_list": labels_in is not None,
                        "labels": labels_in,
                        "x": x_a,
                        "y": y_a,
                        "sigma": sig_a,
                        "weights": weights_raw,
                        "model": dse["model"],
                        "observable": dse.get("observable"),
                        "residual": ds_res_mode,
                    }
                )

    if not expanded_ds:
        raise ValueError("No non-empty datasets remained after filtering in run_declarative_fit.")

    scope_keys: List[str] = []
    for eds in expanded_ds:
        if eds["scope_key"] not in scope_keys:
            scope_keys.append(eds["scope_key"])

    # 2. Expand parameter specifications (global, per_dataset, fixed, tied, log_scale)
    free_specs: List[Dict[str, Any]] = []
    fixed_values: Dict[str, float] = {}
    tied_exprs: List[Tuple[str, str, str | None]] = []  # (full_key, expr_str, scope_key_or_None)
    per_ds_base_names: set[str] = set()

    valid_param_keys = {
        "init", "min", "max", "fixed", "tie", "scope", "log_scale",
        "init_by_dataset", "prior_mean", "prior_sigma", "prior_provenance",
        "prior_source", "unit", "notes",
    }
    for p_name, p_raw in raw_params.items():
        if isinstance(p_raw, (int, float)):
            p_cfg: Dict[str, Any] = {"init": float(p_raw)}
        elif isinstance(p_raw, Mapping):
            p_cfg = dict(p_raw)
            unk_pk = sorted(set(p_cfg.keys()) - valid_param_keys)
            if unk_pk:
                raise ValueError(
                    f"Unknown parameter key(s) for {p_name!r}: {unk_pk}; supported keys: {sorted(valid_param_keys)}."
                )
            has_pm = p_cfg.get("prior_mean") is not None
            has_ps = p_cfg.get("prior_sigma") is not None
            if has_pm != has_ps:
                raise ValueError(
                    f"Parameter {p_name!r} specifies {'prior_mean' if has_pm else 'prior_sigma'} "
                    f"without {'prior_sigma' if has_pm else 'prior_mean'}; both are required for a parameter prior."
                )
        else:
            raise TypeError(f"Parameter {p_name!r} spec must be a float or mapping, got {type(p_raw).__name__}.")
        scope = str(p_cfg.get("scope", "global")).strip().lower()
        if scope not in ("global", "per_dataset", "per_sweep", "per_group"):
            raise ValueError(f"Parameter {p_name!r} has invalid scope={scope!r}; expected 'global' or 'per_dataset'.")
        is_per_ds = scope != "global"
        if is_per_ds:
            per_ds_base_names.add(str(p_name))

        init_map_chk = p_cfg.get("init_by_dataset")
        if init_map_chk is not None:
            if not isinstance(init_map_chk, Mapping):
                raise ValueError(f"Parameter {p_name!r} 'init_by_dataset' must be a mapping.")
            unk_init_ds = sorted(set(str(k) for k in init_map_chk.keys()) - set(scope_keys))
            if unk_init_ds:
                raise ValueError(
                    f"Parameter {p_name!r} 'init_by_dataset' references unknown dataset/scope name(s) "
                    f"{unk_init_ds}; available scopes: {scope_keys}."
                )
        targets = [(f"{p_name}[{sk}]", sk) for sk in scope_keys] if is_per_ds else [(str(p_name), None)]
        for full_k, sk_opt in targets:
            if p_cfg.get("tie") is not None:
                tied_exprs.append((full_k, str(p_cfg["tie"]), sk_opt))
                continue
            init_map = p_cfg.get("init_by_dataset", {})
            if sk_opt is not None and isinstance(init_map, Mapping) and sk_opt in init_map:
                init_val = float(init_map[sk_opt])
            else:
                init_val = float(p_cfg.get("init", 1.0))
            if bool(p_cfg.get("fixed", False)):
                fixed_values[full_k] = init_val
                continue
            use_log = bool(p_cfg.get("log_scale", False))
            lo_p = float(p_cfg["min"]) if p_cfg.get("min") is not None else (0.0 if use_log else -np.inf)
            hi_p = float(p_cfg["max"]) if p_cfg.get("max") is not None else +np.inf
            if use_log and init_val <= 0.0:
                raise ValueError(f"log_scale=True parameter {full_k!r} requires init > 0.")
            if use_log and p_cfg.get("min") is not None and lo_p <= 0.0:
                raise ValueError(f"log_scale=True parameter {full_k!r} requires min > 0 when min is specified.")
            free_specs.append(
                {
                    "full_name": full_k,
                    "base_name": str(p_name),
                    "scope_key": sk_opt,
                    "init": init_val,
                    "min": lo_p,
                    "max": hi_p,
                    "log_scale": use_log,
                }
            )

    free_names = tuple(fs["full_name"] for fs in free_specs)
    n_free = len(free_specs)
    n_data = int(sum(eds["y"].size for eds in expanded_ds))

    # Optional Gaussian priors (`F22`): spec["priors"] or per-parameter {"prior_mean": ..., "prior_sigma": ...}
    raw_priors = dict(spec.get("priors", {}) or {})
    known_param_names = (
        {fs["full_name"] for fs in free_specs}
        | {fs["base_name"] for fs in free_specs}
        | set(fixed_values.keys())
        | {fk for fk, _, _ in tied_exprs}
    )
    unk_priors = sorted(set(str(k) for k in raw_priors.keys()) - known_param_names)
    if unk_priors:
        raise ValueError(
            f"Prior(s) specified for unknown parameter(s): {unk_priors}; declared parameters: {sorted(known_param_names)}."
        )
    any_data_sigma = any_explicit_sigma
    prior_entries: List[Dict[str, Any]] = []
    prior_prov_out: Dict[str, Dict[str, Any]] = {}
    for idx_p, fs in enumerate(free_specs):
        fnm = fs["full_name"]
        bnm = fs["base_name"]
        p_cfg_orig = raw_params.get(bnm)
        pr_cfg: Dict[str, Any] | None = None
        if fnm in raw_priors:
            pr_cfg = dict(raw_priors[fnm])
        elif bnm in raw_priors:
            pr_cfg = dict(raw_priors[bnm])
        elif isinstance(p_cfg_orig, Mapping) and p_cfg_orig.get("prior_mean") is not None and p_cfg_orig.get("prior_sigma") is not None:
            pr_cfg = {
                "mean": float(p_cfg_orig["prior_mean"]),
                "sigma": float(p_cfg_orig["prior_sigma"]),
                "provenance": p_cfg_orig.get("prior_provenance", {"source": str(p_cfg_orig.get("prior_source", "prior"))}),
            }
        if pr_cfg is not None:
            sig_pr = float(pr_cfg["sigma"])
            if sig_pr <= 0.0:
                raise ValueError(f"Prior sigma for parameter {fnm!r} must be > 0, got {sig_pr}.")
            mu_pr = float(pr_cfg["mean"])
            prov_pr = dict(pr_cfg.get("provenance", {"source": str(pr_cfg.get("source", "ab_initio_prior"))}))
            prior_entries.append({"free_idx": idx_p, "name": fnm, "mean": mu_pr, "sigma": sig_pr, "provenance": prov_pr})
            prior_prov_out[fnm] = prov_pr
            any_explicit_sigma = True

    n_priors = len(prior_entries)
    n_eff_obs = n_data + n_priors

    # Refusal Rule 1: Underdetermined fit (n_data + n_priors < n_free)
    if n_eff_obs < n_free:
        excess = n_free - n_eff_obs
        suggested = list(free_names[-excess:]) if excess > 0 else []
        raise FitRefusalError(
            f"Refusing underdetermined fit: n_data={n_data} (+ {n_priors} priors) < n_free={n_free} "
            f"free parameters. Fix at least {excess} parameter(s), e.g. {suggested}.",
            {
                "reason": "underdetermined_n_data_lt_n_free",
                "n_data": n_data,
                "n_priors": n_priors,
                "n_free": n_free,
                "suggested_parameters_to_fix": suggested,
            },
        )

    # Helper mapping raw optimizer vector z -> full physical parameter dict + dataset-local dict
    def _unpack_all_params(x_phys: np.ndarray) -> Dict[str, float]:
        out = dict(fixed_values)
        for idx_p, fs in enumerate(free_specs):
            out[fs["full_name"]] = float(x_phys[idx_p])
        # Resolve tied expressions in declaration order (allowing chained ties)
        for full_k, expr_s, sk_opt in tied_exprs:
            ctx = dict(out)
            if sk_opt is not None:
                for bn in per_ds_base_names:
                    scoped_k = f"{bn}[{sk_opt}]"
                    if scoped_k in out:
                        ctx[bn] = out[scoped_k]
            out[full_k] = float(_eval_expr(expr_s, ctx))
        return out

    def _local_params_for_scope(all_p: Mapping[str, float], sk: str) -> Dict[str, float]:
        loc = dict(all_p)
        for bn in per_ds_base_names:
            scoped_k = f"{bn}[{sk}]"
            if scoped_k in all_p:
                loc[bn] = all_p[scoped_k]
        return loc

    # Track reference level ordering on initial guess for SingleIonSpec level-crossing warnings
    level_order_baseline: Dict[Tuple[int, str], int] = {}
    crossing_events: set[str] = set()

    def _predict_dataset(idx_ds: int, eds: Mapping[str, Any], loc_p: Mapping[str, float], record_baseline: bool = False) -> np.ndarray:
        mod = eds["model"]
        obs_name = eds.get("observable")

        # (A) User Python callable
        if callable(mod):
            if obs_name is not None:
                raise ValueError(
                    f"Dataset {eds['name']!r} specifies observable={obs_name!r}, which is ignored by "
                    "a plain callable 'model'; remove 'observable' or use a model object that consumes it."
                )
            pred = mod(eds["x"], loc_p) if eds["x"] is not None else mod(loc_p)
            pred_arr = np.asarray(pred, dtype=np.float64).reshape(-1)
        # (B) F9 RateEquationEngine
        elif isinstance(mod, RateEquationEngine):
            x_t = np.asarray(eds["x"], dtype=np.float64).reshape(-1)
            st = mod.solve_steady_state(x_t, loc_p, audit_sensitivity=False, audit_conventions=False)
            use_norm = bool(eds.get("normalized", mod.normalize_at_K is not None))
            src_obs = st["normalized_observables"] if (use_norm and st["normalized_observables"] is not None) else st["observables"]
            if obs_name is None:
                if len(src_obs) == 1:
                    obs_name = next(iter(src_obs.keys()))
                else:
                    raise ValueError(f"Dataset {eds['name']!r} using RateEquationEngine must specify 'observable'.")
            pred_arr = np.asarray(src_obs[str(obs_name)], dtype=np.float64).reshape(-1)
        # (C) F1-F3 SingleIonSpec / dict with {"shell": ...} (label-matched level fitting!)
        elif isinstance(mod, SingleIonSpec) or (isinstance(mod, Mapping) and "shell" in mod):
            base_sp = mod.to_dict() if isinstance(mod, SingleIonSpec) else dict(mod)
            cf_new = dict(base_sp.get("crystal_field", {}) or {})
            for k_cf in list(cf_new.keys()):
                if isinstance(cf_new[k_cf], str):
                    cf_new[k_cf] = float(_eval_expr(cf_new[k_cf], loc_p))
            for k_p, v_p in loc_p.items():
                if k_p in ("ten_Dq", "10Dq", "Dq", "racah_B", "racah_C", "F2", "F4", "trigonal", "trigonal_v", "trigonal_v_prime", "tetragonal", "orthorhombic"):
                    cf_new[k_p] = float(v_p)
                elif k_p in ("soc", "U", "J_hund", "hund", "g_spin", "orbital_reduction_k", "k_orbital"):
                    base_sp["orbital_reduction_k" if k_p == "k_orbital" else k_p] = float(v_p)
            base_sp["crystal_field"] = cf_new
            ion_res = solve_single_ion(base_sp)
            lbls = eds["labels"]
            if not lbls:
                raise ValueError("SingleIon level fitting requires symmetry 'labels' on dataset.")
            vals_out: List[float] = []
            for lb in lbls:
                val_cm, m_idx = _match_single_ion_level_by_label(ion_res, str(lb), unit="cm-1")
                vals_out.append(val_cm)
                b_key = (idx_ds, str(lb))
                if record_baseline:
                    level_order_baseline[b_key] = m_idx
                elif b_key in level_order_baseline and level_order_baseline[b_key] != m_idx:
                    crossing_events.add(
                        f"level_crossing_detected on {eds['name']!r} label {lb!r}: multiplet index shifted "
                        f"{level_order_baseline[b_key]} -> {m_idx} during parameter optimization."
                    )
            pred_arr = np.asarray(vals_out, dtype=np.float64)
        # (D) Generic object with `.predict_for_fit(x, params, observable=...)` (e.g. F7 RubyPairModel!)
        elif hasattr(mod, "predict_for_fit"):
            pred_arr = np.asarray(
                mod.predict_for_fit(eds["x"], loc_p, observable=obs_name, labels=eds["labels"]),
                dtype=np.float64,
            ).reshape(-1)
        else:
            raise TypeError(f"Unsupported model type {type(mod).__name__} in dataset {eds['name']!r}.")

        # Optional per-dataset/per-sweep multiplicative scale `alpha` if defined in parameters and not handled inside callable
        if not callable(mod) and "alpha" in loc_p and "alpha" in per_ds_base_names:
            pred_arr = float(loc_p["alpha"]) * pred_arr
        return pred_arr

    def _eval_residual_blocks(x_phys: np.ndarray, record_baseline: bool = False) -> List[np.ndarray]:
        all_p = _unpack_all_params(x_phys)
        blocks: List[np.ndarray] = []
        for idx_ds, eds in enumerate(expanded_ds):
            loc_p = _local_params_for_scope(all_p, eds["scope_key"])
            x_eff_ds = eds["x"]
            # Optional per-dataset/global additive temperature shift `delta_T_K` for callable/engine if not explicitly consumed
            y_pred = _predict_dataset(idx_ds, eds, loc_p, record_baseline=record_baseline)
            y_obs = eds["y"]
            if y_pred.size != y_obs.size:
                raise ValueError(
                    f"Model prediction length {y_pred.size} != data length {y_obs.size} on dataset {eds['name']!r}."
                )
            rm = eds["residual"]
            sig = eds["sigma"]
            wts = eds["weights"]
            if rm == "log":
                if np.any(y_obs <= 0.0) or np.any(y_pred <= 0.0):
                    raise ValueError(f"Log residual on dataset {eds['name']!r} requires strictly positive y_obs and y_pred.")
                raw_r = np.log(y_pred) - np.log(y_obs)
                if sig is not None:
                    # Relative error sigma_log = sigma / y_obs
                    raw_r = raw_r / (sig / y_obs)
            else:
                raw_r = y_pred - y_obs
                if sig is not None:
                    raw_r = raw_r / sig
            if wts is not None:
                w_arr = np.asarray(wts, dtype=np.float64)
                raw_r = raw_r * np.sqrt(np.maximum(0.0, w_arr))
            blocks.append(raw_r)
        return blocks

    def _eval_data_flat_phys(x_phys: np.ndarray) -> np.ndarray:
        return np.concatenate(_eval_residual_blocks(x_phys, record_baseline=False))

    def _eval_prior_residuals(x_phys: np.ndarray) -> np.ndarray:
        if not prior_entries:
            return np.zeros(0, dtype=np.float64)
        return np.array(
            [(float(x_phys[pe["free_idx"]]) - float(pe["mean"])) / float(pe["sigma"]) for pe in prior_entries],
            dtype=np.float64,
        )

    def _eval_flat_phys(x_phys: np.ndarray) -> np.ndarray:
        r_d = _eval_data_flat_phys(x_phys)
        if not prior_entries:
            return r_d
        return np.concatenate([r_d, _eval_prior_residuals(x_phys)])

    # Map between optimizer coordinates z (log for log_scale=True, linear otherwise) and physical x_phys
    is_log = np.array([bool(fs["log_scale"]) for fs in free_specs], dtype=bool)
    x0_phys = np.array([float(fs["init"]) for fs in free_specs], dtype=np.float64)
    lo_phys = np.array([float(fs["min"]) for fs in free_specs], dtype=np.float64)
    hi_phys = np.array([float(fs["max"]) for fs in free_specs], dtype=np.float64)

    def _phys_to_z(xp: np.ndarray) -> np.ndarray:
        z = xp.copy()
        z[is_log] = np.log(xp[is_log])
        return z

    def _z_to_phys(z: np.ndarray) -> np.ndarray:
        xp = z.copy()
        xp[is_log] = np.exp(np.minimum(700.0, z[is_log]))
        return xp

    z0 = _phys_to_z(x0_phys)
    z_lo = np.where(is_log, np.where(lo_phys > 0.0, np.log(np.maximum(1.0e-300, lo_phys)), -np.inf), lo_phys)
    z_hi = np.where(is_log, np.where(np.isfinite(hi_phys), np.log(np.maximum(1.0e-300, hi_phys)), np.inf), hi_phys)

    # If some datasets have explicit sigma and others do not, estimate per-group empirical noise
    # for each unweighted dataset (with a warning), or refuse if estimation is not possible,
    # so the combined fit never silently mixes weighted and unweighted units.
    has_sig_flags = [eds["sigma"] is not None for eds in expanded_ds]
    if len(expanded_ds) > 1 and any(has_sig_flags) and not all(has_sig_flags):
        for idx_unw, eds in enumerate(expanded_ds):
            if eds["sigma"] is not None:
                continue
            n_u = int(eds["y"].size)

            def _single_ds_resid(z_vec: np.ndarray, _idx: int = idx_unw, _eds: Dict[str, Any] = eds) -> np.ndarray:
                xp = _z_to_phys(z_vec)
                all_p = _unpack_all_params(xp)
                loc_p = _local_params_for_scope(all_p, _eds["scope_key"])
                yp = _predict_dataset(_idx, _eds, loc_p, record_baseline=False)
                yo = _eds["y"]
                if _eds["residual"] == "log":
                    return np.log(yp) - np.log(yo)
                return yp - yo

            try:
                sol_u = levenberg_marquardt_least_squares(
                    _single_ds_resid,
                    z0,
                    lower=z_lo,
                    upper=z_hi,
                    max_iter=min(60, max_iter),
                    subspace_svd_tol=float(rank_tol),
                )
                r_u = np.asarray(sol_u["fun"], dtype=np.float64)
                j_u = np.asarray(sol_u["jac"], dtype=np.float64)
                z_u_opt = np.asarray(sol_u["x"], dtype=np.float64)
                u_scales = np.maximum(
                    1.0e-300,
                    np.where(np.abs(z_u_opt) > 1.0e-30, np.abs(z_u_opt), np.where(np.abs(z0) > 1.0e-30, np.abs(z0), 1.0)),
                )
                ju_c_norms = np.linalg.norm(j_u, axis=0)
                ju_scaled = ju_c_norms * u_scales
                max_ju = float(np.max(ju_scaled)) if ju_scaled.size > 0 else 0.0
                act_u = (ju_c_norms > 0.0) & (ju_scaled > float(rank_tol) * max(1.0e-300, max_ju))
                if np.any(act_u):
                    j_u_sub = j_u[:, act_u] / ju_c_norms[act_u][None, :]
                    s_u = np.linalg.svd(j_u_sub, compute_uv=False)
                    p_u = int(np.sum(s_u > float(rank_tol) * max(1.0e-15, float(s_u[0]))))
                else:
                    p_u = 0
            except Exception as exc:
                raise FitRefusalError(
                    f"Mixed weighted and unweighted datasets: failed to estimate empirical noise "
                    f"for unweighted dataset {eds['name']!r} ({exc}); provide sigma on all datasets."
                ) from exc
            if n_u <= p_u:
                raise FitRefusalError(
                    f"Mixed weighted and unweighted datasets: dataset {eds['name']!r} has no sigma "
                    f"and too few points ({n_u} <= active_params={p_u}) to estimate its noise scale; "
                    "provide sigma on all datasets or omit sigma on all datasets."
                )
            sig_u = math.sqrt(float(np.dot(r_u, r_u)) / float(max(1, n_u - p_u)))
            if not (math.isfinite(sig_u) and sig_u > 0.0):
                raise FitRefusalError(
                    f"Mixed weighted and unweighted datasets: estimated noise scale for unweighted "
                    f"dataset {eds['name']!r} is non-positive ({sig_u}); provide sigma on all datasets."
                )
            if eds["residual"] == "log":
                eds["sigma"] = sig_u * np.abs(eds["y"])
            else:
                eds["sigma"] = np.full(n_u, sig_u, dtype=np.float64)
            warnings_all.append(
                f"mixed_weighted_and_unweighted_datasets: dataset {eds['name']!r} had no explicit sigma; "
                f"estimated empirical noise scale sigma_hat={sig_u:.4g} from a preliminary single-dataset fit (p_eff={p_u})."
            )

    # If priors are combined with unweighted data (no explicit sigma on any dataset), estimate an
    # empirical noise scale sigma_hat from a preliminary data-only fit so prior weighting is unit-invariant.
    if prior_entries and not any_data_sigma and n_data > n_free:
        try:
            sol_pre = levenberg_marquardt_least_squares(
                lambda z_vec: _eval_data_flat_phys(_z_to_phys(z_vec)),
                z0,
                lower=z_lo,
                upper=z_hi,
                max_iter=min(60, max_iter),
                subspace_svd_tol=float(rank_tol),
            )
            r_pre = np.asarray(sol_pre["fun"], dtype=np.float64)
            sig_hat = math.sqrt(float(np.dot(r_pre, r_pre)) / float(max(1, n_data - n_free)))
        except Exception:
            sig_hat = 0.0
        if sig_hat > 1.0e-30 and math.isfinite(sig_hat):
            for eds in expanded_ds:
                if eds["sigma"] is None:
                    if eds["residual"] == "log":
                        eds["sigma"] = sig_hat * np.abs(eds["y"])
                    else:
                        eds["sigma"] = np.full(eds["y"].size, sig_hat, dtype=np.float64)
            warnings_all.append(
                f"unweighted_data_with_priors: estimated empirical data noise scale sigma_hat={sig_hat:.4g} "
                "from preliminary data-only fit so prior weighting is invariant to data units."
            )
        else:
            warnings_all.append(
                "unweighted_data_with_priors: data has no explicit error bars while priors have explicit sigmas; "
                "prior weighting may depend on data units."
            )

    # Record initial level-ordering baseline & audit initial Jacobian rank BEFORE running long iterations
    def _build_r_roundoff_scale(x_phys_vec: np.ndarray) -> np.ndarray:
        s_blocks: List[np.ndarray] = []
        for eds in expanded_ds:
            y_abs = np.abs(eds["y"])
            sig = eds["sigma"]
            wts = eds["weights"]
            if eds["residual"] == "log":
                blk = 1.0 + np.abs(np.log(np.maximum(1.0e-300, y_abs)))
                if sig is not None:
                    blk = blk / (sig / np.maximum(1.0e-300, y_abs))
            else:
                blk = y_abs.copy()
                if sig is not None:
                    blk = blk / sig
            if wts is not None:
                blk = blk * np.sqrt(np.maximum(0.0, np.asarray(wts, dtype=np.float64)))
            if blk.size > 0:
                blk_max = max(1.0e-300, float(np.max(blk)))
                blk = np.where(blk > 0.0, blk, blk_max)
            s_blocks.append(blk)
        if prior_entries:
            s_blocks.append(
                np.array(
                    [
                        (abs(float(x_phys_vec[pe["free_idx"]])) + abs(float(pe["mean"])) + float(pe["sigma"]))
                        / float(pe["sigma"])
                        for pe in prior_entries
                    ],
                    dtype=np.float64,
                )
            )
        return np.concatenate(s_blocks) if s_blocks else np.zeros(0, dtype=np.float64)

    _span_phys = hi_phys - lo_phys
    _fallback_scale = np.where(
        np.isfinite(_span_phys) & (_span_phys > 0.0),
        np.minimum(1.0, 0.1 * _span_phys),
        1.0,
    )
    x_scale_ref = np.where(np.abs(x0_phys) > 0.0, np.abs(x0_phys), _fallback_scale)
    r0_data_init = np.concatenate(_eval_residual_blocks(x0_phys, record_baseline=True))
    r0_init = np.concatenate([r0_data_init, _eval_prior_residuals(x0_phys)]) if prior_entries else r0_data_init
    r_round_init = _build_r_roundoff_scale(x0_phys)
    j0_phys = _finite_difference_jacobian(
        _eval_flat_phys, x0_phys, r0_init, lo_phys, hi_phys, centered=True, x_scale=x_scale_ref,
        r_roundoff_scale=r_round_init,
    )
    id_init = _audit_jacobian_identifiability(j0_phys, free_names, x0_phys, rank_tol=rank_tol)

    if refuse_on_rank_deficiency and not id_init["is_full_rank"]:
        raise FitRefusalError(
            f"Refusing rank-deficient fit at initial parameters: Jacobian rank {id_init['rank']} < n_free={n_free}. "
            f"Inactive parameters: {list(id_init['inactive_parameters'])}; "
            f"product degeneracies: {id_init['product_degeneracies']}; "
            f"unidentifiable combinations: {id_init['unidentifiable_combinations']}. "
            f"Suggested parameter(s) to fix: {id_init['suggested_parameters_to_fix']}.",
            {
                "reason": "rank_deficient_jacobian",
                "n_data": n_data,
                "n_free": n_free,
                "rank": id_init["rank"],
                "singular_values": list(id_init["singular_values"]),
                "inactive_parameters": list(id_init["inactive_parameters"]),
                "product_degeneracies": list(id_init["product_degeneracies"]),
                "unidentifiable_combinations": id_init["unidentifiable_combinations"],
                "suggested_parameters_to_fix": id_init["suggested_parameters_to_fix"],
            },
        )

    # 3. Multi-start pure-NumPy Levenberg-Marquardt optimization
    explicit_starts = spec.get("initial_guesses")
    n_st = int(n_starts if n_starts is not None else spec.get("n_starts", 1))
    rng = np.random.default_rng(int(seed))
    z_starts: List[np.ndarray] = [z0]
    if explicit_starts is not None:
        for st_dict in explicit_starts:
            xp_s = np.array(
                [float(st_dict.get(fs["full_name"], st_dict.get(fs["base_name"], fs["init"]))) for fs in free_specs],
                dtype=np.float64,
            )
            xp_s = np.clip(xp_s, lo_phys, hi_phys)
            z_starts.append(_phys_to_z(xp_s))
    else:
        for _ in range(max(0, n_st - 1)):
            jitter = rng.normal(0.0, 0.15, size=n_free)
            z_step_scale = np.where(np.abs(z0) > 0.0, np.abs(z0), 1.0)
            z_cand = z0 + np.where(is_log, jitter, jitter * z_step_scale)
            z_starts.append(np.clip(z_cand, z_lo, z_hi))

    sub_tol = None if refuse_on_rank_deficiency else float(rank_tol)
    solutions: List[Dict[str, Any]] = []
    for zs in z_starts:
        try:
            sol = levenberg_marquardt_least_squares(
                lambda z_vec: _eval_flat_phys(_z_to_phys(z_vec)),
                zs,
                lower=z_lo,
                upper=z_hi,
                max_iter=max_iter,
                subspace_svd_tol=sub_tol,
                r_roundoff_scale=r_round_init,
            )
            solutions.append(sol)
        except Exception:
            continue

    if not solutions:
        raise FitRefusalError("All Levenberg-Marquardt initial starts failed to evaluate finite residuals.")

    solutions.sort(key=lambda s: float(s["cost"]))
    best_sol = solutions[0]
    x_opt_phys = _z_to_phys(best_sol["x"])
    r_blocks_opt = _eval_residual_blocks(x_opt_phys, record_baseline=False)
    r_data_opt = np.concatenate(r_blocks_opt)
    r_prior_opt = _eval_prior_residuals(x_opt_phys)
    r_opt = np.concatenate([r_data_opt, r_prior_opt]) if prior_entries else r_data_opt
    # Use fitted parameter magnitudes (not start-value history) for the final covariance Jacobian;
    # if a near-zero fitted parameter (e.g. 1e-18 roundoff around 0) yields a zero column due to
    # underflow of h = step_fac * |x_opt|, retry that column with the fallback scale.
    x_scale_opt = np.where(np.abs(x_opt_phys) > 1.0e-30, np.abs(x_opt_phys), _fallback_scale)
    r_round_opt = _build_r_roundoff_scale(x_opt_phys)
    x_scale_opt = _resolved_step_scale(_eval_flat_phys, x_opt_phys, x_scale_opt, lo_phys, hi_phys, r_round_opt)
    j_opt_phys = _finite_difference_jacobian(
        _eval_flat_phys, x_opt_phys, r_opt, lo_phys, hi_phys, centered=True, x_scale=x_scale_opt,
        r_roundoff_scale=r_round_opt,
    )
    zero_cols = np.where(np.linalg.norm(j_opt_phys, axis=0) <= 1.0e-300)[0]
    if zero_cols.size > 0:
        x_scale_retry = x_scale_opt.copy()
        retry_needed = False
        for k_z in zero_cols:
            fb_k = max(float(x_scale_ref[k_z]), float(_fallback_scale[k_z]))
            if fb_k > float(x_scale_opt[k_z]) * 10.0:
                x_scale_retry[k_z] = fb_k
                retry_needed = True
        if retry_needed:
            j_retry = _finite_difference_jacobian(
                _eval_flat_phys, x_opt_phys, r_opt, lo_phys, hi_phys, centered=True, x_scale=x_scale_retry,
                r_roundoff_scale=r_round_opt,
            )
            for k_z in zero_cols:
                if float(np.linalg.norm(j_retry[:, k_z])) > 1.0e-300:
                    j_opt_phys[:, k_z] = j_retry[:, k_z]

    # Audit Jacobian identifiability at converged optimum (and data-only identifiability when priors are present!)
    id_opt = _audit_jacobian_identifiability(j_opt_phys, free_names, x_opt_phys, rank_tol=rank_tol)
    if prior_entries:
        j_data_only = j_opt_phys[: r_data_opt.size, :]
        id_data_only = _audit_jacobian_identifiability(j_data_only, free_names, x_opt_phys, rank_tol=rank_tol)
        data_unid = id_data_only["unidentifiable_combinations"]
        data_inact = id_data_only["inactive_parameters"]
    else:
        data_unid = id_opt["unidentifiable_combinations"]
        data_inact = id_opt["inactive_parameters"]

    prior_pulls_out = {
        pe["name"]: (float(x_opt_phys[pe["free_idx"]]) - float(pe["mean"])) / float(pe["sigma"])
        for pe in prior_entries
    }
    if refuse_on_rank_deficiency and not id_opt["is_full_rank"]:
        raise FitRefusalError(
            f"Refusing rank-deficient fit at converged point: Jacobian rank {id_opt['rank']} < n_free={n_free}. "
            f"Suggested parameter(s) to fix: {id_opt['suggested_parameters_to_fix']}.",
            {
                "reason": "rank_deficient_jacobian_at_optimum",
                "n_data": n_data,
                "n_free": n_free,
                "rank": id_opt["rank"],
                "singular_values": list(id_opt["singular_values"]),
                "inactive_parameters": list(id_opt["inactive_parameters"]),
                "product_degeneracies": list(id_opt["product_degeneracies"]),
                "unidentifiable_combinations": id_opt["unidentifiable_combinations"],
                "suggested_parameters_to_fix": id_opt["suggested_parameters_to_fix"],
            },
        )

    for ce in sorted(crossing_events):
        warnings_all.append(ce)

    # 4. Covariance, standard errors, chi2_red, AIC/BIC, multi-start dispersion, & band RMS
    rss = float(np.dot(r_data_opt, r_data_opt))
    rms_all = math.sqrt(rss / max(1, n_data))
    dof = max(0, n_eff_obs - n_free)
    chi2 = float(np.dot(r_opt, r_opt))
    chi2_red = (chi2 / float(dof)) if dof > 0 else float("inf")
    if dof == 0:
        warnings_all.append(
            f"zero_degrees_of_freedom: n_obs={n_eff_obs} == n_free={n_free} (dof=0); "
            "residual-based goodness-of-fit and empirical noise scale are undefined."
        )
    elif math.isfinite(chi2_red) and chi2_red > 10.0 and any_explicit_sigma:
        warnings_all.append(
            f"poor_goodness_of_fit: chi2_red={chi2_red:.3g} > 10 (chi2={chi2:.3g}, dof={dof}); "
            "check model specification or error bars."
        )

    if cov_scaling == "none" or (cov_scaling == "auto" and any_explicit_sigma):
        s2_scale = 1.0
        aic = chi2 + 2.0 * n_free
        bic = chi2 + float(n_free) * math.log(max(1, n_data))
    elif cov_scaling == "mean":
        s2_scale = rss / max(1, n_data)
        aic = float(n_data) * math.log(max(1.0e-300, s2_scale)) + 2.0 * n_free
        bic = float(n_data) * math.log(max(1.0e-300, s2_scale)) + float(n_free) * math.log(max(1, n_data))
    else:
        # Unweighted empirical residual variance s^2 = RSS / (N - P)
        s2_scale = chi2_red if dof > 0 else float("nan")
        mle_var = rss / max(1, n_data)
        aic = float(n_data) * math.log(max(1.0e-300, mle_var)) + 2.0 * n_free
        bic = float(n_data) * math.log(max(1.0e-300, mle_var)) + float(n_free) * math.log(max(1, n_data))

    if n_free > 0:
        # Column-normalized SVD covariance so parameters of widely different scales are never truncated,
        # and genuinely unmeasured / nullspace parameters receive SE = inf (not 0) plus a warning.
        c_norms = np.linalg.norm(j_opt_phys, axis=0)
        act_col = np.isfinite(c_norms) & (c_norms > 1.0e-300)
        cov_mat = np.zeros((n_free, n_free), dtype=np.float64)
        se_vec = np.full(n_free, float("inf"), dtype=np.float64)
        unmeasured_names: List[str] = [free_names[i] for i in range(n_free) if not act_col[i]]

        if np.any(act_col):
            act_idx = np.where(act_col)[0]
            j_norm = j_opt_phys[:, act_idx] / c_norms[act_idx][None, :]
            _, s_j, vt_j = np.linalg.svd(j_norm, full_matrices=False)
            s_j_max = float(s_j[0]) if s_j.size > 0 else 0.0
            keep_sv = s_j > float(rank_tol) * max(1.0e-15, s_j_max)
            inv_s2 = np.where(keep_sv, 1.0 / np.maximum(1.0e-300, s_j * s_j), 0.0)
            if math.isfinite(s2_scale):
                cov_n = s2_scale * (vt_j.T * inv_s2[None, :]) @ vt_j
                cov_act = cov_n / np.outer(c_norms[act_idx], c_norms[act_idx])
                cov_mat[np.ix_(act_idx, act_idx)] = cov_act
                se_act = np.sqrt(np.maximum(0.0, np.diag(cov_act)))
                se_vec[act_idx] = se_act
            else:
                cov_mat[np.ix_(act_idx, act_idx)] = float("nan")
                se_vec[act_idx] = float("nan")
            if not np.all(keep_sv):
                null_v = vt_j[~keep_sv, :]
                null_proj = np.sum(null_v * null_v, axis=0)
                for loc_k, glob_k in enumerate(act_idx):
                    if float(null_proj[loc_k]) > 1.0e-4:
                        se_vec[glob_k] = float("inf")
                        cov_mat[glob_k, glob_k] = float("inf")
                        if free_names[glob_k] not in unmeasured_names:
                            unmeasured_names.append(free_names[glob_k])
        for i_in in range(n_free):
            if not act_col[i_in]:
                cov_mat[i_in, i_in] = float("inf")
        if unmeasured_names:
            warnings_all.append(
                f"unmeasured_or_rank_deficient_parameters: {unmeasured_names} are unconstrained by the data; "
                "their standard errors are reported as inf."
            )
        denom_c = np.outer(se_vec, se_vec)
        finite_denom = np.isfinite(denom_c) & (denom_c > 0.0) & np.isfinite(cov_mat)
        corr_mat = np.where(finite_denom, cov_mat / np.where(finite_denom, denom_c, 1.0), np.eye(n_free))
        np.fill_diagonal(corr_mat, 1.0)
    else:
        cov_mat = np.zeros((0, 0), dtype=np.float64)
        corr_mat = np.zeros((0, 0), dtype=np.float64)
        se_vec = np.zeros(0, dtype=np.float64)

    all_params_opt = _unpack_all_params(x_opt_phys)
    se_dict: Dict[str, float] = {}
    rel_se_dict: Dict[str, float] = {}
    for idx_p, nm_p in enumerate(free_names):
        se_v = float(se_vec[idx_p])
        val_v = float(x_opt_phys[idx_p])
        se_dict[nm_p] = se_v
        rel_se_dict[nm_p] = se_v / abs(val_v) if abs(val_v) > 0.0 else float("nan")

    fixed_or_tied = {k: v for k, v in all_params_opt.items() if k not in se_dict}

    # Multi-start dispersion across converged starts within 5% of best cost (scale-invariant)
    y_sq_scale = 0.0
    for eds in expanded_ds:
        if eds["sigma"] is not None or eds["residual"] == "log":
            y_sq_scale += float(eds["y"].size)
        else:
            y_sq_scale += float(np.dot(eds["y"], eds["y"]))
    converged_sols = [s for s in solutions if bool(s.get("converged", False))]
    if converged_sols:
        best_conv_cost = min(float(s["cost"]) for s in converged_sols)
        cost_thresh = 1.05 * best_conv_cost + 1.0e-20 * max(0.0, y_sq_scale)
        near_best = [
            _z_to_phys(s["x"])
            for s in converged_sols
            if float(s["cost"]) <= cost_thresh
        ]
    else:
        near_best = []
    if len(near_best) >= 2 and n_free > 0:
        arr_nb = np.asarray(near_best, dtype=np.float64)
        disp_vec = np.std(arr_nb, axis=0)
        disp_dict = {free_names[i]: float(disp_vec[i]) for i in range(n_free)}
    else:
        disp_dict = {nm_p: None for nm_p in free_names}

    band_rms_ds: Dict[str, Dict[str, float]] = {}
    for eds, r_blk in zip(expanded_ds, r_blocks_opt):
        band_rms_ds[eds["name"]] = _compute_band_rms(eds["x"], r_blk, x_bands)

    return FitCertificate(
        parameters=all_params_opt,
        standard_errors=se_dict,
        relative_standard_errors=rel_se_dict,
        free_parameter_names=free_names,
        fixed_or_tied_parameters=fixed_or_tied,
        covariance_matrix=cov_mat,
        correlation_matrix=corr_mat,
        n_data=n_data,
        n_free=n_free,
        dof=dof,
        rss=rss,
        rms_residual=rms_all,
        chi2=chi2,
        chi2_red=chi2_red,
        aic=aic,
        bic=bic,
        residual_mode=res_mode,
        jacobian_singular_values=id_opt["singular_values"],
        jacobian_right_singular_vectors=id_opt["right_singular_vectors"],
        condition_number=float(id_opt["condition_number"]),
        inactive_parameters=id_opt["inactive_parameters"],
        unidentifiable_combinations=id_opt["unidentifiable_combinations"],
        product_degeneracies=id_opt["product_degeneracies"],
        band_rms_by_dataset=band_rms_ds,
        multistart_dispersion=disp_dict,
        n_starts_converged=len(near_best),
        converged=bool(best_sol["converged"]),
        n_iterations=int(best_sol["n_iter"]),
        assumption_checklist=checklist_all,
        warnings=warnings_all,
        prior_pulls=prior_pulls_out,
        prior_provenance=prior_prov_out,
        data_only_unidentifiable_combinations=data_unid,
        data_only_inactive_parameters=data_inact,
    )


# ============================================================================
# 4. Single-Crystal Rotation Pattern Tensor Inversion (`F6` #5 & `F22` v1)
# ============================================================================


def fit_rotation_pattern_tensors(
    isotope: str,
    rotation_sweeps: Sequence[Mapping[str, Any]],
    *,
    fit_knight_shift: bool = True,
    fit_quadrupole: bool = True,
    enforce_traceless_nu_Q: bool = True,
    canonicalize_nu_Q_sign: bool = True,
    initial_K: np.ndarray | None = None,
    initial_nu_Q_MHz: np.ndarray | None = None,
    priors: Mapping[str, Mapping[str, Any]] | None = None,
    rank_tol: float = 1.0e-6,
    n_starts: int | None = None,
) -> Dict[str, Any]:
    """
    Inverts single-crystal NMR angular rotation frequency data (`F15` `NMRProbe.rotation_pattern`
    format: one or more sweeps `{ "angles_deg": ..., "rotation_axis": ..., "initial_direction": ...,
    "b_ext_T": ..., "frequencies_MHz": (n_angles, n_lines) }`) for the symmetric `3 x 3` Knight-shift
    tensor `K` and quadrupolar coupling tensor `nu_Q` (`MHz`) via `run_declarative_fit` (`F6`).

    Automatically operates in the SVD-identifiable subspace (`refuse_on_rank_deficiency=False`),
    reconstructing all identifiable tensor components to machine/noise precision while reporting
    every unidentifiable combination (e.g. out-of-plane `K_zz, K_xz, K_yz, nu_Q_xz, nu_Q_yz` on
    single-axis data, or `nu_Q_xx + nu_Q_yy + nu_Q_zz` trace invariance when `enforce_traceless_nu_Q=False`)
    in `result["certificate"].unidentifiable_combinations`.

    Note on exact `Z_2` quadrupole sign symmetry: under time-reversal, `H(B, K, -nu_Q)` has the
    exact negated spectrum of `H(B, K, +nu_Q)` to all orders, so unlabeled unpolarized NMR transition
    frequencies are strictly invariant under `nu_Q -> -nu_Q`. When `canonicalize_nu_Q_sign=True`
    (and `initial_nu_Q_MHz` is not explicitly given), the global sign of `nu_Q` is canonicalized in
    standard PAS convention (`nu_{Q,ZZ} > 0` for the largest-magnitude principal value), and the
    exact `Z_2` ambiguity is recorded in `result["discrete_ambiguities"]`.
    """
    user_q0 = initial_nu_Q_MHz is not None
    user_k0 = initial_K is not None
    k0 = np.zeros((3, 3), dtype=np.float64) if initial_K is None else np.asarray(initial_K, dtype=np.float64).reshape(3, 3)
    probe_ref = NMRProbe(isotope)
    spin_I = float(probe_ref.isotope.spin)
    gamma_ref = float(probe_ref.isotope.gamma_MHz_per_T)

    # Gather all field directions and first-order K / nu_Q estimates across sweeps
    all_b_dirs: List[np.ndarray] = []
    all_line_spacings: List[float] = []
    k_design_rows: List[np.ndarray] = []
    k_rhs_vals: List[float] = []
    q_scale_est = 0.05
    for sw in rotation_sweeps:
        ang_s = np.asarray(sw["angles_deg"], dtype=np.float64).reshape(-1)
        b_mag_s = float(sw.get("b_ext_T", 10.0))
        rp_s = probe_ref.rotation_pattern(
            ang_s,
            rotation_axis=tuple(float(x) for x in sw.get("rotation_axis", (0.0, 0.0, 1.0))),
            b_ext_T=b_mag_s,
            initial_direction=(
                tuple(float(x) for x in sw["initial_direction"])
                if sw.get("initial_direction") is not None
                else None
            ),
            rotate=str(sw.get("rotate", "field")),
        )
        b_vecs_s = np.asarray(rp_s["field_vectors_T"], dtype=np.float64)
        b_norms_s = np.maximum(1.0e-15, np.linalg.norm(b_vecs_s, axis=1, keepdims=True))
        u_dirs_s = b_vecs_s / b_norms_s
        f_obs_s = np.asarray(sw["frequencies_MHz"], dtype=np.float64)
        if f_obs_s.ndim == 1:
            f_obs_s = f_obs_s[:, None]
        for ia in range(u_dirs_s.shape[0]):
            u = u_dirs_s[ia]
            all_b_dirs.append(u)
            if f_obs_s.shape[1] > 1:
                ptp_a = float(np.ptp(f_obs_s[ia]))
                all_line_spacings.append(ptp_a / float(max(1, f_obs_s.shape[1] - 1)))
            if gamma_ref > 0.0 and b_mag_s > 0.0:
                f_mean = float(np.mean(f_obs_s[ia]))
                k_design_rows.append(
                    np.array(
                        [u[0] * u[0], u[1] * u[1], u[2] * u[2], 2.0 * u[0] * u[1], 2.0 * u[1] * u[2], 2.0 * u[0] * u[2]],
                        dtype=np.float64,
                    )
                )
                k_rhs_vals.append(f_mean / (gamma_ref * b_mag_s) - 1.0)

    if fit_knight_shift and not user_k0 and len(k_design_rows) >= 6:
        a_k = np.asarray(k_design_rows, dtype=np.float64)
        b_k = np.asarray(k_rhs_vals, dtype=np.float64)
        try:
            k_vec, _, _, _ = np.linalg.lstsq(a_k, b_k, rcond=1.0e-6)
            if np.all(np.isfinite(k_vec)):
                k0 = np.array(
                    [
                        [k_vec[0], k_vec[3], k_vec[5]],
                        [k_vec[3], k_vec[1], k_vec[4]],
                        [k_vec[5], k_vec[4], k_vec[2]],
                    ],
                    dtype=np.float64,
                )
        except Exception:
            pass

    if all_line_spacings:
        # First-order quadrupole splitting: outermost line separation ~ (2I - 1) * |u^T Q u|
        q_scale_est = max(1.0e-3, float(np.max(all_line_spacings)))
        typical_spacing = float(np.median(all_line_spacings))
    else:
        typical_spacing = 0.0

    if user_q0:
        q0 = np.asarray(initial_nu_Q_MHz, dtype=np.float64).reshape(3, 3)
    else:
        q0 = np.zeros((3, 3), dtype=np.float64)
        if fit_quadrupole and len(all_b_dirs) >= 2:
            b_dirs_arr = np.asarray(all_b_dirs, dtype=np.float64)
            b_a = b_dirs_arr[0]
            dots = np.abs(b_dirs_arr @ b_a)
            b_b = b_dirs_arr[int(np.argmin(dots))]
            q0 = (0.5 * q_scale_est) * (np.outer(b_a, b_a) - np.outer(b_b, b_b))

    # Build >= 12 orientation-seeded traceless initial guesses for nu_Q (within observed field span
    # so single-axis sweeps remain strictly inside the identifiable subspace).
    rot_initial_guesses: List[Dict[str, float]] | None = None
    eff_n_starts = int(n_starts) if n_starts is not None else (14 if (fit_quadrupole and not user_q0 and len(all_b_dirs) >= 2) else 1)
    if fit_quadrupole and not user_q0 and eff_n_starts > 1 and len(all_b_dirs) >= 2:
        b_dirs_arr = np.asarray(all_b_dirs, dtype=np.float64)
        _, sv_b, vt_b = np.linalg.svd(b_dirs_arr, full_matrices=False)
        spans_3d = sv_b.size >= 3 and float(sv_b[2]) > 0.1 * float(sv_b[0])
        seed_q_mats: List[np.ndarray] = []
        if spans_3d:
            # 13 well-spaced SO(3) principal axes: 3 cubic + 6 face-diagonals + 4 body-diagonals
            s2 = 1.0 / math.sqrt(2.0)
            s3 = 1.0 / math.sqrt(3.0)
            axes_3d = [
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
                np.array([s2, s2, 0.0]),
                np.array([s2, -s2, 0.0]),
                np.array([s2, 0.0, s2]),
                np.array([s2, 0.0, -s2]),
                np.array([0.0, s2, s2]),
                np.array([0.0, s2, -s2]),
                np.array([s3, s3, s3]),
                np.array([s3, s3, -s3]),
                np.array([s3, -s3, s3]),
                np.array([-s3, s3, s3]),
            ]
            for ax_e in axes_3d[: max(0, eff_n_starts - 1)]:
                seed_q_mats.append(q_scale_est * (1.5 * np.outer(ax_e, ax_e) - 0.5 * np.eye(3)))
        else:
            # 2D sweep plane: stay strictly inside the observed plane spanned by vt_b[0], vt_b[1]
            e1, e2 = vt_b[0], vt_b[1]
            n_ang_s = max(12, eff_n_starts - 1)
            for k_ang in range(n_ang_s):
                th_k = math.pi * float(k_ang) / float(n_ang_s)
                u_k = math.cos(th_k) * e1 + math.sin(th_k) * e2
                v_k = -math.sin(th_k) * e1 + math.cos(th_k) * e2
                seed_q_mats.append((0.5 * q_scale_est) * (np.outer(u_k, u_k) - np.outer(v_k, v_k)))
        rot_initial_guesses = []
        for q_seed in seed_q_mats:
            g_dict: Dict[str, float] = {}
            if fit_knight_shift:
                g_dict.update(
                    {
                        "K_xx": float(k0[0, 0]),
                        "K_yy": float(k0[1, 1]),
                        "K_zz": float(k0[2, 2]),
                        "K_xy": float(k0[0, 1]),
                        "K_yz": float(k0[1, 2]),
                        "K_xz": float(k0[0, 2]),
                    }
                )
            g_dict.update(
                {
                    "nu_Q_xx": float(q_seed[0, 0]),
                    "nu_Q_yy": float(q_seed[1, 1]),
                    "nu_Q_xy": float(q_seed[0, 1]),
                    "nu_Q_yz": float(q_seed[1, 2]),
                    "nu_Q_xz": float(q_seed[0, 2]),
                }
            )
            if not enforce_traceless_nu_Q:
                g_dict["nu_Q_zz"] = float(q_seed[2, 2])
            rot_initial_guesses.append(g_dict)

    params_spec: Dict[str, Any] = {}
    if fit_knight_shift:
        params_spec.update(
            {
                "K_xx": {"init": float(k0[0, 0])},
                "K_yy": {"init": float(k0[1, 1])},
                "K_zz": {"init": float(k0[2, 2])},
                "K_xy": {"init": float(k0[0, 1])},
                "K_yz": {"init": float(k0[1, 2])},
                "K_xz": {"init": float(k0[0, 2])},
            }
        )
    if fit_quadrupole:
        params_spec.update(
            {
                "nu_Q_xx": {"init": float(q0[0, 0])},
                "nu_Q_yy": {"init": float(q0[1, 1])},
                "nu_Q_zz": (
                    {"tie": "-nu_Q_xx - nu_Q_yy"}
                    if enforce_traceless_nu_Q
                    else {"init": float(q0[2, 2])}
                ),
                "nu_Q_xy": {"init": float(q0[0, 1])},
                "nu_Q_yz": {"init": float(q0[1, 2])},
                "nu_Q_xz": {"init": float(q0[0, 2])},
            }
        )

    datasets_spec: List[Dict[str, Any]] = []
    for idx_s, sw in enumerate(rotation_sweeps):
        ang = np.asarray(sw["angles_deg"], dtype=np.float64).reshape(-1)
        rot_ax = tuple(float(x) for x in sw.get("rotation_axis", (0.0, 0.0, 1.0)))
        init_dir = (
            tuple(float(x) for x in sw["initial_direction"])
            if sw.get("initial_direction") is not None
            else None
        )
        b_mag = float(sw.get("b_ext_T", 10.0))
        f_obs = np.asarray(sw["frequencies_MHz"], dtype=np.float64)
        if f_obs.ndim == 2:
            f_obs_sorted = np.sort(f_obs, axis=1).reshape(-1)
            n_lines = f_obs.shape[1]
        else:
            f_obs_sorted = f_obs.reshape(-1)
            n_lines = 1
        sig_sw = sw.get("sigma_MHz")

        rot_mode = str(sw.get("rotate", "field"))

        def _make_sweep_model(
            ang_a: np.ndarray,
            ax_t: Tuple[float, float, float],
            id_t: Tuple[float, float, float] | None,
            b_t: float,
            nl: int,
            rm_t: str,
        ) -> Callable[[Any, Mapping[str, float]], np.ndarray]:
            def _fn(_x: Any, prm: Mapping[str, float]) -> np.ndarray:
                k_ten = np.array(
                    [
                        [prm.get("K_xx", 0.0), prm.get("K_xy", 0.0), prm.get("K_xz", 0.0)],
                        [prm.get("K_xy", 0.0), prm.get("K_yy", 0.0), prm.get("K_yz", 0.0)],
                        [prm.get("K_xz", 0.0), prm.get("K_yz", 0.0), prm.get("K_zz", 0.0)],
                    ],
                    dtype=np.float64,
                )
                q_ten = np.array(
                    [
                        [prm.get("nu_Q_xx", 0.0), prm.get("nu_Q_xy", 0.0), prm.get("nu_Q_xz", 0.0)],
                        [prm.get("nu_Q_xy", 0.0), prm.get("nu_Q_yy", 0.0), prm.get("nu_Q_yz", 0.0)],
                        [prm.get("nu_Q_xz", 0.0), prm.get("nu_Q_yz", 0.0), prm.get("nu_Q_zz", 0.0)],
                    ],
                    dtype=np.float64,
                )
                probe = NMRProbe(
                    isotope,
                    knight_shift_tensor=k_ten if fit_knight_shift else None,
                    nu_Q_tensor_MHz=q_ten if fit_quadrupole else None,
                )
                rp = probe.rotation_pattern(
                    ang_a,
                    rotation_axis=ax_t,
                    b_ext_T=b_t,
                    initial_direction=id_t,
                    rotate=rm_t,
                )
                out_f = np.zeros((ang_a.size, nl), dtype=np.float64)
                for ia, trs in enumerate(rp["transitions_per_angle"]):
                    # Keep the `nl` strongest allowed Delta m = +-1 NMR transitions, sorted ascending by frequency
                    top_trs = sorted(trs, key=lambda t: -float(t["intensity"]))[:nl]
                    out_f[ia, :] = sorted(float(t["freq_MHz"]) for t in top_trs)
                return out_f.reshape(-1)

            return _fn

        datasets_spec.append(
            {
                "name": str(sw.get("name", f"sweep_{idx_s}")),
                "x": np.repeat(ang, n_lines),
                "y": f_obs_sorted,
                "sigma": np.full_like(f_obs_sorted, float(sig_sw)) if isinstance(sig_sw, (int, float)) else sig_sw,
                "model": _make_sweep_model(ang, rot_ax, init_dir, b_mag, n_lines, rot_mode),
            }
        )

    fit_spec_rot: Dict[str, Any] = {
        "parameters": params_spec,
        "datasets": datasets_spec,
        "residual": "linear",
    }
    if priors:
        fit_spec_rot["priors"] = dict(priors)

    def _eval_unweighted_rms_mhz(params_d: Mapping[str, float]) -> float:
        res_chunks = [ds["model"](ds["x"], params_d) - ds["y"] for ds in datasets_spec]
        if not res_chunks:
            return 0.0
        r_all = np.concatenate(res_chunks)
        return float(math.sqrt(float(np.dot(r_all, r_all)) / max(1, r_all.size)))

    # Fast multi-start screening: score all candidate starts with 1 model eval each,
    # then refine sequentially from best to worst and stop early once a clear global minimum
    # is reached.
    equivalent_solutions: List[str] = []
    if rot_initial_guesses:
        default_guess: Dict[str, float] = {}
        for pk, pcfg in params_spec.items():
            if isinstance(pcfg, Mapping) and "init" in pcfg:
                default_guess[pk] = float(pcfg["init"])
        all_candidates: List[Dict[str, float]] = [default_guess] + list(rot_initial_guesses)
        scored_cands: List[Tuple[float, Dict[str, float]]] = []
        for cand in all_candidates:
            p_eval = dict(cand)
            if fit_quadrupole and enforce_traceless_nu_Q:
                p_eval["nu_Q_zz"] = -(p_eval.get("nu_Q_xx", 0.0) + p_eval.get("nu_Q_yy", 0.0))
            try:
                sc = _eval_unweighted_rms_mhz(p_eval)
            except Exception:
                sc = float("inf")
            scored_cands.append((sc, cand))
        scored_cands.sort(key=lambda t: t[0])

        has_any_sig_rot = any(ds.get("sigma") is not None for ds in datasets_spec)
        best_cert: FitCertificate | None = None
        best_rms_mhz = float("inf")
        minima: List[Tuple[float, FitCertificate]] = []
        for cand_idx, (_sc0, cand_g) in enumerate(scored_cands):
            sp_try = dict(fit_spec_rot)
            p_try = {k: dict(v) for k, v in params_spec.items()}
            for pk, pv in cand_g.items():
                if pk in p_try and "init" in p_try[pk]:
                    p_try[pk]["init"] = float(pv)
            sp_try["parameters"] = p_try
            try:
                c_try = run_declarative_fit(
                    sp_try,
                    refuse_on_rank_deficiency=False,
                    rank_tol=rank_tol,
                    x_bands=(),
                )
            except Exception:
                continue
            rms_try = _eval_unweighted_rms_mhz(c_try.parameters)
            minima.append((rms_try, c_try))
            if best_cert is None or rms_try < best_rms_mhz - 1.0e-9:
                best_cert = c_try
                best_rms_mhz = rms_try
            # Early stop only when the residual is compatible with the stated error bars. Two starts that agree may
            # share a wrong minimum, and a small residual in units of the line spacing is not a noise scale.
            good_fit = (typical_spacing > 0.0 and best_rms_mhz <= 0.01 * typical_spacing) and (
                has_any_sig_rot and math.isfinite(best_cert.chi2_red) and best_cert.chi2_red <= 2.5
            )
            if good_fit and (cand_idx >= 1 or (has_any_sig_rot and best_cert.chi2_red <= 2.0)):
                break
        # Other minima that describe the data equally well: leave out shift tensors more than three
        # times larger than the smallest one, keep the best of the rest, name the others.
        if best_cert is not None and fit_quadrupole:
            names_q = [n for n in ("nu_Q_xx", "nu_Q_yy", "nu_Q_xy", "nu_Q_xz", "nu_Q_yz") if n in best_cert.parameters]
            vec = lambda c: np.array([c.parameters[n] for n in names_q], dtype=np.float64)
            k_size = lambda c: max([abs(v) for n, v in c.parameters.items() if n.startswith("K_")] or [0.0])
            equal = sorted((m for m in minima if m[0] <= 1.25 * best_rms_mhz + 1.0e-9), key=lambda m: m[0])
            if equal:
                k_min = min(k_size(m[1]) for m in equal)
                equal.sort(key=lambda m: k_size(m[1]) > 3.0 * k_min)
                best_rms_mhz, best_cert = equal[0]
                v0 = vec(best_cert)
                scale_q = max(1.0e-12, float(np.max(np.abs(v0))))
                for rms_o, c_o in equal[1:]:
                    v_o = vec(c_o)
                    if min(float(np.max(np.abs(v_o - v0))), float(np.max(np.abs(v_o + v0)))) > 0.05 * scale_q:
                        note = (
                            f"another_solution: nu_Q = {dict(zip(names_q, np.round(v_o, 4).tolist()))} MHz with a largest shift "
                            f"component {k_size(c_o):.3g} fits the data as well (rms {rms_o:.3g} against {best_rms_mhz:.3g} MHz); "
                            "add a rotation about another axis, or error bars."
                        )
                        best_cert.warnings.append(note)
                        equivalent_solutions.append(note)
                        break
        if best_cert is None:
            cert = run_declarative_fit(
                fit_spec_rot,
                refuse_on_rank_deficiency=False,
                rank_tol=rank_tol,
                x_bands=(),
            )
            best_rms_mhz = _eval_unweighted_rms_mhz(cert.parameters)
        else:
            cert = best_cert
    else:
        cert = run_declarative_fit(
            fit_spec_rot,
            refuse_on_rank_deficiency=False,
            rank_tol=rank_tol,
            x_bands=(),
        )
        best_rms_mhz = _eval_unweighted_rms_mhz(cert.parameters)

    if typical_spacing > 0.0 and best_rms_mhz > 0.05 * typical_spacing:
        cert.warnings.append(
            f"large_rotation_pattern_residual: rms_residual={best_rms_mhz:.4g} MHz exceeds "
            f"5% of the typical line spacing ({typical_spacing:.4g} MHz); the fit may have settled in a local minimum."
        )
    prm_f = cert.parameters
    k_rec = np.array(
        [
            [prm_f.get("K_xx", 0.0), prm_f.get("K_xy", 0.0), prm_f.get("K_xz", 0.0)],
            [prm_f.get("K_xy", 0.0), prm_f.get("K_yy", 0.0), prm_f.get("K_yz", 0.0)],
            [prm_f.get("K_xz", 0.0), prm_f.get("K_yz", 0.0), prm_f.get("K_zz", 0.0)],
        ],
        dtype=np.float64,
    )
    q_raw = np.array(
        [
            [prm_f.get("nu_Q_xx", 0.0), prm_f.get("nu_Q_xy", 0.0), prm_f.get("nu_Q_xz", 0.0)],
            [prm_f.get("nu_Q_xy", 0.0), prm_f.get("nu_Q_yy", 0.0), prm_f.get("nu_Q_yz", 0.0)],
            [prm_f.get("nu_Q_xz", 0.0), prm_f.get("nu_Q_yz", 0.0), prm_f.get("nu_Q_zz", 0.0)],
        ],
        dtype=np.float64,
    )
    q_traceless = q_raw - (float(np.trace(q_raw)) / 3.0) * np.eye(3, dtype=np.float64)
    discrete_ambiguities: List[str] = list(equivalent_solutions)
    if fit_quadrupole:
        discrete_ambiguities.append(
            "overall_nu_Q_sign: +nu_Q and -nu_Q yield identical unpolarized NMR transition frequency spectra "
            "(exact time-reversal antiunitary equivalence H(B, K, -nu_Q) ~ -H(B, K, +nu_Q))."
        )
        if user_q0 and float(np.linalg.norm(q0)) > 1.0e-12:
            if float(np.sum(q_traceless * q0)) < 0.0:
                q_traceless = -q_traceless
                q_raw = -q_raw
        elif canonicalize_nu_Q_sign and float(np.linalg.norm(q_traceless)) > 1.0e-12:
            evals_q = np.linalg.eigvalsh(q_traceless)
            idx_max = int(np.argmax(np.abs(evals_q)))
            if float(evals_q[idx_max]) < 0.0:
                q_traceless = -q_traceless
                q_raw = -q_raw
        sign_conv_str = (
            "matched_initial_nu_Q" if user_q0 else ("pas_largest_principal_value_positive" if canonicalize_nu_Q_sign else "raw_optimizer_branch")
        )
        cert.assumption_checklist.append(
            {
                "parameter": "quadrupole_sign_convention",
                "resolved_value": sign_conv_str,
                "explicitly_specified": bool(user_q0),
                "confirm_if_ambiguous": "Unpolarized NMR spectra are invariant under nu_Q <-> -nu_Q; global sign canonicalized.",
            }
        )
    return {
        "K_tensor": k_rec,
        "nu_Q_tensor_MHz": q_traceless,
        "nu_Q_raw_tensor_MHz": q_raw,
        "certificate": cert,
        "unidentifiable_combinations": cert.unidentifiable_combinations,
        "data_only_unidentifiable_combinations": cert.data_only_unidentifiable_combinations,
        "inactive_parameters": cert.inactive_parameters,
        "discrete_ambiguities": discrete_ambiguities,
    }


# ============================================================================
# 5. ODMR Hamiltonian & Rate Inversion with First-Principles Priors (`F22` v2)
# ============================================================================


def invert_odmr_parameters(
    base_cycle: Any,
    odmr_sweeps: Sequence[Mapping[str, Any]],
    *,
    free_parameters: Sequence[str] = (
        "zfs_D_GHz",
        "zfs_E_GHz",
        "g_iso",
        "dephasing_rate_per_us",
        "isc_upper_ms1_per_us",
        "isc_lower_ms0_per_us",
    ),
    priors: Mapping[str, Mapping[str, Any]] | None = None,
    initial_overrides: Mapping[str, float] | None = None,
    parameter_bounds: Mapping[str, Tuple[float, float]] | None = None,
    adiabatic_elimination: bool = False,
    max_iter: int = 80,
    rank_tol: float = 1.0e-5,
) -> Dict[str, Any]:
    """
    Inverts CW ODMR spectra (at one or more magnetic fields / orientations / microwave drives)
    for spin-Hamiltonian (`zfs_D_GHz`, `zfs_E_GHz`, `g_iso`) and open-system optical-cycle rate
    parameters (`dephasing_rate_per_us`, `isc_upper_ms0_per_us`, `isc_upper_ms1_per_us`,
    `isc_lower_ms0_per_us`, `isc_lower_ms1_per_us`, `radiative_rate_per_us`, `t1_rate_per_us`)
    using `run_declarative_fit` (`F6`) with first-principles / literature Gaussian priors (`F21`, `F22`).

    Each entry in `odmr_sweeps` may contain:
      - `frequencies_MHz` (or `frequencies_GHz`): microwave frequency grid,
      - `contrast` (`(I_off - I_on) / I_off`) OR `normalized_pl` (`I_on / I_off = 1 - contrast`),
      - `b_ext_T`: 3-vector `(Bx, By, Bz)` in Tesla (default `(0, 0, 0)`),
      - `mw_rabi_MHz`: microwave Rabi frequency in `MHz` (default `0.5`),
      - `laser_rate_per_us`: optical pump rate in `us^-1` (default `1.0`),
      - `sigma`: optional per-point or scalar measurement standard deviation.

    Returns MAP parameter estimates, posterior `FitCertificate` (including `prior_pulls`,
    `prior_provenance`, and `data_only_unidentifiable_combinations` distinguishing data-determined
    vs prior-stabilized rate combinations), and the fitted `OpticalCycleModel`.
    """
    from .odmr_uncertainty import (
        apply_optical_cycle_parameter_overrides,
        extract_nominal_optical_cycle_parameters,
    )

    if not odmr_sweeps:
        raise ValueError("invert_odmr_parameters requires at least one ODMR sweep.")

    nom = extract_nominal_optical_cycle_parameters(base_cycle)
    init_ov = dict(initial_overrides or {})
    bounds_ov = dict(parameter_bounds or {})
    priors_in = dict(priors or {})

    # Alias F21 IngestedDefectPackage rate names cleanly if passed directly in priors
    prior_alias = {
        "k_rad_per_us": "radiative_rate_per_us",
        "k_isc_ms0_per_us": "isc_upper_ms0_per_us",
        "k_isc_ms1_per_us": "isc_upper_ms1_per_us",
        "k_shelf_to_ms0_per_us": "isc_lower_ms0_per_us",
        "k_shelf_to_ms1_per_us": "isc_lower_ms1_per_us",
        "spin_T1_rate_per_us": "t1_rate_per_us",
    }
    norm_priors: Dict[str, Dict[str, Any]] = {}
    for pk, pv in priors_in.items():
        canon_k = prior_alias.get(str(pk), str(pk))
        norm_priors[canon_k] = dict(pv)

    default_bounds: Dict[str, Tuple[float, float]] = {
        "zfs_D_GHz": (-20.0, 20.0),
        "zfs_E_GHz": (-6.0, 6.0),
        "g_iso": (0.5, 4.0),
        "dephasing_rate_per_us": (0.05, 500.0),
        "t1_rate_per_us": (1.0e-6, 100.0),
        "radiative_rate_per_us": (0.1, 1000.0),
        "isc_upper_ms0_per_us": (0.0, 1000.0),
        "isc_upper_ms1_per_us": (0.0, 1000.0),
        "isc_lower_ms0_per_us": (0.0, 1000.0),
        "isc_lower_ms1_per_us": (0.0, 1000.0),
    }

    # Automatic spectroscopic peak-centroid seeding for narrow Lorentzian ODMR dips so local LM starts
    # inside the resonance capture basin even when first-principles PyZFS priors are 50-150 MHz off!
    auto_seeds: Dict[str, float] = {}
    sweep_summaries: List[Tuple[float, float, float]] = []  # (|B|_T, mean_GHz, half_split_GHz)
    for sw in odmr_sweeps:
        f_m = (
            np.asarray(sw["frequencies_MHz"], dtype=np.float64).reshape(-1)
            if "frequencies_MHz" in sw
            else 1000.0 * np.asarray(sw["frequencies_GHz"], dtype=np.float64).reshape(-1)
        )
        c_m = (
            np.asarray(sw["contrast"], dtype=np.float64).reshape(-1)
            if ("contrast" in sw and sw["contrast"] is not None)
            else (1.0 - np.asarray(sw["normalized_pl"], dtype=np.float64).reshape(-1))
        )
        if f_m.size < 5 or float(np.max(c_m) - np.min(c_m)) <= 1.0e-6:
            continue
        b_mag = float(np.linalg.norm(np.asarray(sw.get("b_ext_T", (0.0, 0.0, 0.0)), dtype=np.float64)))
        idx_p1 = int(np.argmax(c_m))
        f1 = float(f_m[idx_p1])
        df_step = float(np.median(np.abs(np.diff(f_m)))) if f_m.size > 1 else 2.0
        # Mask exclusion window around peak 1 to locate secondary resonance branch
        far_mask = np.abs(f_m - f1) >= max(4.0 * df_step, 8.0)
        if np.any(far_mask):
            c_far = np.where(far_mask, c_m, -np.inf)
            idx_p2 = int(np.argmax(c_far))
            if float(c_m[idx_p2]) >= 0.25 * float(c_m[idx_p1]):
                f2 = float(f_m[idx_p2])
                sweep_summaries.append((b_mag, 0.5e-3 * (f1 + f2), 0.5e-3 * abs(f2 - f1)))
                continue
        sweep_summaries.append((b_mag, 1.0e-3 * f1, 0.0))

    if sweep_summaries:
        sweep_summaries.sort(key=lambda t: t[0])
        b_lo_s, d_est_ghz, hs_lo_ghz = sweep_summaries[0]
        if abs(float(nom.get("zfs_D_GHz", 1.0))) > 1.0e-6 and float(nom.get("zfs_D_GHz", 1.0)) < 0.0:
            d_est_ghz = -d_est_ghz
        auto_seeds["zfs_D_GHz"] = d_est_ghz
        if b_lo_s <= 1.0e-5 and hs_lo_ghz > 0.0:
            auto_seeds["zfs_E_GHz"] = hs_lo_ghz
        if len(sweep_summaries) >= 2:
            b_hi_s, _, hs_hi_ghz = sweep_summaries[-1]
            if b_hi_s - b_lo_s > 5.0e-4 and hs_hi_ghz > hs_lo_ghz:
                # (hs_hi)^2 - (hs_lo)^2 ~ (g * mu_B / h)^2 * (B_hi^2 - B_lo^2), mu_B/h = 13.996245 GHz/T
                denom_b2 = (b_hi_s * b_hi_s) - (b_lo_s * b_lo_s)
                if denom_b2 > 1.0e-12:
                    g_est = math.sqrt(max(0.0, hs_hi_ghz * hs_hi_ghz - hs_lo_ghz * hs_lo_ghz) / denom_b2) / 13.996244936
                    if 0.5 <= g_est <= 4.0:
                        auto_seeds["g_iso"] = g_est
                        e2_est = hs_lo_ghz * hs_lo_ghz - (g_est * 13.996244936 * b_lo_s) ** 2
                        if e2_est > 0.0:
                            auto_seeds["zfs_E_GHz"] = math.sqrt(e2_est)

    params_spec: Dict[str, Any] = {}
    for p_nm in free_parameters:
        k_s = str(p_nm)
        if k_s in init_ov:
            v0 = float(init_ov[k_s])
        elif k_s in auto_seeds:
            v0 = float(auto_seeds[k_s])
        elif k_s in norm_priors and "mean" in norm_priors[k_s]:
            v0 = float(norm_priors[k_s]["mean"])
        elif k_s in nom:
            v0 = float(nom[k_s])
        else:
            raise ValueError(f"Unknown ODMR parameter {k_s!r} in invert_odmr_parameters.")
        lo_b, hi_b = bounds_ov.get(k_s, default_bounds.get(k_s, (-np.inf, np.inf)))
        v0 = float(np.clip(v0, lo_b, hi_b))
        params_spec[k_s] = {"init": v0, "min": float(lo_b), "max": float(hi_b)}

    datasets_spec: List[Dict[str, Any]] = []
    for idx_s, sw in enumerate(odmr_sweeps):
        if "frequencies_MHz" in sw:
            f_mhz = np.asarray(sw["frequencies_MHz"], dtype=np.float64).reshape(-1)
        elif "frequencies_GHz" in sw:
            f_mhz = 1000.0 * np.asarray(sw["frequencies_GHz"], dtype=np.float64).reshape(-1)
        else:
            raise ValueError(f"ODMR sweep {idx_s} must specify 'frequencies_MHz' or 'frequencies_GHz'.")

        if "contrast" in sw and sw["contrast"] is not None:
            y_obs = np.asarray(sw["contrast"], dtype=np.float64).reshape(-1)
            obs_mode = "contrast"
        elif "normalized_pl" in sw and sw["normalized_pl"] is not None:
            y_obs = np.asarray(sw["normalized_pl"], dtype=np.float64).reshape(-1)
            obs_mode = "normalized_pl"
        else:
            raise ValueError(f"ODMR sweep {idx_s} must specify 'contrast' or 'normalized_pl'.")

        b_vec = tuple(float(x) for x in sw.get("b_ext_T", (0.0, 0.0, 0.0)))
        rabi_v = float(sw.get("mw_rabi_MHz", 0.5))
        laser_v = float(sw.get("laser_rate_per_us", 1.0))
        coil_v = sw.get("coil_direction")
        sig_v = sw.get("sigma")

        def _make_odmr_model(
            f_arr: np.ndarray,
            bv: Tuple[float, float, float],
            rv: float,
            lv: float,
            cv: Any,
            om: str,
        ) -> Callable[[Any, Mapping[str, float]], np.ndarray]:
            def _fn(_x: Any, prm: Mapping[str, float]) -> np.ndarray:
                cyc = apply_optical_cycle_parameter_overrides(base_cycle, prm)
                res = cyc.cw_spectrum(
                    f_arr,
                    b_ext_T=bv,
                    laser_rate_per_us=lv,
                    mw_rabi_MHz=rv,
                    coil_direction=cv,
                    adiabatic_elimination=adiabatic_elimination,
                )
                c_arr = np.asarray(res["contrast"], dtype=np.float64)
                return c_arr if om == "contrast" else (1.0 - c_arr)

            return _fn

        datasets_spec.append(
            {
                "name": str(sw.get("name", f"odmr_sweep_{idx_s}")),
                "x": f_mhz,
                "y": y_obs,
                "sigma": (
                    np.full_like(y_obs, float(sig_v))
                    if isinstance(sig_v, (int, float))
                    else (np.asarray(sig_v, dtype=np.float64) if sig_v is not None else None)
                ),
                "model": _make_odmr_model(f_mhz, b_vec, rabi_v, laser_v, coil_v, obs_mode),
            }
        )

    active_priors = {k: v for k, v in norm_priors.items() if k in params_spec}
    fit_spec: Dict[str, Any] = {
        "parameters": params_spec,
        "datasets": datasets_spec,
        "residual": "linear",
    }
    if active_priors:
        fit_spec["priors"] = active_priors

    cert = run_declarative_fit(
        fit_spec,
        refuse_on_rank_deficiency=False,
        rank_tol=rank_tol,
        max_iter=max_iter,
        x_bands=(),
    )
    fitted_cycle = apply_optical_cycle_parameter_overrides(base_cycle, cert.parameters)
    return {
        "parameters": dict(cert.parameters),
        "standard_errors": dict(cert.standard_errors),
        "prior_pulls": dict(cert.prior_pulls),
        "prior_provenance": dict(cert.prior_provenance),
        "data_only_unidentifiable_combinations": list(cert.data_only_unidentifiable_combinations),
        "data_only_inactive_parameters": tuple(cert.data_only_inactive_parameters),
        "certificate": cert,
        "fitted_cycle": fitted_cycle,
    }
