# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Verification map: which module is checked against what, drawn from the cross-check declarations.

The input is the JSON written by `equipoise verify --json-out` (`CrossCheckSuiteReport.to_dict()`). Its items
carry `checks`, one `verification.CheckRecord` per component, with the modules under test (`subject`), the
modules that compute the reference (`against`) and the kind of reference (`reference_kind`). From these the
module draws

- `render_verification_map_svg`: every module of the package on a circle, grouped by family, the analytic,
  literature and in-suite references in the centre, and one line per check, coloured by the kind of
  reference and dashed when the check is weak. Modules that no suite touches stay grey.
- `render_verification_map_html`: the same map as an explorer page. Hovering a module, a line or a centre anchor
  opens a card with the checks behind it (what is compared, the numbers, the reference and the publication it
  comes from, linked through `docs/references.md`); the checks of each suite are listed below the map.
- `verification_matrix_markdown`: the compact README table (suite, modules compared, kinds of reference,
  worst measured / tolerance, strength).

`MODULE_FAMILIES` assigns every module of the package to one family, or to `INFRASTRUCTURE_MODULES`;
`check_module_families` reports modules that are missing, so a new module has to be placed on the map.
"""

from __future__ import annotations

import html
import json
import math
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "ANCHORS",
    "INFRASTRUCTURE_MODULES",
    "INLINE_REFERENCES",
    "KIND_STYLE",
    "MODULE_FAMILIES",
    "ModuleFamily",
    "build_verification_graph",
    "check_module_families",
    "citation_index",
    "find_citations",
    "render_verification_map_html",
    "render_verification_map_svg",
    "verification_matrix_markdown",
]


@dataclass(frozen=True)
class ModuleFamily:
    key: str
    label_en: str
    label_ja: str
    color: str
    modules: Tuple[str, ...]


#: Every module of the package, by family, in the order drawn clockwise from the top.
MODULE_FAMILIES: Tuple[ModuleFamily, ...] = (
    ModuleFamily(
        "ground", "Ground states & tensor networks", "基底状態・テンソルネットワーク", "#2563eb",
        ("lab", "statevector", "kitaev", "kitaev3d", "jkgamma", "camps", "spin1", "boson", "fermion", "kondo",
         "multilayer_hubbard", "tj_model", "effective_models", "lattice_graph", "lattice_graph_components"),
    ),
    ModuleFamily(
        "finite_t", "Finite temperature & Monte Carlo", "有限温度・モンテカルロ", "#0d9488",
        ("ftlm", "sectors", "symmetry", "tpq", "purification", "metts", "sse_qmc", "classical_mc", "spin_ice",
         "plateaus", "disorder", "bec_qcp", "vdw_magnetism"),
    ),
    ModuleFamily(
        "dynamics", "Dynamics & spectroscopy", "動的応答・分光", "#7c3aed",
        ("thermo_dynamics", "mps_dynamics", "analytic_continuation", "rixs_raman", "thermal_hall", "lswt",
         "resonance"),
    ),
    ModuleFamily(
        "electrons", "Correlated electrons & impurities", "相関電子・不純物", "#db2777",
        ("impurity", "dmft", "fluctuation_pairing", "fluctuation_dynamic", "fluctuation_filon",
         "fluctuation_eliashberg", "fluctuation_instability", "fluctuation_flex", "fluctuation_flex_gap",
         "fluctuation_flex_hf", "fluctuation_nmr", "broken_symmetry_rpa", "superconducting_nambu",
         "spin_orbit_pairing", "tpsc_correlations"),
    ),
    ModuleFamily(
        "materials", "Materials, crystal fields & NMR", "物質・結晶場・NMR", "#d97706",
        ("single_ion", "downfolding", "multiplet_lattice", "cef_superposition", "abinitio", "dfpt",
         "property_tensors", "distribution_average", "elasticity", "phase_stability", "cluster_expansion",
         "melt_growth", "vapor_growth", "solid_state_synthesis", "post_growth_annealing",
         "container_compatibility", "powder_xrd", "pourbaix_leaching", "ttt_kinetics", "fitting",
         "spin_crossover"),
    ),
    ModuleFamily(
        "defects", "Defects & quantum sensing", "欠陥・量子センシング", "#65a30d",
        ("defect_screening", "defect_candidates", "charge_environment", "charge_neutrality", "substitutional_lattice",
         "excitation_kmc", "open_system", "pulsed_odmr", "odmr_uncertainty", "nv_stress", "spin_stress", "p1_bath",
         "cce", "ruby_pair"),
    ),
    ModuleFamily(
        "sampling", "Exact group sampling", "厳密群サンプリング", "#475569",
        ("clifford", "frames", "versor", "frame_benchmark"),
    ),
)

#: Modules that hold no physics to verify (interfaces, plumbing, units, the verification code itself).
INFRASTRUCTURE_MODULES: Tuple[str, ...] = (
    "__init__", "__main__", "cli", "mcp_server", "notebook_kernel", "stm", "provenance", "explorer_nav", "units",
    "verification", "verification_map", "cross_check",
)

#: References written inside a suite rather than in a module (drawn with the anchors in the centre).
INLINE_REFERENCES: Dict[str, str] = {
    "inline_dense_ed": "dense exact diagonalization written in the suite",
    "inline_lattice_sum": "direct lattice sum written in the suite",
    "inline_exact_enumeration": "direct configurational partition-function sum written in the suite",
}

#: Reference anchors in the centre of the map: key -> (English label, Japanese label).
ANCHORS: Dict[str, Tuple[str, str]] = {
    "analytic": ("Analytic", "解析解"),
    "literature": ("Literature", "文献値"),
    "inline": ("In-suite exact", "スイート内厳密計算"),
}

#: Reference kind -> (colour, English label, Japanese label).
KIND_STYLE: Dict[str, Tuple[str, str, str]] = {
    "analytic": ("#059669", "analytic result", "解析解"),
    "independent_implementation": ("#2563eb", "independent implementation", "独立実装"),
    "literature": ("#9333ea", "literature value", "文献値"),
    "self_consistency": ("#94a3b8", "self-consistency (weak)", "自己整合（弱い）"),
    "same_code_regression": ("#ca8a04", "same-code regression (weak)", "同一コード回帰（弱い）"),
}

#: Colour of a check whose reference is exact (`CheckRecord.exact_reference`: ED, exact enumeration, exact
#: free-fermion solution); other independent implementations keep the colour of their kind.
EXACT_COLOR = "#ea580c"

#: Exact method -> (node tag, English name, Japanese name).
EXACT_STYLE: Dict[str, Tuple[str, str, str]] = {
    "ED": ("ED", "ED", "ED"),
    "exact_enumeration": ("Z", "exact enumeration", "全状態和"),
    "free_fermion": ("FF", "free-fermion exact", "自由フェルミオン厳密解"),
}

_FAMILY_OF: Dict[str, ModuleFamily] = {m: f for f in MODULE_FAMILIES for m in f.modules}

_TEXT = {
    "en": {
        "title": "Verification map of Equipoise",
        "sub": "Each line is one declared check of `equipoise verify`; dashed lines are weak checks.",
        "kinds": "Reference",
        "lines": "Line",
        "strong": "strong check",
        "weak": "weak check (loose tolerance, self-consistency or known limitation)",
        "nodes": "Module",
        "n_verified": "checked by a strong check",
        "n_weak": "checked only by weak checks",
        "n_ref": "used only as a reference",
        "n_none": "no cross-check suite (unit tests only)",
        "loop": "loop: compared within the same module",
        "exact": "independent, exact reference",
        "approx": "independent, other method",
        "tags": "tag after a module name: it supplies an exact reference\nED = exact diagonalization\nZ = sum over all states\nFF = free-fermion exact solution",
        "summary": "{n_checks} checks in {n_suites} suites · {n_verified} of {n_modules} modules checked by a strong check",
    },
    "ja": {
        "title": "Equipoise の検証マップ",
        "sub": "線 1 本が `equipoise verify` の宣言済みチェック 1 件。破線は弱いチェック。",
        "kinds": "参照の種類",
        "lines": "線",
        "strong": "強いチェック",
        "weak": "弱いチェック（許容値が緩い・自己整合・ 既知の限界）",
        "nodes": "モジュール",
        "n_verified": "強いチェックで検証",
        "n_weak": "弱いチェックのみ",
        "n_ref": "参照としてのみ使用",
        "n_none": "相互検証スイートなし（単体テストのみ）",
        "loop": "輪：同じモジュール内で比較",
        "exact": "独立実装：厳密計算",
        "approx": "独立実装：その他の手法",
        "tags": "名前の後の記号：厳密参照を与える\nED＝厳密対角化、Z＝全状態和\nFF＝自由フェルミオン厳密解",
        "summary": "{n_suites} スイート・{n_checks} チェック · {n_modules} モジュール中 {n_verified} が強いチェックで検証",
    },
}


# ----------------------------------------------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------------------------------------------


def _package_modules(pkg_dir: pathlib.Path | None = None) -> List[str]:
    root = pkg_dir if pkg_dir is not None else pathlib.Path(__file__).resolve().parent
    return sorted(p.stem for p in root.glob("*.py"))


def check_module_families(pkg_dir: pathlib.Path | None = None) -> Dict[str, List[str]]:
    """Modules of the package not on the map (`unmapped`), map entries with no module (`unknown`), duplicates."""
    present = set(_package_modules(pkg_dir))
    listed = [m for f in MODULE_FAMILIES for m in f.modules] + list(INFRASTRUCTURE_MODULES)
    seen: set = set()
    dup = sorted({m for m in listed if m in seen or seen.add(m)})
    return {
        "unmapped": sorted(present - set(listed)),
        "unknown": sorted(set(listed) - present),
        "duplicates": dup,
    }


def _ratio(measured: Any, tolerance: Any) -> float:
    try:
        m, t = float(measured), float(tolerance)
    except (TypeError, ValueError):
        return math.nan
    if not math.isfinite(m):
        return math.inf
    if t <= 0.0:
        return 0.0 if m <= 0.0 else math.inf
    return m / t


def build_verification_graph(report: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Nodes (one per mapped module), anchors and edges from a `CrossCheckSuiteReport.to_dict()` payload.

    An edge joins a module under test to the module, anchor or (for a comparison inside one module, and for
    self-consistency) itself. Checks with the same endpoints, kind and weakness share one edge.
    """
    items = list(report.get("items", []))
    edges: Dict[Tuple[str, str, str, bool, str], Dict[str, Any]] = {}
    exact_for: Dict[str, set] = {}
    n_exact = 0
    as_subject_strong: Dict[str, int] = {}
    as_subject_weak: Dict[str, int] = {}
    as_reference: Dict[str, int] = {}
    unknown: set = set()
    n_checks = 0
    by_kind: Dict[str, int] = {k: 0 for k in KIND_STYLE}

    def _known(name: str) -> bool:
        if name in _FAMILY_OF or name in INLINE_REFERENCES:
            return True
        unknown.add(name)
        return False

    for it in items:
        suite = str(it.get("suite"))
        for c in it.get("checks", []) or []:
            n_checks += 1
            kind = str(c.get("reference_kind"))
            by_kind[kind] = by_kind.get(kind, 0) + 1
            weak = bool(c.get("weak"))
            subj = [s for s in (c.get("subject") or []) if _known(s)]
            agn = [a for a in (c.get("against") or []) if _known(a)]
            rec = {
                "cid": n_checks - 1,
                "suite": suite,
                "name": c.get("name"),
                "measured": c.get("measured"),
                "tolerance": c.get("tolerance"),
                "ratio": _ratio(c.get("measured"), c.get("tolerance")),
                "passed": bool(c.get("passed")),
                "reference_kind": kind,
                "reference": c.get("reference") or "",
                "weak_reasons": list(c.get("weak_reasons") or []),
                "exact_reference": str(c.get("exact_reference") or ""),
            }
            exact = rec["exact_reference"] if kind == "independent_implementation" else ""
            if rec["exact_reference"]:
                n_exact += 1
                for a in agn:
                    if a in _FAMILY_OF:
                        exact_for.setdefault(a, set()).add(rec["exact_reference"])
            targets: List[str] = []
            if kind in ("analytic", "literature"):
                targets = [f"@{kind}"]
            elif kind == "independent_implementation":
                for a in agn:
                    targets.append("@inline" if a in INLINE_REFERENCES else a)
            if not targets and kind in ("self_consistency", "same_code_regression", "independent_implementation"):
                targets = ["@self"]
            for s in subj:
                if s in INLINE_REFERENCES:
                    continue
                (as_subject_weak if weak else as_subject_strong)[s] = (as_subject_weak if weak else as_subject_strong).get(s, 0) + 1
                for tgt in targets:
                    t = s if tgt in ("@self",) or tgt == s else tgt
                    key = (s, t, kind, weak, exact)
                    e = edges.setdefault(key, {"source": s, "target": t, "kind": kind, "weak": weak, "exact": exact, "checks": []})
                    e["checks"].append(rec)
            for a in agn:
                if a in _FAMILY_OF and a not in subj:
                    as_reference[a] = as_reference.get(a, 0) + 1

    nodes = []
    for fam in MODULE_FAMILIES:
        for m in fam.modules:
            if as_subject_strong.get(m):
                status = "verified"
            elif as_subject_weak.get(m):
                status = "weak_only"
            elif as_reference.get(m):
                status = "reference_only"
            else:
                status = "none"
            nodes.append({
                "id": m,
                "family": fam.key,
                "status": status,
                "n_strong": as_subject_strong.get(m, 0),
                "n_weak": as_subject_weak.get(m, 0),
                "n_as_reference": as_reference.get(m, 0),
                "exact_reference_for": sorted(exact_for.get(m, set()), key=lambda k: list(EXACT_STYLE).index(k)),
            })
    counts = {s: sum(1 for n in nodes if n["status"] == s) for s in ("verified", "weak_only", "reference_only", "none")}
    return {
        "nodes": nodes,
        "edges": list(edges.values()),
        "unknown_modules": sorted(unknown),
        "summary": {
            "n_suites": len(items),
            "n_checks": n_checks,
            "n_weak_checks": sum(1 for it in items for c in (it.get("checks") or []) if c.get("weak")),
            "by_kind": by_kind,
            "n_exact_reference": n_exact,
            "n_exact_independent": sum(1 for it in items for c in (it.get("checks") or [])
                                       if c.get("exact_reference") and c.get("reference_kind") == "independent_implementation"),
            "n_modules": len(nodes),
            "n_verified": counts["verified"],
            "n_weak_only": counts["weak_only"],
            "n_reference_only": counts["reference_only"],
            "n_none": counts["none"],
            "all_passed": bool(report.get("all_passed")),
            "undeclared_suites": [str(it.get("suite")) for it in items if not it.get("checks")],
        },
    }


# ----------------------------------------------------------------------------------------------------------------
# SVG
# ----------------------------------------------------------------------------------------------------------------

_CX, _CY, _R = 482.0, 482.0, 238.0
_LABEL_GAP = 20.0  # node -> start of its label
_BAND = _R + 196.0  # family arc, outside the longest module label
_ANCHOR_POS = {"@analytic": (_CX, _CY - 44.0), "@literature": (_CX - 44.0, _CY + 32.0), "@inline": (_CX + 44.0, _CY + 32.0)}


def _layout() -> Dict[str, Tuple[float, float, float]]:
    """Module -> (x, y, angle in radians), families separated by one empty slot."""
    slots: List[str | None] = []
    for fam in MODULE_FAMILIES:
        slots.extend(fam.modules)
        slots.append(None)
    n = len(slots)
    pos: Dict[str, Tuple[float, float, float]] = {}
    for i, m in enumerate(slots):
        if m is None:
            continue
        ang = -0.5 * math.pi + 2.0 * math.pi * (i + 0.5) / n
        pos[m] = (_CX + _R * math.cos(ang), _CY + _R * math.sin(ang), ang)
    return pos


def _family_arcs() -> List[Tuple[ModuleFamily, float, float]]:
    slots_per = [len(f.modules) + 1 for f in MODULE_FAMILIES]
    n = sum(slots_per)
    out, i0 = [], 0
    for fam, k in zip(MODULE_FAMILIES, slots_per):
        a0 = -0.5 * math.pi + 2.0 * math.pi * (i0 + 0.1) / n
        a1 = -0.5 * math.pi + 2.0 * math.pi * (i0 + k - 1 + 0.9) / n
        out.append((fam, a0, a1))
        i0 += k
    return out


def _arc_path(r: float, a0: float, a1: float, reverse: bool = False) -> str:
    if reverse:
        a0, a1 = a1, a0
    x0, y0 = _CX + r * math.cos(a0), _CY + r * math.sin(a0)
    x1, y1 = _CX + r * math.cos(a1), _CY + r * math.sin(a1)
    large = 1 if abs(a1 - a0) > math.pi else 0
    sweep = 0 if reverse else 1
    return f"M {x0:.1f} {y0:.1f} A {r:.1f} {r:.1f} 0 {large} {sweep} {x1:.1f} {y1:.1f}"


def _fmt(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f == 0.0:
        return "0"
    if not math.isfinite(f):
        return str(f)
    return f"{f:.2g}" if (abs(f) >= 1e-2 and abs(f) < 1e3) else f"{f:.1e}"


def _edge_title(e: Mapping[str, Any]) -> str:
    rows = [f"{e['source']} → {e['target'] if not str(e['target']).startswith('@') else e['target'][1:]}"]
    for c in e["checks"]:
        ref = f" vs {c['reference']}" if c.get("reference") else ""
        rows.append(f"[{c['suite']}] {c['name']}{ref}: {_fmt(c['measured'])} / {_fmt(c['tolerance'])}"
                    + (" — WEAK: " + "; ".join(c["weak_reasons"]) if c["weak_reasons"] else ""))
    return "\n".join(rows)


def render_verification_map_svg(report: Mapping[str, Any], *, lang: str = "en", interactive_ids: bool = False) -> str:
    """The verification map as a standalone SVG (white background, legend on the right)."""
    tx = _TEXT["ja" if lang == "ja" else "en"]
    li = 2 if lang == "ja" else 1
    g = build_verification_graph(report)
    pos = _layout()
    node_by_id = {n["id"]: n for n in g["nodes"]}
    w, h = 1300, 970
    out: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, \'Hiragino Sans\', \'Noto Sans JP\', sans-serif">',
        "<style>.vm-edge{fill:none;stroke-linecap:round}.vm-dim .vm-edge{opacity:.08}.vm-dim .vm-edge.hl{opacity:.95}"
        ".vm-dim .vm-node{opacity:.35}.vm-dim .vm-node.hl{opacity:1}</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
    ]
    # Family bands and labels.
    for k, (fam, a0, a1) in enumerate(_family_arcs()):
        out.append(f'<path d="{_arc_path(_BAND, a0, a1)}" stroke="{fam.color}" stroke-width="7" fill="none" opacity="0.85"/>')
        mid = 0.5 * (a0 + a1)
        lower = math.sin(mid) > 0.15
        out.append(f'<path id="vm-fam-{k}" d="{_arc_path(_BAND + 14 if lower else _BAND + 9, a0, a1, reverse=lower)}" fill="none"/>')
        out.append(
            f'<text font-size="15" font-weight="700" fill="{fam.color}"><textPath href="#vm-fam-{k}" startOffset="50%" '
            f'text-anchor="middle" dominant-baseline="{"hanging" if lower else "auto"}">'
            f"{html.escape(fam.label_ja if lang == 'ja' else fam.label_en)}</textPath></text>"
        )
    # Edges.
    out.append('<g id="vm-edges">')
    hits: List[str] = []
    for ei, e in sorted(enumerate(g["edges"]), key=lambda p: (not p[1]["weak"], p[1]["kind"] != "self_consistency")):
        s, t = e["source"], e["target"]
        if s not in pos:
            continue
        color = EXACT_COLOR if e.get("exact") else KIND_STYLE.get(e["kind"], ("#000", "", ""))[0]
        if any(not c["passed"] for c in e["checks"]):
            color = "#dc2626"
        width = min(1.4 + 0.8 * (len(e["checks"]) - 1), 5.0)
        dash = ' stroke-dasharray="5 4"' if e["weak"] else ""
        x0, y0, ang = pos[s]
        if t == s:
            # Comparison inside one module (or self-consistency): a small loop just outside the node.
            off = -0.022 if e["kind"] == "independent_implementation" else 0.022
            lx = _CX + (_R - 11.0) * math.cos(ang + off)
            ly = _CY + (_R - 11.0) * math.sin(ang + off)
            tag, geom = "circle", f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="6.5"'
        else:
            x1, y1 = _ANCHOR_POS[t] if t.startswith("@") else pos[t][:2]
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            k = 0.25 if not t.startswith("@") else 0.6
            cx, cy = _CX + k * (mx - _CX), _CY + k * (my - _CY)
            tag, geom = "path", f'<path d="M {x0:.1f} {y0:.1f} Q {cx:.1f} {cy:.1f} {x1:.1f} {y1:.1f}"'
        suites = " ".join(sorted({c["suite"] for c in e["checks"]}))
        if interactive_ids:
            # The explorer page shows a card instead of the <title> tooltip; a wide transparent copy of each line,
            # drawn above all lines, makes the thin lines easy to hover.
            out.append(
                f'{geom} class="vm-edge" stroke="{color}" stroke-width="{width:.1f}"{dash} opacity="{0.5 if e["weak"] else 0.75}"'
                f' data-edge="{ei}" data-suites="{html.escape(suites)}" data-nodes="{html.escape(s)} {html.escape(t)}"></{tag}>'
            )
            hits.append(f'{geom} class="vm-hit" data-edge="{ei}" fill="none" stroke="transparent" stroke-width="9"></{tag}>')
        else:
            out.append(
                f'{geom} class="vm-edge" stroke="{color}" stroke-width="{width:.1f}"{dash} opacity="{0.5 if e["weak"] else 0.75}"'
                f'><title>{html.escape(_edge_title(e))}</title></{tag}>'
            )
    out.append("</g>")
    if hits:
        out.append('<g id="vm-hits">' + "".join(hits) + "</g>")
    # Anchors.
    for key, (x, y) in _ANCHOR_POS.items():
        kind = key[1:]
        color = KIND_STYLE["analytic"][0] if kind == "analytic" else (KIND_STYLE["literature"][0] if kind == "literature" else "#334155")
        label = ANCHORS[kind][li - 1]
        if interactive_ids:
            out.append(f'<g class="vm-anchor" data-anchor="{html.escape(key)}">')
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="30" fill="#ffffff" stroke="{color}" stroke-width="2.5"/>')
        words = label.split(" ") if lang != "ja" else [label]
        size = 10.5 if lang != "ja" else 10.0
        if lang == "ja" and len(label) > 5:
            words = [label[: len(label) // 2], label[len(label) // 2:]]
        for j, wd in enumerate(words):
            yy = y + (j - 0.5 * (len(words) - 1)) * 12.0 + 3.5
            out.append(f'<text x="{x:.1f}" y="{yy:.1f}" font-size="{size}" font-weight="700" text-anchor="middle" fill="{color}">{html.escape(wd)}</text>')
        if interactive_ids:
            out.append("</g>")
    # Nodes and labels.
    for m, (x, y, ang) in pos.items():
        n = node_by_id[m]
        fam = _FAMILY_OF[m]
        st = n["status"]
        if st == "verified":
            fill, stroke, sdash, tcol = fam.color, fam.color, "", "#0f172a"
        elif st == "weak_only":
            fill, stroke, sdash, tcol = "#ffffff", fam.color, ' stroke-dasharray="2 2"', "#334155"
        elif st == "reference_only":
            fill, stroke, sdash, tcol = "#ffffff", fam.color, "", "#334155"
        else:
            fill, stroke, sdash, tcol = "#e2e8f0", "#cbd5e1", "", "#94a3b8"
        deg = math.degrees(ang)
        left = math.cos(ang) < 0
        lr = _R + _LABEL_GAP
        lx, ly = _CX + lr * math.cos(ang), _CY + lr * math.sin(ang)
        rot = deg + 180.0 if left else deg
        tip = f"{m}: {n['n_strong']} strong, {n['n_weak']} weak checks; reference for {n['n_as_reference']}"
        tags = [EXACT_STYLE[k][0] for k in n.get("exact_reference_for", [])]
        tag_svg = (f'<tspan font-size="9.5" font-weight="700" fill="{EXACT_COLOR}" dx="4">{html.escape("·".join(tags))}</tspan>'
                   if tags else "")
        if tags:
            tip += "; exact reference: " + ", ".join(EXACT_STYLE[k][1] for k in n["exact_reference_for"])
        data = f' data-node="{html.escape(m)}"' if interactive_ids else ""
        title = "" if interactive_ids else f"<title>{html.escape(tip)}</title>"
        out.append(
            f'<g class="vm-node"{data}>{title}'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{fill}" stroke="{stroke}" stroke-width="2"{sdash}/>'
            f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="11.5" fill="{tcol}" text-anchor="{"end" if left else "start"}" '
            f'dominant-baseline="middle" transform="rotate({rot:.1f} {lx:.1f} {ly:.1f})" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">{html.escape(m)}{tag_svg}</text></g>'
        )
    # Legend.
    x0, y = 975, 52
    out.append(f'<text x="{x0}" y="{y}" font-size="20" font-weight="700" fill="#0f172a">{html.escape(tx["title"])}</text>')
    s = g["summary"]
    y += 24
    for line in _wrap(tx["summary"].format(**s), 40 if lang != "ja" else 22):
        out.append(f'<text x="{x0}" y="{y}" font-size="12.5" fill="#475569">{html.escape(line)}</text>')
        y += 17
    y += 14
    out.append(f'<text x="{x0}" y="{y}" font-size="13" font-weight="700" fill="#0f172a">{html.escape(tx["kinds"])}</text>')
    y += 8
    legend_rows: List[Tuple[str, str, int, bool]] = []
    for kind, (color, en, ja) in KIND_STYLE.items():
        dashed = kind in ("self_consistency", "same_code_regression")
        if kind == "independent_implementation":
            n_ex = int(s.get("n_exact_independent", 0))
            legend_rows.append((EXACT_COLOR, tx["exact"], n_ex, False))
            legend_rows.append((color, tx["approx"], s["by_kind"].get(kind, 0) - n_ex, False))
        else:
            legend_rows.append((color, ja if lang == "ja" else en, s["by_kind"].get(kind, 0), dashed))
    for color, label, cnt, dashed in legend_rows:
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        for line_i, line in enumerate(_wrap(f"{label} ({cnt})", 38 if lang != "ja" else 21)):
            y += 18 if line_i else 20
            if line_i == 0:
                out.append(f'<line x1="{x0}" y1="{y - 4}" x2="{x0 + 34}" y2="{y - 4}" stroke="{color}" stroke-width="3"{dash}/>')
            out.append(f'<text x="{x0 + 42}" y="{y}" font-size="12.5" fill="#1e293b">{html.escape(line)}</text>')
    y += 28
    out.append(f'<text x="{x0}" y="{y}" font-size="13" font-weight="700" fill="#0f172a">{html.escape(tx["lines"])}</text>')
    y += 22
    out.append(f'<line x1="{x0}" y1="{y - 4}" x2="{x0 + 34}" y2="{y - 4}" stroke="#334155" stroke-width="3"/>')
    out.append(f'<text x="{x0 + 42}" y="{y}" font-size="12.5" fill="#1e293b">{html.escape(tx["strong"])}</text>')
    for line_i, line in enumerate(_wrap(tx["weak"], 34 if lang != "ja" else 18)):
        y += 18 if line_i else 20
        if line_i == 0:
            out.append(f'<line x1="{x0}" y1="{y - 4}" x2="{x0 + 34}" y2="{y - 4}" stroke="#334155" stroke-width="3" stroke-dasharray="5 4"/>')
        out.append(f'<text x="{x0 + 42}" y="{y}" font-size="12.5" fill="#1e293b">{html.escape(line)}</text>')
    y += 22
    out.append(f'<circle cx="{x0 + 17}" cy="{y - 5}" r="7" fill="none" stroke="#334155" stroke-width="2"/>')
    out.append(f'<text x="{x0 + 42}" y="{y}" font-size="12.5" fill="#1e293b">{html.escape(tx["loop"])}</text>')
    for line_i, line in enumerate(_wrap(tx["tags"], 38 if lang != "ja" else 21)):
        y += 18 if line_i else 22
        if line_i == 0:
            out.append(f'<text x="{x0 + 17}" y="{y}" font-size="10" font-weight="700" fill="{EXACT_COLOR}" text-anchor="middle">ED</text>')
        out.append(f'<text x="{x0 + 42}" y="{y}" font-size="12.5" fill="#1e293b">{html.escape(line)}</text>')
    y += 30
    out.append(f'<text x="{x0}" y="{y}" font-size="13" font-weight="700" fill="#0f172a">{html.escape(tx["nodes"])}</text>')
    for st, fill, stroke, dash, key, cnt in (
        ("verified", "#334155", "#334155", "", "n_verified", s["n_verified"]),
        ("weak_only", "#ffffff", "#334155", ' stroke-dasharray="2 2"', "n_weak", s["n_weak_only"]),
        ("reference_only", "#ffffff", "#334155", "", "n_ref", s["n_reference_only"]),
        ("none", "#e2e8f0", "#cbd5e1", "", "n_none", s["n_none"]),
    ):
        y += 22
        out.append(f'<circle cx="{x0 + 17}" cy="{y - 5}" r="6.5" fill="{fill}" stroke="{stroke}" stroke-width="2"{dash}/>')
        out.append(f'<text x="{x0 + 42}" y="{y}" font-size="12.5" fill="#1e293b">{html.escape(tx[key])} ({cnt})</text>')
    prov = report.get("provenance") or {}
    if prov:
        y = h - 24
        stamp = f"{prov.get('git_describe') or prov.get('equipoise_version', '')} · {prov.get('timestamp_utc', '')}"
        out.append(f'<text x="{x0}" y="{y}" font-size="11" fill="#94a3b8">{html.escape(stamp)}</text>')
    out.append("</svg>")
    return "\n".join(x for x in out if x)


def _wrap(text: str, width: int) -> List[str]:
    if "\n" in text:
        return [ln for part in text.split("\n") for ln in _wrap(part, width)]
    if " " not in text:
        return [text[i: i + width] for i in range(0, len(text), width)] or [""]
    lines, cur = [], ""
    for word in text.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    if cur:
        lines.append(cur)
    return lines


# ----------------------------------------------------------------------------------------------------------------
# Markdown table for the README
# ----------------------------------------------------------------------------------------------------------------

_KIND_SHORT = {
    "en": {"analytic": "analytic", "independent_implementation": "independent", "literature": "literature",
           "self_consistency": "self-consistency", "same_code_regression": "regression"},
    "ja": {"analytic": "解析解", "independent_implementation": "独立実装", "literature": "文献値",
           "self_consistency": "自己整合", "same_code_regression": "回帰"},
}


def _short_suite_key(suite: str) -> str:
    try:
        from .cross_check import _SUITE_ALIASES
    except ImportError:  # pragma: no cover
        return suite
    keys = [k for k, v in _SUITE_ALIASES.items() if v == suite]
    return keys[0] if keys else suite


def _worst_ratio_check(checks: List[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    """The check with the largest measured/tolerance; a ratio that cannot be computed counts as the worst."""
    best: Optional[Mapping[str, Any]] = None
    best_r = -math.inf
    for c in checks:
        r = _ratio(c.get("measured"), c.get("tolerance"))
        r = math.inf if math.isnan(r) else r
        if best is None or r > best_r:
            best, best_r = c, r
    return best


def verification_summary_line(report: Mapping[str, Any], *, lang: str = "en") -> str:
    """One generated sentence above the README table: counts, run time, backend and the commit that ran."""
    s = build_verification_graph(report)["summary"]
    elapsed = sum(float(it.get("elapsed_s") or 0.0) for it in report.get("items", []))
    prov = report.get("provenance") or {}
    commit = str(prov.get("git_describe") or prov.get("git_commit") or prov.get("equipoise_version") or "")
    stamp = str(prov.get("timestamp_utc", ""))[:10]
    backend = str(prov.get("backend", "python"))
    n_passed = sum(1 for it in report.get("items", []) if it.get("passed"))
    if lang == "ja":
        return (
            f"*{s['n_suites']} スイート・{s['n_checks']} 件の検算（合格 {n_passed}/{s['n_suites']} スイート、弱い検算 {s['n_weak_checks']} 件）。"
            f"{s['n_modules']} モジュールのうち強い検算の対象 {s['n_verified']}、弱い検算のみ {s['n_weak_only']}、"
            f"参照としてのみ使用 {s['n_reference_only']}、どのスイートにも含まれないもの {s['n_none']}。"
            f"実行時間の合計 {elapsed:.0f} 秒（{backend} バックエンド、`{commit}`、{stamp}）。*"
        )
    return (
        f"*{s['n_suites']} suites, {s['n_checks']} checks ({n_passed}/{s['n_suites']} suites passed, {s['n_weak_checks']} weak checks). "
        f"Of {s['n_modules']} modules, {s['n_verified']} are under a strong check, {s['n_weak_only']} under weak checks only, "
        f"{s['n_reference_only']} serve only as a reference, and {s['n_none']} are in no suite. "
        f"Total run time {elapsed:.0f} s ({backend} backend, `{commit}`, {stamp}).*"
    )


def verification_matrix_markdown(report: Mapping[str, Any], *, lang: str = "en") -> str:
    """Summary line and compact table: one row per suite with modules compared, kinds of reference, worst ratio and strength."""
    ks = _KIND_SHORT["ja" if lang == "ja" else "en"]
    if lang == "ja":
        head = "| スイート（`--suite`） | 比較するモジュール | 参照の種類（件数） | 最悪の 実測／許容 | 判定 |\n| :--- | :--- | :--- | :---: | :---: |"
    else:
        head = "| Suite (`--suite`) | Modules compared | References (number of checks) | Worst measured / tolerance | Verdict |\n| :--- | :--- | :--- | :---: | :---: |"
    rows = [verification_summary_line(report, lang=lang), "", head]
    for it in report.get("items", []):
        checks = list(it.get("checks") or [])
        pairs: List[str] = []
        for c in checks:
            subj = ", ".join(f"`{m}`" for m in c.get("subject") or [])
            kind = c.get("reference_kind")
            if kind in ("analytic", "literature"):
                tgt = ks[kind]
            elif kind == "independent_implementation":
                tgt = ", ".join(
                    ("in-suite ED" if lang != "ja" else "スイート内 ED") if a == "inline_dense_ed"
                    else ("in-suite sum" if lang != "ja" else "スイート内の和") if a == "inline_lattice_sum"
                    else f"`{a}`"
                    for a in c.get("against") or []
                )
            else:
                tgt = ks.get(str(kind), str(kind))
            ex = str(c.get("exact_reference") or "")
            if ex in EXACT_STYLE and not (ex == "ED" and list(c.get("against") or []) == ["inline_dense_ed"]):
                tgt += f"（{EXACT_STYLE[ex][2]}）" if lang == "ja" else f" ({EXACT_STYLE[ex][1]})"
            pair = f"{subj} ↔ {tgt}" if subj else tgt
            if pair not in pairs:
                pairs.append(pair)
        counts: Dict[str, Tuple[int, int, int]] = {}
        for c in checks:
            k = str(c.get("reference_kind"))
            n, nw, ne = counts.get(k, (0, 0, 0))
            counts[k] = (n + 1, nw + (1 if c.get("weak") else 0), ne + (1 if c.get("exact_reference") else 0))

        def _paren(nw: int, ne: int) -> str:
            if lang == "ja":
                parts = ([f"厳密 {ne}"] if ne else []) + ([f"弱 {nw}"] if nw else [])
                return f"（{'、'.join(parts)}）" if parts else ""
            parts = ([f"{ne} exact"] if ne else []) + ([f"{nw} weak"] if nw else [])
            return f" ({', '.join(parts)})" if parts else ""

        kinds = " · ".join(
            f"{ks.get(k, k)} {n}{_paren(nw, ne)}"
            for k, (n, nw, ne) in sorted(counts.items(), key=lambda kv: list(KIND_STYLE).index(kv[0]) if kv[0] in KIND_STYLE else 9)
        )
        worst_c = _worst_ratio_check(checks)
        if worst_c is None:
            worst_txt = "—"
        else:
            r = _ratio(worst_c.get("measured"), worst_c.get("tolerance"))
            worst_txt = f"{_fmt(r)} (`{worst_c.get('name')}`)"
        strength = str(it.get("strength", "undeclared"))
        verdict = ("✅ " if it.get("passed") else "❌ ") + strength
        rows.append(f"| `{_short_suite_key(str(it.get('suite')))}` | {'; '.join(pairs) or '—'} | {kinds or '—'} | {worst_txt} | {verdict} |")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------------------------
# HTML page
# ----------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------
# Citations: the publications behind a check, linked through docs/references.md
# ----------------------------------------------------------------------------------------------------------------

#: The bibliography of the repository (absent from an installed package: the cards then show no links).
REFERENCES_MD = pathlib.Path(__file__).resolve().parents[2] / "docs" / "references.md"

# "PRB 56, 11678 (1997)", "Ann. Phys. 321, 2 (2006)", "PRB 55, R11949 (1997)": volume, first page, year.
_CITE_IN_TEXT = re.compile(r"(\d+),\s*R?(\d+)(?:[-–]\w+)?(?:\s*\(R\))?\s*\((\d{4})\)")
# "*Phys. Rev. B* **56**, 11678 (1997)", "**321**, 2–111 (2006)", "**97**, 241110(R) (2018)".
_CITE_IN_BIB = re.compile(r"\*\*(\d+)\*\*,\s*R?(\d+)[^()]*?(?:\(R\))?\s*\((\d{4})\)")
_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_BIB_LINK = re.compile(r"\[(doi|arXiv):[^\]]+\]\((https?://[^)\s]+)\)")


def _plain_bib_entry(line: str) -> str:
    """Authors, title and journal of a bibliography line, without its links and markup."""
    text = line.strip()[2:]
    cut = re.search(r"\s\[(?:doi|arXiv|eprint)[^\]]*\]\(", text)
    if cut:
        text = text[: cut.start()]
    text = re.sub(r"\$\\mathrm\{([^}]*)\}\$", r"\1", text)
    text = re.sub(r"_\{?(\d+)\}?", lambda m: m.group(1).translate(_SUBSCRIPT), text)
    text = text.replace("**", "").replace("*", "").replace("$", "")
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return text.strip().rstrip(".,").strip()


def citation_index(text: Optional[str] = None) -> Dict[Tuple[int, int, int], Dict[str, str]]:
    """
    `(volume, first page, year) -> {"entry", "doi", "arxiv"}` for every journal entry of the bibliography
    (`text`, default the repository's `docs/references.md`; empty when it is not there).
    """
    if text is None:
        text = REFERENCES_MD.read_text(encoding="utf-8") if REFERENCES_MD.exists() else ""
    index: Dict[Tuple[int, int, int], Dict[str, str]] = {}
    for line in text.splitlines():
        if not line.startswith("- "):
            continue
        m = _CITE_IN_BIB.search(line)
        if not m:
            continue
        links = {kind.lower(): url for kind, url in _BIB_LINK.findall(line)}
        key = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        index.setdefault(key, {"entry": _plain_bib_entry(line), "doi": links.get("doi", ""), "arxiv": links.get("arxiv", "")})
    return index


def find_citations(text: str, index: Mapping[Tuple[int, int, int], Mapping[str, str]]) -> List[Dict[str, str]]:
    """Bibliography entries cited in `text` as `volume, page (year)`, in order of appearance, without repeats."""
    found: List[Dict[str, str]] = []
    seen: set = set()
    for vol, page, year in _CITE_IN_TEXT.findall(text or ""):
        key = (int(vol), int(page), int(year))
        if key in index and key not in seen:
            seen.add(key)
            found.append(dict(index[key]))
    return found


def _cite_links_html(cites: Sequence[Mapping[str, str]]) -> str:
    parts = []
    for ct in cites:
        links = " ".join(
            f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{label}</a>'
            for label, url in (("DOI", ct.get("doi", "")), ("arXiv", ct.get("arxiv", ""))) if url
        )
        parts.append(f"<br><small>{html.escape(ct.get('entry', ''))} {links}</small>")
    return "".join(parts)


def _details_text(details: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not isinstance(details, Mapping):
        return out
    for k, v in details.items():
        if isinstance(v, (list, tuple)):
            vals = [_fmt(x) for x in list(v)[:12]]
            out[str(k)] = ", ".join(vals) + (f", … ({len(v)} values)" if len(v) > 12 else "")
        else:
            out[str(k)] = _fmt(v)
    return out


def _map_page_data(report: Mapping[str, Any], g: Mapping[str, Any], cindex: Mapping[Tuple[int, int, int], Mapping[str, str]]) -> Dict[str, Any]:
    """What the hover cards of the explorer page show, indexed like the graph (check ids are `rec["cid"]`)."""
    tx = _TEXT["en"]
    checks: List[Dict[str, Any]] = []
    subj_of: Dict[str, List[int]] = {}
    ref_of: Dict[str, List[int]] = {}
    anchors: Dict[str, List[int]] = {"@analytic": [], "@literature": [], "@inline": []}
    for it in report.get("items", []):
        suite = str(it.get("suite"))
        for c in it.get("checks") or []:
            cid = len(checks)
            kind = str(c.get("reference_kind"))
            ex = str(c.get("exact_reference") or "")
            ex = ex if ex in EXACT_STYLE else ""
            color = EXACT_COLOR if (ex and kind == "independent_implementation") else KIND_STYLE.get(kind, ("#000000",))[0]
            subject = [str(x) for x in (c.get("subject") or [])]
            against = [str(x) for x in (c.get("against") or [])]
            checks.append({
                "suite": _short_suite_key(suite),
                "suite_title": str(it.get("title") or ""),
                "name": str(c.get("name")),
                "kind": KIND_STYLE.get(kind, ("", kind))[1],
                "exact": EXACT_STYLE[ex][1] if ex else "",
                "color": color if c.get("passed") else "#dc2626",
                "passed": bool(c.get("passed")),
                "weak": bool(c.get("weak")),
                "weak_reasons": [str(w) for w in (c.get("weak_reasons") or [])],
                "subject": subject,
                "against": [INLINE_REFERENCES.get(a, a) for a in against],
                "reference": str(c.get("reference") or ""),
                "note": str(c.get("note") or ""),
                "measured": _fmt(c.get("measured")),
                "tolerance": _fmt(c.get("tolerance")),
                "ratio": _fmt(_ratio(c.get("measured"), c.get("tolerance"))),
                "signal_scale": "" if c.get("signal_scale") is None else _fmt(c.get("signal_scale")),
                "tolerance_to_signal": "" if c.get("tolerance_to_signal") is None else _fmt(c.get("tolerance_to_signal")),
                "error_bar": "" if c.get("error_bar") is None else _fmt(c.get("error_bar")),
                "details": _details_text(c.get("details")),
                "cites": find_citations(f"{c.get('reference') or ''} {c.get('note') or ''}", cindex),
            })
            for m in subject:
                subj_of.setdefault(m, []).append(cid)
            for a in against:
                if a in INLINE_REFERENCES:
                    if cid not in anchors["@inline"]:
                        anchors["@inline"].append(cid)
                elif a not in subject:
                    ref_of.setdefault(a, []).append(cid)
            if kind in ("analytic", "literature"):
                anchors["@" + kind].append(cid)
    status_text = {"verified": tx["n_verified"], "weak_only": tx["n_weak"], "reference_only": tx["n_ref"], "none": tx["n_none"]}
    nodes = {
        n["id"]: {
            "family": _FAMILY_OF[n["id"]].label_en,
            "color": _FAMILY_OF[n["id"]].color,
            "status": status_text[n["status"]],
            "exact": [EXACT_STYLE[k][1] for k in n.get("exact_reference_for", [])],
            "subject_of": subj_of.get(n["id"], []),
            "reference_for": ref_of.get(n["id"], []),
        }
        for n in g["nodes"]
    }
    edges = [
        {
            "source": e["source"],
            "target": ANCHORS[e["target"][1:]][0] if str(e["target"]).startswith("@") else e["target"],
            "kind": KIND_STYLE.get(e["kind"], ("", e["kind"]))[1],
            "cids": [c["cid"] for c in e["checks"]],
        }
        for e in g["edges"]
    ]
    anchor_data = {
        key: {"label": ANCHORS[key[1:]][0], "cids": cids} for key, cids in anchors.items()
    }
    return {"checks": checks, "nodes": nodes, "edges": edges, "anchors": anchor_data}


def render_verification_map_html(
    report: Mapping[str, Any], *, citations: Optional[Mapping[Tuple[int, int, int], Mapping[str, str]]] = None
) -> str:
    """
    Explorer page: the map, where hovering a module, a line or a centre anchor opens a card with the checks
    behind it (click pins the card so that its links can be followed), and the list of checks by suite.
    `citations` is a `citation_index`, by default the repository's `docs/references.md`.
    """
    from .explorer_nav import explorer_nav_html

    cindex = citation_index() if citations is None else citations
    svg = render_verification_map_svg(report, lang="en", interactive_ids=True)
    g = build_verification_graph(report)
    s = g["summary"]
    data = json.dumps(_map_page_data(report, g, cindex), ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</", "<\\/")
    rows: List[str] = []
    for it in report.get("items", []):
        suite = str(it.get("suite"))
        badge = {"declared": "ok", "mixed": "mixed", "WEAK": "weak"}.get(str(it.get("strength")), "none")
        checks_html = []
        for c in it.get("checks") or []:
            r = _ratio(c.get("measured"), c.get("tolerance"))
            mods = ", ".join(c.get("subject") or [])
            agn = ", ".join(c.get("against") or [])
            ref = html.escape(c.get("reference") or "")
            ref += _cite_links_html(find_citations(f"{c.get('reference') or ''} {c.get('note') or ''}", cindex))
            weak = "; ".join(c.get("weak_reasons") or [])
            kind = str(c.get("reference_kind"))
            ex = str(c.get("exact_reference") or "")
            ex = ex if ex in EXACT_STYLE else ""
            checks_html.append(
                f'<tr class="{"weak" if c.get("weak") else ""}"><td><code>{html.escape(str(c.get("name")))}</code></td>'
                f'<td><span class="kind" style="--k:{EXACT_COLOR if ex else KIND_STYLE.get(kind, ("#000",))[0]}">'
                f'{html.escape(KIND_STYLE.get(kind, ("", kind))[1])}{(" · " + html.escape(EXACT_STYLE[ex][1])) if ex else ""}</span></td>'
                f"<td><code>{html.escape(mods)}</code>{' ↔ <code>' + html.escape(agn) + '</code>' if agn else ''}"
                f"{'<br><small>' + ref + '</small>' if ref else ''}</td>"
                f'<td class="num">{html.escape(_fmt(c.get("measured")))} / {html.escape(_fmt(c.get("tolerance")))}<br><small>{html.escape(_fmt(r))}</small></td>'
                f"<td>{'<small>' + html.escape(weak) + '</small>' if weak else ''}</td></tr>"
            )
        rows.append(
            f'<details class="suite" data-suite="{html.escape(suite)}"><summary><code>{html.escape(_short_suite_key(suite))}</code> '
            f'<span class="badge {badge}">{html.escape(str(it.get("strength")))}</span> '
            f'<span class="title">{html.escape(str(it.get("title", "")))}</span></summary>'
            '<table><thead><tr><th>Check</th><th>Reference</th><th>Modules (under test ↔ reference)</th>'
            '<th>Measured / tolerance<br><small>ratio</small></th><th>Why weak</th></tr></thead><tbody>'
            + "".join(checks_html) + "</tbody></table></details>"
        )
    prov = report.get("provenance") or {}
    prov_txt = ""
    if prov:
        prov_txt = (
            f"Generated from <code>{html.escape(str(prov.get('git_describe') or prov.get('git_commit') or prov.get('equipoise_version')))}</code> "
            f"at {html.escape(str(prov.get('timestamp_utc', '')))} (Python {html.escape(str(prov.get('python_version', '')))}"
            f", backend {html.escape(str(prov.get('backend', 'python')))})."
        )
    nav = explorer_nav_html("verification_map.html", "")
    return _HTML_TEMPLATE.format(
        nav=nav,
        svg=svg,
        suites="\n".join(rows),
        n_checks=s["n_checks"],
        n_suites=s["n_suites"],
        n_verified=s["n_verified"],
        n_modules=s["n_modules"],
        n_none=s["n_none"],
        n_weak=s["n_weak_checks"],
        prov=prov_txt,
        data=data,
        card_css=_CARD_CSS,
        card_js=_CARD_JS,
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<!-- Copyright (c) 2026 Kentaro KITAGAWA | SPDX-License-Identifier: MIT -->
<!-- Generated by tools/update_verification_map.py from docs/verification_map.json; do not edit by hand. -->
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Equipoise — Verification Map</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    html {{
      --bg: #0b1120; --fg: #e2e8f0; --muted: #94a3b8; --card: #111827; --card-2: #172033;
      --border: rgba(148, 163, 184, 0.22); --primary: #2563eb; --primary-fg: #ffffff; --accent: #38bdf8;
      background: var(--bg); color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      font-size: 14px; line-height: 1.48; -webkit-font-smoothing: antialiased;
    }}
    html.light {{
      --bg: #f8fafc; --fg: #0f172a; --muted: #475569; --card: #ffffff; --card-2: #f1f5f9;
      --border: rgba(15, 23, 42, 0.15); --primary: #2563eb; --primary-fg: #ffffff; --accent: #0284c7;
    }}
    body {{ margin: 0; padding: 0; background: var(--bg); color: var(--fg); }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.91em; }}
    .eq-shell {{ max-width: 1360px; margin: 0 auto; padding: 18px 20px 40px; }}
    .eq-topbar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      padding-bottom: 12px; margin-bottom: 16px; border-bottom: 1px solid var(--border); }}
    .eq-nav {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 12px; }}
    .eq-nav a {{ text-decoration: none; color: var(--muted); padding: 4px 9px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--card); font-weight: 500; }}
    .eq-nav a:hover {{ color: var(--fg); }}
    .eq-nav a.active {{ background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }}
    .eq-actions {{ display: flex; align-items: center; gap: 6px; }}
    .eq-actions a, .eq-theme-btn {{ text-decoration: none; font-size: 12px; font-weight: 500; padding: 4px 10px;
      border-radius: 6px; background: var(--card); border: 1px solid var(--border); color: var(--fg); cursor: pointer; }}
    .eq-header h1 {{ margin: 0 0 4px; font-size: 20px; font-weight: 700; }}
    .eq-header p {{ margin: 0 0 10px; font-size: 12.8px; color: var(--muted); max-width: 1100px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 14px; }}
    .chip {{ border: 1px solid var(--border); border-radius: 999px; padding: 3px 11px; font-size: 12px; background: var(--card); }}
    .map {{ background: #ffffff; border-radius: 12px; border: 1px solid var(--border); padding: 8px; overflow-x: auto; }}
    .map svg {{ width: 100%; height: auto; max-width: 1290px; display: block; margin: 0 auto; }}
    .suite {{ border: 1px solid var(--border); border-radius: 10px; background: var(--card); margin: 8px 0; }}
    .suite > summary {{ cursor: pointer; padding: 8px 12px; font-size: 13px; }}
    .suite .title {{ color: var(--muted); }}
    .suite table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; }}
    .suite th, .suite td {{ border-top: 1px solid var(--border); padding: 5px 10px; text-align: left; vertical-align: top; }}
    .suite td.num {{ font-family: ui-monospace, Menlo, monospace; white-space: nowrap; }}
    .suite tr.weak td {{ background: rgba(148, 163, 184, 0.08); }}
    .suite small {{ color: var(--muted); }}
    .kind {{ border-left: 4px solid var(--k); padding-left: 6px; white-space: nowrap; }}
    .badge {{ font-size: 11px; padding: 1px 8px; border-radius: 999px; border: 1px solid var(--border); }}
    .badge.ok {{ color: #10b981; }} .badge.mixed {{ color: #f59e0b; }} .badge.weak {{ color: #f43f5e; }} .badge.none {{ color: var(--muted); }}
    .foot {{ font-size: 12px; color: var(--muted); margin-top: 14px; }}
    .suite a {{ color: var(--accent); }}
{card_css}
  </style>
  <script>
    (function() {{
      try {{ if (localStorage.getItem("equipoise-theme") === "light") document.documentElement.classList.add("light"); }} catch (e) {{}}
    }})();
    function toggleEquipoiseTheme() {{
      var isLight = document.documentElement.classList.toggle("light");
      try {{ localStorage.setItem("equipoise-theme", isLight ? "light" : "dark"); }} catch (e) {{}}
      var btn = document.getElementById("eq-theme-toggle");
      if (btn) btn.textContent = isLight ? "☾ Dark" : "☀ Light";
    }}
    window.addEventListener("DOMContentLoaded", function() {{
      var btn = document.getElementById("eq-theme-toggle");
      if (btn) btn.textContent = document.documentElement.classList.contains("light") ? "☾ Dark" : "☀ Light";
    }});
  </script>
  <script id="vm-data" type="application/json">{data}</script>
  <script>
{card_js}
  </script>
</head>
<body>
  <div class="eq-shell">
    <div class="eq-topbar">
{nav}
      <div class="eq-actions">
        <a href="https://github.com/northriv/equipoise" target="_blank" rel="noopener">GitHub Repository ↗</a>
        <button id="eq-theme-toggle" class="eq-theme-btn" onclick="toggleEquipoiseTheme()">☀ Light</button>
      </div>
    </div>
    <div class="eq-header">
      <h1>Verification Map: Which Module Is Checked Against What</h1>
      <p>Every module of the package sits on the circle, grouped by family. Each line is one check declared by the
      built-in cross-check suites (<code>equipoise verify</code>): it joins the module under test to the module that
      computes the reference, or to an analytic result, a literature value or an exact calculation written in the
      suite (centre). The colour gives the kind of reference; dashed lines are weak checks — a tolerance above 10% of
      the signal, a self-consistency relation, or a stated limitation. Grey modules have no cross-check suite and are
      covered by unit tests only. Hover a module, a line or a centre anchor for a card with the checks behind it:
      what is compared, the numbers, the reference and the publication it comes from (linked to DOI and arXiv
      through <a href="https://github.com/northriv/equipoise/blob/main/docs/references.md">docs/references.md</a>).
      Click to pin the card and follow its links; Esc or a click elsewhere closes it. Hover a suite below to
      highlight its checks. The rules behind the classification are in <a href="https://github.com/northriv/equipoise/blob/main/docs/verification_policy.md">docs/verification_policy.md</a>.</p>
    </div>
    <div class="chips">
      <span class="chip">{n_suites} suites · {n_checks} checks</span>
      <span class="chip">{n_weak} weak checks</span>
      <span class="chip">{n_verified} / {n_modules} modules checked by a strong check</span>
      <span class="chip">{n_none} modules without a cross-check suite</span>
    </div>
    <div class="map">
{svg}
    </div>
    <div id="vm-card" class="vm-card" hidden></div>
    <h2 style="font-size:16px;margin:20px 0 6px">Checks by suite</h2>
{suites}
    <p class="foot">{prov} Regenerate with <code>python tools/update_verification_map.py --run</code>.</p>
  </div>
</body>
</html>
"""


_CARD_CSS = """
    .map svg .vm-edge { pointer-events: none; }
    .map svg .vm-hit { pointer-events: stroke; cursor: pointer; }
    .map svg .vm-node, .map svg .vm-anchor { cursor: pointer; }
    .vm-card { position: fixed; z-index: 20; max-width: 480px; max-height: 70vh; overflow-y: auto;
      background: var(--card); color: var(--fg); border: 1px solid var(--border); border-radius: 10px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.35); padding: 10px 12px; font-size: 12.3px; line-height: 1.42;
      pointer-events: none; }
    .vm-card.pinned { pointer-events: auto; border-color: var(--accent); }
    .vm-card h3 { margin: 0 0 2px; font-size: 13.5px; }
    .vm-card .sub { color: var(--muted); margin-bottom: 6px; }
    .vm-card .hint { color: var(--muted); font-size: 11px; margin-top: 6px; }
    .vm-card .chk { border-left: 4px solid var(--k); padding: 4px 0 4px 8px; margin: 6px 0; }
    .vm-card .chk .nm { font-weight: 600; }
    .vm-card .chk .fail { color: #dc2626; font-weight: 700; }
    .vm-card .row { color: var(--fg); }
    .vm-card .mut { color: var(--muted); }
    .vm-card .weak { color: #f59e0b; }
    .vm-card .cite { margin-top: 2px; }
    .vm-card a { color: var(--accent); }
    .vm-card code { font-size: 0.95em; }
    .vm-card .sec { margin: 9px 0 2px; font-weight: 700; font-size: 12px; color: var(--muted); }
    .vm-card .close { float: right; cursor: pointer; color: var(--muted); border: none; background: none;
      font-size: 15px; line-height: 1; padding: 0 0 0 8px; }"""

_CARD_JS = """
    window.addEventListener("DOMContentLoaded", function() {
      var D = JSON.parse(document.getElementById("vm-data").textContent);
      var svg = document.querySelector(".map svg");
      var card = document.getElementById("vm-card");
      var edges = Array.prototype.slice.call(svg.querySelectorAll(".vm-edge"));
      var nodes = Array.prototype.slice.call(svg.querySelectorAll(".vm-node"));
      var pinned = false;
      function esc(s) {
        return String(s == null ? "" : s).replace(/[&<>"']/g, function(ch) {
          return {"&": "&amp;", "<": "&lt;", ">": "&gt;", "\\"": "&quot;", "'": "&#39;"}[ch];
        });
      }
      function code(list) { return list.map(function(m) { return "<code>" + esc(m) + "</code>"; }).join(", "); }
      function cites(c) {
        return c.cites.map(function(ct) {
          var links = [];
          if (ct.doi) links.push('<a href="' + esc(ct.doi) + '" target="_blank" rel="noopener">DOI</a>');
          if (ct.arxiv) links.push('<a href="' + esc(ct.arxiv) + '" target="_blank" rel="noopener">arXiv</a>');
          return '<div class="cite">&#128214; ' + esc(ct.entry) + " " + links.join(" ") + "</div>";
        }).join("");
      }
      function status(c) { return c.passed ? "&#10003;" : '<span class="fail">FAILED</span>'; }
      function kindText(c) { return esc(c.kind) + (c.exact ? " · " + esc(c.exact) : ""); }
      function full(c) {
        var h = '<div class="chk" style="--k:' + esc(c.color) + '">';
        h += '<div>' + status(c) + ' <span class="nm"><code>' + esc(c.name) + "</code></span>";
        h += ' <span class="mut">[' + esc(c.suite) + "]</span></div>";
        h += '<div class="mut">' + esc(c.suite_title) + "</div>";
        h += '<div class="row">' + kindText(c) + ": " + code(c.subject) + (c.against.length && !same(c.against, c.subject) ? " ↔ " + code(c.against) : "") + "</div>";
        if (c.reference) h += '<div class="row">Reference: ' + esc(c.reference) + "</div>";
        h += cites(c);
        var num = "measured " + esc(c.measured) + " / tolerance " + esc(c.tolerance) + " = " + esc(c.ratio);
        if (c.error_bar) num += " (in units of the error bar " + esc(c.error_bar) + ")";
        if (c.signal_scale) num += "; signal " + esc(c.signal_scale);
        if (c.tolerance_to_signal) num += ", tolerance / signal " + esc(c.tolerance_to_signal);
        h += '<div class="mut">' + num + "</div>";
        if (c.note) h += '<div class="row">Note: ' + esc(c.note) + "</div>";
        Object.keys(c.details).forEach(function(k) {
          h += '<div class="mut">' + esc(k) + ": " + esc(c.details[k]) + "</div>";
        });
        if (c.weak) h += '<div class="weak">Weak: ' + esc(c.weak_reasons.join("; ")) + "</div>";
        return h + "</div>";
      }
      function same(a, b) { return a.length === b.length && a.every(function(x, i) { return x === b[i]; }); }
      function brief(c, mode) {
        // mode: "own" (a check of the module on the card), "ref" (the module is its reference), "any".
        var h = '<div class="chk" style="--k:' + esc(c.color) + '">' + status(c) + ' <code>' + esc(c.name) + "</code>";
        h += ' <span class="mut">[' + esc(c.suite) + "] " + kindText(c) + ", ratio " + esc(c.ratio) + "</span>";
        if (mode === "own") {
          if (c.against.length && !same(c.against, c.subject)) h += '<div class="row">against ' + code(c.against) + "</div>";
        } else if (mode === "ref") {
          h += '<div class="row">checks ' + code(c.subject) + "</div>";
        } else if (mode === "any") {
          h += '<div class="row">' + code(c.subject) + (c.against.length && !same(c.against, c.subject) ? " ↔ " + code(c.against) : "") + "</div>";
        }
        if (c.reference) h += '<div class="mut">' + esc(c.reference) + "</div>";
        h += cites(c);
        if (c.weak) h += '<div class="weak">Weak: ' + esc(c.weak_reasons.join("; ")) + "</div>";
        return h + "</div>";
      }
      function hint() { return pinned ? "" : '<div class="hint">Click to pin this card and follow its links.</div>'; }
      function ends(e) {
        return "<code>" + esc(e.source) + "</code> → " + (D.nodes[e.target] ? "<code>" + esc(e.target) + "</code>" : esc(e.target));
      }
      function count(n) { return n + (n === 1 ? " check" : " checks"); }
      function edgesCard(list) {
        if (list.length === 1) {
          var e = D.edges[list[0]];
          return "<h3>" + ends(e) + '</h3><div class="sub">' + esc(e.kind) + " · " + count(e.cids.length) + "</div>"
            + e.cids.map(function(k) { return full(D.checks[k]); }).join("") + hint();
        }
        // Lines that cross under the cursor are all listed, so a line hidden under others can still be read.
        var h = "<h3>" + list.length + ' lines here</h3><div class="sub">Every line within a few pixels of the cursor</div>';
        list.forEach(function(i) {
          var e = D.edges[i];
          h += '<div class="sec">' + ends(e) + " · " + esc(e.kind) + " · " + count(e.cids.length) + "</div>";
          h += e.cids.map(function(k) { return list.length <= 2 ? full(D.checks[k]) : brief(D.checks[k], ""); }).join("");
        });
        return h + hint();
      }
      function nodeCard(id) {
        var n = D.nodes[id];
        var h = '<h3><code>' + esc(id) + '</code></h3><div class="sub"><span style="color:' + esc(n.color) + '">' + esc(n.family) + "</span> · " + esc(n.status);
        if (n.exact.length) h += " · exact reference: " + esc(n.exact.join(", "));
        h += "</div>";
        if (n.subject_of.length) {
          h += '<div class="sec">Checks of this module (' + n.subject_of.length + ")</div>";
          h += n.subject_of.map(function(k) { return brief(D.checks[k], "own"); }).join("");
        }
        if (n.reference_for.length) {
          h += '<div class="sec">Used as the reference in (' + n.reference_for.length + ")</div>";
          h += n.reference_for.map(function(k) { return brief(D.checks[k], "ref"); }).join("");
        }
        if (!n.subject_of.length && !n.reference_for.length) h += '<div class="mut">No cross-check suite touches this module; it is covered by unit tests only.</div>';
        return h + hint();
      }
      function anchorCard(key) {
        var a = D.anchors[key];
        var h = "<h3>" + esc(a.label) + '</h3><div class="sub">' + a.cids.length + " checks</div>";
        return h + a.cids.map(function(k) { return brief(D.checks[k], "any"); }).join("") + hint();
      }
      function clear() {
        svg.classList.remove("vm-dim");
        edges.concat(nodes).forEach(function(el) { el.classList.remove("hl"); });
      }
      function highlight(test) {
        clear(); svg.classList.add("vm-dim");
        var touched = {};
        edges.forEach(function(el) {
          if (test(el)) {
            el.classList.add("hl");
            (el.getAttribute("data-nodes") || "").split(" ").forEach(function(n) { touched[n] = true; });
          }
        });
        nodes.forEach(function(el) { if (touched[el.getAttribute("data-node")]) el.classList.add("hl"); });
      }
      function place(ev) {
        var pad = 16, w = card.offsetWidth, h = card.offsetHeight;
        var x = ev.clientX + pad, y = ev.clientY + pad;
        if (x + w > window.innerWidth - 8) x = Math.max(8, ev.clientX - pad - w);
        if (y + h > window.innerHeight - 8) y = Math.max(8, window.innerHeight - 8 - h);
        card.style.left = x + "px"; card.style.top = y + "px";
      }
      function show(html, ev) { card.innerHTML = html; card.hidden = false; card.scrollTop = 0; place(ev); }
      function unpin() { pinned = false; shown = ""; card.classList.remove("pinned"); card.hidden = true; clear(); }
      function pin() {
        pinned = true; card.classList.add("pinned");
        var h = card.querySelector(".hint"); if (h) h.remove();
        card.insertAdjacentHTML("afterbegin", '<button class="close" title="Close (Esc)">&#215;</button>');
        card.querySelector(".close").addEventListener("click", function(ev) { ev.stopPropagation(); unpin(); });
      }
      function bind(el, open) {
        el.addEventListener("mouseenter", function(ev) { if (!pinned) open(ev); });
        el.addEventListener("mousemove", function(ev) { if (!pinned) place(ev); });
        el.addEventListener("mouseleave", function() { if (!pinned) { card.hidden = true; clear(); } });
        el.addEventListener("click", function(ev) { ev.stopPropagation(); pinned = false; open(ev); pin(); });
      }
      var hits = svg.querySelector("#vm-hits"), shown = "";
      function edgesAt(ev) {
        var seen = {}, list = [];
        document.elementsFromPoint(ev.clientX, ev.clientY).forEach(function(el) {
          if (el.classList && el.classList.contains("vm-hit")) {
            var i = +el.getAttribute("data-edge");
            if (!seen[i]) { seen[i] = true; list.push(i); }
          }
        });
        return list;
      }
      function openEdges(ev) {
        var list = edgesAt(ev);
        if (!list.length) return;
        if (list.join(",") !== shown) {
          shown = list.join(",");
          highlight(function(el) { return list.indexOf(+el.getAttribute("data-edge")) >= 0; });
          show(edgesCard(list), ev);
        } else {
          place(ev);
        }
      }
      if (hits) {
        hits.addEventListener("mousemove", function(ev) { if (!pinned) openEdges(ev); });
        hits.addEventListener("mouseleave", function() { if (!pinned) { shown = ""; card.hidden = true; clear(); } });
        hits.addEventListener("click", function(ev) { ev.stopPropagation(); pinned = false; shown = ""; openEdges(ev); pin(); });
      }
      nodes.forEach(function(nd) {
        var id = nd.getAttribute("data-node");
        bind(nd, function(ev) {
          highlight(function(el) { return (el.getAttribute("data-nodes") || "").split(" ").indexOf(id) >= 0; });
          nd.classList.add("hl");
          show(nodeCard(id), ev);
        });
      });
      svg.querySelectorAll(".vm-anchor").forEach(function(an) {
        var key = an.getAttribute("data-anchor");
        bind(an, function(ev) {
          highlight(function(el) { return (el.getAttribute("data-nodes") || "").split(" ").indexOf(key) >= 0; });
          show(anchorCard(key), ev);
        });
      });
      card.addEventListener("click", function(ev) { ev.stopPropagation(); });
      document.addEventListener("click", function() { if (pinned) unpin(); });
      document.addEventListener("keydown", function(ev) { if (ev.key === "Escape" && pinned) unpin(); });
      document.querySelectorAll(".suite").forEach(function(d) {
        var id = d.getAttribute("data-suite");
        d.addEventListener("mouseenter", function() {
          if (!pinned) highlight(function(el) { return (el.getAttribute("data-suites") || "").split(" ").indexOf(id) >= 0; });
        });
        d.addEventListener("mouseleave", function() { if (!pinned) clear(); });
      });
    });"""
