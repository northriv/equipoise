# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Rewrites the shared navigation bar (`<nav class="eq-nav">`) of every page in `docs/`, and of the page
templates in `examples/build_*_html.py`, from the single list below, and regenerates the redirect stubs
for pages that were split. Run after adding, renaming
or splitting an explorer page:

    python tools/update_explorer_nav.py
"""

from __future__ import annotations

import html
import pathlib
import re

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"

# (file, label) in display order: one entry per physics topic, grouped as on the portal page.
NAV = [
    ("index.html", "⌂ Portal"),
    ("kitaev_explorer.html", "Kitaev: vortices & edge modes"),
    ("kitaev_thermo_sqw.html", "Kitaev: thermodynamics & S(q, ω)"),
    ("honeycomb_2d_qmc_explorer.html", "Kitaev 2D: finite-T crossover"),
    ("hyperhoneycomb_3d_explorer.html", "Kitaev 3D: phase transition"),
    ("kitaev_jkh_3d_explorer.html", "Kitaev–Heisenberg phase diagram"),
    ("thermal_hall_explorer.html", "Thermal Hall effect"),
    ("ybcl3_saturation_qcp_explorer.html", "YbCl₃ quantum critical point"),
    ("frustrated_plateaus_nmr_explorer.html", "Magnetization plateaus"),
    ("spin_wave_explorer.html", "Spin waves"),
    ("spin_ice_explorer.html", "Spin ice"),
    ("quadrupolar_nqr_cef_explorer.html", "NQR, crystal fields & hyperfine"),
    ("random_singlet_nmr_explorer.html", "Disorder & random singlets"),
    ("haldane_tll_kondo_s2_explorer.html", "1D chains & impurity"),
    ("kondo_doniach_pam_explorer.html", "Kondo lattice"),
    ("multilayer_hubbard_sc_explorer.html", "Multilayer Hubbard"),
    ("fluctuation_sc_dmft_explorer.html", "Spin-fluctuation pairing & DMFT"),
    ("spectroscopy_arpes_rixs_explorer.html", "ARPES, RIXS & Raman"),
    ("finite_t_symmetry_crossover_explorer.html", "Methods: finite-T solvers & symmetry"),
]

# Scripts that build a page from a template containing its own copy of the navigation bar. Their
# template is rewritten too, so that rebuilding the page does not bring back an outdated bar.
TEMPLATE_SCRIPTS = sorted((DOCS.parent / "examples").glob("build_*_html.py"))

# Old page -> (title, [(new file, what moved there)])
SPLIT = {
    "thermal_hall_bec_qcp_explorer.html": (
        "This page was split in two",
        [
            ("thermal_hall_explorer.html", "Thermal Hall effect of Majoranas, magnons and triplons"),
            ("ybcl3_saturation_qcp_explorer.html", "YbCl₃: quantum critical point at the saturation field"),
        ],
    ),
    "lswt_spin_ice_explorer.html": (
        "This page was split in two",
        [
            ("spin_wave_explorer.html", "Spin waves in non-collinear magnets"),
            ("spin_ice_explorer.html", "Pyrochlore spin ice"),
        ],
    ),
}


def nav_html(active: str, indent: str) -> str:
    rows = []
    for fname, label in NAV:
        cls = ' class="active"' if fname == active else ""
        rows.append(f'{indent}  <a href="./{fname}"{cls}>{html.escape(label)}</a>')
    return f'<nav class="eq-nav">\n' + "\n".join(rows) + f"\n{indent}</nav>"


def stub_html(title: str, targets) -> str:
    items = "\n".join(f'    <li><a href="./{f}">{html.escape(t)}</a></li>' for f, t in targets)
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"utf-8\">\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"  <title>Equipoise — {html.escape(title)}</title>\n"
        "  <style>body{font-family:-apple-system,BlinkMacSystemFont,\"Segoe UI\",Roboto,Helvetica,Arial,sans-serif;"
        "max-width:640px;margin:60px auto;padding:0 20px;line-height:1.6}</style>\n</head>\n<body>\n"
        f"  <h1>{html.escape(title)}</h1>\n"
        "  <p>The two topics it combined were unrelated physics, so each now has its own page:</p>\n"
        f"  <ul>\n{items}\n  </ul>\n  <p><a href=\"./index.html\">Back to the portal</a></p>\n</body>\n</html>\n"
    )


def main() -> None:
    known = {f for f, _ in NAV}
    for path in sorted(DOCS.glob("*.html")):
        if path.name in SPLIT:
            continue
        text = path.read_text(encoding="utf-8")
        m = re.search(r'([ \t]*)<nav class="eq-nav">.*?</nav>', text, flags=re.S)
        if m is None:
            print(f"skip (no nav): {path.name}")
            continue
        if path.name not in known:
            print(f"warning: {path.name} is not in NAV")
        new = text[: m.start()] + m.group(1) + nav_html(path.name, m.group(1)) + text[m.end() :]
        if new != text:
            path.write_text(new, encoding="utf-8")
            print(f"updated nav: {path.name}")
    for script in TEMPLATE_SCRIPTS:
        text = script.read_text(encoding="utf-8")
        m = re.search(r'([ \t]*)<nav class="eq-nav">(.*?)</nav>', text, flags=re.S)
        if m is None:
            continue
        act = re.search(r'<a href="\./([\w.-]+)" class="active">', m.group(2))
        if act is None:
            print(f"warning: no active link in the template of {script.name}")
            continue
        new = text[: m.start()] + m.group(1) + nav_html(act.group(1), m.group(1)) + text[m.end() :]
        if new != text:
            script.write_text(new, encoding="utf-8")
            print(f"updated template nav: {script.relative_to(DOCS.parent)}")
    for old, (title, targets) in SPLIT.items():
        (DOCS / old).write_text(stub_html(title, targets), encoding="utf-8")
        print(f"wrote stub: {old}")
    for fname, _ in NAV:
        if not (DOCS / fname).is_file():
            print(f"warning: NAV entry missing on disk: {fname}")


if __name__ == "__main__":
    main()
