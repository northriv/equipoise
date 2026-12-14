# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Shared navigation bar of the interactive explorer pages in `docs/`.

`EXPLORER_NAV` is the single list of pages, in display order. `explorer_nav_html(active)` returns the
`<nav class="eq-nav">` element with `active` highlighted. The page renderers in this package use it,
and `tools/update_explorer_nav.py` writes it into the static pages and the `examples/build_*_html.py`
templates, so every page carries the same bar.
"""

from __future__ import annotations

import html
from typing import List, Tuple

__all__ = ["EXPLORER_NAV", "explorer_nav_html"]

# (file, label) in display order: one entry per physics topic, grouped as on the portal page.
EXPLORER_NAV: List[Tuple[str, str]] = [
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
    ("verification_map.html", "Methods: verification map"),
]


def explorer_nav_html(active: str, indent: str = "    ") -> str:
    """`<nav class="eq-nav">` with one link per page; `indent` is the indentation of the `<nav>` line."""
    rows = []
    for fname, label in EXPLORER_NAV:
        cls = ' class="active"' if fname == active else ""
        rows.append(f'{indent}  <a href="./{fname}"{cls}>{html.escape(label)}</a>')
    return '<nav class="eq-nav">\n' + "\n".join(rows) + f"\n{indent}</nav>"
