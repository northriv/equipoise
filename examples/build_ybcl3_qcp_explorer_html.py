# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Builds `docs/ybcl3_saturation_qcp_explorer.html` from the certified solver output
in `docs/ybcl3_saturation_qcp_results.json`.
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

HTML_TEMPLATE = """<!DOCTYPE html>
<!-- Copyright (c) 2026 Kentaro KITAGAWA | SPDX-License-Identifier: MIT -->
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Equipoise — YbCl₃: Quantum Critical Point at the Saturation Field</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    html {
      --bg: #0b1120;
      --fg: #e2e8f0;
      --muted: #94a3b8;
      --card: #111827;
      --card-2: #172033;
      --border: rgba(148, 163, 184, 0.22);
      --primary: #2563eb;
      --primary-fg: #ffffff;
      --accent: #38bdf8;
      --teal: #2dd4bf;
      --amber: #fbbf24;
      --rose: #fb7185;
      --violet: #a78bfa;
      --grid: rgba(148, 163, 184, 0.14);
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    html.light {
      --bg: #f8fafc;
      --fg: #0f172a;
      --muted: #475569;
      --card: #ffffff;
      --card-2: #f1f5f9;
      --border: rgba(15, 23, 42, 0.15);
      --primary: #2563eb;
      --primary-fg: #ffffff;
      --accent: #0284c7;
      --teal: #0d9488;
      --amber: #d97706;
      --rose: #e11d48;
      --violet: #7c3aed;
      --grid: rgba(15, 23, 42, 0.10);
    }
    body { margin: 0; padding: 0; background: var(--bg); color: var(--fg); }
    button, select, input { font: inherit; color: inherit; }
    code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.91em; padding: 0.08rem 0.32rem; border-radius: 0.25rem;
      background: rgba(148, 163, 184, 0.16);
    }
    .eq-shell { max-width: 1260px; margin: 0 auto; padding: 18px 20px 42px; }
    .eq-topbar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; padding-bottom: 12px; margin-bottom: 16px; border-bottom: 1px solid var(--border);
    }
    .eq-nav { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 12px; }
    .eq-nav a {
      text-decoration: none; color: var(--muted); padding: 4px 9px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--card); font-weight: 500;
    }
    .eq-nav a:hover { color: var(--fg); }
    .eq-nav a.active { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }
    .eq-actions { display: flex; align-items: center; gap: 6px; }
    .eq-actions a, .eq-theme-btn {
      text-decoration: none; font-size: 12px; font-weight: 500; padding: 4px 10px;
      border-radius: 6px; background: var(--card); border: 1px solid var(--border);
      color: var(--fg); cursor: pointer;
    }
    .eq-header { margin-bottom: 12px; }
    .eq-header h1 { margin: 0 0 4px; font-size: 20.5px; font-weight: 700; letter-spacing: -0.01em; }
    .eq-header p { margin: 0; font-size: 13.2px; color: var(--muted); }
    .eq-spec-box {
      margin-bottom: 13px; border: 1px solid var(--border); border-radius: 10px;
      background: var(--card); overflow: hidden;
    }
    .eq-spec-box > summary {
      cursor: pointer; padding: 8px 14px; font-size: 13px; font-weight: 700;
      color: var(--fg); display: flex; flex-wrap: wrap; align-items: center;
      justify-content: space-between; gap: 8px; list-style: none;
    }
    .eq-spec-box > summary::-webkit-details-marker { display: none; }
    .eq-spec-box[open] > summary { border-bottom: 1px solid var(--border); }
    .eq-spec-badge {
      font-size: 11.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); color: var(--accent);
    }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .tab-btn {
      background: var(--card); color: var(--muted); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 13px; font-size: 13px; font-weight: 600; cursor: pointer;
    }
    .tab-btn:hover { color: var(--fg); border-color: var(--accent); }
    .tab-btn.active { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }
    .controls {
      display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin-bottom: 12px;
      padding: 10px 14px; background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    }
    .controls label { font-size: 13px; color: var(--muted); font-weight: 600; display: flex; align-items: center; gap: 7px; }
    .controls select {
      background: var(--card-2); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12.8px;
    }
    .kpi-row {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin-bottom: 14px;
    }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 9px 12px; }
    .kpi .k { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi .v { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 15.5px; font-weight: 700; margin-top: 2px; }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
    @media (max-width: 920px) { .grid-2 { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
    .card h3 { margin: 0 0 4px; font-size: 15px; color: var(--accent); }
    .card p { margin: 0 0 10px; font-size: 13px; color: var(--muted); }
    .method {
      margin: 8px 0 0; padding: 7px 9px; font-size: 12.4px; line-height: 1.5; color: var(--muted);
      border-left: 3px solid var(--accent); background: var(--card-2); border-radius: 0 6px 6px 0;
    }
    .method b { color: var(--fg); font-weight: 600; margin-right: 3px; }
    .method b:not(:first-child) { margin-left: 8px; }
    .mtable { width: 100%; border-collapse: collapse; font-size: 12.6px; }
    .mtable th, .mtable td { text-align: left; vertical-align: top; padding: 6px 8px; border-bottom: 1px solid var(--border); }
    .mtable th { color: var(--fg); font-weight: 600; background: var(--card-2); }
    .mtable td { color: var(--muted); font-size: 12.6px; }
    canvas { width: 100%; height: 340px; display: block; border-radius: 8px; background: var(--card-2); border: 1px solid var(--border); }
    .legend { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; font-size: 13px; color: var(--muted); }
    .sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }
  </style>
  <script>
    (function() {
      try {
        var saved = localStorage.getItem("equipoise-theme");
        var light = saved ? (saved === "light") : (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches);
        if (light) document.documentElement.classList.add("light");
      } catch (e) {}
    })();
    function toggleEquipoiseTheme() {
      var isLight = document.documentElement.classList.toggle("light");
      try { localStorage.setItem("equipoise-theme", isLight ? "light" : "dark"); } catch (e) {}
      var btn = document.getElementById("eq-theme-toggle");
      if (btn) btn.textContent = isLight ? "☾ Dark" : "☀ Light";
      if (typeof renderAll === "function") requestAnimationFrame(renderAll);
    }
    window.addEventListener("DOMContentLoaded", function() {
      var btn = document.getElementById("eq-theme-toggle");
      if (btn) btn.textContent = document.documentElement.classList.contains("light") ? "☾ Dark" : "☀ Light";
    });
  </script>
</head>
<body>
  <div class="eq-shell">
    <div class="eq-topbar">
      <nav class="eq-nav">
        <a href="./index.html">⌂ Portal</a>
        <a href="./kitaev_explorer.html">Kitaev: vortices &amp; edge modes</a>
        <a href="./kitaev_thermo_sqw.html">Kitaev: thermodynamics &amp; S(q, ω)</a>
        <a href="./honeycomb_2d_qmc_explorer.html">Kitaev 2D: finite-T crossover</a>
        <a href="./hyperhoneycomb_3d_explorer.html">Kitaev 3D: phase transition</a>
        <a href="./kitaev_jkh_3d_explorer.html">Kitaev–Heisenberg phase diagram</a>
        <a href="./thermal_hall_explorer.html">Thermal Hall effect</a>
        <a href="./ybcl3_saturation_qcp_explorer.html" class="active">YbCl₃ quantum critical point</a>
        <a href="./frustrated_plateaus_nmr_explorer.html">Magnetization plateaus</a>
        <a href="./spin_wave_explorer.html">Spin waves</a>
        <a href="./spin_ice_explorer.html">Spin ice</a>
        <a href="./quadrupolar_nqr_cef_explorer.html">NQR, crystal fields &amp; hyperfine</a>
        <a href="./random_singlet_nmr_explorer.html">Disorder &amp; random singlets</a>
        <a href="./haldane_tll_kondo_s2_explorer.html">1D chains &amp; impurity</a>
        <a href="./kondo_doniach_pam_explorer.html">Kondo lattice</a>
        <a href="./multilayer_hubbard_sc_explorer.html">Multilayer Hubbard</a>
        <a href="./fluctuation_sc_dmft_explorer.html">Spin-fluctuation pairing &amp; DMFT</a>
        <a href="./spectroscopy_arpes_rixs_explorer.html">ARPES, RIXS &amp; Raman</a>
        <a href="./finite_t_symmetry_crossover_explorer.html">Methods: finite-T solvers &amp; symmetry</a>
        <a href="./verification_map.html">Methods: verification map</a>
      </nav>
      <div class="eq-actions">
        <a href="https://github.com/northriv/equipoise" target="_blank" rel="noopener">GitHub Repository ↗</a>
        <button id="eq-theme-toggle" class="eq-theme-btn" onclick="toggleEquipoiseTheme()">☀ Light</button>
      </div>
    </div>

    <div class="eq-header">
      <h1>YbCl₃: Quantum Critical Point at the Saturation Field, the Ordering Dome and the 2D Crossover</h1>
      <p>Field-induced magnon condensation at <code>H_s = 5.93 T</code> (<code>H ∥ a</code>) in the layered honeycomb Kramers-doublet antiferromagnet YbCl₃—cross-validating quasi-2D dilute T-matrix Bose-gas theory, 12-site exact diagonalization, 2D Directed-Loop SSE QMC (<code>N = 72</code> &amp; <code>288</code>: Pollock–Ceperley <code>T_BKT</code> + worm <code>χ_⊥</code> interlayer <code>T_N</code>), and direct 3D AA-stacked honeycomb SSE QMC (<code>N = 128</code> &amp; <code>432</code>, <code>2⁴³²</code> states) across <code>0–7.6 T</code>.</p>
    </div>

    <!-- KNOWN-ERROR NOTE: remove here and in the builder once the data are recomputed (docs/audits/AUDIT_HANDOFF.md) -->
    <div class="eq-notice" role="note" style="margin-bottom:13px; padding:10px 14px; border:1px solid var(--border); border-left:4px solid var(--amber); border-radius:8px; background:var(--card-2); font-size:12.8px;">
      <p style="margin:0;"><b>Known error (noted 24 December 2026).</b> Two panels were computed with wrong positions for one honeycomb sublattice: the SSE QMC points for <code>³⁵Cl 1/T₁</code> (tab 2) and the spectra <code>χ''_∥(ω)</code> (tab 3).</p>
      <p style="margin:0; margin-top:6px;">Repeated runs with the settings of this page show that <code>1/T₁</code> is about 20 % too low at 1.1 K in 5.3 T and 6.55 T. In the other cases checked (1.1 K in 3.6 T; 0.5 K in 3.6, 5.3 and 6.55 T) it is low by 10 % or less.</p>
      <p style="margin:0; margin-top:6px;"><code>M(H)</code>, <code>dM/dH</code>, the spin stiffness, <code>T_BKT</code>, <code>T_N</code> and the colour maps do not use these positions. The two panels will be recomputed after the code is corrected (details: <a href="https://github.com/northriv/equipoise/blob/main/docs/audits/AUDIT_HANDOFF.md" target="_blank" rel="noopener" style="color:var(--accent)">audit record</a>, WP13).</p>
    </div>

    <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which panel</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method &amp; observables</th><th>Exact or approximate</th></tr>
          <tr><td>1 · 2D colormap (<code>C_mag/T</code>, <code>S_mag</code>, <code>dM/dT</code>) — <b>Engine A: 2D SSE QMC</b> (default)</td><td>2D spin-1/2 honeycomb Heisenberg model in in-plane field <code>H ∥ a</code> on a <code>12×12</code> periodic torus (<code>N = 288, 2²⁸⁸</code> states, <code>J = 0.421 meV, g_a = 3.68</code>)</td><td><b>Sign-problem-free C++20 Directed-Loop SSE QMC</b> (<code>scan_sse_thermodynamic_map</code> + <code>reconstruct_sse_thermodynamic_curves</code>): joint inverse-variance Lawson–Hanson active-set NNLS reconstruction of <code>γ(T) = C_mag(T)/T ≥ 0</code> from <code>u(T) ± σ_u</code> and <code>C_v(T) ± σ_C</code> pinned by exact traceless spin-1/2 sum rules <code>U(∞) = 0</code> and <code>S(∞) = R ln 2</code> (anchors up to <code>22 K</code>), plus Maxwell-consistent <code>(∂M/∂T)_H</code> and 2D honeycomb SRO ridge <code>T_SRO(H)</code></td><td><b>Statistically exact 2D QMC across all <code>0–7.6 T</code></b> (no dilute-boson expansion; captures the 2D honeycomb short-range-order broad specific-heat maximum near <code>1.24–1.40 K</code>; pure 2D torus has smooth BKT/SRO crossover rather than a 3D Ehrenfest λ-jump)</td></tr>
          <tr><td>1 · 2D colormap (<code>C_mag/T</code>, <code>S_mag</code>, <code>dM/dT</code>) — <b>Engine B: Dilute Bose Ω</b>; white <code>T_c</code>; 1 · right <code>U_eff/U_bare</code>; 2 &amp; 3 · Bose curves</td><td>YbCl₃ Kramers-doublet spin-1/2 honeycomb antiferromagnet (<code>J = 0.421 meV</code>, <code>g_a = 3.68</code>, weak interlayer <code>J_⊥/J = 2×10⁻⁵</code>) above polarized vacuum <code>|↑↑…↑⟩</code></td><td><b>Analytical quasi-2D dilute T-matrix Bose gas</b> (<code>Quasi2DMagnonBECModel.scan_phase_diagram</code>): 2D ladder T-matrix <code>U_eff(T, H)</code> + 2D BKT quasi-condensate Fock-screened normal gap + <code>C¹</code> Ehrenfest-matched Bogoliubov Goldstone phonon potential <code>Ω(T, H)</code>; <b><code>S_mag = −(∂Ω/∂T)_H</code>, <code>C_mag/T = −(∂²Ω/∂T²)_H</code>, <code>(∂M/∂T)_H = −(1/μ_B) ∂²Ω/∂T∂H</code></b> (plus Matsumoto <i>et al.</i> Eq. (3) <code>quasi2d_bec_temperature_matsumoto_K</code> and unscreened HFP <code>critical_temperature_hfp_K</code>)</td><td><b>Approximate (not QMC)</b>: quantitative in the dilute window <code>H ≥ 0.65 H_s ≈ 3.85 T</code> (captures 3D interlayer BEC Ehrenfest λ-jump along <code>T_c(H)</code>); below <code>3.85 T</code> single-species dilute expansion breaks down</td></tr>
          <tr><td>1 &amp; 3 · open symbols <code>○ △ □ ×</code> (experimental)</td><td>Single-crystalline YbCl₃ (<code>H ∥ a, H_s = 5.93 ± 0.01 T</code>)</td><td>Experimental transition anomalies in specific heat <code>C(T)/T</code> (<code>○</code> LRO, <code>×</code> 2D SRO), magnetocaloric derivative <code>dM/dT</code> (<code>△</code>), and isothermal susceptibility <code>dM/dH</code> (<code>□</code>)</td><td><b>Experimental data reproduced from</b> Y. Matsumoto, S. Schnierer, J. A. N. Bruin, J. Nuss, P. Reiss, G. Jackeli, K. Kitagawa &amp; H. Takagi, <i>Nat. Phys.</i> <b>20</b>, 1131–1138 (2024) [Figs. 1c &amp; 3b, <a href="https://arxiv.org/abs/2207.02329" target="_blank" rel="noopener" style="color:var(--accent)">arXiv:2207.02329</a>]</td></tr>
          <tr><td>2 · open circles in <code>M(H)</code> &amp; <code>dM/dH</code></td><td>Same 2D spin-1/2 honeycomb model on a <code>3×2</code> periodic cluster (<code>P = 12, 2¹² = 4,096</code> states)</td><td>Full-spectrum exact diagonalization across all conserved <code>S_tot^z</code> sectors (<code>exact_honeycomb_cluster_thermodynamics</code>)</td><td>Exact for the 12-site cluster; exhibits discrete finite-size magnetization steps at low <code>T</code></td></tr>
          <tr><td>1 · BKT &amp; T_N overlays; 2 · squares &amp; QMC NMR; 3 · 2D stiffness &amp; worm χ_⊥</td><td>2D spin-1/2 honeycomb Heisenberg model in in-plane field <code>H ∥ a</code> on <code>6×6</code> (<code>N = 72, 2⁷²</code>) and <code>12×12</code> (<code>N = 288, 2²⁸⁸</code>) periodic tori + interlayer coupling <code>J_⊥</code></td><td>Sign-problem-free C++20 Syljuåsen–Sandvik Directed-Loop <code>SSE QMC</code> (<code>run_sse_thermodynamics</code>: winding spin stiffness <code>ρ_s → T_BKT</code>, exact <code>(m+1)</code>-gap Dirichlet worm transverse Kubo <code>χ_⊥²ᴰ(Q_AF, T, H)</code>, Yasuda–Scalapino interlayer RPA <code>α z_⊥ J_⊥ χ_⊥²ᴰ(T_N) = 1</code> via <code>estimate_quasi2d_neel_temperature</code>, and Matsubara + Bryan <code>MaxEnt</code> <code>³⁵Cl 1/T₁</code>)</td><td>2D SSE observables (<code>u, M, dM/dH, ρ_s, χ_⊥</code>) are statistically exact across all <code>(T, H)</code>; 3D <code>T_N(H)</code> uses interlayer QMC-RPA (exact direct crossing for <code>J_⊥/J = 0.05</code>; CHN / Kosterlitz RG continuation from converged <code>L = 12</code> anchor for ultra-weak <code>J_⊥/J ≤ 2×10⁻³</code>)</td></tr>
          <tr><td>3 · synthetic 3D QMC ↔ RPA benchmark (<code>J_⊥/J = 0.05</code>)</td><td><b>Synthetic</b> 3D AA-stacked spin-1/2 honeycomb model (<code>J = 0.421 meV, J_⊥/J = 0.05</code>, <b>not YbCl₃</b>—chosen so <code>ξ_xy/ξ_z ≈ 4.5</code> fits <code>4³×2 = 128</code> &amp; <code>6³×2 = 432</code> periodic tori)</td><td>Direct 3D Directed-Loop <code>SSE QMC</code> scale-invariant Pollock–Ceperley winding-variance crossing <code>⟨W_xy²⟩(T, L)</code> (<code>build_stacked_honeycomb_3d_graph</code> + <code>estimate_3d_sse_winding_crossing</code>)</td><td>Statistically exact 3D QMC cross-check; validates that 2D-worm-RPA <code>T_N(H)</code> (<code>α_RPA = 0.80</code>) matches direct 3D QMC within <code>~1–2%</code> across <code>0 ≤ H ≤ 6.4 T</code></td></tr>
          <tr><td>2 · magnon dispersion</td><td>Same spin model above saturation (<code>H ≥ H_s</code>)</td><td>Exact 1-magnon eigenstates above the exact polarized vacuum <code>|↑↑…↑⟩</code></td><td>Exact for <code>H ≥ H_s</code></td></tr>
        </table>
        <details style="margin-top: 10px;">
          <summary style="cursor: pointer; font-size: 12.5px; color: var(--muted);">Numerical checks behind these panels</summary>
          <p style="font-size: 12.3px; color: var(--muted); margin: 8px 0 0;">
            (1) Dilute Bose potential satisfies Maxwell magnetocaloric consistency <code>|(∂M/∂T)_H − (∂S/∂H)_T| &lt; 2×10⁻¹¹ μ_B/K</code> and Mermin–Wagner <code>T_c(J_⊥ = 0) = 0</code>.
            (2) <code>audit_sse_sign_problem</code> automatically rotates <code>H ∥ a</code> onto the conserved <code>U(1)</code> worldline axis and applies 2D/3D bipartite sublattice gauge signs (while deterministically refusing odd-<code>L_z</code> periodic AFM stacks with an explicit odd-cycle witness).
            (3) Both longitudinal and Directed-Loop worm transverse Kubo susceptibilities <code>χ_⊥(q, T, H)</code> match dense full-<code>2^N</code> Lehmann ED within statistical error, and direct 3D SSE QMC (<code>N = 128</code> vs <code>432</code>) agrees with 2D-worm-RPA <code>T_N(H)</code> across <code>H = 0–6.4 T</code>.
            (4) Bryan SVD MaxEnt preserves the exact static susceptibility sum rule to machine precision (<code>~10⁻¹⁶</code>).
            Code: <code>equipoise.bec_qcp</code>, <code>equipoise.sse_qmc</code> (data generated by <code>examples/generate_ybcl3_qcp_explorer_data.py</code>).
          </p>
        </details>
      </div>
    </details>

    <div class="tabs">
      <button class="tab-btn active" onclick="setTab(0)">1. Field–temperature maps: order, crossover and the quantum critical fan</button>
      <button class="tab-btn" onclick="setTab(1)">2. Magnetization, magnon gap and ³⁵Cl NMR 1/T₁</button>
      <button class="tab-btn" onclick="setTab(2)">3. Ordering by weak interlayer coupling and the 2D BKT crossover</button>
    </div>

    <!-- TAB 0: PHASE DIAGRAM & THERMODYNAMIC COLORMAPS -->
    <div class="tab-pane active" id="pane-0">
      <div class="controls">
        <label>Colormap Engine:
          <select id="sel-map-engine" onchange="renderTab0()">
            <option value="sse" selected>2D Directed-Loop SSE QMC (N = 288, Unbiased 0 – 7.6 T)</option>
            <option value="bec">Quasi-2D Dilute Bose Gas Ω(T, H) (Analytical, Valid ≥ 3.85 T)</option>
          </select>
        </label>
        <label>Field Window:
          <select id="sel-map-range" onchange="renderTab0()">
            <option value="full" selected>Full Field Range 0.0 – 7.6 T (All-Field Dome &amp; 2D SRO)</option>
            <option value="zoom">Near-Saturation 3.6 – 7.6 T (BEC-QCP Zoom)</option>
          </select>
        </label>
        <label>Observable:
          <select id="sel-bec-map" onchange="renderTab0()">
            <option value="C_over_T">C_mag(T, H) / T [J / (mol·K²)]</option>
            <option value="S_mol">S_mag(T, H) [J / (mol·K)]</option>
            <option value="dMdT">(∂M/∂T)_H ≡ (∂S/∂H)_T [μ_B / K]</option>
          </select>
        </label>
        <label style="cursor:pointer;">
          <input type="checkbox" id="chk-bkt-overlay" checked onchange="renderTab0()" />
          Overlay SSE QMC q2D T_N &amp; 2D T_BKT
        </label>
        <label style="cursor:pointer;">
          <input type="checkbox" id="chk-exp-tab0" checked onchange="renderTab0()" />
          Overlay Exp. C/T (○), dM/dT (△), dM/dH (□), SRO (×) [reproduced: Matsumoto et al. 2024]
        </label>
      </div>
      <div class="kpi-row" id="kpi-bec"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-bec-map">YbCl₃ 2D SSE QMC colormap [C_mag/T] across full field (0.0 – 7.6 T, N = 288)</h3>
          <p id="desc-bec-map"></p>
          <canvas id="cv-bec-heatmap" width="580" height="340"></canvas>
          <div class="legend" id="leg-bec-map"></div>
          <div class="method" id="meth-bec-map"></div>
        </div>
        <div class="card">
          <h3>Logarithmic T-matrix suppression of magnon repulsion U_eff / U_bare near H_s</h3>
          <p>Because <code>d = 2, z = 2</code> is the upper critical dimension of Bose condensation, repeated two-magnon ladder scattering suppresses the effective repulsion logarithmically, <code>U_eff / U_bare ~ 1 / ln(Λ / max(k_B T, |μ|)) → 0⁺</code> as <code>H → H_s</code> and <code>T → 0</code>, rendering YbCl₃ an almost free quantum critical 2D Bose gas near saturation.</p>
          <canvas id="cv-bec-tmatrix" width="580" height="340"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>T = 0.06 K</span>
            <span><i class="sw" style="background:#2dd4bf"></i>T = 0.26 K</span>
            <span><i class="sw" style="background:#fbbf24"></i>T = 0.56 K</span>
            <span><i class="sw" style="background:#fb7185"></i>T = 1.10 K</span>
          </div>
          <div class="method"><b>Model</b> 2D honeycomb magnon dispersion above polarized vacuum. <b>Method</b> Bethe–Salpeter two-magnon ladder polarization sum <code>U_eff(E) = [U_bare⁻¹ + Π_2D(E)]⁻¹</code>. <b>Status</b> asymptotic dilute limit around <code>H_s</code>. <b>Code</b> <code>bec_qcp.Quasi2DMagnonBECModel</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 1: MAGNETIZATION, SUSCEPTIBILITY, MAGNON DISPERSION & NMR -->
    <div class="tab-pane" id="pane-1">
      <div class="controls">
        <label>Field Window for M(H) &amp; dM/dH:
          <select id="sel-mh-range" onchange="renderTab1()">
            <option value="full" selected>Full Field Range 0.0 – 7.6 T (SSE QMC Exact vs Dilute Bose Breakdown &lt; 3.85 T)</option>
            <option value="zoom">Near-Saturation Window 3.6 – 7.6 T (Critical Rounding around H_s = 5.93 T)</option>
          </select>
        </label>
        <label>Right Panel Probe:
          <select id="sel-bec-probe" onchange="renderTab1()">
            <option value="chi_h" selected>Differential Susceptibility dM/dH(H): N = 288 SSE QMC vs 12-Site ED vs Bose Gas</option>
            <option value="nmr_t1">³⁵Cl NMR Relaxation Rate 1 / T₁(H): SSE-MaxEnt QMC vs Bose-Gas Raman</option>
            <option value="ins_disp">Exact High-Field Magnon Dispersion ω_±(q; H ≥ H_s) along Γ → K → M → Γ</option>
          </select>
        </label>
      </div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-bec-mh">3-way magnetization comparison M(H) [μ_B / Yb]: N = 288 SSE QMC vs ED12 vs Bose gas</h3>
          <p id="desc-bec-mh"></p>
          <canvas id="cv-bec-mh" width="580" height="340"></canvas>
          <div class="legend" id="leg-bec-mh"></div>
          <div class="method"><b>Model</b> YbCl₃ spin-1/2 honeycomb antiferromagnet (<code>H ∥ a, H_s = 5.93 T</code>). <b>Method</b> filled squares (±1σ): <code>12×12</code> (<code>N = 288, 2²⁸⁸</code>) sign-free Directed-Loop SSE QMC; open circles: <code>3×2</code> (<code>P = 12</code>) exact sector ED; curves: quasi-2D dilute Bose gas (dotted outside <code>H ≥ 0.65 H_s = 3.85 T</code>). <b>Status</b> SSE QMC is unbiased across all fields; dilute Bose theory applies only near <code>H_s</code>. <b>Code</b> <code>sse_qmc.run_sse_thermodynamics, bec_qcp.Quasi2DMagnonBECModel</code></div>
        </div>
        <div class="card">
          <h3 id="title-bec-probe">Differential susceptibility dM/dH(H) across H_s</h3>
          <p id="desc-bec-probe"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The SSE QMC points of the <code>³⁵Cl 1/T₁</code> view contain a known error; see the note at the top of the page.</p>
          <canvas id="cv-bec-probe" width="580" height="340"></canvas>
          <div class="legend" id="leg-bec-probe"></div>
          <div class="method" id="meth-bec-probe"></div>
        </div>
      </div>
    </div>

    <!-- TAB 2: SIGN-FREE DIRECTED-LOOP SSE QMC -->
    <div class="tab-pane" id="pane-2">
      <div class="controls">
        <label>Left QMC Panel:
          <select id="sel-sse-left" onchange="renderTab2()">
            <option value="dome" selected>Full (H, T) Dome: q2D SSE QMC T_N(H) vs Strict 2D T_BKT(H) vs Dilute Bose T_c(H)</option>
            <option value="stiffness">2D Winding Spin Stiffness ρ_s(T) vs Universal BKT Line (2/π) k_B T (L = 6 vs 12)</option>
            <option value="winding3d">Synthetic 3D QMC ↔ RPA Benchmark: ⟨W_xy²⟩(T) Crossing (N = 128 vs 432, J_⊥/J = 0.05, not YbCl₃)</option>
          </select>
        </label>
        <label>Interlayer J_⊥ / J:
          <select id="sel-sse-jperp" onchange="renderTab2()">
            <option value="2e-4" selected>2×10⁻⁴ (YbCl₃ exp. T_N(0) ≈ 0.60 K)</option>
            <option value="2e-5">2×10⁻⁵ (YbCl₃ dilute BEC preset)</option>
            <option value="2e-3">2×10⁻³ (intermediate q2D)</option>
            <option value="0.05">0.05 [Synthetic 3D QMC ↔ RPA Benchmark, not YbCl₃]</option>
          </select>
        </label>
        <label>Field H:
          <select id="sel-sse-h" onchange="renderTab2()">
            <option value="0.00">H = 0.00 T (SU(2) · T_BKT = 0, T_N &gt; 0)</option>
            <option value="0.90">H = 0.90 T (Spin-Flop XY Onset)</option>
            <option value="1.80">H = 1.80 T (Peak Field-Induced Dome)</option>
            <option value="2.70">H = 2.70 T (Dense Canted AFM)</option>
            <option value="3.60">H = 3.60 T (Edge of Dilute Window)</option>
            <option value="4.20">H = 4.20 T (Dilute Magnon Superfluid)</option>
            <option value="4.80" selected>H = 4.80 T (Near-Critical Superfluid)</option>
            <option value="5.40">H = 5.40 T (Approaching H_s)</option>
            <option value="5.70">H = 5.70 T (Weak Stiffness Tail)</option>
            <option value="5.93">H = 5.93 T (2D QCP H = H_s)</option>
            <option value="6.40">H = 6.40 T (Gapped Vacuum H &gt; H_s)</option>
          </select>
        </label>
        <label>Right QMC Panel:
          <select id="sel-sse-right" onchange="renderTab2()">
            <option value="worm_chi" selected>Worm Transverse Susceptibility log₁₀ χ_⊥²ᴰ(T) &amp; Interlayer RPA Threshold</option>
            <option value="chi_t">Longitudinal Susceptibility dM/dH(T) across H &lt; H_s, H = H_s &amp; H &gt; H_s (N = 288)</option>
            <option value="energy_t">Internal Energy per Spin u(T) [meV] with ±1σ Jackknife Error Bars (N = 288)</option>
            <option value="chi_imag_w">SSE-MaxEnt Dynamic Spin Spectrum χ''_∥(ω; T = 0.50 K) across H_s (N = 72)</option>
          </select>
        </label>
        <label style="cursor:pointer;">
          <input type="checkbox" id="chk-exp-tab2" checked onchange="renderTab2()" />
          Exp. C/T (○), dM/dT (△), dM/dH (□), SRO (×) [reproduced: Matsumoto et al. 2024]
        </label>
      </div>
      <div class="kpi-row" id="kpi-sse"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-sse-left">Field-induced 2D BKT dome from SSE QMC winding stiffness vs dilute Bose theory</h3>
          <p id="desc-sse-left"></p>
          <canvas id="cv-sse-left" width="580" height="340"></canvas>
          <div class="legend" id="leg-sse-left"></div>
          <div class="method" id="meth-sse-left"></div>
        </div>
        <div class="card">
          <h3 id="title-sse-right">Quantum critical vs gapped temperature evolution in N = 288 SSE QMC</h3>
          <p id="desc-sse-right"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The <code>χ''_∥(ω)</code> view contains a known error; see the note at the top of the page.</p>
          <canvas id="cv-sse-right" width="580" height="340"></canvas>
          <div class="legend" id="leg-sse-right"></div>
          <div class="method" id="meth-sse-right"></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const DATA = __DATA_JSON__;
    let activeTab = 0;

    function cssVar(name) {
      return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    }

    function setTab(idx) {
      activeTab = idx;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("onclick") === "setTab(" + idx + ")"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === "pane-" + idx));
      renderAll();
    }

    function setupCanvas(id) {
      const cv = document.getElementById(id);
      const dpr = window.devicePixelRatio || 1;
      const rect = cv.getBoundingClientRect();
      const w = Math.max(320, Math.round(rect.width || 580));
      const h = Math.max(240, Math.round(rect.height || 340));
      cv.width = w * dpr;
      cv.height = h * dpr;
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      return { ctx, w, h };
    }

    function drawAxes(ctx, w, h, pad, xmin, xmax, ymin, ymax, xlabel, ylabel) {
      const fg = cssVar("--fg"), muted = cssVar("--muted"), grid = cssVar("--grid");
      ctx.strokeStyle = grid;
      ctx.lineWidth = 1;
      ctx.fillStyle = muted;
      ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace";
      const ySpan = Math.abs(ymax - ymin);
      for (let i = 0; i <= 4; i++) {
        const y = pad.t + (h - pad.t - pad.b) * (i / 4);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        const val = ymax - (ymax - ymin) * (i / 4);
        ctx.textAlign = "right";
        let txt;
        if (Math.abs(val) < 1e-3 && val !== 0) txt = val.toExponential(1);
        else if (ySpan < 0.08) txt = val.toFixed(3);
        else if (Math.abs(val) >= 20) txt = val.toFixed(1);
        else txt = val.toFixed(2);
        ctx.fillText(txt, pad.l - 8, y + 4.5);
      }
      for (let i = 0; i <= 4; i++) {
        const x = pad.l + (w - pad.l - pad.r) * (i / 4);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
        const val = xmin + (xmax - xmin) * (i / 4);
        ctx.textAlign = "center";
        const xSpan = Math.abs(xmax - xmin);
        ctx.fillText(xSpan < 1.5 ? val.toFixed(2) : val.toFixed(1), x, h - pad.b + 19);
      }
      if (ymin < 0 && ymax > 0) {
        const y0 = pad.t + (h - pad.t - pad.b) * (ymax / (ymax - ymin));
        ctx.strokeStyle = muted;
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(w - pad.r, y0); ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = fg;
      ctx.font = "600 14px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(xlabel, pad.l + (w - pad.l - pad.r) / 2, h - 7);
      ctx.save();
      ctx.translate(16, pad.t + (h - pad.t - pad.b) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(ylabel, 0, 0);
      ctx.restore();
    }

    function xToPx(x, pad, w, xmin, xmax) {
      return pad.l + ((x - xmin) / Math.max(1e-12, xmax - xmin)) * (w - pad.l - pad.r);
    }

    function yToPx(y, pad, h, ymin, ymax) {
      const cy = Math.max(ymin, Math.min(ymax, y));
      return pad.t + ((ymax - cy) / Math.max(1e-12, ymax - ymin)) * (h - pad.t - pad.b);
    }

    function plotLine(ctx, xs, ys, pad, w, h, xmin, xmax, ymin, ymax, color, lw, dash) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw || 2.3;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < xs.length; i++) {
        if (xs[i] < xmin - 1e-9 || xs[i] > xmax + 1e-9) continue;
        const px = xToPx(xs[i], pad, w, xmin, xmax);
        const py = yToPx(ys[i], pad, h, ymin, ymax);
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    function plotQmcSquares(ctx, xs, ys, yerrs, pad, w, h, xmin, xmax, ymin, ymax, color, sz) {
      const half = sz || 3.6;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 1.6;
      for (let i = 0; i < xs.length; i++) {
        if (xs[i] < xmin - 1e-9 || xs[i] > xmax + 1e-9) continue;
        const px = xToPx(xs[i], pad, w, xmin, xmax);
        const py = yToPx(ys[i], pad, h, ymin, ymax);
        if (yerrs && yerrs[i] > 0) {
          const pyHi = yToPx(ys[i] + yerrs[i], pad, h, ymin, ymax);
          const pyLo = yToPx(ys[i] - yerrs[i], pad, h, ymin, ymax);
          ctx.beginPath();
          ctx.moveTo(px, pyHi); ctx.lineTo(px, pyLo);
          ctx.moveTo(px - 3.2, pyHi); ctx.lineTo(px + 3.2, pyHi);
          ctx.moveTo(px - 3.2, pyLo); ctx.lineTo(px + 3.2, pyLo);
          ctx.stroke();
        }
        ctx.fillRect(px - half, py - half, 2 * half, 2 * half);
      }
      ctx.restore();
    }

    function plotOpenCircles(ctx, xs, ys, step, pad, w, h, xmin, xmax, ymin, ymax, color, rad) {
      const r = rad || 3.3;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      for (let i = 0; i < xs.length; i += (step || 1)) {
        if (xs[i] < xmin - 1e-9 || xs[i] > xmax + 1e-9) continue;
        const px = xToPx(xs[i], pad, w, xmin, xmax);
        const py = yToPx(ys[i], pad, h, ymin, ymax);
        ctx.beginPath();
        ctx.arc(px, py, r, 0, 2 * Math.PI);
        ctx.stroke();
      }
      ctx.restore();
    }

    function drawVerticalGuide(ctx, xVal, pad, w, h, xmin, xmax, color, labelTxt) {
      if (xVal < xmin || xVal > xmax) return;
      const px = xToPx(xVal, pad, w, xmin, xmax);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, h - pad.b); ctx.stroke();
      ctx.setLineDash([]);
      if (labelTxt) {
        ctx.fillStyle = color;
        ctx.font = "600 12.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = px > w - 130 ? "right" : "left";
        ctx.fillText(labelTxt, px + (px > w - 130 ? -5 : 5), pad.t + 15);
      }
      ctx.restore();
    }

    function plotExpMarkers(ctx, E, pad, w, h, xmin, xmax, ymin, ymax, includeSro) {
      if (!E) return;
      ctx.save();
      // 1) Broad 2D SRO C/T crosses (×) at low field
      if (includeSro && E.c_over_t_sro_H_T) {
        for (let i = 0; i < E.c_over_t_sro_H_T.length; i++) {
          const xv = E.c_over_t_sro_H_T[i], yv = E.c_over_t_sro_T_K[i];
          if (xv < xmin - 1e-6 || xv > xmax + 1e-6 || yv < ymin || yv > ymax) continue;
          const px = xToPx(xv, pad, w, xmin, xmax), py = yToPx(yv, pad, h, ymin, ymax);
          ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 3.4;
          ctx.beginPath(); ctx.moveTo(px - 4.8, py - 4.8); ctx.lineTo(px + 4.8, py + 4.8);
          ctx.moveTo(px - 4.8, py + 4.8); ctx.lineTo(px + 4.8, py - 4.8); ctx.stroke();
          ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.9;
          ctx.beginPath(); ctx.moveTo(px - 4.8, py - 4.8); ctx.lineTo(px + 4.8, py + 4.8);
          ctx.moveTo(px - 4.8, py + 4.8); ctx.lineTo(px + 4.8, py - 4.8); ctx.stroke();
        }
      }
      // 2) Specific heat C/T LRO open circles (○)
      for (let i = 0; i < E.c_over_t_lro_H_T.length; i++) {
        const xv = E.c_over_t_lro_H_T[i], yv = E.c_over_t_lro_T_K[i];
        if (xv < xmin - 1e-6 || xv > xmax + 1e-6 || yv < ymin - 1e-6 || yv > ymax + 1e-6) continue;
        const px = xToPx(xv, pad, w, xmin, xmax), py = yToPx(yv, pad, h, ymin, ymax);
        ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.arc(px, py, 4.3, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      }
      // 3) Magnetocaloric dM/dT LRO open upward triangles (△)
      for (let i = 0; i < E.dmdt_lro_H_T.length; i++) {
        const xv = E.dmdt_lro_H_T[i], yv = E.dmdt_lro_T_K[i];
        if (xv < xmin - 1e-6 || xv > xmax + 1e-6 || yv < ymin - 1e-6 || yv > ymax + 1e-6) continue;
        const px = xToPx(xv, pad, w, xmin, xmax), py = yToPx(yv, pad, h, ymin, ymax);
        ctx.fillStyle = "rgba(255, 255, 255, 0.92)"; ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.9;
        ctx.beginPath();
        ctx.moveTo(px, py - 5.2); ctx.lineTo(px + 4.8, py + 3.8); ctx.lineTo(px - 4.8, py + 3.8);
        ctx.closePath(); ctx.fill(); ctx.stroke();
      }
      // 4) Isothermal susceptibility dM/dH LRO open squares (□)
      for (let i = 0; i < E.dmdh_lro_H_T.length; i++) {
        const xv = E.dmdh_lro_H_T[i], yv = E.dmdh_lro_T_K[i];
        if (xv < xmin - 1e-6 || xv > xmax + 1e-6 || yv < ymin - 1e-6 || yv > ymax + 1e-6) continue;
        const px = xToPx(xv, pad, w, xmin, xmax), py = yToPx(yv, pad, h, ymin, ymax);
        ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.9;
        ctx.beginPath(); ctx.rect(px - 4.0, py - 4.0, 8.0, 8.0); ctx.fill(); ctx.stroke();
      }
      ctx.restore();
    }

    function nearestIdx(arr, target) {
      let best = 0;
      for (let i = 1; i < arr.length; i++) {
        if (Math.abs(arr[i] - target) < Math.abs(arr[best] - target)) best = i;
      }
      return best;
    }

    function heatmapColor(v, vmin, vmax, isDiverging) {
      if (isDiverging) {
        const lim = Math.max(Math.abs(vmin), Math.abs(vmax), 1e-6);
        const u = Math.max(-1, Math.min(1, v / lim));
        const r = u > 0 ? Math.round(35 + 215 * u) : Math.round(35 * (1 + u));
        const b = u < 0 ? Math.round(35 + 215 * (-u)) : Math.round(35 * (1 - u));
        const g = Math.round(40 + 130 * (1 - Math.abs(u)));
        return `rgb(${r},${g},${b})`;
      }
      const u = Math.max(0, Math.min(1, (v - vmin) / Math.max(1e-9, vmax - vmin)));
      const r = Math.round(18 + 235 * Math.pow(u, 0.85));
      const g = Math.round(28 + 165 * Math.sin(Math.PI * Math.pow(u, 0.75)));
      const b = Math.round(65 + 175 * (1 - u));
      return `rgb(${r},${g},${b})`;
    }

    function drawColorbar(ctx, w, h, pad, vmin, vmax, isDiverging, unitLabel) {
      const fg = cssVar("--fg"), muted = cssVar("--muted"), grid = cssVar("--grid");
      const xBar = w - pad.r + 14;
      const yTop = pad.t;
      const barW = 14;
      const barH = h - pad.t - pad.b;
      const nSlices = 120;
      const lo = isDiverging ? -Math.max(Math.abs(vmin), Math.abs(vmax), 1e-6) : vmin;
      const hi = isDiverging ? +Math.max(Math.abs(vmin), Math.abs(vmax), 1e-6) : vmax;

      ctx.save();
      for (let k = 0; k < nSlices; k++) {
        const frac = 1.0 - (k + 0.5) / nSlices;
        const val = lo + frac * (hi - lo);
        ctx.fillStyle = heatmapColor(val, lo, hi, isDiverging);
        const y0 = yTop + (k / nSlices) * barH;
        ctx.fillRect(xBar, y0, barW, Math.ceil(barH / nSlices) + 0.5);
      }
      ctx.strokeStyle = grid;
      ctx.lineWidth = 1;
      ctx.strokeRect(xBar, yTop, barW, barH);

      ctx.font = "12.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = muted;
      ctx.strokeStyle = muted;
      ctx.textAlign = "left";
      for (let i = 0; i <= 4; i++) {
        const y = yTop + (barH * i) / 4;
        const val = hi - ((hi - lo) * i) / 4;
        ctx.beginPath();
        ctx.moveTo(xBar + barW, y);
        ctx.lineTo(xBar + barW + 4, y);
        ctx.stroke();
        let lbl;
        if (isDiverging) {
          lbl = Math.abs(val) < 1e-6 ? "0.00" : (val > 0 ? "+" : "−") + Math.abs(val).toFixed(2);
        } else {
          lbl = val.toFixed(2);
        }
        ctx.fillText(lbl, xBar + barW + 7, y + 4.5);
      }

      ctx.fillStyle = fg;
      ctx.font = "600 12.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(unitLabel, w - 6, yTop - 9);
      ctx.restore();
    }

    function renderTab0() {
      const B = DATA.bec;
      const S = DATA.sse;
      const E = DATA.exp_matsumoto2024;
      const isFullMap = document.getElementById("sel-map-range").value === "full" && Boolean(B.full_map);
      const useSSEMap = document.getElementById("sel-map-engine").value === "sse" && Boolean(S.thermo_map);
      const MBec = isFullMap ? B.full_map : B;
      const MSse = useSSEMap ? (isFullMap ? S.thermo_map.full : S.thermo_map.zoom) : null;
      const M = useSSEMap ? MSse : MBec;
      const obsKey = document.getElementById("sel-bec-map").value;
      const showBkt = document.getElementById("chk-bkt-overlay").checked;
      const showExp0 = document.getElementById("chk-exp-tab0").checked;
      const obsNames = useSSEMap
        ? {
            C_over_T: "SSE QMC C_mag/T",
            S_mol: "SSE QMC S_mag",
            dMdT: "SSE QMC (∂M/∂T)_H",
          }
        : {
            C_over_T: "Dilute-Bose C_mag/T = −∂²Ω/∂T²",
            S_mol: "Dilute-Bose S_mag = −∂Ω/∂T",
            dMdT: "Dilute-Bose (∂M/∂T)_H = −μ_B⁻¹∂²Ω/∂T∂H",
          };
      const rangeLbl = isFullMap ? "0.0 – 7.6 T" : "3.6 – 7.6 T";
      document.getElementById("title-bec-map").textContent = useSSEMap
        ? `2D SSE QMC colormap [${obsNames[obsKey]}] (${rangeLbl}, N = 288) vs T_N & experiment`
        : `Dilute-Bose colormap [${obsNames[obsKey]}] (${rangeLbl}, H_s = 5.93 T)`;
      if (useSSEMap) {
        document.getElementById("desc-bec-map").innerHTML = isFullMap
          ? "<b>Background colormap</b>: unbiased sign-problem-free 2D <code>12×12×2</code> (<code>N = 288, 2²⁸⁸</code> states) Directed-Loop <code>SSE QMC</code> (<code>scan_sse_thermodynamic_map</code>: joint <code>(u, C_v)</code> Lawson–Hanson NNLS reconstruction pinned by exact <code>U(∞) = 0</code> &amp; <code>S(∞) = R ln 2</code> sum rules, zero dilute-boson approximation). At low fields it captures the broad 2D honeycomb short-range-order maximum (sky dashed ridge near <code>1.24–1.38 K</code>, matching experimental <code>×</code> SRO markers), curves into the <code>H_s = 5.93 T</code> quantum critical fan, and vanishes inside the gapped <code>H &gt; H_s</code> paramagnet."
          : "<b>Background colormap</b>: unbiased 2D <code>12×12×2</code> (<code>N = 288</code>) Directed-Loop <code>SSE QMC</code> zoomed into <code>3.6–7.6 T</code> around <code>H_s = 5.93 T</code>. Switch <i>Colormap Engine</i> between <code>2D SSE QMC</code> (smooth 2D BKT/crossover thermodynamics on a pure 2D torus) and <code>Quasi-2D Dilute Bose Gas Ω(T, H)</code> (analytical 3D interlayer BEC Ehrenfest λ-jump along <code>T_c(H)</code>) to cross-validate both methods directly.";
      } else {
        document.getElementById("desc-bec-map").innerHTML = isFullMap
          ? "<b>Background colormap</b>: analytical quasi-2D dilute T-matrix Bose-gas potential <code>Ω(T, H)</code> (<code>Quasi2DMagnonBECModel.scan_phase_diagram</code>, <b>not QMC</b>). Right of <code>0.65 H_s = 3.85 T</code> (vertical guide) it captures the 3D BEC λ-ridge and quantum critical fan; left of <code>3.85 T</code> (dotted white <code>T_c</code>) the single-species dilute expansion leaves its validity window—switch <i>Colormap Engine</i> to <code>2D SSE QMC (N = 288)</code> for unbiased all-field thermodynamics."
          : "<b>Background colormap</b>: analytical quasi-2D dilute T-matrix Bose-gas potential <code>Ω(T, H)</code> (<code>Quasi2DMagnonBECModel.scan_phase_diagram</code>: 2D BKT quasi-condensate Fock screening + <code>C¹</code> Ehrenfest-matched Bogoliubov Goldstone phonon potential). Its BEC dome <code>T_c(H)</code> (white solid) aligns with Matsumoto <i>et al.</i> Eq. (3) (coral dashed), <code>N = 288</code> SSE QMC (<code>T_N, T_BKT</code>), and experimental peaks (<code>○ C/T, △ dM/dT, □ dM/dH</code>), whereas unscreened HFP (faint white dashed) is ~1.9× lower.";
      }
      document.getElementById("leg-bec-map").innerHTML = useSSEMap
        ? `
            <span><i class="sw" style="background:linear-gradient(90deg,#121c41,#8c9e64,#fdba38)"></i>Colormap: 2D SSE QMC (N=288)</span>
            <span><i class="sw" style="background:#38bdf8"></i>2D QMC C/T SRO ridge</span>
            <span><i class="sw" style="background:#fbbf24"></i>QMC (∂M/∂T)_H = 0</span>
            <span><i class="sw" style="background:#a78bfa"></i>q2D SSE QMC T_N</span>
            <span><i class="sw" style="background:#2dd4bf"></i>2D SSE QMC T_BKT</span>
            <span><i class="sw" style="background:#ffffff;border:1px solid #64748b"></i>Bose T_c (≥3.85 T)</span>
            <span><b>○ △ □ ×</b> Exp. (reproduced: Matsumoto et al. 2024)</span>
          `
        : `
            <span><i class="sw" style="background:linear-gradient(90deg,#121c41,#8c9e64,#fdba38)"></i>Colormap: q2D Dilute Bose Ω(T,H)</span>
            <span><i class="sw" style="background:#ffffff;border:1px solid #64748b"></i>Bose T_c (solid) · HFP (faint --)</span>
            <span><i class="sw" style="background:#fb7185"></i>Eq.(3) T_BEC</span>
            <span><i class="sw" style="background:#fbbf24"></i>Bose (∂M/∂T)_H = 0</span>
            <span><i class="sw" style="background:#a78bfa"></i>q2D SSE QMC T_N</span>
            <span><i class="sw" style="background:#2dd4bf"></i>2D SSE QMC T_BKT</span>
            <span><b>○ △ □ ×</b> Exp. (reproduced: Matsumoto et al. 2024)</span>
          `;
      document.getElementById("meth-bec-map").innerHTML = useSSEMap
        ? "<b>Colormap (<code>C_mag/T, S_mag, dM/dT</code>), sky SRO ridge &amp; amber entropy ridge</b>: unbiased sign-problem-free C++20 Directed-Loop <code>SSE QMC</code> on a <code>12×12×2</code> (<code>N = 288, 2²⁸⁸</code>) periodic honeycomb torus (<code>scan_sse_thermodynamic_map</code> + <code>reconstruct_sse_thermodynamic_curves</code>; exact <code>U(∞) = 0</code> &amp; <code>S(∞) = R ln 2</code> sum rules enforced up to <code>22 K</code>; statistically exact across all <code>0–7.6 T</code>). <b>Violet / teal curves</b>: interlayer worm-RPA <code>T_N(H)</code> (<code>J_⊥/J = 2×10⁻⁴</code>) &amp; 2D winding <code>T_BKT(H)</code>. <b>White solid (<code>H ≥ 3.85 T</code>)</b>: analytical dilute-Bose <code>T_c(H)</code>. <b>Open symbols</b>: reproduced from Y. Matsumoto <i>et al.</i>, <i>Nat. Phys.</i> <b>20</b>, 1131 (2024) [<code>arXiv:2207.02329</code>]."
        : "<b>Colormap (<code>C_mag/T, S_mag, dM/dT</code>), white <code>T_c(H)</code> &amp; amber ridge</b>: analytical quasi-2D dilute T-matrix Bose-gas <code>C¹</code> grand potential <code>Ω(T, H)</code> (2D BKT quasi-condensate Fock screening + Ehrenfest-matched Bogoliubov Goldstone phonon potential; central derivatives <code>S_mag = −∂Ω/∂T</code>, <code>C_mag/T = −∂²Ω/∂T²</code>, <code>dM/dT = −μ_B⁻¹ ∂²Ω/∂T∂H</code>; <b>approximate</b>, quantitative for <code>H ≥ 3.85 T</code>). <b>Coral / faint-white dashed</b>: Matsumoto <i>et al.</i> Eq. (3) / unscreened HFP. <b>Violet / teal overlays</b>: unbiased <code>N = 288</code> Directed-Loop SSE QMC (valid across all <code>0–7.6 T</code>). <b>Open symbols</b>: reproduced from Y. Matsumoto <i>et al.</i>, <i>Nat. Phys.</i> <b>20</b>, 1131 (2024) [<code>arXiv:2207.02329</code>].";

      const maxwellKpi = useSSEMap
        ? `<div class="kpi"><div class="k">QMC Maxwell RMS (N=288)</div><div class="v">${S.thermo_map.maxwell_rms_residual.toFixed(4)} μ_B/K</div></div>`
        : `<div class="kpi"><div class="k">Bose Maxwell |(∂M/∂T)−(∂S/∂H)|</div><div class="v">${MBec.maxwell_residual.toExponential(2)}</div></div>`;
      document.getElementById("kpi-bec").innerHTML = `
        <div class="kpi"><div class="k">Saturation QCP H_s (H ∥ a)</div><div class="v">${B.H_s_T.toFixed(3)} T</div></div>
        <div class="kpi"><div class="k">q2D SSE T_N(0) [J_⊥/J=2×10⁻⁴]</div><div class="v">${S.tn_q2d_by_jperp["2e-4"].tn_K[0].toFixed(3)} K (T_BKT(0) = 0)</div></div>
        <div class="kpi"><div class="k">Active Colormap Engine</div><div class="v">${useSSEMap ? "2D SSE QMC (N = 288)" : "q2D Dilute Bose Ω"}</div></div>
        ${maxwellKpi}
      `;
      const padMap = { l: 72, r: 98, t: 28, b: 46 };
      const pad = { l: 76, r: 22, t: 20, b: 46 };
      const c1 = setupCanvas("cv-bec-heatmap");
      const mat = M[obsKey];
      const isDiv = obsKey === "dMdT";
      const cbarUnits = useSSEMap
        ? {
            C_over_T: "QMC C/T [J/mol·K²]",
            S_mol: "QMC S [J/mol·K]",
            dMdT: "QMC dM/dT [μ_B/K]",
          }
        : {
            C_over_T: "Bose C/T [J/mol·K²]",
            S_mol: "Bose S [J/mol·K]",
            dMdT: "Bose dM/dT [μ_B/K]",
          };
      const nt = M.temperatures_K.length, nh = M.fields_T.length;
      const hmin = M.fields_T[0], hmax = M.fields_T[nh - 1];
      const tmin = M.temperatures_K[0], tmax = M.temperatures_K[nt - 1];
      let vmin = Infinity, vmax = -Infinity;
      for (let it = 0; it < nt; it++) for (let ih = 0; ih < nh; ih++) {
        const v = mat[it][ih];
        vmin = Math.min(vmin, v); vmax = Math.max(vmax, v);
      }
      const cw = (c1.w - padMap.l - padMap.r) / nh, ch = (c1.h - padMap.t - padMap.b) / nt;
      for (let it = 0; it < nt; it++) {
        for (let ih = 0; ih < nh; ih++) {
          const v = mat[it][ih];
          c1.ctx.fillStyle = heatmapColor(v, vmin, vmax, isDiv);
          c1.ctx.fillRect(padMap.l + ih * cw, padMap.t + (nt - 1 - it) * ch, Math.ceil(cw), Math.ceil(ch));
        }
      }
      drawAxes(c1.ctx, c1.w, c1.h, padMap, hmin, hmax, tmin, tmax, "Magnetic Field H ∥ a (T)", "Temperature T (K)");
      drawColorbar(c1.ctx, c1.w, c1.h, padMap, vmin, vmax, isDiv, cbarUnits[obsKey] || obsKey);

      if (isFullMap && !useSSEMap) {
        drawVerticalGuide(c1.ctx, B.dilute_min_H_T, padMap, c1.w, c1.h, hmin, hmax, "rgba(255, 255, 255, 0.72)", "0.65 H_s");
      }

      // In SSE QMC mode, overlay the 2D honeycomb C_mag/T SRO broad-maximum ridge T_SRO(H) (sky dashed)
      if (useSSEMap && M.sro_ridge_T_K) {
        const sroH = [], sroT = [];
        for (let ih = 0; ih < nh; ih++) {
          if (M.fields_T[ih] <= B.H_s_T + 0.02 && M.sro_ridge_T_K[ih] >= tmin - 1e-6 && M.sro_ridge_T_K[ih] <= tmax) {
            sroH.push(M.fields_T[ih]);
            sroT.push(M.sro_ridge_T_K[ih]);
          }
        }
        if (sroH.length >= 2) {
          plotLine(c1.ctx, sroH, sroT, padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, "#38bdf8", 2.2, [6, 4]);
        }
      }

      // Overlay dilute-Bose reference dome(s) in their quantitative window (>= 0.65 H_s in SSE mode; full + dotted in Bose mode)
      const spMapIdx = Math.max(0, MBec.fields_T.findIndex(h => h >= B.dilute_min_H_T - 1e-6));
      if (!useSSEMap && MBec.Tc_hfp_dome_K) {
        const hfpC = MBec.Tc_hfp_dome_K.map(t => Math.max(tmin, Math.min(tmax, t)));
        plotLine(c1.ctx, MBec.fields_T.slice(spMapIdx), hfpC.slice(spMapIdx), padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, "rgba(255, 255, 255, 0.50)", 1.6, [5, 4]);
      }
      if (!useSSEMap && MBec.Tc_matsumoto_dome_K) {
        const matC = MBec.Tc_matsumoto_dome_K.map(t => Math.max(tmin, Math.min(tmax, t)));
        if (isFullMap && spMapIdx > 0) {
          plotLine(c1.ctx, MBec.fields_T.slice(0, spMapIdx + 1), matC.slice(0, spMapIdx + 1), padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, "#fb7185", 1.7, [2, 4]);
        }
        plotLine(c1.ctx, MBec.fields_T.slice(spMapIdx), matC.slice(spMapIdx), padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, "#fb7185", 2.2, [6, 3]);
      }
      const tcC = MBec.Tc_dome_K.map(t => Math.max(tmin, Math.min(tmax, t)));
      if (!useSSEMap && isFullMap && spMapIdx > 0) {
        plotLine(c1.ctx, MBec.fields_T.slice(0, spMapIdx + 1), tcC.slice(0, spMapIdx + 1), padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, "rgba(255, 255, 255, 0.78)", 1.9, [2, 4]);
      }
      plotLine(c1.ctx, MBec.fields_T.slice(spMapIdx), tcC.slice(spMapIdx), padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, "#ffffff", useSSEMap ? 2.1 : 2.6);

      // Overlay Maxwell entropy ridge H_ridge(T) of the active colormap engine
      c1.ctx.save();
      c1.ctx.strokeStyle = "#fbbf24"; c1.ctx.lineWidth = 2.1; c1.ctx.setLineDash([5, 4]);
      c1.ctx.beginPath();
      for (let it = 0; it < nt; it++) {
        const px = xToPx(M.entropy_ridge_T[it], padMap, c1.w, hmin, hmax);
        const py = yToPx(M.temperatures_K[it], padMap, c1.h, tmin, tmax);
        if (it === 0) c1.ctx.moveTo(px, py); else c1.ctx.lineTo(px, py);
      }
      c1.ctx.stroke();
      c1.ctx.restore();

      // Overlay 2D SSE QMC T_BKT(H) diamonds & q2D SSE QMC T_N(H) triangles for H in [hmin, hmax]
      if (showBkt) {
        const bktH = [], bktT = [];
        const tnH = [], tnT = [];
        const tnArr = S.tn_q2d_by_jperp["2e-4"].tn_K;
        for (let i = 0; i < S.bkt_fields_T.length; i++) {
          if (S.bkt_fields_T[i] >= hmin - 1e-6 && S.bkt_fields_T[i] <= hmax + 1e-6) {
            if (S.tbkt_288_K[i] <= tmax) {
              bktH.push(S.bkt_fields_T[i]);
              bktT.push(Math.max(tmin, S.tbkt_288_K[i]));
            }
            if (tnArr[i] <= tmax) {
              tnH.push(S.bkt_fields_T[i]);
              tnT.push(Math.max(tmin, tnArr[i]));
            }
          }
        }
        plotLine(c1.ctx, bktH, bktT, padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, "#2dd4bf", 2.1, [3, 3]);
        plotLine(c1.ctx, tnH, tnT, padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, "#a78bfa", 2.4);
        c1.ctx.save();
        for (let i = 0; i < bktH.length; i++) {
          const px = xToPx(bktH[i], padMap, c1.w, hmin, hmax);
          const py = yToPx(bktT[i], padMap, c1.h, tmin, tmax);
          c1.ctx.fillStyle = "#2dd4bf";
          c1.ctx.strokeStyle = "#0b1120";
          c1.ctx.lineWidth = 1.3;
          c1.ctx.beginPath();
          c1.ctx.moveTo(px, py - 5.0); c1.ctx.lineTo(px + 5.0, py);
          c1.ctx.lineTo(px, py + 5.0); c1.ctx.lineTo(px - 5.0, py);
          c1.ctx.closePath();
          c1.ctx.fill(); c1.ctx.stroke();
        }
        for (let i = 0; i < tnH.length; i++) {
          const px = xToPx(tnH[i], padMap, c1.w, hmin, hmax);
          const py = yToPx(tnT[i], padMap, c1.h, tmin, tmax);
          c1.ctx.fillStyle = "#a78bfa";
          c1.ctx.strokeStyle = "#0b1120";
          c1.ctx.lineWidth = 1.3;
          c1.ctx.beginPath();
          c1.ctx.moveTo(px, py - 5.4); c1.ctx.lineTo(px + 5.0, py + 4.2); c1.ctx.lineTo(px - 5.0, py + 4.2);
          c1.ctx.closePath();
          c1.ctx.fill(); c1.ctx.stroke();
        }
        c1.ctx.restore();
      }
      if (showExp0) {
        plotExpMarkers(c1.ctx, E, padMap, c1.w, c1.h, hmin, hmax, tmin, tmax, isFullMap);
      }

      // Right canvas: 2D Log T-matrix U_eff / U_bare
      const c2 = setupCanvas("cv-bec-tmatrix");
      drawAxes(c2.ctx, c2.w, c2.h, pad, hmin, hmax, 0.10, 0.48, "Magnetic Field H ∥ a (T)", "U_eff(T, H) / U_bare");
      if (isFullMap) {
        drawVerticalGuide(c2.ctx, B.dilute_min_H_T, pad, c2.w, c2.h, hmin, hmax, "#94a3b8", "0.65 H_s");
      }
      drawVerticalGuide(c2.ctx, B.H_s_T, pad, c2.w, c2.h, hmin, hmax, "#2dd4bf", "H_s");
      const idxs = [0.06, 0.26, 0.56, 1.10].map(t => nearestIdx(MBec.temperatures_K, t));
      const cols = ["#38bdf8", "#2dd4bf", "#fbbf24", "#fb7185"];
      idxs.forEach((it, k) => plotLine(c2.ctx, MBec.fields_T, MBec.U_ratio[it], pad, c2.w, c2.h, hmin, hmax, 0.10, 0.48, cols[k], 2.4));
    }

    function renderTab1() {
      const B = DATA.bec;
      const S = DATA.sse;
      const rangeMode = document.getElementById("sel-mh-range").value;
      const probe = document.getElementById("sel-bec-probe").value;
      const pad = { l: 76, r: 22, t: 20, b: 46 };
      const isFull = rangeMode === "full";
      const hmin = isFull ? 0.0 : 3.6;
      const hmax = 7.6;
      const yminM = isFull ? -0.15 : 0.85;
      const ymaxM = 1.94;

      const c1 = setupCanvas("cv-bec-mh");
      document.getElementById("desc-bec-mh").innerHTML = isFull
        ? "Across the full <code>0–7.6 T</code> field range, sign-free <code>12×12</code> (<code>N = 288</code>) SSE QMC (filled squares) smoothly connects <code>M(0) = 0</code> to saturation at <code>H_s = 5.93 T</code> without the finite-size staircase ripples of 12-site ED (open circles). Below <code>0.65 H_s = 3.85 T</code> (vertical guide), the <code>H_s</code>-centered single-species dilute Bose gas (dotted) leaves its dilute validity window and turns unphysically negative."
        : "Zooming into <code>3.6–7.6 T</code> around <code>H_s = 5.93 T</code>: all three independent calculations—quasi-2D dilute Bose gas (solid lines), 12-site exact diagonalization (open circles), and <code>N = 288</code> sign-free Directed-Loop SSE QMC (filled squares with <code>±1σ</code> error bars)—converge quantitatively onto the quantum critical rounding.";
      document.getElementById("leg-bec-mh").innerHTML = `
        <span><i class="sw" style="background:#38bdf8"></i>T = 0.50 K (■ SSE 288 · ○ ED 12 · — Bose)</span>
        <span><i class="sw" style="background:#fbbf24"></i>T = 1.10 K (■ SSE 288 · ○ ED 12 · — Bose)</span>
        <span><i class="sw" style="background:#fb7185"></i>T = 2.20 K (■ SSE 288 · ○ ED 12 · — Bose)</span>
      `;

      drawAxes(c1.ctx, c1.w, c1.h, pad, hmin, hmax, yminM, ymaxM, "Magnetic Field H ∥ a (T)", "Magnetization M (μ_B / Yb)");
      if (isFull) {
        drawVerticalGuide(c1.ctx, B.dilute_min_H_T, pad, c1.w, c1.h, hmin, hmax, "#94a3b8", "0.65 H_s");
      }
      drawVerticalGuide(c1.ctx, B.H_s_T, pad, c1.w, c1.h, hmin, hmax, "#2dd4bf", "H_s");

      const cols = ["#38bdf8", "#fbbf24", "#fb7185"];
      for (let k = 0; k < 3; k++) {
        // 1. Dilute Bose-gas curve (solid for H >= 0.65 H_s, dotted outside dilute window)
        const hf = B.fields_full_T;
        const mf = B.q2d_full_M_muB[k];
        const splitIdx = hf.findIndex(h => h >= B.dilute_min_H_T - 1e-6);
        if (isFull && splitIdx > 0) {
          plotLine(c1.ctx, hf.slice(0, splitIdx + 1), mf.slice(0, splitIdx + 1), pad, c1.w, c1.h, hmin, hmax, yminM, ymaxM, cols[k], 1.7, [3, 4]);
        }
        plotLine(c1.ctx, hf.slice(Math.max(0, splitIdx)), mf.slice(Math.max(0, splitIdx)), pad, c1.w, c1.h, hmin, hmax, yminM, ymaxM, cols[k], 2.3);

        // 2. 12-site ED open circles (index k+1 in ed12_full since ed12_full_temps = [0.25, 0.50, 1.10, 2.20])
        plotOpenCircles(c1.ctx, hf, B.ed12_full_M_muB[k + 1], isFull ? 4 : 2, pad, c1.w, c1.h, hmin, hmax, yminM, ymaxM, cols[k], 3.2);

        // 3. N = 288 SSE QMC squares + error bars (index k+1 in mh_temperatures_K = [0.25, 0.50, 1.10, 2.20])
        plotQmcSquares(c1.ctx, S.mh_fields_T, S.mh288_M_muB[k + 1], S.mh288_M_err_muB[k + 1], pad, c1.w, c1.h, hmin, hmax, yminM, ymaxM, cols[k], 3.5);
      }

      const c2 = setupCanvas("cv-bec-probe");
      if (probe === "chi_h") {
        document.getElementById("title-bec-probe").textContent = "Differential susceptibility dM / dH [μ_B / T]: SSE QMC vs 12-site ED spikes";
        document.getElementById("desc-bec-probe").innerHTML = "At <code>T = 0.50 K</code>, the 12-site cluster (faint cyan dashed) breaks into discrete finite-size level-crossing spikes. On the <code>12×12</code> (<code>N = 288</code>) honeycomb torus, exact SSE fluctuation susceptibility <code>β g² μ_B Var(M_∥)/N</code> resolves the asymmetric 2D van Hove / quantum critical peak approaching <code>H_s = 5.93 T</code> and drops to half-height right at <code>H = H_s</code>.";
        document.getElementById("leg-bec-probe").innerHTML = `
          <span><i class="sw" style="background:#2dd4bf"></i>T = 0.25 K (N = 288 SSE QMC)</span>
          <span><i class="sw" style="background:#38bdf8"></i>T = 0.50 K (■ SSE 288 · — Bose · -- ED12)</span>
          <span><i class="sw" style="background:#fbbf24"></i>T = 1.10 K (■ SSE 288 · — Bose)</span>
        `;
        document.getElementById("meth-bec-probe").innerHTML = '<b>Model</b> same YbCl₃ honeycomb spin-1/2 model. <b>Method</b> zero-finite-difference exact SSE fluctuation susceptibility on <code>N = 288</code> vs dilute Bose <code>−∂²Ω/∂H²</code> and 12-site ED. <b>Status</b> SSE QMC is unbiased across all <code>H</code>. <b>Code</b> <code>sse_qmc.run_sse_thermodynamics</code>';

        const ymaxChi = 0.92;
        drawAxes(c2.ctx, c2.w, c2.h, pad, hmin, hmax, 0.0, ymaxChi, "Magnetic Field H ∥ a (T)", "Susceptibility dM / dH [μ_B / T]");
        if (isFull) drawVerticalGuide(c2.ctx, B.dilute_min_H_T, pad, c2.w, c2.h, hmin, hmax, "#94a3b8", "0.65 H_s");
        drawVerticalGuide(c2.ctx, B.H_s_T, pad, c2.w, c2.h, hmin, hmax, "#2dd4bf", "H_s");

        // 12-site ED at T = 0.50 K (shows finite-size spikes!)
        plotLine(c2.ctx, B.fields_full_T, B.ed12_full_dMdH[1], pad, c2.w, c2.h, hmin, hmax, 0.0, ymaxChi, "rgba(56, 189, 248, 0.42)", 1.5, [3, 3]);
        // Dilute Bose at 0.50 K & 1.10 K inside valid window
        const hf = B.fields_full_T;
        const splitIdx = Math.max(0, hf.findIndex(h => h >= B.dilute_min_H_T - 1e-6));
        plotLine(c2.ctx, hf.slice(splitIdx), B.q2d_full_dMdH[0].slice(splitIdx), pad, c2.w, c2.h, hmin, hmax, 0.0, ymaxChi, "#38bdf8", 2.1);
        plotLine(c2.ctx, hf.slice(splitIdx), B.q2d_full_dMdH[1].slice(splitIdx), pad, c2.w, c2.h, hmin, hmax, 0.0, ymaxChi, "#fbbf24", 2.1);
        // SSE 288 curves + error bars at 0.25 K, 0.50 K, 1.10 K
        plotLine(c2.ctx, S.mh_fields_T, S.mh288_dMdH[0], pad, c2.w, c2.h, hmin, hmax, 0.0, ymaxChi, "#2dd4bf", 2.2);
        plotQmcSquares(c2.ctx, S.mh_fields_T, S.mh288_dMdH[0], S.mh288_dMdH_err[0], pad, c2.w, c2.h, hmin, hmax, 0.0, ymaxChi, "#2dd4bf", 3.2);
        plotQmcSquares(c2.ctx, S.mh_fields_T, S.mh288_dMdH[1], S.mh288_dMdH_err[1], pad, c2.w, c2.h, hmin, hmax, 0.0, ymaxChi, "#38bdf8", 3.5);
        plotQmcSquares(c2.ctx, S.mh_fields_T, S.mh288_dMdH[2], S.mh288_dMdH_err[2], pad, c2.w, c2.h, hmin, hmax, 0.0, ymaxChi, "#fbbf24", 3.5);
      } else if (probe === "nmr_t1") {
        document.getElementById("title-bec-probe").textContent = "³⁵Cl NMR relaxation log₁₀(1 / T₁ [s⁻¹]): SSE-MaxEnt QMC vs Bose-gas Raman";
        document.getElementById("desc-bec-probe").innerHTML = "Above <code>H_s = 5.93 T</code>, both the analytical dilute Bose-gas Raman integral (lines) and parameter-free <code>N = 72</code> SSE QMC Matsubara + Bryan SVD MaxEnt continuation (filled squares, <code>A_⊥∥ = 0.085 T/μ_B</code>) capture exponential Zeeman-gap activation <code>1/T₁ ∝ exp(−Δ(H)/k_B T)</code>; below <code>H_s</code>, 2D QMC avoids the mean-field 3D BEC divergence.";
        document.getElementById("leg-bec-probe").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>T = 0.50 K (■ SSE+MaxEnt · — Bose Raman)</span>
          <span><i class="sw" style="background:#fb7185"></i>T = 1.10 K (■ SSE+MaxEnt · — Bose Raman)</span>
          <span><i class="sw" style="background:#2dd4bf"></i>T = 0.16 K &amp; 0.65 K Bose References (dashed)</span>
        `;
        document.getElementById("meth-bec-probe").innerHTML = '<b>Model</b> YbCl₃ off-diagonal <code>³⁵Cl</code> hyperfine coupling (<code>0.085 T/μ_B</code>). <b>Method</b> continuous-time SSE Matsubara <code>χ(q, iΩ_m)</code> analytically continued via Bryan SVD MaxEnt vs quasi-2D Bose two-magnon Raman integral. <b>Status</b> MaxEnt solves the ill-posed inverse problem from QMC Matsubara data (static sum rule exact to <code>10⁻¹⁶</code>). <b>Code</b> <code>sse_qmc.continue_sse_dynamical_structure_factor, bec_qcp.Quasi2DMagnonBECModel</code>';

        const Mnmr = (isFull && B.full_map) ? B.full_map : B;
        drawAxes(c2.ctx, c2.w, c2.h, pad, hmin, 7.6, -3.5, 3.5, "Magnetic Field H ∥ a (T)", "log₁₀(1 / T₁ [s⁻¹])");
        if (isFull) drawVerticalGuide(c2.ctx, B.dilute_min_H_T, pad, c2.w, c2.h, hmin, 7.6, "#94a3b8", "0.65 H_s");
        drawVerticalGuide(c2.ctx, B.H_s_T, pad, c2.w, c2.h, hmin, 7.6, "#2dd4bf", "H_s");
        const clampLog = (arr) => arr.map(v => Math.max(-3.5, Math.min(3.5, Math.log10(Math.max(1e-4, v)))));
        // Reference Bose curves from 2D map (~0.16 K, ~0.50 K, ~0.65 K, 1.10 K)
        const i016 = nearestIdx(Mnmr.temperatures_K, 0.16);
        const i050 = nearestIdx(Mnmr.temperatures_K, 0.50);
        const i065 = nearestIdx(Mnmr.temperatures_K, 0.65);
        const i110 = nearestIdx(Mnmr.temperatures_K, 1.10);
        plotLine(c2.ctx, Mnmr.fields_T, clampLog(Mnmr.inv_T1[i016]), pad, c2.w, c2.h, hmin, 7.6, -3.5, 3.5, "rgba(45, 212, 191, 0.55)", 1.6, [4, 4]);
        plotLine(c2.ctx, Mnmr.fields_T, clampLog(Mnmr.inv_T1[i065]), pad, c2.w, c2.h, hmin, 7.6, -3.5, 3.5, "rgba(251, 191, 36, 0.55)", 1.6, [4, 4]);
        plotLine(c2.ctx, Mnmr.fields_T, clampLog(Mnmr.inv_T1[i050]), pad, c2.w, c2.h, hmin, 7.6, -3.5, 3.5, "#38bdf8", 2.3);
        plotLine(c2.ctx, Mnmr.fields_T, clampLog(Mnmr.inv_T1[i110]), pad, c2.w, c2.h, hmin, 7.6, -3.5, 3.5, "#fb7185", 2.3);
        // SSE + MaxEnt points at T = 0.50 K and T = 1.10 K
        const qmcLog05 = clampLog(S.sse_inv_T1_0p5K);
        const qmcLog11 = clampLog(S.sse_inv_T1_1p1K);
        plotLine(c2.ctx, S.nmr_fields_T, qmcLog05, pad, c2.w, c2.h, hmin, 7.6, -3.5, 3.5, "#38bdf8", 1.6, [2, 3]);
        plotLine(c2.ctx, S.nmr_fields_T, qmcLog11, pad, c2.w, c2.h, hmin, 7.6, -3.5, 3.5, "#fb7185", 1.6, [2, 3]);
        plotQmcSquares(c2.ctx, S.nmr_fields_T, qmcLog05, null, pad, c2.w, c2.h, hmin, 7.6, -3.5, 3.5, "#38bdf8", 3.8);
        plotQmcSquares(c2.ctx, S.nmr_fields_T, qmcLog11, null, pad, c2.w, c2.h, hmin, 7.6, -3.5, 3.5, "#fb7185", 3.8);
      } else {
        document.getElementById("title-bec-probe").textContent = "Exact magnon dispersion ω_±(q; H) [meV] above saturation along Γ → K → M → Γ";
        document.getElementById("desc-bec-probe").innerHTML = "Above <code>H_s</code> the polarized ground state <code>|↑↑…↑⟩</code> is an exact many-body eigenstate without quantum depletion; the 1-magnon gap at <code>Γ</code> is <code>Δ(H) = g_a μ_B (H − H_s)</code>, closing parabolically (<code>z = 2</code>) right at <code>H = H_s = 5.93 T</code>.";
        const keys = Object.keys(B.disp_by_H);
        const dCols = ["#38bdf8", "#2dd4bf", "#fb7185"];
        document.getElementById("leg-bec-probe").innerHTML = keys.map((hk, k) =>
          `<span><i class="sw" style="background:${dCols[k]}"></i>H = ${hk} (solid ω_− · dashed ω_+)</span>`
        ).join("");
        document.getElementById("meth-bec-probe").innerHTML = '<b>Model</b> YbCl₃ spin-1/2 honeycomb model for <code>H ≥ H_s</code>. <b>Method</b> exact 1-magnon block diagonalization above <code>|↑↑…↑⟩</code>. <b>Status</b> 100% exact for <code>H ≥ H_s</code>. <b>Code</b> <code>bec_qcp.Quasi2DMagnonBECModel.exact_high_field_magnon_dispersion_meV</code>';
        const nq = B.disp_by_H[keys[0]].acoustic_meV.length;
        const xs = Array.from({ length: nq }, (_, i) => i / (nq - 1));
        drawAxes(c2.ctx, c2.w, c2.h, pad, 0, 1, 0, 1.65, "BZ Path Γ (0) → K (0.33) → M (0.67) → Γ (1)", "Magnon Energy ħω (meV)");
        keys.forEach((hk, k) => {
          plotLine(c2.ctx, xs, B.disp_by_H[hk].acoustic_meV, pad, c2.w, c2.h, 0, 1, 0, 1.65, dCols[k], 2.4);
          plotLine(c2.ctx, xs, B.disp_by_H[hk].optical_meV, pad, c2.w, c2.h, 0, 1, 0, 1.65, dCols[k], 1.8, [4, 3]);
        });
      }
    }

    function renderTab2() {
      const B = DATA.bec;
      const S = DATA.sse;
      const leftMode = document.getElementById("sel-sse-left").value;
      const jpKey = document.getElementById("sel-sse-jperp").value;
      const hKey = document.getElementById("sel-sse-h").value;
      const rightMode = document.getElementById("sel-sse-right").value;
      const ST = S.stiffness_by_H[hKey];
      const JP = S.tn_q2d_by_jperp[jpKey];
      const B3 = S.sse_3d_benchmark;
      const pad = { l: 76, r: 22, t: 20, b: 46 };
      const tnHere = ST.tn_q2d_K[jpKey];

      document.getElementById("kpi-sse").innerHTML = `
        <div class="kpi"><div class="k">q2D T_N @ H = ${hKey} T (J_⊥/J=${jpKey})</div><div class="v">${tnHere.toFixed(3)} K (T_N(0) = ${JP.tn_K[0].toFixed(3)} K)</div></div>
        <div class="kpi"><div class="k">Strict 2D T_BKT @ H = ${hKey} T</div><div class="v">${ST.tbkt_288_K.toFixed(3)} K (J_⊥ = 0, L = 12)</div></div>
        <div class="kpi"><div class="k">Synthetic 3D QMC ↔ RPA Check (J_⊥/J=0.05)</div><div class="v">3D T_N(0) = ${B3.tn_3d_xy_K[0].toFixed(2)} K · RPA ${S.tn_q2d_by_jperp["0.05"].tn_K[0].toFixed(2)} K</div></div>
        <div class="kpi"><div class="k">N = 12 ED ↔ SSE &amp; MaxEnt</div><div class="v">|ΔM| = ${S.ed12_vs_sse12_max_M_diff_muB.toFixed(4)} μ_B · SR ${S.maxent_sum_rule_rel_err.toExponential(1)}</div></div>
      `;

      const expChk = document.getElementById("chk-exp-tab2");
      const isSynth3d = jpKey === "0.05";
      expChk.disabled = isSynth3d;
      expChk.parentElement.style.opacity = isSynth3d ? "0.45" : "1.0";
      const showExp2 = expChk.checked && !isSynth3d;
      const E = DATA.exp_matsumoto2024;

      // Left canvas: full (H, T) T_N vs T_BKT dome OR 2D rho_s(T) OR direct 3D winding crossing
      const c1 = setupCanvas("cv-sse-left");
      if (leftMode === "dome") {
        const show3d = isSynth3d;
        document.getElementById("title-sse-left").textContent = show3d
          ? "Synthetic 3D QMC ↔ 2D-worm-RPA benchmark (J_⊥/J = 0.05, not YbCl₃; YbCl₃ exp. hidden)"
          : `Full (H, T) phase diagram: q2D SSE QMC T_N(H) (${JP.label}), 2D T_BKT & YbCl₃ experiment`;
        document.getElementById("desc-sse-left").innerHTML = show3d
          ? "<b>Methodological cross-check (not YbCl₃ parameters)</b>: in real YbCl₃ (<code>J_⊥/J ~ 10⁻⁵–10⁻⁴</code>), <code>ξ_xy(T_N) ~ 100</code> lattice spacings exceeds tractable 3D QMC boxes. At synthetic <code>J_⊥/J = 0.05</code> (YbCl₃ experimental points hidden), direct 3D AA-stacked honeycomb SSE QMC winding crossings on <code>4³×2 = 128</code> vs <code>6³×2 = 432</code> spins (violet circles) validate 2D-worm-RPA <code>α_RPA z_⊥ J_⊥ χ_⊥²ᴰ(T_N) = 1</code> (amber squares, <code>α_RPA = 0.80</code>) within <code>1–2%</code> across <code>0–6.4 T</code>."
          : "Parameter-free Directed-Loop SSE QMC (amber <code>T_N(H)</code> with finite <code>T_N(0) ≈ 0.63 K</code> vs strict-2D teal <code>T_BKT(0) = 0</code>) quantitatively reproduces the experimental YbCl₃ <code>C/T</code> (<code>○</code>), <code>dM/dT</code> (<code>△</code>), and <code>dM/dH</code> (<code>□</code>) phase boundary across <code>0–5.93 T</code> [reproduced from Matsumoto <i>et al.</i>, <i>Nat. Phys.</i> <b>20</b>, 1131 (2024)]. Near <code>H_s</code>, Matsumoto <i>et al.</i> Eq. (3) dilute Bose <code>T_BEC</code> (coral solid) fits the QCP slope, whereas mean-field HFP (coral dashed) is ~1.9× lower due to lacking 2D quasi-condensate screening.";
        document.getElementById("leg-sse-left").innerHTML = `
          <span><i class="sw" style="background:#fbbf24"></i>q2D SSE QMC T_N(H)</span>
          ${show3d ? '<span><i class="sw" style="background:#a78bfa"></i>Direct 3D SSE QMC (N = 432)</span>' : ""}
          <span><i class="sw" style="background:#2dd4bf"></i>Strict 2D SSE T_BKT(H)</span>
          <span><i class="sw" style="background:#fb7185"></i>Dilute Bose Eq.(3) (solid) · HFP (dashed)</span>
          ${showExp2 ? '<span><b>○ △ □ ×</b> Exp. C/T, dM/dT, dM/dH, SRO (reproduced: Matsumoto et al. 2024)</span>' : ""}
        `;
        document.getElementById("meth-sse-left").innerHTML = '<b>Model</b> layered spin-1/2 honeycomb Heisenberg antiferromagnet across <code>0 ≤ H ≤ 6.4 T</code>. <b>Method</b> 2D SSE worm <code>χ_⊥²ᴰ(Q_AF, T, H)</code> + interlayer RPA, 2D winding <code>ρ_s</code>, direct 3D <code>N = 432</code> SSE winding crossing, and dilute Bose Eq. (3) vs HFP; experimental symbols reproduced from Y. Matsumoto <i>et al.</i>, <i>Nat. Phys.</i> <b>20</b>, 1131–1138 (2024) [<code>arXiv:2207.02329</code>]. <b>Code</b> <code>sse_qmc.estimate_quasi2d_neel_temperature, bec_qcp.Quasi2DMagnonBECModel</code>';

        const ymaxD = show3d ? 1.78 : 1.45;
        drawAxes(c1.ctx, c1.w, c1.h, pad, 0.0, 6.4, 0.0, ymaxD, "Magnetic Field H ∥ a (T)", "Transition Temperature T_N / T_BKT (K)");
        drawVerticalGuide(c1.ctx, B.dilute_min_H_T, pad, c1.w, c1.h, 0.0, 6.4, "#94a3b8", "0.65 H_s");
        drawVerticalGuide(c1.ctx, parseFloat(hKey), pad, c1.w, c1.h, 0.0, 6.4, "rgba(251, 191, 36, 0.55)", `H=${hKey}T`);

        // Mean-field HFP T_c(H) (faint coral dashed) & Matsumoto et al. Eq.(3) + Fig.3d T_BEC(H) (coral solid >= 0.65 H_s, dotted < 0.65 H_s)
        const hd = S.dome_fields_dense_T;
        const tcdHfp = (S.dome_tc_hfp_by_jperp || S.dome_tc_q2d_by_jperp)[jpKey];
        const tcdMat = S.dome_tc_matsumoto_by_jperp[jpKey];
        const spIdx = Math.max(0, hd.findIndex(h => h >= B.dilute_min_H_T - 1e-6));
        plotLine(c1.ctx, hd.slice(spIdx), tcdHfp.slice(spIdx), pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "rgba(251, 113, 133, 0.55)", 1.7, [5, 4]);
        plotLine(c1.ctx, hd.slice(0, spIdx + 1), tcdMat.slice(0, spIdx + 1), pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#fb7185", 1.7, [2, 4]);
        plotLine(c1.ctx, hd.slice(spIdx), tcdMat.slice(spIdx), pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#fb7185", 2.3);

        // Faint finite-size L=12 BKT crossing at H -> 0 for reference, then thermodynamic strict-2D T_BKT(H)
        plotLine(c1.ctx, S.bkt_fields_T, S.tbkt_288_fsize_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "rgba(45, 212, 191, 0.35)", 1.5, [3, 4]);
        plotLine(c1.ctx, S.bkt_fields_T, S.tbkt_288_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#2dd4bf", 2.4);
        plotOpenCircles(c1.ctx, S.bkt_fields_T, S.tbkt_288_K, 1, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#2dd4bf", 3.4);

        // Quasi-2D SSE QMC 3D T_N(H) dome + error bars
        plotLine(c1.ctx, S.bkt_fields_T, JP.tn_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#fbbf24", 2.7);
        plotQmcSquares(c1.ctx, S.bkt_fields_T, JP.tn_K, JP.tn_err_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#fbbf24", 3.9);

        // Direct 3D AA-stacked honeycomb SSE QMC benchmark points when J_perp/J == 0.05
        if (show3d) {
          plotQmcSquares(c1.ctx, B3.fields_T, B3.tn_3d_xy_K, B3.tn_3d_xy_err_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#a78bfa", 4.3);
          plotOpenCircles(c1.ctx, B3.fields_T, B3.tn_3d_xy_K, 1, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#ffffff", 5.2);
        }

        // Reproduced experimental YbCl3 anomalies (C/T, dM/dT, dM/dH, SRO) on top so symbols stay crisp
        if (showExp2) {
          plotExpMarkers(c1.ctx, E, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, true);
        }
      } else if (leftMode === "stiffness") {
        document.getElementById("title-sse-left").textContent = `2D winding-number spin stiffness ρ_s(T) at H = ${hKey} T (L = 6 vs L = 12)`;
        document.getElementById("desc-sse-left").innerHTML = "In strictly 2D (<code>J_⊥ = 0</code>), the easy-plane spin stiffness <code>ρ_s = ⟨J_x² + J_y²⟩ / (2 β A_2D)</code> jumps from the universal Nelson–Kosterlitz line <code>(2/π) k_B T_BKT</code> (amber dashed) to zero as <code>L → ∞</code>. At <code>H = 0</code> (<code>SU(2)</code>), finite-size stiffness shrinks logarithmically from <code>L = 6</code> to <code>L = 12</code> (<code>T_BKT(0) = 0</code>), whereas for <code>0 &lt; H &lt; H_s</code> <code>L = 6</code> and <code>L = 12</code> lock together below <code>T_BKT</code>.";
        document.getElementById("leg-sse-left").innerHTML = `
          <span><i class="sw" style="background:#2dd4bf"></i>12×12 (N = 288) SSE QMC ρ_s(T) [±1σ]</span>
          <span><i class="sw" style="background:#38bdf8"></i>6×6 (N = 72) SSE QMC ρ_s(T) [dashed]</span>
          <span><i class="sw" style="background:#fbbf24"></i>Universal BKT Line (2/π) k_B T (dashed)</span>
        `;
        document.getElementById("meth-sse-left").innerHTML = `<b>Model</b> 2D YbCl₃ honeycomb Heisenberg torus at <code>H = ${hKey} T</code>. <b>Method</b> Pollock–Ceperley worldline winding-number estimator in C++20 Directed-Loop SSE QMC. <b>Status</b> exact unbiased QMC with Jackknife error bars. <b>Code</b> <code>sse_qmc.run_sse_thermodynamics</code>`;

        const ts = S.bkt_temperatures_K;
        const ymaxR = Math.max(0.048, ...ST.rho72_meV, ...ST.rho288_meV, ...S.bkt_universal_line_meV) * 1.12;
        drawAxes(c1.ctx, c1.w, c1.h, pad, ts[0], ts[ts.length - 1], 0.0, ymaxR, "Temperature T (K)", "2D Spin Stiffness ρ_s (meV)");
        plotLine(c1.ctx, ts, S.bkt_universal_line_meV, pad, c1.w, c1.h, ts[0], ts[ts.length - 1], 0.0, ymaxR, "#fbbf24", 2.1, [5, 4]);
        plotLine(c1.ctx, ts, ST.rho72_meV, pad, c1.w, c1.h, ts[0], ts[ts.length - 1], 0.0, ymaxR, "#38bdf8", 2.0, [4, 3]);
        plotOpenCircles(c1.ctx, ts, ST.rho72_meV, 1, pad, c1.w, c1.h, ts[0], ts[ts.length - 1], 0.0, ymaxR, "#38bdf8", 3.3);
        plotLine(c1.ctx, ts, ST.rho288_meV, pad, c1.w, c1.h, ts[0], ts[ts.length - 1], 0.0, ymaxR, "#2dd4bf", 2.5);
        plotQmcSquares(c1.ctx, ts, ST.rho288_meV, ST.rho288_err_meV, pad, c1.w, c1.h, ts[0], ts[ts.length - 1], 0.0, ymaxR, "#2dd4bf", 3.6);
      } else {
        // Find nearest 3D benchmark field to hKey
        const hTarget = parseFloat(hKey);
        let bestH3 = B3.fields_T[0];
        for (const hf3 of B3.fields_T) {
          if (Math.abs(hf3 - hTarget) < Math.abs(bestH3 - hTarget)) bestH3 = hf3;
        }
        const k3 = bestH3.toFixed(2);
        const W3 = B3.winding_by_H[k3];
        const idx2d = S.bkt_fields_T.findIndex(v => Math.abs(v - bestH3) < 0.02);
        const tnRpa3 = idx2d >= 0 ? S.tn_q2d_by_jperp["0.05"].tn_K[idx2d] : 0.0;

        document.getElementById("title-sse-left").textContent = `Direct 3D stacked-honeycomb SSE QMC winding crossing ⟨W_xy²⟩(T) at H = ${k3} T (J_⊥/J = 0.05)`;
        document.getElementById("desc-sse-left").innerHTML = "At a 3D continuous Néel / magnon-BEC transition (dynamical exponent <code>z_eff = 1</code>, <code>ρ_s³ᴰ ~ ξ⁻¹</code>), the dimensionless Pollock–Ceperley winding variance <code>⟨W_xy²⟩ = β N ρ_xy / L²</code> is scale-invariant (<code>L⁰</code>), so <code>4×4×4×2</code> (<code>N = 128</code>) and <code>6×6×6×2</code> (<code>N = 432, 2⁴³²</code>) intersect sharply at <code>T_N³ᴰ</code>—agreeing within <code>~1–2%</code> with the 2D-worm-RPA prediction (violet guide).";
        document.getElementById("leg-sse-left").innerHTML = `
          <span><i class="sw" style="background:#2dd4bf"></i>6×6×6×2 (N = 432) 3D SSE ⟨W_xy²⟩ [±1σ]</span>
          <span><i class="sw" style="background:#38bdf8"></i>4×4×4×2 (N = 128) 3D SSE ⟨W_xy²⟩ [dashed]</span>
          <span><i class="sw" style="background:#fbbf24"></i>3D Crossing T_N = ${W3.tn_xy_K.toFixed(3)} K</span>
          <span><i class="sw" style="background:#a78bfa"></i>2D-Worm-RPA T_N = ${tnRpa3.toFixed(3)} K</span>
        `;
        document.getElementById("meth-sse-left").innerHTML = `<b>Model</b> 3D AA-stacked spin-1/2 honeycomb torus (<code>J = 0.421 meV, J_⊥/J = 0.05, H = ${k3} T ∥ a</code>). <b>Method</b> direct 3D C++20 Directed-Loop SSE QMC dimensionless winding crossing (<code>build_stacked_honeycomb_3d_graph</code>). <b>Status</b> exact 3D QMC on up to <code>N = 432</code> spins. <b>Code</b> <code>sse_qmc.estimate_3d_sse_winding_crossing</code>`;

        const t3 = W3.temperatures_K;
        const ymaxW = Math.max(0.25, ...W3.w2_xy_128, ...W3.w2_xy_432) * 1.15;
        drawAxes(c1.ctx, c1.w, c1.h, pad, t3[0], t3[t3.length - 1], 0.0, ymaxW, "Temperature T (K)", "3D Winding Variance ⟨W_x² + W_y²⟩");
        if (W3.crossed && W3.tn_xy_K > 0) {
          drawVerticalGuide(c1.ctx, W3.tn_xy_K, pad, c1.w, c1.h, t3[0], t3[t3.length - 1], "#fbbf24", `3D T_N=${W3.tn_xy_K.toFixed(2)}K`);
        }
        if (tnRpa3 > t3[0] && tnRpa3 < t3[t3.length - 1]) {
          drawVerticalGuide(c1.ctx, tnRpa3, pad, c1.w, c1.h, t3[0], t3[t3.length - 1], "#a78bfa", "");
        }
        plotLine(c1.ctx, t3, W3.w2_xy_128, pad, c1.w, c1.h, t3[0], t3[t3.length - 1], 0.0, ymaxW, "#38bdf8", 2.0, [4, 3]);
        plotOpenCircles(c1.ctx, t3, W3.w2_xy_128, 1, pad, c1.w, c1.h, t3[0], t3[t3.length - 1], 0.0, ymaxW, "#38bdf8", 3.4);
        plotLine(c1.ctx, t3, W3.w2_xy_432, pad, c1.w, c1.h, t3[0], t3[t3.length - 1], 0.0, ymaxW, "#2dd4bf", 2.6);
        plotQmcSquares(c1.ctx, t3, W3.w2_xy_432, W3.w2_xy_432_err, pad, c1.w, c1.h, t3[0], t3[t3.length - 1], 0.0, ymaxW, "#2dd4bf", 3.7);
      }

      // Right canvas: worm chi_perp(T) OR dM/dH(T) OR u(T) OR chi''(w)
      const c2 = setupCanvas("cv-sse-right");
      const ts = S.bkt_temperatures_K;
      if (rightMode === "worm_chi") {
        document.getElementById("title-sse-right").textContent = `Directed-Loop worm transverse staggered log₁₀ χ_⊥²ᴰ(T) at H = ${hKey} T (L = 6 vs 12)`;
        document.getElementById("desc-sse-right").innerHTML = "Exact <code>(m+1)</code>-gap Dirichlet worm Kubo transverse staggered susceptibility <code>χ_⊥²ᴰ(Q_AF, T, H)</code> perpendicular to <code>H ∥ a</code>: at high <code>T</code>, <code>6×6</code> (<code>N = 72</code>) and <code>12×12</code> (<code>N = 288</code>) collapse onto the thermodynamic curve; below <code>T_BKT</code>, algebraic quasi-order scales as <code>χ_⊥(L) ∝ L^{2−η(T)}</code>. 3D Néel / BEC order occurs where <code>χ_⊥²ᴰ(∞, T_N)</code> crosses the interlayer RPA threshold <code>1 / (α_RPA z_⊥ J_⊥)</code> (coral dashed).";
        document.getElementById("leg-sse-right").innerHTML = `
          <span><i class="sw" style="background:#2dd4bf"></i>12×12 (N = 288) Worm log₁₀ χ_⊥²ᴰ(T)</span>
          <span><i class="sw" style="background:#38bdf8"></i>6×6 (N = 72) Worm log₁₀ χ_⊥²ᴰ(T) [dashed]</span>
          <span><i class="sw" style="background:#fb7185"></i>RPA Threshold log₁₀[1/(α z_⊥ J_⊥)] (${JP.label})</span>
        `;
        document.getElementById("meth-sse-right").innerHTML = `<b>Model</b> 2D YbCl₃ honeycomb torus at <code>H = ${hKey} T ∥ a</code>. <b>Method</b> exact continuous-time <code>(m+1)</code>-gap Dirichlet circular-arc worm estimator during Directed-Loop SSE updates + Yasuda–Scalapino RPA threshold. <b>Status</b> unbiased exact QMC matching dense Lehmann ED. <b>Code</b> <code>sse_qmc.run_sse_thermodynamics, sse_qmc.estimate_quasi2d_neel_temperature</code>`;

        const l72 = ST.chi_perp72_per_meV.map(v => Math.log10(Math.max(1e-3, v)));
        const l288 = ST.chi_perp288_per_meV.map(v => Math.log10(Math.max(1e-3, v)));
        const l288Err = ST.chi_perp288_per_meV.map((v, i) => (ST.chi_perp288_err[i] / (Math.max(1e-4, v) * Math.LN10)));
        const lCrit = Math.log10(Math.max(1e-3, JP.chi_crit_per_meV));
        const yminL = Math.min(-0.1, ...l72, ...l288) - 0.15;
        const ymaxL = Math.max(lCrit + 0.25, ...l288) + 0.20;

        drawAxes(c2.ctx, c2.w, c2.h, pad, ts[0], ts[ts.length - 1], yminL, ymaxL, "Temperature T (K)", "log₁₀ χ_⊥²ᴰ(Q_AF) [meV⁻¹]");
        plotLine(c2.ctx, [ts[0], ts[ts.length - 1]], [lCrit, lCrit], pad, c2.w, c2.h, ts[0], ts[ts.length - 1], yminL, ymaxL, "#fb7185", 2.0, [5, 4]);
        if (tnHere >= ts[0] && tnHere <= ts[ts.length - 1]) {
          drawVerticalGuide(c2.ctx, tnHere, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], "#fbbf24", `T_N=${tnHere.toFixed(2)}K`);
        }
        plotLine(c2.ctx, ts, l72, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], yminL, ymaxL, "#38bdf8", 2.0, [4, 3]);
        plotOpenCircles(c2.ctx, ts, l72, 1, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], yminL, ymaxL, "#38bdf8", 3.3);
        plotLine(c2.ctx, ts, l288, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], yminL, ymaxL, "#2dd4bf", 2.6);
        plotQmcSquares(c2.ctx, ts, l288, l288Err, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], yminL, ymaxL, "#2dd4bf", 3.6);
      } else if (rightMode === "chi_t") {
        document.getElementById("title-sse-right").textContent = "Longitudinal susceptibility dM / dH(T) across the three quantum regimes (N = 288)";
        document.getElementById("desc-sse-right").innerHTML = "Contrasting temperature scans on the <code>12×12</code> (<code>N = 288</code>) torus: inside the condensed regime (<code>H = 3.60, 4.80 T &lt; H_s</code>) susceptibility saturates to a finite Goldstone / canted-AFM value; right at the QCP (<code>H = 5.93 T = H_s</code>) it grows critically down to the lowest temperatures; above saturation (<code>H = 6.40 T &gt; H_s</code>) it vanishes exponentially as <code>T → 0</code>.";
        document.getElementById("leg-sse-right").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>H = 3.60 T (&lt; H_s, AFM/BKT)</span>
          <span><i class="sw" style="background:#2dd4bf"></i>H = 4.80 T (&lt; H_s, BKT Superfluid)</span>
          <span><i class="sw" style="background:#fbbf24"></i>H = 5.93 T (= H_s, Quantum Critical)</span>
          <span><i class="sw" style="background:#fb7185"></i>H = 6.40 T (&gt; H_s, Gapped Polarized)</span>
        `;
        document.getElementById("meth-sse-right").innerHTML = '<b>Model</b> <code>12×12</code> (<code>N = 288</code>) YbCl₃ honeycomb torus. <b>Method</b> exact conserved-axis fluctuation estimator <code>β g_a² μ_B Var(M_∥)/N</code> in Directed-Loop SSE QMC. <b>Status</b> unbiased exact QMC with <code>±1σ</code> error bars. <b>Code</b> <code>sse_qmc.run_sse_thermodynamics</code>';

        const rKeys = ["3.60", "4.80", "5.93", "6.40"];
        const rCols = ["#38bdf8", "#2dd4bf", "#fbbf24", "#fb7185"];
        const allY = rKeys.flatMap(k => S.stiffness_by_H[k].dMdH288_muB_per_T);
        const ymaxC = Math.max(0.55, ...allY) * 1.14;
        drawAxes(c2.ctx, c2.w, c2.h, pad, ts[0], ts[ts.length - 1], 0.0, ymaxC, "Temperature T (K)", "Susceptibility dM / dH [μ_B / T]");
        rKeys.forEach((k, idx) => {
          const rec = S.stiffness_by_H[k];
          plotLine(c2.ctx, ts, rec.dMdH288_muB_per_T, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], 0.0, ymaxC, rCols[idx], k === hKey ? 3.0 : 2.1);
          plotQmcSquares(c2.ctx, ts, rec.dMdH288_muB_per_T, rec.dMdH288_err, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], 0.0, ymaxC, rCols[idx], 3.3);
        });
      } else if (rightMode === "energy_t") {
        document.getElementById("title-sse-right").textContent = `Internal energy per spin u(T) [meV] at H = ${hKey} T (N = 288 SSE QMC)`;
        document.getElementById("desc-sse-right").innerHTML = "In Directed-Loop SSE QMC, internal energy <code>u(T) = (C_tot − ⟨n⟩ / β) / N</code> is measured directly from the mean operator-string expansion order <code>⟨n⟩</code>, achieving sub-<code>10⁻⁴ meV</code> statistical precision on <code>N = 288</code> spins.";
        document.getElementById("leg-sse-right").innerHTML = `<span><i class="sw" style="background:#38bdf8"></i>N = 288 SSE QMC Internal Energy u(T) ± 1σ (@ H = ${hKey} T)</span>`;
        document.getElementById("meth-sse-right").innerHTML = `<b>Model</b> <code>12×12</code> (<code>N = 288</code>) YbCl₃ honeycomb torus at <code>H = ${hKey} T</code>. <b>Method</b> SSE operator-string expansion-order estimator. <b>Status</b> exact unbiased QMC. <b>Code</b> <code>sse_qmc.run_sse_thermodynamics</code>`;

        const us = ST.u288_meV;
        const umin = Math.min(...us), umax = Math.max(...us);
        const span = Math.max(0.015, umax - umin);
        drawAxes(c2.ctx, c2.w, c2.h, pad, ts[0], ts[ts.length - 1], umin - 0.12 * span, umax + 0.15 * span, "Temperature T (K)", "Internal Energy u(T) [meV / Yb]");
        plotLine(c2.ctx, ts, us, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], umin - 0.12 * span, umax + 0.15 * span, "#38bdf8", 2.5);
        plotQmcSquares(c2.ctx, ts, us, ST.u288_err_meV, pad, c2.w, c2.h, ts[0], ts[ts.length - 1], umin - 0.12 * span, umax + 0.15 * span, "#38bdf8", 3.7);
      } else {
        document.getElementById("title-sse-right").textContent = "BZ-averaged longitudinal spin spectrum χ''_∥(ω; T = 0.50 K) across H_s";
        document.getElementById("desc-sse-right").innerHTML = "Real-frequency longitudinal dissipative response <code>χ''_∥(ω)</code> reconstructed via Bryan SVD MaxEnt from <code>N = 72</code> SSE Matsubara data: low-frequency two-magnon spectral weight (which drives <code>³⁵Cl 1/T₁</code> as <code>ω → 0</code>) is strong inside the superfluid/critical regime (<code>H = 4.80, 5.93 T</code>) and becomes depleted at low <code>ω</code> in the gapped polarized state (<code>H = 6.55 T</code>).";
        document.getElementById("leg-sse-right").innerHTML = `
          <span><i class="sw" style="background:#2dd4bf"></i>H = 4.80 T (&lt; H_s, Gapless Superfluid)</span>
          <span><i class="sw" style="background:#fbbf24"></i>H = 5.93 T (= H_s, Critical Fan)</span>
          <span><i class="sw" style="background:#fb7185"></i>H = 6.55 T (&gt; H_s, Gapped Polarized)</span>
        `;
        document.getElementById("meth-sse-right").innerHTML = '<b>Model</b> <code>6×6</code> (<code>N = 72</code>) YbCl₃ honeycomb torus at <code>T = 0.50 K</code>. <b>Method</b> continuous-time SSE Matsubara <code>χ(q, iΩ_m)</code> (`12` frequencies) + Bryan SVD MaxEnt averaged over 6 BZ wavevector stars. <b>Status</b> causal positive-definite MaxEnt continuation. <b>Code</b> <code>sse_qmc.continue_sse_dynamical_structure_factor</code>';

        const ws = S.spec_omegas_meV;
        const s48 = S.chi_imag_0p5K_by_H["4.80"];
        const s59 = S.chi_imag_0p5K_by_H["5.93"];
        const s65 = S.chi_imag_0p5K_by_H["6.55"];
        const ymaxS = Math.max(0.05, ...s48, ...s59, ...s65) * 1.14;
        drawAxes(c2.ctx, c2.w, c2.h, pad, ws[0], ws[ws.length - 1], 0.0, ymaxS, "Frequency ħω (meV)", "BZ-Averaged χ''_∥(ω) [meV⁻¹]");
        plotLine(c2.ctx, ws, s48, pad, c2.w, c2.h, ws[0], ws[ws.length - 1], 0.0, ymaxS, "#2dd4bf", 2.5);
        plotLine(c2.ctx, ws, s59, pad, c2.w, c2.h, ws[0], ws[ws.length - 1], 0.0, ymaxS, "#fbbf24", 2.4);
        plotLine(c2.ctx, ws, s65, pad, c2.w, c2.h, ws[0], ws[ws.length - 1], 0.0, ymaxS, "#fb7185", 2.4, [5, 3]);
      }
    }

    function renderAll() {
      if (activeTab === 0) renderTab0();
      else if (activeTab === 1) renderTab1();
      else renderTab2();
    }

    window.addEventListener("resize", () => requestAnimationFrame(renderAll));
    window.addEventListener("DOMContentLoaded", renderAll);
  </script>
</body>
</html>
"""


def main() -> None:
    json_path = ROOT / "docs" / "ybcl3_saturation_qcp_results.json"
    html_path = ROOT / "docs" / "ybcl3_saturation_qcp_explorer.html"
    data_raw = json_path.read_text(encoding="utf-8").strip()
    json.loads(data_raw)
    html_out = HTML_TEMPLATE.replace("__DATA_JSON__", data_raw)
    html_path.write_text(html_out, encoding="utf-8")
    print(f"Wrote {html_path} ({html_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
