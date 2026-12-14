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
  <title>Equipoise — YbCl₃ Saturation Quantum Critical Point &amp; Sign-Free Directed-Loop SSE QMC</title>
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
        <a href="./haldane_tll_kondo_s2_explorer.html">1D chains &amp; impurity</a>
        <a href="./kondo_doniach_pam_explorer.html">Kondo lattice</a>
        <a href="./multilayer_hubbard_sc_explorer.html">Multilayer Hubbard</a>
        <a href="./fluctuation_sc_dmft_explorer.html">Fluctuation SC &amp; DMFT</a>
        <a href="./spectroscopy_arpes_rixs_explorer.html">Spectroscopy: ARPES, RIXS &amp; Raman</a>
        <a href="./quadrupolar_nqr_cef_explorer.html">Quadrupolar NQR, CEF &amp; Hyperfine</a>
        <a href="./finite_t_symmetry_crossover_explorer.html">Finite-T Solvers, Symmetry &amp; Crossover</a>
        <a href="./random_singlet_nmr_explorer.html">Disorder &amp; random singlets</a>
      </nav>
      <div class="eq-actions">
        <a href="https://github.com/northriv/equipoise" target="_blank" rel="noopener">GitHub Repository ↗</a>
        <button id="eq-theme-toggle" class="eq-theme-btn" onclick="toggleEquipoiseTheme()">☀ Light</button>
      </div>
    </div>

    <div class="eq-header">
      <h1>YbCl₃: Saturation Quantum Critical Point &amp; Sign-Free Directed-Loop SSE QMC</h1>
      <p>Field-induced magnon condensation at <code>H_s = 5.93 T</code> (<code>H ∥ a</code>) in the bipartite honeycomb Kramers-doublet antiferromagnet YbCl₃—cross-validating quasi-2D dilute T-matrix Bose-gas theory, 12-site exact diagonalization, and large-cluster (<code>N = 72</code> and <code>N = 288</code>, <code>2²⁸⁸</code> states) sign-problem-free Syljuåsen–Sandvik Directed-Loop SSE Quantum Monte Carlo across the entire <code>0–7.6 T</code> phase diagram.</p>
    </div>

    <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which panel</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method</th><th>Exact or approximate</th></tr>
          <tr><td>1 · heatmap &amp; T-matrix; 2 · solid/dotted Bose curves</td><td>YbCl₃ Kramers-doublet spin-1/2 honeycomb antiferromagnet (<code>J = 0.421 meV</code>, <code>g_a = 3.68</code>, weak interlayer <code>J_⊥/J = 2×10⁻⁵</code>)</td><td>Quasi-2D Hartree–Fock–Popov dilute magnon Bose gas with 2D Bethe–Salpeter ladder T-matrix renormalization (<code>Quasi2DMagnonBECModel</code>)</td><td>Approximate: quantitative in the dilute window <code>H ≥ 0.65 H_s ≈ 3.85 T</code> (drawn dotted below <code>3.85 T</code> where single-species dilute theory breaks down)</td></tr>
          <tr><td>2 · open circles in <code>M(H)</code> &amp; <code>dM/dH</code></td><td>Same 2D spin-1/2 honeycomb model on a <code>3×2</code> periodic cluster (<code>P = 12, 2¹² = 4,096</code> states)</td><td>Full-spectrum exact diagonalization across all conserved <code>S_tot^z</code> sectors (<code>exact_honeycomb_cluster_thermodynamics</code>)</td><td>Exact for the 12-site cluster; exhibits discrete finite-size magnetization steps at low <code>T</code></td></tr>
          <tr><td>1 · teal BKT diamonds; 2 · squares &amp; QMC NMR; 3 · both panels</td><td>Same 2D spin-1/2 honeycomb Heisenberg model in in-plane field <code>H ∥ a</code> on <code>6×6</code> (<code>N = 72, 2⁷²</code>) and <code>12×12</code> (<code>N = 288, 2²⁸⁸ ≈ 5×10⁸⁶</code>) periodic tori</td><td>Sign-problem-free C++20 Syljuåsen–Sandvik Directed-Loop <code>SSE QMC</code> (<code>run_sse_thermodynamics</code>: winding-number spin stiffness <code>ρ_s</code>, <code>M</code>, fluctuation <code>dM/dH</code>, and continuous-time Matsubara <code>χ(q, iΩ_m)</code> + Bryan SVD <code>MaxEnt</code> for <code>³⁵Cl 1/T₁</code>)</td><td>Statistically exact quantum Monte Carlo across all <code>(T, H)</code> with Jackknife <code>±1σ</code> error bars (eliminates 12-site steps and remains exact down to <code>H = 0</code>); real-frequency <code>1/T₁</code> uses MaxEnt analytic continuation</td></tr>
          <tr><td>2 · magnon dispersion</td><td>Same spin model above saturation (<code>H ≥ H_s</code>)</td><td>Exact 1-magnon eigenstates above the exact polarized vacuum <code>|↑↑…↑⟩</code></td><td>Exact for <code>H ≥ H_s</code></td></tr>
        </table>
        <details style="margin-top: 10px;">
          <summary style="cursor: pointer; font-size: 12.5px; color: var(--muted);">Numerical checks behind these panels</summary>
          <p style="font-size: 12.3px; color: var(--muted); margin: 8px 0 0;">
            (1) Dilute Bose potential satisfies Maxwell magnetocaloric consistency <code>|(∂M/∂T)_H − (∂S/∂H)_T| &lt; 2×10⁻¹¹ μ_B/K</code> and Mermin–Wagner <code>T_c(J_⊥ = 0) = 0</code>.
            (2) <code>audit_sse_sign_problem</code> automatically rotates <code>H ∥ a</code> onto the conserved <code>U(1)</code> worldline axis and applies bipartite honeycomb sublattice gauge signs so all SSE vertex weights are strictly non-negative across <code>0 ≤ H ≤ 7.6 T</code>.
            (3) On the <code>3×2</code> (<code>N = 12</code>) cluster, Directed-Loop SSE QMC agrees with full-spectrum ED within statistical error (<code>max |ΔM| &lt; 3×10⁻³ μ_B</code>).
            (4) Bryan SVD MaxEnt preserves the exact static susceptibility sum rule to machine precision (<code>~10⁻¹⁶</code>).
            Code: <code>equipoise.bec_qcp</code>, <code>equipoise.sse_qmc</code> (data generated by <code>examples/generate_ybcl3_qcp_explorer_data.py</code>).
          </p>
        </details>
      </div>
    </details>

    <div class="tabs">
      <button class="tab-btn active" onclick="setTab(0)">1. Near saturation: critical fan, q2D BEC dome &amp; 2D BKT crossover</button>
      <button class="tab-btn" onclick="setTab(1)">2. Magnetization M(H), dM/dH, magnon gap &amp; ³⁵Cl NMR 1/T₁ (SSE QMC vs ED vs Bose)</button>
      <button class="tab-btn" onclick="setTab(2)">3. Sign-free SSE QMC (N = 72–288): BKT spin stiffness ρ_s(T, H) &amp; full-field dome</button>
    </div>

    <!-- TAB 0: PHASE DIAGRAM NEAR SATURATION -->
    <div class="tab-pane active" id="pane-0">
      <div class="controls">
        <label>2D Phase-Diagram Observable:
          <select id="sel-bec-map" onchange="renderTab0()">
            <option value="C_over_T">Specific Heat C_mag(T, H) / T [J / (mol·K²)] (Quantum Critical Fan &amp; BEC Jump)</option>
            <option value="S_mol">Magnetic Entropy S_mag(T, H) [J / (mol·K)] (Ridge at (∂S/∂H)_T = 0)</option>
            <option value="dMdT">Magnetocaloric Derivative (∂M/∂T)_H ≡ (∂S/∂H)_T [μ_B / K]</option>
          </select>
        </label>
        <label style="cursor:pointer;">
          <input type="checkbox" id="chk-bkt-overlay" checked onchange="renderTab0()" />
          Overlay 2D SSE QMC T_BKT(H) (N = 288 winding crossing)
        </label>
      </div>
      <div class="kpi-row" id="kpi-bec"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-bec-map">YbCl₃ field–temperature map near saturation (H_s = 5.93 T)</h3>
          <p>Below <code>H_s = 5.93 T</code> (<code>H ∥ a</code>) magnons condense; above <code>H_s</code> the polarized vacuum is gapped. White curve: quasi-2D 3D BEC ordering dome <code>T_c(H)</code> stabilized by weak interlayer coupling <code>J_⊥/J = 2×10⁻⁵</code>. Teal diamonds: strictly 2D (<code>J_⊥ = 0</code>) <code>N = 288</code> SSE QMC Berezinskii–Kosterlitz–Thouless vortex-binding temperature <code>T_BKT(H)</code> where <code>ρ_s = (2/π) k_B T</code>. Amber dashed: magnetocaloric entropy ridge <code>(∂M/∂T)_H = 0</code>.</p>
          <canvas id="cv-bec-heatmap" width="580" height="340"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#ffffff;border:1px solid #64748b"></i>q2D 3D BEC T_c(H) (J_⊥/J = 2×10⁻⁵)</span>
            <span><i class="sw" style="background:#2dd4bf"></i>2D SSE QMC T_BKT(H) (N = 288, J_⊥ = 0)</span>
            <span><i class="sw" style="background:#fbbf24"></i>Entropy Ridge (∂M/∂T)_H = 0 (dashed)</span>
          </div>
          <div class="method"><b>Model</b> YbCl₃ spin-1/2 honeycomb antiferromagnet (<code>J = 0.421 meV, g_a = 3.68</code>). <b>Method</b> background &amp; white dome: dilute T-matrix Bose gas (<code>J_⊥/J = 2×10⁻⁵</code>); teal diamonds: C++20 sign-free Directed-Loop SSE QMC on <code>12×12</code> (<code>N = 288, J_⊥ = 0</code>). <b>Status</b> Bose map quantitative for <code>H ≥ 3.85 T</code>; SSE QMC unbiased for 2D layer. <b>Code</b> <code>bec_qcp.Quasi2DMagnonBECModel, sse_qmc.run_sse_thermodynamics</code></div>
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
            <option value="dome" selected>Full (H, T) Phase Boundary: 2D SSE QMC BKT Dome (L = 6, 12) vs Dilute Bose T_c(H)</option>
            <option value="stiffness">Winding-Number Spin Stiffness ρ_s(T) vs Universal BKT Line (2/π) k_B T at Selected H</option>
          </select>
        </label>
        <label>Selected Field H:
          <select id="sel-sse-h" onchange="renderTab2()">
            <option value="0.00">H = 0.00 T (SU(2) Isotropic · Mermin–Wagner T_BKT → 0)</option>
            <option value="0.90">H = 0.90 T (Spin-Flop Easy-Plane XY Onset)</option>
            <option value="1.80">H = 1.80 T (Peak 2D Field-Induced BKT Dome)</option>
            <option value="2.70">H = 2.70 T (Dense Canted Antiferromagnet)</option>
            <option value="3.60">H = 3.60 T (Edge of Dilute Window)</option>
            <option value="4.20">H = 4.20 T (Dilute Magnon Superfluid)</option>
            <option value="4.80" selected>H = 4.80 T (Near-Critical BKT Superfluid)</option>
            <option value="5.40">H = 5.40 T (Approaching Saturation QCP)</option>
            <option value="5.70">H = 5.70 T (Weak Stiffness Tail)</option>
            <option value="5.93">H = 5.93 T (Quantum Critical Point H = H_s)</option>
            <option value="6.40">H = 6.40 T (Gapped Polarized Vacuum H &gt; H_s)</option>
          </select>
        </label>
        <label>Right QMC Panel:
          <select id="sel-sse-right" onchange="renderTab2()">
            <option value="chi_t" selected>Longitudinal Susceptibility dM/dH(T) across H &lt; H_s, H = H_s &amp; H &gt; H_s (N = 288)</option>
            <option value="energy_t">Internal Energy per Spin u(T) [meV] with ±1σ Jackknife Error Bars (N = 288)</option>
            <option value="chi_imag_w">SSE-MaxEnt Dynamic Spin Spectrum χ''_∥(ω; T = 0.50 K) across H_s (N = 72)</option>
          </select>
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

    function renderTab0() {
      const B = DATA.bec;
      const S = DATA.sse;
      const obsKey = document.getElementById("sel-bec-map").value;
      const showBkt = document.getElementById("chk-bkt-overlay").checked;
      document.getElementById("kpi-bec").innerHTML = `
        <div class="kpi"><div class="k">Saturation QCP H_s (H ∥ a)</div><div class="v">${B.H_s_T.toFixed(3)} T</div></div>
        <div class="kpi"><div class="k">Yb³⁺ CEF Gap Δ₁ / g_a</div><div class="v">${B.cef_energies_meV[2].toFixed(2)} meV / ${B.g_in_plane.toFixed(2)}</div></div>
        <div class="kpi"><div class="k">SSE QMC Max Cluster</div><div class="v">12×12 (N = 288, 2²⁸⁸)</div></div>
        <div class="kpi"><div class="k">Maxwell |(∂M/∂T)−(∂S/∂H)|</div><div class="v">${B.maxwell_residual.toExponential(2)}</div></div>
      `;
      const pad = { l: 76, r: 22, t: 20, b: 46 };
      const c1 = setupCanvas("cv-bec-heatmap");
      const mat = B[obsKey];
      const nt = B.temperatures_K.length, nh = B.fields_T.length;
      const hmin = B.fields_T[0], hmax = B.fields_T[nh - 1];
      const tmin = B.temperatures_K[0], tmax = B.temperatures_K[nt - 1];
      let vmin = Infinity, vmax = -Infinity;
      for (let it = 0; it < nt; it++) for (let ih = 0; ih < nh; ih++) {
        let v = mat[it][ih];
        if (obsKey === "C_over_T") v = Math.min(v, 3.2);
        vmin = Math.min(vmin, v); vmax = Math.max(vmax, v);
      }
      const cw = (c1.w - pad.l - pad.r) / nh, ch = (c1.h - pad.t - pad.b) / nt;
      for (let it = 0; it < nt; it++) {
        for (let ih = 0; ih < nh; ih++) {
          let v = mat[it][ih];
          if (obsKey === "C_over_T") v = Math.min(v, 3.2);
          if (obsKey === "dMdT") {
            const lim = Math.max(Math.abs(vmin), Math.abs(vmax), 1e-6);
            const u = v / lim;
            const r = u > 0 ? Math.round(35 + 215 * u) : Math.round(35 * (1 + u));
            const b = u < 0 ? Math.round(35 + 215 * (-u)) : Math.round(35 * (1 - u));
            const g = Math.round(40 + 130 * (1 - Math.abs(u)));
            c1.ctx.fillStyle = `rgb(${r},${g},${b})`;
          } else {
            const u = Math.max(0, Math.min(1, (v - vmin) / Math.max(1e-9, vmax - vmin)));
            const r = Math.round(18 + 235 * Math.pow(u, 0.85));
            const g = Math.round(28 + 165 * Math.sin(Math.PI * Math.pow(u, 0.75)));
            const b = Math.round(65 + 175 * (1 - u));
            c1.ctx.fillStyle = `rgb(${r},${g},${b})`;
          }
          c1.ctx.fillRect(pad.l + ih * cw, pad.t + (nt - 1 - it) * ch, Math.ceil(cw), Math.ceil(ch));
        }
      }
      drawAxes(c1.ctx, c1.w, c1.h, pad, hmin, hmax, tmin, tmax, "Magnetic Field H ∥ a (T)", "Temperature T (K)");
      // Overlay q2D 3D BEC dome T_c(H)
      plotLine(c1.ctx, B.fields_T, B.Tc_dome_K.map(t => Math.max(tmin, Math.min(tmax, t))), pad, c1.w, c1.h, hmin, hmax, tmin, tmax, "#ffffff", 2.5);
      // Overlay Maxwell entropy ridge H_ridge(T)
      c1.ctx.save();
      c1.ctx.strokeStyle = "#fbbf24"; c1.ctx.lineWidth = 2.1; c1.ctx.setLineDash([5, 4]);
      c1.ctx.beginPath();
      for (let it = 0; it < nt; it++) {
        const px = xToPx(B.entropy_ridge_T[it], pad, c1.w, hmin, hmax);
        const py = yToPx(B.temperatures_K[it], pad, c1.h, tmin, tmax);
        if (it === 0) c1.ctx.moveTo(px, py); else c1.ctx.lineTo(px, py);
      }
      c1.ctx.stroke();
      c1.ctx.restore();

      // Overlay 2D SSE QMC T_BKT(H) diamonds for H in [hmin, hmax]
      if (showBkt) {
        const bktH = [], bktT = [];
        for (let i = 0; i < S.bkt_fields_T.length; i++) {
          if (S.bkt_fields_T[i] >= hmin - 1e-6 && S.bkt_fields_T[i] <= hmax + 1e-6 && S.tbkt_288_K[i] <= tmax) {
            bktH.push(S.bkt_fields_T[i]);
            bktT.push(Math.max(tmin, S.tbkt_288_K[i]));
          }
        }
        plotLine(c1.ctx, bktH, bktT, pad, c1.w, c1.h, hmin, hmax, tmin, tmax, "#2dd4bf", 2.2, [3, 3]);
        c1.ctx.save();
        for (let i = 0; i < bktH.length; i++) {
          const px = xToPx(bktH[i], pad, c1.w, hmin, hmax);
          const py = yToPx(bktT[i], pad, c1.h, tmin, tmax);
          c1.ctx.fillStyle = "#2dd4bf";
          c1.ctx.strokeStyle = "#0b1120";
          c1.ctx.lineWidth = 1.4;
          c1.ctx.beginPath();
          c1.ctx.moveTo(px, py - 5.2); c1.ctx.lineTo(px + 5.2, py);
          c1.ctx.lineTo(px, py + 5.2); c1.ctx.lineTo(px - 5.2, py);
          c1.ctx.closePath();
          c1.ctx.fill(); c1.ctx.stroke();
        }
        c1.ctx.restore();
      }

      // Right canvas: 2D Log T-matrix U_eff / U_bare
      const c2 = setupCanvas("cv-bec-tmatrix");
      drawAxes(c2.ctx, c2.w, c2.h, pad, hmin, hmax, 0.10, 0.45, "Magnetic Field H ∥ a (T)", "U_eff(T, H) / U_bare");
      const idxs = [0, 4, 10, nt - 1], cols = ["#38bdf8", "#2dd4bf", "#fbbf24", "#fb7185"];
      idxs.forEach((it, k) => plotLine(c2.ctx, B.fields_T, B.U_ratio[it], pad, c2.w, c2.h, hmin, hmax, 0.10, 0.45, cols[k], 2.4));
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

        drawAxes(c2.ctx, c2.w, c2.h, pad, 3.6, 7.6, -3.5, 3.5, "Magnetic Field H ∥ a (T)", "log₁₀(1 / T₁ [s⁻¹])");
        drawVerticalGuide(c2.ctx, B.H_s_T, pad, c2.w, c2.h, 3.6, 7.6, "#2dd4bf", "H_s");
        const clampLog = (arr) => arr.map(v => Math.max(-3.5, Math.min(3.5, Math.log10(Math.max(1e-4, v)))));
        // Reference Bose curves from 2D map: index 2 (~0.16 K), 9 (~0.51 K), 12 (~0.65 K), 21 (1.10 K)
        plotLine(c2.ctx, B.fields_T, clampLog(B.inv_T1[2]), pad, c2.w, c2.h, 3.6, 7.6, -3.5, 3.5, "rgba(45, 212, 191, 0.55)", 1.6, [4, 4]);
        plotLine(c2.ctx, B.fields_T, clampLog(B.inv_T1[12]), pad, c2.w, c2.h, 3.6, 7.6, -3.5, 3.5, "rgba(251, 191, 36, 0.55)", 1.6, [4, 4]);
        plotLine(c2.ctx, B.fields_T, clampLog(B.inv_T1[9]), pad, c2.w, c2.h, 3.6, 7.6, -3.5, 3.5, "#38bdf8", 2.3);
        plotLine(c2.ctx, B.fields_T, clampLog(B.inv_T1[21]), pad, c2.w, c2.h, 3.6, 7.6, -3.5, 3.5, "#fb7185", 2.3);
        // SSE + MaxEnt points at T = 0.50 K and T = 1.10 K
        const qmcLog05 = clampLog(S.sse_inv_T1_0p5K);
        const qmcLog11 = clampLog(S.sse_inv_T1_1p1K);
        plotLine(c2.ctx, S.nmr_fields_T, qmcLog05, pad, c2.w, c2.h, 3.6, 7.6, -3.5, 3.5, "#38bdf8", 1.6, [2, 3]);
        plotLine(c2.ctx, S.nmr_fields_T, qmcLog11, pad, c2.w, c2.h, 3.6, 7.6, -3.5, 3.5, "#fb7185", 1.6, [2, 3]);
        plotQmcSquares(c2.ctx, S.nmr_fields_T, qmcLog05, null, pad, c2.w, c2.h, 3.6, 7.6, -3.5, 3.5, "#38bdf8", 3.8);
        plotQmcSquares(c2.ctx, S.nmr_fields_T, qmcLog11, null, pad, c2.w, c2.h, 3.6, 7.6, -3.5, 3.5, "#fb7185", 3.8);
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
      const hKey = document.getElementById("sel-sse-h").value;
      const rightMode = document.getElementById("sel-sse-right").value;
      const ST = S.stiffness_by_H[hKey];
      const pad = { l: 76, r: 22, t: 20, b: 46 };

      document.getElementById("kpi-sse").innerHTML = `
        <div class="kpi"><div class="k">SSE Sign-Problem Audit</div><div class="v">Sign-Free (H ∥ a, ${S.backend})</div></div>
        <div class="kpi"><div class="k">N = 12 SSE ↔ Exact ED</div><div class="v">max |ΔM| = ${S.ed12_vs_sse12_max_M_diff_muB.toFixed(4)} μ_B</div></div>
        <div class="kpi"><div class="k">2D T_BKT @ H = ${hKey} T</div><div class="v">${ST.tbkt_288_K.toFixed(3)} K (L=12) · ${ST.tbkt_72_K.toFixed(3)} K (L=6)</div></div>
        <div class="kpi"><div class="k">MaxEnt Sum-Rule Residual</div><div class="v">${S.maxent_sum_rule_rel_err.toExponential(2)}</div></div>
      `;

      // Left canvas: BKT dome OR rho_s(T) at selected H
      const c1 = setupCanvas("cv-sse-left");
      if (leftMode === "dome") {
        document.getElementById("title-sse-left").textContent = "Full (H, T) phase diagram: non-monotonic 2D SSE QMC BKT dome vs dilute Bose gas";
        document.getElementById("desc-sse-left").innerHTML = "Single-species dilute Bose theories around <code>H_s</code> (coral &amp; violet) grow monotonically as <code>H → 0</code>. Exact lattice SSE QMC (<code>ρ_s = (2/π) k_B T</code> on <code>L = 6</code> and <code>L = 12</code>) recovers the true non-monotonic field-induced easy-plane XY BKT dome: turning on <code>H &gt; 0</code> flops spins into the easy plane and boosts <code>T_BKT</code>, while restoring isotropic <code>SU(2)</code> symmetry at <code>H = 0</code> suppresses <code>ρ_s(L)</code> logarithmically with <code>L</code> by Mermin–Wagner.";
        document.getElementById("leg-sse-left").innerHTML = `
          <span><i class="sw" style="background:#2dd4bf"></i>2D SSE QMC T_BKT(H) [12×12, N = 288]</span>
          <span><i class="sw" style="background:#38bdf8"></i>2D SSE QMC T_BKT(H) [6×6, N = 72, dashed]</span>
          <span><i class="sw" style="background:#fb7185"></i>q2D Bose-Gas 3D T_c(H) [J_⊥/J = 2×10⁻⁵]</span>
          <span><i class="sw" style="background:#a78bfa"></i>Dilute 2D Prokof’ev–Svistunov T_BKT (dotted)</span>
        `;
        document.getElementById("meth-sse-left").innerHTML = '<b>Model</b> 2D spin-1/2 honeycomb Heisenberg antiferromagnet across <code>0 ≤ H ≤ 6.4 T</code>. <b>Method</b> Pollock–Ceperley topological winding-number stiffness crossing <code>ρ_s(T_BKT) = (2/π) k_B T_BKT</code> on <code>N = 72</code> and <code>N = 288</code> tori vs dilute Bose formulas. <b>Status</b> SSE QMC is unbiased across all <code>H</code>; dilute formulas apply only for <code>H ≥ 3.85 T</code>. <b>Code</b> <code>sse_qmc.run_sse_thermodynamics</code>';

        const ymaxD = 1.35;
        drawAxes(c1.ctx, c1.w, c1.h, pad, 0.0, 6.4, 0.0, ymaxD, "Magnetic Field H ∥ a (T)", "Transition / Crossover Temperature (K)");
        drawVerticalGuide(c1.ctx, B.dilute_min_H_T, pad, c1.w, c1.h, 0.0, 6.4, "#94a3b8", "0.65 H_s");
        drawVerticalGuide(c1.ctx, parseFloat(hKey), pad, c1.w, c1.h, 0.0, 6.4, "#fbbf24", `H=${hKey}T`);

        // Prokof'ev-Svistunov dilute 2D BKT (clipped at ymaxD) & q2D 3D BEC T_c(H)
        plotLine(c1.ctx, S.dome_fields_dense_T, S.dome_tbkt_dilute_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#a78bfa", 1.9, [3, 4]);
        plotLine(c1.ctx, S.dome_fields_dense_T, S.dome_tc_q2d_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#fb7185", 2.2);
        // SSE QMC L=6 (N=72) and L=12 (N=288) BKT domes
        plotLine(c1.ctx, S.bkt_fields_T, S.tbkt_72_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#38bdf8", 2.0, [5, 3]);
        plotOpenCircles(c1.ctx, S.bkt_fields_T, S.tbkt_72_K, 1, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#38bdf8", 3.4);
        plotLine(c1.ctx, S.bkt_fields_T, S.tbkt_288_K, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#2dd4bf", 2.6);
        plotQmcSquares(c1.ctx, S.bkt_fields_T, S.tbkt_288_K, null, pad, c1.w, c1.h, 0.0, 6.4, 0.0, ymaxD, "#2dd4bf", 3.8);
      } else {
        document.getElementById("title-sse-left").textContent = `Topological winding-number spin stiffness ρ_s(T) at H = ${hKey} T (L = 6 vs L = 12)`;
        document.getElementById("desc-sse-left").innerHTML = "In 2D, the superfluid / easy-plane spin stiffness <code>ρ_s = ⟨J_x² + J_y²⟩ / (2 β A_2D)</code> jumps discontinuously from the universal Nelson–Kosterlitz value <code>(2/π) k_B T_BKT</code> (amber dashed line) to zero in the thermodynamic limit. Comparing <code>6×6</code> (<code>N = 72</code>) with <code>12×12</code> (<code>N = 288</code>) shows <code>L</code>-independent stiffness inside the BKT phase and steeper vortex-unbinding suppression above <code>T_BKT</code>.";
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
      }

      // Right canvas: dM/dH(T) across regimes OR u(T) at selected H OR chi''(w) across H_s
      const c2 = setupCanvas("cv-sse-right");
      const ts = S.bkt_temperatures_K;
      if (rightMode === "chi_t") {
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
