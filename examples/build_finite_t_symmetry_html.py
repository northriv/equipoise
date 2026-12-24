# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Builds `docs/finite_t_symmetry_crossover_explorer.html` from the certified solver output
in `docs/finite_t_symmetry_results.json`.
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
  <title>Equipoise — Finite-T Solver Audit (cTPQ / mTPQ / FTLM), Automatic Symmetry Reduction &amp; Quantum–Classical Crossover</title>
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
      line-height: 1.48;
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
    .eq-shell { max-width: 1260px; margin: 0 auto; padding: 18px 20px 40px; }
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
    .eq-header h1 { margin: 0 0 4px; font-size: 20px; font-weight: 700; letter-spacing: -0.01em; }
    .eq-header p { margin: 0; font-size: 12.8px; color: var(--muted); }
    .eq-spec-box {
      margin-bottom: 13px; border: 1px solid var(--border); border-radius: 10px;
      background: var(--card); overflow: hidden;
    }
    .eq-spec-box > summary {
      cursor: pointer; padding: 8px 14px; font-size: 12.6px; font-weight: 700;
      color: var(--fg); display: flex; flex-wrap: wrap; align-items: center;
      justify-content: space-between; gap: 8px; list-style: none;
    }
    .eq-spec-box > summary::-webkit-details-marker { display: none; }
    .eq-spec-box[open] > summary { border-bottom: 1px solid var(--border); }
    .eq-spec-badge {
      font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); color: var(--accent);
    }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .tab-btn {
      background: var(--card); color: var(--muted); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 13px; font-size: 12.8px; font-weight: 600; cursor: pointer;
    }
    .tab-btn:hover { color: var(--fg); border-color: var(--accent); }
    .tab-btn.active { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }
    .controls {
      display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin-bottom: 12px;
      padding: 10px 14px; background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    }
    .controls label { font-size: 12.5px; color: var(--muted); font-weight: 600; display: flex; align-items: center; gap: 7px; }
    .controls select {
      background: var(--card-2); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12.5px;
    }
    .kpi-row {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 10px; margin-bottom: 14px;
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
    .mtable td { color: var(--muted); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; font-size: 12.6px; }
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
        <a href="./ybcl3_saturation_qcp_explorer.html">YbCl₃ quantum critical point</a>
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
        <a href="./finite_t_symmetry_crossover_explorer.html" class="active">Methods: finite-T solvers &amp; symmetry</a>
        <a href="./verification_map.html">Methods: verification map</a>
      </nav>
      <div class="eq-actions">
        <a href="https://github.com/northriv/equipoise" target="_blank" rel="noopener">GitHub Repository ↗</a>
        <button id="eq-theme-toggle" class="eq-theme-btn" onclick="toggleEquipoiseTheme()">☀ Light</button>
      </div>
    </div>

    <div class="eq-header">
      <h1>Finite-Temperature Multi-Solver Audit (cTPQ / mTPQ / FTLM), Automatic Symmetry Reduction &amp; Quantum–Classical Crossover</h1>
      <p>Cross-checking five finite-temperature quantum algorithms when magnetization fails to commute with the Hamiltonian, discovering hidden continuous and coupled spin-space symmetries directly from exchange tensors, and contrasting quantum zero-point physics against classical O(3) thermal fluctuations.</p>
    </div>

    <!-- KNOWN-ERROR NOTE: remove here and in the builder once the data are recomputed (docs/audits/AUDIT_HANDOFF.md) -->
    <div class="eq-notice" role="note" style="margin-bottom:13px; padding:10px 14px; border:1px solid var(--border); border-left:4px solid var(--amber); border-radius:8px; background:var(--card-2); font-size:12.8px;">
      <p style="margin:0;"><b>Known errors (noted 24 December 2026).</b> Two purification curves in tab 1 and the classical specific heat in tab 3 are wrong.</p>
      <p style="margin:0; margin-top:6px;"><b>Tab 1, left panel.</b> The purification curve of the specific heat is wrong at low temperature because its bond dimension (20) is too small: it shows 3.52, 2.79 and 2.09 J/(mol·K) at 2.5, 4 and 6.5 K, where the exact values are 2.11, 2.25 and 1.96. Its internal energy is about 2 % too high at the same temperatures. The exact curve in the same panel is correct. The METTS points are averages over only 16 samples and have no error bars: they scatter around the exact curve by up to 39 % in the internal energy and 36 % in <code>χ_zz</code> (both at 40 K).</p>
      <p style="margin:0; margin-top:6px;"><b>Tab 3, right panel.</b> The classical specific-heat curves were computed on a <code>6×6</code> cluster that is open in one direction, although the quantum curves next to them are for periodic clusters. The panel does not say so.</p>
      <p style="margin:0; margin-top:6px;">For a periodic <code>6×6</code> triangular lattice, <code>C_v</code> is about 12 % higher than drawn at 5.5 K and above, 37 % higher at 2.5 K and 5 % lower at 1.25 K. For kagome the difference is 4 to 6 % at high temperature. The peak of 1.36 near 1.25 K quoted in the text is drawn as 1.31, and its height and position depend on the cluster size.</p>
      <p style="margin:0; margin-top:6px;">The contrast between the quantum and the classical curves does not change. The quantum curves and the magnetization curves of tab 3, and tab 2, are not affected. In the text of the magnetization panel, <code>m/m_sat = h/(9J)</code> should be <code>h/(4.5J)</code>; the drawn line is correct. The curves will be recomputed after the code is corrected (details: <a href="https://github.com/northriv/equipoise/blob/main/docs/audits/AUDIT_HANDOFF.md" target="_blank" rel="noopener" style="color:var(--accent)">audit record</a>, WP24 and WP29).</p>
    </div>

    <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which panel</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method</th><th>Exact or approximate</th></tr>
          <tr><td>1 · 5-solver audit &amp; <code>[H, M_z] ≠ 0</code> Kubo susceptibility</td><td><code>2×2</code> periodic <code>J-K-Γ</code> honeycomb torus in a tilted field <code>B = (0.45, −0.25, 0.30)</code> (<code>P = 8, 2⁸ = 256</code> states)</td><td>Unreduced <code>Exact Full 2⁸</code> vs Two-Krylov <code>FTLM</code>, Forward-Tangent Bessel–Chebyshev <code>cTPQ</code>, <code>Purification</code> MPS (<code>χ = 20</code>), and <code>METTS</code>; right panel runs <code>O(D)</code>-memory <code>cTPQ</code> vs <code>mTPQ</code> Legendre transform on an <code>N = 18</code> (<code>3×2</code>, <code>2¹⁸ = 262,144</code>) Kagome antiferromagnet</td><td><code>Exact Full</code> is exact; <code>FTLM</code> and <code>cTPQ/mTPQ</code> converge unbiasedly with random trace samples; <code>Purification</code> and <code>METTS</code> have bond-truncation / Markov-sampling variance</td></tr>
          <tr><td>2 · Automatic symmetry discovery &amp; irrep reduction</td><td>12-site <code>SU(2)</code> Heisenberg ring (<code>4,096</code>), 12-site <code>bernu_12</code> triangular XXZ (<code>4,096</code>), 10-site <code>[111]</code>-rotated ring (<code>1,024</code>), and <code>2×2</code> <code>J-K-Γ</code> torus (<code>256</code>)</td><td>Algebraic commutator SVD for continuous spin axes + spatial/spin-space automorphism discovery + Wigner–Eckart highest-weight &amp; Bloch character projection (<code>build_irrep_decomposition</code>, <code>SymmetryReducedSolver</code>)</td><td>Exact unitary block-diagonalization (off-block leakage <code>&lt; 10⁻¹⁴ meV</code>; reduced vs unreduced <code>S(q, ω; T)</code> agrees to <code>&lt; 10⁻¹³</code>)</td></tr>
          <tr><td>3 · Quantum <code>S = 1/2</code> vs Classical <code>O(3)</code> crossover</td><td>2D triangular (<code>bernu_12</code> quantum vs <code>6×6</code> classical) and kagome (<code>2×2</code> <code>N = 12</code> quantum vs <code>6×6</code> <code>N = 108</code> classical) Heisenberg antiferromagnets</td><td>Quantum <code>U(1)_Sz</code> ground-state ED &amp; <code>cTPQ</code> thermodynamics vs classical <code>O(3)</code> parallel-tempering spherical Heatbath + microcanonical Overrelaxation Monte Carlo</td><td>Quantum <code>T = 0</code> ED is exact on <code>bernu_12</code>; <code>cTPQ</code> and classical parallel-tempering MC carry statistical error bars on their respective finite clusters</td></tr>
        </table>
      </div>
    </details>

    <div class="tabs">
      <button class="tab-btn active" onclick="setTab(0)">1. 5-Solver Finite-T Audit, Non-Commuting Kubo χ(T) &amp; N = 18 cTPQ / mTPQ</button>
      <button class="tab-btn" onclick="setTab(1)">2. Automatic Symmetry Discovery &amp; Wigner–Eckart Irrep Reduction</button>
      <button class="tab-btn" onclick="setTab(2)">3. Quantum S = 1/2 vs Classical O(3) Frustrated Crossover</button>
    </div>

    <!-- TAB 0: FINITE-T SOLVERS -->
    <div class="tab-pane active" id="pane-0">
      <div class="controls">
        <label>5-Solver Benchmark Observable (P = 8 J-K-Γ + Tilted Field):
          <select id="sel-ft-obs" onchange="renderTab0()">
            <option value="chi" selected>Canonical Kubo χ_zz(T) vs Spurious Equal-Time Curie Variance ([H, M_z] ≠ 0)</option>
            <option value="cv">Molar Specific Heat C_v(T) [J/(mol·K)] across 5 Independent Solvers</option>
            <option value="u">Internal Energy per Site u(T) [meV] across 5 Independent Solvers</option>
          </select>
        </label>
        <label>N = 18 (2¹⁸) Kagome cTPQ vs mTPQ Metric:
          <select id="sel-kag18-obs" onchange="renderTab0()">
            <option value="cv" selected>Specific Heat C_v(T) [J/(mol·K)] (±1σ cTPQ Band vs mTPQ Legendre)</option>
            <option value="s">Thermal Entropy Release S(T) [J/(mol·K)]</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab0"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-ft-left">Canonical Kubo χ_zz(T) vs naive Curie variance when [H, M_z] ≠ 0</h3>
          <p id="desc-ft-left"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The purification curves of the specific heat and the internal energy are wrong at 6.5 K and below; see the note at the top of the page.</p>
          <canvas id="cv-ft-p8" width="580" height="320"></canvas>
          <div class="legend" id="leg-ft-left"></div>
          <div class="method"><b>Model</b> <code>2×2</code> periodic <code>J-K-Γ</code> honeycomb torus in tilted field <code>B = (0.45, −0.25, 0.30)</code> (<code>P = 8</code>). <b>Method</b> <code>Exact Full 2⁸</code> vs Two-Krylov <code>FTLM</code>, Forward-Tangent Bessel–Chebyshev <code>cTPQ</code>, <code>Purification</code>, and <code>METTS</code>. <b>Status</b> 5-way cross-validation. <b>Code</b> <code>compare_finite_t_solvers</code></div>
        </div>
        <div class="card">
          <h3 id="title-ft-right">Large-cluster O(D)-memory cTPQ vs mTPQ on 3×2 Kagome (N = 18, dim = 262,144)</h3>
          <p>Without storing any <code>D × D</code> matrix, Canonical Thermal Pure Quantum states (<code>cTPQ</code>, shaded <code>±1σ</code> sample band) and the Legendre-transformed Microcanonical TPQ trajectory (<code>mTPQ</code>, amber dashed) agree quantitatively across the frustrated Kagome temperature scale.</p>
          <canvas id="cv-ft-kag18" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Bessel–Chebyshev cTPQ (±1σ sample band)</span>
            <span><i class="sw" style="background:#fbbf24"></i>Microcanonical mTPQ (Legendre Transform, dashed)</span>
          </div>
          <div class="method"><b>Model</b> <code>3×2</code> periodic spin-1/2 Kagome Heisenberg antiferromagnet (<code>N = 18, J = 1.5 meV, dim = 2¹⁸ = 262,144</code>). <b>Method</b> full-Hilbert-space <code>O(D)</code>-memory Bessel–Chebyshev <code>cTPQ</code> vs microcanonical <code>mTPQ</code> Legendre transform (<code>4</code> Haar random vectors). <b>Status</b> stochastic trace estimator with certified sample error bars. <b>Code</b> <code>tpq.run_tpq_thermodynamics</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 1: AUTOMATIC SYMMETRY REDUCTION -->
    <div class="tab-pane" id="pane-1">
      <div class="controls">
        <label>Inspected Hamiltonian &amp; Discovered Symmetry Group:
          <select id="sel-sym-model" onchange="renderTab1()">
            <option value="su2_ring12" selected>12-Site Isotropic Heisenberg Ring (Auto-Detected SU(2) × T₁₂ × D₂)</option>
            <option value="u1_tri12">12-Site Triangular bernu_12 XXZ (Auto-Detected U(1)_Sz × T × D₆)</option>
            <option value="tilted_u1_10">10-Site [111]-Rotated Exchange Ring (Hidden Tilted U(1)_n̂ × T₁₀)</option>
            <option value="ssg_jkg8">8-Site 2×2 J-K-Γ Honeycomb Torus (Coupled Spin-Space Group, No U(1))</option>
          </select>
        </label>
        <label>Right dynamics check:
          <select id="sel-sym-dyn" onchange="renderTab1()">
            <option value="ssg_jkg8" selected>2×2 J-K-Γ Spin-Space Irreps vs Unreduced 2⁸ S_tot(q = M, ω; T = 10 K)</option>
            <option value="su2_ring8">8-Site SU(2) Ring Wigner–Eckart vs Unreduced 2⁸ S_tot(q = π, ω; T = 10 K)</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab1"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-sym-left">Sorted irreducible block dimensions d_λ vs unreduced Hilbert space 2^P</h3>
          <p id="desc-sym-left"></p>
          <canvas id="cv-sym-blocks" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Sorted Irrep Block Dimensions d_λ (Largest → Smallest)</span>
            <span><i class="sw" style="background:#fb7185"></i>Largest Reduced Block max_λ d_λ (horizontal line)</span>
          </div>
          <div class="method" id="meth-sym-left"></div>
        </div>
        <div class="card">
          <h3 id="title-sym-right">Selection-rule dynamical structure factor S_tot(q, ω; T) vs unreduced 2⁸</h3>
          <p id="desc-sym-right"></p>
          <canvas id="cv-sym-dyn" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Symmetry-Reduced Irrep Selection-Rule S_tot(q, ω) (solid)</span>
            <span><i class="sw" style="background:#fbbf24"></i>Unreduced Full-2⁸ Reference S_tot(q, ω) (dots)</span>
          </div>
          <div class="method"><b>Model</b> 8-spin periodic cluster at <code>T = 10 K</code> (<code>η = 0.28 meV</code>). <b>Method</b> Wigner–Eckart / Bloch selection-rule <code>SymmetryReducedSolver</code> vs unreduced full-space <code>256×256</code> Lehmann dynamics. <b>Status</b> exact unitary equivalence. <b>Code</b> <code>symmetry.verify_symmetry_reduction_against_unreduced</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 2: QUANTUM VS CLASSICAL CROSSOVER -->
    <div class="tab-pane" id="pane-2">
      <div class="controls">
        <label>Right Specific-Heat Frustrated Lattice:
          <select id="sel-qc-lat" onchange="renderTab2()">
            <option value="kagome" selected>2D Kagome Antiferromagnet (Quantum S=1/2 Singlet Shoulder vs Classical 11/12 Weathervane Limit)</option>
            <option value="triangular">2D Triangular Antiferromagnet (Quantum S=1/2 Third-Law C_v → 0 vs Classical Equipartition → 1)</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab2"></div>
      <div class="grid-2">
        <div class="card">
          <h3>Triangular 1/3 (uud) magnetization plateau: quantum zero-point vs classical order-by-disorder</h3>
          <p>At <code>T = 0</code>, classical <code>O(3)</code> coplanar spin configurations are continuously degenerate at every field, giving a featureless straight line <code>m/m_sat = h/(9J)</code> (dashed gray). Quantum <code>S = 1/2</code> zero-point fluctuations stabilize a wide <code>m/m_sat = 1/3</code> up-up-down plateau even at <code>T = 0</code> (cyan), whereas classical spins require finite thermal entropy (coral, <code>T = 0.18 K</code>) to select the collinear state before melting at higher temperature (<code>T = 2.0 K</code>).</p>
          <canvas id="cv-qc-plat" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Quantum S = 1/2 T = 0 (bernu_12 Exact U(1)_Sz)</span>
            <span><i class="sw" style="background:#94a3b8"></i>Classical O(3) Exact T = 0 Linear Curve (dashed)</span>
            <span><i class="sw" style="background:#fb7185"></i>Classical O(3) MC Low-T Order-by-Disorder (T = 0.18 K)</span>
            <span><i class="sw" style="background:#fbbf24"></i>Classical O(3) MC Melted Regime (T = 2.0 K, dotted)</span>
          </div>
          <div class="method"><b>Model</b> isotropic 2D triangular Heisenberg antiferromagnet (<code>J = 1.0 meV</code>). <b>Method</b> exact <code>U(1)_Sz</code> convex-hull ED (<code>bernu_12</code>) vs <code>6×6</code> parallel-tempering spherical Heatbath + Overrelaxation MC. <b>Status</b> exact on 12-site quantum cluster; stochastic MC on 36-site classical torus. <b>Code</b> <code>classical_mc.compare_quantum_and_classical_plateaus</code></div>
        </div>
        <div class="card">
          <h3 id="title-qc-cv">Specific heat per spin C_v(T) / R: quantum Third Law vs classical zero-mode equipartition</h3>
          <p id="desc-qc-cv"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The classical curves contain a known error; see the note at the top of the page.</p>
          <canvas id="cv-qc-cv" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Quantum S = 1/2 cTPQ: C_v(T) / R (→ 0 as T → 0)</span>
            <span><i class="sw" style="background:#fb7185"></i>Classical O(3) Parallel-Tempering MC: C_v(T) / k_B</span>
            <span><i class="sw" style="background:#fbbf24"></i>Classical Low-T Asymptote (1.00 Triangular / 11/12 ≈ 0.917 Kagome, dashed)</span>
          </div>
          <div class="method" id="meth-qc-cv"></div>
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
      const h = Math.max(220, Math.round(rect.height || 320));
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
      for (let i = 0; i <= 4; i++) {
        const y = pad.t + (h - pad.t - pad.b) * (i / 4);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        const val = ymax - (ymax - ymin) * (i / 4);
        ctx.textAlign = "right";
        const txt = (Math.abs(val) >= 10) ? val.toFixed(1) : ((Math.abs(val) < 1e-2 && val !== 0) ? val.toExponential(1) : val.toFixed(3));
        ctx.fillText(txt, pad.l - 8, y + 4.5);
      }
      for (let i = 0; i <= 4; i++) {
        const x = pad.l + (w - pad.l - pad.r) * (i / 4);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
        const val = xmin + (xmax - xmin) * (i / 4);
        ctx.textAlign = "center";
        ctx.fillText(Math.abs(xmax - xmin) >= 25 ? val.toFixed(0) : val.toFixed(2), x, h - pad.b + 19);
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

    function plotLine(ctx, xs, ys, pad, w, h, xmin, xmax, ymin, ymax, color, lw, dash) {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw || 2.2;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = pad.l + ((xs[i] - xmin) / Math.max(1e-12, xmax - xmin)) * (w - pad.l - pad.r);
        const cy = Math.max(ymin, Math.min(ymax, ys[i]));
        const py = pad.t + ((ymax - cy) / Math.max(1e-12, ymax - ymin)) * (h - pad.t - pad.b);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    function plotBand(ctx, xs, yMean, yErr, pad, w, h, xmin, xmax, ymin, ymax, fillStyle) {
      ctx.fillStyle = fillStyle;
      ctx.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = pad.l + ((xs[i] - xmin) / (xmax - xmin)) * (w - pad.l - pad.r);
        const hi = Math.max(ymin, Math.min(ymax, yMean[i] + yErr[i]));
        const py = pad.t + ((ymax - hi) / (ymax - ymin)) * (h - pad.t - pad.b);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      for (let i = xs.length - 1; i >= 0; i--) {
        const px = pad.l + ((xs[i] - xmin) / (xmax - xmin)) * (w - pad.l - pad.r);
        const lo = Math.max(ymin, Math.min(ymax, yMean[i] - yErr[i]));
        const py = pad.t + ((ymax - lo) / (ymax - ymin)) * (h - pad.t - pad.b);
        ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
    }

    function renderTab0() {
      const obs = document.getElementById("sel-ft-obs").value;
      const kObs = document.getElementById("sel-kag18-obs").value;
      const B8 = DATA.tab1.p8_benchmark;
      const K18 = DATA.tab1.kagome18_tpq;
      const S = B8.solvers;
      const ts8 = B8.temperatures_K;

      const curieRatio = B8.naive_curie_chi_zz_emu_mol[0] / Math.max(1e-9, S.exact_full.chi_zz_kubo_emu_mol[0]);
      document.getElementById("kpi-tab0").innerHTML = `
        <div class="kpi"><div class="k">cTPQ vs Exact Energy Diff</div><div class="v">${S.tpq.max_energy_diff_meV.toFixed(4)} meV</div></div>
        <div class="kpi"><div class="k">cTPQ vs Exact Kubo χ_zz</div><div class="v">${S.tpq.max_chi_diff_emu_mol.toExponential(2)} emu/mol</div></div>
        <div class="kpi"><div class="k">Naive Curie Error @ 2.5 K</div><div class="v">${curieRatio.toFixed(2)}× Kubo ([H, M_z] ≠ 0)</div></div>
        <div class="kpi"><div class="k">N = 18 cTPQ ↔ mTPQ Legendre</div><div class="v">${K18.legendre_max_du_meV.toExponential(1)} meV (${K18.elapsed_s}s)</div></div>
      `;

      // Left canvas: 5-solver comparison
      const c1 = setupCanvas("cv-ft-p8");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      if (obs === "chi") {
        document.getElementById("title-ft-left").textContent = "Canonical Kubo χ_zz(T) vs spurious Curie fluctuation estimator ([H, M_z] ≠ 0)";
        document.getElementById("desc-ft-left").innerHTML = "Because anisotropic Kitaev–Γ interactions and a tilted field break <code>[H, M_z] = 0</code>, the ground state has quantum Van Vleck susceptibility rather than a conserved magnetic moment. Forward-tangent <code>cTPQ</code> and two-Krylov <code>FTLM</code> track exact Kubo <code>χ_zz(T)</code>, whereas the naive equal-time variance <code>β(⟨M_z²⟩ − ⟨M_z⟩²)</code> (coral dashed) diverges spuriously at low <code>T</code>.";
        document.getElementById("leg-ft-left").innerHTML = `
          <span><i class="sw" style="background:#e2e8f0"></i>Exact Full 2⁸ Kubo χ_zz</span>
          <span><i class="sw" style="background:#38bdf8"></i>Forward-Tangent cTPQ</span>
          <span><i class="sw" style="background:#2dd4bf"></i>Two-Krylov FTLM</span>
          <span><i class="sw" style="background:#fbbf24"></i>Purification MPS</span>
          <span><i class="sw" style="background:#fb7185"></i>Naive Equal-Time β·Var(M_z) (spurious, dashed)</span>
        `;
        const ymax1 = Math.max(...S.exact_full.chi_zz_kubo_emu_mol, ...B8.naive_curie_chi_zz_emu_mol) * 1.12;
        drawAxes(c1.ctx, c1.w, c1.h, pad1, ts8[0], ts8[ts8.length - 1], 0, ymax1, "Temperature T (K)", "Susceptibility χ_zz [emu/mol]");
        plotLine(c1.ctx, ts8, B8.naive_curie_chi_zz_emu_mol, pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], 0, ymax1, "#fb7185", 2.1, [5, 4]);
        plotLine(c1.ctx, ts8, S.exact_full.chi_zz_kubo_emu_mol, pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], 0, ymax1, cssVar("--fg"), 2.6);
        plotLine(c1.ctx, ts8, S.ftlm.chi_zz_kubo_emu_mol, pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], 0, ymax1, "#2dd4bf", 2.0);
        plotLine(c1.ctx, ts8, S.purification.chi_zz_kubo_emu_mol, pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], 0, ymax1, "#fbbf24", 1.8, [3, 3]);
        plotLine(c1.ctx, ts8, S.tpq.chi_zz_kubo_emu_mol, pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], 0, ymax1, "#38bdf8", 2.2);
      } else {
        const fld = obs === "cv" ? "cv_J_mol_K" : "u_meV";
        const ylab = obs === "cv" ? "Specific Heat C_v [J/(mol·K)]" : "Internal Energy u(T) [meV/site]";
        document.getElementById("title-ft-left").textContent = `5-way finite-temperature solver agreement: ${ylab}`;
        document.getElementById("desc-ft-left").innerHTML = "All five independent quantum thermal algorithms—full dense diagonalization, deflated Krylov <code>FTLM</code>, Bessel–Chebyshev <code>cTPQ</code>, ancilla <code>Purification</code> MPS, and minimally entangled typical thermal states (<code>METTS</code>)—converge onto the same thermodynamic trajectory.";
        document.getElementById("leg-ft-left").innerHTML = `
          <span><i class="sw" style="background:#e2e8f0"></i>Exact Full 2⁸</span>
          <span><i class="sw" style="background:#38bdf8"></i>cTPQ</span>
          <span><i class="sw" style="background:#2dd4bf"></i>FTLM</span>
          <span><i class="sw" style="background:#fbbf24"></i>Purification</span>
          <span><i class="sw" style="background:#a78bfa"></i>METTS (dashed)</span>
        `;
        const allY = [...S.exact_full[fld], ...S.tpq[fld], ...S.ftlm[fld], ...S.purification[fld], ...S.metts[fld]];
        const ymin1 = obs === "cv" ? 0 : Math.min(...allY) * 1.08;
        const ymax1 = obs === "cv" ? Math.max(...allY) * 1.14 : Math.max(...allY) + 0.08 * (Math.max(...allY) - ymin1);
        drawAxes(c1.ctx, c1.w, c1.h, pad1, ts8[0], ts8[ts8.length - 1], ymin1, ymax1, "Temperature T (K)", ylab);
        plotLine(c1.ctx, ts8, S.exact_full[fld], pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], ymin1, ymax1, cssVar("--fg"), 2.6);
        plotLine(c1.ctx, ts8, S.ftlm[fld], pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], ymin1, ymax1, "#2dd4bf", 2.0);
        plotLine(c1.ctx, ts8, S.purification[fld], pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], ymin1, ymax1, "#fbbf24", 1.9);
        plotLine(c1.ctx, ts8, S.metts[fld], pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], ymin1, ymax1, "#a78bfa", 1.9, [4, 3]);
        plotLine(c1.ctx, ts8, S.tpq[fld], pad1, c1.w, c1.h, ts8[0], ts8[ts8.length - 1], ymin1, ymax1, "#38bdf8", 2.2);
      }

      // Right canvas: N = 18 Kagome cTPQ vs mTPQ
      const c2 = setupCanvas("cv-ft-kag18");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      const ts18 = K18.temperatures_K;
      if (kObs === "cv") {
        const ymax2 = Math.max(...K18.ctpq_cv, ...K18.mtpq_cv) * 1.16;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, ts18[0], ts18[ts18.length - 1], 0, ymax2, "Temperature T (K)", "Kagome Specific Heat C_v [J/(mol·K)]");
        plotBand(c2.ctx, ts18, K18.ctpq_cv, K18.ctpq_cv_err, pad2, c2.w, c2.h, ts18[0], ts18[ts18.length - 1], 0, ymax2, "rgba(56, 189, 248, 0.22)");
        plotLine(c2.ctx, ts18, K18.ctpq_cv, pad2, c2.w, c2.h, ts18[0], ts18[ts18.length - 1], 0, ymax2, "#38bdf8", 2.5);
        plotLine(c2.ctx, ts18, K18.mtpq_cv, pad2, c2.w, c2.h, ts18[0], ts18[ts18.length - 1], 0, ymax2, "#fbbf24", 2.2, [5, 3]);
      } else {
        const ymax2 = Math.max(...K18.ctpq_s, ...K18.mtpq_s) * 1.12;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, ts18[0], ts18[ts18.length - 1], 0, ymax2, "Temperature T (K)", "Kagome Thermal Entropy S(T) [J/(mol·K)]");
        plotLine(c2.ctx, ts18, K18.ctpq_s, pad2, c2.w, c2.h, ts18[0], ts18[ts18.length - 1], 0, ymax2, "#38bdf8", 2.5);
        plotLine(c2.ctx, ts18, K18.mtpq_s, pad2, c2.w, c2.h, ts18[0], ts18[ts18.length - 1], 0, ymax2, "#fbbf24", 2.2, [5, 3]);
      }
    }

    function renderTab1() {
      const mKey = document.getElementById("sel-sym-model").value;
      const dKey = document.getElementById("sel-sym-dyn").value;
      const M = DATA.tab2.models[mKey];
      const D = DATA.tab2.dynamics_checks[dKey];

      const axTxt = M.conserved_axis ? `[${M.conserved_axis.map(v => v.toFixed(2)).join(", ")}]` : (M.continuous_symmetry === "su2" ? "Full SU(2)" : "None (Spin-Space)");
      document.getElementById("kpi-tab1").innerHTML = `
        <div class="kpi"><div class="k">Dimension Compression R_dim</div><div class="v">${M.reduction_ratio.toFixed(1)}× (${M.original_dim} → ${M.largest_block})</div></div>
        <div class="kpi"><div class="k">Irrep Blocks / Spin Axis</div><div class="v">${M.num_blocks} blocks · ${axTxt}</div></div>
        <div class="kpi"><div class="k">Off-Block Leakage ||P_λ H P_μ||</div><div class="v">${M.max_leakage_meV.toExponential(1)} meV</div></div>
        <div class="kpi"><div class="k">Reduced ↔ Unreduced S(q, ω)</div><div class="v">${D.max_abs_diff.toExponential(2)} max |ΔS|</div></div>
      `;

      document.getElementById("desc-sym-left").innerHTML = `Discovered symmetries for <code>${M.label}</code>: <code>${M.detected_symmetries.join(" · ")}</code>. The full <code>2^${M.num_sites} = ${M.original_dim}</code> Hilbert space decomposes into <code>${M.num_blocks}</code> decoupled irreducible blocks whose largest block has dimension <code>${M.largest_block}</code>.`;
      document.getElementById("meth-sym-left").innerHTML = `<b>Model</b> <code>${M.label}</code>. <b>Method</b> commutator singular-value discovery + Wigner–Eckart / Bloch character projection. <b>Status</b> exact unitary decomposition (sum of weighted block dimensions = <code>${M.original_dim}</code>). <b>Code</b> <code>symmetry.build_irrep_decomposition</code>`;

      // Left canvas: bar chart of sorted block dimensions
      const c1 = setupCanvas("cv-sym-blocks");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      const bdims = M.sorted_block_dims;
      const nb = bdims.length;
      const ymax1 = M.largest_block * 1.18;
      drawAxes(c1.ctx, c1.w, c1.h, pad1, 1, nb, 0, ymax1, `Top ${nb} Irreducible Blocks (Ranked by Dimension)`, "Block Dimension d_λ");
      const bw = Math.max(4, ((c1.w - pad1.l - pad1.r) / nb) * 0.72);
      for (let i = 0; i < nb; i++) {
        const cx = pad1.l + ((i + 0.5) / nb) * (c1.w - pad1.l - pad1.r);
        const bh = (bdims[i] / ymax1) * (c1.h - pad1.t - pad1.b);
        c1.ctx.fillStyle = "#38bdf8";
        c1.ctx.fillRect(cx - 0.5 * bw, c1.h - pad1.b - bh, bw, bh);
      }
      const yMaxLine = pad1.t + ((ymax1 - M.largest_block) / ymax1) * (c1.h - pad1.t - pad1.b);
      c1.ctx.strokeStyle = "#fb7185"; c1.ctx.lineWidth = 1.6; c1.ctx.setLineDash([4, 4]);
      c1.ctx.beginPath(); c1.ctx.moveTo(pad1.l, yMaxLine); c1.ctx.lineTo(c1.w - pad1.r, yMaxLine); c1.ctx.stroke(); c1.ctx.setLineDash([]);

      // Right canvas: reduced vs unreduced S(q, w; T)
      const c2 = setupCanvas("cv-sym-dyn");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      const ws = DATA.tab2.omegas_dyn_meV;
      document.getElementById("title-sym-right").textContent = D.label;
      document.getElementById("desc-sym-right").innerHTML = `Evaluating only selection-rule-allowed block pairs <code>P_λ' S_q^α P_λ</code> reproduces the full unreduced <code>2⁸ = 256</code>-state finite-temperature dynamical structure factor to <code>${D.max_abs_diff.toExponential(2)}</code> across both positive (emission) and negative (thermal absorption, KMS detailed balance) frequencies.`;
      const ymax2 = Math.max(...D.reduced_sqw, ...D.unreduced_sqw) * 1.14;
      drawAxes(c2.ctx, c2.w, c2.h, pad2, ws[0], ws[ws.length - 1], 0, ymax2, "Frequency ħω (meV)", "S_tot(q, ω; T = 10 K) [meV⁻¹]");
      plotLine(c2.ctx, ws, D.reduced_sqw, pad2, c2.w, c2.h, ws[0], ws[ws.length - 1], 0, ymax2, "#38bdf8", 2.4);
      c2.ctx.fillStyle = "#fbbf24";
      for (let i = 0; i < ws.length; i += 3) {
        const px = pad2.l + ((ws[i] - ws[0]) / (ws[ws.length - 1] - ws[0])) * (c2.w - pad2.l - pad2.r);
        const py = pad2.t + ((ymax2 - D.unreduced_sqw[i]) / ymax2) * (c2.h - pad2.t - pad2.b);
        c2.ctx.beginPath(); c2.ctx.arc(px, py, 3.0, 0, 2 * Math.PI); c2.ctx.fill();
      }
    }

    function renderTab2() {
      const latKey = document.getElementById("sel-qc-lat").value;
      const P = DATA.tab3.plateau;
      const CV = DATA.tab3.specific_heat;
      const L = CV[latKey];
      const ts = CV.temperatures_K;
      const asymp = latKey === "kagome" ? 11.0 / 12.0 : 1.0;

      const maxUudLow = Math.max(...P.classical_lowT_uud);
      document.getElementById("kpi-tab2").innerHTML = `
        <div class="kpi"><div class="k">Quantum T = 0 1/3 Plateau</div><div class="v">Zero-Point Stabilized</div></div>
        <div class="kpi"><div class="k">Classical T = 0.18 K Peak Ψ_uud</div><div class="v">${maxUudLow.toFixed(3)} (Order-by-Disorder)</div></div>
        <div class="kpi"><div class="k">Quantum C_v/R @ ${ts[0]} K</div><div class="v">${L.quantum_cv_over_R[0].toFixed(3)} (Third Law → 0)</div></div>
        <div class="kpi"><div class="k">Classical C_v/k_B @ ${ts[0]} K</div><div class="v">${L.classical_cv_over_R[0].toFixed(3)} (Asymptote ${asymp.toFixed(3)})</div></div>
      `;

      // Left canvas: triangular plateau
      const c1 = setupCanvas("cv-qc-plat");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      const hs = P.fields_h;
      drawAxes(c1.ctx, c1.w, c1.h, pad1, hs[0], hs[hs.length - 1], 0, 1.05, "Magnetic Field h / J", "Normalized Magnetization m / m_sat");
      // Horizontal m = 1/3 guide
      const y13 = pad1.t + ((1.05 - 1.0 / 3.0) / 1.05) * (c1.h - pad1.t - pad1.b);
      c1.ctx.strokeStyle = cssVar("--muted"); c1.ctx.setLineDash([3, 3]);
      c1.ctx.beginPath(); c1.ctx.moveTo(pad1.l, y13); c1.ctx.lineTo(c1.w - pad1.r, y13); c1.ctx.stroke(); c1.ctx.setLineDash([]);
      plotLine(c1.ctx, hs, P.classical_t0_m, pad1, c1.w, c1.h, hs[0], hs[hs.length - 1], 0, 1.05, "#94a3b8", 1.7, [5, 4]);
      plotLine(c1.ctx, hs, P.classical_highT_m, pad1, c1.w, c1.h, hs[0], hs[hs.length - 1], 0, 1.05, "#fbbf24", 1.9, [2, 3]);
      plotLine(c1.ctx, hs, P.classical_lowT_m, pad1, c1.w, c1.h, hs[0], hs[hs.length - 1], 0, 1.05, "#fb7185", 2.3);
      plotLine(c1.ctx, hs, P.quantum_t0_m, pad1, c1.w, c1.h, hs[0], hs[hs.length - 1], 0, 1.05, "#38bdf8", 2.6);

      // Right canvas: quantum vs classical C_v(T) / R on log10(T) axis!
      const c2 = setupCanvas("cv-qc-cv");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      if (latKey === "kagome") {
        document.getElementById("title-qc-cv").textContent = "2D Kagome specific heat C_v(T) / R: quantum S = 1/2 vs classical O(3) weathervane modes";
        document.getElementById("desc-qc-cv").innerHTML = "Quantum <code>S = 1/2</code> Kagome (cyan, <code>2×2</code> <code>N = 12</code>) vanishes as <code>T → 0</code> below its low-temperature singlet peak. Classical <code>O(3)</code> Kagome (coral, <code>6×6</code> <code>N = 108</code> MC) approaches <code>11/12 ≈ 0.917 k_B</code> rather than <code>1 k_B</code> because one third of the spin-wave modes around coplanar states are quartic weathervane zero modes (Chalker–Holdsworth–Shender).";
        document.getElementById("meth-qc-cv").innerHTML = "<b>Model</b> 2D Kagome Heisenberg antiferromagnet (<code>J = 1.5 meV</code>). <b>Method</b> <code>2×2</code> (<code>N = 12</code>) exact conserved-<code>U(1)_Sz</code> quantum thermodynamics vs <code>6×6</code> (<code>N = 108</code>) parallel-tempering classical <code>O(3)</code> MC. <b>Status</b> quantum vs classical statistical mechanics comparison. <b>Code</b> <code>classical_mc.run_classical_spin_mc</code>";
      } else {
        document.getElementById("title-qc-cv").textContent = "2D Triangular specific heat C_v(T) / R: quantum Third-Law decay vs classical Z₂-vortex & equipartition";
        document.getElementById("desc-qc-cv").innerHTML = "On the 2D triangular lattice, classical <code>O(3)</code> spins exhibit the Kawamura–Miyashita <code>Z₂</code>-vortex peak (<code>C_v / k_B ≈ 1.36</code> near <code>T ≈ 1.25 K ≈ 0.29 J S²</code>) before settling onto two-mode harmonic equipartition <code>C_v / k_B → 1.00</code>, whereas quantum <code>S = 1/2</code> <code>cTPQ</code> decays to <code>0</code>.";
        document.getElementById("meth-qc-cv").innerHTML = "<b>Model</b> 2D Triangular Heisenberg antiferromagnet (<code>J = 1.5 meV</code>). <b>Method</b> <code>bernu_12</code> quantum <code>U(1)_Sz</code> <code>cTPQ</code> vs <code>6×6</code> (<code>N = 36</code>) parallel-tempering classical <code>O(3)</code> MC. <b>Status</b> quantum vs classical statistical mechanics comparison. <b>Code</b> <code>classical_mc.run_classical_spin_mc</code>";
      }
      const logT = ts.map((v) => Math.log10(v));
      const ymax2 = Math.max(1.12, ...L.quantum_cv_over_R, ...L.classical_cv_over_R) * 1.08;
      drawAxes(c2.ctx, c2.w, c2.h, pad2, logT[0], logT[logT.length - 1], 0, ymax2, "Log₁₀ Temperature log₁₀(T / K) [0.08 K → 50 K]", "Dimensionless Specific Heat C_v / R");
      plotLine(c2.ctx, [logT[0], logT[logT.length - 1]], [asymp, asymp], pad2, c2.w, c2.h, logT[0], logT[logT.length - 1], 0, ymax2, "#fbbf24", 1.7, [5, 4]);
      plotLine(c2.ctx, logT, L.classical_cv_over_R, pad2, c2.w, c2.h, logT[0], logT[logT.length - 1], 0, ymax2, "#fb7185", 2.4);
      plotLine(c2.ctx, logT, L.quantum_cv_over_R, pad2, c2.w, c2.h, logT[0], logT[logT.length - 1], 0, ymax2, "#38bdf8", 2.5);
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
    json_path = ROOT / "docs" / "finite_t_symmetry_results.json"
    html_path = ROOT / "docs" / "finite_t_symmetry_crossover_explorer.html"
    data_raw = json_path.read_text(encoding="utf-8").strip()
    json.loads(data_raw)
    html_out = HTML_TEMPLATE.replace("__DATA_JSON__", data_raw)
    html_path.write_text(html_out, encoding="utf-8")
    print(f"Wrote {html_path} ({html_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
