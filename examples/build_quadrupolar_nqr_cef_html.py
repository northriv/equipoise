# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Builds `docs/quadrupolar_nqr_cef_explorer.html` from the certified solver output
in `docs/quadrupolar_nqr_cef_results.json`.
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
  <title>Equipoise — Local Probes: Quadrupolar NQR / NMR, Crystal Fields and Hyperfine Couplings</title>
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
      display: flex; flex-wrap: wrap; align-items: center; gap: 13px; margin-bottom: 12px;
      padding: 10px 14px; background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    }
    .controls label { font-size: 12.3px; color: var(--muted); font-weight: 600; display: flex; align-items: center; gap: 6px; }
    .controls select, .controls input[type="range"] {
      background: var(--card-2); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12.3px;
    }
    .val-pill { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--accent); min-width: 46px; display: inline-block; }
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
        <a href="./quadrupolar_nqr_cef_explorer.html" class="active">NQR, crystal fields &amp; hyperfine</a>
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
      <h1>Local Probes: Quadrupolar NQR / NMR, Crystal-Field Levels and Hyperfine Couplings</h1>
      <p>Microscopic local-probe forward pipeline: exact quadrupolar + internal-field nuclear-spin diagonalization across EFG principal axes, full-multiplet transition-metal and rare-earth crystal-field + spin-orbit Kramers doublets, and transferred + dipolar hyperfine tensor mapping from magnetic sublattices to NMR shifts and satellite spectra.</p>
    </div>

    <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which panel</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method</th><th>Exact or approximate</th></tr>
          <tr><td>1 · Quadrupolar NQR in an internal field</td><td>Nuclear spin <code>I ∈ {3/2, 5/2, 7/2}</code> in an asymmetric EFG (<code>|V_zz| ≥ |V_yy| ≥ |V_xx|</code>, <code>η_Q ∈ [0, 0.95]</code>) plus local internal field <code>B_int</code> at polar/azimuthal angles <code>(θ_B, φ_B)</code></td><td>Exact <code>(2I+1)×(2I+1)</code> complex Hermitian diagonalization of <code>H/h = (ν_Q/6)[3I_z² − I(I+1) + η_Q(I_x² − I_y²)] − γ B_int·I</code> with powder RF transition weights <code>(1/3)∑_α |⟨a|I_α|b⟩|²</code>; cross-checked against embedded <code>equipoise.resonance.simulate_nqr_internal_field_spectrum</code> benchmarks (including 17-node Gaussian field-spread quadrature)</td><td>Exact for the single-nucleus spin Hamiltonian (browser Jacobi solver matches <code>resonance.py</code> to <code>&lt; 10⁻⁵</code> JSON rounding precision)</td></tr>
          <tr><td>2 · Single-ion <code>CEF + SOC</code> &amp; susceptibility</td><td><code>Co²⁺</code> (<code>3d⁷</code>, <code>120</code> Fock states), <code>Ru³⁺/Ir⁴⁺</code> (<code>t₂g⁵</code>, <code>6</code> states), and <code>Yb³⁺</code> (<code>4f¹³</code>, <code>J = 7/2</code>, <code>8</code> states) across trigonal / axial crystal-field scans</td><td>Full-multiplet Slater–Condon + crystal-field + spin-orbit exact diagonalization (<code>solve_single_ion</code>), Kramers-doublet <code>g</code>-tensor projection (<code>project_low_energy_multiplet</code>), and Kubo–Van Vleck susceptibility (<code>static_operator_susceptibility</code>)</td><td>Exact within the stated <code>120</code>-, <code>6</code>-, and <code>8</code>-dimensional ionic multiplets</td></tr>
          <tr><td>3 · Hyperfine tensor <code>A_hf</code> &amp; high-field NMR</td><td>Apical spacer nucleus (<code>I = 7/2</code>, 1 apical + 4 square-plaquette neighbors) and planar bridging <code>¹⁷O</code> nucleus (<code>I = 5/2</code>, symmetric <code>M–O–M</code> bond)</td><td><code>A_hf = A_iso I + A_aniso + A_dip</code> (<code>point_dipole_field_tensor_T_per_muB</code>) mapped to sublattice internal fields <code>B_int = ∑_j A_j m_j</code>, angular Knight shifts <code>K(θ)</code>, and exact <code>B₀ = 10 T</code> quadrupolar-split NMR spectra (<code>NMRProbe</code>)</td><td>Exact for the multi-bond tensor Hamiltonian and nuclear spin <code>I</code></td></tr>
        </table>
      </div>
    </details>

    <div class="tabs">
      <button class="tab-btn active" onclick="setTab(0)">1. NQR spectrum in an internal magnetic field</button>
      <button class="tab-btn" onclick="setTab(1)">2. Crystal-field levels, g-tensor and Van Vleck susceptibility</button>
      <button class="tab-btn" onclick="setTab(2)">3. Hyperfine couplings, sublattice fields and the 10 T NMR spectrum</button>
    </div>

    <!-- TAB 0: LIVE QUADRUPOLAR NQR + CERTIFIED BENCHMARK -->
    <div class="tab-pane active" id="pane-0">
      <div class="controls">
        <label>Spin I:
          <select id="sel-nqr-spin" onchange="onSpinPresetChange()">
            <option value="I7_2" selected>I = 7/2 (1ν_Q, 2ν_Q, 3ν_Q · γ/2π = 6.061 MHz/T)</option>
            <option value="I5_2">I = 5/2 (1ν_Q, 2ν_Q · γ/2π = 5.772 MHz/T)</option>
            <option value="I3_2">I = 3/2 (1ν_Q · γ/2π = 11.285 MHz/T)</option>
          </select>
        </label>
        <label>ν_Q:
          <input type="range" id="rng-nuq" min="2.0" max="8.0" step="0.1" value="5.0" oninput="renderTab0()" />
          <span class="val-pill" id="lbl-nuq">5.0 MHz</span>
        </label>
        <label>η_Q:
          <input type="range" id="rng-eta" min="0.00" max="0.80" step="0.02" value="0.16" oninput="renderTab0()" />
          <span class="val-pill" id="lbl-eta">0.16</span>
        </label>
        <label>|B_int|:
          <input type="range" id="rng-bint" min="0.00" max="1.00" step="0.05" value="0.45" oninput="renderTab0()" />
          <span class="val-pill" id="lbl-bint">0.45 T</span>
        </label>
        <label>Polar θ_B (from V_zz):
          <input type="range" id="rng-theta" min="0" max="90" step="5" value="90" oninput="renderTab0()" />
          <span class="val-pill" id="lbl-theta">90°</span>
        </label>
        <label>In-plane φ_B (0°=V_xx, 90°=V_yy):
          <input type="range" id="rng-phi" min="0" max="90" step="5" value="90" oninput="renderTab0()" />
          <span class="val-pill" id="lbl-phi">90°</span>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab0"></div>
      <div class="grid-2">
        <div class="card">
          <h3>Zero-external-field NQR / internal-field spectrum: B_int(θ_B, φ_B) vs principal-axis references</h3>
          <p>When <code>η_Q &gt; 0</code> breaks axial symmetry (<code>|V_yy| &gt; |V_xx|</code>), an in-plane internal field <code>θ_B = 90°</code> produces distinct line splittings and intensity ratios depending on whether <code>B_int</code> lies along <code>V_yy</code> (<code>φ_B = 90°</code>) or <code>V_xx</code> (<code>φ_B = 0°</code>)—most visibly on the <code>1ν_Q</code> and <code>2ν_Q</code> transitions beyond first-order perturbation theory.</p>
          <canvas id="cv-nqr-live" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Live B_int(θ_B, φ_B) Spectrum</span>
            <span><i class="sw" style="background:#fb7185"></i>In-plane Reference B || V_xx (φ_B = 0°, dashed)</span>
            <span><i class="sw" style="background:#2dd4bf"></i>In-plane Reference B || V_yy (φ_B = 90°, dotted)</span>
          </div>
          <div class="method"><b>Model</b> single nuclear spin <code>I</code> in EFG principal frame (<code>|V_zz| ≥ |V_yy| ≥ |V_xx|</code>). <b>Method</b> exact <code>(2I+1)×(2I+1)</code> Hermitian diagonalization + Lorentzian broadening (<code>FWHM = 0.18 MHz</code>). <b>Status</b> exact for the nuclear spin Hamiltonian. <b>Code</b> <code>resonance.simulate_nqr_internal_field_spectrum</code></div>
        </div>
        <div class="card">
          <h3 id="title-nqr-right">Certified Equipoise reference: principal-axis comparison &amp; Gaussian field spread</h3>
          <p>Precomputed <code>equipoise.resonance</code> reference curves at the preset parameters comparing <code>B || V_zz</code> (axial Zeeman splitting), <code>B || V_yy</code>, <code>B || V_xx</code>, and a 17-node Gaussian internal-field amplitude distribution (<code>σ_B / B = 6%</code>, mimicking an incommensurate or disordered magnetic state).</p>
          <canvas id="cv-nqr-ref" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#fbbf24"></i>B || V_zz (Axial)</span>
            <span><i class="sw" style="background:#2dd4bf"></i>B || V_yy (Sharp)</span>
            <span><i class="sw" style="background:#fb7185"></i>B || V_xx (Sharp)</span>
            <span><i class="sw" style="background:#a78bfa"></i>B || V_yy + 6% Field Spread (17-pt Gaussian)</span>
          </div>
          <div class="method"><b>Model</b> certified preset from <code>docs/quadrupolar_nqr_cef_results.json</code>. <b>Method</b> uniform-grid Gaussian quadrature over <code>B_int</code> + exact transition matrix elements. <b>Status</b> exact reference (live JS solver residual vs <code>V_yy</code> reference shown in KPI 4). <b>Code</b> <code>resonance.simulate_nqr_internal_field_spectrum</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 1: SINGLE-ION CEF + SOC -->
    <div class="tab-pane" id="pane-1">
      <div class="controls">
        <label>Kramers Magnetic Ion:
          <select id="sel-cef-ion" onchange="renderTab1()">
            <option value="Co2+" selected>Co²⁺ (3d⁷, 120-state Slater–Condon + 10Dq + SOC + Δ_trig)</option>
            <option value="Ru3+">Ru³⁺ / Ir⁴⁺ (t₂g⁵, 6-state Kitaev j_eff = 1/2, λ_SOC = 140 meV)</option>
            <option value="Yb3+">Yb³⁺ (4f¹³, 8-state J = 7/2 Stevens B₂⁰ + Cubic B₄)</option>
          </select>
        </label>
        <label>Susceptibility Preset &amp; Plot:
          <select id="sel-cef-chi-idx" onchange="renderTab1()">
            <option value="2">Negative Distortion (Easy-Axis / Ising Regime)</option>
            <option value="6">Zero Distortion (High-Symmetry Cubic Point)</option>
            <option value="10" selected>Positive Distortion (Easy-Plane / XY Regime)</option>
          </select>
        </label>
        <label>Right y-axis:
          <select id="sel-cef-chi-mode" onchange="renderTab1()">
            <option value="chiT" selected>Effective Moment Product χ(T)·T [emu·K/mol] (Curie → Van Vleck)</option>
            <option value="chi">Molar Susceptibility χ(T) [emu/mol]</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab1"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-cef-left">Ground Kramers doublet g-tensor &amp; crystal-field gaps vs distortion</h3>
          <p>Sweeping the trigonal / axial crystal field tunes the ground Kramers doublet smoothly between Ising easy-axis (<code>g_∥ &gt; g_⊥</code>) and XY easy-plane (<code>g_⊥ &gt; g_∥</code>) anisotropy through the isotropic cubic point (<code>g = 13/3 ≈ 4.33</code> for octahedral <code>Co²⁺</code> in the weak-mixing limit, <code>g = 2.00</code> for <code>t₂g⁵</code>, and <code>g = 8/3 ≈ 2.67</code> for cubic <code>Γ₆ Yb³⁺</code>).</p>
          <canvas id="cv-cef-g" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>g_∥ (Along Trigonal / Axial Axis)</span>
            <span><i class="sw" style="background:#fb7185"></i>g_⊥ (In-Plane)</span>
            <span><i class="sw" style="background:#fbbf24"></i>1st Excited Doublet Gap Δ₁ / 10 (meV/10, dashed)</span>
          </div>
          <div class="method" id="meth-cef-left"></div>
        </div>
        <div class="card">
          <h3 id="title-cef-right">Full-multiplet susceptibility χ_∥(T) &amp; χ_⊥(T) across Kramers levels</h3>
          <p>At low temperatures (<code>k_B T ≪ Δ₁</code>), <code>χ·T</code> approaches the ground-doublet Curie constant <code>(N_A μ_B² / 4k_B) g_α²</code>; as temperature rises, off-diagonal Van Vleck matrix elements and thermal population of excited Kramers doublets bend <code>χ_∥·T</code> and <code>χ_⊥·T</code> upward.</p>
          <canvas id="cv-cef-chi" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>χ_∥ (Parallel to Symmetry Axis)</span>
            <span><i class="sw" style="background:#fb7185"></i>χ_⊥ (Perpendicular to Symmetry Axis)</span>
          </div>
          <div class="method"><b>Model</b> full ionic multiplet at the selected distortion preset (vertical marker in left plot). <b>Method</b> exact Lehmann–Van Vleck thermal susceptibility over all eigenstates. <b>Status</b> exact for the single-ion Hamiltonian. <b>Code</b> <code>single_ion.static_operator_susceptibility</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 2: HYPERFINE TENSOR & 10 T NMR -->
    <div class="tab-pane" id="pane-2">
      <div class="controls">
        <label>Nuclear Coordination Site:
          <select id="sel-hf-site" onchange="populateOrdersAndRenderTab2()">
            <option value="apical_spacer" selected>Apical Spacer Nucleus (I = 7/2, 1 Apical + 4 Plaquette Neighbors)</option>
            <option value="planar_bridge">Planar Bridging ¹⁷O Nucleus (I = 5/2, Symmetric M–O–M Bond)</option>
          </select>
        </label>
        <label>Sublattice Magnetic Order:
          <select id="sel-hf-order" onchange="renderTab2()"></select>
        </label>
        <label>10 T External Field Angle θ (xz-plane):
          <select id="sel-hf-angle" onchange="renderTab2()">
            <option value="0">θ = 0° (B₀ || ẑ: Maximal Axial Quadrupole Splitting)</option>
            <option value="54.7">θ = 54.7° (Magic Angle: 1st-Order Axial Quadrupole Collapses)</option>
            <option value="90">θ = 90° (B₀ || x̂: In-Plane Inverted Satellite Spacing)</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab2"></div>
      <div class="grid-2">
        <div class="card">
          <h3>Angular Knight-shift profile K(θ) [%] from transferred + dipolar A_hf</h3>
          <p>Combining isotropic transferred contact couplings with traceless classical point-dipole and <code>2p_σ</code> orbital tensors yields a directional Knight shift <code>K(n̂) = n̂ᵀ K n̂</code> as the external field rotates in the <code>xz</code> (polar) or <code>xy</code> (azimuthal) crystal plane.</p>
          <canvas id="cv-hf-knight" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Polar Rotation in xz-Plane (ẑ → x̂ → −ẑ)</span>
            <span><i class="sw" style="background:#2dd4bf"></i>In-Plane Azimuthal Rotation in xy-Plane (dashed)</span>
          </div>
          <div class="method"><b>Model</b> multi-bond hyperfine sum <code>A_tot = ∑_j (A_iso^(j) I + A_aniso^(j) + A_dip^(j))</code> coupled to uniform <code>χ_mol</code>. <b>Method</b> exact tensor projection <code>K = A_tot χ_mol / (N_A μ_B)</code>. <b>Status</b> exact forward tensor evaluation. <b>Code</b> <code>resonance.point_dipole_field_tensor_T_per_muB</code></div>
        </div>
        <div class="card">
          <h3>High-field (B₀ = 10 T) quadrupolar-split NMR spectrum (central + 2I−1 satellites)</h3>
          <p>Exact <code>(2I+1)×(2I+1)</code> nuclear eigenstates in <code>B₀ = 10 T</code> resolve the central transition (<code>+1/2 ↔ −1/2</code>, shifted by <code>K(θ)</code> plus second-order quadrupolar shift) flanked by <code>2I − 1</code> quadrupolar satellite pairs that collapse near the magic angle <code>θ ≈ 54.7°</code> when <code>η_Q</code> is small.</p>
          <canvas id="cv-hf-nmr" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#fbbf24"></i>Selected Field Angle θ = <span id="lbl-hf-ang-leg">0°</span></span>
            <span><i class="sw" style="background:#94a3b8"></i>θ = 0° Reference Envelope (dashed)</span>
          </div>
          <div class="method"><b>Model</b> <code>NMRProbe</code> with full <code>3×3</code> Knight-shift tensor and quadrupolar <code>(ν_Q, η_Q)</code> at <code>B₀ = 10 T</code>. <b>Method</b> exact <code>(2I+1)×(2I+1)</code> Zeeman + quadrupole diagonalization (<code>|⟨a|I_y|b⟩|²</code>). <b>Status</b> exact (no first/second-order perturbation truncation). <b>Code</b> <code>resonance.NMRProbe</code></div>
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
        const txt = (Math.abs(val) >= 10) ? val.toFixed(1) : ((Math.abs(val) < 1e-2 && val !== 0) ? val.toExponential(1) : val.toFixed(2));
        ctx.fillText(txt, pad.l - 8, y + 4.5);
      }
      for (let i = 0; i <= 4; i++) {
        const x = pad.l + (w - pad.l - pad.r) * (i / 4);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
        const val = xmin + (xmax - xmin) * (i / 4);
        ctx.textAlign = "center";
        ctx.fillText(Math.abs(xmax - xmin) >= 40 ? val.toFixed(0) : val.toFixed(2), x, h - pad.b + 19);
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
        const px = pad.l + ((xs[i] - xmin) / (xmax - xmin)) * (w - pad.l - pad.r);
        const cy = Math.max(ymin, Math.min(ymax, ys[i]));
        const py = pad.t + ((ymax - cy) / (ymax - ymin)) * (h - pad.t - pad.b);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // =========================================================================
    // Exact Complex Hermitian `(2I+1)x(2I+1)` Nuclear-Spin Solver via 2N x 2N Real Jacobi
    // =========================================================================
    function jacobiRealSymmetric(mat, n) {
      const a = mat.map((row) => row.slice());
      const v = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1.0 : 0.0)));
      for (let sweep = 0; sweep < 45; sweep++) {
        let off = 0.0;
        for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
        if (off < 1e-26) break;
        for (let p = 0; p < n - 1; p++) {
          for (let q = p + 1; q < n; q++) {
            const apq = a[p][q];
            if (Math.abs(apq) < 1e-15) continue;
            const tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            const t = (tau >= 0 ? 1.0 : -1.0) / (Math.abs(tau) + Math.sqrt(1.0 + tau * tau));
            const c = 1.0 / Math.sqrt(1.0 + t * t);
            const s = t * c;
            a[p][p] -= t * apq;
            a[q][q] += t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            for (let r = 0; r < n; r++) {
              if (r !== p && r !== q) {
                const arp = a[r][p], arq = a[r][q];
                a[r][p] = c * arp - s * arq; a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq; a[q][r] = a[r][q];
              }
              const vrp = v[r][p], vrq = v[r][q];
              v[r][p] = c * vrp - s * vrq;
              v[r][q] = s * vrp + c * vrq;
            }
          }
        }
      }
      const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[i][i] - a[j][j]);
      return {
        evals: idx.map((i) => a[i][i]),
        evecs: idx.map((col) => Array.from({ length: n }, (_, r) => v[r][col])),
      };
    }

    function solveNuclearNqrSpectrum(spinI, gamma, nuQ, etaQ, bx, by, bz, freqs, fwhm) {
      const n = Math.round(2 * spinI + 1);
      const IxR = Array.from({ length: n }, () => Array(n).fill(0));
      const IyI = Array.from({ length: n }, () => Array(n).fill(0));
      const IzR = Array.from({ length: n }, () => Array(n).fill(0));
      for (let k = 0; k < n; k++) {
        const m = spinI - k;
        IzR[k][k] = m;
        if (k + 1 < n) {
          const mp = m - 1;
          const ladder = Math.sqrt(spinI * (spinI + 1) - m * mp);
          IxR[k][k + 1] = 0.5 * ladder; IxR[k + 1][k] = 0.5 * ladder;
          IyI[k][k + 1] = -0.5 * ladder; IyI[k + 1][k] = 0.5 * ladder;
        }
      }
      // Build real (HR) and imag (HI) parts of `H/h = (nuQ/6)[3 Iz^2 - I(I+1) + eta (Ix^2 - Iy^2)] - gamma B.I`
      // Note `(Ix + i Iy)^2 + (Ix - i Iy)^2 = 2 (Ix^2 - Iy^2)` is purely real symmetric (`m <-> m+-2`)!
      const HR = Array.from({ length: n }, () => Array(n).fill(0));
      const HI = Array.from({ length: n }, () => Array(n).fill(0));
      const qPref = nuQ / 6.0;
      const ii1 = spinI * (spinI + 1);
      for (let i = 0; i < n; i++) {
        HR[i][i] += qPref * (3.0 * IzR[i][i] * IzR[i][i] - ii1) - gamma * bz * IzR[i][i];
        for (let j = 0; j < n; j++) {
          let ix2_minus_iy2 = 0.0;
          for (let k = 0; k < n; k++) {
            // `Iy = i * IyI` => `(Iy^2)_{ij} = -sum_k IyI_{ik} IyI_{kj}`!
            ix2_minus_iy2 += IxR[i][k] * IxR[k][j] + IyI[i][k] * IyI[k][j];
          }
          HR[i][j] += qPref * etaQ * ix2_minus_iy2 - gamma * bx * IxR[i][j];
          HI[i][j] += -gamma * by * IyI[i][j];
        }
      }
      // Embed into `2n x 2n` real symmetric `[[HR, -HI], [HI, HR]]`
      const M2 = Array.from({ length: 2 * n }, () => Array(2 * n).fill(0));
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          M2[i][j] = HR[i][j];
          M2[i][j + n] = -HI[i][j];
          M2[i + n][j] = HI[i][j];
          M2[i + n][j + n] = HR[i][j];
        }
      }
      const jac = jacobiRealSymmetric(M2, 2 * n);
      // Orthonormalize `2n` candidate complex vectors `u + i v` via complex Gram-Schmidt to extract `n` basis states!
      const basisRe = [], basisIm = [], evals = [];
      for (let c = 0; c < 2 * n && basisRe.length < n; c++) {
        const ur = jac.evecs[c].slice(0, n);
        const ui = jac.evecs[c].slice(n, 2 * n);
        for (let b = 0; b < basisRe.length; b++) {
          let dotR = 0.0, dotI = 0.0;
          for (let k = 0; k < n; k++) {
            dotR += basisRe[b][k] * ur[k] + basisIm[b][k] * ui[k];
            dotI += basisRe[b][k] * ui[k] - basisIm[b][k] * ur[k];
          }
          for (let k = 0; k < n; k++) {
            ur[k] -= dotR * basisRe[b][k] - dotI * basisIm[b][k];
            ui[k] -= dotR * basisIm[b][k] + dotI * basisRe[b][k];
          }
        }
        let nrm2 = 0.0;
        for (let k = 0; k < n; k++) nrm2 += ur[k] * ur[k] + ui[k] * ui[k];
        if (nrm2 > 0.25) {
          const inv = 1.0 / Math.sqrt(nrm2);
          basisRe.push(ur.map((x) => x * inv));
          basisIm.push(ui.map((x) => x * inv));
          evals.push(jac.evals[c]);
        }
      }
      // Compute powder RF transition intensities `(1/3)(|<a|Ix|b>|^2 + |<a|Iy|b>|^2 + |<a|Iz|b>|^2)`
      const spec = new Array(freqs.length).fill(0.0);
      const hwhm = 0.5 * fwhm;
      const lorPref = hwhm / Math.PI;
      let nSticks = 0;
      for (let a = 0; a < n; a++) {
        for (let b = a + 1; b < n; b++) {
          const df = Math.abs(evals[b] - evals[a]);
          if (df < 0.1) continue;
          let mxR = 0, mxI = 0, myR = 0, myI = 0, mzR = 0, mzI = 0;
          for (let i = 0; i < n; i++) {
            const ar = basisRe[a][i], ai = basisIm[a][i];
            let vxr = 0, vxi = 0, vyr = 0, vyi = 0;
            for (let j = 0; j < n; j++) {
              if (IxR[i][j] !== 0) { vxr += IxR[i][j] * basisRe[b][j]; vxi += IxR[i][j] * basisIm[b][j]; }
              if (IyI[i][j] !== 0) { vyr += -IyI[i][j] * basisIm[b][j]; vyi += IyI[i][j] * basisRe[b][j]; }
            }
            const vzr = IzR[i][i] * basisRe[b][i], vzi = IzR[i][i] * basisIm[b][i];
            mxR += ar * vxr + ai * vxi; mxI += ar * vxi - ai * vxr;
            myR += ar * vyr + ai * vyi; myI += ar * vyi - ai * vyr;
            mzR += ar * vzr + ai * vzi; mzI += ar * vzi - ai * vzr;
          }
          const wt = ((mxR * mxR + mxI * mxI) + (myR * myR + myI * myI) + (mzR * mzR + mzI * mzI)) / 3.0;
          if (wt > 1e-6) {
            nSticks++;
            for (let kf = 0; kf < freqs.length; kf++) {
              const d = freqs[kf] - df;
              spec[kf] += wt * lorPref / (d * d + hwhm * hwhm);
            }
          }
        }
      }
      return { spec, evals, nSticks };
    }

    function onSpinPresetChange() {
      const pKey = document.getElementById("sel-nqr-spin").value;
      const P = DATA.tab1.presets[pKey];
      document.getElementById("rng-nuq").value = P.nu_Q_MHz;
      document.getElementById("rng-eta").value = P.eta_Q;
      document.getElementById("rng-bint").value = P.b_int_T;
      renderTab0();
    }

    function renderTab0() {
      const pKey = document.getElementById("sel-nqr-spin").value;
      const P = DATA.tab1.presets[pKey];
      const nuQ = parseFloat(document.getElementById("rng-nuq").value);
      const etaQ = parseFloat(document.getElementById("rng-eta").value);
      const bMag = parseFloat(document.getElementById("rng-bint").value);
      const thDeg = parseFloat(document.getElementById("rng-theta").value);
      const phDeg = parseFloat(document.getElementById("rng-phi").value);

      document.getElementById("lbl-nuq").textContent = nuQ.toFixed(1) + " MHz";
      document.getElementById("lbl-eta").textContent = etaQ.toFixed(2);
      document.getElementById("lbl-bint").textContent = bMag.toFixed(2) + " T";
      document.getElementById("lbl-theta").textContent = thDeg + "°";
      document.getElementById("lbl-phi").textContent = phDeg + "°";

      const freqs = DATA.tab1.freqs_MHz;
      const th = thDeg * Math.PI / 180.0, ph = phDeg * Math.PI / 180.0;
      const bx = bMag * Math.sin(th) * Math.cos(ph);
      const by = bMag * Math.sin(th) * Math.sin(ph);
      const bz = bMag * Math.cos(th);

      const live = solveNuclearNqrSpectrum(P.spin, P.gamma_MHz_per_T, nuQ, etaQ, bx, by, bz, freqs, P.fwhm_MHz);
      const refX = solveNuclearNqrSpectrum(P.spin, P.gamma_MHz_per_T, nuQ, etaQ, bMag, 0.0, 0.0, freqs, P.fwhm_MHz);
      const refY = solveNuclearNqrSpectrum(P.spin, P.gamma_MHz_per_T, nuQ, etaQ, 0.0, bMag, 0.0, freqs, P.fwhm_MHz);

      // Verify live JS solver directly against certified Python `resonance.py` `V_yy` benchmark!
      const checkPy = solveNuclearNqrSpectrum(P.spin, P.gamma_MHz_per_T, P.nu_Q_MHz, P.eta_Q, 0.0, P.b_int_T, 0.0, freqs, P.fwhm_MHz);
      let maxPyDiff = 0.0, l1XvsY = 0.0, df = freqs[1] - freqs[0];
      for (let i = 0; i < freqs.length; i++) {
        maxPyDiff = Math.max(maxPyDiff, Math.abs(checkPy.spec[i] - P.axes.V_yy.intensity[i]));
        l1XvsY += df * Math.abs(refX.spec[i] - refY.spec[i]);
      }

      document.getElementById("kpi-tab0").innerHTML = `
        <div class="kpi"><div class="k">Larmor Frequency γ|B_int|/2π</div><div class="v">${(P.gamma_MHz_per_T * bMag).toFixed(3)} MHz</div></div>
        <div class="kpi"><div class="k">Zeeman / Quadrupole Ratio</div><div class="v">${(P.gamma_MHz_per_T * bMag / nuQ).toFixed(3)} (γB / ν_Q)</div></div>
        <div class="kpi"><div class="k">In-Plane V_xx vs V_yy L₁ Diff</div><div class="v">${l1XvsY.toFixed(3)}</div></div>
        <div class="kpi"><div class="k">JS vs resonance.py Residual</div><div class="v">${maxPyDiff.toExponential(2)}</div></div>
      `;

      // Left canvas: live spectrum + V_xx / V_yy references
      const c1 = setupCanvas("cv-nqr-live");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      const ymax1 = Math.max(0.1, ...live.spec, ...refX.spec, ...refY.spec) * 1.12;
      drawAxes(c1.ctx, c1.w, c1.h, pad1, freqs[0], freqs[freqs.length - 1], 0, ymax1, "Resonance Frequency f (MHz)", "NQR Transition Intensity I(f)");
      plotLine(c1.ctx, freqs, refX.spec, pad1, c1.w, c1.h, freqs[0], freqs[freqs.length - 1], 0, ymax1, "#fb7185", 1.7, [5, 4]);
      plotLine(c1.ctx, freqs, refY.spec, pad1, c1.w, c1.h, freqs[0], freqs[freqs.length - 1], 0, ymax1, "#2dd4bf", 1.8, [2, 3]);
      plotLine(c1.ctx, freqs, live.spec, pad1, c1.w, c1.h, freqs[0], freqs[freqs.length - 1], 0, ymax1, "#38bdf8", 2.5);

      // Right canvas: certified `resonance.py` principal-axis & field-spread curves
      const c2 = setupCanvas("cv-nqr-ref");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      document.getElementById("title-nqr-right").textContent = `Certified resonance.py benchmark (ν_Q = ${P.nu_Q_MHz} MHz, η_Q = ${P.eta_Q}, |B_int| = ${P.b_int_T} T)`;
      const az = P.axes.V_zz.intensity, ay = P.axes.V_yy.intensity, ax = P.axes.V_xx.intensity, asp = P.V_yy_field_spread_0p06T;
      const ymax2 = Math.max(0.1, ...az, ...ay, ...ax) * 1.12;
      drawAxes(c2.ctx, c2.w, c2.h, pad2, freqs[0], freqs[freqs.length - 1], 0, ymax2, "Resonance Frequency f (MHz)", "Certified Intensity I(f)");
      plotLine(c2.ctx, freqs, az, pad2, c2.w, c2.h, freqs[0], freqs[freqs.length - 1], 0, ymax2, "#fbbf24", 1.9);
      plotLine(c2.ctx, freqs, ax, pad2, c2.w, c2.h, freqs[0], freqs[freqs.length - 1], 0, ymax2, "#fb7185", 1.9, [5, 3]);
      plotLine(c2.ctx, freqs, ay, pad2, c2.w, c2.h, freqs[0], freqs[freqs.length - 1], 0, ymax2, "#2dd4bf", 2.3);
      plotLine(c2.ctx, freqs, asp, pad2, c2.w, c2.h, freqs[0], freqs[freqs.length - 1], 0, ymax2, "#a78bfa", 2.2);
    }

    function renderTab1() {
      const ionKey = document.getElementById("sel-cef-ion").value;
      const idxKey = document.getElementById("sel-cef-chi-idx").value;
      const mode = document.getElementById("sel-cef-chi-mode").value;
      const T2 = DATA.tab2;
      const ION = T2.ions[ionKey];
      const idx = parseInt(idxKey, 10);
      const S = ION.susceptibility_presets[idxKey];

      document.getElementById("kpi-tab1").innerHTML = `
        <div class="kpi"><div class="k">Ground Doublet g_∥ / g_⊥</div><div class="v">${ION.g_parallel[idx].toFixed(3)} / ${ION.g_perp[idx].toFixed(3)}</div></div>
        <div class="kpi"><div class="k">1st / 2nd CEF+SOC Gaps</div><div class="v">${ION.gap1_meV[idx].toFixed(1)} / ${ION.gap2_meV[idx].toFixed(1)} meV</div></div>
        <div class="kpi"><div class="k">Van Vleck χ_VV (∥ / ⊥)</div><div class="v">${(1e3 * S.van_vleck_par_emu_mol).toFixed(2)} / ${(1e3 * S.van_vleck_perp_emu_mol).toFixed(2)} ×10⁻³</div></div>
        <div class="kpi"><div class="k">Multiplet Fock Space</div><div class="v">${ION.fock_dim} exact states</div></div>
      `;

      document.getElementById("meth-cef-left").innerHTML = `<b>Model</b> <code>${ION.label}</code>. <b>Method</b> full <code>${ION.fock_dim}×${ION.fock_dim}</code> exact diagonalization + Kramers doublet projection. <b>Status</b> exact within the <code>${ION.fock_dim}</code>-state ionic space. <b>Code</b> <code>single_ion.solve_single_ion</code>`;

      // Left canvas: g_parallel, g_perp, gap1/10 vs distortion
      const c1 = setupCanvas("cv-cef-g");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      const xs = ION.x_values;
      const gapScaled = ION.gap1_meV.map((v) => v * 0.1);
      const ymax1 = Math.max(...ION.g_parallel, ...ION.g_perp, ...gapScaled) * 1.14;
      drawAxes(c1.ctx, c1.w, c1.h, pad1, xs[0], xs[xs.length - 1], 0, ymax1, ION.x_param_label, "g-Factor & Scaled Gap Δ₁/10");
      plotLine(c1.ctx, xs, gapScaled, pad1, c1.w, c1.h, xs[0], xs[xs.length - 1], 0, ymax1, "#fbbf24", 1.9, [5, 3]);
      plotLine(c1.ctx, xs, ION.g_parallel, pad1, c1.w, c1.h, xs[0], xs[xs.length - 1], 0, ymax1, "#38bdf8", 2.5);
      plotLine(c1.ctx, xs, ION.g_perp, pad1, c1.w, c1.h, xs[0], xs[xs.length - 1], 0, ymax1, "#fb7185", 2.5);
      // Vertical marker at selected preset
      const xSel = pad1.l + ((xs[idx] - xs[0]) / (xs[xs.length - 1] - xs[0])) * (c1.w - pad1.l - pad1.r);
      c1.ctx.strokeStyle = cssVar("--muted"); c1.ctx.lineWidth = 1.6; c1.ctx.setLineDash([4, 4]);
      c1.ctx.beginPath(); c1.ctx.moveTo(xSel, pad1.t); c1.ctx.lineTo(xSel, c1.h - pad1.b); c1.ctx.stroke();
      c1.ctx.setLineDash([]);

      // Right canvas: chi*T or chi vs T
      const c2 = setupCanvas("cv-cef-chi");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      const ts = T2.temperatures_K;
      const yPar = mode === "chiT" ? S.chiT_par : S.chi_par_emu_mol;
      const yPerp = mode === "chiT" ? S.chiT_perp : S.chi_perp_emu_mol;
      const ymax2 = Math.max(...yPar, ...yPerp) * 1.15;
      const ylab = mode === "chiT" ? "χ(T)·T [emu·K/mol]" : "Molar Susceptibility χ(T) [emu/mol]";
      drawAxes(c2.ctx, c2.w, c2.h, pad2, ts[0], ts[ts.length - 1], 0, ymax2, "Temperature T (K)", ylab);
      plotLine(c2.ctx, ts, yPar, pad2, c2.w, c2.h, ts[0], ts[ts.length - 1], 0, ymax2, "#38bdf8", 2.5);
      plotLine(c2.ctx, ts, yPerp, pad2, c2.w, c2.h, ts[0], ts[ts.length - 1], 0, ymax2, "#fb7185", 2.5);
    }

    function populateOrdersAndRenderTab2() {
      const siteKey = document.getElementById("sel-hf-site").value;
      const S = DATA.tab3.sites[siteKey];
      const sel = document.getElementById("sel-hf-order");
      sel.innerHTML = "";
      Object.entries(S.orders).forEach(([k, v], i) => {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = v.label;
        if (i === 1) opt.selected = true;
        sel.appendChild(opt);
      });
      renderTab2();
    }

    function renderTab2() {
      const siteKey = document.getElementById("sel-hf-site").value;
      const S = DATA.tab3.sites[siteKey];
      let ordKey = document.getElementById("sel-hf-order").value;
      if (!S.orders[ordKey]) ordKey = Object.keys(S.orders)[0];
      const O = S.orders[ordKey];
      const angKey = document.getElementById("sel-hf-angle").value;
      const HF = S.high_field_10T[angKey];
      document.getElementById("lbl-hf-ang-leg").textContent = HF.theta_deg + "°";

      document.getElementById("kpi-tab2").innerHTML = `
        <div class="kpi"><div class="k">Internal Field |B_int|</div><div class="v">${O.b_int_norm_T.toFixed(4)} T</div></div>
        <div class="kpi"><div class="k">Vector B_int (x, y, z)</div><div class="v">(${O.b_int_T.map(v => v.toFixed(2)).join(", ")}) T</div></div>
        <div class="kpi"><div class="k">Knight Shift (K_xx, K_zz)</div><div class="v">${S.K_tensor_pct[0][0].toFixed(3)}% / ${S.K_tensor_pct[2][2].toFixed(3)}%</div></div>
        <div class="kpi"><div class="k">Nuclear Spin &amp; Quadrupole</div><div class="v">I = ${S.spin}, ν_Q = ${S.nu_Q_MHz} MHz</div></div>
      `;

      // Left canvas: angular Knight shift K(theta)
      const c1 = setupCanvas("cv-hf-knight");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      const ths = DATA.tab3.thetas_deg;
      const allK = [...S.K_xz_pct, ...S.K_xy_pct];
      const kmin = Math.min(...allK), kmax = Math.max(...allK);
      const span = Math.max(0.05, kmax - kmin);
      drawAxes(c1.ctx, c1.w, c1.h, pad1, 0, 180, kmin - 0.12 * span, kmax + 0.14 * span, "Field Rotation Angle θ (deg)", "Knight Shift K(θ) [%]");
      plotLine(c1.ctx, ths, S.K_xy_pct, pad1, c1.w, c1.h, 0, 180, kmin - 0.12 * span, kmax + 0.14 * span, "#2dd4bf", 2.0, [5, 4]);
      plotLine(c1.ctx, ths, S.K_xz_pct, pad1, c1.w, c1.h, 0, 180, kmin - 0.12 * span, kmax + 0.14 * span, "#38bdf8", 2.5);

      // Right canvas: 10 T quadrupolar-split NMR spectrum
      const c2 = setupCanvas("cv-hf-nmr");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      const fs = DATA.tab3.freq_shifts_MHz;
      const sCur = HF.spectrum;
      const sRef0 = S.high_field_10T["0"].spectrum;
      drawAxes(c2.ctx, c2.w, c2.h, pad2, fs[0], fs[fs.length - 1], 0, 1.12, "Frequency Offset f − γB₀/2π (MHz)", "Normalized 10 T NMR Intensity");
      plotLine(c2.ctx, fs, sRef0, pad2, c2.w, c2.h, fs[0], fs[fs.length - 1], 0, 1.12, "#94a3b8", 1.5, [4, 4]);
      plotLine(c2.ctx, fs, sCur, pad2, c2.w, c2.h, fs[0], fs[fs.length - 1], 0, 1.12, "#fbbf24", 2.4);
    }

    function renderAll() {
      if (activeTab === 0) renderTab0();
      else if (activeTab === 1) renderTab1();
      else renderTab2();
    }

    window.addEventListener("resize", () => requestAnimationFrame(renderAll));
    window.addEventListener("DOMContentLoaded", () => {
      populateOrdersAndRenderTab2();
      renderAll();
    });
  </script>
</body>
</html>
"""


def main() -> None:
    json_path = ROOT / "docs" / "quadrupolar_nqr_cef_results.json"
    html_path = ROOT / "docs" / "quadrupolar_nqr_cef_explorer.html"
    data_raw = json_path.read_text(encoding="utf-8").strip()
    json.loads(data_raw)
    html_out = HTML_TEMPLATE.replace("__DATA_JSON__", data_raw)
    html_path.write_text(html_out, encoding="utf-8")
    print(f"Wrote {html_path} ({html_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
