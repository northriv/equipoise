# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Builds `docs/spectroscopy_arpes_rixs_explorer.html` from the certified solver output
in `docs/spectroscopy_arpes_rixs_results.json`.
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
  <title>Equipoise — Spectroscopy: ARPES, Optical Conductivity, RIXS and Raman</title>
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
    .controls select, .controls input[type="range"] {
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
        <a href="./spectroscopy_arpes_rixs_explorer.html" class="active">ARPES, RIXS &amp; Raman</a>
        <a href="./finite_t_symmetry_crossover_explorer.html">Methods: finite-T solvers &amp; symmetry</a>
        <a href="./verification_map.html">Methods: verification map</a>
      </nav>
      <div class="eq-actions">
        <a href="https://github.com/northriv/equipoise" target="_blank" rel="noopener">GitHub Repository ↗</a>
        <button id="eq-theme-toggle" class="eq-theme-btn" onclick="toggleEquipoiseTheme()">☀ Light</button>
      </div>
    </div>

    <div class="eq-header">
      <h1>Spectroscopy of Correlated Metals and Quantum Magnets: ARPES, Optical Conductivity, RIXS and Raman</h1>
      <p>Forward spectroscopic probes across correlated metals and frustrated quantum magnets: how spin fluctuations renormalize ARPES dispersions and Drude optical conductivity, when core-hole RIXS approaches its ultra-short-lifetime limit, and why Kitaev Majorana Raman scattering is independent of in-plane polarization angle. Each panel states its model and solver below the figure.</p>
    </div>

    <!-- KNOWN-ERROR NOTE: remove here and in the builder once the data are recomputed (docs/audits/AUDIT_HANDOFF.md) -->
    <div class="eq-notice" role="note" style="margin-bottom:13px; padding:10px 14px; border:1px solid var(--border); border-left:4px solid var(--amber); border-radius:8px; background:var(--card-2); font-size:12.8px;">
      <p style="margin:0;"><b>Known error (noted 24 December 2026).</b> The real-frequency results in tab 1 were obtained with a faulty Padé continuation.</p>
      <p style="margin:0; margin-top:6px;">Compared with a corrected continuation of the same FLEX solutions, the ARPES maps <code>A(k, ω)</code> are off by 24 % (<code>U/t = 1.5</code>), 49 % (<code>U/t = 3.0</code>) and 39 % (bilayer) in relative L₁, and <code>σ_xx(Ω)</code> by 2, 9 and 6 %. Do not read line shapes or widths from the maps. In the four-method comparison, the L₁ distances shown for Padé and MaxEnt are too large.</p>
      <p style="margin:0; margin-top:6px;">The DC conductivity changes by about 1 % or less. <code>Z</code>, <code>α_S</code> and the bare bands are not affected, and tabs 2 and 3 do not use this routine. Tab 1 will be recomputed after the code is corrected (details: <a href="https://github.com/northriv/equipoise/blob/main/docs/audits/AUDIT_HANDOFF.md" target="_blank" rel="noopener" style="color:var(--accent)">audit record</a>, WP14).</p>
      <p style="margin:0; margin-top:6px;">In tab 3, the 24-spin <code>S(q, ω)</code> curves at <code>M</code> and <code>K</code> have a separate error: the site positions were a one-dimensional index instead of honeycomb coordinates. A repeated run at <code>h = 0</code> with correct positions gives peaks at <code>M</code> and <code>K</code> that are 13 % and 21 % higher, and moves the <code>M</code> peak from 0.60 to 0.40 meV. The <code>Γ</code> curve does not change. The “doubling drift 0” in the caption was never measured; that run gives 0.11.</p>
    </div>

    <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which panel</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method</th><th>Exact or approximate</th></tr>
          <tr><td>1 · ARPES <code>A(k, ω)</code> &amp; optical <code>σ_xx(Ω)</code></td><td>2D single-layer (<code>U/t = 1.5, 3.0</code>) and bilayer (<code>t_⊥/t = 0.9, U/t = 2.8</code>) Hubbard models (<code>t = 200 meV, t' = −40 meV, k_B T = 18 meV</code>)</td><td>Self-consistent <code>FLEX</code> on a <code>16×16</code> Brillouin-zone mesh (<code>2N = 96</code> Matsubara frequencies); matrix self-energy continued via 80-digit Thiele Padé (<code>η = 32 meV</code>); Wannier-velocity Kubo bubble for <code>σ_xx(Ω)</code></td><td>Approximate: conserving <code>FLEX</code> diagram sum and Padé analytic continuation (<code>C_4</code> isotropy <code>|σ_xx − σ_yy|/σ_xx &lt; 10⁻⁹</code>)</td></tr>
          <tr><td>1 · 4-way causal continuation check</td><td>4-orbital (<code>n_bath = 3</code> chain) Anderson impurity (<code>U_f = 3.2 meV, ε_f = −1.6 meV, T = 15 K</code>)</td><td>Multi-sector Lehmann <code>A_f(ω)</code> vs 80-digit Nevanlinna–Schur (Pick PSD audit), Bryan singular-space MaxEnt (<code>±1σ</code> posterior), and 80-digit Thiele Padé from <code>48</code> positive Matsubara points</td><td>Reference <code>A_f(ω)</code> is exact for the 4-orbital cluster (<code>η = 0.24 meV</code>); the three continuations reconstruct it from <code>G_f(iω_n)</code> alone</td></tr>
          <tr><td>2 · Core-hole RIXS &amp; XAS maps and cuts</td><td>8-site periodic spin-1/2 Heisenberg antiferromagnetic ring (<code>J = 2.0 meV</code>, core-hole bond modulation <code>α_c = −0.85</code>)</td><td>Full <code>2⁸ = 256</code>-state Kramers–Heisenberg core-hole resolvent <code>(E_0 + ω_in − H_int^(j) + iΓ_c)⁻¹</code> (complex BiCGSTAB) vs Ultra-short Core-hole Lifetime (<code>UCL</code>) expansion</td><td><code>Kramers–Heisenberg</code> is exact for the 8-site cluster and core-hole Hamiltonian; <code>UCL</code> is its <code>Γ_c ≫ ||H||</code> asymptotic limit</td></tr>
          <tr><td>3 · Angle-resolved Loudon–Fleury Raman</td><td>2D isotropic Kitaev honeycomb (<code>12×12</code> torus <code>P = 288</code>, plus <code>2×2</code> torus <code>P = 8</code>) vs <code>4×4</code> <code>J₁–J₂</code> square antiferromagnet (<code>P = 16</code>)</td><td>Vortex-free Majorana BdG averaged over degenerate ground-state homology twists (<code>P = 288</code>), co-tree parity-projected Majorana vs full-<code>2⁸</code> spin ED (<code>P = 8</code>), and full-<code>2¹⁶ = 65,536</code> Lanczos ED (<code>P = 16</code>)</td><td><code>P = 8</code> and <code>P = 16</code> are exact for their clusters (<code>Majorana ↔ Spin ED</code> diff <code>&lt; 10⁻¹³</code>); <code>P = 288</code> is exact in the vortex-free ground manifold</td></tr>
          <tr><td>3 · 24-spin <code>T = 0</code> <code>S(q, ω)</code> &amp; 3-way check</td><td>2D Kitaev honeycomb <code>4×3</code> cylinder (<code>P = 24, 2²⁴</code> states) in a <code>[111]</code> field; <code>2×2</code> <code>J-K-Γ</code> torus (<code>P = 8</code>) validation</td><td><code>CAMPS</code> Clifford disentangling (<code>χ_gs = 20</code>) + Weyl-bounded Jackson-Chebyshev MPS (<code>χ_dyn = 24, N_cheb = 72</code>), checked at <code>P = 8</code> against exact Lanczos ED and 2-site TDVP</td><td>Variational tensor-network approximation at <code>P = 24</code>; <code>P = 8</code> overlay measures agreement across three independent algorithms</td></tr>
        </table>
      </div>
    </details>

    <div class="tabs">
      <button class="tab-btn active" onclick="setTab(0)">1. ARPES and optical conductivity of a spin-fluctuation metal</button>
      <button class="tab-btn" onclick="setTab(1)">2. RIXS and XAS: role of the core-hole lifetime</button>
      <button class="tab-btn" onclick="setTab(2)">3. Magnetic Raman scattering and the dynamical structure factor</button>
    </div>

    <!-- TAB 0: FLEX ARPES, OPTICAL & ANALYTIC CONTINUATION -->
    <div class="tab-pane active" id="pane-0">
      <div class="controls">
        <label>Correlated Metal Regime:
          <select id="sel-flex-regime" onchange="renderTab0()">
            <option value="u1p5">Single-Layer Hubbard U/t = 1.5 (Weakly Correlated Fermi Liquid)</option>
            <option value="u3p0" selected>Single-Layer Hubbard U/t = 3.0 (Spin-Fluctuation Renormalized Metal)</option>
            <option value="bilayer">Bilayer Hubbard t_⊥/t = 0.90, U/t = 2.8 (Bonding / Antibonding Bands)</option>
          </select>
        </label>
        <label>Right panel:
          <select id="sel-flex-right" onchange="renderTab0()">
            <option value="optical">Optical conductivity σ_xx(Ω) across all three regimes</option>
            <option value="continuation">4-way Matsubara continuation check (Exact Lehmann vs Nevanlinna / MaxEnt / Padé)</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab0"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-arpes">ARPES spectral function A(k, ω) along Γ → X → M → Γ</h3>
          <p>Antiferromagnetic spin fluctuations flatten the quasiparticle dispersion near the Fermi level (<code>ω = 0</code>, horizontal dashed line) relative to the bare tight-binding band (cyan dashed curve) and broaden states away from <code>E_F</code>. In the bilayer model, interlayer hopping <code>t_⊥</code> splits the spectrum into bonding and antibonding sheets.</p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">This map contains a known error; see the note at the top of the page.</p>
          <canvas id="cv-arpes" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#fbbf24"></i>High A(k, ω) Quasiparticle Intensity</span>
            <span><i class="sw" style="background:#38bdf8"></i>Bare Unrenormalized Band ξ₀(k) (dashed)</span>
          </div>
          <div class="method"><b>Model</b> 2D single-layer or bilayer square-lattice Hubbard model (<code>t = 200 meV, t' = −40 meV, k_B T = 18 meV</code>). <b>Method</b> self-consistent <code>FLEX</code> on a <code>16×16</code> mesh; matrix self-energy continued with 80-digit Thiele Padé (<code>η = 32 meV</code>) before Dyson inversion. <b>Status</b> approximate (<code>FLEX</code> + Padé continuation). <b>Code</b> <code>analytic_continuation.flex_real_frequency_arpes</code></div>
        </div>
        <div class="card">
          <h3 id="title-flex-right">Optical conductivity σ_xx(Ω) [S/cm]</h3>
          <p id="desc-flex-right"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">Both views of this panel are affected by a known error; see the note at the top of the page.</p>
          <canvas id="cv-flex-right" width="580" height="320"></canvas>
          <div class="legend" id="leg-flex-right"></div>
          <div class="method" id="meth-flex-right"></div>
        </div>
      </div>
    </div>

    <!-- TAB 1: RIXS & XAS -->
    <div class="tab-pane" id="pane-1">
      <div class="controls">
        <label>Core-Hole Lifetime Width Γ_c:
          <select id="sel-rixs-gamma" onchange="renderTab1()">
            <option value="1.2">Γ_c = 1.2 meV (Resonant Long-Lived Core Hole: Beyond UCL)</option>
            <option value="4.0" selected>Γ_c = 4.0 meV (Intermediate Core-Hole Lifetime)</option>
            <option value="25.0">Γ_c = 25.0 meV (Short-Lived Core Hole → Converges to UCL)</option>
          </select>
        </label>
        <label>X-Ray Polarization:
          <select id="sel-rixs-pol" onchange="renderTab1()">
            <option value="mixed" selected>Oblique (SC ΔS = 0 + NSC ΔS = 1 Active)</option>
            <option value="parallel">Parallel σ–σ' (Pure ΔS = 0 Two-Magnon Bimagnon)</option>
            <option value="crossed">Crossed σ–π' (Pure ΔS = 1 Spin-Flip Continuum)</option>
          </select>
        </label>
        <label>Left map:
          <select id="sel-rixs-map" onchange="renderTab1()">
            <option value="q_map">Momentum–loss map I_RIXS(q, ω_loss)</option>
            <option value="win_map">Resonant XAS &amp; (ω_in, ω_loss) map at q = π/2 (Γ_c = 1.2 meV)</option>
          </select>
        </label>
        <label>Line-cut q:
          <select id="sel-rixs-q" onchange="renderTab1()">
            <option value="0">q = 0 (Zone Center: SC &amp; NSC Vanish by Conservation)</option>
            <option value="1">q = π/4</option>
            <option value="2" selected>q = π/2 (Peak 1D Bimagnon &amp; Spinon Weight)</option>
            <option value="3">q = 3π/4</option>
            <option value="4">q = π (Zone Boundary: 1D NN SC Vanishes, NSC Peaks)</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab1"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-rixs-left">Kramers–Heisenberg RIXS dispersion map Γ_c² · I_RIXS(q, ω_loss)</h3>
          <p id="desc-rixs-left"></p>
          <canvas id="cv-rixs-left" width="580" height="320"></canvas>
          <div class="legend" id="leg-rixs-left"></div>
          <div class="method" id="meth-rixs-left"></div>
        </div>
        <div class="card">
          <h3 id="title-rixs-right">Kramers–Heisenberg vs UCL line cut at fixed momentum q</h3>
          <p>Solid curves show the full intermediate-state core-hole calculation (<code>Kramers–Heisenberg</code>); dashed curves show the Ultra-short Core-hole Lifetime (<code>UCL</code>) approximation. As <code>Γ_c</code> increases from <code>1.2</code> to <code>25 meV</code>, the full resonant cross-section converges quantitatively onto <code>UCL</code> in both spin-conserving (<code>ΔS = 0</code>) and spin-flip (<code>ΔS = 1</code>) channels.</p>
          <canvas id="cv-rixs-right" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>KH Total (solid) vs UCL Total (dashed)</span>
            <span><i class="sw" style="background:#2dd4bf"></i>SC ΔS = 0 Bimagnon</span>
            <span><i class="sw" style="background:#fb7185"></i>NSC ΔS = 1 Spin-Flip</span>
          </div>
          <div class="method"><b>Model</b> periodic 8-site spin-1/2 Heisenberg ring (<code>J = 2.0 meV, α_c = −0.85</code>). <b>Method</b> full <code>2⁸ = 256</code>-state Kramers–Heisenberg core-hole resolvent vs leading <code>1/Γ_c</code> UCL expansion (<code>η = 0.22 meV</code>). <b>Status</b> KH exact for the 8-site cluster; UCL asymptotic. <b>Code</b> <code>rixs_raman.compare_rixs_kramers_heisenberg_and_ucl</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 2: RAMAN & BEYOND-ED CAMPS S(q, w) -->
    <div class="tab-pane" id="pane-2">
      <div class="controls">
        <label>Crossed Raman Angle θ:
          <input type="range" id="rng-raman-angle" min="0" max="6" step="1" value="0" oninput="renderTab2()" />
          <span id="lbl-raman-angle" style="font-family:ui-monospace,monospace;color:var(--accent);min-width:38px;">0°</span>
        </label>
        <label>Left view:
          <select id="sel-raman-mode" onchange="renderTab2()">
            <option value="angle">Angle scan: 12×12 Kitaev Majorana continuum vs 4×4 J₁–J₂ square magnet</option>
            <option value="parity8">Exact check: 2×2 anisotropic Kitaev Free-Majorana BdG vs Full-2⁸ Spin ED</option>
          </select>
        </label>
        <label>Right panel:
          <select id="sel-camps-h" onchange="renderTab2()">
            <option value="0.00">24-Spin CAMPS S(q, ω) at h_[111] = 0.00 (Zero-Field Kitaev)</option>
            <option value="0.15" selected>24-Spin CAMPS S(q, ω) at h_[111] = 0.15 (Field-Perturbed)</option>
            <option value="0.45">24-Spin CAMPS S(q, ω) at h_[111] = 0.45 (Partially Polarized)</option>
            <option value="verify8">3-Way Solver Check (P = 8 J-K-Γ + Field: Lanczos ED vs Chebyshev-MPS vs TDVP2)</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab2"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-raman">Polarization-angle Loudon–Fleury Raman intensity I(ω; θ) / site</h3>
          <p id="desc-raman"></p>
          <canvas id="cv-raman" width="580" height="320"></canvas>
          <div class="legend" id="leg-raman"></div>
          <div class="method" id="meth-raman"></div>
        </div>
        <div class="card">
          <h3 id="title-camps-sqw">24-spin (4×3 cylinder, 2²⁴ states) T = 0 CAMPS dynamical structure factor S(q, ω)</h3>
          <p id="desc-camps-sqw"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The <code>M</code> and <code>K</code> curves of the 24-spin views contain a known error; see the note at the top of the page.</p>
          <canvas id="cv-camps-sqw" width="580" height="320"></canvas>
          <div class="legend" id="leg-camps-sqw"></div>
          <div class="method" id="meth-camps-sqw"></div>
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

    function drawAxes(ctx, w, h, pad, xmin, xmax, ymin, ymax, xlabel, ylabel, customXTicks) {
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
        const txt = (Math.abs(val) >= 100) ? val.toFixed(0) : ((Math.abs(val) < 1e-2 && val !== 0) ? val.toExponential(1) : val.toFixed(2));
        ctx.fillText(txt, pad.l - 8, y + 4.5);
      }
      if (customXTicks && customXTicks.length > 0) {
        customXTicks.forEach((tk) => {
          const x = pad.l + ((tk.x - xmin) / Math.max(1e-12, xmax - xmin)) * (w - pad.l - pad.r);
          ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
          ctx.textAlign = "center";
          ctx.fillText(tk.label, x, h - pad.b + 19);
        });
      } else {
        for (let i = 0; i <= 4; i++) {
          const x = pad.l + (w - pad.l - pad.r) * (i / 4);
          ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
          const val = xmin + (xmax - xmin) * (i / 4);
          ctx.textAlign = "center";
          ctx.fillText(Math.abs(xmax - xmin) >= 80 ? val.toFixed(0) : val.toFixed(1), x, h - pad.b + 19);
        }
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

    function heatColor(u) {
      const c = Math.max(0, Math.min(1, u));
      const r = Math.round(14 + 240 * Math.pow(c, 0.72));
      const g = Math.round(22 + 185 * Math.pow(c, 1.25));
      const b = Math.round(52 + 160 * Math.sin(Math.PI * Math.min(0.82, c)));
      return `rgb(${r},${g},${b})`;
    }

    function drawHeatColorbar(ctx, w, h, pad, vmax, unitLabel) {
      const fg = cssVar("--fg"), muted = cssVar("--muted"), grid = cssVar("--grid");
      const xBar = w - pad.r + 14;
      const yTop = pad.t;
      const barW = 13;
      const barH = h - pad.t - pad.b;
      const nSlices = 100;
      ctx.save();
      for (let k = 0; k < nSlices; k++) {
        const frac = 1.0 - (k + 0.5) / nSlices;
        ctx.fillStyle = heatColor(frac);
        ctx.fillRect(xBar, yTop + (k / nSlices) * barH, barW, Math.ceil(barH / nSlices) + 0.5);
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
        const val = vmax * (1.0 - i / 4);
        ctx.beginPath(); ctx.moveTo(xBar + barW, y); ctx.lineTo(xBar + barW + 4, y); ctx.stroke();
        let lbl;
        if (val === 0) lbl = "0.00";
        else if (vmax < 0.05) lbl = val.toExponential(1);
        else if (vmax < 1.0) lbl = val.toFixed(3);
        else lbl = val.toFixed(2);
        ctx.fillText(lbl, xBar + barW + 6, y + 4.5);
      }
      ctx.fillStyle = fg;
      ctx.font = "600 12.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(unitLabel, w - 6, yTop - 8);
      ctx.restore();
    }

    function renderTab0() {
      const regKey = document.getElementById("sel-flex-regime").value;
      const rightMode = document.getElementById("sel-flex-right").value;
      const T1 = DATA.tab1;
      const R = T1.regimes[regKey];
      const AC = T1.continuation;

      document.getElementById("kpi-tab0").innerHTML = `
        <div class="kpi"><div class="k">Antinodal Quasiparticle Z_X</div><div class="v">${R.z_antinode.toFixed(3)} (U/t = ${R.U_over_t})</div></div>
        <div class="kpi"><div class="k">FLEX Spin Stoner α_S</div><div class="v">${R.alpha_spin.toFixed(4)}</div></div>
        <div class="kpi"><div class="k">DC Conductivity σ_xx(0)</div><div class="v">${R.dc_sigma_S_cm.toFixed(1)} S/cm</div></div>
        <div class="kpi"><div class="k">Nevanlinna Pick λ_min / C₄ Diff</div><div class="v">${AC.pick_min_eig.toExponential(1)} / ${R.c4_isotropy_residual_S_cm.toExponential(1)}</div></div>
      `;

      // Left canvas: 2D ARPES heatmap A(k, w)
      const c1 = setupCanvas("cv-arpes");
      const pad1 = { l: 74, r: 96, t: 26, b: 46 };
      const ws = T1.omegas_arpes_meV;
      const akw = R.arpes_akw;
      const nk = akw.length, nw = ws.length;
      let amax = 1e-9;
      for (let ik = 0; ik < nk; ik++) for (let iw = 0; iw < nw; iw++) amax = Math.max(amax, akw[ik][iw]);
      const cw = (c1.w - pad1.l - pad1.r) / Math.max(1, nk - 1);
      const ch = (c1.h - pad1.t - pad1.b) / nw;
      for (let ik = 0; ik < nk - 1; ik++) {
        for (let iw = 0; iw < nw; iw++) {
          const val = 0.5 * (akw[ik][iw] + akw[ik + 1][iw]);
          c1.ctx.fillStyle = heatColor(val / amax);
          const px = pad1.l + ik * cw;
          const py = pad1.t + (nw - 1 - iw) * ch;
          c1.ctx.fillRect(px, py, Math.ceil(cw + 0.5), Math.ceil(ch + 0.5));
        }
      }
      const xticks = T1.k_labels.map(o => ({ x: o.idx, label: o.text }));
      drawAxes(c1.ctx, c1.w, c1.h, pad1, 0, nk - 1, ws[0], ws[nw - 1], "Brillouin-Zone Cut k", "Binding Energy ħω − μ (meV)", xticks);
      drawHeatColorbar(c1.ctx, c1.w, c1.h, pad1, amax, "A(k,ω) [meV⁻¹]");
      // Overlay bare band(s)
      const nBands = R.bare_bands_meV[0].length;
      const kIdxArr = Array.from({ length: nk }, (_, i) => i);
      for (let ib = 0; ib < nBands; ib++) {
        const bCurve = R.bare_bands_meV.map(row => row[ib]);
        plotLine(c1.ctx, kIdxArr, bCurve, pad1, c1.w, c1.h, 0, nk - 1, ws[0], ws[nw - 1], "#38bdf8", 1.8, [5, 4]);
      }

      // Right canvas: Optical conductivity OR 4-way analytic continuation
      const c2 = setupCanvas("cv-flex-right");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      if (rightMode === "optical") {
        document.getElementById("title-flex-right").textContent = "Kubo-Greenwood optical conductivity σ_xx(Ω) [S/cm]";
        document.getElementById("desc-flex-right").innerHTML = "Stronger correlation (<code>U/t = 1.5 → 3.0</code>) suppresses the low-frequency Drude weight as spin-fluctuation scattering shortens the quasiparticle lifetime, transferring spectral weight to an incoherent mid-infrared tail. The highlighted curve matches the selected ARPES panel.";
        document.getElementById("leg-flex-right").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>Single-Layer U/t = 1.5</span>
          <span><i class="sw" style="background:#fb7185"></i>Single-Layer U/t = 3.0</span>
          <span><i class="sw" style="background:#2dd4bf"></i>Bilayer t_⊥/t = 0.9, U/t = 2.8</span>
        `;
        document.getElementById("meth-flex-right").innerHTML = '<b>Model</b> same three Hubbard regimes (lattice constant <code>a = 3.85 Å</code>). <b>Method</b> full <code>16×16</code> Brillouin-zone Wannier-velocity Kubo bubble evaluated from the continued <code>FLEX</code> Green’s function. <b>Status</b> approximate (<code>q = 0</code> dressed bubble without vertex corrections; <code>C_4</code> residual <code>|σ_xx − σ_yy|/σ_xx &lt; 10⁻⁹</code>). <b>Code</b> <code>analytic_continuation.flex_real_frequency_arpes</code>';
        const wOpt = T1.omegas_opt_meV;
        const s1 = T1.regimes.u1p5.sigma_xx_S_cm;
        const s2 = T1.regimes.u3p0.sigma_xx_S_cm;
        const s3 = T1.regimes.bilayer.sigma_xx_S_cm;
        const ymax = Math.max(...s1, ...s2, ...s3) * 1.10;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, wOpt[0], wOpt[wOpt.length - 1], 0, ymax, "Photon Frequency ħΩ (meV)", "Re σ_xx(Ω) [S/cm]");
        plotLine(c2.ctx, wOpt, s1, pad2, c2.w, c2.h, wOpt[0], wOpt[wOpt.length - 1], 0, ymax, "#38bdf8", regKey === "u1p5" ? 3.0 : 1.7);
        plotLine(c2.ctx, wOpt, s2, pad2, c2.w, c2.h, wOpt[0], wOpt[wOpt.length - 1], 0, ymax, "#fb7185", regKey === "u3p0" ? 3.0 : 1.7);
        plotLine(c2.ctx, wOpt, s3, pad2, c2.w, c2.h, wOpt[0], wOpt[wOpt.length - 1], 0, ymax, "#2dd4bf", regKey === "bilayer" ? 3.0 : 1.7);
      } else {
        document.getElementById("title-flex-right").textContent = "4-way causal Matsubara continuation vs exact Lehmann spectrum";
        document.getElementById("desc-flex-right").innerHTML = `Reconstructing the local spectral density <code>A_f(ω)</code> of a particle-hole-symmetric Anderson impurity (<code>U_f = 3.2 meV, T = 15 K</code>) solely from <code>48</code> Matsubara points <code>G_f(iω_n)</code>: all three causal methods recover the central Kondo peak and Hubbard sidebands (L₁ distances vs exact Lehmann: Nevanlinna <code>${AC.l1_nevanlinna}</code>, MaxEnt <code>${AC.l1_maxent}</code>, Padé <code>${AC.l1_pade}</code>).`;
        document.getElementById("leg-flex-right").innerHTML = `
          <span><i class="sw" style="background:#e2e8f0"></i>Exact Multi-Sector Lehmann</span>
          <span><i class="sw" style="background:#38bdf8"></i>80-Digit Nevanlinna (Pick PSD)</span>
          <span><i class="sw" style="background:#2dd4bf"></i>Bryan SVD MaxEnt (±1σ shaded)</span>
          <span><i class="sw" style="background:#fbbf24"></i>80-Digit Thiele Padé</span>
        `;
        document.getElementById("meth-flex-right").innerHTML = '<b>Model</b> 4-orbital (<code>n_bath = 3</code>) Anderson impurity. <b>Method</b> exact multi-sector Lehmann reference (<code>η = 0.24 meV</code>) vs Nevanlinna–Schur, Bryan MaxEnt, and Thiele Padé. <b>Status</b> Lehmann reference is exact for the 4-orbital Hamiltonian; continuations solve the ill-posed inverse problem from <code>iω_n</code>. <b>Code</b> <code>analytic_continuation.compare_analytic_continuation_methods</code>';
        const wc = AC.omegas_meV;
        const ymax = Math.max(...AC.exact_lehmann, ...AC.nevanlinna, ...AC.maxent, ...AC.pade) * 1.15;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, wc[0], wc[wc.length - 1], 0, ymax, "Frequency ħω (meV)", "Impurity Spectral Density A_f(ω) [meV⁻¹]");
        plotBand(c2.ctx, wc, AC.maxent, AC.maxent_err, pad2, c2.w, c2.h, wc[0], wc[wc.length - 1], 0, ymax, "rgba(45, 212, 191, 0.22)");
        plotLine(c2.ctx, wc, AC.exact_lehmann, pad2, c2.w, c2.h, wc[0], wc[wc.length - 1], 0, ymax, cssVar("--fg"), 2.6);
        plotLine(c2.ctx, wc, AC.nevanlinna, pad2, c2.w, c2.h, wc[0], wc[wc.length - 1], 0, ymax, "#38bdf8", 2.1);
        plotLine(c2.ctx, wc, AC.maxent, pad2, c2.w, c2.h, wc[0], wc[wc.length - 1], 0, ymax, "#2dd4bf", 2.1);
        plotLine(c2.ctx, wc, AC.pade, pad2, c2.w, c2.h, wc[0], wc[wc.length - 1], 0, ymax, "#fbbf24", 1.9, [5, 3]);
      }
    }

    function renderTab1() {
      const gamKey = document.getElementById("sel-rixs-gamma").value;
      const polKey = document.getElementById("sel-rixs-pol").value;
      const mapMode = document.getElementById("sel-rixs-map").value;
      const iq = parseInt(document.getElementById("sel-rixs-q").value, 10);
      const T2 = DATA.tab2;
      const G = T2.runs[polKey].by_gamma[gamKey];
      const wl = T2.omega_loss_meV;

      document.getElementById("kpi-tab1").innerHTML = `
        <div class="kpi"><div class="k">KH vs UCL Total Rel. L₂</div><div class="v">${(100 * G.rel_l2_total).toFixed(2)}% (Γ_c = ${gamKey} meV)</div></div>
        <div class="kpi"><div class="k">SC (ΔS = 0) Rel. L₂ Diff</div><div class="v">${polKey === "crossed" ? "0 (forbidden)" : (100 * G.rel_l2_sc).toFixed(2) + "%"}</div></div>
        <div class="kpi"><div class="k">NSC (ΔS = 1) Rel. L₂ Diff</div><div class="v">${polKey === "parallel" ? "0 (forbidden)" : (100 * G.rel_l2_nsc).toFixed(2) + "%"}</div></div>
        <div class="kpi"><div class="k">Selected Momentum q</div><div class="v">${T2.q_labels[iq]} (L = 8 Ring, J = 2 meV)</div></div>
      `;

      // Left canvas: 2D (q, omega_loss) map OR resonant (omega_in, omega_loss) + XAS map
      const c1 = setupCanvas("cv-rixs-left");
      const pad1 = { l: 74, r: 96, t: 26, b: 46 };
      if (mapMode === "q_map") {
        document.getElementById("title-rixs-left").textContent = `Kramers–Heisenberg RIXS dispersion map Γ_c² · I_RIXS(q, ω_loss) [Γ_c = ${gamKey} meV]`;
        document.getElementById("desc-rixs-left").innerHTML = "In parallel polarization (<code>σ–σ'</code>) only spin-conserving two-magnon excitations appear, vanishing at both <code>q = 0</code> (total Hamiltonian conservation) and <code>q = π</code> (1D nearest-neighbor bond cancellation) in the UCL limit. Crossed polarization (<code>σ–π'</code>) isolates the <code>ΔS = 1</code> spin-flip continuum peaking at <code>q = π</code>.";
        document.getElementById("leg-rixs-left").innerHTML = `<span><i class="sw" style="background:#fbbf24"></i>High RIXS Intensity</span><span><i class="sw" style="background:#38bdf8"></i>Vertical line: selected line-cut momentum q = ${T2.q_labels[iq]}</span>`;
        document.getElementById("meth-rixs-left").innerHTML = '<b>Model</b> 8-site periodic Heisenberg ring (<code>J = 2.0 meV, α_c = −0.85</code>). <b>Method</b> full <code>2⁸ = 256</code>-state Kramers–Heisenberg core-hole resolvent at <code>ω_in = 0</code>. <b>Status</b> exact for the 8-site cluster. <b>Code</b> <code>rixs_raman.compute_rixs_spectrum</code>';
        const mat = G.kh_total; // (5, N_wl)
        const nq = mat.length, nw = wl.length;
        let vmax = 1e-9;
        for (let i = 0; i < nq; i++) for (let j = 0; j < nw; j++) vmax = Math.max(vmax, mat[i][j]);
        const nInterp = 33;
        const cw = (c1.w - pad1.l - pad1.r) / nInterp;
        const ch = (c1.h - pad1.t - pad1.b) / nw;
        for (let ii = 0; ii < nInterp; ii++) {
          const fq = (ii / (nInterp - 1)) * (nq - 1);
          const i0 = Math.min(nq - 2, Math.floor(fq));
          const t = fq - i0;
          for (let j = 0; j < nw; j++) {
            const v = (1 - t) * mat[i0][j] + t * mat[i0 + 1][j];
            c1.ctx.fillStyle = heatColor(v / vmax);
            c1.ctx.fillRect(pad1.l + ii * cw, pad1.t + (nw - 1 - j) * ch, Math.ceil(cw + 0.5), Math.ceil(ch + 0.5));
          }
        }
        const qt = T2.q_labels.map((lb, idx) => ({ x: idx / (nq - 1), label: lb }));
        drawAxes(c1.ctx, c1.w, c1.h, pad1, 0, 1, wl[0], wl[nw - 1], "Momentum Transfer q", "Energy Loss ħω_loss (meV)", qt);
        drawHeatColorbar(c1.ctx, c1.w, c1.h, pad1, vmax, "Γ_c² I [meV]");
        const xSel = pad1.l + (iq / (nq - 1)) * (c1.w - pad1.l - pad1.r);
        c1.ctx.strokeStyle = "#38bdf8"; c1.ctx.lineWidth = 1.8; c1.ctx.setLineDash([4, 3]);
        c1.ctx.beginPath(); c1.ctx.moveTo(xSel, pad1.t); c1.ctx.lineTo(xSel, c1.h - pad1.b); c1.ctx.stroke();
        c1.ctx.setLineDash([]);
      } else {
        document.getElementById("title-rixs-left").textContent = "Resonant incident-detuning RIXS map I(ω_in, ω_loss) & XAS profile at q = π/2";
        document.getElementById("desc-rixs-left").innerHTML = "Sweeping the incident photon detuning <code>ω_in</code> across the core-hole absorption threshold (cyan curve: XAS optical-theorem intensity <code>I_XAS(ω_in)</code>) lights up distinct intermediate core-hole eigenstates at <code>Γ_c = 1.2 meV</code>.";
        document.getElementById("leg-rixs-left").innerHTML = '<span><i class="sw" style="background:#fbbf24"></i>Resonant RIXS Intensity I(ω_in, ω_loss)</span><span><i class="sw" style="background:#38bdf8"></i>Overlaid XAS Absorption Curve I_XAS(ω_in) (scaled)</span>';
        document.getElementById("meth-rixs-left").innerHTML = '<b>Model</b> same 8-site Heisenberg ring at <code>q = π/2, Γ_c = 1.2 meV</code> (oblique polarization). <b>Method</b> 25-detuning Kramers–Heisenberg resolvent scan + XAS optical theorem <code>−(1/π) Im ⟨0|(z_c − H_int)⁻¹|0⟩</code>. <b>Status</b> exact for the 8-site cluster. <b>Code</b> <code>rixs_raman.compute_rixs_spectrum</code>';
        const win = T2.omega_in_scan_meV;
        const rmap = T2.resonant_map_q_half_pi; // (N_win, N_wl)
        const nwin = win.length, nw = wl.length;
        let vmax = 1e-9;
        for (let i = 0; i < nwin; i++) for (let j = 0; j < nw; j++) vmax = Math.max(vmax, rmap[i][j]);
        const cw = (c1.w - pad1.l - pad1.r) / nwin, ch = (c1.h - pad1.t - pad1.b) / nw;
        for (let i = 0; i < nwin; i++) {
          for (let j = 0; j < nw; j++) {
            c1.ctx.fillStyle = heatColor(rmap[i][j] / vmax);
            c1.ctx.fillRect(pad1.l + i * cw, pad1.t + (nw - 1 - j) * ch, Math.ceil(cw + 0.5), Math.ceil(ch + 0.5));
          }
        }
        drawAxes(c1.ctx, c1.w, c1.h, pad1, win[0], win[nwin - 1], wl[0], wl[nw - 1], "Incident Photon Detuning ħω_in (meV)", "Energy Loss ħω_loss (meV)");
        drawHeatColorbar(c1.ctx, c1.w, c1.h, pad1, vmax, "I_RIXS [meV⁻¹]");
        const xmaxXas = Math.max(...T2.xas_intensity, 1e-9);
        const xasScaled = T2.xas_intensity.map(v => (v / xmaxXas) * (0.85 * wl[nw - 1]));
        plotLine(c1.ctx, win, xasScaled, pad1, c1.w, c1.h, win[0], win[nwin - 1], wl[0], wl[nw - 1], "#38bdf8", 2.4);
      }

      // Right canvas: KH vs UCL line cut at `iq`
      const c2 = setupCanvas("cv-rixs-right");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      document.getElementById("title-rixs-right").textContent = `Kramers–Heisenberg vs UCL at q = ${T2.q_labels[iq]} (scaled by Γ_c²)`;
      const kt = G.kh_total[iq], ks = G.kh_sc[iq], kn = G.kh_nsc[iq];
      const ut = G.ucl_total[iq], us = G.ucl_sc[iq], un = G.ucl_nsc[iq];
      const ymax = Math.max(1e-5, ...kt, ...ut, ...ks, ...kn) * 1.15;
      drawAxes(c2.ctx, c2.w, c2.h, pad2, wl[0], wl[wl.length - 1], 0, ymax, "Energy Loss ħω_loss (meV)", "Scaled Intensity Γ_c² · I_RIXS [meV]");
      plotLine(c2.ctx, wl, kt, pad2, c2.w, c2.h, wl[0], wl[wl.length - 1], 0, ymax, "#38bdf8", 2.5);
      plotLine(c2.ctx, wl, ut, pad2, c2.w, c2.h, wl[0], wl[wl.length - 1], 0, ymax, "#38bdf8", 2.0, [5, 4]);
      plotLine(c2.ctx, wl, ks, pad2, c2.w, c2.h, wl[0], wl[wl.length - 1], 0, ymax, "#2dd4bf", 1.9);
      plotLine(c2.ctx, wl, us, pad2, c2.w, c2.h, wl[0], wl[wl.length - 1], 0, ymax, "#2dd4bf", 1.6, [4, 3]);
      plotLine(c2.ctx, wl, kn, pad2, c2.w, c2.h, wl[0], wl[wl.length - 1], 0, ymax, "#fb7185", 1.9);
      plotLine(c2.ctx, wl, un, pad2, c2.w, c2.h, wl[0], wl[wl.length - 1], 0, ymax, "#fb7185", 1.6, [4, 3]);
    }

    function renderTab2() {
      const aIdx = parseInt(document.getElementById("rng-raman-angle").value, 10);
      const ramMode = document.getElementById("sel-raman-mode").value;
      const hKey = document.getElementById("sel-camps-h").value;
      const T3 = DATA.tab3;
      const theta = T3.angles_deg[aIdx];
      document.getElementById("lbl-raman-angle").textContent = theta + "°";

      const C24 = T3.camps24_by_h[hKey === "verify8" ? "0.15" : hKey];
      document.getElementById("kpi-tab2").innerHTML = `
        <div class="kpi"><div class="k">Kitaev E_g Angle Anisotropy</div><div class="v">${T3.kitaev288_anisotropy_ratio.toExponential(1)} (Isotropic)</div></div>
        <div class="kpi"><div class="k">Kitaev Majorana vs 2⁸ Spin ED</div><div class="v">${T3.kitaev8_maj_vs_ed_max_diff.toExponential(2)} max |ΔI|</div></div>
        <div class="kpi"><div class="k">24-Spin CAMPS E₀ / Site</div><div class="v">${C24.e0_per_site_meV.toFixed(4)} meV (${C24.clifford_gates} gates)</div></div>
        <div class="kpi"><div class="k">P = 8 3-Way Static S(q) Diff</div><div class="v">${T3.three_way_p8.max_static_sq_diff.toExponential(2)}</div></div>
      `;

      // Left canvas: Raman
      const c1 = setupCanvas("cv-raman");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      const wr = T3.omegas_raman_meV;
      if (ramMode === "angle") {
        document.getElementById("title-raman").textContent = `Crossed-polarization Loudon–Fleury Raman I(ω; θ = ${theta}°) / site`;
        document.getElementById("desc-raman").innerHTML = `On the isotropic honeycomb Kitaev lattice (cyan), the <code>E_g</code> symmetry decomposition makes the two-Majorana continuum strictly independent of in-plane polarization angle <code>θ</code>. On the <code>C_4</code>-symmetric <code>4×4</code> <code>J₁–J₂</code> square antiferromagnet (coral; faint dashed = <code>θ = 45° B_1g</code> reference), rotating <code>θ</code> from <code>0°</code> (<code>B_2g</code>) to <code>45°</code> (<code>B_1g</code> two-magnon peak) modulates the spectrum by <code>${(100 * T3.square16_anisotropy_ratio).toFixed(1)}%</code>.`;
        document.getElementById("leg-raman").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>12×12 Kitaev Spin Liquid (P = 288, θ = ${theta}°)</span>
          <span><i class="sw" style="background:#fb7185"></i>4×4 Square J₁–J₂ Magnet (P = 16, θ = ${theta}°)</span>
          <span><i class="sw" style="background:#94a3b8"></i>Square θ = 45° B₁g Peak Reference (dashed)</span>
        `;
        document.getElementById("meth-raman").innerHTML = '<b>Model</b> 2D isotropic Kitaev torus (<code>12×12, P = 288, K = −4 meV</code>) vs <code>4×4</code> periodic <code>J₁–J₂</code> square magnet (<code>P = 16, J₁ = 1.8, J₂ = 0.35 meV</code>). <b>Method</b> Loudon–Fleury exchange Raman; vortex-free Majorana BdG averaged over degenerate ground-state homology twists (<code>P = 288</code>) and full-<code>2¹⁶ = 65,536</code> Lanczos ED (<code>P = 16</code>). <b>Status</b> exact in vortex-free manifold (Kitaev) and exact on 16-site cluster (square). <b>Code</b> <code>rixs_raman.scan_raman_polarization_angle</code>';
        const yKit = T3.kitaev288_by_angle[aIdx];
        const ySq = T3.square16_by_angle[aIdx];
        const ySq45 = T3.square16_by_angle[3];
        const ymax = Math.max(...yKit, ...T3.square16_by_angle.flat()) * 1.12;
        drawAxes(c1.ctx, c1.w, c1.h, pad1, wr[0], wr[wr.length - 1], 0, ymax, "Raman Shift ħω (meV)", "Raman Intensity I(ω) / site");
        plotLine(c1.ctx, wr, ySq45, pad1, c1.w, c1.h, wr[0], wr[wr.length - 1], 0, ymax, "#94a3b8", 1.5, [4, 4]);
        plotLine(c1.ctx, wr, ySq, pad1, c1.w, c1.h, wr[0], wr[wr.length - 1], 0, ymax, "#fb7185", 2.4);
        plotLine(c1.ctx, wr, yKit, pad1, c1.w, c1.h, wr[0], wr[wr.length - 1], 0, ymax, "#38bdf8", 2.5);
      } else {
        document.getElementById("title-raman").textContent = "Exact representation equivalence: Free-Majorana BdG vs Full-2⁸ Spin ED";
        document.getElementById("desc-raman").innerHTML = `On an anisotropic <code>2×2</code> Kitaev torus (<code>K_x = −2.8, K_y = −3.2, K_z = −5.2 meV</code>), summing the 2-Majorana BdG Raman cross-section over co-tree gauge sectors with Kitaev’s fermion-parity projection <code>D_j = +1</code> matches unreduced <code>2⁸ = 256</code>-state spin exact diagonalization to <code>${T3.kitaev8_maj_vs_ed_max_diff.toExponential(2)}</code>.`;
        document.getElementById("leg-raman").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>Co-Tree Parity-Projected Free-Majorana BdG (solid)</span>
          <span><i class="sw" style="background:#fbbf24"></i>Unreduced Full-2⁸ Quantum Spin ED (dots)</span>
        `;
        document.getElementById("meth-raman").innerHTML = '<b>Model</b> anisotropic <code>2×2</code> periodic Kitaev honeycomb torus (<code>P = 8</code>). <b>Method</b> co-tree parity-projected Majorana BdG vs full <code>2⁸</code> spin ED (<code>E_g</code> channel, <code>η = 0.25 meV</code>). <b>Status</b> both methods are exact on the 8-spin torus. <b>Code</b> <code>rixs_raman.exact_kitaev_majorana_raman</code>';
        const ym = T3.kitaev8_majorana, ye = T3.kitaev8_spin_ed;
        const ymax = Math.max(...ym, ...ye) * 1.14;
        drawAxes(c1.ctx, c1.w, c1.h, pad1, wr[0], wr[wr.length - 1], 0, ymax, "Raman Shift ħω (meV)", "Raman Intensity I(ω) / site");
        plotLine(c1.ctx, wr, ym, pad1, c1.w, c1.h, wr[0], wr[wr.length - 1], 0, ymax, "#38bdf8", 2.4);
        c1.ctx.fillStyle = "#fbbf24";
        for (let i = 0; i < wr.length; i += 3) {
          const px = pad1.l + ((wr[i] - wr[0]) / (wr[wr.length - 1] - wr[0])) * (c1.w - pad1.l - pad1.r);
          const py = pad1.t + ((ymax - ye[i]) / ymax) * (c1.h - pad1.t - pad1.b);
          c1.ctx.beginPath(); c1.ctx.arc(px, py, 3.0, 0, 2 * Math.PI); c1.ctx.fill();
        }
      }

      // Right canvas: 24-spin CAMPS S(q, w) OR 3-way P=8 verification
      const c2 = setupCanvas("cv-camps-sqw");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      const ws = T3.omegas_sqw_meV;
      if (hKey !== "verify8") {
        const H = T3.camps24_by_h[hKey];
        document.getElementById("title-camps-sqw").textContent = `24-spin (4×3 cylinder, 2²⁴) T = 0 CAMPS S_tot(q, ω) [${H.label}]`;
        document.getElementById("desc-camps-sqw").innerHTML = "Beyond the <code>P ≤ 18</code> statevector ED ceiling: disentangling stabilizer and two-qubit Clifford structure first (<code>" + H.clifford_gates + "</code> Clifford gates, residual MPS half-cut entropy <code>S_EE = " + H.gs_entropy.toFixed(3) + "</code>) lets Jackson-damped Chebyshev-MPS resolve the evolution from the fractionalized zero-field continuum to field-polarized magnon peaks.";
        document.getElementById("leg-camps-sqw").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>q = Γ (Zone Center)</span>
          <span><i class="sw" style="background:#fb7185"></i>q = M (Brillouin-Zone Edge)</span>
          <span><i class="sw" style="background:#2dd4bf"></i>q = K (Dirac Corner)</span>
        `;
        document.getElementById("meth-camps-sqw").innerHTML = '<b>Model</b> ferromagnetic Kitaev honeycomb <code>4×3</code> cylinder (<code>P = 24, K = −2.0 meV, h_[111] = ' + hKey + '</code>). <b>Method</b> <code>CAMPS</code> ground state (<code>χ_gs = 20</code>) + Weyl-bounded Jackson-Chebyshev MPS (<code>χ_dyn = 24, N_cheb = 72</code>; doubling drift <code>' + H.doubling_drift.toExponential(1) + '</code>). <b>Status</b> variational tensor-network approximation. <b>Code</b> <code>mps_dynamics.run_zero_t_mps_dynamical_structure_factor</code>';
        const ymax = Math.max(...H.sqw_gamma, ...H.sqw_M, ...H.sqw_K) * 1.15;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, ws[0], ws[ws.length - 1], 0, ymax, "Excitation Energy ħω (meV)", "S_tot(q, ω; T = 0) [meV⁻¹]");
        plotLine(c2.ctx, ws, H.sqw_gamma, pad2, c2.w, c2.h, ws[0], ws[ws.length - 1], 0, ymax, "#38bdf8", 2.3);
        plotLine(c2.ctx, ws, H.sqw_M, pad2, c2.w, c2.h, ws[0], ws[ws.length - 1], 0, ymax, "#fb7185", 2.3);
        plotLine(c2.ctx, ws, H.sqw_K, pad2, c2.w, c2.h, ws[0], ws[ws.length - 1], 0, ymax, "#2dd4bf", 2.2);
      } else {
        const V = T3.three_way_p8;
        document.getElementById("title-camps-sqw").textContent = "3-way zero-temperature dynamics cross-check at q = M (P = 8 J-K-Γ + tilted field)";
        document.getElementById("desc-camps-sqw").innerHTML = `Comparing exact continued-fraction Lanczos ED, Clifford-frame Jackson-Chebyshev MPS (<code>N_cheb = 80</code>), and real-time 2-site Krylov TDVP on the identical non-integrable <code>J-K-Γ + B</code> torus (static sum-rule discrepancy <code>${V.max_static_sq_diff.toExponential(2)}</code>, first-moment difference <code>${V.max_first_moment_diff_meV} meV</code>).`;
        document.getElementById("leg-camps-sqw").innerHTML = `
          <span><i class="sw" style="background:#e2e8f0"></i>Exact Lanczos ED</span>
          <span><i class="sw" style="background:#38bdf8"></i>CAMPS Chebyshev-MPS</span>
          <span><i class="sw" style="background:#fbbf24"></i>CAMPS 2-Site Real-Time TDVP (dashed)</span>
        `;
        document.getElementById("meth-camps-sqw").innerHTML = '<b>Model</b> <code>2×2</code> periodic <code>J-K-Γ</code> honeycomb torus in a tilted field <code>B = (0.15, −0.10, 0.20)</code> (<code>P = 8</code>). <b>Method</b> exact <code>2⁸</code> Lanczos ED vs Chebyshev-MPS vs 2-site TDVP. <b>Status</b> ED is exact; Chebyshev-MPS and TDVP differ only by finite polynomial order / time horizon broadening. <b>Code</b> <code>mps_dynamics.compare_zero_t_dynamics_solvers</code>';
        const ymax = Math.max(...V.ed, ...V.chebyshev_mps, ...V.tdvp2) * 1.15;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, ws[0], ws[ws.length - 1], 0, ymax, "Excitation Energy ħω (meV)", "S_tot(q = M, ω; T = 0) [meV⁻¹]");
        plotLine(c2.ctx, ws, V.ed, pad2, c2.w, c2.h, ws[0], ws[ws.length - 1], 0, ymax, cssVar("--fg"), 2.5);
        plotLine(c2.ctx, ws, V.chebyshev_mps, pad2, c2.w, c2.h, ws[0], ws[ws.length - 1], 0, ymax, "#38bdf8", 2.2);
        plotLine(c2.ctx, ws, V.tdvp2, pad2, c2.w, c2.h, ws[0], ws[ws.length - 1], 0, ymax, "#fbbf24", 2.0, [5, 3]);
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
    json_path = ROOT / "docs" / "spectroscopy_arpes_rixs_results.json"
    html_path = ROOT / "docs" / "spectroscopy_arpes_rixs_explorer.html"
    data_raw = json_path.read_text(encoding="utf-8").strip()
    json.loads(data_raw)
    html_out = HTML_TEMPLATE.replace("__DATA_JSON__", data_raw)
    html_path.write_text(html_out, encoding="utf-8")
    print(f"Wrote {html_path} ({html_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
