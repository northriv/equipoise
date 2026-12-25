# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Builds `docs/fluctuation_sc_dmft_explorer.html` from the certified solver output
in `docs/fluctuation_sc_dmft_results.json`.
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
  <title>Equipoise — Spin-Fluctuation Pairing, Spin-Fluctuation NMR and the Mott Transition</title>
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
        <a href="./fluctuation_sc_dmft_explorer.html" class="active">Spin-fluctuation pairing &amp; DMFT</a>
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
      <h1>Spin-Fluctuation Pairing, Spin-Fluctuation NMR and the Mott Transition</h1>
      <p>Momentum-space and dynamical-mean-field correlated-electron engines: how retardation and self-energy feedback reshape Fermi-surface pairing between nodal d-wave and interlayer s±, how hyperfine form factors filter antiferromagnetic spin fluctuations in NMR, and how single-site Mott localization differs from bilayer-rung singlet formation.</p>
    </div>

    <!-- KNOWN-ERROR NOTE: remove here and in the builder once the data are recomputed (docs/audits/AUDIT_HANDOFF.md) -->
    <div class="eq-notice" role="note" style="margin-bottom:13px; padding:10px 14px; border:1px solid var(--border); border-left:4px solid var(--amber); border-radius:8px; background:var(--card-2); font-size:12.8px;">
      <p style="margin:0;"><b>Known errors (noted 24 December 2026).</b> Some of the numbers and curves in tabs 1, 2 and 4 are wrong. The pairing symmetries and the position of the crossover in tab 1, tab 3, and <code>2Δ₀/k_B T_inst</code> and <code>T_BKT</code> in tab 4, are correct.</p>
      <p style="margin:0; margin-top:6px;"><b>Tab 1.</b> For the single layer, the static RPA eigenvalue is 0.79, not 1.026, and the linearized Eliashberg eigenvalue is 0.435, not 0.473: the Fermi-surface mesh was too coarse. In the crossover panel, the RPA eigenvalues are off by up to 11 % for the same reason: both are too large at <code>t_⊥/t</code> = 0.35 and too small at 0.55 and 0.75. <code>Z_min</code> was read at the seventh Matsubara frequency. At the lowest frequency it is 0.38, 0.68 and 0.83 for the three presets, not 0.77, 0.89 and 0.93. The Eliashberg gap maps have the same fault and are off by up to 0.13, 0.04 and 0.10 of the maximum gap.</p>
      <p style="margin:0; margin-top:6px;"><b>Tab 2.</b> <code>(T₁T)⁻¹</code> is 1.7 to 4.8 times too small, most of all at low temperature and strong interaction. At <code>U/t</code> = 1.60 the rate at the metal site rises by a factor of about 11 between 460 K and 85 K, not 5. All Korringa ratios are wrong as a result: at <code>U</code> = 0 and 85 K they are about 130 (metal) and 0.52 (oxygen), not 57 and 0.25, so “Korringa Ratio ≈ 1” in the menu holds for neither site. The Knight shifts at 85 K are 8 to 16 % too low, and the Stoner factor <code>α_S</code> at 85 K and <code>U/t</code> = 1.60 is 0.933, not 0.960.</p>
      <p style="margin:0; margin-top:6px;"><b>Tab 4.</b> The low-temperature density of states, <code>dI/dV</code> and Raman curves were computed on a mesh that is too coarse, so their shapes are not reliable. For example, the d-wave density of states is 0.035 at <code>ω = 0</code> and 0.29 at <code>0.5 Δ₀</code>, not 0.102 and 0.077, and the <code>s_±</code> value at <code>ω = Δ₀</code> is 1.87, not 4.01. The <code>ω³</code> law of the <code>B₁g</code> Raman channel in the d-wave state cannot be seen in the plotted curve. At <code>0.16 T_inst</code> the d-wave Knight shift ratio is 0.053, not 0.112, and the d-wave <code>1/T₁</code> is also too large. At <code>0.95 T_inst</code> the gap in units of <code>k_B T_inst</code> is 0.70 for <code>s_++</code> and 0.67 for <code>s_±</code>, not 0.61 and 0.53, and the phase stiffness of these two states is too small. The Hebel–Slichter ratios are 1.63 (<code>s_++</code>) and 1.00 (d-wave) on a converged mesh, not 1.50 and 0.89, and they depend on the chosen broadening. The BCS value 3.528 applies to s-wave states; the weak-coupling value for the d-wave state is 4.28.</p>
      <p style="margin:0; margin-top:6px;">The data will be recomputed after the code is corrected (details: <a href="https://github.com/northriv/equipoise/blob/main/docs/audits/AUDIT_HANDOFF.md" target="_blank" rel="noopener" style="color:var(--accent)">audit record</a>, WP27 and WP28).</p>
    </div>

    <details class="eq-spec-box" open>
      <summary>
        <span>▾ Which calculation produced which panel</span>
        <span class="eq-spec-badge">physics in the panel text · method in this table</span>
      </summary>
      <div style="padding: 10px 14px 12px;">
        <table class="mtable">
          <tr><th>Tab / panel</th><th>Model</th><th>Method</th><th>Exact or approximate</th></tr>
          <tr><td>1 · Fermi-surface gap <code>Δ(k_F)</code> &amp; <code>t_⊥/t</code> crossover</td><td>2D single-layer and bilayer square-lattice Hubbard models (<code>k_B T / t = 0.08</code>, <code>nk = 16</code> Brillouin-zone mesh)</td><td>Three diagram hierarchies on the identical Fermi-surface contour: Static <code>RPA</code> (<code>run_fluctuation_pairing</code>), Matsubara <code>Linearized Eliashberg</code> with <code>Z(iω_n)</code> renormalization (<code>run_linearized_eliashberg</code>), and conserving self-consistent <code>FLEX</code> + linearized <code>FLEX</code> gap (<code>run_flex_gap</code>)</td><td>Approximate weak-to-intermediate-coupling fluctuation diagram hierarchies (point-group irrep classification exact on the discretized Fermi surface; <code>T_c</code> claims refused until <code>λ = 1</code>)</td></tr>
          <tr><td>2 · Spin-fluctuation NMR <code>(T₁T)⁻¹</code> &amp; <code>K(T)</code></td><td>2D doped square Hubbard metal (<code>t = 250 meV, t'/t = −0.20, n = 0.86, nk = 24</code>) across <code>T = 85..460 K</code> and <code>U/t ∈ {0, 1.30, 1.60}</code></td><td><code>RPA</code> q-resolved dynamic spin spectral slope <code>lim_{ω→0} χ''(q, ω)/ω</code> contracted with site-specific hyperfine form factors <code>|F_M(q)|²</code> (on-site + 4 NN) vs <code>|F_O(q)|² ∝ cos²(q_x/2)</code> (symmetric bridging ligand)</td><td>Approximate (paramagnetic <code>RPA</code> spin susceptibility; strict Stoner stability check <code>α_S &lt; 1</code>)</td></tr>
          <tr><td>3 · Mott <code>ED-DMFT</code> vs Bilayer-Rung <code>CDMFT</code></td><td>Half-filled particle-hole-symmetric Hubbard model on the Bethe lattice (<code>D = 500 meV, T = 45 K</code>) across <code>U/D ∈ [0.4, 3.4]</code>; bilayer rung adds <code>t_⊥ = 180 meV, J_⊥ = 85 meV</code></td><td>Exact multi-sector Lehmann impurity solver (<code>n_bath = 4</code>, <code>4⁵ = 1024</code> Fock states per site/channel) iterated to DMFT / 2-site rung-CDMFT self-consistency, plus bath-pole-free Dyson Thiele Padé real-frequency continuation (<code>η = 32 meV</code>)</td><td>Impurity step is exact for the 5-orbital star bath; DMFT local-self-energy ansatz and finite-bath discretization are controlled approximations</td></tr>
          <tr><td>4 · Ordered SC (<code>T &lt; T_inst</code>): Nambu-BdG, STM / Raman, NMR <code>1/T₁</code> &amp; 2D <code>T_BKT</code></td><td>Generic 2D square-lattice single-layer and bilayer Hubbard/exchange models calibrated to <code>k_B T_inst = 0.20</code> (<code>nk = 32</code>): bilayer <code>A₁g s_±</code>, nodal <code>B₁g d_{x²−y²}</code>, and isotropic <code>A₁g s_++</code></td><td>Self-consistent Nambu–Gor'kov BdG solver (<code>superconducting_nambu.run_nambu_bdg</code>), STM <code>dI/dV</code> (<code>compute_superconducting_spectroscopy</code>), Coulomb-screened electronic Raman <code>χ''(ω)</code> (<code>compute_superconducting_electronic_raman</code>), coherence-factor NMR <code>1/T₁(T)</code>, and Peierls 2D phase stiffness <code>J_s(T)</code> with Nelson–Kosterlitz <code>T_BKT</code> (<code>estimate_bkt_temperature</code>)</td><td>Mean-field self-consistent Nambu-BdG below <code>T_inst</code> with exact Type-II coherence factors, Coulomb backflow screening, and exact Peierls Daleckii–Krein stiffness (<code>tc_claim_refused = True</code>)</td></tr>
        </table>
      </div>
    </details>

    <div class="tabs">
      <button class="tab-btn active" onclick="setTab(0)">1. Pairing symmetry on the Fermi surface: d-wave versus s±</button>
      <button class="tab-btn" onclick="setTab(1)">2. NMR relaxation and Knight shift from spin fluctuations</button>
      <button class="tab-btn" onclick="setTab(2)">3. Mott metal–insulator crossover: single site versus bilayer rung</button>
      <button class="tab-btn" onclick="setTab(3)">4. Ordered SC (T &lt; T_inst): Nambu-BdG, STM / Raman, NMR 1/T₁ &amp; 2D T_BKT</button>
    </div>

    <!-- TAB 0: PAIRING SYMMETRY -->
    <div class="tab-pane active" id="pane-0">
      <div class="controls">
        <label>Lattice &amp; Filling Preset:
          <select id="sel-sc-preset" onchange="renderTab0()">
            <option value="single_dwave" selected>Single-Layer Square Hubbard (n = 0.85, U/t = 1.80 → Nodal B₁g d_{x²−y²})</option>
            <option value="bilayer_dwave">Weakly Coupled Bilayer (t_⊥/t = 0.45, U/t = 1.85 → Intralayer B₁g d_{x²−y²})</option>
            <option value="bilayer_spm">Strongly Coupled Bilayer (t_⊥/t = 1.25, U/t = 1.95 → Interlayer Sign-Reversing A₁g s_±)</option>
          </select>
        </label>
        <label>Diagram Hierarchy:
          <select id="sel-sc-solver" onchange="renderTab0()">
            <option value="flex" selected>Self-Consistent FLEX + Dynamic Gap (Dressed G &amp; Vertex)</option>
            <option value="eliashberg">Linearized Eliashberg (Bare G + Frequency Retardation &amp; Z(iω_n))</option>
            <option value="rpa">Static Fermi-Surface RPA (Unrenormalized Instantaneous Vertex)</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab0"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-sc-fs">2D Brillouin-zone Fermi-surface gap Δ(k_F)</h3>
          <p>In the single-layer and weak-<code>t_⊥</code> bilayer regimes, <code>(π, π)</code> antiferromagnetic spin fluctuations force a sign change across the zone diagonals <code>|k_x| = |k_y|</code> (<code>B₁g d_{x²−y²}</code>). At large interlayer hopping <code>t_⊥/t = 1.25</code>, interlayer pair scattering favors a nodeless gap of opposite sign between bonding and antibonding Fermi sheets (<code>A₁g s_±</code>).</p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The RPA and linearized Eliashberg eigenvalues of the single layer, <code>Z_min</code> and the Eliashberg gap maps contain known errors; see the note at the top of the page.</p>
          <canvas id="cv-sc-fs" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Δ(k_F) &gt; 0 (Positive Lobe / Sheet)</span>
            <span><i class="sw" style="background:#fb7185"></i>Δ(k_F) &lt; 0 (Negative Lobe / Sheet)</span>
            <span><i class="sw" style="background:#94a3b8"></i>Zone Diagonals |k_x| = |k_y| (d-wave nodes)</span>
          </div>
          <div class="method" id="meth-sc-fs"></div>
        </div>
        <div class="card">
          <h3>Bilayer d_{x²−y²} (B₁g) → s_± (A₁g) crossover &amp; diagram renormalization</h3>
          <p>Increasing interlayer hopping <code>t_⊥/t</code> in the bilayer Hubbard model drives a sharp symmetry transition from intralayer <code>B₁g</code> (<code>d_{x²−y²}</code>) to interlayer <code>A₁g</code> (<code>s_±</code>) near <code>t_⊥/t ≈ 0.8</code> across <code>Static RPA</code>, <code>Linearized Eliashberg</code>, and self-consistent <code>FLEX</code>.</p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The RPA eigenvalues are off by up to 11 %; see the note at the top of the page.</p>
          <canvas id="cv-sc-cross" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Static RPA λ(B₁g d-wave)</span>
            <span><i class="sw" style="background:#2dd4bf"></i>Static RPA λ(A₁g s_±)</span>
            <span><i class="sw" style="background:#fbbf24"></i>Eliashberg Leading λ (with Z)</span>
            <span><i class="sw" style="background:#fb7185"></i>Self-Consistent FLEX Leading λ</span>
          </div>
          <div class="method"><b>Model</b> bilayer Hubbard crossover scan (<code>U/t = 1.85, n = 1.78, k_B T / t = 0.08</code>). <b>Method</b> static RPA channel eigenvalues vs dynamic linearized Eliashberg and self-consistent FLEX gap eigenvalues. <b>Status</b> conserving / non-conserving diagram comparison. <b>Code</b> <code>fluctuation_flex_gap.run_flex_gap</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 1: SPIN-FLUCTUATION NMR -->
    <div class="tab-pane" id="pane-1">
      <div class="controls">
        <label>Correlation Strength U/t:
          <select id="sel-nmr-u" onchange="renderTab1()">
            <option value="u0p0">U/t = 0.00 (Non-Interacting Fermi Liquid · Korringa Ratio ≈ 1)</option>
            <option value="u1p3">U/t = 1.30 (Moderate Antiferromagnetic Spin Fluctuations)</option>
            <option value="u1p60" selected>U/t = 1.60 (Strong Antiferromagnetic Fluctuations · α_S → 0.96)</option>
          </select>
        </label>
        <label>Right panel observable:
          <select id="sel-nmr-right" onchange="renderTab1()">
            <option value="korringa" selected>Korringa Enhancement Ratio K = (T₁T K_s²)⁻¹ S₀ (AF vs FM Criterion)</option>
            <option value="knight">Spin Knight Shift K_spin(T) [%] (Uniform q = 0 Susceptibility)</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab1"></div>
      <div class="grid-2">
        <div class="card">
          <h3>Spin-lattice relaxation (T₁T)⁻¹(T): metal site vs bridging oxygen form-factor filtering</h3>
          <p>As temperature drops at <code>U/t = 1.60</code>, antiferromagnetic fluctuations near <code>Q = (π, π)</code> strongly enhance <code>(T₁T)⁻¹</code> at the on-site metal nucleus (cyan). At the symmetric planar bridging oxygen site (teal), the geometric hyperfine form factor <code>|F_O(q)|² ∝ cos²(q_x/2)</code> vanishes at <code>Q = (π, π)</code>, filtering out the antiferromagnetic peak.</p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">These rates are 1.7 to 4.8 times too small; see the note at the top of the page.</p>
          <canvas id="cv-nmr-t1t" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>On-Site Metal Nucleus M-Site: (T₁T)⁻¹ [s⁻¹K⁻¹]</span>
            <span><i class="sw" style="background:#2dd4bf"></i>Planar Bridging Oxygen O-Site (×5 scaled): 5·(T₁T)⁻¹</span>
            <span><i class="sw" style="background:#94a3b8"></i>U/t = 0 Non-Interacting M-Site Baseline (dashed)</span>
          </div>
          <div class="method"><b>Model</b> 2D square Hubbard metal (<code>t = 250 meV, t'/t = −0.20, n = 0.86</code>). <b>Method</b> Moriya q-summed RPA spin spectral slope <code>∑_q |F(q)|² χ''(q, ω)/ω</code> on a <code>24×24</code> mesh. <b>Status</b> paramagnetic RPA approximation. <b>Code</b> <code>fluctuation_nmr.nmr_observables</code></div>
        </div>
        <div class="card">
          <h3 id="title-nmr-right">Korringa ratio K(T): diagnostic of q = (π, π) vs q = 0 fluctuations</h3>
          <p id="desc-nmr-right"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The Korringa ratios and the low-temperature Knight shifts contain known errors; see the note at the top of the page.</p>
          <canvas id="cv-nmr-right" width="580" height="320"></canvas>
          <div class="legend" id="leg-nmr-right"></div>
          <div class="method"><b>Model</b> same two nuclear sites (<code>M-site</code> vs bridging <code>O-site</code>). <b>Method</b> uniform <code>q = 0</code> RPA Knight shift <code>K_spin</code> and dimensionless Korringa ratio relative to <code>S₀ = (ħ/4πk_B)(γ_e/γ_n)²</code>. <b>Status</b> paramagnetic RPA approximation. <b>Code</b> <code>fluctuation_nmr.korringa_constant_s_K</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 2: MOTT ED-DMFT & BILAYER CDMFT -->
    <div class="tab-pane" id="pane-2">
      <div class="controls">
        <label>Interaction Ratio U / D (Half-Bandwidth D = 500 meV):
          <select id="sel-dmft-u" onchange="renderTab2()">
            <option value="0.4">U/D = 0.4 (U = 200 meV · Weakly Correlated Metal)</option>
            <option value="1.0">U/D = 1.0 (U = 500 meV · Fermi-Liquid Quasiparticle Peak)</option>
            <option value="1.6">U/D = 1.6 (U = 800 meV · Three-Peak Kondo + Hubbard Sidebands)</option>
            <option value="2.2" selected>U/D = 2.2 (U = 1100 meV · Strongly Narrowed Kondo Resonance)</option>
            <option value="2.8">U/D = 2.8 (U = 1400 meV · Brinkman–Rice Mott Crossover)</option>
            <option value="3.4">U/D = 3.4 (U = 1700 meV · Gapped Mott–Hubbard Insulator)</option>
          </select>
        </label>
        <label>Right comparison metric:
          <select id="sel-dmft-metric" onchange="renderTab2()">
            <option value="z_docc" selected>Quasiparticle Weight Z(U/D) &amp; Double Occupancy 4·⟨n_↑n_↓⟩</option>
            <option value="spin">Local Moment ⟨S²⟩ (Single-Site) vs Bilayer Rung Singlet −⟨S₀·S₁⟩</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab2"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-dmft-spec">ED-DMFT real-frequency local spectral density A_loc(ω)</h3>
          <p>In half-filled single-site <code>ED-DMFT</code>, increasing <code>U/D</code> transfers spectral weight from the central coherent Abrikosov–Suhl / Kondo resonance at <code>ω = 0</code> into incoherent lower and upper Hubbard bands near <code>±U/2</code> until the Mott gap opens above <code>U/D ≈ 2.8</code>.</p>
          <canvas id="cv-dmft-spec" width="580" height="320"></canvas>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8"></i>Selected Interaction U/D = <span id="lbl-dmft-u-leg">2.2</span></span>
            <span><i class="sw" style="background:#94a3b8"></i>Weak-Coupling Reference U/D = 0.4 (dashed)</span>
            <span><i class="sw" style="background:#fb7185"></i>Mott Insulator Reference U/D = 3.4 (dotted)</span>
          </div>
          <div class="method"><b>Model</b> half-filled Hubbard model on the Bethe lattice (<code>D = 500 meV, T = 45 K</code>). <b>Method</b> self-consistent <code>ED-DMFT</code> (<code>n_bath = 4</code>) + bath-pole-free Dyson 80-digit Thiele Padé continuation (<code>η = 32 meV</code>). <b>Status</b> exact 5-orbital impurity solver within local DMFT approximation. <b>Code</b> <code>analytic_continuation.dmft_real_frequency_spectrum</code></div>
        </div>
        <div class="card">
          <h3 id="title-dmft-right">Single-site ED-DMFT vs two-site Bilayer-Rung CDMFT across U / D</h3>
          <p id="desc-dmft-right"></p>
          <canvas id="cv-dmft-right" width="580" height="320"></canvas>
          <div class="legend" id="leg-dmft-right"></div>
          <div class="method"><b>Model</b> single-site Bethe Hubbard vs bilayer-rung Hubbard–Heisenberg (<code>t_⊥ = 180 meV, J_⊥ = 85 meV</code>). <b>Method</b> multi-sector Lehmann <code>ED-DMFT</code> vs bonding/antibonding 2-site <code>Bilayer-Rung CDMFT</code>. <b>Status</b> local vs cluster dynamical mean-field comparison. <b>Code</b> <code>dmft.run_bilayer_rung_cdmft</code></div>
        </div>
      </div>
    </div>

    <!-- TAB 3: ORDERED SC (T < T_inst) NAMBU-BDG, STM / RAMAN, HEBEL-SLICHTER NMR & 2D T_BKT -->
    <div class="tab-pane" id="pane-3">
      <div class="controls">
        <label>Generic Hubbard Pairing State (k_B T_inst = 0.20):
          <select id="sel-nb-state" onchange="renderTab3()">
            <option value="bilayer_spm" selected>Bilayer Interlayer A₁g s_± (Sign-Reversing Full Gap)</option>
            <option value="single_dwave">Single-Layer Nodal B₁g d_{x²−y²} (Antiferromagnetic Exchange)</option>
            <option value="single_spp">Single-Layer Conventional A₁g s_++ (Attractive-U BCS Reference)</option>
          </select>
        </label>
        <label>Left Panel Spectroscopy:
          <select id="sel-nb-left" onchange="renderTab3()">
            <option value="stm" selected>Quasiparticle DOS N_SC(ω) &amp; Thermally Broadened STM dI/dV</option>
            <option value="raman">Screened Electronic Raman χ''(ω): A₁g vs B₁g vs B₂g Pair-Breaking</option>
          </select>
        </label>
        <label>Right Panel Temperature Diagnostic:
          <select id="sel-nb-right" onchange="renderTab3()">
            <option value="t1" selected>NMR 1/T₁(T) / (1/T₁(T_inst)) — Hebel–Slichter Coherence Test</option>
            <option value="bkt">2D Phase Stiffness J_s(T) &amp; Nelson–Kosterlitz T_BKT Intersection</option>
            <option value="t1t_knight">(T₁T)⁻¹ Ratio &amp; Yosida Spin Knight Shift K_s(T)/K_s(T_inst)</option>
            <option value="gap_t">Self-Consistent Order Parameter Δ_max(T) / k_B T_inst</option>
          </select>
        </label>
      </div>
      <div class="kpi-row" id="kpi-tab3"></div>
      <div class="grid-2">
        <div class="card">
          <h3 id="title-nb-left">Low-T Quasiparticle DOS N_SC(ω) &amp; STM dI/dV</h3>
          <p id="desc-nb-left"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">These curves are not converged; see the note at the top of the page.</p>
          <canvas id="cv-nb-left" width="580" height="340"></canvas>
          <div class="legend" id="leg-nb-left"></div>
          <div class="method" id="meth-nb-left"></div>
        </div>
        <div class="card">
          <h3 id="title-nb-right">NMR 1/T₁(T) &amp; Hebel–Slichter Coherence Peak</h3>
          <p id="desc-nb-right"></p>
          <p class="eq-notice-card" style="margin:6px 0; padding-left:8px; border-left:3px solid var(--amber); font-size:12.3px; color:var(--fg);">The lowest-temperature d-wave points, the points at <code>0.95 T_inst</code> and the Hebel–Slichter ratios contain known errors; see the note at the top of the page.</p>
          <canvas id="cv-nb-right" width="580" height="340"></canvas>
          <div class="legend" id="leg-nb-right"></div>
          <div class="method" id="meth-nb-right"></div>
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
        ctx.fillText(Math.abs(xmax - xmin) >= 80 ? val.toFixed(0) : val.toFixed(2), x, h - pad.b + 19);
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

    function gapColor(val) {
      // Diverging coral (-1) <-> neutral <-> cyan (+1)
      const c = Math.max(-1, Math.min(1, val));
      if (c >= 0) {
        const r = Math.round(220 - 164 * c), g = Math.round(228 - 39 * c), b = Math.round(238 + 10 * c);
        return `rgb(${r},${g},${b})`;
      } else {
        const u = -c;
        const r = Math.round(220 + 31 * u), g = Math.round(228 - 115 * u), b = Math.round(238 - 105 * u);
        return `rgb(${r},${g},${b})`;
      }
    }

    function renderTab0() {
      const pKey = document.getElementById("sel-sc-preset").value;
      const sKey = document.getElementById("sel-sc-solver").value;
      const P = DATA.tab1.presets[pKey];
      const S = P.solvers[sKey];
      const CS = DATA.tab1.crossover_scan;

      const symTag = S.is_spm ? `${S.irrep} (s_± sign-reversing)` : `${S.irrep} (${S.hint})`;
      document.getElementById("kpi-tab0").innerHTML = `
        <div class="kpi"><div class="k">Leading Gap Symmetry</div><div class="v">${symTag}</div></div>
        <div class="kpi"><div class="k">Pairing Eigenvalue λ_SC</div><div class="v">${S.lambda.toFixed(4)} (${sKey.toUpperCase()})</div></div>
        <div class="kpi"><div class="k">RPA vs FLEX Spin α_S</div><div class="v">${P.alpha_spin_rpa.toFixed(3)} → ${P.alpha_spin_flex.toFixed(3)}</div></div>
        <div class="kpi"><div class="k">Quasiparticle Z_min / Purity</div><div class="v">Z = ${P.z_eliashberg_min.toFixed(3)} · ${S.purity.toFixed(3)}</div></div>
      `;

      document.getElementById("title-sc-fs").textContent = `2D Brillouin-zone Fermi-surface gap Δ(k_F) [${sKey.toUpperCase()}: ${symTag}]`;
      document.getElementById("meth-sc-fs").innerHTML = `<b>Model</b> <code>${P.label}</code> at <code>k_B T / t = ${DATA.tab1.kT_over_t}</code>. <b>Method</b> <code>${sKey.toUpperCase()}</code> linearized pairing eigensolver projected onto <code>${P.kx_over_pi.length}</code> Fermi-surface points. <b>Status</b> fluctuation diagram hierarchy. <b>Code</b> <code>fluctuation_pairing.classify_pairing_symmetry</code>`;

      // Left canvas: square 2D BZ [-1, 1] x [-1, 1]
      const c1 = setupCanvas("cv-sc-fs");
      const pad1 = { l: 76, r: 24, t: 20, b: 46 };
      drawAxes(c1.ctx, c1.w, c1.h, pad1, -1.0, 1.0, -1.0, 1.0, "k_x / π", "k_y / π");
      // Draw nodal diagonals |kx| = |ky|
      const xL = pad1.l, xR = c1.w - pad1.r, yT = pad1.t, yB = c1.h - pad1.b;
      c1.ctx.strokeStyle = cssVar("--muted");
      c1.ctx.lineWidth = 1.1;
      c1.ctx.setLineDash([4, 4]);
      c1.ctx.beginPath(); c1.ctx.moveTo(xL, yB); c1.ctx.lineTo(xR, yT); c1.ctx.moveTo(xL, yT); c1.ctx.lineTo(xR, yB); c1.ctx.stroke();
      c1.ctx.setLineDash([]);
      // Plot Fermi surface points colored by normalized gap `S.gap_fs[i]`
      for (let i = 0; i < P.kx_over_pi.length; i++) {
        const kx = P.kx_over_pi[i], ky = P.ky_over_pi[i], gv = S.gap_fs[i];
        const px = xL + ((kx + 1.0) / 2.0) * (xR - xL);
        const py = yT + ((1.0 - ky) / 2.0) * (yB - yT);
        c1.ctx.fillStyle = gapColor(gv);
        c1.ctx.beginPath();
        c1.ctx.arc(px, py, 3.3 + 2.1 * Math.abs(gv), 0, 2 * Math.PI);
        c1.ctx.fill();
      }

      // Right canvas: bilayer t_perp/t crossover scan
      const c2 = setupCanvas("cv-sc-cross");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      const tp = CS.t_perp_over_t;
      const ymax2 = Math.max(...CS.rpa_lambda_B1g, ...CS.rpa_lambda_A1g, ...CS.eliashberg_leading, ...CS.flex_leading) * 1.16;
      drawAxes(c2.ctx, c2.w, c2.h, pad2, tp[0], tp[tp.length - 1], 0, ymax2, "Interlayer Hopping Ratio t_⊥ / t", "Linearized Pairing Eigenvalue λ");
      plotLine(c2.ctx, tp, CS.rpa_lambda_B1g, pad2, c2.w, c2.h, tp[0], tp[tp.length - 1], 0, ymax2, "#38bdf8", 2.2);
      plotLine(c2.ctx, tp, CS.rpa_lambda_A1g, pad2, c2.w, c2.h, tp[0], tp[tp.length - 1], 0, ymax2, "#2dd4bf", 2.2);
      plotLine(c2.ctx, tp, CS.eliashberg_leading, pad2, c2.w, c2.h, tp[0], tp[tp.length - 1], 0, ymax2, "#fbbf24", 2.4, [5, 3]);
      plotLine(c2.ctx, tp, CS.flex_leading, pad2, c2.w, c2.h, tp[0], tp[tp.length - 1], 0, ymax2, "#fb7185", 2.6);
    }

    function renderTab1() {
      const uKey = document.getElementById("sel-nmr-u").value;
      const rMode = document.getElementById("sel-nmr-right").value;
      const T2 = DATA.tab2;
      const R = T2.regimes[uKey];
      const R0 = T2.regimes.u0p0;
      const ts = T2.temperatures_K;

      document.getElementById("kpi-tab1").innerHTML = `
        <div class="kpi"><div class="k">Low-T Spin Stoner α_S(85 K)</div><div class="v">${R.alpha_spin[0].toFixed(4)}</div></div>
        <div class="kpi"><div class="k">M-Site (T₁T)⁻¹ @ 85 K</div><div class="v">${R.M_inv_T1T[0].toFixed(2)} s⁻¹K⁻¹</div></div>
        <div class="kpi"><div class="k">M-Site vs O-Site Korringa</div><div class="v">${R.M_korringa_ratio[0].toFixed(2)} vs ${R.O_korringa_ratio[0].toFixed(2)}</div></div>
        <div class="kpi"><div class="k">O-Site Spin Knight Shift</div><div class="v">${R.O_K_spin_pct[0].toFixed(3)}% (85 K)</div></div>
      `;

      // Left canvas: (T1T)^-1 vs T
      const c1 = setupCanvas("cv-nmr-t1t");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      const oScaled = R.O_inv_T1T.map((v) => 5.0 * v);
      const ymax1 = Math.max(...R.M_inv_T1T, ...oScaled, ...R0.M_inv_T1T) * 1.14;
      drawAxes(c1.ctx, c1.w, c1.h, pad1, ts[0], ts[ts.length - 1], 0, ymax1, "Temperature T (K)", "(T₁T)⁻¹ [s⁻¹K⁻¹]");
      plotLine(c1.ctx, ts, R0.M_inv_T1T, pad1, c1.w, c1.h, ts[0], ts[ts.length - 1], 0, ymax1, "#94a3b8", 1.6, [4, 4]);
      plotLine(c1.ctx, ts, oScaled, pad1, c1.w, c1.h, ts[0], ts[ts.length - 1], 0, ymax1, "#2dd4bf", 2.3);
      plotLine(c1.ctx, ts, R.M_inv_T1T, pad1, c1.w, c1.h, ts[0], ts[ts.length - 1], 0, ymax1, "#38bdf8", 2.6);

      // Right canvas: Korringa ratio OR Knight shift
      const c2 = setupCanvas("cv-nmr-right");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      if (rMode === "korringa") {
        document.getElementById("title-nmr-right").textContent = "Korringa enhancement ratio K(T) = (T₁T K_s²)⁻¹ S₀";
        document.getElementById("desc-nmr-right").innerHTML = "A Korringa ratio <code>K ≫ 1</code> signals antiferromagnetic fluctuations at finite wavevector <code>Q ≠ 0</code> (which boost <code>(T₁T)⁻¹</code> without boosting <code>K_spin</code>). Because the bridging oxygen filters out <code>Q = (π, π)</code>, its Korringa ratio stays near unity while the metal site rises sharply.";
        document.getElementById("leg-nmr-right").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>On-Site Metal M-Site Korringa Ratio</span>
          <span><i class="sw" style="background:#2dd4bf"></i>Planar Bridging O-Site Korringa Ratio</span>
        `;
        const ymax2 = Math.max(2.0, ...R.M_korringa_ratio, ...R.O_korringa_ratio) * 1.14;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, ts[0], ts[ts.length - 1], 0, ymax2, "Temperature T (K)", "Dimensionless Korringa Ratio K");
        plotLine(c2.ctx, ts, R.O_korringa_ratio, pad2, c2.w, c2.h, ts[0], ts[ts.length - 1], 0, ymax2, "#2dd4bf", 2.3);
        plotLine(c2.ctx, ts, R.M_korringa_ratio, pad2, c2.w, c2.h, ts[0], ts[ts.length - 1], 0, ymax2, "#38bdf8", 2.6);
      } else {
        document.getElementById("title-nmr-right").textContent = "Uniform spin Knight shift K_spin(T) [%]";
        document.getElementById("desc-nmr-right").innerHTML = "Both nuclear sites probe the same uniform <code>q = 0</code> spin susceptibility <code>χ_s(0, 0)</code> scaled by their respective net hyperfine couplings <code>F(0) = ∑_j A_j</code> (<code>+1.3 T/μ_B</code> at M-site vs <code>+6.8 T/μ_B</code> at bridging O-site).";
        document.getElementById("leg-nmr-right").innerHTML = `
          <span><i class="sw" style="background:#2dd4bf"></i>Planar Bridging O-Site K_spin [%]</span>
          <span><i class="sw" style="background:#38bdf8"></i>On-Site Metal M-Site K_spin [%]</span>
        `;
        const ymax2 = Math.max(...R.O_K_spin_pct, ...R.M_K_spin_pct) * 1.15;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, ts[0], ts[ts.length - 1], 0, ymax2, "Temperature T (K)", "Spin Knight Shift K_spin [%]");
        plotLine(c2.ctx, ts, R.O_K_spin_pct, pad2, c2.w, c2.h, ts[0], ts[ts.length - 1], 0, ymax2, "#2dd4bf", 2.4);
        plotLine(c2.ctx, ts, R.M_K_spin_pct, pad2, c2.w, c2.h, ts[0], ts[ts.length - 1], 0, ymax2, "#38bdf8", 2.4);
      }
    }

    function renderTab2() {
      const uKey = document.getElementById("sel-dmft-u").value;
      const mMode = document.getElementById("sel-dmft-metric").value;
      const T3 = DATA.tab3;
      const ED = T3.ed_dmft;
      const CD = T3.bilayer_cdmft;
      const SP = ED.spectra_by_u[uKey];
      const uIdx = T3.u_over_d_grid.findIndex((v) => v.toFixed(1) === uKey);
      document.getElementById("lbl-dmft-u-leg").textContent = uKey;

      document.getElementById("kpi-tab2").innerHTML = `
        <div class="kpi"><div class="k">ED-DMFT Quasiparticle Z</div><div class="v">${SP.z_matsubara.toFixed(4)} (${SP.phase_diagnosis})</div></div>
        <div class="kpi"><div class="k">Double Occupancy ⟨n_↑n_↓⟩</div><div class="v">${SP.double_occupancy.toFixed(4)} (U = ${SP.U_meV} meV)</div></div>
        <div class="kpi"><div class="k">Bilayer Rung ⟨S₀·S₁⟩</div><div class="v">${CD.rung_s0_dot_s1[uIdx].toFixed(4)} (Singlet: −0.75)</div></div>
        <div class="kpi"><div class="k">Dyson Spectral Sum Rule</div><div class="v">∫ A_loc(ω) dω = ${SP.sum_rule_dyson.toFixed(4)}</div></div>
      `;

      // Left canvas: A_loc(w)
      const c1 = setupCanvas("cv-dmft-spec");
      const pad1 = { l: 76, r: 22, t: 20, b: 46 };
      const ws = T3.omegas_meV;
      const sWeak = ED.spectra_by_u["0.4"].a_loc_per_meV;
      const sMott = ED.spectra_by_u["3.4"].a_loc_per_meV;
      const sCur = SP.a_loc_per_meV;
      const ymax1 = Math.max(...sWeak, ...sCur, ...sMott) * 1.12;
      drawAxes(c1.ctx, c1.w, c1.h, pad1, ws[0], ws[ws.length - 1], 0, ymax1, "Frequency ħω (meV)", "Local Spectral Function A_loc(ω) [meV⁻¹]");
      plotLine(c1.ctx, ws, sWeak, pad1, c1.w, c1.h, ws[0], ws[ws.length - 1], 0, ymax1, "#94a3b8", 1.5, [5, 4]);
      plotLine(c1.ctx, ws, sMott, pad1, c1.w, c1.h, ws[0], ws[ws.length - 1], 0, ymax1, "#fb7185", 1.7, [2, 3]);
      plotLine(c1.ctx, ws, sCur, pad1, c1.w, c1.h, ws[0], ws[ws.length - 1], 0, ymax1, "#38bdf8", 2.6);

      // Right canvas: ED-DMFT vs Bilayer-Rung CDMFT across U/D
      const c2 = setupCanvas("cv-dmft-right");
      const pad2 = { l: 76, r: 22, t: 20, b: 46 };
      const uds = T3.u_over_d_grid;
      if (mMode === "z_docc") {
        document.getElementById("title-dmft-right").textContent = "Quasiparticle weight Z & scaled double occupancy 4·⟨n_↑n_↓⟩ vs U / D";
        document.getElementById("desc-dmft-right").innerHTML = "Single-site <code>ED-DMFT</code> undergoes a Brinkman–Rice collapse <code>Z → 0</code> via a local self-energy pole <code>Im Σ(iω₀) → −∞</code> near <code>U/D ≈ 2.8</code>. In <code>Bilayer-Rung CDMFT</code> (<code>t_⊥ = 180, J_⊥ = 85 meV</code>), interlayer rung-singlet formation (<code>⟨S₀·S₁⟩ → −0.70</code>) gaps the spectrum through non-local dimerization <code>Σ₀₁</code> instead of a diverging local <code>Im Σ</code>.";
        document.getElementById("leg-dmft-right").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>Single-Site ED-DMFT Z</span>
          <span><i class="sw" style="background:#fb7185"></i>Bilayer-Rung CDMFT Z_avg</span>
          <span><i class="sw" style="background:#2dd4bf"></i>ED-DMFT 4·⟨n_↑n_↓⟩ (dashed)</span>
        `;
        const docc4 = ED.double_occupancy.map((v) => 4.0 * v);
        drawAxes(c2.ctx, c2.w, c2.h, pad2, uds[0], uds[uds.length - 1], 0, 1.08, "Interaction / Half-Bandwidth Ratio U / D", "Z and Scaled Double Occupancy 4⟨n_↑n_↓⟩");
        plotLine(c2.ctx, uds, docc4, pad2, c2.w, c2.h, uds[0], uds[uds.length - 1], 0, 1.08, "#2dd4bf", 1.9, [5, 3]);
        plotLine(c2.ctx, uds, CD.z_avg, pad2, c2.w, c2.h, uds[0], uds[uds.length - 1], 0, 1.08, "#fb7185", 2.4);
        plotLine(c2.ctx, uds, ED.z, pad2, c2.w, c2.h, uds[0], uds[uds.length - 1], 0, 1.08, "#38bdf8", 2.5);
      } else {
        document.getElementById("title-dmft-right").textContent = "Local moment formation ⟨S²⟩ vs interlayer rung singlet −⟨S₀·S₁⟩";
        document.getElementById("desc-dmft-right").innerHTML = "As double occupancy freezes out with increasing <code>U/D</code>, the single-site moment <code>⟨S²⟩</code> approaches the localized spin-1/2 value <code>3/4 = 0.75</code>, while the bilayer rung develops strong antiferromagnetic singlet correlation <code>−⟨S₀·S₁⟩ → +0.6..0.7</code>.";
        document.getElementById("leg-dmft-right").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>Single-Site Local Moment ⟨S²⟩ (→ 0.75)</span>
          <span><i class="sw" style="background:#fbbf24"></i>Bilayer-Rung Antiferromagnetic Correlation −⟨S₀·S₁⟩</span>
        `;
        const negRung = CD.rung_s0_dot_s1.map((v) => -v);
        drawAxes(c2.ctx, c2.w, c2.h, pad2, uds[0], uds[uds.length - 1], 0, 0.82, "Interaction / Half-Bandwidth Ratio U / D", "Spin Correlation ⟨S²⟩ & −⟨S₀·S₁⟩");
        plotLine(c2.ctx, uds, ED.local_moment_s2, pad2, c2.w, c2.h, uds[0], uds[uds.length - 1], 0, 0.82, "#38bdf8", 2.5);
        plotLine(c2.ctx, uds, negRung, pad2, c2.w, c2.h, uds[0], uds[uds.length - 1], 0, 0.82, "#fbbf24", 2.5);
      }
      // Vertical marker at selected U/D
      const uVal = parseFloat(uKey);
      const xSel = pad2.l + ((uVal - uds[0]) / (uds[uds.length - 1] - uds[0])) * (c2.w - pad2.l - pad2.r);
      c2.ctx.strokeStyle = cssVar("--muted"); c2.ctx.lineWidth = 1.5; c2.ctx.setLineDash([4, 4]);
      c2.ctx.beginPath(); c2.ctx.moveTo(xSel, pad2.t); c2.ctx.lineTo(xSel, c2.h - pad2.b); c2.ctx.stroke(); c2.ctx.setLineDash([]);
    }

    function renderTab3() {
      const sKey = document.getElementById("sel-nb-state").value;
      const lMode = document.getElementById("sel-nb-left").value;
      const rMode = document.getElementById("sel-nb-right").value;
      const allS = DATA.tab4_nambu_sc.states;
      const S = allS[sKey];

      const hsTag = S.has_hebel_slichter_peak ? "Coherence Peak" : "Suppressed (Sign-Changing)";
      document.getElementById("kpi-tab3").innerHTML = `
        <div class="kpi"><div class="k">Coupling Ratio 2Δ₀ / k_B T_inst</div><div class="v">${S.two_delta0_over_kBTinst.toFixed(3)} (BCS: 3.528)</div></div>
        <div class="kpi"><div class="k">Hebel–Slichter Peak Ratio</div><div class="v">${S.hebel_slichter_peak_ratio.toFixed(3)}× · ${hsTag}</div></div>
        <div class="kpi"><div class="k">Zero-Bias Tunneling N(0)/N_N(0)</div><div class="v">${S.zero_bias_dos_ratio.toFixed(4)} (${S.gap_morphology})</div></div>
        <div class="kpi"><div class="k">2D Phase-Stiffness T_BKT / T_inst</div><div class="v">${S.T_BKT_over_Tinst.toFixed(3)} (J_s(0)=${S.phase_stiffness_over_kBTinst[0].toFixed(2)} kT_inst)</div></div>
      `;

      const c1 = setupCanvas("cv-nb-left");
      const pad1 = { l: 78, r: 24, t: 22, b: 48 };
      if (lMode === "stm") {
        document.getElementById("title-nb-left").textContent = `Low-T Quasiparticle DOS & STM dI/dV [${S.irrep}${S.is_s_plus_minus ? " s_±" : ""}]`;
        document.getElementById("desc-nb-left").innerHTML =
          `At <code>T / T_inst = 0.18</code>, full-gap states (<code>s_±</code> and <code>s_++</code>) show a flat U-shaped gap with <code>N(0)/N_N(0) → 0</code>, whereas nodal <code>B₁g d_{x²−y²}</code> displays a V-shaped zero-bias DOS.`;
        document.getElementById("leg-nb-left").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>Quasiparticle DOS N_SC(ω) / N_N(0)</span>
          <span><i class="sw" style="background:#fbbf24"></i>Thermally Broadened STM dI/dV (dashed)</span>
          <span><i class="sw" style="background:#94a3b8"></i>Normal-State Reference = 1 (dotted)</span>
        `;
        document.getElementById("meth-nb-left").innerHTML =
          `<b>Model</b> <code>${S.label}</code> (<code>nk = 32, k_B T_inst = ${S.kT_inst}</code>). <b>Code</b> <code>superconducting_nambu.compute_superconducting_spectroscopy</code>`;
        const ws = S.omegas_over_Delta0;
        const ymax1 = Math.max(1.5, ...S.dos_over_N0, ...S.didv_normalized) * 1.12;
        drawAxes(c1.ctx, c1.w, c1.h, pad1, ws[0], ws[ws.length - 1], 0, ymax1, "Bias Energy ħω / Δ₀", "Normalized DOS & STM dI/dV");
        plotLine(c1.ctx, [ws[0], ws[ws.length - 1]], [1.0, 1.0], pad1, c1.w, c1.h, ws[0], ws[ws.length - 1], 0, ymax1, "#94a3b8", 1.4, [3, 4]);
        plotLine(c1.ctx, ws, S.didv_normalized, pad1, c1.w, c1.h, ws[0], ws[ws.length - 1], 0, ymax1, "#fbbf24", 2.2, [5, 3]);
        plotLine(c1.ctx, ws, S.dos_over_N0, pad1, c1.w, c1.h, ws[0], ws[ws.length - 1], 0, ymax1, "#38bdf8", 2.7);
      } else {
        document.getElementById("title-nb-left").textContent = `Screened Electronic Raman χ''(ω) [${S.irrep}${S.is_s_plus_minus ? " s_±" : ""}]`;
        document.getElementById("desc-nb-left").innerHTML =
          `Coulomb backflow screening suppresses isotropic <code>A₁g</code> Raman (ratio <code>${S.raman_A1g_backflow_ratio.toFixed(2)}</code>), while <code>B₁g</code> (antinodal) and <code>B₂g</code> (nodal) remain unscreened and resolve the <code>2Δ₀</code> pair-breaking peak and sub-gap <code>ω³</code> vs <code>ω</code> power laws in <code>d_{x²−y²}</code>.`;
        document.getElementById("leg-nb-left").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>Screened B₁g (Antinodal)</span>
          <span><i class="sw" style="background:#fbbf24"></i>Screened A₁g (Backflow-Corrected)</span>
          <span><i class="sw" style="background:#2dd4bf"></i>Screened B₂g (Nodal)</span>
        `;
        document.getElementById("meth-nb-left").innerHTML =
          `<b>Method</b> exact Nambu electronic Raman with Coulomb backflow <code>χ_gg − χ_g1 χ_1g / χ_11</code>. <b>Code</b> <code>superconducting_nambu.compute_superconducting_electronic_raman</code>`;
        const rw = S.raman_omegas_over_Delta0;
        const ymax1 = Math.max(1e-4, ...S.raman_A1g_screened, ...S.raman_B1g_screened, ...S.raman_B2g_screened) * 1.15;
        drawAxes(c1.ctx, c1.w, c1.h, pad1, rw[0], rw[rw.length - 1], 0, ymax1, "Raman Shift ħω / Δ₀", "Screened Raman χ''(ω)");
        plotLine(c1.ctx, [2.0, 2.0], [0, ymax1], pad1, c1.w, c1.h, rw[0], rw[rw.length - 1], 0, ymax1, "#94a3b8", 1.3, [4, 4]);
        plotLine(c1.ctx, rw, S.raman_B2g_screened, pad1, c1.w, c1.h, rw[0], rw[rw.length - 1], 0, ymax1, "#2dd4bf", 2.2);
        plotLine(c1.ctx, rw, S.raman_A1g_screened, pad1, c1.w, c1.h, rw[0], rw[rw.length - 1], 0, ymax1, "#fbbf24", 2.3, [5, 3]);
        plotLine(c1.ctx, rw, S.raman_B1g_screened, pad1, c1.w, c1.h, rw[0], rw[rw.length - 1], 0, ymax1, "#38bdf8", 2.7);
      }

      const c2 = setupCanvas("cv-nb-right");
      const pad2 = { l: 78, r: 24, t: 22, b: 48 };
      const ts = S.T_over_Tinst;
      const xmin2 = 0.0, xmax2 = Math.max(...ts) + 0.03;

      if (rMode === "t1") {
        document.getElementById("title-nb-right").textContent = "Normalized NMR 1/T₁(T) / (1/T₁(T_inst)): Hebel–Slichter Coherence Test";
        document.getElementById("desc-nb-right").innerHTML =
          `The BCS Type-II coherence factor produces a strong Hebel–Slichter peak (<code>${allS.single_spp.hebel_slichter_peak_ratio.toFixed(2)}×</code>) in sign-preserving <code>s_++</code>, while sign-changing <code>s_±</code> (<code>${allS.bilayer_spm.hebel_slichter_peak_ratio.toFixed(2)}×</code>) and <code>d_{x²−y²}</code> (<code>${allS.single_dwave.hebel_slichter_peak_ratio.toFixed(2)}×</code>) suppress it.`;
        document.getElementById("leg-nb-right").innerHTML = `
          <span><i class="sw" style="background:#2dd4bf"></i>Conventional s_++ (${allS.single_spp.hebel_slichter_peak_ratio.toFixed(2)}×)</span>
          <span><i class="sw" style="background:#38bdf8"></i>Bilayer s_± (${allS.bilayer_spm.hebel_slichter_peak_ratio.toFixed(2)}×)</span>
          <span><i class="sw" style="background:#fb7185"></i>Nodal d_{x²−y²} (${allS.single_dwave.hebel_slichter_peak_ratio.toFixed(2)}×)</span>
        `;
        document.getElementById("meth-nb-right").innerHTML =
          `<b>Method</b> exact Nambu-BdG nuclear spin-lattice relaxation <code>1/T₁(T)</code> with coherence factors. <b>Code</b> <code>superconducting_nambu.scan_superconducting_temperature_evolution</code>`;
        const ymax2 = Math.max(1.2, ...allS.single_spp.inv_T1_over_T1_Tc, ...allS.bilayer_spm.inv_T1_over_T1_Tc, ...allS.single_dwave.inv_T1_over_T1_Tc) * 1.12;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, xmin2, xmax2, 0, ymax2, "Reduced Temperature T / T_inst", "Normalized 1/T₁(T) / (1/T₁(T_inst))");
        plotLine(c2.ctx, [1.0, 1.0], [0, ymax2], pad2, c2.w, c2.h, xmin2, xmax2, 0, ymax2, "#94a3b8", 1.3, [4, 4]);
        [{ key: "single_spp", col: "#2dd4bf" }, { key: "bilayer_spm", col: "#38bdf8" }, { key: "single_dwave", col: "#fb7185" }].forEach((sp) => {
          const st = allS[sp.key], isSel = (sp.key === sKey);
          plotLine(c2.ctx, st.T_over_Tinst, st.inv_T1_over_T1_Tc, pad2, c2.w, c2.h, xmin2, xmax2, 0, ymax2, sp.col, isSel ? 3.1 : 1.7, isSel ? [] : [5, 3]);
        });
      } else if (rMode === "bkt") {
        document.getElementById("title-nb-right").textContent = `2D Peierls Phase Stiffness J_s(T) & BKT Bound (T_BKT / T_inst = ${S.T_BKT_over_Tinst.toFixed(3)})`;
        document.getElementById("desc-nb-right").innerHTML =
          `The 2D Berezinskii–Kosterlitz–Thouless phase-ordering temperature occurs where the exact multi-orbital Peierls phase stiffness <code>J_s(T)</code> crosses the Nelson–Kosterlitz line <code>(2/π) k_B T</code> (dashed).`;
        document.getElementById("leg-nb-right").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>Selected J_s(T) / k_B T_inst</span>
          <span><i class="sw" style="background:#fbbf24"></i>Nelson–Kosterlitz Line (2/π)(T / T_inst)</span>
        `;
        document.getElementById("meth-nb-right").innerHTML =
          `<b>Method</b> exact Daleckii–Krein Peierls superfluid stiffness <code>J_s(T)</code> and Nelson–Kosterlitz intersection. <b>Code</b> <code>superconducting_nambu.estimate_bkt_temperature</code>`;
        const bt = S.bkt_T_over_Tinst;
        const ymax2 = Math.max(0.8, ...S.phase_stiffness_over_kBTinst, ...S.nk_line_over_kBTinst) * 1.12;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, 0.0, Math.max(...bt) + 0.03, 0, ymax2, "Reduced Temperature T / T_inst", "Phase Stiffness J_s(T) / k_B T_inst");
        plotLine(c2.ctx, bt, S.nk_line_over_kBTinst, pad2, c2.w, c2.h, 0.0, Math.max(...bt) + 0.03, 0, ymax2, "#fbbf24", 2.2, [5, 4]);
        plotLine(c2.ctx, bt, S.phase_stiffness_over_kBTinst, pad2, c2.w, c2.h, 0.0, Math.max(...bt) + 0.03, 0, ymax2, "#38bdf8", 2.8);
        plotLine(c2.ctx, [S.T_BKT_over_Tinst, S.T_BKT_over_Tinst], [0, (2.0 / Math.PI) * S.T_BKT_over_Tinst], pad2, c2.w, c2.h, 0.0, Math.max(...bt) + 0.03, 0, ymax2, "#fb7185", 1.8, [3, 3]);
      } else if (rMode === "t1t_knight") {
        document.getElementById("title-nb-right").textContent = `(T₁T)⁻¹ Ratio & Yosida Spin Knight Shift [${S.irrep}${S.is_s_plus_minus ? " s_±" : ""}]`;
        document.getElementById("desc-nb-right").innerHTML =
          `Both <code>(T₁T)⁻¹</code> and the spin-singlet Yosida Knight shift <code>K_s(T)/K_s(T_inst)</code> vanish as <code>T → 0</code> (exponentially for full-gap <code>s_±, s_++</code>; algebraically for nodal <code>d_{x²−y²}</code>).`;
        document.getElementById("leg-nb-right").innerHTML = `
          <span><i class="sw" style="background:#38bdf8"></i>(T₁T)⁻¹ / (T₁T)⁻¹(T_inst)</span>
          <span><i class="sw" style="background:#fbbf24"></i>Yosida Spin Knight Shift K_s(T) / K_s(T_inst)</span>
        `;
        document.getElementById("meth-nb-right").innerHTML =
          `<b>Method</b> self-consistent Nambu-BdG <code>(T₁T)⁻¹</code> and singlet Yosida susceptibility. <b>Code</b> <code>superconducting_nambu.superconducting_nmr_observables</code>`;
        const ymax2 = Math.max(1.15, ...S.inv_T1T_over_T1T_Tc, ...S.yosida_knight_ratio) * 1.12;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, xmin2, xmax2, 0, ymax2, "Reduced Temperature T / T_inst", "Normalized NMR Ratio");
        plotLine(c2.ctx, [1.0, 1.0], [0, ymax2], pad2, c2.w, c2.h, xmin2, xmax2, 0, ymax2, "#94a3b8", 1.3, [4, 4]);
        plotLine(c2.ctx, ts, S.yosida_knight_ratio, pad2, c2.w, c2.h, xmin2, xmax2, 0, ymax2, "#fbbf24", 2.5, [5, 3]);
        plotLine(c2.ctx, ts, S.inv_T1T_over_T1T_Tc, pad2, c2.w, c2.h, xmin2, xmax2, 0, ymax2, "#38bdf8", 2.7);
      } else {
        document.getElementById("title-nb-right").textContent = "Self-Consistent Nambu Order Parameter Δ_max(T) / k_B T_inst";
        document.getElementById("desc-nb-right").innerHTML =
          `Self-consistent Nambu-BdG gap opening continuously below <code>T_inst</code> across all three generic Hubbard pairing symmetries.`;
        document.getElementById("leg-nb-right").innerHTML = `
          <span><i class="sw" style="background:#fb7185"></i>Nodal B₁g d_{x²−y²}</span>
          <span><i class="sw" style="background:#2dd4bf"></i>Conventional A₁g s_++</span>
          <span><i class="sw" style="background:#38bdf8"></i>Bilayer Interlayer A₁g s_±</span>
        `;
        document.getElementById("meth-nb-right").innerHTML =
          `<b>Method</b> self-consistent Nambu-BdG fixed-point gap solver. <b>Code</b> <code>superconducting_nambu.run_nambu_bdg</code>`;
        const ymax2 = Math.max(...allS.single_dwave.max_gap_over_kBTinst, ...allS.single_spp.max_gap_over_kBTinst, ...allS.bilayer_spm.max_gap_over_kBTinst) * 1.15;
        drawAxes(c2.ctx, c2.w, c2.h, pad2, xmin2, xmax2, 0, ymax2, "Reduced Temperature T / T_inst", "Order Parameter Δ_max(T) / k_B T_inst");
        plotLine(c2.ctx, [1.0, 1.0], [0, ymax2], pad2, c2.w, c2.h, xmin2, xmax2, 0, ymax2, "#94a3b8", 1.3, [4, 4]);
        [{ key: "single_spp", col: "#2dd4bf" }, { key: "bilayer_spm", col: "#38bdf8" }, { key: "single_dwave", col: "#fb7185" }].forEach((sp) => {
          const st = allS[sp.key], isSel = (sp.key === sKey);
          plotLine(c2.ctx, st.T_over_Tinst, st.max_gap_over_kBTinst, pad2, c2.w, c2.h, xmin2, xmax2, 0, ymax2, sp.col, isSel ? 3.1 : 1.7, isSel ? [] : [5, 3]);
        });
      }
    }

    function renderAll() {
      if (activeTab === 0) renderTab0();
      else if (activeTab === 1) renderTab1();
      else if (activeTab === 2) renderTab2();
      else renderTab3();
    }

    window.addEventListener("resize", () => requestAnimationFrame(renderAll));
    window.addEventListener("DOMContentLoaded", renderAll);
  </script>
</body>
</html>
"""


def main() -> None:
    json_path = ROOT / "docs" / "fluctuation_sc_dmft_results.json"
    html_path = ROOT / "docs" / "fluctuation_sc_dmft_explorer.html"
    data_raw = json_path.read_text(encoding="utf-8").strip()
    json.loads(data_raw)
    html_out = HTML_TEMPLATE.replace("__DATA_JSON__", data_raw)
    html_path.write_text(html_out, encoding="utf-8")
    print(f"Wrote {html_path} ({html_path.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
