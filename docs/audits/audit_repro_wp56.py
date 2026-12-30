#!/usr/bin/env python3
"""Acceptance checks of the series V34 (work package WP56, see AUDIT_HANDOFF_WP56.md), written against main 7ea5ca9
(verification of the repairs of WP54 and WP55).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp56.py [ID ...]
References: exact inequalities of statistical mechanics, exact diagonalisation and quantum Monte Carlo of the spin model,
closed formulas for free electrons.
AUDIT_SEED=<integer> (default 34) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import json, math, os, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "34"))
CHECKS = []
KB = 8.617333262e-2   # meV/K
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3400+k])

@check("V34-1", "exact inequalities at every T > 0: dM/dH = beta Var(M) >= 0 and S = -dOmega/dT >= 0; J_perp = 0 is the limit of a small J_perp")
def _():
    from equipoise.bec_qcp import Quasi2DMagnonBECModel as Q
    rng = _rng(1); a, b = rng.uniform(.3, .5, 2); out = []; bad = []
    for name, kw in (("default", {}), ("J_perp = 0", dict(J_perp_meV=0.)), (f"J_xy = {a:.2f}, J_z = {b:.2f} meV", dict(J_xy_meV=a, J_z_meV=b))):
        q = Q(**kw); hs, js = q.saturation_field_T, q.J_xy_meV/.42; T = js*np.linspace(.1, 3., 16)*rng.uniform(.95, 1.05); H = hs*np.linspace(.66, 1.06, 21)
        P = lambda t, h: q.point_state(float(t), float(h)); chi = np.array([[P(t, h).dM_dH_muB_per_T for h in H] for t in T]); d = 1e-3*js
        S = np.array([[(P(t-d, h).grand_potential_meV-P(t+d, h).grand_potential_meV)/(2*d*KB) for h in H[::4]] for t in T]); i, j = np.unravel_index(chi.argmin(), chi.shape)
        bad.append(chi.min() < -1e-6 or S.min() < -1e-5); out.append(f"{name}: lowest dM/dH {chi.min():+.4f} muB/T (T = {T[i]:.2f} K, H = {H[j]:.2f} T; {int((chi < -1e-6).sum())} of {chi.size} negative), lowest entropy {S.min():+.5f} k_B")
    z, e = Q(J_perp_meV=0.), Q(J_perp_over_J=1e-12); t, h = rng.uniform(.6, 1.), rng.uniform(4., 5.); n = [.5-m.point_state(t, h).spin_polarization for m in (z, e)]; bad.append(abs(n[1]/n[0]-1) > .02)
    return not any(bad), "; ".join(out)+f"; density at {t:.2f} K, {h:.2f} T: {n[0]:.4f} (J_perp = 0), {n[1]:.4f} (1e-12 J)"

@check("V34-2", "independent implementations of the package on the same spin model: exact diagonalisation of 12 sites, and quantum Monte Carlo of 288 sites (M(H) stored in docs/ybcl3_saturation_qcp_results.json); measurement: transition temperatures of Matsumoto et al., Nat. Phys. 20, 1131 (2024), in the same file")
def _():
    from equipoise.bec_qcp import Quasi2DMagnonBECModel as Q, exact_honeycomb_cluster_thermodynamics as ed
    rng = _rng(2); q = Q(); T, H = np.sort(rng.uniform(1.6, 4., 3)), np.sort(rng.uniform(4., 5.8, 4)); dens = lambda t, h: .5-q.point_state(float(t), float(h)).spin_polarization
    ex = .5-np.asarray(ed(T.tolist(), H.tolist(), l1=3)["magnetization_muB_per_ion"])/q.g_field; e1 = np.array([[dens(t, h) for h in H] for t in T])/ex-1; d = json.load(open(os.path.join(ROOT, "docs", "ybcl3_saturation_qcp_results.json")))
    s, x = d["sse"], d["exp_matsumoto2024"]; h = np.array(s["mh_fields_T"]); k = (h >= 4.3) & (h < 5.9); e2 = {t: max((abs(dens(t, y)/(.5-m/q.g_field)-1), y) for y, m in zip(h[k], np.array(row)[k])) for t, row in zip(s["mh_temperatures_K"], s["mh288_M_muB"]) if t > 1.}
    tc = [(float(y), q.critical_temperature_K(float(y))/z-1) for y, z in zip(x["c_over_t_lro_H_T"], x["c_over_t_lro_T_K"]) if 4.4 < y < 5.65]; w = max(tc, key=lambda v: abs(v[1])); i, j = np.unravel_index(abs(e1).argmax(), e1.shape)
    # tuned: 25 % is the auditor's allowance for a mean-field model, not a property of the method
    return bool(abs(e1).max() < .25 and all(v[0] < .25 for v in e2.values()) and abs(w[1]) < .25), f"largest error of the magnon density {100*e1[i, j]:+.0f} % against 12 sites (T = {T[i]:.2f} K, H = {H[j]:.2f} T; limit 25 %), "+", ".join(f"{100*v[0]:.0f} % at {t} K, {v[1]:.1f} T" for t, v in e2.items())+f" against 288 sites (limit 25 %); T_c {100*w[1]:+.0f} % at {w[0]} T against the measurement (limit 25 %)"

@check("V34-3", "exact inequality dM/dH >= 0 in the published data; definition: the page shows what the present code gives")
def _():
    from equipoise.bec_qcp import Quasi2DMagnonBECModel as Q
    b = json.load(open(os.path.join(ROOT, "docs", "ybcl3_saturation_qcp_results.json")))["bec"]; T, H, C = np.array(b["temperatures_K"]), np.array(b["fields_T"]), np.array(b["dMdH"], float); q = Q(); rng = _rng(3)
    low = {k: float(np.nanmin(np.array(b[k], float))) for k in ("dMdH", "q2d_cmp_dMdH", "q2d_full_dMdH")}; e = max(abs(q.point_state(T[i], H[j]).dM_dH_muB_per_T-C[i, j]) for i, j in zip(rng.integers(20, len(T), 12), rng.integers(4, 22, 12)))
    return min(low.values()) > -1e-6 and e < .02, "lowest dM/dH in the file: "+", ".join(f"{k} {v:+.4f}" for k, v in low.items())+f"; largest difference from the present code at 12 points {e:.4f} muB/T"

@check("V34-4", "closed formula: with V_hyb = 0 the impurity and the bath separate; lowest sum of the impurity level and the free-electron levels of the open bath over all ways to share the electrons")
def _():
    from equipoise import SpinModelSpec, run_experiment
    try: import equipoise_cpp; n, few = 38, 8        # the C++ kernel fails rarely for random seeds, often for two electrons with the default seed
    except ImportError: n, few = 10, 0
    rng = _rng(4); bad = []
    for i in range(n):
        L = int(rng.integers(5, 8)); ne = int(rng.integers(2, 2*L-2)); U = float(rng.choice([0., rng.uniform(.5, 5)])); f = float(-rng.uniform(-.3, 2.5))
        if i < few: L, ne = 5+i % 2, 2
        kw = {} if i < few else dict(seed=int(rng.integers(1, 999)))
        lev = np.sort(-2*np.cos(np.pi*np.arange(1, L)/L)); u, d = (ne+1)//2, ne//2
        right = min(f*(a+c)+U*a*c+lev[:u-a].sum()+lev[:d-c].sum() for a in (0, 1) for c in (0, 1) if 0 <= u-a < L and 0 <= d-c < L)
        o = run_experiment(SpinModelSpec(family="anderson_impurity_1d", n_sites=L, boundary="open", t=1., U=U, eps_f=f, V_hyb=0., n_elec=ne), solver="mps", chi_max=32, n_sweeps=10, **kw)["observables"]["energy"]
        if abs(o-right) > 1e-4: bad.append(f"{L} sites, {ne} electrons, U = {U:.1f}, eps_f = {f:.2f}: {o:.4f} (right {right:.4f})")
    return not bad, f"{len(bad)} of {n} wrong; "+"; ".join(bad[:3])

@check("V34-5", "definition: dataclasses.replace(spec, B_cubic=...) sets the field that was asked for; the energy equals that of a spec built with this field")
def _():
    import dataclasses
    from equipoise import SpinModelSpec as S, run_experiment
    rng = _rng(5); h0, h1 = rng.uniform(.3, .8), rng.uniform(1., 2.); kw = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.); s = S(**kw, hz=h0); bad = []; out = []; E = lambda x: run_experiment(x, solver="ed")["observables"]["energy"]
    for h in (0., h1):
        try: x = dataclasses.replace(s, B_cubic=(0., 0., h)); e, r = E(x), E(S(**kw, B_cubic=(0., 0., h))); bad.append(abs(e-r) > 1e-9); out.append(f"field {h0:.2f} -> {h:.2f}: B_cubic = {tuple(round(v, 2) for v in x.B_cubic or (0, 0, 0))}, energy {e:.4f} (right {r:.4f})")
        except ValueError as err: bad.append(True); out.append(f"field {h0:.2f} -> {h:.2f}: ValueError {str(err)[:60]}")
    m = S(**kw, hz=h0, B_cubic=(.1, 0., 0.)); bad.append(m.B_cubic != (.1, 0., h0)); y = dataclasses.replace(s, hz=h1); bad.append(abs(y.B_cubic[2]-h1) > 1e-12)
    return not any(bad), "; ".join(out)

@check("V34-6", "JSON-RPC 2.0: a line that is valid JSON but no request object gets an error reply, and the server goes on")
def _():
    import io, pathlib, tempfile
    from equipoise.mcp_server import serve_stdio
    good = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/list"}).encode()+b"\n"; out = []; bad = []
    for line in (b"5\n", b"[1, 2]\n", b"\"text\"\n", b"not json\n"):
        with tempfile.TemporaryDirectory() as d:
            o = io.BytesIO()
            try: serve_stdio(stdin=io.BytesIO(line+good), stdout=o, workspace_dir=pathlib.Path(d)); st = "ended normally"
            except Exception as e: st = f"{type(e).__name__}: {str(e)[:50]}"
        ok = any(json.loads(x).get("id") == 7 for x in o.getvalue().splitlines() if x.strip()); bad.append(not ok); out.append(f"{line.decode().strip()}: {'next request answered' if ok else st}")
    return not any(bad), "; ".join(out)

if __name__ == "__main__":
    want = set(sys.argv[1:]); nf = ns = 0
    for ident, ref, fn in CHECKS:
        if want and ident not in want: continue
        t0 = time.time()
        try: ok, msg = fn()
        except Exception as e: ok, msg = False, f"unexpected {type(e).__name__}: {str(e)[:140]}"
        ns += ok is None; nf += ok is not None and not ok
        print(f"{'SKIP' if ok is None else 'PASS' if ok else 'FAIL'} {ident:6s} {msg}   [{time.time()-t0:.1f} s]\n            ref: {ref}", flush=True)
    print(f"{nf} failed, {ns} not run"); sys.exit(bool(nf))
