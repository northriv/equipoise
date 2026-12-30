#!/usr/bin/env python3
"""Acceptance checks of the series V37 (work package WP59, see AUDIT_HANDOFF_WP59.md), written against main 23223fa
(verification of the repairs of WP58, commit 7c9e1de).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp59.py [ID ...]
References: own exact diagonalisation (t-J plaquette, all S^z sectors), and the rule that an input which changes the energy
must be displayed and one which does not must be refused or named as unused.
AUDIT_SEED=<integer> (default 37) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import os, re, subprocess, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "37"))
CHECKS = []
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3700+k])

def _run(solver="ed", **kw):
    """result, energy, text of the warnings about unused inputs, displayed Hamiltonian"""
    from equipoise import SpinModelSpec as S, run_experiment
    with warnings.catch_warnings(record=True) as rec: warnings.simplefilter("always"); s = S(**kw)
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); r = run_experiment(s, solver=solver, compute_gap=False)
    return r, float(r["observables"]["energy"]), " ".join(str(x.message) for x in rec if "not used" in str(x.message)), s.rendered_hamiltonian_formula()
def _told(run): return bool(run["observables"].get("ground_state_warning")) and bool((run.get("certificate") or {}).get("ground_state_warning"))

def _fermions(n):
    """annihilation operators c[spin][site] of n sites (Jordan-Wigner, own order: all up sites, then all down sites)"""
    m = 2*n; a = np.array([[0., 1.], [0., 0.]]); z = np.diag([1., -1.]); c = []
    for i in range(m):
        x = np.eye(1)
        for j in range(m): x = np.kron(x, z if j < i else a if j == i else np.eye(2))
        c.append(x)
    return c[:n], c[n:]

@check("V37-1", "own exact diagonalisation of the t-J plaquette with diagonal hopping and exchange")
def _():
    rng = _rng(1); up, dn = _fermions(4); num = lambda c: c.T@c; P = np.eye(256)
    for i in range(4): P = P@(np.eye(256)-num(up[i])@num(dn[i]))
    c = [[P@x@P for x in s] for s in (up, dn)]; nu, nd = [[num(x) for x in s] for s in c]; N = [a+b for a, b in zip(nu, nd)]; Z = [(a-b)/2 for a, b in zip(nu, nd)]; Sp = [a.T@b for a, b in zip(*c)]
    hop = lambda B: sum(s[i].T@s[j]+s[j].T@s[i] for s in c for i, j in B); ex = lambda B: sum(Z[i]@Z[j]+(Sp[i]@Sp[j].T+Sp[i].T@Sp[j])/2-N[i]@N[j]/4 for i, j in B)
    keep = np.where(np.isclose(np.diag(sum(nu)), 2) & np.isclose(np.diag(sum(nd)), 1) & (np.diag(P) > .5))[0]; edge, diag = [(0, 1), (2, 3), (0, 2), (1, 3)], [(0, 3), (1, 2)]
    t, J, tp, jp = rng.uniform(.8, 1.2), rng.uniform(.3, .6), rng.uniform(.1, .4), rng.uniform(.5, 1.5); ok = True; out = []
    for alias in ("J_prime", "J_inter"):
        for x in (0., jp):
            H = -t*hop(edge)+J*ex(edge)-tp*hop(diag)+x*ex(diag); right = float(np.linalg.eigvalsh(H[np.ix_(keep, keep)])[0])
            _r, e, w, _f = _run(family="tj_lattice", l1=2, l2=2, boundary="open", t=t, J=J, t_prime=tp, n_holes=1, two_sz=1, **{alias: x}); named = "J_prime=" in w or "J_inter=" in w
            ok &= abs(e-right) < 1e-7 and not named; out.append(f"{alias} = {x:.3f}: energy {e:.6f}, exact {right:.6f}{', told to be ignored' if named else ''}")
    return ok, "; ".join(out)

@check("V37-2", "rule: every input that changes the energy changes the displayed Hamiltonian and is shown with its value")
def _():
    rng = _rng(2); v = lambda: float(rng.uniform(.31, .93)); tj = dict(l1=2, l2=2, boundary="open", n_holes=1, two_sz=1); ladder = dict(l1=3, l2=2, boundary="open"); pots = lambda n: [round(x, 4) for x in rng.uniform(.2, .9, n)]
    cases = [("tj_lattice", tj, p) for p in ("t_prime", "J_prime", "V", "V_intra", "mu", "V_imp", "hz")]+[("tj_lattice", ladder, p) for p in ("t_perp", "J_perp", "V_perp")]+[("tj_lattice", tj, "onsite_potentials")]
    cases += [(f, k, p) for f, k in (("hubbard_1d", dict(n_sites=4)), ("hubbard_2d", dict(l1=2, l2=2))) for p in ("t_prime", "V", "V_prime", "V_imp")]+[("multilayer_hubbard_2d", dict(l1=2, l2=1, n_layers=2), p) for p in ("V_intra", "V_perp", "J_perp")]
    cases += [("tj_lattice", dict(l1=2, l2=1, n_layers=2), "layer_fields"), ("multilayer_hubbard_2d", dict(l1=2, l2=1, n_layers=2), "layer_fields")]
    cases += [("tv_chain_1d", dict(n_sites=5), p) for p in ("t_prime", "V", "V_prime", "V_imp")]+[("toric_code_2d", dict(l1=2, l2=2), p) for p in ("hx", "hz", "local_fields")]
    cases += [("triangular_2d", dict(l1=3, l2=2, J=1.), "pinning_field"), ("kagome_2d", dict(l1=2, l2=1, J=1.), "pinning_field"), ("shastry_sutherland_2d", dict(l1=2, l2=1, J=1.), "pinning_field"), ("custom_spin_lattice", dict(num_spins=4, custom_bonds=[(0, 1, 1.), (1, 2, 1.), (2, 3, 1.)]), "pinning_field")]
    cases += [(f, k, p) for f, k in (("heisenberg_xyz_chain", dict(n_sites=5, J=1.)), ("triangular_2d", dict(l1=3, l2=2, J=1.)), ("kitaev_heisenberg", dict(l1=2, l2=2, K=-1., J=.3))) for p in ("local_fields", "vacancy_sites")]
    size = {"heisenberg_xyz_chain": 5, "triangular_2d": 6, "kitaev_heisenberg": 8, "toric_code_2d": 8}; hidden, novalue = [], []; count = 0
    for f, base, p in cases:
        x = v(); kw = {"local_fields": lambda: dict(metadata={"local_fields": [[0., 0., x*(-1)**i] for i in range(size[f])]}), "onsite_potentials": lambda: dict(metadata={"onsite_potentials": pots(4)}), "layer_fields": lambda: dict(metadata={"layer_fields": [x, -x]}),
                       "vacancy_sites": lambda: dict(vacancy_sites=(1,)), "V_imp": lambda: dict(V_imp=x, impurity_site=1)}.get(p, lambda: {p: x})()
        _r, e0, _w, h0 = _run(family=f, **base); _r, e, _w, h = _run(family=f, **base, **kw)
        if abs(e-e0) < 1e-9: continue
        count += 1; seen = [abs(float(z)) for z in re.findall(r"\d+\.\d+", h)]
        if h == h0: hidden.append(f"{f}.{p}")
        elif p not in ("onsite_potentials", "vacancy_sites") and not any(abs(z-x*k) < 2e-4 for z in seen for k in (1., .5, .25)): novalue.append(f"{f}.{p}")
    chain = [_run(family="tj_lattice", n_sites=4, n_holes=1, custom_hoppings=[(i, i+1, a) for i in range(3)]) for a in (1., 2.)]; same = chain[0][3] == chain[1][3] and "+1.0000 sum" in chain[1][3].replace("-", "+")
    return not hidden and not novalue and not same, f"{count} inputs that change the energy; not displayed: {hidden or 'none'}; displayed without the value: {novalue or 'none'}; t-J chain with bonds of the user t = 2 (energy {chain[1][1]:.4f}, with t = 1 {chain[0][1]:.4f}): {'shows t = 1' if same else 'does not show another t'}"

FERMIONS = (("hubbard_1d", dict(n_sites=4)), ("hubbard_2d", dict(l1=2, l2=2)), ("multilayer_hubbard_2d", dict(l1=2, l2=1, n_layers=2)), ("anderson_impurity_1d", dict(n_sites=4)), ("kondo_lattice_1d", dict(n_sites=2)), ("periodic_anderson_1d", dict(n_sites=2)), ("tj_lattice", dict(l1=2, l2=2)))

@check("V37-3", "lowest energy over all S^z sectors; a scan has to tell the same as a single run")
def _():
    from equipoise import SpinModelSpec as S
    from equipoise.lab import scan_parameter
    rng = _rng(3); hz = float(rng.uniform(4., 6.)); silent, wrong = [], []
    for f, k in FERMIONS:
        for sol in ("ed", "mps") if f == "tj_lattice" else ("ed", "mps", "camps"):
            pts = scan_parameter(S(family=f, **k), "hz", [0., hz], solvers=(sol,))["points"]; runs = [p["runs"][sol] for p in pts]
            if _told(runs[0]): wrong.append(f"{f}/{sol}")
            if not _told(runs[1]):
                low = min(_run(family=f, **k, hz=hz, two_sz=z)[1] for z in ((1, 3) if f == "tj_lattice" else (0, 2, 4)[:3 if f != "kondo_lattice_1d" else 3])); e = float(runs[1]["observables"]["energy"])
                if low < e-1e-6: silent.append(f"{f}/{sol} ({e:.3f} instead of {low:.3f})")
    return not silent and not wrong, f"hz = {hz:.2f}; energy above the ground state without a warning: {silent or 'none'}; warned without a field: {wrong or 'none'}"

@check("V37-4", "lowest energy over all S^z sectors")
def _():
    rng = _rng(4); a, b, c = rng.uniform(3., 6.), rng.uniform(4., 6.), rng.uniform(6., 8.); ok = True; out = []
    for f, k, x, nm, sec in (("anderson_impurity_1d", dict(n_sites=3), dict(hz_imp=-a), f"hz_imp = {-a:.2f}", (-3, -1, 1, 3)), ("tj_lattice", dict(l1=2, l2=1, n_layers=2), dict(metadata={"layer_fields": [b, b]}), f"layer_fields = {b:.2f}", (-1, 1, 3)),
                             ("multilayer_hubbard_2d", dict(l1=2, l2=1, n_layers=2), dict(metadata={"layer_fields": [c, c]}), f"layer_fields = {c:.2f}", (0, 2, 4))):
        r, e, _w, _f = _run(family=f, **k, **x); low = min(_run(family=f, **k, **x, two_sz=z)[1] for z in sec); r0 = _run(family=f, **k)[0]
        ok &= (abs(e-low) < 1e-6 or _told(r)) and not _told(r0); out.append(f"{f}, {nm}: energy {e:.4f}, ground state {low:.4f}, {'with' if _told(r) else 'no'} warning")
    return ok, "; ".join(out)

def _silent(cases, rng, shown_counts=False):
    """inputs without effect and without a warning; `shown_counts`: an input that is displayed is used and only idle on this cluster"""
    bad = []
    for f, base, names in cases:
        _r, e0, _w, h0 = _run(family=f, **base)
        for p in names:
            x = float(rng.uniform(.4, .9)); kw = {p: (0., 0., x) if p == "Dm" else x, **({"impurity_site": 1} if p == "V_imp" else {})}
            try: _r, e, w, h = _run(family=f, **{**base, **kw})
            except (ValueError, TypeError): continue   # refused: the user is told
            if abs(e-e0) < 1e-9 and f"{p}=" not in w and not (shown_counts and h != h0): bad.append(f"{f}.{p}")
    return bad

@check("V37-5", "rule: an input without effect is refused or named as unused")
def _(): bad = _silent([("tj_lattice", dict(l1=2, l2=2), ("Gamma", "J3"))], _rng(5)); return not bad, f"without effect and without a warning: {bad or 'none'}"

@check("V37-6", "rule: an input without effect is refused or named as unused (bonds given by the user)")
def _():
    B = [(0, 1, 1.), (1, 2, 1.), (2, 3, 1.)]
    bad = _silent([("custom_spin_lattice", dict(num_spins=4, custom_bonds=B), ("J", "Gamma", "J3", "Dm", "V_imp")), ("custom_fermion_lattice", dict(n_sites=4, custom_hoppings=B), ("t", "J", "V_imp")),
                   ("tj_lattice", dict(n_sites=4, n_holes=1, custom_hoppings=B), ("t", "J", "t_prime", "J_prime", "t_perp", "J_perp", "V", "V_intra", "V_perp", "Dm"))], _rng(6))
    return not bad, f"without effect and without a warning: {bad or 'none'}"

@check("V37-7", "rule: an input without effect is refused or named as unused (regular lattices)")
def _():
    one = ("t_perp", "t_prime", "V_prime", "J_perp", "V_perp", "V_intra", "U_bath", "hz_imp", "J_K", "J_H", "U_c", "t_f", "V_imp"); spin = [("heisenberg_xyz_chain", dict(n_sites=4, J=1.)), ("spin1_haldane_chain", dict(n_sites=3, J=1.)), ("triangular_2d", dict(l1=3, l2=2, J=1.)), ("kitaev_honeycomb", dict(l1=2, l2=2, K=1.)), ("toric_code_2d", dict(l1=2, l2=2))]
    bad = _silent([(f, k, one) for f, k in list(FERMIONS)+spin+[("tv_chain_1d", dict(n_sites=5)), ("bose_hubbard_1d", dict(n_sites=3))]], _rng(7), shown_counts=True); fam = {}
    for b in bad: fam.setdefault(b.split(".")[1], []).append(b.split(".")[0])
    return not fam, f"without effect and without a warning: {', '.join(f'{k} ({len(v)} families)' for k, v in fam.items()) or 'none'}"

@check("V37-8", "wall time of one test (281 s at 23223fa with one thread); limit 60 s")
def _():
    here = os.path.join("tests", "test_wp58_audit_regressions.py"); name = "test_abinitio_site_dependent_g_tensors_local_fields_match_dense_ed"
    if not os.path.exists(here) or name not in open(here, encoding="utf-8").read(): return None, "the test does not exist"
    t0 = time.time()
    try: r = subprocess.run([sys.executable, "-m", "unittest", f"tests.test_wp58_audit_regressions.TestWP58AuditRegressions.{name}"], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired: return False, "not finished after 60 s"
    return r.returncode == 0, f"exit {r.returncode} after {time.time()-t0:.1f} s"

@check("V37-9", "the results of the same calls in Python: what they warn of or refuse has to be printed")
def _():
    import contextlib, io, tempfile
    from equipoise import SpinModelSpec as S
    from equipoise.cli import main as cli
    from equipoise.lab import scan_parameter
    def text(*a):
        o = io.StringIO()
        with contextlib.redirect_stdout(o): cli([str(x) for x in a])
        return o.getvalue()
    hz = round(float(_rng(9).uniform(4., 6.)), 3); said = lambda t: "S^z" in t and ("sector" in t) and ("lower energy" in t or "WARNING" in t); ok = True; out = []
    with tempfile.TemporaryDirectory() as d:
        page = os.path.join(d, "a.html")
        for f, extra, sol in (("hubbard_1d", (), "ed"), ("spin1_haldane_chain", ("--J", 1), "ed"), ("spin1_haldane_chain", ("--J", 1), "camps")):
            r = scan_parameter(S(family=f, n_sites=4, **({"J": 1.} if extra else {})), "hz", [0., hz], solvers=(sol,))["points"][1]["runs"][sol]; t = text("scan", "--model", f, "--sites", 4, *extra, "--param", "hz", "--values", f"0,{hz}", "--solvers", sol, "--html-out", page)
            if not r.get("eligible"): good = "refused" in t.lower(); out.append(f"scan of {f}/{sol}: refused, {'said' if good else 'not said (' + t.strip().splitlines()[-1].strip()[:90] + ')'}")
            else:
                good = not _told(r) or said(t); out.append(f"scan of {f}/{sol}: {'said' if good else 'warning not printed'}")
                code = re.sub(r"const PAYLOAD\s*=.*?;\n", "", open(page, encoding="utf-8").read(), flags=re.S); shown = "ground_state_warning" in code; ok &= shown; out.append(f"saved page {'shows' if shown else 'does not show'} it")
            ok &= good
        t = text("compare", "--model", "hubbard_1d", "--sites", 4, "--hz", hz, "--solvers", "ed,mps"); good = said(t); ok &= good; out.append(f"compare: {'said' if good else 'warning not printed'}")
    return ok, "; ".join(out)

@check("V37-10", "rule: the answer of the MCP server names inputs that are ignored")
def _():
    import json
    from equipoise.mcp_server import EquipoiseMcpDispatcher
    d = EquipoiseMcpDispatcher(); x = round(float(_rng(10).uniform(.4, .9)), 3); out = []; ok = True
    for f, k, p in (("hubbard_1d", dict(n_sites=4), "J"), ("tj_lattice", dict(l1=2, l2=2), "eps_f"), ("bose_hubbard_1d", dict(n_sites=3), "J"), ("heisenberg_xyz_chain", dict(n_sites=4, J=1.), "U")):
        for tool, more in (("analyze_model", {}), ("run_experiment", {"solver": "ed"})):
            a = [json.dumps(d.call_tool(tool, {"model_spec": {"family": f, **k, **e}, **more}), default=str) for e in ({}, {p: x})]; said = [f"{p}={x}" in t and "used" in t for t in a]; ok &= said == [False, True]; out.append(f"{f}, {p}, {tool}: {'named' if said[1] else 'not named'}")
    return ok, "; ".join(out)

def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")]; bad = skipped = 0
    for ident, ref, fn in CHECKS:
        if want and ident not in want: continue
        t0 = time.time()
        try: ok, msg = fn()
        except Exception as e: ok, msg = False, f"{type(e).__name__}: {str(e)[:300]}"
        ok = None if ok is None else bool(ok); bad += ok is False; skipped += ok is None   # bool(): a NumPy False is not the object False
        print(f"{'SKIP' if ok is None else 'PASS' if ok else 'FAIL'} {ident}  {msg}   [{time.time()-t0:.1f} s]\n            ref: {ref}", flush=True)
    print(f"{bad} failed, {skipped} not run"); return 1 if bad else 0
if __name__ == "__main__": sys.exit(main())
