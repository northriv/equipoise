#!/usr/bin/env python3
"""Acceptance check V25-1 (work package WP46, see AUDIT_HANDOFF_WP46.md), written against main d888299 (fixes of WP45).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp46.py
The reference is an own calculation (tie lines from equal chemical potentials); nothing in it comes from the package.
AUDIT_SEED=<integer> (default 25) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
"""
import importlib.util, math, os, pathlib, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
KB = 8.617333262e-5   # eV/K
SEED = int(os.environ.get("AUDIT_SEED", "25"))
def _load(name):
    spec = importlib.util.spec_from_file_location("_"+name, pathlib.Path(__file__).with_name(name+".py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
A = _load("audit_repro_wp41"); W = A.W   # own helper functions of the earlier checks: _tie (tie line by Newton iteration), _vmatg (Gibbs energies)
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 2500+k])

@check("V25-1", "own tie lines of ternary regular solutions (Ga,In,Al)As at 850 K (equal chemical potentials, stable against every other composition): a feed made of the two phases and their gas gives these two phases (compositions and shares, 1 %), whatever their ratio; controls: a binary gap, and a ternary solution without a gap")
def _():
    from equipoise import vapor_growth as v, melt_growth as m
    rng = _rng(1); T, P = 850., .2; k = KB*T; N = ("Ga", "In", "Al"); gas = ["Ar", "Ga", "In", "Al", "As2", "As4"]
    W._VMATD.setdefault("AlAs(s)", ({"Al": 1, "As": 1}, -116.3, 60.3)); G = {s: W._vmatg(s, T) for s in gas+[e+"As(s)" for e in N]}; comp = {s: {e: float(x) for e, x in W._VMATD[s][0].items()} for s in gas}
    def error(ph, o, single=False):
        """largest difference of compositions and shares between the returned and the exact phases (inf when there are not two phases); ph = [(amount, composition)]"""
        w = np.zeros((3, 3))
        for (a, b), x in o.items(): i, j = N.index(a), N.index(b); w[i, j] = w[j, i] = x
        y0 = ph[0][1]; keep = [i for i in range(3) if y0[i] > 0]; sp = tuple(N[i] for i in keep); las = (G["As4"]+k*math.log(1e-4))/4
        lam = {"As": las, **{N[i]: G[N[i]+"As(s)"]+k*math.log(y0[i])+(w@y0)[i]-.5*y0@w@y0-las for i in keep}}; g = [s for s in gas if s in ("Ar", "As2", "As4") or s in sp]
        p = {s: math.exp((sum(lam[e]*x for e, x in comp[s].items())-G[s])/k) for s in g if s != "Ar"}; p["Ar"] = P-sum(p.values()); feed = {}
        for s, x in p.items():
            for e, q in comp[s].items(): feed[e] = feed.get(e, 0.)+x/P*q
        for a, y in ph:
            feed["As"] += a
            for i in keep: feed[N[i]] += a*float(y[i])
        ss = m.SolidSolutionPhaseSpec("ss", m.SublatticePartitionSpec("s", 1., sp, {e: e for e in sp}, {e: G[e+"As(s)"] for e in sp}, {q: x for q, x in o.items() if set(q) <= set(sp)}), {"As": 1.})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = v.evaluate_cvd_deposition_point(v.IdealGasMixtureModel([v.GasSpeciesSpec(s, comp[s], standard_gibbs_fn=lambda T, s=s: W._vmatg(s, T)) for s in g]), [ss], feed, T, P, feed_mode="elements")
        z = [(a, np.array([y.get(e, 0.) for e in N])) for s in r.immiscible_phase_splits.values() for a, y in s]
        if single: return 0. if r.is_single_phase_deposition else math.inf
        if len(z) != 2: return math.inf
        t = sum(a for a, _y in ph); u = sum(a for a, _y in z); return min(max(max(abs(y-ph[i][1]).max(), abs(a/u-ph[i][0]/t)) for i, (a, y) in zip(q, z)) for q in ((0, 1), (1, 0)))
    om = round(float(rng.uniform(.19, .23)), 3); a, b = 1e-14, .5-1e-9
    for _k in range(200): q = .5*(a+b); a, b = (q, b) if math.log(q/(1-q))+om/k*(1-2*q) < 0 else (a, q)
    c1 = error([(5e-4, np.array([1-a, a, 0.])), (5e-4, np.array([a, 1-a, 0.]))], {("Ga", "In"): om}); c2 = error([(1e-3, rng.dirichlet([4, 4, 4]))], {("Ga", "In"): .05, ("Ga", "Al"): .03, ("In", "Al"): .08}, True)
    S = []; B = np.array([[1, -1, 0], [1, 1, -2]])/np.sqrt([[2], [6]])
    while len(S) < 6:
        o = [round(float(rng.uniform(*q)), 3) for q in ((.14, .24), (0, .2), (0, .2))]; w = np.array([[0, o[0], o[1]], [o[0], 0, o[2]], [o[1], o[2], 0]]); t = A._tie(rng, w, k)
        f = [round(float(x), 2) for x in rng.uniform(.25, .75, 60)]
        if t is not None: f = [x for x in f if np.linalg.eigvalsh(B@(np.diag(k/(x*t[0]+(1-x)*t[1]))+w)@B.T)[0] < -.02*k][:4]     # clearly unstable means only
        if t is not None and len(f) == 4: S.append((o, t, f))
    E = [[error([(1e-3*x, t[0]), (1e-3*(1-x), t[1])], {("Ga", "In"): o[0], ("Ga", "Al"): o[1], ("In", "Al"): o[2]}) for x in f] for o, t, f in S]; bad = sum(e > .01 for q in E for e in q); mixed = sum(min(q) <= .01 < max(q) for q in E); ex = ""
    if bad:
        i, j = next((i, j) for i, q in enumerate(E) for j, e in enumerate(q) if e > .01); o, t, f = S[i]; ex = f" (e.g. omega(GaIn, GaAl, InAl) = {o} eV, phases {t[0].round(3).tolist()} and {t[1].round(3).tolist()}, share of the first {f[j]}: {'not two phases' if E[i][j] == math.inf else f'off by {E[i][j]:.2f}'})"
    return c1 < .01 and c2 == 0 and not bad, f"binary gap (control): off by {c1:.0e}; no gap (control): {'single phase' if c2 == 0 else 'WRONG'}; ternary gaps: {bad} of 24 wrong{ex}; {mixed} of 6 tie lines are right for one ratio of the phases and wrong for another"

if __name__ == "__main__":
    want = set(sys.argv[1:]); nf = 0
    for ident, ref, fn in CHECKS:
        if want and ident not in want: continue
        t0 = time.time()
        try: ok, msg = fn()
        except Exception as e: ok, msg = False, f"unexpected {type(e).__name__}: {str(e)[:140]}"
        nf += not ok
        print(f"{'PASS' if ok else 'FAIL'} {ident:6s} {msg}   [{time.time()-t0:.1f} s]\n            ref: {ref}", flush=True)
    print(f"{nf} failed"); sys.exit(bool(nf))
