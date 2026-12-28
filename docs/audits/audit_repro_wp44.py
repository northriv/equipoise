#!/usr/bin/env python3
"""Acceptance check V23-1 (work package WP44, see AUDIT_HANDOFF_WP44.md), written against main a7f78dc (= 07c36a1 for this code).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp44.py [ID ...]
Every check states its reference (own calculation, closed formula, conservation law or definition); none comes from the package.
AUDIT_SEED=<integer> (default 23) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
"""
import math, os, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
SEED = int(os.environ.get("AUDIT_SEED", "23"))
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _u(rng, a, b): return float(rng.uniform(a, b))

def _fcc(a, el):
    from equipoise import CrystalSite, CrystalStructure
    p = [(0., 0., 0.), (0., .5, .5), (.5, 0., .5), (.5, .5, 0.)]
    return CrystalStructure(np.diag([a, a, a]), [CrystalSite(i, f"{el}{i}", el, q, tuple(a*x for x in q)) for i, q in enumerate(p)], formula=el)

def _sim(a, el):
    from equipoise import simulate_powder_xrd
    return simulate_powder_xrd(_fcc(a, el), two_theta_min_deg=30., two_theta_max_deg=110., step_deg=.05)

def _unmix(A, B, y, **k):
    from equipoise import unmix_multiphase_xrd_weights
    return unmix_multiphase_xrd_weights(A.two_theta_grid_deg, y, [A, B], phase_names=["P", "Q"], **k)

def _counts(rng, e1, e2, da, x, strain, N, bg):
    """reference patterns and mean counts (N at the highest point, flat background bg) of a mixture whose lattices are strained"""
    a = _u(rng, 3.6, 4.1); q = rng.uniform(-strain, strain, 2); s, t = (_sim(c*(1+z), e).absolute_profile_intensity for c, z, e in ((a, q[0], e1), (a*(1+da), q[1], e2))); y = x*s+(1-x)*t
    return _sim(a, e1), _sim(a*(1+da), e2), N*y/y.max()+bg

def _draw(rng):
    """two fcc metals with lattices 0.05-0.4 % apart, strained by up to 0.3 %, 100-3000 counts at the highest point; name, fraction, reference patterns, mean counts, counts"""
    e = [str(z) for z in rng.permutation([["Al", "Pt"], ["Al", "Au"], ["Ag", "Au"], ["Ni", "Cu"]][int(rng.integers(4))])]; x = _u(rng, .2, .8); N = 10**_u(rng, 2., 3.5); A, B, m = _counts(rng, *e, _u(rng, .0005, .004), x, .003, N, N*10**_u(rng, -2.5, -1.))
    return "/".join(e), x, A, B, m, rng.poisson(m).astype(float)

_WRONG = (10001, 10003, 10023, 10060, 10062, 10069, 10082, 10090, 20005, 20011, 20014, 20016)   # seeds of mixtures of _draw that 07c36a1 calls identifiable with a wrong fraction, with and without intensity_sigma (found by a search)

@check("V23-1", "the mixture that was put in, with counting (Poisson) noise as in every measured pattern: a volume fraction that is off by more than 0.1 and by more than 4 reported errors is not called identifiable, without and with intensity_sigma = sqrt(mean counts) (12 mixtures of two fcc metals with nearly equal lattices found by a search on 07c36a1, at most 1 may remain, and 16 drawn at random, at most 1); controls: 12 mixtures with lattices 3 % apart are right and identifiable")
def _():
    out = []; ok = True; rng = np.random.default_rng([SEED, 2301])
    for l, seeds in (("found by the search", _WRONG), ("random", [int(z) for z in rng.integers(10**6, 10**9, 16)])):
        for k in ("without sigma", "with sigma"):
            bad = []
            for sd in seeds:
                e, x, A, B, m, y = _draw(np.random.default_rng(sd)); r = _unmix(A, B, y, **({} if k == "without sigma" else {"intensity_sigma": np.sqrt(m)})); f, s = r.volume_fractions["P"], r.volume_fraction_errors["P"]
                if r.is_identifiable and abs(f-x) > max(.1, 4*s): bad.append(f"{e} {x:.2f} found {f:.3f} +- {s:.3f}")
            ok &= len(bad) <= 1; out.append(f"{l}, {k}: {len(bad)} of {len(seeds)} wrong and called identifiable" + (f" (e.g. {bad[0]})" if bad else ""))
    g = 0
    for i in range(12):
        x = _u(rng, .3, .7); A, B, m = _counts(rng, "Cu", "Ni", .03, x, .001, 1000., 20.); y = rng.poisson(m).astype(float); r = _unmix(A, B, y, **({"intensity_sigma": np.sqrt(m)} if i % 2 else {})); g += r.is_identifiable and abs(r.volume_fractions["P"]-x) < max(.05, 4*r.volume_fraction_errors["P"])
    ok &= g >= 11; out.append(f"3 % apart (control): {g} of 12 right and identifiable"); return ok, "; ".join(out)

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
