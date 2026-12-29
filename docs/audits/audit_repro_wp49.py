#!/usr/bin/env python3
"""Acceptance checks V28-1 to V28-3 (work package WP49, see AUDIT_HANDOFF_WP49.md), written against main 5a63376 (spin ice after the WP48 repairs).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp49.py [ID ...]
References: the same model with couplings that differ only by rounding (another splitting parameter of the Ewald sum); the definition of an input that has no meaning.
AUDIT_SEED=<integer> (default 28) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds, with the C++ extension and without. Do not tune the code or this file to make a check pass.
"""
import inspect, math, os, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
SEED = int(os.environ.get("AUDIT_SEED", "28"))
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 2800+k])

@check("V28-1", "definition: the splitting parameter of the Ewald sum is no physical parameter; couplings that agree to 1e-12 K give the same run for the same seed. Controls: another seed gives another run; the couplings are not identical bit for bit")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    rng = _rng(1); n = other = digits = ctrl = 0; bad = []; far = 0.; t0 = time.time()
    boxes = [(1, 1, 2), (1, 2, 1), (2, 1, 1)]; names = ["dy2ti2o7", "ho2ti2o7", "dy2ti2o7_gdsm"]
    while n < 45 and time.time()-t0 < 60:
        box = boxes[int(rng.integers(3))]; name = names[int(rng.integers(3))]; T = np.sort(rng.uniform(.8, 5., 4))[::-1]; s = int(rng.integers(1 << 30))
        nd = 1/3 if n % 3 else 0.; cell = dict(lx=box[0], ly=box[1], lz=box[2], material_preset=name, demag_factor=nd); a = M(**cell); b = M(**cell, ewald_alpha=float(rng.uniform(2.3, 2.9)))
        far = max(far, float(abs(a.kernel_total_K-b.kernel_total_K).max())); digits += not np.array_equal(a.kernel_total_K, b.kernel_total_K)
        kw = dict(n_therm=20, n_meas=100, use_cpp=True); x, y = a.run_cmc(T, seed=s, **kw), b.run_cmc(T, seed=s, **kw); z = a.run_cmc(T, seed=s+1, **kw) if n < 5 else None
        E = lambda r: np.array(r["energy_per_spin_K"]); n += 1
        if z is not None: ctrl += abs(E(x)-E(z)).max() > 1e-9
        if abs(E(x)-E(y)).max() > 1e-9 or (np.array(x["final_sigmas_all_T"]) != np.array(y["final_sigmas_all_T"])).any(): other += 1; bad.append(f"{name}, cells {box}, demagnetization factor {nd:.2f}: energies differ by up to {abs(E(x)-E(y)).max():.3f} K")
    ok = other == 0 and ctrl == min(n, 5) and digits > 0 and far < 1e-11 and n >= 20
    return ok, f"{other} of {n} runs change with the last digits of the couplings (largest difference {far:.0e} K, {digits} models); control: another seed changes {ctrl} of {min(n, 5)}" + (f"; e.g. {bad[0]}" if bad else "")

@check("V28-2", "definition: a coupling, field, moment or lattice constant that is not a finite number, a temperature that is not a number, and a run without measurements have no result: a clear refusal (ValueError) or NaN in every measured quantity. Control: the same call with ordinary numbers")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    rng = _rng(2); names = ("energy_per_spin_K", "specific_heat_per_spin_kB", "chi_iso_per_K"); bad = []; n = 0; good = dict(field_tesla=(.3, .1, .5), J_global_K=-3.7, J2_global_K=.1, J3a_global_K=-.02, J3b_global_K=-.03, D_dipolar_K=1.3, mu_eff_muB=9.9, lattice_a_angstrom=10.1)
    def run(model, T=(2., 1.), **kw):
        r = M(lx=1, **{**good, **model}).run_cmc(list(T), **{**dict(n_therm=10, n_meas=40, seed=int(rng.integers(1 << 30))), **kw}); return [np.array(r[k], float) for k in names]
    ctrl = all(np.isfinite(v).all() for v in run({}))
    cases = [(f"{k} = {v}", {k: ((v, 0., 0.) if k == "field_tesla" else v)}, {}) for k in good for v in (math.nan, math.inf)]
    cases += [("temperature = nan", {}, dict(T=(math.nan, 1.))), ("n_meas = 0", {}, dict(n_meas=0))]
    for what, model, kw in cases:
        for cpp in (True, False):
            n += 1
            try: res = run(model, use_cpp=cpp, **kw)
            except ValueError: continue
            q = [k for k, v in zip(names, res) if np.isfinite(v[0] if "temperature" in what else v).any()]
            if q: bad.append(f"{what}: {q[0]} = {np.array(res[names.index(q[0])]).round(3).tolist()}")
    return ctrl and not bad, f"control: {'ok' if ctrl else 'WRONG'}; {len(bad)} of {n} give ordinary looking numbers" + (f"; e.g. {'; '.join(bad[4:9:2] or bad[:2])}" if bad else "")

@check("V28-3", "definition: every argument of build_ewald_dipolar_matrix_K changes the matrix or is not accepted. Controls: demag_factor and D_dipolar_K change it")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M, build_ewald_dipolar_matrix_K as f
    m = M(lx=1); a = (m.positions, m.easy_axes, m.box_lengths); base = f(*a, 1.41); ctrl = abs(f(*a, 1.41, demag_factor=.2)-base).max() > 1e-6 and abs(f(*a, 1.5)-base).max() > 1e-6
    if "exclude_self" not in inspect.signature(f).parameters: return ctrl, "the argument exclude_self is gone"
    d = float(abs(np.asarray(f(*a, 1.41, exclude_self=True))-np.asarray(f(*a, 1.41, exclude_self=False))).max())
    return ctrl and d > 1e-9, f"exclude_self changes the matrix by {d:.1e} K"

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
