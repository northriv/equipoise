#!/usr/bin/env python3
"""Acceptance checks V22-1 to V22-4 (work package WP43, see AUDIT_HANDOFF_WP43.md), written against main ee89314 (fixes of WP41 and Round 3).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp43.py [ID ...]
Every check states its reference (own calculation, closed formula or definition); none comes from the package.
AUDIT_SEED=<integer> (default 22) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
"""
import importlib.util, json, math, os, pathlib, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
SEED = int(os.environ.get("AUDIT_SEED", "22"))
_spec = importlib.util.spec_from_file_location("_audit_wp38", pathlib.Path(__file__).with_name("audit_repro_wp38.py")); W = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(W)
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 2200+k])

def _u(rng, a, b, d=2): return round(float(rng.uniform(a, b)), d)

def _try(f):
    """value (None when refused or crashed), text of the refusal ('' if none), whether it was a clear refusal, warnings"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x, why, clear = f(), "", False
        except (ValueError, NotImplementedError) as e: x, why, clear = None, f"{type(e).__name__}: {str(e)[:90]}", True
        except Exception as e: x, why, clear = None, f"{type(e).__name__}: {str(e)[:90]}", False
    return x, why, clear, " | ".join(str(m.message) for m in w)

# ==================== crystal under pressure

def _metric(L):
    """|a|, |b|, angle between a and b (degrees), distance of the ab planes, |c|; none depends on how the crystal is turned"""
    a, b, c = L; n = np.cross(a, b); v = np.linalg.norm
    return v(a), v(b), math.degrees(math.acos(float(a@b)/v(a)/v(b))), abs(float(c@n))/v(n), v(c)

@check("V22-1", "definition of the linear compressibilities, s = (1 + 3 beta P)^(-1/3): every length in the ab plane shrinks by s_ab, so a and b do and their angle stays, and the c direction (distance of the ab planes, or the length of c) by s_c, 1e-6; also when the crystal is turned; controls: orthogonal axes")
def _():
    from equipoise import CrystalSite, CrystalStructure
    from equipoise.downfolding import apply_hydrostatic_pressure_to_structure as f
    rng = _rng(1); ok = True; out = []
    for nm, al, be, ga in (("orthogonal (control)", 90., 90., 90.), ("hexagonal (control)", 90., 90., 120.), ("monoclinic", 90., _u(rng, 100, 118, 1), 90.), ("monoclinic", 90., _u(rng, 93, 99, 1), 90.), ("triclinic", _u(rng, 80, 87, 1), _u(rng, 95, 110, 1), _u(rng, 85, 95, 1))):
        a, b, c = _u(rng, 5, 6.5), _u(rng, 5, 10.5), _u(rng, 5.5, 9); ca, cb, cg = (math.cos(math.radians(q)) for q in (al, be, ga)); sg = math.sqrt(1-cg*cg); cy = (ca-cb*cg)/sg
        L0 = np.array([[a, 0, 0], [b*cg, b*sg, 0], [c*cb, c*cy, c*math.sqrt(1-cb*cb-cy*cy)]]); P, bab, bc = _u(rng, 3, 8, 1), _u(rng, .002, .006, 4), _u(rng, .012, .022, 4); sab, sc = ((1+3*q*P)**(-1/3) for q in (bab, bc)); worst = []
        for turned in (False, True):
            R = np.linalg.qr(rng.normal(size=(3, 3)))[0] if turned else np.eye(3); R = R*np.sign(np.linalg.det(R)); L = L0@R; x = (.1, .2, .3)
            r, why, _c, _w = _try(lambda: f(CrystalStructure(L, [CrystalSite(0, "Ru0", "Ru", x, tuple(np.array(x)@L))], formula="Ru"), P, linear_compressibility_ab_per_GPa=bab, linear_compressibility_c_per_GPa=bc))
            if r is None: worst.append((math.inf, 0., why)); continue
            p, q = _metric(np.asarray(r.lattice_vectors_angstrom)), _metric(L); d = [abs(p[0]/q[0]/sab-1), abs(p[1]/q[1]/sab-1), abs(p[2]-q[2])/57.3, min(abs(p[3]/q[3]/sc-1), abs(p[4]/q[4]/sc-1))]; worst.append((max(d), p[0]/q[0], ""))
        m = max(worst); ok &= m[0] < 1e-6; out.append(f"{nm} {al:g}/{be:g}/{ga:g} deg: {m[2] or f'a shrinks by {100*(1-m[1]):.2f} % (exact {100*(1-sab):.2f} %)'}")
    return ok, "; ".join(out)

# ==================== superconductivity (Nambu-BdG)

def _swave(U, mu, n, frac):
    """on-site attraction U on the square lattice (hopping 1): band on the mesh, temperature frac * Tc and the gap there, from the gap equation 1 = U < tanh(E/2T)/2E >"""
    q = 2*np.pi*np.arange(n)/n; X, Y = np.meshgrid(q, q, indexing="ij"); z = -2*np.cos(X)-2*np.cos(Y)-mu
    def f(D, T): E = np.maximum(np.sqrt(z*z+D*D), 1e-12); return U*float(np.mean(np.tanh(E/2/T)/2/E))-1
    def root(g, lo, hi):
        for _k in range(70): m = .5*(lo+hi); lo, hi = (m, hi) if g(m) > 0 else (lo, m)
        return lo
    T = frac*root(lambda t: f(0., t), 1e-3, 3.); return T, root(lambda D: f(D, T), 0., 6.)

@check("V22-2", "own gap equation of an on-site attraction: it has one solution, which is the state of lowest free energy, so a converged run that has this gap (0.1 %) must not say that a state of lower free energy exists")
def _():
    from equipoise import superconducting_nambu as s, fluctuation_pairing as fp
    rng = _rng(2); right = false = k = 0; n0 = 24; ex = ""
    while k < n0:
        U, mu, n, fr = _u(rng, 2, 5), _u(rng, -2.5, 2.5), int(rng.integers(8, 17)), _u(rng, .4, .97); T, D = _swave(U, mu, n, fr)
        if T < .03*fr: continue   # no superconductivity on this mesh
        k += 1
        r, why, _c, w = _try(lambda: s.run_nambu_bdg(W._vbdgwb(1, [(0, 0, (1, 0), -1.), (0, 0, (0, 1), -1.)]), fp.hubbard_kernel([0], U=-U), kT=T, nk=(n, n), mu=mu, pairing_source="bare", energy_unit="eV")); good = r is not None and r.converged and abs(r.max_gap/D-1) < 1e-3; right += good
        bad = good and "lower free energy" in (w+" "+" ".join(r.warnings)).lower(); false += bad
        if bad and not ex: ex = f"; for example U = {U}, mu = {mu}, T = {fr} Tc: gap {r.max_gap:.4f} (exact {D:.4f}), with the warning"
    return right == n0 and false == 0, f"{right} of {n0} gaps right (control), {false} of them called a saddle point{ex}"

@check("V22-3", "definition: a run that says that feedback_chi is ignored is the run without it: same gap and condensation energy (1e-4), triplet pairing from an RPA interaction; control: a bare on-site attraction")
def _():
    from equipoise import superconducting_nambu as s, fluctuation_pairing as fp
    rng = _rng(3); ok = True; out = []; sq = [(1, 0), (0, 1)]; w1 = W._vbdgw()
    J = [("on-site attraction (control)", fp.hubbard_kernel([0], U=-_u(rng, 2.5, 3.5)), dict(density=.85, pairing_source="bare"))]
    for vs in (_u(rng, 8.7, 9.6), _u(rng, 9.6, 10.5)): J.append((f"triplet, vertex_scale {vs}", W._vbdgVkern(1.5, -.35), dict(density=.85, channel="triplet", vertex_scale=vs)))
    for nm, k, kw in J:
        a, b = (_try(lambda: s.run_nambu_bdg(w1, k, kT=.05, nk=12, feedback_chi=q, energy_unit="eV", **kw)) for q in (False, True))
        if b[0] is None and b[2] and "control" not in nm: out.append(f"{nm}: refused"); continue
        if a[0] is None or b[0] is None: ok = False; out.append(f"{nm}: {a[1] or b[1]}"); continue
        x, y = ((r[0].max_gap, r[0].condensation_energy) for r in (a, b)); told = "feedback_chi" in b[3]+" ".join(b[0].warnings); good = all(abs(q-p) <= 1e-4*max(abs(p), 1e-9) for p, q in zip(x, y)) and told; ok &= good; out.append(f"{nm}: gap {x[0]:.4f} and with the ignored option {y[0]:.4f}, condensation energy {x[1]:.5f} and {y[1]:.5f}")
    return ok, "; ".join(out)

# ==================== saved models

@check("V22-4", "definition: a saved model in which one coupling is edited, under either of its two names (J and J_dimer, Jz and Jz_dimer, J_prime and J_inter, Jz_prime and Jz_inter), is the model made with the new value (energies of 8 spins); controls: the first names; both names edited to different values, and different values without a saved model, are refused")
def _():
    import equipoise as eq
    rng = _rng(4); S = eq.SpinModelSpec; ok = True; out = []; base = dict(family="shastry_sutherland_2d", l1=1, l2=2, bc_x="open", bc_y="open"); E = lambda m: float(eq.run_experiment(m, solver="ed", compute_gap=False)["observables"]["energy"])
    for name, alias, kw in (("J", "J_dimer", ("J", "J_prime")), ("J", "J_dimer", ("J_dimer", "J_inter")), ("J_prime", "J_inter", ("J", "J_prime")), ("J_prime", "J_inter", ("J_dimer", "J_inter")), ("Jz", "Jz_dimer", ("J", "Jz")), ("Jz_prime", "Jz_inter", ("J_prime", "Jz_prime"))):
        k = {q: _u(rng, .3, .9) for q in kw}; m = S(**base, **k); new = _u(rng, 1., 1.4); two = {"J": "J_dimer", "Jz": "Jz_dimer", "J_prime": "J_inter", "Jz_prime": "Jz_inter"}; ref = E(S(**base, **{q: v for q, v in k.items() if q not in (name, alias)}, **{name: new}))
        for key in (name, alias):
            d = json.loads(json.dumps(m.to_dict())); d[key] = new; x, why, _c, _w = _try(lambda: E(S.from_dict(d))); good = x is not None and abs(x-ref) < 1e-9*max(1, abs(ref)); ok &= good
            if key == alias or not good: out.append(f"{'+'.join(kw)}, {key} edited: {why or f'{x:.5f}'} (exact {ref:.5f})")
    d = json.loads(json.dumps(S(**base, J_dimer=.9).to_dict())); d["J"], d["J_dimer"] = .5, .7; c = [_try(lambda: S.from_dict(d))[2]]+[_try(lambda: S.from_dict({**base, p: .5, q: .7}))[2] for p, q in (("J", "J_dimer"), ("J_dimer", "J"))]; ok &= all(c); out.append(f"contradictions refused (control): {sum(c)} of 3")
    return ok, "; ".join(out)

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
