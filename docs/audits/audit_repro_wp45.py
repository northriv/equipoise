#!/usr/bin/env python3
"""Acceptance checks V24-1 and V24-2 (work package WP45, see AUDIT_HANDOFF_WP45.md), written against main b0026e1.

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp45.py [ID ...]
Every check states its reference (own calculation, closed formula, conservation law or definition); none comes from the package.
AUDIT_SEED=<integer> (default 24) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the checks with at least three seeds. Do not tune the code or this file to make a check pass.
"""
import dataclasses, json, math, os, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
SEED = int(os.environ.get("AUDIT_SEED", "24"))
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _u(rng, a, b): return float(rng.uniform(a, b))

# ==================== superconducting state

class _Gap:
    """own mean-field theory of one band (hopping -1, second neighbors -tp) on n x n sites with a singlet interaction V(q) = V(-q): gap equation d(k) = -mean_k' V(k-k') d(k') tanh(E'/2T)/2E', grand potential, stability"""
    def __init__(o, Vq, tp, mu, kT, n, tri=False):
        a = 2*np.pi*np.arange(n)/n; x, y = np.meshgrid(a, a, indexing="ij"); o.x = -2*np.cos(x)-2*np.cos(y)-(2*np.cos(x-y) if tri else 4*tp*np.cos(x)*np.cos(y))-mu; o.K = -np.fft.ifft2(Vq); o.T = kT; o.n = n
    def _th(o, d): E = np.sqrt(o.x**2+abs(d)**2)+1e-300; return E, np.tanh(E/2/o.T)/2/E
    def _conv(o, f): return np.fft.fft2(o.K*np.fft.ifft2(f))
    def _even(o, d): return .5*(d+np.roll(d[::-1, ::-1], (1, 1), (0, 1)))
    def step(o, d): return o._even(o._conv(d*o._th(d)[1]))
    def omega(o, d):
        """of a solution of the gap equation"""; E, h = o._th(d); return float((o.x-E-2*o.T*np.log1p(np.exp(-E/o.T))+abs(d)**2*h).mean())
    def range(o):
        """largest and smallest eigenvalue of the linearized gap equation of the normal state"""
        N = o.n**2; h = np.sqrt(o._th(0*o.x)[1].ravel()); i = np.arange(o.n); q = [(i[:, None]-i[None])%o.n]*2; D = np.fft.fft2(o.K); M = D[q[0][:, None, :, None], q[1][None, :, None, :]].real.reshape(N, N)/N
        j = ((-i)%o.n); p = (j[:, None]*o.n+j[None]).ravel(); M = .5*(M+M[:, p]); e = np.linalg.eigvalsh(h[:, None]*M*h[None]); return float(e[-1]), float(e[0])
    def lowest(o, rng, lmin, starts):
        """state of lowest grand potential from random complex starts; steps so small that a repulsive part does not make the iteration oscillate"""
        best = (o.omega(0*o.x), 0*o.x); al = min(.7, 1.5/(1-min(lmin, 0.)))
        for s in starts+[None]*3:
            d = s if s is not None else o.step(o._even(rng.normal(size=o.x.shape)+1j*rng.normal(size=o.x.shape)))
            for _i in range(6000):
                e = o.step(d); r = abs(e-d).max(); d = d+al*(e-d)
                if r < 1e-9*max(1., abs(d).max()): break
            if r < 1e-6*max(1., abs(d).max()): best = min(best, (o.omega(d), d), key=lambda z: z[0])
        return best

def _chi(tp, mu, kT, n):
    """own static susceptibility -mean_k (f(k+q)-f(k))/(e(k+q)-e(k)) of the square lattice"""
    a = 2*np.pi*np.arange(n)/n; x, y = np.meshgrid(a, a, indexing="ij"); e = -2*np.cos(x)-2*np.cos(y)-4*tp*np.cos(x)*np.cos(y)-mu; f = 1/(np.exp(e/kT)+1); out = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            E, F = (np.roll(z, (-i, -j), (0, 1)) for z in (e, f)); d = E-e; near = abs(d) < 1e-9; out[i, j] = np.where(near, f*(1-f)/kT, -(F-f)/np.where(near, 1., d)).mean()
    return out

@check("V24-1", "own mean-field theory with the own interaction (square lattice, spin fluctuations in the random phase approximation; bond pairing with on-site repulsion or attraction): the state found by the package has the lowest grand potential (1 % of the condensation energy) of all own states, and it is then not called a saddle point; the warning is allowed only if a lower state exists")
def _():
    from equipoise import superconducting_nambu as s, fluctuation_pairing as p
    rng = np.random.default_rng([SEED, 2401]); out = []; ok = True
    for nm, N in (("spin fluctuations (default source)", 10), ("bond pairing with on-site repulsion", 10), ("bond pairing with on-site attraction (control)", 4)):
        fa = mi = no = c = 0; ex = ""; gap_e = 0.
        while c < N:
            n = int(2*rng.integers(4, 7)); mu = _u(rng, -1.3, .3); q = 2*np.pi*np.arange(n)/n; X, Y = np.meshgrid(q, q, indexing="ij"); kw = {}
            if nm[0] == "s":
                tp = _u(rng, -.3, .05); kT = _u(rng, .03, .08); U = _u(rng, 1.2, 2.6); h = _chi(tp, mu, kT, n)
                if U*h.max() > .9: continue
                Vq = U+1.5*U*U*h/(1-U*h)-.5*U*U*h/(1+U*h); l1, l0 = _Gap(Vq, tp, mu, kT, n).range()
                if l1 <= 1e-3: continue
                vs = _u(rng, 1.3, 2.5)/l1; Vq = vs*Vq; l0 *= vs
                if l0 < -20: continue     # extreme rescaling of the interaction
                K = p.hubbard_kernel([0], U=U); kw = dict(vertex_scale=vs)
            else:
                tp = 0.; kT = _u(rng, .03, .15); J = _u(rng, 2., 3.5); U = _u(rng, 3.8, 5.) if "repulsion" in nm else -_u(rng, .3, 1.); Vq = U-1.5*J*(np.cos(X)+np.cos(Y)); l1, l0 = _Gap(Vq, tp, mu, kT, n).range()
                if l1 < 1.15: continue
                K = p.with_intersite_terms(p.hubbard_kernel([0], U=U), exchange_bonds=[(0, 0, (1, 0), J), (0, 0, (0, 1), J)], exchange_origin="independent_exchange"); kw = dict(pairing_source="bare")
            c += 1; g = _Gap(Vq, tp, mu, kT, n); r = s.run_nambu_bdg(p.layered_stack_wannier(n_layers=1, t=1., t_prime=tp, t_perp=0.), K, kT=kT, nk=(n, n), mu=mu, energy_unit="eV", **kw)
            if not r.converged or not r.superconducting: no += 1; ex = ex or f"no superconducting state, largest eigenvalue {l1*kw.get('vertex_scale', 1.):.2f}, smallest {l0:.1f}"; continue
            d = np.asarray(r.delta_k)[..., 0, 0]; O0 = g.omega(0*d); O = g.omega(d); gap_e = max(gap_e, abs((O-O0)/r.condensation_energy-1)); L, _d = g.lowest(rng, l0, [d]); rel = (O-L)/(O0-L); told = any(z in " ".join(r.warnings).lower() for z in ("lower free energy", "saddle"))
            if rel > .01: mi += 1; ex = ex or f"lacks {100*rel:.0f} % of the condensation energy"
            elif told: fa += 1; ex = ex or f"n = {n}, mu = {mu:.2f}, kT = {kT:.3f}: own lowest state, but called a saddle point"
        ok &= fa == 0 and mi == 0 and no <= 1 and gap_e < 1e-6; out.append(f"{nm}: {N} cases, {fa} lowest states called a saddle point, {mi} not the lowest, {no} not converged, condensation energy to {gap_e:.0e}" + (f" (e.g. {ex})" if ex else ""))
    return ok, "; ".join(out)

# ==================== names of the couplings

@check("V24-2", "a freshly built model with the same couplings (and the documented defaults for those left out): couplings after an edit under either name, to zero or to None, of a model that was built, or saved and loaded")
def _():
    import equipoise as eq
    S = eq.SpinModelSpec; rng = np.random.default_rng([SEED, 2402]); bad = {}; n = {}; ne = 0; AL = {"J": "J_dimer", "Jz": "Jz_dimer", "J_prime": "J_inter", "Jz_prime": "Jz_inter"}
    load = lambda m: S.from_dict(json.loads(json.dumps(m.to_dict()))); eff = lambda m: np.array(m.resolved_frustrated_2d_couplings())
    for fam in ("shastry_sutherland_2d", "triangular_2d", "kagome_2d"):
        base = dict(family=fam, l1=3 if fam[0] == "t" else 1, l2=2, bc_x="open", bc_y="open"); names = [k for k in AL if fam[0] != "k" or k in ("J", "Jz")]
        for what in ("new value (control)", "zero", "None", "saved entry None"):
            for start in ("built", "loaded"):
                for _ in range(24):
                    L = {k: round(_u(rng, .2, 1.5), 3) for k in names if rng.random() < .5}; k = str(rng.choice(names)); a = AL[k]
                    if what in ("None", "saved entry None"): L[k] = round(_u(rng, .2, 1.5), 3)
                    m = S(**base, **{(AL[q] if q == k and what == "None" or rng.random() < .5 else q): v for q, v in L.items()}); m = load(m) if start == "loaded" else m
                    v = {"new value (control)": round(_u(rng, .2, 1.5), 3), "zero": 0.}.get(what); nm = a if what == "None" or rng.random() < .5 else k; w = dict(L); w.pop(k, None) if what != "None" or getattr(m, a) is not None else None; w.update({} if v is None else {k: v})     # None for a name that is not set changes nothing
                    try:
                        if what == "saved entry None": d = m.to_dict(); d[k] = None; r = S.from_dict(d)
                        elif rng.random() < .75 or v is None: r = dataclasses.replace(m, **{nm: v})
                        else: r = m.with_param(nm, v)
                        g, e = eff(r), eff(S(**base, **w)); good = abs(g-e).max() < 1e-12; s = f"{fam} {L}, {start}, {nm} -> {v}: {g.round(3).tolist()}, new model {e.round(3).tolist()}"
                    except Exception as x: good = False; s = f"{fam} {L}, {start}, {nm} -> {v}: {type(x).__name__} {str(x)[:60]}"
                    n[what] = n.get(what, 0)+1
                    if not good: bad.setdefault(what, []).append(s)
        if fam[0] != "k":     # definition: a coupling of zero under the second name means no coupling
            m = S(**base, J_dimer=0., J_prime=0.); ne += not np.allclose(eff(m), 0.)
    return not bad and not ne, "; ".join(f"{w}: {len(bad.get(w, []))} of {c} wrong" + (f" (e.g. {bad[w][0]})" if w in bad else "") for w, c in n.items())+f"; J_dimer = 0 and J_prime = 0 is not zero coupling: {ne} of 2"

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
