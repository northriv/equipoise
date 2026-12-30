#!/usr/bin/env python3
"""Acceptance checks of the series V35 (work package WP57, see AUDIT_HANDOFF_WP57.md), written against main 77b9234
(verification of the repairs of WP56, commit 2331564).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp57.py [ID ...]
References: own exact diagonalisation, exact one-magnon and two-magnon energies, numerical integration of the
Student-t density, own sum over all flux sectors of the Kitaev model.
AUDIT_SEED=<integer> (default 35) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import glob, importlib, inspect, io, itertools, math, os, re, sys, time, unittest, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "35"))
CHECKS = []
KB = 8.617333262e-2   # meV/K
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3500+k])
def _cpp():
    try: import equipoise_cpp as c; return c
    except ImportError: return None

# ---- own exact diagonalisation of  H = sum_b [Jxy (Sx Sx + Sy Sy) + Jz Sz Sz] - sum_i h_i . S_i  (site 0 = first tensor factor)
_S = [np.array([[0, 1], [1, 0]], complex)/2, np.array([[0, -1j], [1j, 0]])/2, np.diag([.5, -.5]).astype(complex)]
def _op(n, i, a): return np.kron(np.kron(np.eye(2**i), _S[a]), np.eye(2**(n-1-i)))
def _ham(n, bonds, jxy, jz, h):
    H = np.zeros((2**n, 2**n), complex); s = [[_op(n, i, a) for a in range(3)] for i in range(n)]
    for i, j in bonds:
        for a, g in enumerate((jxy, jxy, jz)): H += g*s[i][a]@s[j][a]
    for i in range(n):
        for a in range(3): H -= h[i][a]*s[i][a]
    return H
def _thermal(H, T):
    w, v = np.linalg.eigh(H); p = np.exp(-(w-w[0])/(KB*T)); p /= p.sum(); return w, v, p
def _ring(n): return [(i, (i+1) % n) for i in range(n)]
def _tri(l1, l2):   # open triangular patch; only the list of neighbours comes from the package (its sites are numbered in a snake)
    from equipoise import SpinModelSpec
    return [(b.u, b.v) for b in SpinModelSpec(family="triangular_2d", l1=l1, l2=l2, boundary="open").to_frustrated_2d_model().bonds]
def _refused(e): return type(e).__name__ == "SolverRefusalError" or "local_fields" in str(e)
def _run_test(mod, cls, meth):
    r = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(getattr(importlib.import_module(mod), cls)(meth)); return r.wasSuccessful(), len(r.skipped) > 0

@check("V35-1", "definition: a discrepancy is an absolute value (the first two quantities agree with their closed form to 4e-16), and an input that the model does not use is named in a warning (the third). The tests have to accept both")
def _():
    sys.path[:0] = [p for p in (ROOT, ROOT+"/tests") if p not in sys.path]; out = []; ok = True
    for mod, cls, meth in (("test_projected_wannier_landau_and_threads", "TestProjectedWannierLandauAndThreads", "test_atomic_proj_wannier_reconstruction_and_nyquist_hermiticity"),
                           ("test_wp38_audit_regressions", "TestWP38AuditRegressions", "test_pulsed_odmr_spin1_rabi_pi_pulse_and_zero_pump_steady_state"),
                           ("test_wp49_audit_regressions", "TestWP49SpinModelSpec", "test_v26_2_every_family_without_sectors")):
        good, _sk = _run_test(mod, cls, meth); ok &= good; out.append(f"{mod}: {'passes' if good else 'fails'}")
    from equipoise.verification import within
    from equipoise import SpinModelSpec
    neg = within(-1e-3, 1.)   # the tests are to be repaired, not the guard and not the warning
    with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=1., pinning_field=.4)
    told = any("pinning_field" in str(x.message) for x in w); ok &= not neg and told
    return ok, "; ".join(out)+f"; within(-1e-3, 1) = {neg}; unused pinning_field on a chain {'is named' if told else 'is not named'}"

@check("V35-2", "own exact diagonalisation (quantum Monte Carlo), own energy of random classical spins, exact one-magnon energies of the polarised ferromagnet (spin waves)")
def _():
    from equipoise import SpinModelSpec as S
    from equipoise.sse_qmc import run_sse_thermodynamics
    from equipoise.classical_mc import ClassicalSpinLattice
    from equipoise.lswt import run_lswt_experiment
    rng = _rng(2); out = []; bad = []
    def trial(name, fn):
        try: ok, msg = fn()
        except ValueError as e:
            if not _refused(e): raise
            ok, msg = True, "refused"
        bad.append(not ok); out.append(f"{name}: {msg}")
    jz = rng.uniform(.6, 1.2); h = np.zeros((6, 3)); h[:, 2] = rng.choice([-1, 1], 6)*rng.uniform(.5, 1., 6); Ts = [8., 20.]
    vac = int(rng.integers(6)); act = [i for i in range(6) if i != vac]
    def sse(bonds, kw, keep):
        pos = {s: k for k, s in enumerate(keep)}; bs = [(pos[a], pos[b]) for a, b in bonds if a in pos and b in pos]; H = _ham(len(keep), bs, 1. if kw["family"][0] == "h" else -1., jz if kw["family"][0] == "h" else -jz, h[keep]); u = []
        for T in Ts: w, v, p = _thermal(H, T); u.append(p@w/len(keep))
        r = run_sse_thermodynamics(S(metadata={"local_fields": h.tolist()}, **kw), Ts, n_therm=1000, n_sweeps=20000, seed=int(rng.integers(1 << 30))); e = np.asarray(r.internal_energy_per_site_meV)
        er = np.asarray(next(getattr(r, k) for k in dir(r) if k.startswith("internal_energy") and "err" in k)); z = np.abs(e-u)/np.hypot(er, 2e-3)
        return bool(np.all(z < 5.)), f"energy {np.round(e, 4).tolist()} meV, exact {np.round(u, 4).tolist()} ({np.max(z):.0f} standard errors)"
    ch = dict(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1., Jz=jz)
    trial("SSE, 6-site ring", lambda: sse(_ring(6), ch, list(range(6)))); trial(f"SSE, ring without site {vac}", lambda: sse(_ring(6), dict(ch, vacancy_sites=(vac,)), act))
    trial("SSE, triangular 3x2", lambda: sse(_tri(3, 2), dict(family="triangular_2d", l1=3, l2=2, boundary="open", J=-1., Jz=-jz), list(range(6))))
    hx = rng.normal(size=(6, 3)); s3 = rng.normal(size=(6, 3)); s3 /= 2*np.linalg.norm(s3, axis=1)[:, None]
    def cl():
        own = sum(s3[i, 0]*s3[j, 0]+s3[i, 1]*s3[j, 1]+jz*s3[i, 2]*s3[j, 2] for i, j in _ring(6))-(hx*s3).sum()
        e = float(np.ravel(ClassicalSpinLattice.from_spec(S(metadata={"local_fields": hx.tolist()}, **ch)).evaluate_energies_meV(s3))[0]); return abs(e-own) < 1e-9, f"energy of a random state {e:.5f}, own {own:.5f} meV"
    trial("classical spins", cl); hp = np.zeros((8, 3)); hp[:, 2] = rng.uniform(.3, 1.5, 8); M = np.diag(hp[:, 2].copy())
    for i in range(7): M[i, i] += .5; M[i+1, i+1] += .5; M[i, i+1] -= .5; M[i+1, i] -= .5
    w = np.linalg.eigvalsh(M)
    def sw():
        g = run_lswt_experiment(S(family="heisenberg_xyz_chain", n_sites=8, boundary="open", J=-1., metadata={"local_fields": hp.tolist()}))["gap"]; return abs(g-w[0]) < 1e-6, f"gap {g:.4f}, exact {w[0]:.4f} meV"
    trial("spin waves", sw); return not any(bad), "; ".join(out)

@check("V35-3", "own exact diagonalisation: sum rule  integral S(q=0, w) dw/2 pi = (1/N) sum_ij [<Sz_i Sz_j> - <Sz_i><Sz_j>]")
def _():
    from equipoise import SpinModelSpec as S
    from equipoise.thermo_dynamics import exact_lehmann_dynamical_spin_correlations as X
    rng = _rng(3); out = []; bad = []; T = rng.uniform(6., 12.); jz = rng.uniform(.6, .9); om = np.linspace(-16, 16, 1601)
    for kind in ("no field", "local fields"):
        for _try in range(50):   # draw fields until the sites differ (exact solution): sum_j C_0j is then not the site average
            h = np.zeros((8, 3)); h[:, 2] = 0 if kind == "no field" else rng.choice([-1, 1], 8)*rng.uniform(.4, 1.3, 8)
            w, v, p = _thermal(_ham(8, _ring(8), 1., jz, h), T); d = np.diag((v*p)@v.conj().T).real; sz = [np.diag(_op(8, i, 2)).real for i in range(8)]
            C = np.array([[(d*a*b).sum()-(d*a).sum()*(d*b).sum() for b in sz] for a in sz]); own = C.sum()/8
            if kind == "no field" or abs(C[0].sum()/own-1) > .25: break
        r = X(S(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=1., Jz=jz, metadata={} if kind == "no field" else {"local_fields": h.tolist()}), [T], components=("z",), observable="spin", omegas_meV=om)
        s0 = float(np.ravel(np.trapezoid(np.asarray(r.sqw_components), r.omegas_meV, axis=-1))[0])/(2*np.pi); bad.append(abs(s0-own) > .06*own)   # broadening tails outside the window: 3 %
        out.append(f"{kind}: {s0:.4f}, exact {own:.4f} (source sites {list(r.source_sites)})")
    return not any(bad), f"8-site ring, T = {T:.1f} K, integral of S(q=0, w): "+"; ".join(out)

@check("V35-4", "own numerical integration of the Student-t density (closed forms for 1 and 2 degrees of freedom agree)")
def _():
    from equipoise.verification import batch_zscore
    g, wg = np.polynomial.legendre.leggauss(200)
    def tail(t, nu):
        a = math.atan(t/math.sqrt(nu)); e = [a]; w = (math.pi/2-a)/64; s = 0.   # x = sqrt(nu) tan(u): density -> cos^(nu-1)(u)
        for k in range(64): u = a+w*(k+.5*(1+g)); s += .5*w*(wg@np.cos(u)**(nu-1))
        return 2*math.exp(math.lgamma((nu+1)/2)-math.lgamma(nu/2)-.5*math.log(math.pi))*s
    assert abs(tail(1., 1)-.5) < 1e-12 and abs(tail(1., 2)-(1-1/math.sqrt(3))) < 1e-12
    rng = _rng(4); worst_ = (0., "")
    for B in (6, 8, 16, 32, 64, 200):
        for t in (.5, 1.5, 3., 4., rng.uniform(2., 6.)):
            x = rng.normal(size=B); x = (x-x.mean())/x.std(ddof=1); p = batch_zscore(1.+1e-2*(x+t/math.sqrt(B)), np.array(1.))["student_t_two_sided_p"]; q = tail(t, B-1)
            if abs(math.log(p/q)) > worst_[0]: worst_ = (abs(math.log(p/q)), f"{B} batches, t = {t:.2f}: p = {p:.3g}, exact {q:.3g}")
    x = _rng(4).normal(size=(400, 32)); hit = np.mean([batch_zscore(1.+1e-2*(r+5/math.sqrt(32)), np.array(1.))["z_normal_equiv"] > 3. for r in x])
    return worst_[0] < 1e-6 and hit > .85, f"largest error of p: {worst_[1]}; a true shift of 5 standard errors (32 batches) gives z_normal_equiv > 3 in {100*hit:.0f} % of 400 draws"

@check("V35-5", "own exact diagonalisation (needs the C++ extension)")
def _():
    if _cpp() is None: return None, "no C++ extension"
    from equipoise import SpinModelSpec as S
    from equipoise.tpq import run_tpq_thermodynamics as Q
    rng = _rng(5); out = []; bad = []; Ts = [rng.uniform(6., 9.), rng.uniform(20., 30.)]; jz = rng.uniform(.6, 1.2)
    for name, bonds, kw, n in (("ring", _ring(8), dict(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic"), 8), ("triangular 4x2", _tri(4, 2), dict(family="triangular_2d", l1=4, l2=2, boundary="open"), 8)):
        for kind in ("z", "xyz"):
            h = rng.normal(size=(n, 3))*.8
            if kind == "z": h[:, :2] = 0
            H = _ham(n, bonds, 1., jz, h); u = []
            for T in Ts: w, v, p = _thermal(H, T); u.append(p@w/n)
            r = Q(S(J=1., Jz=jz, metadata={"local_fields": h.tolist()}, **kw), Ts, n_samples=30, use_u1_sectors=True, compute_susceptibility=False, seed=int(rng.integers(1 << 30)))
            e, er = np.asarray(r.internal_energy_per_site_meV), np.asarray(r.internal_energy_err_meV); z = np.abs(e-u)/np.hypot(er, 1e-3); bad.append(bool(np.any(z > 6.)))
            out.append(f"{name}, {kind} fields: {np.round(e, 4).tolist()} ({r.method_used}), exact {np.round(u, 4).tolist()}")
    return not any(bad), "; ".join(out)

def _kitaev3d(L, J):
    """Own exact solution of the hyperhoneycomb Kitaev torus: levels (sectors, P/2) of all gauge classes and the physical fermion parity
    of each sector. Only the neighbour list comes from the package. The parity follows from the Pauli product of all bond operators."""
    from equipoise.kitaev3d import KitaevHyperhoneycomb3D as K
    o = K.__new__(K); o.l1, o.l2, o.l3 = L; P = 4*L[0]*L[1]*L[2]; n = P//2; jm = dict(zip("xyz", J))
    b = [(o.site_index(x, y, z, a), o.site_index(x+d[0], y+d[1], z+d[2], c), ch) for x in range(L[0]) for y in range(L[1]) for z in range(L[2]) for a, c, d, ch in K._UNIT_BONDS]
    A = {q: i for i, q in enumerate(sorted({x[0] for x in b}))}; B = {q: i for i, q in enumerate(sorted({x[1] for x in b}))}; par = list(range(P)); free = {}
    def root(x):
        while par[x] != x: x = par[x]
        return x
    for i, x in enumerate(b):   # the bonds of a spanning tree stay at u = +1
        p, q = root(x[0]), root(x[1])
        if p == q: free[i] = len(free)
        else: par[p] = q
    m = np.arange(1 << len(free)); u = np.ones((len(m), len(b)), int)
    for i, k in free.items(): u[:, i] = 1-2*((m >> k) & 1)
    E = np.empty((len(m), n)); det = np.empty(len(m)); step = 1 << 14
    for s in range(0, len(m), step):
        M = np.zeros((len(m[s:s+step]), n, n))
        for i, x in enumerate(b): M[:, A[x[0]], B[x[1]]] -= jm[x[2]]*u[s:s+step, i]
        E[s:s+step] = np.linalg.svd(M, compute_uv=False); det[s:s+step] = np.linalg.slogdet(M)[0]
    site = [np.eye(2, dtype=complex) for _ in range(P)]
    for a, c, ch in b:
        for q in (a, c): site[q] = site[q]@(2*_S["xyz".index(ch)])
    phase = np.prod([q[0, 0] for q in site]); order = {q: i for i, q in enumerate(list(A)+list(B))}; out = []; sg = 1   # prod_b (sigma sigma)_b = phase
    for k in (order[q] for a, c, _ch in b for q in (a, c)):   # sign that sorts the matter Majoranas (each appears three times)
        i = len(out)
        while i and out[i-1] > k: i -= 1; sg = -sg
        if i and out[i-1] == k: out.pop(i-1)
        else: out.insert(i, k)
    g = phase/((-1j)**len(b)*sg)/(1j**n*(-1)**(n*(n-1)//2)); assert abs(g.imag) < 1e-9 and abs(abs(g.real)-1) < 1e-9
    return P, E, np.sign(det*u.prod(1)*g.real)
def _kitaev3d_energy(sol, T, projected):
    P, E, s = sol; t = np.tanh(E/T); q = s*t.prod(1) if projected else np.zeros(len(E)); q = np.maximum(q, -1+1e-15)
    z = (E/T+np.log1p(np.exp(-2*E/T))).sum(1)+np.log1p(q); w = np.exp(z-z.max()); w /= w.sum()
    return float(w@(-(E*t).sum(1)-q/(1+q)*(E*(1/np.maximum(t, 1e-300)-t)).sum(1)))/P

@check("V35-6", "own sum over all flux sectors with the physical fermion parity; negative control: the same sum WITHOUT the parity projection, fed into the test as if the C++ code had returned it")
def _():
    c = _cpp()
    if c is None or not hasattr(c, "KitaevHyperhoneycomb3DCpp"): return None, "no C++ extension"
    sys.path[:0] = [p for p in (ROOT, ROOT+"/tests", ROOT+"/cpp") if p not in sys.path]; tests = []
    for f in sorted(glob.glob(ROOT+"/tests/test_*.py")):
        if "KitaevHyperhoneycomb3DCpp" not in open(f, encoding="utf-8").read(): continue
        m = importlib.import_module(os.path.basename(f)[:-3])
        for nm, cl in vars(m).items():
            if inspect.isclass(cl) and issubclass(cl, unittest.TestCase): tests += [(m.__name__, nm, t) for t in dir(cl) if t.startswith("test") and "KitaevHyperhoneycomb3DCpp" in inspect.getsource(getattr(cl, t))]
    real = c.KitaevHyperhoneycomb3DCpp; cache = {}; rng = _rng(6); L = (2, 2, 1); J = tuple(float(x) for x in rng.uniform(.8, 1.2, 3)); Ts = np.geomspace(.08, 3., 8)
    sol = _kitaev3d(L, J); runs = [real(*L, *J).thermodynamics_qmc_parallel(Ts, n_therm=100, n_sweeps=800, swap_interval=1, seed=int(rng.integers(1 << 30))) for _k in range(6)]
    e = np.array([r["energy_per_spin"][:3] for r in runs]); er = np.hypot(e.std(0, ddof=1)/6**.5, 1e-4); ex, no = (np.array([_kitaev3d_energy(sol, T, p) for T in Ts[:3]]) for p in (True, False))
    zs = [np.abs(e.mean(0)-x)/er for x in (ex, no)]; code_ok = bool(np.all(zs[0] < 7.))   # 7: about 1 in 1000 for a mean of 6 runs (Student t, 5 degrees of freedom)
    class Unprojected:
        def __init__(self, *a): self.a = a; self.o = real(*a)
        def __getattr__(self, n): return getattr(self.o, n)
        def thermodynamics_qmc_parallel(self, Ts, *a, **k):
            r = dict(self.o.thermodynamics_qmc_parallel(Ts, *a, **k)); key = (tuple(int(x) for x in self.a[:3]), tuple(float(x) for x in self.a[3:6]))
            if 4*np.prod(key[0]) > 32: return r
            if key not in cache: cache[key] = _kitaev3d(*key)
            r["energy_per_spin"] = np.array([_kitaev3d_energy(cache[key], T, False) for T in np.asarray(Ts, float)])+np.asarray(r["energy_err"])*rng.normal(size=len(r["energy_err"])); return r
    res = []
    for t in tests:
        a = _run_test(*t)[0]; c.KitaevHyperhoneycomb3DCpp = Unprojected
        try: b_ = _run_test(*t)[0]
        finally: c.KitaevHyperhoneycomb3DCpp = real
        res.append((a, b_, t[2]))
    ok = code_ok and bool(res) and all(a for a, _b, _n in res) and any(not b for _a, b, _n in res)
    return ok, f"C++ code on 2x2x1, J = {np.round(J, 2).tolist()}, T = {Ts[0]:.2f}-{Ts[2]:.2f}: {np.max(zs[0]):.1f} standard errors from the exact energy, {np.max(zs[1]):.0f} from the energy without the projection; "+("; ".join(f"test {n}: real code {'passes' if a else 'fails'}, energies without the projection {'pass as well' if b else 'are found'}" for a, b, n in res) or "no test of the 3D C++ class")

@check("V35-7", "definition: an input that the Hamiltonian does not use is refused or named in a warning (as SpinModelSpec does for its other parameters)")
def _():
    from equipoise import SpinModelSpec as S, run_experiment
    rng = _rng(7); silent = []; fam = (("spin1_haldane_chain", dict(n_sites=4)), ("hubbard_1d", dict(n_sites=3, U=2.)), ("tj_lattice", dict(l1=2, l2=2)), ("kondo_lattice_1d", dict(n_sites=2)), ("bose_hubbard_1d", dict(n_sites=3)))
    for f, k in fam:
        h = rng.normal(size=(int(S(family=f, **k).P), 3)); E = lambda x: run_experiment(x, solver="ed")["observables"]["energy"]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: d = E(S(family=f, metadata={"local_fields": h.tolist()}, **k))-E(S(family=f, **k))
            except ValueError as e:
                if _refused(e): continue
                raise
        if abs(d) < 1e-9 and not any("local_fields" in str(x.message) for x in w): silent.append(f)
    return not silent, f"silently without the fields: {', '.join(silent) or 'none'} (of {len(fam)} families)"

@check("V35-8", "exact variational bound: the polarised state is unstable at least up to h_n = [E(N) - E(N-n)]/n for every number n of reversed spins, own exact diagonalisation of n = 1, 2")
def _():
    from equipoise.lattice_graph import CrystalSpinGraph as G
    from equipoise.plateaus import solve_magnetization_plateaus as PL
    n = 20; r = _rng(8).uniform(.5, .65); bs = [(i, (i+1) % n, -1.) for i in range(n)]+[(i, (i+2) % n, r) for i in range(n)]
    def low(k):
        st = list(itertools.combinations(range(n), k)); ix = {s: i for i, s in enumerate(st)}; H = np.zeros((len(st),)*2)
        for s, i in ix.items():
            for a, b, J in bs:
                if (a in s) == (b in s): H[i, i] += J/4
                else: H[i, i] -= J/4; H[ix[tuple(sorted(set(s) ^ {a, b}))], i] += J/2
        return np.linalg.eigvalsh(H)[0]
    e0 = sum(b[2] for b in bs)/4; h1, h2 = e0-low(1), (e0-low(2))/2
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); res = PL(G(n, bs).to_spec(), max_n_down=1)
    msg = " ".join(str(x.message) for x in w)+" ".join(res.guardrail_warnings); told = "saturation_field_h" in msg; h = float(res.saturation_field_h)
    ok = math.isnan(h) or h >= h2-1e-9 or told
    return ok, f"J1 = -1, J2 = {r:.3f} ring of {n}, max_n_down = 1: saturation_field_h = {h:.4f} {'with' if told else 'without'} a word on its accuracy; one magnon {h1:.4f}, pair {h2:.4f}"

@check("V35-9", "definition: the rule V3 of docs/verification_policy.md, on eight short pieces of code")
def _():
    import importlib.util
    s = importlib.util.spec_from_file_location("_cvr", ROOT+"/tools/check_verification_rules.py"); m = importlib.util.module_from_spec(s); sys.modules["_cvr"] = m; s.loader.exec_module(m); x = round(_rng(9).uniform(.1, 9.), 2)
    bad = {"all(...)": f"    return C(passed=all(v < {x} for v in r))\n", "np.all(...)": f"    return C(passed=bool(np.all(r < {x})))\n", "ok &= ...": f"    ok = within(a, 1)\n    ok &= v < {x}\n    return C(passed=ok)\n",
           "second assignment": f"    ok = v < {x}\n    ok = ok and within(a, 1)\n    return C(passed=ok)\n", "tuple": f"    ok, d = (v < {x}), 3\n    return C(passed=ok)\n"}
    good = {"filter": f"    return C(passed=within(worst([v for v in r if v > {x}]), 1.0))\n", "all of verdicts": "    return C(passed=all(c.passed for c in checks))\n", "within": f"    return C(passed=within(v, {x}))\n"}
    hit = lambda t: len(m.check_cross_check_ast("src/equipoise/cross_check.py", ("def f():\n"+t).splitlines())) > 0
    miss = [k for k, t in bad.items() if not hit(t)]; false = [k for k, t in good.items() if hit(t)]
    return not miss and not false, f"not found: {', '.join(miss) or 'none'}; false alarms: {', '.join(false) or 'none'}"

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
