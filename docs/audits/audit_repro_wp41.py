#!/usr/bin/env python3
"""Acceptance checks V20-1 to V20-9 (work package WP41, see AUDIT_HANDOFF_WP41.md), written against main bd6af13 (fixes of WP39).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp41.py [ID ...]
Every check states its reference (own calculation, closed formula or definition); none comes from the package.
AUDIT_SEED=<integer> (default 20) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
A clear ValueError is accepted where the text says "refusal ok", a warning where it says "warning ok", never for the control input.
"""
import importlib.util, itertools, math, os, pathlib, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
KB = 8.617333262e-5   # eV/K
SEED = int(os.environ.get("AUDIT_SEED", "20"))
_spec = importlib.util.spec_from_file_location("_audit_wp38", pathlib.Path(__file__).with_name("audit_repro_wp38.py")); W = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(W)
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 2000+k])

def _u(rng, a, b, d=2): return round(float(rng.uniform(a, b)), d)

def _try(f):
    """value (None when refused or crashed), text of the refusal ('' if none), whether it was a clear refusal, warnings"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x, why, clear = f(), "", False
        except (ValueError, NotImplementedError) as e: x, why, clear = None, f"{type(e).__name__}: {str(e)[:90]}", True
        except Exception as e: x, why, clear = None, f"{type(e).__name__}: {str(e)[:90]}", False
    return x, why, clear, " | ".join(str(m.message) for m in w)

# ==================== models and specifications

def _spin1_levels(L, D, beta, ring):
    """lowest level of a spin-1 chain, sum S.S + beta (S.S)^2 + D sum Sz^2, in every sector Sz >= 0 (own matrices), and its second level for Sz = 0"""
    r = math.sqrt(2.); p = np.array([[0, r, 0], [0, 0, r], [0, 0, 0]]); z = np.diag([1., 0, -1]); ss = np.kron(z, z)+.5*(np.kron(p, p.T)+np.kron(p.T, p)); h = ss+beta*ss@ss
    st = list(itertools.product(range(3), repeat=L)); E = {}
    for m in range(L+1):
        b = [s for s in st if L-sum(s) == m]; ix = {s: i for i, s in enumerate(b)}; H = np.zeros((len(b),)*2)
        for s, i in ix.items():
            H[i, i] += D*sum(q != 1 for q in s)
            for a in range(L if ring else L-1):
                c = (a+1) % L
                for u in range(3):
                    v = s[a]+s[c]-u
                    if 0 <= v < 3 and h[3*u+v, 3*s[a]+s[c]]: t = list(s); t[a], t[c] = u, v; H[ix[tuple(t)], i] += h[3*u+v, 3*s[a]+s[c]]
        E[m] = np.linalg.eigvalsh(H)
    return E

@check("V20-1", "own levels of open spin-1 chains in every S^z sector: haldane_gap is what the documentation says, the bulk gap E0(S^z = 2) - min(E0(0), E0(1)) above the four edge states, for ed and mps and for every length; the key gap stays the lowest excitation, also with mps and D < 0, where it lies in the sector of the ground state; second control: ring, no edge states, both keys are the lowest excitation")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    rng = _rng(1); ok = True; out = []
    for L, sv, ring in ((6, "ed", 0), (7, "ed", 0), (6, "mps", 0), (6, "ed", 1)):
        D, be = _u(rng, *((-.1, -.04) if sv == "mps" else (.03, .25))), _u(rng, 0, .3); E = _spin1_levels(L, D, be, ring); lv = np.sort(np.concatenate([E[0]]+[np.repeat(E[m], 2) for m in range(1, L+1)])); low = float((lv-lv[0])[lv-lv[0] > 1e-7][0]); bulk = low if ring else float(E[2][0]-min(E[0][0], E[1][0]))
        o = R(S("spin1_haldane_chain", n_sites=L, bc_x="periodic" if ring else "open", J=1., D_aniso=D, beta_bq=be), solver=sv, compute_gap=True, **(dict(chi_max=32, n_sweeps=8) if sv == "mps" else {}))["observables"]; g, h = o["gap"], o["haldane_gap"]
        t = 1e-6 if sv == "ed" else 3e-3; ok &= g is not None and h is not None and abs(g-low) < t and abs(h-bulk) < t; out.append(f"{L} spins, {sv}{', ring (control)' if ring else ''}: haldane_gap {h:.4f} (exact {bulk:.4f}), gap {g:.4f} (exact {low:.4f})")
    return ok, "; ".join(out)

@check("V20-2", "definition: with_param with the value that the specification already has, or with another value and then back, is the same model (two_sz of Hubbard, t-J and spin-1 models); the run of the constructor is the reference; control: from two_sz = 0 to 2")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    rng = _rng(2); U, J, D = _u(rng, 3, 7), _u(rng, .3, .6), _u(rng, .1, .4); ok = True; out = []; e = lambda s: float(R(s, solver="ed")["observables"]["energy"]); o2 = dict(bc_x="open", bc_y="open")
    for nm, k in (("hubbard_1d", dict(n_sites=4, bc_x="open", U=U, n_elec=4)), ("hubbard_2d", dict(l1=2, l2=2, U=U, n_elec=4, **o2)), ("multilayer_hubbard_2d", dict(l1=2, l2=1, n_layers=2, U=U, n_elec=4, **o2)), ("tj_lattice", dict(l1=2, l2=3, J=J, n_elec=4, **o2)), ("spin1_haldane_chain", dict(n_sites=4, bc_x="open", D_aniso=D))):
        a, b = S(nm, two_sz=2, **k), S(nm, two_sz=0, **k); ref = e(a); q = {"up from 0 (control)": lambda: b.with_param("two_sz", 2), "same value": lambda: a.with_param("two_sz", 2), "0 and back": lambda: a.with_param("two_sz", 0).with_param("two_sz", 2)}; r = {n: _try(lambda f=f: e(f())) for n, f in q.items()}
        ok &= all(x is not None and abs(x-ref) < 1e-8 for x, *_ in r.values()); out.append(f"{nm}: constructor {ref:.4f}, "+", ".join(f"{n} {why or f'{x:.4f}'}" for n, (x, why, _c, _w) in r.items()))
    return ok, "; ".join(out)

@check("V20-3", "definition: J and J_dimer (J_prime and J_inter) are two names of one coupling of the Shastry-Sutherland lattice; two different values are refused, or they give one model in the constructor and in from_dict, whatever the order of the entries; control: equal values")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    rng = _rng(3); a, b = _u(rng, .75, .9), _u(rng, 1.1, 1.3); ok = True; out = []; e = lambda s: float(R(s, solver="ed")["observables"]["energy"]); f = dict(family="shastry_sutherland_2d", l1=1, l2=2, bc_x="open", bc_y="open")
    for nm, k in (("J_prime and J_inter", dict(J=.5, J_prime=a, J_inter=b)), ("J and J_dimer", dict(J=.5, J_dimer=.3, J_prime=b)), ("equal values (control)", dict(J=.5, J_dimer=.5, J_prime=a, J_inter=a))):
        r = [_try(lambda: e(S(**f, **k))), _try(lambda: e(S.from_dict({**f, **k}))), _try(lambda: e(S.from_dict({**f, **dict(reversed(k.items()))})))]; v = [x for x, *_ in r]; good = (all(c for _x, _y, c, _w in r) and "control" not in nm) or (all(x is not None for x in v) and max(v)-min(v) < 1e-8); ok &= good; out.append(f"{nm}: "+", ".join(f"{n} {y or round(x, 5)}" for n, (x, y, _c, _w) in zip(("constructor", "from_dict", "from_dict in the other order"), r)))
    return ok, "; ".join(out)

# ==================== response functions, Monte Carlo

@check("V20-4", "own response of coupled dimers in a field: lines of the dimer, moved by the 3x3 RPA of the coupling between the dimers (two bonds per dimer, one per ion, each between neighbouring spins; exact at q = 0 and pi), each a Gaussian with its exact Kramers-Kronig partner (Dawson function); the result at a frequency does not depend on how far the frequency window goes to the negative side (5 % of the largest value; refusal or a warning about the window ok); control: the full window")
def _():
    import equipoise as eq
    rng = _rng(4); J, h, Jp, T, eta = _u(rng, 1.3, 1.7), _u(rng, .7, 1.), _u(rng, .3, .4), 6., .1; X, Y, Z = W._vfitp_spin(.5); I = np.eye(2); A, B = [np.kron(a, I) for a in (X, Y, Z)], [np.kron(I, a) for a in (X, Y, Z)]; qs = [0., np.pi]; ok = True; out = []; kt = 1e3*KB*T
    u = np.linspace(0, 14, 1401); g = np.exp(-u*u/4); g[0] *= .5; daw = lambda x: .5*np.sin(np.multiply.outer(x, u))@g*.01     # Dawson function from its sine integral
    def own(w, s, jp):
        """chi(q, w) per ion in muB^2/meV, first index a, second index b; s is the sign convention of the field term. The response without broadening is m^+ f (gaps + J(q) m m^+ f - w)^-1 m"""
        e, v = np.linalg.eigh(J*sum(a@b for a, b in zip(A, B))+s*h*(A[2]+B[2])); p = np.exp(-(e-e[0])/kt); p /= p.sum(); r = []
        for q in qs:
            m = np.array([2*v.conj().T@(a+np.exp(1j*q)*b)@v/2**.5 for a, b in zip(A, B)]); gap = e[:, None]-e[None]; k = abs(gap) > 1e-9; m = m[:, k].T; left = m.conj().T*(p[None]-p[:, None])[k]
            lines, modes = np.linalg.eig(np.diag(gap[k])+jp*math.cos(q)/4*m@left); left, right = left@modes, np.linalg.solve(modes, m); x = (lines.real[:, None]-w)/(2**.5*eta)
            r.append(np.einsum("al,lb,lw->abw", left, right, 2**.5/eta*daw(x)+1j*np.pi*np.exp(-x*x)/eta/math.sqrt(2*np.pi)))
        return np.stack(r, 2)
    for lo in (-8, -3, 0):
        w = np.linspace(lo, 8, (8-lo)*100+1); k = w >= 0; sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", l1=2, bc_x="open", J=J, hz=h, metadata={"energy_unit": "meV"}); nm = f"{lo}..8{' (control)' if lo == -8 else ''}"
        def run(jp):
            d = eq.exact_lehmann_dynamical_spin_correlations(sp, [T], omegas_meV=w, q_vectors=[[q] for q in qs], eta_broadening_meV=eta, t_max_meV_inv=60., g_tensor=2*np.eye(3)); r = eq.cluster_perturbation_susceptibility(d, [([2.], jp), ([-2.], jp)], q_vectors=[[q] for q in qs], g_tensor=2., strict=False); return np.asarray(r.chi_dyn_cpt_ion_muB2_per_meV[0])[..., k], " | ".join(map(str, r.warnings))
        dev = []; told = False
        for jp in (1e-9, Jp):
            x, why, clear, w2 = _try(lambda: run(jp))
            if x is None: dev.append(why); told |= clear; continue
            dev.append(min(float(abs(x[0]-z).max()/abs(z).max()) for s in (1, -1) for z0 in [own(w[k], s, jp)] for z in (z0, np.swapaxes(z0, 0, 1)))); told |= any(q in (w2+x[1]).lower() for q in ("window", "frequency grid", "negative"))
        ok &= all(isinstance(q, float) and q < .05 for q in dev) or (told and lo != -8); out.append(f"{nm}: "+", ".join(f"{n} {q if isinstance(q, str) else f'{100*q:.1f} %'}" for n, q in zip(("uncoupled", "coupled"), dev))+(", warned" if told else ""))
    return ok, f"J = {J}, field {h}, J' = {Jp}, largest deviation from my values: "+"; ".join(out)

@check("V20-5", "definition: a stiffness is an intensive quantity; for a cubic crystal that is periodic in three directions, spin_stiffness_2d_meV has a fixed ratio to the stiffness per site along the axes, whatever the size (NaN, refusal or a warning ok); control: square lattice")
def _():
    import equipoise as eq
    J = _u(_rng(5), .8, 1.2); ok = True; out = []
    for nm, d in (("square (control)", 2), ("cubic", 3)):
        def f(L):
            sp = eq.CrystalSpinGraph.from_unit_cell(np.eye(3)[:d, :d].tolist(), [[0.]*d], [(0, 0, tuple(int(x) for x in r), {"J_tensor": J*np.eye(3)}) for r in np.eye(d)], shape=(L,)*d, bc=("periodic",)*d).to_spec()
            r = eq.run_sse_thermodynamics(sp, [6.], n_therm=100, n_sweeps=200, seed=SEED); return float(r.spin_stiffness_2d_meV[0])/float(np.mean(np.asarray(r.spin_stiffness_axes_per_site_meV)[0, :d]))
        r = [_try(lambda L=L: f(L)) for L in (2, 4, 6 if d == 2 else 5+1)]; v = [x for x, *_ in r]; told = d == 3 and all(x is None and c or (x is not None and (x != x or "stiffness" in w.lower())) for x, _y, c, w in r)
        ok &= told or (all(x is not None and x == x for x in v) and max(v)-min(v) < 1e-6*max(v)); out.append(f"{nm}: ratio for 2, 4, 6 sites along the edge "+", ".join(y or f"{x:.3f}" for x, y, *_ in r))
    return ok, "; ".join(out)

# ==================== superconductivity

class _Gap:
    """own mean-field theory of one orbital per site with singlet pairing on bonds: grand potential of the 2x2 (Nambu) matrices and its gap equation; g = pairing strength per bond"""
    def __init__(o, bonds, t, g, nk, mu, kT):
        k = 2*np.pi*np.arange(nk)/nk; x, y = np.meshgrid(k, k, indexing="ij"); o.c = np.array([2*np.cos(a*x+b*y).ravel() for a, b in bonds]); o.xi = -t*o.c.sum(0)-mu; o.g, o.kT, o.n = g, kT, nk*nk
    def omega(o, d): E = np.sqrt(o.xi**2+abs(d@o.c)**2); return float((o.xi-E-2*o.kT*np.log1p(np.exp(-E/o.kT))).mean()+2/o.g*(abs(d)**2).sum())
    def step(o, d): D = d@o.c; E = np.sqrt(o.xi**2+abs(D)**2)+1e-300; return o.g/4/o.n*(o.c@(D/E*np.tanh(E/2/o.kT)))
    def lowest(o, rng):
        """state of lowest grand potential from ten random complex starts by plain iteration, which leaves saddle points"""
        best = (math.inf, None)
        for _k in range(10):
            d = rng.normal(size=len(o.c))+1j*rng.normal(size=len(o.c)); d *= .5/abs(d).max()
            for _i in range(3000):
                e = o.step(d); r = abs(e-d).max(); d = .3*d+.7*e
                if r < 1e-11: break
            if r < 1e-9: best = min(best, (o.omega(d), tuple(d)), key=lambda q: q[0])
        return best

@check("V20-9", "own mean-field theory of singlet pairing on the bonds of a triangular lattice (grand potential, gap equation, lowest of ten random starts): the converged state has the lowest grand potential (1 % of the condensation energy), or a warning says that a lower state may exist; control: square lattice")
def _():
    from equipoise import superconducting_nambu as s
    rng = _rng(9); ok = True; out = []; tri, sq = [(1, 0), (0, 1), (-1, 1)], [(1, 0), (0, 1)]
    for nm, b, J, mu, kT, nk in [("square (control)", sq, 3., _u(rng, -.6, -.2), .05, 16)]+[("triangular", tri, _u(rng, *r), _u(rng, *m), T, n) for r, m, T, n in (((3.8, 4.2), (.8, 1.1), .05, 14), ((3.4, 3.7), (1.5, 1.7), .05, 14), ((4.8, 5.2), (-.6, -.4), .1, 12))]:
        o = _Gap(b, 1., .75*J, nk, mu, kT); O, d = o.lowest(rng); O0 = o.omega(np.zeros(len(b))); ex = np.array(d)
        r, why, _c, w = _try(lambda: s.run_nambu_bdg(W._vbdgwb(1, [(0, 0, q, -1.) for q in b]), W._vbdgJkern(1, [(0, 0, q, J) for q in b]), kT=kT, nk=(nk, nk), mu=mu, pairing_source="bare", energy_unit="eV"))
        if r is None or not r.converged: ok = False; out.append(f"{nm} J = {J}, mu = {mu}: {why or 'not converged'}"); continue
        x = np.fft.ifft2(r.delta_k[..., 0, 0]); p = np.array([x[-a % nk, -c % nk] for a, c in b]); rel = (o.omega(p)-O)/(O0-O); told = any(q in (w+" ".join(r.warnings)).lower() for q in ("lower free energy", "saddle", "competing")); ok &= rel < .01 or (told and nm == "triangular"); ph = lambda v: "/".join(f"{abs(z):.2f}" for z in v)+(" complex" if abs((v**2).sum()) < .99*(abs(v)**2).sum() else " real")
        out.append(f"{nm} J = {J}, mu = {mu}: bonds {ph(p)} (lowest state {ph(ex)}), lacks {100*rel:.1f} % of the condensation energy{', warned' if told else ''}")
    return ok, "; ".join(out)

# ==================== fits

@check("V20-6", "closed form sigma^2 (A^T A)^-1 of a straight line: standard errors when the constant is zero apart from rounding (deviations of 1e-9 and 1e-12 in the data, error bars 0.05), 2 %; controls: constant 3, and deviations of 1e-6")
def _():
    rng = _rng(6); x = np.linspace(0, 10, 21); a = _u(rng, 1.5, 2.5); s = .05; A = np.column_stack([x, np.ones(21)])/s; C = np.sqrt(np.diag(np.linalg.inv(A.T@A))); ok = True; out = []
    for nm, c, no in (("constant 3 (control)", 3., 1e-9), ("deviations 1e-6 (control)", 0., 1e-6), ("deviations 1e-9", 0., 1e-9), ("deviations 1e-12", 0., 1e-12), ("no deviation", 0., 0.)):
        v = []
        for _k in range(4):
            y = a*x+c+no*rng.normal(size=21); r = W._vfitp_fit(dict(a=dict(init=1.), c=dict(init=1.)), [dict(name="d", x=x, y=y, sigma=np.full(21, s), model=lambda x, p: p["a"]*x+p["c"])], refuse_on_rank_deficiency=False); v += [r.standard_errors["a"]/C[0], r.standard_errors["c"]/C[1]]
        ok &= all(abs(q-1) < .02 for q in v); out.append(f"{nm}: reported over exact {min(v):.3g} to {max(v):.3g}")
    return ok, "; ".join(out)

@check("V20-7", "known tensors (Cu-63, rotation about two axes, three lines, noise 1 to 4 kHz): the fit finds nu_Q within 5 %, or says that the result is doubtful; own test of the result: its deviation from the data, from rotation_pattern, against that of the true tensors; control: a third axis")
def _():
    from equipoise.fitting import fit_rotation_pattern_tensors as rot
    from equipoise.resonance import NMRProbe
    rng = _rng(7); no = _u(rng, 1e-3, 4e-3, 4); Q = np.array([[2.0245, -.9021, -2.4541], [-.9021, -2.1986, .6075], [-2.4541, .6075, .1741]]); K = 1e-3*np.array([[-1.0243, 2.4335, .0512], [2.4335, -1.8465, -.0944], [.0512, -.0944, -2.4459]]); an = np.arange(6)*30.; AX = [((0, 0, 1.), (1., 0, 0)), ((1., 0, 0), (0, 1., 0)), ((0, 1., 0), (0, 0, 1.))]; ok = True; out = []
    pat = lambda K, Q, n: [np.array([sorted(q["freq_MHz"] for q in sorted(t, key=lambda q: -q["intensity"])[:3]) for t in NMRProbe("63Cu", knight_shift_tensor=K, nu_Q_tensor_MHz=Q).rotation_pattern(an, rotation_axis=a, initial_direction=i, b_ext_T=9.)["transitions_per_angle"]]) for a, i in AX[:n]]
    for n in (3, 2):
        P = pat(K, Q, n); Y = [p+no*rng.normal(size=p.shape) for p in P]; r = rot("63Cu", [dict(angles_deg=an, rotation_axis=a, initial_direction=i, b_ext_T=9., frequencies_MHz=y) for (a, i), y in zip(AX, Y)]); q = np.asarray(r["nu_Q_tensor_MHz"]); d = float(min(abs(q-Q).max(), abs(q+Q).max()))/3.915; k = next(np.asarray(v) for a, v in r.items() if np.shape(v) == (3, 3) and "nu_Q" not in a); rms = lambda p: 1e3*math.sqrt(np.mean([(u-y)**2 for u, y in zip(p, Y)])); told = [w for w in list(r["certificate"].warnings)+[a for a in r["discrete_ambiguities"] if not a.startswith("overall")] if any(s in w.lower() for s in ("residual", "minimum", "minima", "ambig", "solution", "fit"))]
        ok &= d < .05 or (n == 2 and bool(told)); out.append(f"{n} axes{' (control)' if n == 3 else ''}: nu_Q off by {100*d:.1f} % of its largest value, deviation from the data {rms(pat(k, q, n)):.1f} kHz (true tensors {rms(P):.1f} kHz){', warned' if told else ''}")
    return ok, f"noise {1e3*no:.1f} kHz; "+"; ".join(out)

# ==================== vapour growth

def _tie(rng, w, k):
    """two compositions of a ternary regular solution with equal chemical potentials (own Newton iteration), stable against every composition of a grid; None if none is found"""
    mu = lambda y: k*np.log(y)+w@y-.5*y@w@y; sm = lambda u: np.exp(np.r_[u, 0])/np.exp(np.r_[u, 0]).sum(); g = np.array([[i, j, 60-i-j] for i in range(1, 60) for j in range(1, 60-i)])/60.
    for _ in range(60):
        a, b = rng.dirichlet([1, 1, 1]), rng.dirichlet([1, 1, 1])
        if abs(a-b).max() < .3: continue
        z = np.r_[np.log(a[:2]/a[2]), np.log(b[:2]/b[2])]; f = lambda z: np.r_[mu(sm(z[:2]))-mu(sm(z[2:])), sm(z[:2])[2]-a[2]]
        with np.errstate(all="ignore"):
            for _k in range(80):
                r = f(z); M = np.array([(f(z+1e-6*e)-r)/1e-6 for e in np.eye(4)]).T
                if not np.isfinite(M).all() or abs(np.linalg.det(M)) < 1e-14: break
                d = np.linalg.solve(M, -r); z = z+d*min(1, 1/abs(d).max())
                if abs(r).max() < 1e-13: break
            if not np.isfinite(z).all() or abs(f(z)).max() > 1e-10: continue
        p, q = sm(z[:2]), sm(z[2:])
        if abs(p-q).max() > .25 and min(p.min(), q.min()) > .04 and (k*(g*np.log(g)).sum(1)+.5*np.einsum("ij,jk,ik->i", g, w, g)-g@mu(p)).min() > -1e-9: return p, q
    return None

@check("V20-8", "own tie lines of ternary regular solutions (Ga,In,Al)As at 850 K, equal chemical potentials, stable against every other composition: a deposit whose mean composition is unstable (own second derivative) consists of these two phases (3 %), or a warning says that the solution unmixes; refusal ok; controls: a binary gap, and a ternary solution without a gap")
def _():
    from equipoise import vapor_growth as v, melt_growth as m
    rng = _rng(8); T, P = 850., .2; k = KB*T; N = ("Ga", "In", "Al"); gas = ["Ar", "Ga", "In", "Al", "As2", "As4"]; W._VMATD.setdefault("AlAs(s)", ({"Al": 1, "As": 1}, -116.3, 60.3)); G = lambda n: W._vmatg(n, T); c = lambda n: {e: float(x) for e, x in W._VMATD[n][0].items()}; ok = True; out = []; n = bad = near = 0; ex = ""
    def run(ph, o, sp=N):
        """feed of the exact two-phase state and the result of the package; ph = [(amount, composition)]"""
        w = np.array([[o.get((a, b), o.get((b, a), 0.)) for b in N] for a in N]); y0 = ph[0][1]; keep = [i for i in range(3) if N[i] in sp]; mu = {N[i]: G(N[i]+"As(s)")+k*math.log(y0[i])+(w@y0)[i]-.5*y0@w@y0 for i in keep}; las = (G("As4")+k*math.log(1e-4))/4; lam = {"As": las, **{e: x-las for e, x in mu.items()}}; g = [s for s in gas if s in ("Ar", "As2", "As4") or s in sp]
        p = {s: math.exp((sum(lam[e]*x for e, x in c(s).items())-G(s))/k) for s in g if s != "Ar"}; p["Ar"] = P-sum(p.values()); assert p["Ar"] > .1*P; feed = {}
        for s, x in p.items():
            for e, q in c(s).items(): feed[e] = feed.get(e, 0.)+x/P*q
        for a, y in ph:
            feed["As"] += a
            for i in keep: feed[N[i]] += a*float(y[i])
        ss = m.SolidSolutionPhaseSpec("ss", m.SublatticePartitionSpec("s", 1., tuple(sp), {e: e for e in sp}, {e: G(e+"As(s)") for e in sp}, {q: x for q, x in o.items() if set(q) <= set(sp)}), {"As": 1.})
        return _try(lambda: v.evaluate_cvd_deposition_point(v.IdealGasMixtureModel([v.GasSpeciesSpec(s, c(s), standard_gibbs_fn=lambda T, s=s: W._vmatg(s, T)) for s in g]), [ss], feed, T, P, feed_mode="elements"))
    def err(r, ph):
        """largest difference between the returned phases and the exact ones (inf for a single phase)"""
        z = [np.array([y.get(e, 0.) for e in N]) for s in r.immiscible_phase_splits.values() for _a, y in s]; return max(min(abs(q-y).max() for q in z) for _a, y in ph) if len(z) > 1 else math.inf
    om = _u(rng, .19, .23, 3); a, b = 1e-14, .5-1e-9
    for _k in range(200): q = .5*(a+b); a, b = (q, b) if math.log(q/(1-q))+om/k*(1-2*q) < 0 else (a, q)
    ph = [(5e-4, np.array([1-a, a, 0.])), (5e-4, np.array([a, 1-a, 0.]))]; r, why, _c, _w = run(ph, {("Ga", "In"): om}, N[:2]); d = math.inf if r is None else err(r, ph); ok &= d < .03; out.append(f"binary gap (control): {why or f'phases within {d:.4f}'}")
    y = rng.dirichlet([4, 4, 4]); r, why, _c, w = run([(1e-3, y)], {("Ga", "In"): .05, ("Ga", "Al"): .03, ("In", "Al"): .08}); one = r is not None and r.is_single_phase_deposition and "misc" not in w.lower(); ok &= one; out.append(f"no gap (control): {why or ('single phase' if one else 'split or warned')}")
    while n < 12:
        o = [_u(rng, *q, 3) for q in ((.14, .24), (0, .2), (0, .2))]; w = np.array([[0, o[0], o[1]], [o[0], 0, o[2]], [o[1], o[2], 0]]); t = _tie(rng, w, k)
        if t is None: continue
        f = _u(rng, .35, .65); y = f*t[0]+(1-f)*t[1]; B = np.array([[1, -1, 0], [1, 1, -2]])/np.sqrt([[2], [6]])
        if np.linalg.eigvalsh(B@(np.diag(k/y)+w)@B.T)[0] > -.02*k: continue     # keep only clearly unstable means
        n += 1; ph = [(1e-3*f, t[0]), (1e-3*(1-f), t[1])]; r, why, clear, txt = run(ph, {("Ga", "In"): o[0], ("Ga", "Al"): o[1], ("In", "Al"): o[2]}); d = math.inf if r is None else err(r, ph); told = clear or any(q in txt.lower() for q in ("misc", "unmix", "unstable", "gap"))
        if d < .03 or told: continue
        bad += 1; near += d < math.inf; ex = ex or f"; e.g. omega(GaIn, GaAl, InAl) = {o} eV, phases {t[0].round(3).tolist()} and {t[1].round(3).tolist()}, returned: {'one phase '+str({a: round(b, 3) for a, b in next(iter(r.solid_solution_site_fractions.values())).items()}) if d == math.inf else f'two phases off by {d:.2f}'}"
    return ok and not bad, "; ".join(out)+f"; wrong without a word in {bad} of {n} ternary gaps ({bad-near} as one phase, {near} with wrong compositions){ex}"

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
