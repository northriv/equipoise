#!/usr/bin/env python3
"""Acceptance checks of the series V42 (work package WP64, see AUDIT_HANDOFF_WP64.md), written against main 8678f3b
(verification of 2afa214, the repairs of WP63).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp64.py [ID ...]
References: own operators of small spin and electron clusters (commutators with the total spin, time reversal), own 10-site loops
of the hyperhoneycomb lattice, the exact energies of the toric code and of the flux-free Kitaev model.
AUDIT_SEED=<integer> (default 42) changes the inputs that are drawn at random; right code passes for every seed.
A model that is too large for a statement may answer None ("not determined"); it must not answer True or False without a calculation.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import os, subprocess, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "42"))
CHECKS = []
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 4200+k])
def _pick(rng, *a): return a[int(rng.integers(len(a)))]
def _report(bad, n): return not bad, f"{n} comparisons, all right" if not bad else f"{len(bad)} of {n} wrong; first: "+" | ".join(bad[:3])
def _spec(**k):
    from equipoise import SpinModelSpec
    return SpinModelSpec(**k)
def _sym(**k):
    from equipoise import analyze_model
    return analyze_model(_spec(**k))["symmetries"]

S2 = [np.array([[0, 1], [1, 0]], complex)/2, np.array([[0, -1j], [1j, 0]])/2, np.diag([.5, -.5]).astype(complex)]
S3 = [np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], complex)/2**.5, np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]])/2**.5, np.diag([1., 0, -1]).astype(complex)]
def _zero(A): return bool(np.abs(A).max(initial=0) < 1e-10)
def _statements(H, S):
    """(SU(2), conserved axes, time reversal) from the operators themselves; theta = exp(i pi S^y) K"""
    e, u = np.linalg.eigh(S[1]); Y = (u*np.exp(1j*np.pi*e))@u.conj().T; ax = [a for a, s in zip("xyz", S) if _zero(H@s-s@H)]
    return len(ax) == 3, ax, _zero(Y@H.conj()-H@Y)
class Electrons:
    """dense Jordan-Wigner operators of n sites with modes 2i (up) and 2i+1 (down)"""
    def __init__(self, n):
        a = np.array([[0, 1], [0, 0]], complex); Z = np.diag([1., -1.]); self.n = n; self.c = []
        for m in range(2*n):
            o = np.eye(1)
            for k in range(2*n): o = np.kron(o, Z if k < m else a if k == m else np.eye(2))
            self.c.append(o)
        d = [x.conj().T for x in self.c]; self.N = [d[m]@self.c[m] for m in range(2*n)]; self.d = d
        self.S = [[sum(S2[k][p, q]*d[2*i+p]@self.c[2*i+q] for p in (0, 1) for q in (0, 1)) for k in range(3)] for i in range(n)]
    def hop(self, i, j, t): return sum(t*(self.d[2*i+s]@self.c[2*j+s]+self.d[2*j+s]@self.c[2*i+s]) for s in (0, 1))
    def dot(self, i, j): return sum(self.S[i][k]@self.S[j][k] for k in range(3))
    def total(self): return [sum(self.S[i][k] for i in range(self.n)) for k in range(3)]

@check("V42-1", "energy of the toric code -(A + B) L1 L2 with degeneracy 4, and of the open flux-free Kitaev lattice -sum of the singular values of K/4")
def v42_1():
    from equipoise import run_experiment
    rng = _rng(1); bad = []; n = 0
    sizes = [(a, b) for a in range(16, 34) for b in range(16, 34) if 512 <= a*b <= 540]; big = sizes[int(rng.integers(len(sizes)))]
    def energy(what, want, tol, solver, **k):
        nonlocal n; n += 1
        try: o = run_experiment(_spec(**k), solver=solver)["observables"]
        except Exception as e: bad.append(f"{what}, {2*k['l1']*k['l2']} spins: {type(e).__name__}: {str(e)[:80]}"); return
        if not abs(o["energy"]-want) <= tol*abs(want): bad.append(f"{what}, {2*k['l1']*k['l2']} spins: energy {o['energy']:.6f}, right {want:.6f}")
        if solver == "stabilizer" and o["topological_ground_state_degeneracy"] != 4: bad.append(f"{what}: degeneracy {o['topological_ground_state_degeneracy']}")
    for a, b in ((4, 5), big): energy("toric code", -2.*a*b, 1e-12, "stabilizer", family="toric_code_2d", l1=a, l2=b)
    K = rng.uniform(.5, 1.2, 3)
    for L in (6, 23):
        M = np.zeros((L*L, L*L)); at = lambda i, j: i*L+j
        for i in range(L):
            for j in range(L):
                M[at(i, j), at(i, j)] = K[2]
                if i: M[at(i, j), at(i-1, j)] = K[0]
                if j: M[at(i, j), at(i, j-1)] = K[1]
        energy("Kitaev model", -np.linalg.svd(M/4, compute_uv=False).sum(), 1e-9, "free_majorana", family="kitaev_honeycomb", l1=L, l2=L, bc_x="open", bc_y="open", Kx=K[0], Ky=K[1], Kz=K[2])
    n += 1; m = int(rng.integers(1024, 1200))
    try: _sym(family="heisenberg_xyz_chain", n_sites=m, J=1.)
    except Exception as e: bad.append(f"analyze_model, chain of {m} spins: {type(e).__name__}: {str(e)[:80]}")
    return _report(bad, n)

@check("V42-2", "conserved axes read from the couplings; the same model with fewer than 256 qubits gives the same answer")
def v42_2():
    rng = _rng(2); bad = []; n = 0; h = float(rng.uniform(.1, .6)); a, b, c = (float(x) for x in rng.uniform(.4, 1.5, 3)); L = int(rng.integers(12, 15)); N = int(rng.integers(258, 330)); X = ["x", "y", "z"]
    hc = lambda l, **k: dict(l1=l, l2=l, **k); cases = [
        ("Kitaev model", "kitaev_honeycomb", lambda s: hc(4 if s else L, K=1.), [], True),
        ("Kitaev-Heisenberg model", "kitaev_heisenberg", lambda s: hc(4 if s else L, K=a, J=b), [], True),
        ("Heisenberg model", "kitaev_heisenberg", lambda s: hc(4 if s else L, K=0., J=b), X, True),
        ("Heisenberg chain, field x", "heisenberg_xyz_chain", lambda s: dict(n_sites=20 if s else N, J=1., hx=h), ["x"], False),
        ("XXZ chain", "heisenberg_xyz_chain", lambda s: dict(n_sites=20 if s else N, Jx=a, Jy=a, Jz=a+.3), ["z"], True),
        ("XYZ chain", "heisenberg_xyz_chain", lambda s: dict(n_sites=20 if s else N, Jx=a, Jy=a+.2, Jz=a+.5), [], True),
        ("Kondo lattice", "kondo_lattice_1d", lambda s: dict(n_sites=8 if s else 86+L, t=1., J_K=c, n_elec=6), X, True),
        ("Kondo lattice, field z", "kondo_lattice_1d", lambda s: dict(n_sites=8 if s else 86+L, t=1., J_K=c, n_elec=6, hz=h), ["z"], False)]
    for name, fam, k, axes, tr in cases:
        for small in (True, False):
            n += 1; s = _sym(family=fam, **k(small)); size = "small" if small else "over 256 qubits"
            for key, want in (("su2_spin_rotation_conserved", len(axes) == 3), ("u1_conserved_spin_axes", axes), ("time_reversal_invariant", tr)):
                if not (s[key] == want or (s[key] is None and not small)): bad.append(f"{name}, {size}: {key} {s[key]}, right {want}")
    return _report(bad, n)

def _loops():
    """10-site loops through the first cell of an unbounded hyperhoneycomb lattice: [{(cell, sublattice): channel not on the loop}]"""
    from equipoise.kitaev3d import KitaevHyperhoneycomb3D as K3
    nb = {s: [] for s in range(4)}
    for a, b, d, ch in K3._UNIT_BONDS: nb[a].append((b, np.array(d), ch)); nb[b].append((a, -np.array(d), ch))   # definition of the lattice
    out = {}
    def walk(path, chans):
        cell, sub = path[-1]
        for t, d, ch in nb[sub]:
            if chans and ch == chans[-1]: continue
            q = (tuple(np.array(cell)+d), t)
            if len(path) == 10 and q == path[0] and ch != chans[0]:
                ring = chans+[ch]; key = frozenset(path); out[key] = {p: ({"x", "y", "z"}-{ring[k-1], ring[k]}).pop() for k, p in enumerate(path)}
            elif len(path) < 10 and q not in path: walk(path+[q], chans+[ch])
    for s in range(4): walk([((0, 0, 0), s)], [])
    return list(out.values())

@check("V42-3", "own loop operators: a field h along c gives |[H, W]| = h sqrt(number of its sites whose letter is not c); honeycomb: 4 of 6 sites")
def v42_3():
    rng = _rng(3); bad = []; n = 0; loops = _loops(); assert loops and all(len(w) == 10 for w in loops); h = float(rng.uniform(.1, .7)); L = int(rng.integers(17, 20)); c = _pick(rng, "x", "y", "z")
    def judge(name, s, want):
        nonlocal n; n += 1; got = (s["plaquette_flux_conserved"], s["max_flux_commutator_hs_norm"])
        if got[0] is None: return
        if got[0] != (want == 0) or abs(got[1]-want) > 1e-8*max(1., want): bad.append(f"{name}: conserved {got[0]}, norm {got[1]:.4f}; right {want == 0}, {want:.4f}")
    B = lambda v, a: dict(B_cubic=tuple(v if x == a else 0. for x in "xyz"), mu_b=1., g_ab=1., g_c=1.)
    for l in (4, L):
        judge(f"Kitaev model {l}x{l}", _sym(family="kitaev_honeycomb", l1=l, l2=l, K=1., bc_x="periodic", bc_y="periodic"), 0.)
        judge(f"Kitaev model {l}x{l}, field {c}", _sym(family="kitaev_honeycomb", l1=l, l2=l, K=1., bc_x="periodic", bc_y="periodic", **B(h, c)), 2*h)
        n += 1; s = _sym(family="kitaev_heisenberg", l1=l, l2=l, K=1., J=h)
        if s["plaquette_flux_conserved"]: bad.append(f"Kitaev-Heisenberg model {l}x{l}: conserved")
    hh = dict(family="hyperhoneycomb_3d", l1=3, l2=3, l3=3, K=1.); judge("hyperhoneycomb lattice", _sym(**hh), 0.)
    judge(f"hyperhoneycomb lattice, field {c}", _sym(**hh, **B(h, c)), h*max(sum(x != c for x in w.values()) for w in loops)**.5)
    site = int(rng.integers(108)); F = np.zeros((108, 3)); F[site, "xyz".index(c)] = h   # every site lies on loops with each of the three letters
    judge(f"hyperhoneycomb lattice, field {c} on site {site} only", _sym(**hh, metadata={"local_fields": F.tolist()}), h)
    return _report(bad, n)

@check("V42-4", "commutators with own dense operators of the 4-site bilayer; without a field SU(2) holds for every lattice")
def v42_4():
    rng = _rng(4); bad = []; n = 0; E = Electrons(4); S = E.total()
    def judge(name, s, want):
        nonlocal n; n += 1; got = (s["su2_spin_rotation_conserved"], s["u1_conserved_spin_axes"], s["time_reversal_invariant"])
        if got != want: bad.append(f"{name}: SU(2) {got[0]}, axes {got[1]}, time reversal {got[2]}; right {want}")
    for k in range(6):
        t, tp, U = (float(x) for x in rng.uniform(.3, 2, 3)); hz = 0. if k < 4 else float(rng.uniform(.1, .5)); lf = [0., 0.] if k < 3 else [float(x) for x in rng.uniform(.1, .5, 2)]
        H = sum(E.hop(2*0+l, 2*1+l, -t) for l in (0, 1))+sum(E.hop(2*r, 2*r+1, -tp) for r in (0, 1))+U*sum(E.N[2*i]@E.N[2*i+1] for i in range(4))-sum((hz+lf[i % 2])*E.S[i][2] for i in range(4))   # site = 2 r + layer
        judge(f"2x1 bilayer, hz {hz:.2f}, layer fields {np.round(lf, 2).tolist()}", _sym(family="multilayer_hubbard", l1=2, l2=1, n_layers=2, t=t, t_perp=tp, U=U, n_up=2, n_down=1, hz=hz, **(dict(metadata={"layer_fields": lf}) if any(lf) else {})), _statements(H, S))
    for l1, l2, m in ((2, 2, 2), (2, 1, 3), (3, 1, 2)): judge(f"{l1}x{l2}, {m} layers", _sym(family="multilayer_hubbard", l1=l1, l2=l2, n_layers=m, t=1., U=4., n_up=2, n_down=1), (True, ["x", "y", "z"], True))
    return _report(bad, n)

@check("V42-5", "commutators with own operators: 3-site t-J chain without double occupancy; spin-1 chain of 4 sites, singular values of i[H, S^a]")
def v42_5():
    from equipoise.symmetry import SymmetryReducedSolver, discover_symmetries
    rng = _rng(5); bad = []; n = 0; E = Electrons(3); keep = np.flatnonzero(sum(np.diag(E.N[2*i]@E.N[2*i+1]).real for i in range(3)) == 0); cut = np.ix_(keep, keep); S = [s[cut] for s in E.total()]
    vec = lambda k, v: tuple(v if i == k else 0. for i in range(3)); o = (0., 0., 0.); v, w = (float(x) for x in rng.uniform(.2, .7, 2))
    for D, B in [(o, vec(k, v)) for k in range(3)]+[(vec(k, w), o) for k in range(3)]+[(vec(k, w), vec(k, v)) for k in range(3)]+[(vec(0, w), vec(1, v)), ((w, 0., w), o), (o, (v, v, 0.)), (o, o)]:
        H = sum(E.hop(i, i+1, -1.)+.4*E.dot(i, i+1)+sum(D[k]*(E.S[i][(k+1) % 3]@E.S[i+1][(k+2) % 3]-E.S[i][(k+2) % 3]@E.S[i+1][(k+1) % 3]) for k in range(3)) for i in (0, 1))-sum(B[k]*E.S[i][k] for i in range(3) for k in range(3))
        s = _sym(family="tj_lattice", l1=3, l2=1, t=1., J=.4, n_up=1, n_down=1, Dm=D, B_cubic=B, mu_b=1., g_ab=1., g_c=1.); got = (s["su2_spin_rotation_conserved"], s["u1_conserved_spin_axes"], s["time_reversal_invariant"]); want = _statements(H[cut], S); n += 1
        if got != want: bad.append(f"t-J, D {np.round(D, 2).tolist()}, field {np.round(B, 2).tolist()}: {got}, right {want}")
    op = [[np.kron(np.kron(np.eye(3**i), s), np.eye(3**(3-i))) for s in S3] for i in range(4)]; tot = [sum(op[i][k] for i in range(4)) for k in range(3)]
    for D, B in ((0., vec(0, v)), (0., vec(1, v)), (0., vec(2, -v)), (0., (v, -w, w)), (w, vec(2, v)), (w, vec(0, v)), (w, o), (0., o)):
        H = sum(sum(op[i][k]@op[i+1][k] for k in range(3)) for i in range(3))+sum(D*op[i][2]@op[i][2]-sum(B[k]*op[i][k] for k in range(3)) for i in range(4))
        C = np.array([(1j*(H@s-s@H)).ravel()/9 for s in tot]); W, V = np.linalg.eigh((C.conj()@C.T).real); sv = np.sqrt(np.maximum(W, 0)); kind = "SU(2)" if sv[2] < 1e-7 else "U(1)" if sv[0] < 1e-7 else "none"
        sp = _spec(family="spin1_haldane_chain", n_sites=4, J=1., D_aniso=D, B_cubic=B); d = discover_symmetries(sp); n += 1; name = f"spin 1, D {D:.2f}, field {np.round(B, 2).tolist()}"
        if d.continuous_spin_symmetry != kind: bad.append(f"{name}: {d.continuous_spin_symmetry}, right {kind}")
        elif kind == "U(1)" and abs(abs(np.dot(d.conserved_u1_axis, V[:, 0]))-1) > 1e-9: bad.append(f"{name}: axis {d.conserved_u1_axis}, right {np.round(V[:, 0], 3).tolist()}")
        x = np.sort(np.asarray(d.continuous_spin_commutator_singular_values_meV, float))
        if (kind == "SU(2)") != bool(x[2] < 1e-7) or (kind != "none") != bool(x[0] < 1e-7): bad.append(f"{name}: singular values {np.round(x, 3).tolist()} do not belong to {kind}, own {np.round(sv, 3).tolist()}")
        e = np.sort(SymmetryReducedSolver(sp).full_spectrum_meV()); own = np.linalg.eigvalsh(H)
        if len(e) != len(own) or np.abs(e-own).max() > 1e-9*np.abs(own).max(): bad.append(f"{name}: wrong spectrum")
    return _report(bad, n)

_CHILD = """
import os, sys, unittest, warnings; warnings.simplefilter("ignore"); sys.path.insert(0, os.path.join(os.getcwd(), "tests"))
import test_random_ed_spin_dynamics as t, random_ed_harness as h
if sys.argv[1] == "control":
    r = unittest.TestResult(); t.TestTolerances("test_deterministic_routes_reject_wrong_models").run(r); f = [str(x[0]).split("(changed=")[-1][:20] for x in r.failures+r.errors]
    print("RESULT", "ok" if r.testsRun and not f else "fails: "+", ".join(f))
else:
    class Spy:
        seen = set()
        def run(self, case, route, call): return call()
        def compare(self, case, route, quantity, got, want, tol): self.seen.add(quantity); return True
    for name, draw, check, count in t.GROUPS.values():
        if check is not t.check_sectors: continue
        for case in h.draw_cases(name, 40, draw):
            if "local" in case.features and not Spy.seen: t.check_sector_decomposition(Spy(), case, case.params["model"])
    print("RESULT", "ok" if any(q.startswith("chi") for q in Spy.seen) else "compares only "+", ".join(sorted(Spy.seen)))
"""
@check("V42-6", "a negative control must hold for every seed (own survey: seeds 1-90); the susceptibility with site fields agrees with exact diagonalisation")
def v42_6():
    rng = _rng(6); jobs = [("control", s) for s in (7, 2026, *(int(x) for x in rng.integers(1, 10**6, 4)))]+[("local", 20261225)]; bad = []
    run = lambda j: subprocess.Popen([sys.executable, "-c", _CHILD, j[0]], env={**os.environ, "EQUIPOISE_RANDOM_ED_SEED": str(j[1]), "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for a in range(0, len(jobs), 2):   # two at a time
        for j, p in [(j, run(j)) for j in jobs[a:a+2]]:
            out, err = p.communicate(timeout=300); r = [x[7:] for x in out.splitlines() if x.startswith("RESULT ")]; r = r[0] if r else "no result: "+err[-200:]
            if r != "ok": bad.append(f"{'negative control' if j[0] == 'control' else 'model with site fields'}, seed {j[1]}: {r}")
    return _report(bad, len(jobs))

@check("V42-7", "discover_symmetries for electrons: commutators with own dense operators (4 orbitals); Kramers pairs counted in the spectrum with the chosen number of electrons")
def v42_7():
    from equipoise import FermionGraphModel
    from equipoise.symmetry import discover_symmetries
    rng = _rng(7); bad = []; n = 0; E = Electrons(4); S = E.total(); count = np.rint(sum(np.diag(x).real for x in E.N)).astype(int); double = sum(E.N[2*i]@E.N[2*i+1] for i in range(4)); v, w, phi = (float(x) for x in rng.uniform((.2, .2, .4), (.6, .6, 1.2)))
    def judge(name, sp, H, electrons, keep=True):
        nonlocal n; n += 1; k = np.ix_(*[np.flatnonzero((count == electrons) & keep)]*2); h = H[k]; su2, _, tr = _statements(h, [s[k] for s in S]); e = np.linalg.eigvalsh(h); pairs = bool(len(e) % 2 == 0 and np.abs(e[::2]-e[1::2]).max() < 1e-9)
        d = discover_symmetries(sp); got = (d.continuous_spin_symmetry, bool(d.time_reversal_conserved), d.kramers_sign == -1); want = ("SU(2)" if su2 else "U(1)", tr, tr and pairs); top = max(d.continuous_spin_commutator_singular_values_meV)
        if got != want: bad.append(f"{name}: (spin, time reversal, Kramers) {got}, right {want}")
        elif (top < 1e-9) != su2: bad.append(f"{name}: {got[0]}, but the singular values {d.continuous_spin_commutator_singular_values_meV} say the opposite")
    for up, dn in ((2, 1), (1, 1)):
        for hz, lf in ((0., (0., 0.)), (0., (v, -v)), (0., (v, 0.)), (v, (-v, -v)), (v, (0., 0.))):   # site = 2 r + layer; in the fourth case the fields cancel
            k = dict(family="multilayer_hubbard", l1=2, l2=1, n_layers=2, t=1., t_perp=.5, U=4., n_up=up, n_down=dn, hz=hz, **(dict(metadata={"layer_fields": list(lf)}) if any(lf) else {}))
            H = sum(E.hop(l, 2+l, -1.) for l in (0, 1))+sum(E.hop(2*r, 2*r+1, -.5) for r in (0, 1))+4*double-sum((hz+lf[i % 2])*E.S[i][2] for i in range(4)); name = f"bilayer, {up}+{dn} electrons, hz {hz:.2f}, layer fields {np.round(lf, 2).tolist()}"
            judge(name, _spec(**k), H, up+dn); n += 1; a = _sym(**k)["time_reversal_invariant"]; tr = _statements(H, S)[2]
            if a != tr: bad.append(f"{name}: analyze_model says time reversal {a}, right {tr}")
        for kind, a, b in (("real", 1., 1.), ("same phase", np.exp(1j*phi), np.exp(1j*phi)), ("opposite phases", np.exp(1j*phi), np.exp(-1j*phi))):   # hopping of up and down on one bond of the ring
            hop = [(0, 1, a, b), (1, 2, 1., 1.), (2, 3, w, w), (0, 3, 1., 1.)]; H = 4*double+0j
            for i, j, *t in hop:
                for s in (0, 1): x = -t[s]*E.d[2*i+s]@E.c[2*j+s]; H += x+x.conj().T
            judge(f"ring, {kind}, {up}+{dn} electrons", _spec(family="custom_fermion_lattice", n_sites=4, custom_hoppings=[(i, j, x, y) if x != y else (i, j, x) for i, j, x, y in hop], U=4., n_up=up, n_down=dn), H, up+dn)
    single = sum(np.diag(E.N[2*i]@E.N[2*i+1]).real+np.diag((np.eye(256)-E.N[2*i])@(np.eye(256)-E.N[2*i+1])).real for i in (2, 3)) < .5   # one electron on each localized orbital
    for ne in (1, 2): judge(f"Kondo, 2 sites, {ne} electrons", _spec(family="kondo_lattice_1d", n_sites=2, boundary="open", t=1., J_K=w, n_elec=ne), E.hop(0, 1, -1.)+w*(E.dot(0, 2)+E.dot(1, 3)), ne+2, single)
    for ne in (1, 2):   # no spin: no conserved axis, one electron number, and the complex conjugation K is the time reversal
        d = discover_symmetries(FermionGraphModel(4, [(0, 1, 1.), (1, 2, w), (2, 3, 1.)], spinful=False, n_elec=ne)); n += 1; got = (d.continuous_spin_symmetry, d.conserved_u1_axis, d.particle_number_symmetry, bool(d.time_reversal_conserved), d.kramers_sign)
        if got != ("none", None, "U(1)_N", True, 1): bad.append(f"spinless chain, {ne} electrons: {got}, right ('none', None, 'U(1)_N', True, 1)")
    return _report(bad, n)

def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")]; bad = skipped = 0; unknown = set(want)-{c[0] for c in CHECKS}
    if unknown: print(f"unknown ID: {', '.join(sorted(unknown))}"); return 2
    for ident, ref, fn in CHECKS:
        if want and ident not in want: continue
        t0 = time.time()
        try: ok, msg = fn()
        except Exception as e: ok, msg = False, f"{type(e).__name__}: {str(e)[:300]}"
        ok = None if ok is None else bool(ok); bad += ok is False; skipped += ok is None   # bool(): a NumPy False is not the object False
        print(f"{'SKIP' if ok is None else 'PASS' if ok else 'FAIL'} {ident}  {msg}   [{time.time()-t0:.1f} s]\n            ref: {ref}", flush=True)
    print(f"{bad} failed, {skipped} not run"); return 1 if bad else 0
if __name__ == "__main__": sys.exit(main())
