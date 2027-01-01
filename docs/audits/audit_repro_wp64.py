#!/usr/bin/env python3
"""Acceptance checks of the series V42 (work package WP64, see AUDIT_HANDOFF_WP64.md), written against main 8678f3b
(verification of 2afa214, the repairs of WP63).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp64.py [ID ...]
References: own operators of small spin and electron clusters (commutators with the total spin, time reversal, thermal mean values,
correlations, lowest energies of separate parts, spectra as sums over the levels), own 10-site loops of the hyperhoneycomb lattice,
the exact energies of the toric code and of the flux-free Kitaev model.
AUDIT_SEED=<integer> (default 42) changes the inputs that are drawn at random; right code passes for every seed.
A model that is too large for a statement may answer None ("not determined"); it must not answer True or False without a calculation.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import dataclasses, os, subprocess, sys, time, warnings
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
def _from(d):
    from equipoise import SpinModelSpec
    return SpinModelSpec.from_dict(d)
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

@check("V42-8", "definition: a coupling given in metadata changes the energy, is refused, or is named as unused; site potentials of 9 and more change every model that contains them")
def v42_8():
    from equipoise import run_experiment
    rng = _rng(8); bad = []; n = 0
    models = {"hubbard_1d": dict(n_sites=3), "hubbard_2d": dict(l1=2, l2=2), "multilayer_hubbard_2d": dict(l1=2, l2=1, n_layers=2, n_elec=2, two_sz=0), "tj_lattice": dict(l1=2, l2=2), "tv_chain_1d": dict(n_sites=4), "bose_hubbard_1d": dict(n_sites=3), "anderson_impurity_1d": dict(n_sites=3),
              "kondo_lattice_1d": dict(n_sites=2), "periodic_anderson_1d": dict(n_sites=2), "heisenberg_xyz_chain": dict(n_sites=4, J=1.), "spin1_haldane_chain": dict(n_sites=3, J=1.), "triangular_2d": dict(l1=2, l2=2, J=1.), "kitaev_honeycomb": dict(l1=2, l2=2, K=1.), "toric_code_2d": dict(l1=2, l2=2)}
    for fam, base in models.items():
        e0 = run_experiment(_spec(family=fam, **base), solver="ed", compute_gap=False)["observables"]["energy"]
        layers = 2 if fam == "multilayer_hubbard_2d" else 1; sites = 4 if fam in ("tj_lattice", "multilayer_hubbard_2d") else 3
        for key, size in (("layer_fields", layers), ("onsite_potentials", sites), ("U_onsite", sites)):
            v = [9.*(i+1)+float(rng.uniform(0, 1)) for i in range(size)]; n += 1
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                try: e = run_experiment(_spec(family=fam, **base, metadata={key: v}), solver="ed", compute_gap=False)["observables"]["energy"]
                except ValueError: continue   # refused
            if abs(e-e0) < 1e-9 and not any(key in str(w.message) and "not used" in str(w.message) for w in seen): bad.append(f"{fam}: {key} is ignored without a warning (energy {e:.6f} with and without it)")
    return _report(bad, n)

@check("V42-9", "definition: an explicit input changes the energy, is refused, or is named as unused, and of two inputs that contradict each other one is named or both are refused; analytic: two electrons on two sites with V, J and U")
def v42_9():
    from equipoise import run_experiment
    rng = _rng(9); bad = []; n = 0; f = lambda a=.3, b=.9: float(rng.uniform(a, b))
    def solve(kw):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            try: e = run_experiment(_spec(**kw), solver="ed", compute_gap=False)["observables"]["energy"]
            except ValueError: return None, ""   # refused
        return e, " ".join(str(w.message) for w in seen if "not used" in str(w.message))
    hops = [(0, 1, f()), (1, 2, f()), (0, 2, f())]; ex = [(0, 1, f()), (1, 2, f())]
    G = {"tj": dict(family="tj_lattice", n_sites=3, custom_hoppings=hops, custom_bonds=ex, n_up=1, n_down=1), "el": dict(family="custom_fermion_lattice", n_sites=3, custom_hoppings=hops, U=f(), n_up=1, n_down=1),
         "less": dict(family="custom_fermion_lattice", n_sites=3, custom_hoppings=hops, n_elec=1, metadata={"spinful": False}), "spin": dict(family="custom_spin_lattice", num_spins=3, custom_bonds=ex)}
    H4 = dict(family="hubbard_1d", n_sites=4, U=f(2, 5)); B = dict(family="bose_hubbard_1d", n_sites=3, U=f(), n_max=2); S = dict(family="heisenberg_xyz_chain", n_sites=4, J=1.); T = dict(family="triangular_2d", J=1., cluster_preset="bernu_12")
    cases = [(H4, dict(n_holes=1)), (H4, dict(cluster_preset="ring")), (H4, dict(l3=3)), (H4, dict(metadata={"custom_exchange_bonds": ex})), (dict(family="hubbard_2d", l1=2, l2=2, U=f(2, 5)), dict(n_layers=2)),
             (dict(family="hubbard_2d", l1=2, l2=2, U=f(2, 5)), dict(layer_potentials=(f(), f()))), (S, dict(n_up=1)), (S, dict(n_holes=1)), (S, dict(n_layers=2)), (S, dict(layer_potentials=(f(),))), (B, dict(n_up=1)), (B, dict(B_cryst=(0., f(), f()))),
             (dict(family="tj_1d", l1=4), dict(l2=2)), (T, dict(n_sites=9)), (T, dict(l1=6, l2=6)), (dict(family="toric_code_2d", l1=2, l2=2), dict(n_sites=10)), (dict(family="toric_code_2d", l1=2, l2=2), dict(bc_x="open")),
             (dict(family="kitaev_honeycomb", l1=2, l2=2, K=1.), dict(n_sites=10)), (dict(family="kitaev_heisenberg", l1=2, l2=2, K=1., J=.3), dict(num_spins=10)), (G["tj"], dict(U=f())), (G["tj"], dict(metadata={"layer_fields": [f(), f()]})),
             (G["el"], dict(V_hyb=f())), (G["el"], dict(eps_f=f())), ({**G["el"], "custom_bonds": [dict(u=0, v=1, V=f(), kind="density")]}, dict(V=f())), (G["less"], dict(U=f())), (G["less"], dict(n_up=1)),
             (dict(family="tj_lattice", l1=3, l2=1, n_up=1, n_down=1), dict(t_perp=f())), (dict(family="tj_lattice", l1=3, l2=1, n_up=1, n_down=1), dict(U_parent=f(5, 9))), (dict(family="tj_lattice", l1=2, l2=1, n_layers=2, n_up=1, n_down=1), dict(delta_eps_inner=f())),
             (H4, dict(alpha_nn=f())), (H4, dict(three_site_scale=f())), (S, dict(metadata={"alpha_nn": f()})), (dict(family="kitaev_honeycomb", l1=2, l2=2, K=1.), dict(Jz_dimer=f()))]
    for base, more in cases:
        e0 = solve(base)[0]; e, said = solve({**base, **more}); n += 1; key = next(iter(more)); key = next(iter(more[key])) if key == "metadata" else "Jz" if key == "Jz_dimer" else key
        if e0 is None: bad.append(f"{base['family']} is refused without {key}, too")
        elif e is not None and abs(e-e0) < 1e-9 and (key not in said and not (key == "bc_x" and "boundary" in said)): bad.append(f"{base['family']}: {key} is ignored without a warning (energy {e:.6f} with and without it)")
    for g, name, key in (("spin", "custom_bonds", "J_z"), ("spin", "custom_bonds", "dm"), ("el", "custom_hoppings", "t_dn"), ("el", "custom_bonds", "Vnn"), ("tj", "custom_hoppings", "t_up"), ("tj", "custom_bonds", "Jz")):
        first = {"u": 0, "v": 1, ("t" if "hop" in name else "V" if g == "el" else "J"): f()}; base = {**G[g], name: [first, *(G[g].get(name) or [])[1:]]}
        e0 = solve(base)[0]; e, said = solve({**base, name: [{**first, key: f()}, *base[name][1:]]}); n += 1
        if e0 is None: bad.append(f"{base['family']} is refused without the key {key!r} in {name}, too")
        elif e is not None and abs(e-e0) < 1e-9 and key not in said: bad.append(f"{base['family']}: the key {key!r} in {name} is ignored without a warning")
    v, j, u = f(), f(), f(2, 5); two = dict(n_sites=2, n_up=1, n_down=1, custom_hoppings=[(0, 1, 1.)])
    for fam, exact in (("tj_lattice", v-j), ("custom_fermion_lattice", (v-.75*j+u)/2-np.hypot((v-.75*j-u)/2, 2.))):   # singlet
        e = solve(dict(family=fam, **two, U=u if fam != "tj_lattice" else 0., custom_bonds=[dict(u=0, v=1, V=v, J=j)]))[0]; n += 1
        if e is None or abs(e-exact) > 1e-9: bad.append(f"{fam}: one bond with V and J gives {e}, exact {exact:.6f}")
    t, j = f(), f(); text = _spec(family="tj_lattice", l1=2, l2=2, t=t, J=j, vacancy_sites=(3,)).rendered_hamiltonian_formula(); n += 1
    if f"{t:.4f}" not in text or f"{j:.4f}" not in text: bad.append("the displayed t-J Hamiltonian with a vacancy has no values of t and J")
    pair = dict(family="tj_lattice", l1=2, l2=1, n_up=1, n_down=1); one = dict(family="spin1_haldane_chain", n_sites=3); free = {k: v for k, v in S.items() if k != "J"}; el = {k: v for k, v in G["el"].items() if k != "U"}
    for base, first, second in ((pair, dict(J=f()), dict(U=f(5, 9))), (pair, dict(J_dimer=f()), dict(U=f(5, 9))), (pair, dict(J=f(), V_intra=f()), dict(V=f(1., 2.))), (pair, dict(alpha_nn=f()), dict(metadata={"alpha_nn": f(1., 2.)})),
                                (free, dict(Jx=f(), Jy=f(), Jz=f()), dict(J=f(1., 2.))), (dict(family="triangular_2d", l1=3, l2=1), dict(Jx=.5, Jy=.5), dict(J=f(1., 2.))), (dict(family="kitaev_honeycomb", l1=2, l2=2), dict(Kx=f(), Ky=f(), Kz=f()), dict(K=f(1., 2.))),
                                (el, dict(metadata={"U_onsite": [f(2, 5), f(2, 5), f(2, 5)]}), dict(U=f(6, 9))), ({**one, "J": 1.}, dict(D_aniso=f()), dict(D=f(1., 2.))), ({**one, "J": 1.}, dict(beta_bq=f(.1, .2)), dict(beta=f(.3, .5))),
                                (S, dict(bc_x="periodic"), dict(boundary="open")), (B, dict(n_bosons=2), dict(n_elec=3))):
        e, said = solve({**base, **first, **second}); n += 1
        if solve({**base, **second})[0] is None: bad.append(f"{base['family']} with {', '.join(second)} is refused without {', '.join(first)}, too")
        elif e is not None and not said: bad.append(f"{base['family']}: {', '.join(first)} and {', '.join(second)} contradict each other, and nothing is said (energy {e:.6f})")
    for fam, more, sites in (("trilayer_tj", {}, 6), ("trilayer_hubbard", {}, 6), ("trilayer_hubbard_2d", {}, 6), ("bilayer_hubbard", {}, 4), ("hubbard_2leg", dict(l2=None), 4)):   # the names say how many layers or legs
        got = _spec(**{**dict(family=fam, l1=2, l2=1), **more}).resolved_n_sites(); n += 1
        if got != sites: bad.append(f"{fam} with two sites along x has {got} sites, not {sites}")
    plane = dict(family="tj_lattice", l1=2, l2=1, n_up=1, n_down=1, J=f(), t_perp=f())   # a saved model with one more or another input is the model with that input
    for base, more in ((plane, dict(l3=2)), ({**plane, "n_layers": 2}, dict(layers=3)), (H4, dict(mu=f())), (S, dict(B_cubic=[0., 0., f()])),
                       (dict(family="tj_lattice", l1=3, l2=1, n_up=1, n_down=1, U_parent=f(5, 9), metadata={"include_three_site": True}), dict(include_three_site=False))):
        want, said0 = solve({**base, **({"n_layers": 3} if "layers" in more else more)}); saved = {**_spec(**base).to_dict(), **more}; n += 1
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            try: e = run_experiment(_from(saved), solver="ed", compute_gap=False)["observables"]["energy"]
            except ValueError: e = np.nan
        text = [str(w.message) for w in seen if "not used" in str(w.message)]; shown = [m for m in text if "of the saved specification" in m]; said = len(text) > len(shown)
        if not abs(e-want) < 1e-9 or said != bool(said0): bad.append(f"saved {base['family']} with {more}: energy {e:.6f}, {'a' if said else 'no'} warning; the constructor gives {want:.6f}, {'a' if said0 else 'no'} warning")
        made = _spec(**{**base, **({"n_layers": 3} if "layers" in more else more)}).to_dict(); false = [m for m in shown if made[m.split("=")[0]] == saved[m.split("=")[0]]]   # a value that the file only shows (n_layers=1 beside the new l3=2) is named when the model has another one
        if false: bad.append(f"saved {base['family']} with {more}: {false}, but the model has this value")
    for base in (H4, dict(family="bilayer_hubbard", l1=2, l2=1), dict(family="kondo_lattice_1d", n_sites=2), dict(family="tj_1d", n_sites=4, n_elec=2)):   # a saved model without its spin sector is the model without one
        want = solve(base)[0]; d = {k: v for k, v in _spec(**base, two_sz=2).to_dict().items() if k != "two_sz"}; e = run_experiment(_from(d), solver="ed", compute_gap=False)["observables"]["energy"]; n += 1
        if not abs(e-want) < 1e-9: bad.append(f"saved {base['family']} without two_sz: energy {e:.6f}; the constructor without two_sz gives {want:.6f}")
    for base, name in ((pair, "J"), (pair, "J_dimer"), (one, "J_dimer")):   # no coupling, no energy
        e = solve({**base, name: 0.})[0]; n += 1
        if e is None or abs(e) > 1e-9: bad.append(f"{base['family']}: {name} = 0 gives {e}, exact 0")
    # entries of a list of bonds between two electrons: (site, site, value, kind), a hopping without a value of its own, a spin tensor, a bond from a site to itself
    singlet = {"tj_lattice": lambda v, j: v-j, "custom_fermion_lattice": lambda v, j: (v-.75*j+u)/2-np.hypot((v-.75*j-u)/2, 2.)}
    for fam, exact in singlet.items():
        base = dict(family=fam, **two, **({} if fam == "tj_lattice" else {"U": u})); tensor = dict(u=0, v=1, J=j, J_tensor=(f()*np.eye(3)).tolist())
        for entries, want, key in (([(0, 1, v, "density")], exact(v, 0.), ""), ([(0, 1, j, "exchange")], exact(0., j), ""), ([(0, 1, v, "density"), (0, 1, j, "exchange")], exact(v, j), ""), ([tensor], exact(0., j), "J_tensor"), ([dict(u=0, v=1, J=j), (1, 1, f())], exact(0., j), "(1, 1)")):
            e, said = solve({**base, "custom_bonds": entries}); n += 1
            if e is None or abs(e-want) > 1e-9 or key not in said: bad.append(f"{fam} with the bonds {entries}: {'refused' if e is None else f'energy {e:.6f}'}, exact {want:.6f}, {'nothing is said' if not said else said}")
    t = f(); single = dict(family="tj_lattice", n_sites=2, n_elec=1)
    for more, want, key in ((dict(t=t, custom_hoppings=[dict(u=0, v=1)]), t, ""), (dict(custom_hoppings=[(0, 1, t, 2*t)]), None, ""), (dict(custom_hoppings=[(0, 1, t, t)]), t, ""), (dict(custom_hoppings=[(0, 1, t), (1, 1, f())]), t, "(1, 1)")):
        e, said = solve({**single, **more}); n += 1
        if (e is None) != (want is None) or (e is not None and (abs(e+want) > 1e-9 or key not in said)): bad.append(f"one electron with {more}: {'refused' if e is None else f'energy {e:.6f}'}, exact {'none, the t-J model has one t for both spins' if want is None else round(-want, 6)}, {'nothing is said' if not said else said}")
    # a term that acts on nothing: D without a bond (in the plane all S^z are solved together; one electron up and one down have no energy in a field along z), the pinning field of a label that no site has
    b, h = f(), f(1., 2.); alone = dict(family="tj_lattice", l1=3, l2=1, bc_x="open", vacancy_sites=(1,), hz=h); e, said = solve({**alone, "Dm": (b, 0., 0.)}); n += 1
    if e is None or abs(e) > 1e-9 or "Dm" not in said: bad.append(f"t-J model without a pair of neighbours, Dm in the plane and a field along z: energy {e}, exact 0, {'nothing is said' if not said else said}")
    e0 = solve(G["spin"])[0]
    for label in (0, 7):
        e, said = solve({**G["spin"], "pinning_field": h, "pinning_sublattice": label}); n += 1
        if (abs(e-e0) < 1e-9) != ("pinning_field" in said): bad.append(f"pinning field on the sites with the label {label}: energy {e:.6f}, {e0:.6f} without it, {'nothing is said' if not said else said}")
    # a copy with changes, and a saved model that was edited, are the model with these inputs
    chain = dict(family="heisenberg_xyz_chain", n_sites=3, J=1., bc_x="open"); hole = dict(family="tj_lattice", l1=3, l2=1, bc_x="open"); hz, hx = f(1., 2.), f()
    for base, change in ((dict(family="tj_1d", l1=4, J=j), dict(family="tj_2d", l1=2, l2=2)), (dict(family="bilayer_tj", l1=2, l2=1, J=j), dict(family="tj_2d")), (dict(family="spin1_haldane_chain", n_sites=3), dict(family="heisenberg_xyz_chain")),
                         ({**chain, "hz": hz}, dict(h111=hx)), ({**chain, "h111": hz}, dict(hz=hx)), ({**chain, "hz": hz}, dict(B_cryst=(0., hx, 0.))), ({**hole, "metadata": {"n_holes": 2}}, dict(n_holes=None)), ({**hole, "metadata": {"n_holes": 2}}, dict(n_holes=1))):
        new = {**base, **change}; new = {**new, "metadata": {}} if "n_holes" in change else new; want = solve({k: x for k, x in new.items() if x is not None})[0]; spec = _spec(**base)
        ways = {"replace": lambda: dataclasses.replace(spec, **change), "an edited file": lambda: _from({**spec.to_dict(), **change})}
        if len(change) == 1 and isinstance(next(iter(change.values())), float): ways["with_param"] = lambda: spec.with_param(*next(iter(change.items())))
        for way, copy in ways.items():
            n += 1
            try: e = run_experiment(copy(), solver="ed", compute_gap=False)["observables"]["energy"]
            except ValueError: e = np.nan
            if not abs(e-want) < 1e-9: bad.append(f"{base} with {change}, {way}: energy {e:.6f}, the constructor gives {want:.6f}")
    for given in (dict(family="tj_1d", l1=4, n_holes=1.5), dict(family="hubbard_1d", n_sites=4, n_up=1.5, n_down=1), dict(family="spin1_haldane_chain", n_sites=3, sz_target=.5)):   # half an electron
        e = solve(given)[0]; n += 1
        if e is not None: bad.append(f"{given} is accepted (energy {e:.6f})")
    return _report(bad, n)

@check("V42-10", "own operators of the t-J model (electrons without double occupancy): D.(S_i x S_j) acts on the nearest neighbours in the planes and between the layers, whatever J, J_prime and J_perp are; on given bonds on those with an exchange")
def v42_10():
    from equipoise import run_experiment
    rng = _rng(10); bad = []; n = 0; f = lambda a=.3, b=.9: float(rng.uniform(a, b)); D = tuple(float(x) for x in rng.uniform(.2, .8, 3))
    def exact(size, hops, exchange, dm, ne):
        E = Electrons(size); site = [E.N[2*i]+E.N[2*i+1] for i in range(size)]; one = np.eye(4**size); keep = np.ones(4**size, bool)
        H = sum(E.hop(i, j, -t) for i, j, t in hops)+sum(c*(E.dot(i, j)-site[i]@site[j]/4) for i, j, c in exchange)
        for i, j in dm: H = H+sum(D[a]*(E.S[i][b]@E.S[j][c]-E.S[i][c]@E.S[j][b]) for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
        for i in range(size): keep &= np.abs(np.diag((one-E.N[2*i])@(one-E.N[2*i+1])-(one-site[i])).real) < .5   # no site with two electrons
        keep &= np.abs(np.diag(sum(site)).real-ne) < .5; return float(np.linalg.eigvalsh(H[np.ix_(keep, keep)])[0])
    t, tz = f(), f(); chain = lambda m: [(i, i+1) for i in range(m-1)]
    for J, Jp in ((0., 0.), (f(), 0.), (f(), f()), (0., f())):   # chain with second neighbours
        want = exact(4, [(*b, t) for b in chain(4)], [(*b, J) for b in chain(4)]+[(0, 2, Jp), (1, 3, Jp)], chain(4), 3)
        cases = [(f"4 sites, J = {J:.2f}, J_prime = {Jp:.2f}", dict(l1=4, l2=1, n_elec=3, t=t, J=J, J_prime=Jp), want)]
        plane, rungs = [(0, 2), (1, 3)], [(0, 1), (2, 3)]; Jz = Jp   # two sites in each of two layers
        want = exact(4, [(*b, t) for b in plane]+[(*b, tz) for b in rungs], [(*b, J) for b in plane]+[(*b, Jz) for b in rungs], plane+rungs, 3)
        cases.append((f"two layers, J = {J:.2f}, J_perp = {Jz:.2f}", dict(l1=2, l2=1, n_layers=2, n_elec=3, t=t, t_perp=tz, J=J, J_perp=Jz), want))
        want = exact(3, [(1, 2, t)], [(1, 2, J), (0, 1, Jp)], [(1, 2)], 2)   # sites 0, 2, 3 of a chain
        cases.append((f"4 sites without site 1, J = {J:.2f}, J_prime = {Jp:.2f}", dict(l1=4, l2=1, vacancy_sites=(1,), n_elec=2, t=t, J=J, J_prime=Jp), want))
        want = exact(3, [(0, 1, t), (1, 2, t)], [(0, 1, J)], [(0, 1)], 2)
        cases.append((f"given bonds, one with J = {J:.2f}", dict(n_sites=3, custom_hoppings=[(0, 1, t), (1, 2, t)], custom_bonds=[(0, 1, J)], n_elec=2), want))
        ring = [(0, 1), (1, 2), (2, 0)]; want = exact(3, [(*b, t) for b in ring], [(*b, J) for b in ring]+[(0, 1, Jp)], ring+[(0, 1)], 3)   # every entry counts
        cases.append((f"triangle, bond 0-1 given twice, J = {J:.2f} and {Jp:.2f}", dict(n_sites=3, custom_hoppings=[(*b, t) for b in ring], custom_bonds=[(*b, J) for b in ring]+[(0, 1, Jp)], n_elec=3), want))
        U = f(6, 9); want = exact(3, [(*b, t) for b in ring], [(*b, 4*t*t/U) for b in ring], ring, 3)   # a removed site 0 beside the triangle
        cases.append((f"triangle beside a removed site, J = 4 t^2/{U:.2f}", dict(n_sites=4, custom_hoppings=[(0, 1, t)]+[(a+1, b+1, t) for a, b in ring], U_parent=U, vacancy_sites=(0,), n_elec=3), want))
        for what, kw, want in cases:
            n += 1
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always"); e = run_experiment(_spec(family="tj_lattice", bc_x="open", bc_y="open", Dm=D, **kw), solver="ed", compute_gap=False)["observables"]["energy"]
            if abs(e-want) > 1e-8: bad.append(f"{what}: energy with Dm {e:.6f}, exact {want:.6f}")
            elif any("Dm=" in str(w.message) and "not used" in str(w.message) for w in seen): bad.append(f"{what}: Dm acts, but is named as unused")
    return _report(bad, n)

def _split(z): return [np.real(z), np.imag(z)]
KB, EMU = .08617333262, 6.02214076e23*9.2740100783e-21**2/1.602176634e-15   # meV/K, and emu/mol for a susceptibility of 1 mu_B^2/meV
def _gibbs(H, ops, beta):
    """thermal energy, mean values of ops, and their static susceptibilities d<A>/dh for H - h B"""
    e, u = np.linalg.eigh(H); w = np.exp(-beta*(e-e[0])); w = w/w.sum(); A = [u.conj().T@a@u for a in ops]; m = [float((w*np.diag(a).real).sum()) for a in A]
    d = e[:, None]-e[None]; near = np.abs(d)*beta < 1e-9; K = np.where(near, beta*(w[:, None]+w[None])/2, (w[None]-w[:, None])/np.where(near, 1., d))
    return float((w*e).sum()), m, np.array([[float((K*a*b.T).sum().real)-beta*x*y for b, y in zip(A, m)] for a, x in zip(A, m)])

@check("V42-11", "own operators: thermal energy, density and susceptibility without a removed site, magnetization along the field, g = 1 when it is given, energy in fields of single sites, the ground state in a field scan, copies, couplings in K, a g tensor for each site, a g tensor that turns the spins away from the field, spins in a field along y; definition: a value per site counts the sites that are left")
def v42_11():
    from equipoise import SymmetryReducedSolver, run_experiment
    from equipoise.ftlm import run_ftlm_thermodynamics
    from equipoise.cross_check import compare_finite_t_solvers
    from equipoise.plateaus import scan_field_magnetization, simulate_plateau_nmr_spectrum, solve_magnetization_plateaus
    from equipoise.purification import run_purification_thermodynamics
    from equipoise.sectors import SectorDecomposition, SectorResolvedThermalSolver
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics
    from equipoise.tj_model import run_tj_thermodynamics
    from equipoise.tpq import run_fermion_ftlm_thermodynamics, run_fermion_tpq_thermodynamics
    rng = _rng(11); bad = []; n = 0; f = lambda a=.3, b=.9: float(rng.uniform(a, b)); T = f(12., 25.); beta = 1/(KB*T)
    def compare(what, got, want, tol):
        nonlocal n; n += 1; got, want = np.asarray(got, float), np.asarray(want, float)
        if got.shape != want.shape or not np.abs(got-want).max() < tol: bad.append(f"{what}: {np.round(got, 6).tolist()}, exact {np.round(want, 6).tolist()}")
    # Hubbard chain of 4 sites without site r
    r = int(rng.integers(4)); left = [i for i in range(4) if i != r]; t, t2, u, v, hz, level, gc = f(), f(), f(2, 5), f(), f(.1, .4), f(-.9, -.3), f(1.5, 3); dot = left[int(rng.integers(3))]; E = Electrons(3)
    site = [E.N[2*i]+E.N[2*i+1] for i in range(3)]; near = {(a, b): left[b]-left[a] for a in range(3) for b in range(a+1, 3)}; Sz = E.total()[2]
    H = sum(E.hop(a, b, -(t if d == 1 else t2)) for (a, b), d in near.items() if d < 3)+u*sum(E.N[2*i]@E.N[2*i+1] for i in range(3))+v*sum(site[a]@site[b] for (a, b), d in near.items() if d == 1)+level*site[left.index(dot)]
    base = dict(family="hubbard_1d", n_sites=4, bc_x="open", t=t, t_prime=t2, U=u, V=v, vacancy_sites=(r,), impurity_site=dot, V_imp=level, n_up=2, n_down=1); spec = _spec(**base, hz=hz, g_ab=1.3, g_c=gc)
    def part(H, up=None):   # three electrons, and a given number of them with spin up
        N, M = np.diag(sum(site)).real, np.diag(Sz).real; k = (np.abs(N-3) < .1) & (True if up is None else np.abs(M-(up-1.5)) < .1); q = np.ix_(k, k); return H[q], [o[q] for o in (*site, Sz)]
    full = lambda m: np.insert(m[:3], r, 0.)
    h, ops = part(H-gc*hz*Sz); U, m, chi = _gibbs(h, ops, beta); o = run_fermion_ftlm_thermodynamics(spec, [T], ensemble="canonical_n")
    compare("Hubbard chain with a removed site, FTLM, energy per orbital", o.internal_energy_per_orbital_meV[0], U/3, 1e-8); compare("the same, density", o.orbital_density[0], full(m), 1e-8); compare("the same, susceptibility", o.chi_spin_zz_emu_per_mol_orb[0], EMU*gc**2*chi[3, 3]/3, 1e-7)
    h, ops = part(H-gc*hz*Sz, 2); U, m, _ = _gibbs(h, ops, beta); o = run_fermion_tpq_thermodynamics(spec, [T], method="exact_sector")
    compare("Hubbard chain with a removed site, TPQ, energy per orbital", o.internal_energy_per_orbital_meV[0], U/3, 1e-8); compare("the same, density", o.orbital_density[0], full(m), 1e-8)
    e0 = np.linalg.eigvalsh(part(H, 2)[0])[0]; o = run_experiment(_spec(**base), solver="ed", compute_gap=False)["observables"]; compare("the same, ground state per site and hole doping", [o["energy_per_site"], o["hole_doping"]], [e0/3, 0.], 1e-8)
    fields = [0., f(.2, .5), f(8., 10.)]; o = scan_field_magnetization(_spec(**base, g_c=gc), fields); exact = []   # the electrons may turn their spins
    for b in fields:
        h, ops = part(H-gc*b*Sz); e, w = np.linalg.eigh(h); w = w[:, e < e[0]+1e-9]; exact.append([e[0], np.trace(w.conj().T@ops[3]@w).real/w.shape[1]/1.5])
    compare("the same, field scan, energy and magnetization", np.transpose([o["energies"], o["magnetization_m_over_msat"]]), exact, 1e-8)
    H = sum(E.hop(a, b, -t) for (a, b), d in near.items() if d in (1, 3))+u*sum(E.N[2*i]@E.N[2*i+1] for i in range(3))   # ring
    levels = np.sort(SymmetryReducedSolver(_spec(family="hubbard_1d", n_sites=4, bc_x="periodic", t=t, U=u, vacancy_sites=(r,), n_up=2, n_down=1)).full_spectrum_meV()); compare("Hubbard ring with a removed site, all levels", levels, np.linalg.eigvalsh(H), 1e-9)
    # g = 1 that is given stays 1; without a g factor it is 2
    one = lambda i, k: np.kron(np.kron(np.eye(2**i), S2[k]), np.eye(2**(2-i))); H = f()*sum(one(i, k)@one(i+1, k) for i in range(2) for k in range(3)); J = float(np.linalg.eigvalsh(H)[-1])*2
    chi = _gibbs(H, [sum(one(i, 2) for i in range(3))], beta)[2][0, 0]/3*EMU
    for given, g in ((dict(g_ab=1., g_c=1.), 1.), (dict(g_c=1.), 1.), ({}, 2.)):
        spec = _spec(family="heisenberg_xyz_chain", n_sites=3, bc_x="open", J=J, **given)
        for name, s in ((f"spin chain with {given or 'no g'}", spec), (f"spin chain with {given or 'no g'}, copy with other metadata", dataclasses.replace(spec, metadata={"note": "copy"}))):
            compare(f"{name}, FTLM, susceptibility", np.diag(run_ftlm_thermodynamics(s, [T], method="exact_full").chi_kubo_tensor_emu_per_mol[0]), [g**2*chi]*3, 1e-8)
            compare(f"{name}, S^z sectors, susceptibility", np.diag(SectorResolvedThermalSolver(SectorDecomposition.from_spec(s)).solve([T]).chi_kubo_tensor_emu_per_mol[0]), [g**2*chi]*3, 1e-8)
    # two layers with one site each: t-J model with a field in any direction
    E = Electrons(2); site = [E.N[2*i]+E.N[2*i+1] for i in range(2)]; keep = np.abs(np.diag(sum(E.N[2*i]@E.N[2*i+1] for i in range(2))).real) < .5; S = E.total()
    for g in ({}, dict(g_ab=f(1.2, 1.8), g_c=f(2.2, 3.))):
        t, j, mu = f(), f(), f(); B = [f(-.6, .6), f(.3, .6), f(-.3, .3)]; layers = [f(.1, .3), f(-.3, -.1)]; gH, gM = [np.array([g.get("g_ab", x)]*2+[g.get("g_c", x)]) for x in (1., 2.)]
        H = E.hop(0, 1, -t)+j*(E.dot(0, 1)-site[0]@site[1]/4)-mu*sum(site)-sum(layers[i]*E.S[i][2] for i in range(2))-sum(B[k]*gH[k]*S[k] for k in range(3)); q = np.ix_(keep, keep); m = _gibbs(H[q], [s[q] for s in S], beta)[1]
        o = run_purification_thermodynamics(_spec(family="tj_lattice", l1=1, l2=1, n_layers=2, t_perp=t, J_perp=j, mu=mu, B_cubic=B, metadata={"layer_fields": layers}, **g), [T], chi_max=9)
        compare(f"t-J model with {g or 'no g'}, magnetization per site", o.magnetization_per_site_muB[0], gM*m/2, 1e-4)
        o = run_finite_t_spin_dynamics(_spec(family="tj_lattice", l1=1, l2=1, n_layers=2, t_perp=t, J_perp=j, mu=mu, B_cubic=B, metadata={"layer_fields": layers}, **g), [T], q_vectors=[[0., 0., 0.]], observable="spin", t_max_meV_inv=.16, chi_cool=9)
        e, w = np.linalg.eigh(H[q]); w = w*np.exp(-beta*(e-e[0])/2)/np.sqrt(np.exp(-beta*(e-e[0])).sum()); pairs = np.array([[np.trace(w.conj().T@a[q]@b[q]@w) for b in S] for a in S])   # <S_a S_b>
        compare(f"t-J model with {g or 'no g'}, correlations of the spins at one time", _split(o.wightman_tensor_qt[0, :, :, 0, 0]), _split((pairs-np.outer(m, m))/2), 1e-4)
    spec = _spec(family="tj_lattice", l1=2, l2=1, n_layers=2, t_perp=t, J_perp=j, n_elec=3, metadata={"layer_fields": layers}); solve = lambda s: run_experiment(s, solver="ed", compute_gap=False)["observables"]["energy"]
    compare("energy of a t-J model with layer fields after to_tj_model().to_spec()", solve(spec.to_tj_model().to_spec()), solve(spec), 1e-9)
    # two sites in two layers, J = 4 t^2/U, three electrons with S^z = 1/2: only the metadata of the copy differ
    E = Electrons(4); N = [E.N[2*i]+E.N[2*i+1] for i in range(4)]; two = np.diag(sum(E.N[2*i]@E.N[2*i+1] for i in range(4))).real
    H = sum(E.hop(a, b, -x)+y*(E.dot(a, b)-N[a]@N[b]/4) for a, b, x, y in ((0, 1, 1., 4/u), (2, 3, 1., 4/u), (0, 2, t, j), (1, 3, t, j)))-sum(layers[i//2]*E.S[i][2] for i in range(4))
    q = (two < .5) & (np.abs(np.diag(sum(N)).real-3) < .1) & (np.abs(np.diag(E.total()[2]).real-.5) < .1); spec = _spec(family="tj_lattice", l1=2, l2=1, n_layers=2, U=u, t_perp=t, J_perp=j, n_elec=3)
    try: e0 = solve(dataclasses.replace(spec, metadata={"layer_fields": layers}))
    except ValueError: e0 = np.nan   # the copy had two_sz=0 as if it were given
    compare("t-J model with U and three electrons, copy with the fields of the layers", e0, np.linalg.eigvalsh(H[np.ix_(q, q)])[0], 1e-8); n += 1
    # Dm in the plane turns the spins out of the sectors of S^z; the magnetization is the component along the axis of the field
    E = Electrons(3); N = [E.N[2*i]+E.N[2*i+1] for i in range(3)]; two = np.diag(sum(E.N[2*i]@E.N[2*i+1] for i in range(3))).real; S = E.total(); D = [f(), f(), f(-.6, .6)]; q = np.ix_(*[(two < .5) & (np.abs(np.diag(sum(N)).real-2) < .1)]*2)
    H = sum(E.hop(a, a+1, -t)+j*(E.dot(a, a+1)-N[a]@N[a+1]/4)+sum(D[x]*(E.S[a][y]@E.S[a+1][z]-E.S[a][z]@E.S[a+1][y]) for x, y, z in ((0, 1, 2), (1, 2, 0), (2, 0, 1))) for a in range(2))
    for sign in (1., -1.):
        fields = [f(.2, .5), f(2., 3.)]; o = scan_field_magnetization(_spec(family="tj_1d", l1=3, bc_x="open", t=t, J=j, Dm=D, n_elec=2, g_c=gc), fields, field_axis=(0., 0., sign)); exact = []
        for b in fields: e, w = np.linalg.eigh((H-gc*b*sign*S[2])[q]); exact.append([e[0], sign*(w[:, 0].conj()@S[2][q]@w[:, 0]).real])
        compare(f"t-J chain with Dm in the plane, field scan along {'+' if sign > 0 else '-'}z, energy and magnetization", np.transpose([o["energies"], o["magnetization_m_over_msat"]]), exact, 1e-7)
    # couplings in K, which the metadata say: the same model as with the values in meV
    e = np.linalg.eigvalsh((H-sum(D[x]*(E.S[a][y]@E.S[a+1][z]-E.S[a][z]@E.S[a+1][y]) for a in range(2) for x, y, z in ((0, 1, 2), (1, 2, 0), (2, 0, 1))))[q]); w = np.exp(-beta*(e-e[0])); spec = _spec(family="tj_1d", l1=3, bc_x="open", t=t/KB, J=j/KB, n_elec=2, metadata={"energy_unit": "K"})
    for name, s in (("specification", spec), ("model object", spec.to_tj_model())): compare(f"t-J chain with couplings in K, {name}, energy per site", run_tj_thermodynamics(s, [T]).internal_energy_per_site_meV[0], (w*e).sum()/w.sum()/3, 1e-7)
    E = Electrons(3); N = np.diag(sum(E.N)).real; e = np.linalg.eigvalsh((sum(E.hop(a, a+1, -t) for a in range(2))+u*sum(E.N[2*i]@E.N[2*i+1] for i in range(3)))[np.ix_(np.abs(N-3) < .1, np.abs(N-3) < .1)]); w = np.exp(-beta*(e-e[0]))
    compare("Hubbard chain with couplings in K, FTLM, energy per orbital", run_fermion_ftlm_thermodynamics(_spec(family="hubbard_1d", n_sites=3, bc_x="open", t=t/KB, U=u/KB, n_elec=3, metadata={"energy_unit": "K"}), [T]).internal_energy_per_orbital_meV[0], (w*e).sum()/w.sum()/3, 1e-7)
    # a g tensor for each site of a chain that is not numbered along it
    each = 2*np.eye(3)+.4*rng.normal(size=(3, 3, 3)); B = rng.normal(size=3); C = [f(), f()]; H = C[0]*sum(one(2, k)@one(0, k) for k in range(3))+C[1]*sum(one(0, k)@one(1, k) for k in range(3))-sum(B[k]*one(i, k) for i in range(3) for k in range(3))
    M = [sum(each[i, k, x]*one(i, x) for i in range(3) for x in range(3)) for k in range(3)]; chi = _gibbs(H, M, beta)[2]/3*EMU
    for order in (False, True):
        spec = _spec(family="custom_spin_lattice", n_sites=3, custom_bonds=[(2, 0, C[0]), (0, 1, C[1])], B_cubic=tuple(B), optimize_1d_ordering=order, metadata={"operator_dictionary": {"site_g_tensors": each.tolist()}})
        for name, s in (("specification", spec), ("graph", spec.to_spin_graph())):
            compare(f"a g tensor for each site, {name}{' with another order of the sites' if order else ''}, susceptibility", run_ftlm_thermodynamics(s, [T], method="exact_full").chi_kubo_tensor_emu_per_mol[0], chi, 1e-8)
    # a field along z acts on the spins along the z row of the g tensor, which has in-plane entries here
    g = 2*np.eye(3)+.5*rng.normal(size=(3, 3)); row = g[2]; A = rng.normal(size=(3, 3)); C = [f(.8, 1.1), f(.5, .7), f(.2, .4)]; pairs = [(0, 1), (1, 2), (0, 2)]; noted = {"metadata": {"moment_g_tensor": g.tolist()}}
    H = sum(c*one(i, k)@one(j, k) for c, (i, j) in zip(C, pairs) for k in range(3)); total = [sum(one(i, k) for i in range(3)) for k in range(3)]
    spec = _spec(family="custom_spin_lattice", n_sites=3, custom_bonds=[(i, j, c) for c, (i, j) in zip(C, pairs)], site_positions=[[0., 0.], [1., 0.], [.5, .8]], **noted)
    compare("three spins with a tilted g tensor, saturation field in T", solve_magnetization_plateaus(spec, j_coupling_unit="meV").saturation_field_tesla, (sum(C)/4-np.linalg.eigvalsh(H)[0])/np.linalg.norm(row)/.05788381806, 1e-6)
    w = np.linalg.eigh(H-1e-3*sum(row[k]*total[k] for k in range(3)))[1][:, 0]; m = np.array([[(w.conj()@one(i, k)@w).real for k in range(3)] for i in range(3)])
    lines = {x["sites"][0]: x["b_int_T"] for x in simulate_plateau_nmr_spectrum(spec, hyperfine_T_per_muB=A, field_grouping_tol_T=1e-9)["sublattice_internal_fields"]}
    compare("the same, fields at the three nuclei", [lines[i] for i in sorted(lines)], m@g.T@A.T, 1e-7)
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis); h = f(); e, w = np.linalg.eigh(H-h*sum((axis@g)[k]*total[k] for k in range(3))); o = scan_field_magnetization(_spec(family="custom_spin_lattice", n_sites=3, custom_bonds=[(i, j, c) for c, (i, j) in zip(C, pairs)], metadata={"g_tensor_override": g.tolist()}), [h], field_axis=axis)
    compare("the same, field scan along any axis, energy and moment along the field over the one of polarized spins", [o["energies"][0], o["magnetization_m_over_msat"][0]], [e[0], sum((axis@g)[k]*(w[:, 0].conj()@total[k]@w[:, 0]).real for k in range(3))/np.linalg.norm(axis@g)/1.5], 1e-6)
    E = Electrons(3); N = [E.N[2*i]+E.N[2*i+1] for i in range(3)]; H = sum(E.hop(a, a+1, -t)+j*(E.dot(a, a+1)-N[a]@N[a+1]/4) for a in range(2))-gc*hz*S[2]; chi = _gibbs(H[q], [sum(row[k]*S[k] for k in range(3))[q]], beta)[2][0, 0]/3*EMU
    runs = compare_finite_t_solvers(_spec(family="tj_1d", l1=3, bc_x="open", t=t, J=j, n_elec=2, hz=hz, g_c=gc, **noted), [T], solvers=("sector_exact", "purification"), chi_max=27).runs; found = {k: v["chi_zz_emu_per_mol"] for k, v in runs.items() if v["eligible"]}
    compare("t-J chain with a tilted g tensor, susceptibility of every method that gives one", [v[0] for v in found.values() if v is not None], [chi]*sum(v is not None for v in found.values()), 1e-4*abs(chi)); n += 1
    if found.get("purification") is None: bad.append(f"no method gives the susceptibility of a t-J chain with a tilted g tensor: {found}")
    # honeycomb model of ions with a tetragonal distortion: the moment is the derivative of the energy with respect to the field
    from equipoise.downfolding import run_downfolding_pipeline
    B = np.array([f(4., 9.), f(1., 4.), f(4., 9.)]); axis = rng.normal(size=3); axis /= np.linalg.norm(axis); ion = {"stage": "single_ion", "shell": "t2g5", "crystal_field": {"trigonal": -20., "tetragonal": 60*f()}, "soc": 400.}
    bond = {"stage": "exchange", "U": 2500., "hund": 300., "bonds": {"z": {"angle": 90, "t2": 140., "t1": 25., "t3": -35.}}}; place = {"stage": "lattice", "family": "jkgamma_j3", "l1": 2, "l2": 2, "boundary": "torus", "solver": "ed", "compute_gap": False}
    solve = lambda B: run_downfolding_pipeline({"pipeline": [ion, {"stage": "project", "keep": "lowest_kramers_doublet"}, bond, {**place, "B_cubic_T": tuple(B)}]}).experimental_observables
    compare("honeycomb model of distorted ions, moment along any axis", np.dot(solve(B)["magnetic_moment_spin_muB"], axis), -(solve(B+.02*axis)["energy_per_site_meV"]-solve(B-.02*axis)["energy_per_site_meV"])/.04/.05788381806, 1e-4)
    # chain of 4 spins, as a triangular lattice with one row, in fields of single sites: a model object keeps them
    four = lambda i, k: np.kron(np.kron(np.eye(2**i), S2[k]), np.eye(2**(3-i))); local = [[0., 0., f(-.6, .6)] for _ in range(4)]
    H = J*sum(four(i, k)@four(i+1, k) for i in range(3) for k in range(3))-sum(local[i][2]*four(i, 2) for i in range(4)); U, m, _ = _gibbs(H, [four(i, 2) for i in range(4)], beta)
    spec = _spec(family="triangular_2d", l1=4, l2=1, bc_x="open", bc_y="open", J=J, metadata={"local_fields": local})
    for name, s in (("specification", spec), ("model object", spec.to_frustrated_2d_model())):
        try: got = run_ftlm_thermodynamics(s, [T], method="exact_full").internal_energy_per_site_meV[0]
        except TypeError: got = np.nan   # a model object was not accepted
        compare(f"4 spins with a field on each of them, {name}, energy per spin", got, U/4, 1e-8)
    # two sites have one bond, also with a periodic boundary: two spins 1, two bosons
    b = f(2., 4.); two = dict(n_sites=2, bc_x="periodic"); H = J*sum(np.kron(a, a) for a in S3); ground = lambda **k: run_experiment(_spec(**k), solver="ed", compute_gap=False)["observables"]["energy"]
    compare("two spins 1 with a periodic boundary", ground(family="spin1_haldane_chain", J=J, **two), np.linalg.eigvalsh(H)[0], 1e-9)
    compare("two bosons on two sites with a periodic boundary", ground(family="bose_hubbard_1d", U=b, t=1., n_bosons=2, n_max=2, **two), (b-np.hypot(b, 4.))/2, 1e-9)
    # impurity and one site of a bath, all electron numbers together, couplings in meV and in K
    from equipoise.dmft import solve_finite_t_anderson_impurity
    E = Electrons(2); lev, hyb, ub, hi, hz = f(-2., -1.), f(), f(), f(-.3, .3), f(.2, .5); up_dn = [E.N[2*i]@E.N[2*i+1] for i in range(2)]; bath = ub*up_dn[1]
    for unit, given in ((1., dict(g_ab=1.3, g_c=gc)), (1., dict(g_ab=1., g_c=1.)), (KB, {})):
        H = lev*(E.N[0]+E.N[1])+b*up_dn[0]+bath+E.hop(0, 1, -hyb)-hi*E.S[0][2]; field = given.get("g_c", 1.)*hz; S_z = E.total()[2]; g2 = given.get("g_c", 2.)**2*EMU
        _, m, chi = _gibbs(H-field*S_z, [E.N[0]+E.N[1], up_dn[0], E.S[0][2], S_z], beta); free = _gibbs(bath-field*E.S[1][2], [E.S[1][2]], beta)[2][0, 0]
        spec = _spec(family="anderson_impurity_1d", n_sites=2, bc_x="open", U=b/unit, U_bath=ub/unit, eps_f=lev/unit, V_hyb=hyb/unit, hz_imp=hi/unit, hz=hz/unit, metadata={"energy_unit": "K" if unit < 1 else "meV"}, **given); o = solve_finite_t_anderson_impurity([T], spec=spec, method="exact_sector_lehmann", n_matsubara=8)
        compare(f"impurity in a field, {given or 'no g'}, couplings in {'K' if unit < 1 else 'meV'}, occupations", [o.impurity_occupancy[0], o.impurity_double_occupancy[0]], m[:2], 1e-8)
        compare("the same, susceptibility of the impurity site and change of the total one", [o.chi_f_local_kubo_emu_per_mol[0], o.chi_imp_incremental_emu_per_mol[0]], [g2*chi[2, 2], g2*(chi[3, 3]-free)], 1e-8)
    for given, want in ((dict(family="custom_spin_lattice", custom_bonds=[(0, 1, 1.), (1, 2, 1.)]), [3]), (dict(family="heisenberg_xyz_chain", n_sites=4), [4]), (dict(family="tj_lattice", l1=2, l2=1, n_layers=2), [2, 1, 2])):
        got = run_experiment(_spec(**given), solver="ed", compute_gap=False)["certificate"]["finite_size_constraints"]["dimensions"]; n += 1
        if got != want: bad.append(f"certificate of {given['family']}: lengths {got}, not {want}")
    with warnings.catch_warnings(record=True) as seen: warnings.simplefilter("always"); scan_field_magnetization(_spec(family="heisenberg_xyz_chain", n_sites=4, J=1., hz=hz), [0., 1.])
    if not any("not used" in str(w.message) for w in seen): bad.append("scan_field_magnetization replaces the field of the specification and does not say so")
    return _report(bad, n)

@check("V42-12", "definition: a function for one kind of model refuses the specification of another kind; it must not calculate with the default values of the couplings that the other kind does not have")
def v42_12():
    from equipoise.tj_model import run_tj_thermodynamics
    bad = []; n = 0
    models = {"kitaev_honeycomb": {}, "kitaev_heisenberg": {}, "jkgamma_j3": {}, "hyperhoneycomb_3d": {}, "toric_code_2d": {}, "heisenberg_xyz_chain": {}, "triangular_2d": {}, "kagome_2d": {}, "custom_spin_lattice": dict(num_spins=2, custom_bonds=[(0, 1, 1.)]), "spin1_haldane_chain": {},
              "bose_hubbard_1d": {}, "tv_chain_1d": {}, "hubbard_1d": {}, "hubbard_2d": {}, "multilayer_hubbard_2d": {}, "tj_lattice": {}, "kondo_lattice_1d": {}, "periodic_anderson_1d": {}, "anderson_impurity_1d": {}, "custom_fermion_lattice": dict(n_sites=2, custom_hoppings=[(0, 1, 1.)])}
    own = {"to_spin_graph": "custom_spin_lattice", "to_fermion_graph": "custom_fermion_lattice", "to_multilayer_hubbard_model": "multilayer_hubbard_2d", "to_tj_model": "tj_lattice", "to_kondo_lattice_model": "kondo_lattice_1d",
           "to_periodic_anderson_model": "periodic_anderson_1d", "to_impurity_model": "anderson_impurity_1d", "to_boson_model": "bose_hubbard_1d", "to_spin1_model": "spin1_haldane_chain"}
    for fam, kw in models.items():
        spec = _spec(family=fam, **{"l1": 2, "l2": 2, "n_layers": 2, **kw} if fam in ("tj_lattice", "multilayer_hubbard_2d") else kw)
        for name, right in own.items():
            n += 1
            try: getattr(spec, name)(); refused = False
            except (ValueError, TypeError): refused = True
            if refused == (fam == right): bad.append(f"{fam}: {name}() {'refuses its own family' if refused else 'gives a model with default couplings'}")
    for fam in ("kondo_lattice_1d", "hubbard_1d"):
        n += 1
        try: run_tj_thermodynamics(_spec(family=fam, n_sites=2, l1=2, l2=1), [20.]); bad.append(f"{fam}: run_tj_thermodynamics calculates a t-J model")
        except (ValueError, TypeError): pass
    return _report(bad, n)

@check("V42-13", "own operators of spin-1, Hubbard and XXZ chains with removed sites: mean correlations over the pairs of sites that are left (a ring without a site is an open chain); definition: sizes count the sites that are left; a lattice without its last sites is the smaller lattice")
def v42_13():
    from equipoise import run_experiment, analyze_model
    from equipoise.impurity import SpinHalfXXZChain
    rng = _rng(13); bad = []; n = 0; f = lambda a=.3, b=.9: float(rng.uniform(a, b)); run = lambda m: run_experiment(_spec(**m), solver="ed", compute_gap=False)
    def compare(what, got, want, tol=1e-6):
        nonlocal n; n += 1; got, want = np.asarray(got, float), np.asarray(want, float)
        if got.shape != want.shape or not np.abs(got-want).max(initial=0) < tol: bad.append(f"{what}: {np.round(got, 5).tolist()}, right {np.round(want, 5).tolist()}")
    def removed(L, k): return tuple(sorted(int(i) for i in rng.choice(L, size=k, replace=False)))
    def means(pairs, value):   # {distance: pairs of sites that are left}
        return [float(np.mean([value(i, j) for i, j in p])) for p in pairs.values()]
    flip = np.diag([-1., 1., -1.]).astype(complex); many = lambda ops, N: __import__("functools").reduce(np.kron, [ops.get(i, np.eye(3)) for i in range(N)])
    for periodic, k in ((True, 1), (True, 1), (True, 2), (False, 1), (False, 2)):   # spin 1, five sites, fields that leave one ground state
        gone = removed(5, k); line = [(gone[0]+1+i) % 5 for i in range(5)] if periodic else list(range(5))
        while line[0] in gone: line.pop(0)
        while line[-1] in gone: line.pop()
        place = [i for i, site in enumerate(line) if site not in gone]; N = len(place); at = {p: i for i, p in enumerate(place)}; J, D, h = f(), f(-.3, .3), [f(), 0., f()]
        H = sum((J*sum(many({at[p]: a, at[p+1]: a}, N) for a in S3) for p in place if p+1 in at), sum(many({i: D*S3[2]@S3[2]-sum(h[a]*S3[a] for a in range(3))}, N) for i in range(N))); e, w = np.linalg.eigh(H); w = w[:, 0]
        if e[1]-e[0] < .02*J: continue
        mean = lambda ops: (w.conj()@many(ops, N)@w).real; pairs = {r: p for r in range(1, len(line)) if (p := [(a, a+r) for a in place if a+r in at])}
        o = run(dict(family="spin1_haldane_chain", n_sites=5, bc_x="periodic" if periodic else "open", J=J, D_aniso=D, hx=h[0], hz=h[2], vacancy_sites=gone))["observables"]; what = f"spin-1 {'ring' if periodic else 'chain'} of 5 without {gone}"
        compare(f"{what}, energy per spin", o["energy_per_spin"], e[0]/N, 1e-8); compare(f"{what}, distances", o["distances"], list(pairs))
        compare(f"{what}, mean S.S", o["spin_dot_corr"], means(pairs, lambda a, b: sum(mean({at[a]: x, at[b]: x}) for x in S3)), 1e-5)
        compare(f"{what}, mean string order", o["string_order_corr"], means(pairs, lambda a, b: -mean({at[a]: S3[2], at[b]: S3[2], **{at[p]: flip for p in place if a < p < b}})), 1e-5)
    for periodic, k in ((True, 1), (False, 1), (False, 2)):   # Hubbard chain of five sites with three electrons
        gone = removed(5, k); left = [i for i in range(5) if i not in gone]; at = {p: i for i, p in enumerate(left)}; E = Electrons(len(left)); t, u, v, hz = f(), f(2., 6.), f(.1, .5), f(); site = [E.N[2*i]+E.N[2*i+1] for i in range(E.n)]
        bonds = [(at[i], at[(i+1) % 5]) for i in range(5 if periodic else 4) if i in at and (i+1) % 5 in at]; H = sum(E.hop(a, b, -t)+v*site[a]@site[b] for a, b in bonds)+u*sum(E.N[2*i]@E.N[2*i+1] for i in range(E.n))
        q = (np.abs(np.diag(sum(site)).real-3) < .1) & (np.abs(np.diag(E.total()[2]).real-.5) < .1); e, w = np.linalg.eigh(H[np.ix_(q, q)]); what = f"Hubbard {'ring' if periodic else 'chain'} of 5 without {gone}"
        if e[1]-e[0] < .01*t: continue
        full = np.zeros(len(q), complex); full[q] = w[:, 0]; mean = lambda op: (full.conj()@op@full).real; far = (lambda i, j: min((i-j) % 5, (j-i) % 5)) if periodic else (lambda i, j: abs(i-j))
        pairs = {r: p for r in range(5) if (p := [(at[i], at[j]) for i in left for j in left if i <= j and far(i, j) == r])}; pair = lambda i: E.c[2*i+1]@E.c[2*i]
        model = dict(family="hubbard_1d", n_sites=5, bc_x="periodic" if periodic else "open", t=t, U=u, V=v, hz=hz, n_up=2, n_down=1, vacancy_sites=gone); o = run(model)["observables"]
        compare(f"{what}, energy per site", o["energy_per_site"], (e[0]-hz/2)/E.n, 1e-8); compare(f"{what}, distances", o["density_distances"], list(pairs))
        compare(f"{what}, mean density correlation", o["density_corr_conn"], means(pairs, lambda a, b: mean(site[a]@site[b])-mean(site[a])*mean(site[b])), 1e-5); compare(f"{what}, mean S.S", o["spin_dot_corr"], means(pairs, lambda a, b: mean(E.dot(a, b))), 1e-5)
        swave = means(pairs, lambda a, b: mean(pair(a).conj().T@pair(b))-mean(E.d[2*a]@E.c[2*b])*mean(E.d[2*a+1]@E.c[2*b+1])); compare(f"{what}, mean on-site pair correlation", o["pair_swave_conn"], swave, 1e-5); compare(f"{what}, its sum over different sites", o["pair_swave_conn_nonlocal_sum"], sum(swave[1:]), 1e-5)
        s = analyze_model(_spec(**model))["hamiltonian_summary"]; compare(f"{what}, modes and states", [s["num_spins"], s["canonical_sector_dim"]], [2*E.n, q.sum()])
    gone = removed(6, 1); J, delta = f(), f(.2, 1.5); up = lambda i, a: np.kron(np.kron(np.eye(2**i), S2[a]), np.eye(2**(4-i))); H = sum(J*(up(i, 0)@up(i+1, 0)+up(i, 1)@up(i+1, 1)+delta*up(i, 2)@up(i+1, 2)) for i in range(4))
    half = np.abs(np.diag(sum(up(i, 2) for i in range(5))).real-.5) < .1; compare(f"XXZ ring of 6 without {gone}, energy per spin", SpinHalfXXZChain(n_sites=6, bc="periodic", J=J, delta=delta, sz_twice_target=1, vacancy_sites=gone).exact_sector_ed()["energy_per_spin"], np.linalg.eigvalsh(H[np.ix_(half, half)])[0]/5, 1e-8)
    hz = f(); two = dict(bc_x="open", bc_y="open", J=J, hz=hz)
    for family, long, short, gone in (("triangular_2d", (3, 3), (2, 3), (6, 7, 8)), ("triangular_2d", (4, 2), (3, 2), (6, 7))):
        a, b = (run(dict(family=family, l1=m[0], l2=m[1], vacancy_sites=g, **two)) for m, g in ((long, gone), (short, ())))
        for key in ("szz_ordering_peak", "szz_secondary_peak"):
            if b["observables"].get(key) is not None: compare(f"{family} {long} without the last sites, {key}", a["observables"].get(key), b["observables"][key])
        compare(f"{family} {long} without the last sites, number of spins", a["certificate"]["finite_size_constraints"]["num_spins"], short[0]*short[1])
    a, b = (analyze_model(_spec(family="hubbard_1d", n_sites=k, U=-5., n_up=1, n_down=1, vacancy_sites=g))["hamiltonian_summary"]["num_pauli_terms"] for k, g in ((5, (4,)), (4, ()))); compare("Hubbard chain without its last site, terms of the Hamiltonian", a, b)
    gone = removed(6, 1); r = run(dict(family="spin1_haldane_chain", n_sites=6, bc_x="periodic", J=1., beta_bq=1/3, vacancy_sites=gone)); compare("AKLT ring of 6 without one site, stated difference to the exact energy", r["certificate"]["cross_checks"]["abs_diff_vs_aklt_exact_per_spin"], 0., 1e-7)
    try: states = run(dict(family="spin1_haldane_chain", n_sites=20, J=1., vacancy_sites=tuple(range(15))))["observables"]["sector_dimension"]
    except ValueError: states = np.nan   # refused as if all 20 spins were there
    compare("spin-1 chain of 20 without 15, exact solution with this number of states", states, 51)
    return _report(bad, n)

@check("V42-14", "lowest energy over all ways to distribute the particles among the separate pieces, from own matrices of the pieces")
def v42_14():
    from equipoise import run_experiment
    rng = _rng(14); bad = []; n = 0; f = lambda a, b: float(rng.uniform(a, b)); two = dict(bc_x="open", bc_y="open")
    def lowest(H, number, allowed=None):   # {particle numbers: lowest energy} of one piece
        q = np.ones(len(H), bool) if allowed is None else allowed; e, w = np.linalg.eigh(H[np.ix_(q, q)]+1e-9*sum(k*np.diag(x[q]) for k, x in zip((1, 2**.5), number))); out = {}
        for m, v in enumerate(w.T): key = tuple(int(round(np.sum(abs(v)**2*x[q]))) for x in number); out.setdefault(key, float(e[m]))
        return out
    def together(pieces, want):
        best = {tuple(0 for _ in want): 0.}
        for p in pieces:
            merged = {}
            for a, x in best.items():
                for b, y in p.items(): k = tuple(i+j for i, j in zip(a, b)); merged[k] = min(merged.get(k, np.inf), x+y)
            best = merged
        return best[tuple(want)]
    def chain(L, t=0., u=(), eps=(), J=0., double=True):   # open chain of electrons; J (S.S - n n / 4)
        E = Electrons(L); N = [E.N[2*i]+E.N[2*i+1] for i in range(L)]; u, eps = (list(x)+[0.]*(L-len(x)) for x in (u, eps)); both = [np.diag(E.N[2*i]@E.N[2*i+1]).real for i in range(L)]
        H = sum((E.hop(i, i+1, -t)+J*(E.dot(i, i+1)-N[i]@N[i+1]/4) for i in range(L-1)), np.zeros((4**L, 4**L), complex))+sum(u[i]*E.N[2*i]@E.N[2*i+1]+eps[i]*N[i] for i in range(L))
        return lowest(H, [np.diag(sum(E.N[k::2])).real for k in (0, 1)], None if double else sum(both) < .5)
    def judge(what, pieces, want, **k):
        nonlocal n; n += 1; exact = together(pieces, want); r = run_experiment(_spec(**k), solver="mps", compute_gap=False); e = r["observables"]["energy"]; label = r["certificate"]["eigenstate_quality"].split(" ")[0]
        if not abs(e-exact) <= 1e-6*max(1., abs(exact)): bad.append(f"{what}: energy {e:.5f}, called {label}, right {exact:.5f}")
        elif label != "high": bad.append(f"{what}: right energy {e:.5f}, called {label}")
    # Known cases in which the sweeps stopped in the lowest state of a wrong distribution; a random common factor of all energies
    s = f(.6, 1.8); judge("t-J chain in three pieces", [chain(1), chain(1), chain(3, s, J=1.579*s, double=False)], (4, 0), family="tj_lattice", l1=7, l2=1, t=s, J=1.579*s, n_up=4, n_down=0, vacancy_sites=(1, 3), **two)
    s = f(.6, 1.8); judge("t-J chain in two pieces", [chain(2, s, J=.193*s, double=False), chain(3, s, J=.193*s, double=False)], (2, 2), family="tj_lattice", l1=7, l2=1, t=s, J=.193*s, n_up=2, n_down=2, vacancy_sites=(2, 3), **two)
    s = f(.6, 1.8); eps = [x*s for x in (-.046, -.228, .228)]; judge("t-J model with three separate layers", [chain(2, s, eps=[x]*2, J=.626*s, double=False) for x in eps], (2, 0), family="tj_lattice", l1=2, l2=1, n_layers=3, t=s, t_perp=0., J=.626*s, J_perp=0., layer_potentials=eps, n_up=2, n_down=0, **two)
    s = f(.6, 1.8); judge("Anderson lattice without hopping between the cells", [chain(2, 1.63*s, [0., 5.157*s], [0., -.858*s])]*3, (1, 5), family="periodic_anderson_1d", n_sites=3, t=0., V_hyb=1.63*s, U=5.157*s, eps_f=-.858*s, n_up=1, n_down=5, bc_x="open")
    s = f(.6, 1.8); many = lambda ops, N: __import__("functools").reduce(np.kron, [ops.get(i, np.eye(3)) for i in range(N)])
    ring = lambda N: lowest(sum((-s*many({i: a, i+1: a}, N) for i in range(N-1) for a in S3), np.zeros((3**N, 3**N), complex))-.5*s*sum(many({i: S3[2]@S3[2]}, N) for i in range(N)), [np.diag(sum(many({i: S3[2]}, N) for i in range(N))).real])
    judge("spin-1 chain in two pieces", [ring(1), ring(4)], (3,), family="spin1_haldane_chain", n_sites=7, J=-s, D_aniso=-.5*s, sz_target=3, bc_x="open", vacancy_sites=(1, 2))
    for up, dn in ((1, 0), (2, 1)):   # a list of hoppings in one piece: with these electrons, not with the number that has the lowest energy of all
        t, u, eps = f(.5, 1.5), f(2., 6.), [f(-1., .5) for _ in range(4)]
        judge(f"list of hoppings with {up}+{dn} electrons", [chain(4, t, [u]*4, eps)], (up, dn), family="custom_fermion_lattice", n_sites=4, custom_hoppings=[(i, i+1, t) for i in range(3)], U=u, n_up=up, n_down=dn, metadata={"spinful": True, "onsite_potentials": eps})
    for _ in range(4):   # Hubbard layers without hopping between them, drawn at random
        t, u, eps = f(.5, 1.5), f(-4., 8.), [f(-.6, .6) for _ in range(2)]; up, dn = _pick(rng, (1, 3), (1, 2), (2, 1), (1, 0), (2, 3), (1, 1))
        judge(f"two separate Hubbard layers with {up}+{dn} electrons", [chain(2, t, [u, u], [x, x]) for x in eps], (up, dn), family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, t=t, t_perp=0., U=u, layer_potentials=eps, n_up=up, n_down=dn, **two)
    return _report(bad, n)

@check("V42-15", "S(q, w) and static susceptibilities from sums over the levels of own matrices, S(q, w) with the window and the broadening that the result states; rates that follow from scaling all energies")
def v42_15():
    from equipoise import run_finite_t_spin_dynamics
    from equipoise.symmetry import SymmetryReducedSolver
    rng = _rng(15); bad = []; n = 0; f = lambda a, b: float(rng.uniform(a, b)); KB = 8.617333262e-2
    def exact(J, L, spin, T, q, window, eta, w):   # 2 Re int_0^window exp(-(eta t)^2/2) exp(i w t) <dO(t) dO^+> dt, O = 2 sum_i exp(-i q i) S_i^z / L^(1/2)
        ops = S2 if spin == .5 else S3; d = len(ops[0]); at = lambda i, a: np.kron(np.kron(np.eye(d**i), a), np.eye(d**(L-1-i)))
        e, v = np.linalg.eigh(J*sum(at(i, a)@at(i+1, a) for i in range(L-1) for a in ops)); p = np.exp(-(e-e[0])/(KB*T)); p /= p.sum()
        m = v.conj().T@sum(2*np.exp(-1j*q*i)*at(i, ops[2]) for i in range(L))@v/L**.5; m = m-np.sum(p*np.diag(m))*np.eye(len(e)); tt = np.linspace(0, window, 8001); g = np.full(tt.size, tt[1]); g[[0, -1]] /= 2; g *= np.exp(-(eta*tt)**2/2)
        c = np.sum(np.exp(1j*np.outer(e, tt))*((p[:, None]*abs(m)**2)@np.exp(-1j*np.outer(e, tt))), axis=0); return 2*np.real((c*g)@np.exp(1j*np.outer(tt, w)))
    def run(route, J, L, spin, T, q, w, **k):
        spec = _spec(family="heisenberg_xyz_chain" if spin == .5 else "spin1_haldane_chain", n_sites=L, J=J); k = dict(q_vectors=[[q]], omegas_meV=w, components=("z",), **k)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            r = SymmetryReducedSolver(spec).solve_dynamical_correlations([T], **k) if route == "symmetry" else run_finite_t_spin_dynamics(spec, [T], method=route, source_sites="all", **k)
        return r, " ".join(str(x.message) for x in seen)
    for route, L, spin in (("exact_lehmann", 4, .5), ("symmetry", 4, .5), ("barthel_tfd", 3, .5), ("exact_lehmann", 3, 1), ("barthel_tfd", 3, 1)):
        J, q = f(25., 45.), f(1., 3.); T = f(.6, 2.)*J/KB; w = np.linspace(-4*J, 4*J, 41); n += 1
        r, _ = run(route, J, L, spin, T, q, w); want = exact(J, L, spin, T, q, r.times_meV_inv[-1], r.eta_broadening_meV, w); d = abs(r.sqw_total[0, 0]-want).max()/want.max()
        if not d < .02: bad.append(f"{route}, {L} spins {spin}, J = {J:.1f} meV: S(q, w) differs by {100*d:.0f} % of its maximum")
    n += 1; J = f(40., 60.); r, said = run("exact_lehmann", J, 4, .5, J/KB, 2., np.linspace(-4*J, 4*J, 41), t_max_meV_inv=8., dt_meV_inv=.08)
    if "pi / dt" not in said: bad.append(f"J = {J:.1f} meV with the step 0.08 / meV: no warning, although lines lie above pi / dt = 39 meV")
    # All energies and the temperature times J: 1/T1 is then that for J = 1 meV divided by J
    n += 1; J, T = f(.01, .1), f(2., 6.)
    def rate(J): return J*run_finite_t_spin_dynamics(_spec(family="heisenberg_xyz_chain", n_sites=6, J=J, boundary="periodic"), [T*J/KB], method="exact_lehmann", nmr_isotope="63Cu").nmr_inv_t1_s_inv[0]
    part = rate(J)/rate(1.)
    if not abs(part-1) < .01: bad.append(f"J = {J:.3f} meV with default times: 1/T1 is {part:.2f} of what follows from J = 1 meV by scaling all energies")
    # A pair of spins that a strong coupling locks into a singlet does not relax: beside a weakly coupled chain of four it only dilutes the mean 1/T1
    n += 1; J, T = f(.5, 2.), f(3., 6.); chain = [(i, i+1, J) for i in range(3)]
    def rate(L, bonds): return run_finite_t_spin_dynamics(_spec(family="custom_spin_lattice", n_sites=L, custom_bonds=bonds), [T*J/KB], method="exact_lehmann", source_sites="all", nmr_isotope="63Cu").nmr_inv_t1_s_inv[0]
    part = rate(6, chain+[(4, 5, 60*J)])/rate(4, chain)*1.5
    if not abs(part-1) < .01: bad.append(f"chain with J = {J:.2f} meV beside a pair with {60*J:.0f} meV, default times: 1/T1 is {part:.2f} of the right value")
    # Both rates of the bridge between a defect sensor and a nucleus, for the same scaling (also of the frequency of the sensor)
    from equipoise import cluster_perturbation_susceptibility, evaluate_defect_relaxometry_and_nmr_bridge
    n += 1; J, T = f(.02, .1), f(2., 6.)
    def rates(J):
        r = evaluate_defect_relaxometry_and_nmr_bridge(_spec(family="heisenberg_xyz_chain", n_sites=6, J=J, boundary="periodic"), temperatures_K=(T*J/KB,), sensor_freq_GHz=2.87*J, standoff_distance_angstrom=5., wait_times_us=[0., 1.], cw_freqs_MHz=[2870.])
        return J*np.array([r["sensor_stray_field_t1_rate_per_s"][0], r["nmr_inv_t1_per_s"][0]])
    part = rates(J)/rates(1.)
    if not abs(part-1).max() < .01: bad.append(f"J = {J:.3f} meV with default times: the rates of a defect sensor and of a nucleus beside it are {part[0]:.2f} and {part[1]:.2f} of what follows from J = 1 meV")
    # Static susceptibility for the moment sum_i sign^i 2 S_i^z of a chain of four, in emu per mole of spins, from the Kubo formula with own levels
    def kubo(J, T, sign):
        at = lambda i, a: np.kron(np.kron(np.eye(2**i), a), np.eye(2**(3-i))); e, v = np.linalg.eigh(J*sum(at(i, a)@at(i+1, a) for i in range(3) for a in S2)); p = np.exp(-(e-e[0])/(KB*T)); p /= p.sum()
        m = abs(v.conj().T@sum(sign**i*2*at(i, S2[2]) for i in range(4))@v)**2; de = e[:, None]-e; same = abs(de) < 1e-9*J
        return np.sum(m*np.where(same, p/(KB*T), (p-p[:, None])/np.where(same, 1, de)))/4*9.2740100783e-21**2*6.02214076e23/1.602176634e-15
    n += 1; J = f(.02, .1); T = f(.8, 1.5)*J/KB; part = run("barthel_tfd", J, 4, .5, T, 0., [0.])[0].chi_kubo_sum_rule_emu_per_mol[0, 0]/kubo(J, T, 1)
    if not abs(part-1) < .01: bad.append(f"barthel_tfd, J = {J:.3f} meV at T = {T:.2f} K with default times: the static susceptibility is {part:.2f} times the right value")
    for route in ("exact_lehmann", "symmetry"):   # at q = pi, as the cluster perturbation theory takes it from a dynamics run
        n += 1; J = f(.5, 2.); T = f(.3, .6)*J/KB; spec = _spec(family="heisenberg_xyz_chain", n_sites=4, J=J); q = [[0.], [np.pi]]
        r = SymmetryReducedSolver(spec).solve_dynamical_correlations([T], q_vectors=q) if route == "symmetry" else run_finite_t_spin_dynamics(spec, [T], method=route, source_sites="all", q_vectors=q)
        part = cluster_perturbation_susceptibility(r, [([4.], 1e-9), ([-4.], 1e-9)], g_tensor=2., strict=False).chi_bare_emu_per_mol[0, 1, 2, 2]/kubo(J, T, -1)
        if not abs(part-1) < .01: bad.append(f"cluster perturbation theory with a run of {route}, J = {J:.2f} meV at T = {T:.1f} K: chi_0(pi) is {part:.2f} times the right value")
    # Dimers with a Dzyaloshinskii-Moriya exchange, coupled end to end: chi_0(q) has an imaginary part, and the phase of the bond is that between its two spins
    n += 1; J = f(.5, 2.); T = f(.6, 1.)*J/KB; q = f(.5, 2.5); tensor = lambda a, d: J*np.array([[a, d, 0], [-d, a, 0], [0, 0, a]]); inner, outer = tensor(1, f(.3, .6)), tensor(f(.2, .4), f(.1, .3))
    at = lambda i, a: np.kron(np.kron(np.eye(2**i), a), np.eye(2**(1-i))); e, v = np.linalg.eigh(sum(inner[a, b]*at(0, S2[a])@at(1, S2[b]) for a in range(3) for b in range(3))); p = np.exp(-(e-e[0])/(KB*T)); p /= p.sum()
    de = e[:, None]-e; same = abs(de) < 1e-9*J; kernel = np.where(same, p/(KB*T), (p-p[:, None])/np.where(same, 1, de)); m = [v.conj().T@(at(0, a)+np.exp(-1j*q)*at(1, a))@v*2**.5 for a in S2]
    chi = np.array([[np.sum(kernel*a*b.conj()) for b in m] for a in m]); want = np.linalg.solve(np.eye(3)+chi@(outer*np.exp(1j*q)+outer.T*np.exp(-1j*q))/8, chi).real*9.2740100783e-21**2*6.02214076e23/1.602176634e-15
    r = run_finite_t_spin_dynamics(_spec(family="custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, inner)], site_positions=[[0.], [1.]]), [T], method="exact_lehmann", source_sites="all", q_vectors=[[q], [-q]])
    d = abs(cluster_perturbation_susceptibility(r, [([2.], outer), ([-2.], outer.T)], g_tensor=2., strict=False).chi_cpt_emu_per_mol[0, 0]-want).max()/abs(want).max()
    if not d < 1e-6: bad.append(f"cluster perturbation theory, dimers with a DM exchange coupled end to end, J = {J:.2f} meV at T = {T:.1f} K: chi(q) differs by {100*d:.0f} %")
    # The same dimers side by side at q = pi: weight of the elastic line of S(q, w) = T (chi of the static problem - chi at w -> 0), both of the coupled dimers
    n += 1; jq = -2*f(.3, .5)*J*np.eye(3)/4; free = np.array([[np.sum(np.where(same, 0, kernel)*a*b.conj()) for b in m] for a in m]); w = np.linspace(-.3*J, .3*J, 121)
    want = (KB*T*(np.linalg.solve(np.eye(3)+chi@jq, chi)-np.linalg.solve(np.eye(3)+free@jq, free)))[2, 2].real; w = np.concatenate([np.linspace(-4*J, -.31*J, 370), w, np.linspace(.31*J, 4*J, 370)])
    r = run_finite_t_spin_dynamics(_spec(family="custom_spin_lattice", n_sites=2, custom_bonds=[(0, 1, inner)], site_positions=[[0., 0.], [1., 0.]]), [T], method="exact_lehmann", source_sites="all", q_vectors=[[q, np.pi], [-q, -np.pi]], omegas_meV=w, eta_broadening_meV=.04*J, t_max_meV_inv=100./J)
    near = abs(w) < .3*J; d = np.trapezoid(cluster_perturbation_susceptibility(r, [([0., 1.], -4*jq), ([0., -1.], -4*jq)], g_tensor=2., strict=False).sqw_cpt_tensor_muB2_per_meV[0, 2, 2, 0, near].real, w[near])/(2*np.pi)/want
    if not abs(d-1) < .01: bad.append(f"cluster perturbation theory, dimers with a DM exchange side by side, J = {J:.2f} meV at T = {T:.1f} K: the elastic line has {d:.2f} of its weight")
    # chi of one chosen source site in fields of several directions: the times give <S_i(t) S_0> only, the Kubo formula needs <S_0(t) S_i> as well
    n += 1; J = f(.5, 2.); T = f(.4, .6)*J/KB; j = J*np.array([1.9, -.8]); h = J*np.array([[2.7, -2.2, -2.1], [1.2, 0., 1.7], [.9, -2.4, -.3]])*rng.uniform(.9, 1.1, (3, 3)); at = lambda i, a: np.kron(np.kron(np.eye(2**i), a), np.eye(2**(2-i)))
    e, v = np.linalg.eigh(sum(j[i]*at(i, a)@at(i+1, a) for i in range(2) for a in S2)-sum(h[i, a]*at(i, S2[a]) for i in range(3) for a in range(3))); p = np.exp(-(e-e[0])/(KB*T)); p /= p.sum()
    de = e[:, None]-e; same = abs(de) < 1e-9*J; kernel = np.where(same, p/(KB*T), (p-p[:, None])/np.where(same, 1, de)); want = []
    for a in S2: whole, one = (v.conj().T@x@v for x in (sum(2*at(i, a) for i in range(3)), 2*at(0, a))); want.append((np.sum(kernel*whole*one.T).real-(p@np.diag(whole)*(p@np.diag(one))).real/(KB*T))*9.2740100783e-21**2*6.02214076e23/1.602176634e-15)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = run_finite_t_spin_dynamics(_spec(family="custom_spin_lattice", n_sites=3, custom_bonds=[(0, 1, j[0]), (1, 2, j[1])], metadata={"local_fields": h.tolist()}), [T], method="barthel_tfd", source_sites=[0], q_vectors=[[0.]], omegas_meV=[0.])
    d = abs(r.chi_kubo_sum_rule_emu_per_mol[0]/np.array(want)-1).max()
    if not d < .01 and "chosen source sites" not in " ".join(str(x.message) for x in seen): bad.append(f"barthel_tfd with source_sites=[0] in fields of several directions: the static susceptibility differs by {100*d:.0f} %, and no warning tells it")
    # Kitaev model of 8 spins with the three-spin term (unique ground state without fluxes): lines from the ground state with |<n|s^z_0|0>|^2
    from equipoise import KitaevHoneycombModel
    n += 1; J = f(15., 45.); jx, jy, jz, kappa = c = J*np.array([1., .85, 1.15, .23])*rng.uniform(.95, 1.05, 4); nb = {}
    for r1, r2 in np.ndindex(2, 2):
        for k, (d1, d2) in enumerate(((1, 0), (0, 1), (0, 0))): a, b = 4*r1+2*r2, 4*((r1+d1) % 2)+2*((r2+d2) % 2)+1; nb[a, k], nb[b, k] = b, a
    s = [[np.kron(np.kron(np.eye(2**i), 2*o), np.eye(2**(7-i))) for o in S2] for i in range(8)]
    H = -sum(c[k]*s[a][k]@s[nb[a, k]][k] for a in range(0, 8, 2) for k in range(3))
    H = H-kappa*sum(s[nb[j, a]][a]@s[j][g]@s[nb[j, b]][b] for j in range(8) for a, b, g in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    e, v = np.linalg.eigh(H); weight = abs(v.conj().T@s[0][2]@v[:, 0])**2; eta = .08*J; w = np.unique(np.concatenate([np.linspace(-2*J, 9*J, 221), (e-e[0])[weight > 1e-3]]))
    want = (eta/np.pi/((w[:, None]-(e-e[0]))**2+eta**2))@weight
    d = abs(KitaevHoneycombModel(2, 2, jx=jx, jy=jy, jz=jz, kappa=kappa).dynamical_structure_factor(w, eta=eta)["s_local"]-want).max()/want.max()
    if not d < .03: bad.append(f"Kitaev model with J = {J:.1f}: the local spectrum differs by {100*d:.0f} % of its maximum")
    return _report(bad, n)

@check("V42-16", "spin waves, Raman weight and spin stiffness of small periodic clusters, from own sums over the bonds of the endless crystal with their displacements")
def v42_16():
    from equipoise import LinearSpinWaveModel, compute_magnetic_raman, run_sse_thermodynamics
    from equipoise.abinitio import AbInitioMaterialModel, CrystalSite, CrystalStructure, ExchangeBond3D
    from equipoise.lattice_graph import CrystalSpinGraph
    from equipoise.resonance import evaluate_lswt_stray_field_t1_rate
    rng = _rng(16); bad = []; n = 0; f = lambda a, b: float(rng.uniform(a, b)); KB = .08617333262; w3 = 3**.5
    def magnons(cell, places, bonds, waves, shape):   # J(k)-J(0) of a ferromagnet, at all wave vectors that the cluster folds onto q
        back = 2*np.pi*np.linalg.inv(cell).T; out = []
        for q in waves:
            row = []
            for m in np.ndindex(*shape):
                k = q+np.divide(m, shape)@back; M = np.zeros((len(places),)*2, complex)
                for a, b, s, j in bonds: x = j/2*np.exp(1j*k@(np.array(s)@cell+places[b]-places[a])); M[a, b] += x; M[b, a] += np.conj(x); M[a, a] -= j/2; M[b, b] -= j/2
                row += list(np.linalg.eigvalsh(M))
            out.append(sorted(row))
        return np.array(out)
    def compare(name, model, *own):
        w = np.pad(own[3], ((0, 0), (0, 3-own[3].shape[1]))); found = np.sort(model.solve_spectrum(w, spin_dirs=np.tile([0., 0., 1.], (model.num_sublattices, 1)))["omegas_meV"], axis=1)
        right = magnons(*own); d = np.abs(found-right).max()
        if not d < 1e-8*right.max(): bad.append(f"spin waves of {name}, {' x '.join(map(str, own[4]))} cells: up to {d:.2f} meV away, the largest energy is {right.max():.2f} meV")
    for case in range(6):   # lattices made from their unit cell, with one or two sites and bonds to second and third cells
        n += 1; two = case % 2; cell = np.array([[1., 0.], [f(-.4, .4), f(.8, 1.3)]]); places = np.array([[0., 0.], [f(.3, .6), f(.3, .6)]])[:1+two]; shape = tuple(map(int, rng.integers(1, 4, 2)))
        bonds = [(0, 0, (1, 0), -f(.5, 2.)), (0, 0, (0, 1), -f(.5, 2.)), (0, 0, tuple(map(int, rng.integers(1, 3, 2))), -f(.2, 1.))]
        if two: bonds += [(0, 1, (0, 0), -f(.5, 2.)), (1, 0, (1, int(rng.integers(0, 2))), -f(.3, 1.)), (1, 1, (2, -1), -f(.2, .8))]
        spec = CrystalSpinGraph.from_unit_cell(cell, places, bonds, shape=shape, bc="periodic").to_spec()
        compare(f"a lattice with {1+two} site(s) in its unit cell", LinearSpinWaveModel.from_spec(spec), cell, places, bonds, rng.uniform(-2, 2, (2, 2)), shape)
    flat, near, far = np.array([[1., 0.], [.5, w3/2]]), [(1, 0), (0, 1), (1, -1)], [(1, 1), (2, -1), (1, -2)]; square = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    sides = [(0, 1, (0, 0)), (1, 0, (1, 0)), (2, 3, (0, 0)), (3, 2, (1, 0)), (0, 2, (0, 0)), (2, 0, (0, 1)), (1, 3, (0, 0)), (3, 1, (0, 1))]; dimers = [(0, 3, (0, 0)), (1, 2, (1, -1))]
    def crystal(family, j, k): return (flat, np.zeros((1, 2)), [(0, 0, s, j) for s in near]+[(0, 0, s, k) for s in far]) if family == "triangular_2d" else (2*np.eye(2), square, [(*b, j) for b in dimers]+[(*b, k) for b in sides])
    def model(family, shape, j, k): return _spec(family=family, l1=shape[0], l2=shape[1], J=j, J_prime=k, bc_x="periodic", bc_y="periodic")
    for family, shape in (("triangular_2d", (2, 2)), ("triangular_2d", (3, 3)), ("shastry_sutherland_2d", (1, 1)), ("shastry_sutherland_2d", (2, 1))):
        n += 1; j, k = -f(.5, 2.), -f(.2, .8); compare(family, LinearSpinWaveModel.from_spec(model(family, shape, j, k)), *crystal(family, j, k), rng.uniform(-2, 2, (2, 2)), shape)
    n += 1; cell = np.array([[3., 0., 0.], [-1.5, 1.5*w3, 0.], [0., 0., f(5., 7.)]]); bonds = [(0, 0, s, -f(.5, 2.)) for s in ((1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1))]; shape = (1, int(rng.integers(1, 3)), 1)
    atom = CrystalStructure(cell, [CrystalSite(0, "Cu1", "Cu", np.zeros(3), np.zeros(3), is_magnetic=True)])
    lswt = AbInitioMaterialModel("crystal", atom, exchange_bonds=[ExchangeBond3D(a, b, s, j*np.eye(3)) for a, b, s, j in bonds]).to_lswt(supercell=shape)
    compare("a crystal with one atom in its cell (to_lswt)", lswt, cell, np.zeros((1, 3)), bonds, rng.uniform(-1, 1, (2, 3)), shape)
    # A list of bonds with its periods, also in a longer way of writing and after it was made into a lattice object: spin waves and the rate of a sensor
    sites = [[float(x), float(y)] for x in range(3) for y in range(3)]; j, k = -f(.5, 2.), -f(.5, 2.); pairs = [(3*x+y, 3*((x+1) % 3)+y, j) for x in range(3) for y in range(3)]+[(3*x+y, 3*x+(y+1) % 3, k) for x in range(3) for y in range(3)]
    waves, rates = rng.uniform(-2, 2, (2, 2)), []; m = int(rng.integers(3, 8))
    for name, periods in (("short", [[3., 0.], [0., 3.]]), ("long", [[3., 0.], [3.*m, 3.]])):
        spec = _spec(family="custom_spin_lattice", n_sites=9, custom_bonds=pairs, site_positions=sites, hz=.2, metadata={"periodic_vectors": periods}); still = dataclasses.replace(spec, hz=0.)
        for way, x in (("", still), (" of the object made from it", still.to_spin_graph().to_spec())):
            n += 1; compare(f"a list of bonds with {name} periods{way}", LinearSpinWaveModel.from_spec(x), np.eye(2), np.zeros((1, 2)), [(0, 0, (1, 0), j), (0, 0, (0, 1), k)], waves, (3, 3))
        rates.append(evaluate_lswt_stray_field_t1_rate(LinearSpinWaveModel.from_spec(spec), np.tile([0., 0., 1.], (9, 1)), 30., lattice_scale_angstrom=4., temperature_K=10., probe_omega_meV=.1, sigma_magnon_meV=.1, q_cutoff_factor=5.)["rate_per_s"])
    n += 1
    if not abs(rates[1]/rates[0]-1) < 1e-6: bad.append(f"rate of a sensor above spin waves: {rates[1]/rates[0]:.2f} times as large if the second period is written as its sum with {m} times the first one")
    def cluster(family, shape, j, k):   # the bonds (u, v, J, step) of a periodic cluster
        cell, places, bonds = crystal(family, j, k); count = len(places); at = lambda c: count*(c[0] % shape[0]*shape[1]+c[1] % shape[1])
        return count*shape[0]*shape[1], [(at(c)+a, at(np.add(c, s))+b, x, np.array(s)@cell+places[b]-places[a]) for c in np.ndindex(*shape) for a, b, s, x in bonds]
    def matrix(size, bonds, factor=lambda step: 1., turn=lambda step: 0.):   # sum factor J S_u . S_v, with the spins turned about z along each bond
        up = (np.arange(2**size)[:, None] >> np.arange(size)) & 1; H = np.zeros((2**size,)*2, complex); each = np.arange(2**size)
        for u, v, j, step in bonds:
            H[each, each] += factor(step)*j*(up[:, u]-.5)*(up[:, v]-.5); a = each[(up[:, u] == 0) & (up[:, v] == 1)]; b = a ^ (1 << u) ^ (1 << v); x = factor(step)*j/2*np.exp(1j*turn(step)); H[b, a] += x; H[a, b] += np.conj(x)
        return H
    for family, shape in (("triangular_2d", (4, 2)), ("shastry_sutherland_2d", (2, 1))):
        n += 1; gap = 0.
        while gap < .05: j, k = f(.8, 1.2), f(.1, .4) if family == "triangular_2d" else f(.75, .9); size, bonds = cluster(family, shape, j, k); e, v = np.linalg.eigh(matrix(size, bonds)); gap = e[1]-e[0]
        a, b = ([np.cos(t), np.sin(t), 0.] for t in (f(0., .5), f(.8, 1.5))); R = matrix(size, bonds, lambda d: (d@a[:2])*(d@b[:2])/(d@d))@v[:, 0]; right = np.vdot(R, R).real-np.vdot(v[:, 0], R).real**2
        found = compute_magnetic_raman(model(family, shape, j, k), e_in=a, e_out=b, omegas_meV=[0., 1.], method="exact_lanczos_ed", eta_broadening_meV=.1).inelastic_static_sum_rule
        if not abs(found/right-1) < 1e-6: bad.append(f"Raman weight of {family}, {shape[0]} x {shape[1]} cells: {found/right:.3f} times the right value")
    for family, shape in (("triangular_2d", (2, 2)), ("shastry_sutherland_2d", (1, 1))):
        n += 1; j, k = -f(4., 6.), -f(2., 4.); T = f(.3, .4)*abs(j)/KB; size, bonds = cluster(family, shape, j, k); cell = crystal(family, j, k)[0]; right = 0.; h = .02
        for axis in np.eye(2):   # second derivative of the free energy when the spins turn by the angle phi . step along every bond
            F = [-KB*T*np.log(np.sum(np.exp(-(np.linalg.eigvalsh(matrix(size, bonds, turn=lambda d: m*h*axis@d))+20*size)/(KB*T)))) for m in range(3)]; right += (-2*F[2]+32*F[1]-30*F[0])/(24*h*h)/(shape[0]*shape[1]*np.linalg.det(cell))
        r = run_sse_thermodynamics(model(family, shape, j, k), [T], n_therm=500, n_sweeps=5000, n_bins=20, seed=int(rng.integers(1000))); found, error = float(r.spin_stiffness_2d_meV[0]), float(r.spin_stiffness_2d_err_meV[0])
        if not abs(found-right) < 5*error: bad.append(f"spin stiffness of {family}, {shape[0]} x {shape[1]} cells, by the Monte Carlo: {found:.3f} +- {error:.3f} instead of {right:.3f} meV")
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
