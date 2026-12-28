#!/usr/bin/env python3
"""Acceptance checks V18-1 to V18-95 (work package WP39, see AUDIT_HANDOFF_WP39.md), written against main 612a1ec (v0.18.0 and five later commits).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp39.py [ID ...]
Every check states its reference (own calculation, closed formula, conservation law, definition or published value); none comes from the package.
The helpers for the own calculations are those of audit_repro_wp38.py in the same directory (imported as W).
AUDIT_SEED=<integer> (default 18) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
A clear ValueError is accepted where the text says "refusal ok", a warning where it says "warning ok", never for the control input.
"""
import importlib.util, itertools, json, math, os, pathlib, subprocess, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
KB = 8.617333262e-5   # eV/K
SEED = int(os.environ.get("AUDIT_SEED", "18"))
_spec = importlib.util.spec_from_file_location("_audit_wp38", pathlib.Path(__file__).with_name("audit_repro_wp38.py")); W = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(W)
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 1800+k])

def _u(rng, a, b, d=2): return round(float(rng.uniform(a, b)), d)

def _try(f):
    """value (None when refused or crashed), text of the refusal ('' if none), whether it was a clear refusal, warnings"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x, why, clear = f(), "", False
        except (ValueError, NotImplementedError) as e: x, why, clear = None, f"{type(e).__name__}: {str(e)[:80]}", True
        except Exception as e: x, why, clear = None, f"{type(e).__name__}: {str(e)[:80]}", False
    return x, why, clear, " | ".join(str(m.message) for m in w)

def _table(rows, tol, refuse=(), warn=()):
    """rows (name, function, own value): |value - own| <= tol * max(1, |own|); names in refuse may raise a clear ValueError, names in warn may warn"""
    ok = True; out = []
    for nm, f, ex in rows:
        x, why, clear, w = _try(f); good = x is not None and bool(np.all(np.abs(np.asarray(x, float)-ex) <= tol*np.maximum(1., np.abs(ex))))
        good = good or (clear and nm in refuse) or (x is not None and bool(w) and nm in warn); ok &= good
        out.append(f"{nm}: " + (why if x is None else np.array2string(np.asarray(x, float), precision=5)) + f" (exact {np.array2string(np.asarray(ex, float), precision=5)})" + ("" if good else " <-- wrong"))
    return ok, "; ".join(out)

def _E(solver="ed", **k):
    """ground energy of a specification given by keywords"""
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    return float(R(S(**k), solver=solver, compute_gap=False)["observables"]["energy"])

def _Es(s, solver="ed", **k):
    from equipoise.lab import run_experiment as R
    return float(R(s, solver=solver, compute_gap=False, **k)["observables"]["energy"])

# ==================== model specifications, fermion chains and lattices, Kondo and Anderson models

def _bose(L, N, U, nmax, t=1.):
    """own ground energy of the open Bose-Hubbard chain with at most nmax bosons on a site"""
    st = [c for c in itertools.product(range(nmax+1), repeat=L) if sum(c) == N]; ix = {c: i for i, c in enumerate(st)}; H = np.zeros((len(st),)*2)
    for c in st:
        H[ix[c], ix[c]] += U/2*sum(x*(x-1) for x in c)
        for i in range(L-1):
            for a, b in ((i, i+1), (i+1, i)):
                if c[a] > 0 and c[b] < nmax: d = list(c); d[a] -= 1; d[b] += 1; H[ix[tuple(d)], ix[c]] -= t*math.sqrt(c[a]*(c[b]+1))
    return float(np.linalg.eigvalsh(H)[0])

def _tj(n, nu, nd, bonds, **k):
    """own ground energy of the t-J model in the sector (nu, nd)"""
    e, v, B = W._vtjs_tj(n, nu+nd, bonds, **k); q = (abs(v[(B == 1).sum(1) == nu])**2).sum(0) > .5; return float(e[q][0])

@check("V18-1", "definition: a specification is the same model after to_dict/from_dict, through with_param with the value it already has, and as a point of a scan; the size and the energy of the constructor run are the reference, "
       "and the constructor run is compared with own diagonalisation (Bose chain with the default U = 4, 3-site t-J chain, 3x1x2 bilayer)")
def _():
    from equipoise.lab import SpinModelSpec as S, scan_parameter as P
    rng = _rng(1); U = _u(rng, 2.5, 6); J = _u(rng, .2, .8); ok = True; out = []
    small = [("Bose chain, U left out", dict(family="bose_hubbard_1d", n_sites=4, n_elec=4), "t", 1., _bose(4, 4, 4., 3)), ("t-J, l1 left out", dict(family="tj_lattice", l2=1, bc_x="open", n_holes=1, J=J), "J", J, _tj(3, 1, 1, [(0, 1, 1., J), (1, 2, 1., J)])),
             ("bilayer, l1 left out", dict(family="multilayer_hubbard_2d", l2=1, n_layers=2, bc_x="open", bc_y="open", U=U, t_perp=.6, n_up=2, n_down=2), "U", U, W._vferm_E(6, W._vferm_hub(6, [(0, 1, 1.), (1, 2, 1.), (3, 4, 1.), (4, 5, 1.), (0, 3, .6), (1, 4, .6), (2, 5, .6)], U), 2, 2))]
    for nm, k, p, v, ex in small:
        s = S(**k); got = {"constructor": _Es(s), "from_dict": _Es(S.from_dict(json.loads(json.dumps(s.to_dict())))), "with_param": _Es(s.with_param(p, v)), "scan": float(P(s, p, [v], solvers=("ed",))["points"][0]["runs"]["ed"]["observables"]["energy"])}
        bad = {a: round(b, 5) for a, b in got.items() if abs(b-ex) > 1e-5*max(1, abs(ex))}; ok &= not bad; out.append(f"{nm}: " + (f"{bad}" if bad else "ok") + f" (exact {ex:.5f})")
    for k, p in ((dict(family="tj_lattice"), "J"), (dict(family="bilayer_tj"), "J"), (dict(family="kagome_2d"), "J"), (dict(family="shastry_sutherland_2d"), "J"), (dict(family="triangular_2d"), "J"), (dict(family="multilayer_hubbard_2d"), "U"), (dict(family="hubbard_2d"), "U")):
        s = S(**k); a = s.P, S.from_dict(json.loads(json.dumps(s.to_dict()))).P, s.with_param(p, getattr(s, p) if getattr(s, p) is not None else 1.).P; ok &= len(set(a)) == 1; out.append(f"{k['family']} qubits {a[0]}, after from_dict {a[1]}, after with_param {a[2]}")
    return ok, "; ".join(out)

@check("V18-2", "own diagonalisation of the pieces that are left when a site is missing inside a Hubbard chain (all ways to share the electrons), camps and mps, single run and scan; t-V chain with a missing site: own diagonalisation")
def _():
    from equipoise.lab import SpinModelSpec as S, scan_parameter as P
    rng = _rng(2); U = _u(rng, 2, 7); rows = []
    def own(L, gone, U, nu, nd): live = [i for i in range(L) if i not in gone]; return W._vferm_E(len(live), W._vferm_hub(len(live), [(live.index(i), live.index(i+1), 1.) for i in range(L-1) if i in live and i+1 in live], U), nu, nd)
    for L, gone, nu, nd in ((6, (2,), 2, 2), (6, (3,), 2, 2), (7, (3,), 2, 2), (5, (0,), 2, 2)):
        for so in ("mps", "camps"): rows.append((f"{L} sites without {gone}, {nu}+{nd}, U = {U}, {so}", lambda L=L, gone=gone, nu=nu, nd=nd, so=so: _E(so, family="hubbard_1d", n_sites=L, U=U, n_up=nu, n_down=nd, vacancy_sites=gone), own(L, gone, U, nu, nd)))
    rows.append(("scan of U, mps", lambda: [p["runs"]["mps"]["observables"]["energy"] for p in P(S(family="hubbard_1d", n_sites=6, U=4., n_up=2, n_down=2, vacancy_sites=(2,)), "U", [2., U], solvers=("mps",))["points"]], np.array([own(6, (2,), u, 2, 2) for u in (2., U)])))
    return _table(rows, 2e-3)

@check("V18-3", "own diagonalisation: a coupling that is changed in the saved dictionary is the coupling of the model (Bose chain U, t-J chain U with J = 4 t^2/U and J = 0); the constructor with the same value is the control")
def _():
    from equipoise.lab import SpinModelSpec as S
    rng = _rng(3); U = _u(rng, 5, 9); V = _u(rng, 5.5, 12); rows = []
    b = dict(family="bose_hubbard_1d", n_sites=4, n_elec=4); t = dict(family="tj_1d", n_sites=4, n_elec=2, bc_x="open"); ed = lambda k, **c: _Es(S.from_dict({**json.loads(json.dumps(S(**k).to_dict())), **c})); tj = lambda J: _tj(4, 1, 1, [(i, i+1, 1., J) for i in range(3)])
    for nm, k, c, ex in ((f"Bose U -> {U}", b, dict(U=U), _bose(4, 4, U, 3)), (f"t-J U -> {V}", t, dict(U=V), tj(4/V)), ("t-J J -> 0", t, dict(J=0.), tj(0.)), ("t-J J -> 0.7", t, dict(J=.7), tj(.7))): rows += [(nm+", dictionary", lambda k=k, c=c: ed(k, **c), ex), (nm+", constructor (control)", lambda k=k, c=c: _E(**k, **c), ex)]
    return _table(rows, 1e-5)

@check("V18-4", "own diagonalisation of Kondo chains in every sector: number of conduction electrons of the lowest state; SymmetryReducedSolver must report it and must not warn when it is the number asked for")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.symmetry import SymmetryReducedSolver as R
    rng = _rng(4); ok = True; out = []
    for L, J, h, ring in ((3, 1., 0., False), (2, _u(rng, .8, 1.5), _u(rng, .6, 1.4), False), (3, _u(rng, .7, 1.3), _u(rng, 2., 3.), False)):
        own = {(n, z): W._vferm_kondo(L, J, n, z, h=h, ring=ring) for n in range(2*L+1) for z in range(-min(n, 2*L-n)-L, min(n, 2*L-n)+L+1, 2)}; e = min(own.values()); N = {k[0] for k in own if own[k] < e+1e-8}
        g, why, _c, w = _try(lambda: R(S(family="kondo_lattice_1d", n_sites=L, J_K=J, n_elec=L, two_sz=0, bc_x="open", hz=h)).solve_ground_state()); x = None if g is None else g.get("ground_electron_count")
        good = g is not None and len(N) == 1 and abs(g["ground_energy_meV"]-e) < 1e-6 and (x is None or abs(x-min(N)) < 1e-6) and not ("N_elec" in w and min(N) == L); ok &= good; out.append(f"L = {L}, J_K = {J}, hz = {h}: {x if x is None else round(x, 4)} electrons (exact {sorted(N)})" + (", with a warning" if "N_elec" in w else ""))
    return ok, "; ".join(out)

@check("V18-5", "definition: energy per site is the energy divided by the number of sites of the graph; own diagonalisation of the fermion graph in all sectors; n_sites given (control) and left out")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.symmetry import SymmetryReducedSolver as R
    rng = _rng(5); U = _u(rng, 1.5, 4); h = _u(rng, .4, 1); rows = []
    for nm, n, hop in (("2 sites", 2, [(0, 1, 1.)]), ("4 sites", 4, [(0, 1, 1.), (1, 2, .6), (2, 0, -.4), (2, 3, .9)]), ("star of 5", 5, [(0, 1, 1.), (0, 2, 1.), (0, 3, .5), (0, 4, .7)])):
        T = W._vferm_hub(n, hop, U, h=h); e = min(W._vferm_E(n, T, a, b) for a in range(n+1) for b in range(n+1))/n
        for tag, k in ((", n_sites given (control)", dict(n_sites=n)), ("", {})): rows.append((nm+tag, lambda k=k, hop=hop: R(S(family="custom_fermion_lattice", custom_hoppings=hop, U=U, hz=h, n_up=1, n_down=1, **k)).solve_ground_state()["ground_energy_per_site_meV"], e))
    return _table(rows, 1e-6)

@check("V18-6", "own diagonalisation of the t-J chain: the default filling (4 electrons on 6 sites) is not changed by giving the spin; two_sz = 0, 2 and sz_target = 1; refusal ok, but not for the default and not with n_elec given")
def _():
    rng = _rng(6); J = _u(rng, .2, .7); b = [(i, i+1, 1., J) for i in range(5)]; e0, e2 = _tj(6, 2, 2, b), _tj(6, 3, 1, b); k = dict(family="tj_1d", n_sites=6, bc_x="open", J=J)
    rows = [("default (control)", lambda: _E(**k), e0), ("n_elec = 4, two_sz = 2 (control)", lambda: _E(n_elec=4, two_sz=2, **k), e2), ("two_sz = 0", lambda: _E(two_sz=0, **k), e0), ("two_sz = 2", lambda: _E(two_sz=2, **k), e2), ("sz_target = 1", lambda: _E(sz_target=1, **k), e2), ("two_sz = 2, mps", lambda: _E("mps", two_sz=2, **k), e2)]
    return _table(rows, 1e-4, refuse=[r[0] for r in rows[2:]])

@check("V18-7", "own diagonalisation in the requested sector: run_framed_experiment with strong fields, deep levels and layer potentials (weak ones are the control)")
def _():
    import equipoise as eq
    from equipoise.lab import SpinModelSpec as S
    rng = _rng(7); h = _u(rng, 8, 14); ef = -_u(rng, 25, 35); lp = -_u(rng, 24, 32); rows = []
    k = dict(family="kondo_lattice_1d", n_sites=2, J_K=1., n_elec=2, two_sz=0, bc_x="open"); a = dict(family="anderson_impurity_1d", n_sites=4, U=4., V_hyb=.6, n_up=1, n_down=0); b = dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, bc_x="open", bc_y="open", U=3., t_perp=.7, n_up=1, n_down=1)
    for nm, s, ex in (("Kondo, hz = 0.5 (control)", dict(k, hz=.5), W._vferm_kondo(2, 1., 2, 0, h=.5)), (f"Kondo, hz = {h}", dict(k, hz=h), W._vferm_kondo(2, 1., 2, 0, h=h)), ("impurity, eps_f = -3 (control)", dict(a, eps_f=-3.), W._vferm_E(4, W._vferm_siam(4, .6, 4., -3.), 1, 0)), (f"impurity, eps_f = {ef}", dict(a, eps_f=ef), W._vferm_E(4, W._vferm_siam(4, .6, 4., ef), 1, 0)), (f"bilayer, potentials {lp} and 0", dict(b, layer_potentials=(lp, 0.)), W._vferm_E(4, W._vferm_bil(.7, 3., lp=(lp, 0.)), 1, 1))):
        rows.append((nm, lambda s=s: eq.run_framed_experiment(S(**s), None)["observables"]["energy"], ex))
    return _table(rows, 1e-3)

@check("V18-8", "own diagonalisation of the l1 x l2 t-J cluster: n_sites = l1 l2 changes nothing (the control leaves n_sites out)")
def _():
    rng = _rng(8); J = _u(rng, .2, .7); rows = []
    for l1, l2, nu, nd in ((2, 2, 1, 1), (2, 3, 2, 2)):
        ex = _tj(l1*l2, nu, nd, [(i, j, 1., J) for i, j, _ in W._vtjs_grid(l1, l2)]); k = dict(family="tj_lattice", l1=l1, l2=l2, bc_x="open", bc_y="open", J=J, n_up=nu, n_down=nd); rows += [(f"{l1}x{l2} (control)", lambda k=k: _E(**k), ex), (f"{l1}x{l2}, n_sites = {l1*l2}", lambda k=k, n=l1*l2: _E(n_sites=n, **k), ex)]
    return _table(rows, 1e-5)

@check("V18-9", "own diagonalisation of a 4-site Hubbard chain with 3 electrons: S^z = 1/2 and 3/2 given as sz_target to the constructor (control), to with_param and as points of a scan")
def _():
    from equipoise.lab import SpinModelSpec as S, scan_parameter as P
    U = _u(_rng(9), 2, 6); T = W._vferm_hub(4, W._vferm_chain(4), U); ex = [W._vferm_E(4, T, 2, 1), W._vferm_E(4, T, 3, 0)]; k = dict(family="hubbard_1d", n_sites=4, n_elec=3, U=U, bc_x="open"); s = S(**k)
    return _table([("constructor (control)", lambda: [_E(sz_target=z, **k) for z in (.5, 1.5)], np.array(ex)), ("with_param", lambda: [_Es(s.with_param("sz_target", z)) for z in (.5, 1.5)], np.array(ex)), ("scan", lambda: [p["runs"]["ed"]["observables"]["energy"] for p in P(s, "sz_target", [.5, 1.5], solvers=("ed",))["points"]], np.array(ex))], 1e-5)

@check("V18-10", "definition: J_dimer, J_inter are other names of J, J_prime, so the size of a Shastry-Sutherland lattice (4 l1 l2 spins) and its energy do not depend on the names")
def _():
    from equipoise.lab import SpinModelSpec as S
    a = _u(_rng(10), .2, .6); ok = True; out = []
    for l1, l2 in ((1, 2), (1, 3), (3, 1), (3, 3)):
        p = [S(family="shastry_sutherland_2d", l1=l1, l2=l2, **k) for k in (dict(J=1., J_prime=a), dict(J_dimer=1., J_inter=a))]; ok &= p[0].P == p[1].P == 4*l1*l2; out.append(f"{l1}x{l2}: {p[1].P} spins with J_dimer, {p[0].P} with J (exact {4*l1*l2})")
    return ok, "; ".join(out)

@check("V18-11", "own diagonalisation: mean of S_i.S_j over the bonds that exist on a rectangle with a missing site (hubbard_2d, ed and mps); the control has no missing site")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    U = _u(_rng(11), 3, 7); ok = True; out = []
    for l1, l2, nu, nd, gone in ((3, 2, 2, 1, ()), (4, 2, 2, 1, (3,)), (3, 2, 2, 1, (1,))):
        al = [(i, j) for i, j, _ in W._vtjs_grid(l1, l2)]; live = [i for i in range(l1*l2) if i not in gone]; n = len(live); b = [(live.index(i), live.index(j)) for i, j in al if i in live and j in live]; st = W._vferm_basis([(range(n), nu), (range(n, 2*n), nd)])
        e, v = np.linalg.eigh(W._vferm_dense(st, W._vferm_hub(n, [(i, j, 1.) for i, j in b], U))); T = []
        for i, j in b: T += [(.25*(1 if p == q else -1), [("n", i+p*n), ("n", j+q*n)]) for p in (0, 1) for q in (0, 1)] + [(.5, [("d", i), ("c", i+n), ("d", j+n), ("c", j)]), (.5, [("d", j), ("c", j+n), ("d", i+n), ("c", i)])]
        ex = float(v[:, 0]@W._vferm_dense(st, T)@v[:, 0])/len(b)
        for so in ("ed", "mps"):
            o = R(S(family="hubbard_2d", l1=l1, l2=l2, bc_x="open", bc_y="open", U=U, n_up=nu, n_down=nd, vacancy_sites=gone), solver=so)["observables"]; x = o.get("mean_nn_spin_dot"); good = x is None or abs(x-ex) < 1e-3; ok &= good; out.append(f"{l1}x{l2} without {gone}, {so}: {x} (exact {ex:.5f}; level spacing {e[1]-e[0]:.3f})")
    return ok, "; ".join(out)

@check("V18-12", "own thermal energies: solvers whose energies agree with the exact ones within their own statistical error are consistent, also for weak coupling; a one-sample run that is more than 50 % off is not consistent, whatever limit in meV is given; "
       "the limit in the report is the one that was used")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.cross_check import compare_finite_t_solvers as C
    ok = True; out = []; J = _u(_rng(12), .05, .12, 3)
    for j in (1., J):
        r = C(S(family="heisenberg_xyz_chain", n_sites=6, J=j, bc_x="open"), solvers=("sector_exact", "ftlm", "tpq")).to_dict(); ex = np.array([W._vferm_heat(W._vferm_spins(6, [(i, i+1, (j,)*3) for i in range(5)])[0].real, T, 6)[0] for T in (8., 25., 80.)])
        dev = max(float(np.abs(np.array(q["u_meV"])-ex).max()) for q in r["runs"].values() if q.get("eligible")); ok &= bool(r["all_consistent"]); out.append(f"J = {j} meV: consistent {r['all_consistent']}, largest deviation from my energies {dev:.1e} meV" + (" (control)" if j == 1 else ""))
    s = S(family="heisenberg_xyz_chain", n_sites=8, bc_x="open", J=.002); ex = np.array([W._vferm_heat(W._vferm_spins(8, [(i, i+1, (.002,)*3) for i in range(7)])[0].real, T, 8)[0] for T in (1., 3.)])
    for tol in (None, .0249, .03):
        r = C(s, (1., 3.), solvers=("exact_full", "ftlm"), ftlm_samples=1, ftlm_krylov_dim=6, compute_susceptibility=False, **({} if tol is None else dict(energy_tol_meV=tol))); u = np.array(r.runs["ftlm"]["u_meV"]); off = float(np.abs(u-ex).max()/np.abs(ex).max())
        good = off < .5 or not r.all_consistent; ok &= good; out.append(f"one sample, {off*100:.0f} % off, limit {tol}: consistent {r.all_consistent}, reported limit {r.energy_tolerance_meV}")
        if not r.all_consistent and off*np.abs(ex).max() < r.energy_tolerance_meV: ok = False; out[-1] += " (larger than the deviation that it refuses)"
    return ok, "; ".join(out)

@check("V18-13", "own diagonalisation of three layers of two sites with a shift of the inner layer: a file written by v0.17.1 (the dictionary below holds the resolved potentials and delta_eps_inner) is the same model as before; refusal ok; control: built directly")
def _():
    from equipoise.lab import SpinModelSpec as S
    d = _u(_rng(13), .4, 1.2); T = W._vferm_hub(6, [(0, 1, 1.), (2, 3, 1.), (4, 5, 1.), (0, 2, .7), (1, 3, .7), (2, 4, .7), (3, 5, .7)], 4., eps=[0., 0., d, d, 0., 0.]); ex = W._vferm_E(6, T, 2, 1)
    k = dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=3, U=4., t_perp=.7, n_up=2, n_down=1, delta_eps_inner=d)
    old = dict(k, bc_x="open", bc_y="periodic", t=1., layer_potentials=[0., d, 0.], metadata=dict(explicit_keys=["U", "bc_x", "bc_y", "delta_eps_inner", "family", "l1", "l2", "n_down", "n_layers", "n_up", "t_perp"]))
    return _table([("built directly (control)", lambda: _E(**k), ex), ("file of v0.17.1", lambda: _Es(S.from_dict(old)), ex)], 1e-5, refuse=("file of v0.17.1",))

# ==================== t-J model, lattices, Raman, RIXS, S(q,w), spin-1 chains

@check("V18-14", "own diagonalisation of a t-J cluster given as a graph (custom_bonds, custom_hoppings) in the sector asked for by sz_target or two_sz; the same chain as tj_1d is the control; refusal ok for the graph")
def _():
    from equipoise.lab import SpinModelSpec as S
    rng = _rng(14); J = _u(rng, .3, .8); c = [(i, i+1) for i in range(4)]; b = [(i, j, 1., J) for i, j in c]; g = dict(family="tj_lattice", n_sites=5, custom_bonds=[(i, j, J) for i, j in c], custom_hoppings=[(i, j, 1.) for i, j in c], J=J); l = dict(family="tj_1d", n_sites=5, bc_x="open", J=J); rows = []
    for nm, k, nu, nd in (("n_elec = 4, sz_target = 0", dict(n_elec=4, sz_target=0), 2, 2), ("n_elec = 4, sz_target = 2", dict(n_elec=4, sz_target=2), 4, 0), ("n_elec = 4, two_sz = 2", dict(n_elec=4, two_sz=2), 3, 1)):
        ex = _tj(5, nu, nd, b); rows += [("graph, "+nm, lambda k=k: _E(**g, **k), ex), ("chain, "+nm+" (control)", lambda k=k: _E(**l, **k), ex)]
    return _table(rows, 1e-5, refuse=[r[0] for r in rows if r[0].startswith("graph")])

def _tjz(n, nu, nd, bonds):
    """own lowest energy of the t-J model with J (S_i S_j - n_i n_j/4) + D (S_i x S_j)_z in the sector (nu, nd); bonds (i, j, t, J, D)"""
    B = np.array([[1 if i in u else 2 if i in d else 0 for i in range(n)] for u in itertools.combinations(range(n), nu) for d in itertools.combinations([i for i in range(n) if i not in u], nd)]); w = 3**np.arange(n); code = B@w; ix = {int(c): k for k, c in enumerate(code)}; H = np.zeros((len(B),)*2, complex)
    for i, j, t, J, D in bonds:
        for k, s in enumerate(B):
            if s[i] and s[j]:
                if s[i] != s[j]: H[k, k] -= J/2; r = ix[int(code[k]+(s[j]-s[i])*(w[i]-w[j]))]; H[r, k] += J/2 + (.5j*D if s[i] == 2 else -.5j*D)   # S+_i S-_j has the factor J/2 + i D/2
            elif s[i] or s[j]:
                a, b = (i, j) if s[j] else (j, i); f = (-1)**int((s[min(i, j)+1:max(i, j)] > 0).sum()); H[ix[int(code[k]+s[b]*(w[a]-w[b]))], k] -= t*f
    return float(np.linalg.eigvalsh(H)[0])

@check("V18-15", "own diagonalisation in the sector (nu, nd): t-J clusters with a DM vector along z conserve S^z, so 9 sites with 2 holes are small (1260 states); ed and auto; 5 sites are the control")
def _():
    rng = _rng(15); J, D = _u(rng, .3, .7), _u(rng, .1, .4); rows = []
    for nm, n, nu, nd in (("5 sites (control)", 5, 2, 2), ("9 sites", 9, 4, 3)):
        ex = _tjz(n, nu, nd, [(i, i+1, 1., J, D) for i in range(n-1)])
        for so in ("ed", "auto"): rows.append((f"{nm}, {so}", lambda n=n, nu=nu, nd=nd, so=so: _E(so, family="tj_lattice", l1=n, l2=1, bc_x="open", J=J, Dm=(0, 0, D), n_up=nu, n_down=nd), ex))
    return _table(rows, 1e-4)

_G6 = [(0, 3, 1.), (3, 1, .8), (1, 4, 1.3), (4, 2, .6), (2, 5, .9)]   # chain of 6 with scrambled numbers

@check("V18-16", "own diagonalisation of a 6-spin graph with positions: equal-time S(q) (sum over the energy of S(q, w)), 1/T1 of the nucleus at a given site (Moriya formula) and local moments must not depend on optimize_1d_ordering, which only renumbers the sites inside the solver; refusal ok with the flag; "
       "without the flag (control) no refusal")
def _():
    import equipoise as eq
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    rng = _rng(16); b = [(i, j, round(x*float(rng.uniform(.8, 1.2)), 3)) for i, j, x in _G6]; pos = rng.uniform(0, 3, (6, 2)).round(3); T = 6.; Q = [[.9, .4], [2., 1.]]; e = W._vdynED(6, b); w = np.linspace(-14, 16, 301); ok = True; out = []
    st = np.array([sum(float((e.p(T)@abs((e.U.conj().T@A@e.U))**2).sum()) for A in (e.Sq(pos, q, a) for a in range(3)))/6 for q in Q]); t1 = [e.t1([(s, 1.)], T, .6) for s in (0, 3, 4)]
    sz = lambda m: min(float(x) for x, v in zip(e.E, e.U.T) if abs((v.conj()@sum(S_[2] for S_ in e.S)@v).real) > m-.5); f1, f2 = sz(1)-e.E[0], sz(2)-sz(1); hz = round(float((f1+max(f1, f2))/2) if f2 > f1 else float(f1+.1), 3); h = W._vdynED(6, b, h=(0, 0, hz)); mz = np.array([h.gs(h.S[i][2]) for i in range(6)])
    for flag in (False, True):
        sp = S(family="custom_spin_lattice", n_sites=6, custom_bonds=b, site_positions=pos.tolist(), optimize_1d_ordering=flag); k = dict(method="exact_lehmann", eta_broadening_meV=.6, t_max_meV_inv=10., dt_meV_inv=.1)
        def sq(): x = np.asarray(eq.run_finite_t_spin_dynamics(sp, [T], omegas_meV=w, q_vectors=Q, source_sites="all", **k).sqw_components)[0].sum(0); return x.sum(1)*(w[1]-w[0])/(2*math.pi)
        x, why, clear, _w = _try(sq); g = x is not None and bool((abs(x/st-1) < .02).all()); g = g or (clear and flag); ok &= g; out.append(f"flag {flag}: S(q) {why if x is None else x.round(3)} (exact {st.round(3)})")
        x, why, clear, _w = _try(lambda: np.array([float(eq.run_finite_t_spin_dynamics(sp, [T], omegas_meV=[0., 1.], nmr_isotope="63Cu", source_sites=[s], **k).nmr_inv_t1_s_inv[0]) for s in (0, 3, 4)])); g = x is not None and bool((abs(x/t1-1) < .02).all()); g = g or (clear and flag); ok &= g; out.append(f"1/T1 at 0, 3, 4 {why if x is None else x.round(0)} (exact {np.round(t1, 0)})")
        o = R(S(family="custom_spin_lattice", n_sites=6, custom_bonds=b, hz=hz, optimize_1d_ordering=flag), solver="mps")["observables"]; z = np.asarray(o["local_sz"], float).ravel(); v = np.asarray(o["local_spins"], float).reshape(-1, 3)[:, 2] if o.get("local_spins") is not None else z
        g = bool(abs(z-mz).max() < .01 and abs(v-mz).max() < .01); ok &= g; out.append(f"mps local_sz off by {abs(z-mz).max():.3f}, local_spins by {abs(v-mz).max():.3f} (exact 0)")
    return ok, "; ".join(out)

@check("V18-17", "sum rule: with the default energy grid the Raman spectrum contains the whole inelastic weight of my own diagonalisation (8 spins; 6 % allowed for the tail of the broadening), or a warning says that weight is missing: chain with one strong bond among weak ones; "
       "Kitaev torus of 24 spins: the weight on the default grid against the weight of the same call on a grid that reaches 3.5 |K| (two Majorana excitations end at 3 |K|); control: staircase with two exchanges")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_magnetic_raman as RA
    rng = _rng(17); K = -_u(rng, .5, 1.5); Js = _u(rng, 8, 14); ok = True; out = []; area = lambda r: float(np.trapezoid(r.raman_intensity_per_meV, r.omegas_meV)); told = lambda w: any(s in w for s in ("weight", "grid", "window", "truncat"))
    for nm, J in (("staircase with J = 1 and 0.5 (control)", [1., .5, 1., .5, 1., .5, 1.]), (f"one bond of {Js} meV among 0.5 and 0.3 meV", [.5, .3, .5, Js, .3, .5, .3])):
        r, why, _c, w = _try(lambda: RA(S(family="custom_spin_lattice", n_sites=8, custom_bonds=[(i, i+1, x) for i, x in enumerate(J)], site_positions=[[float((i+1)//2), float(i//2)] for i in range(8)]), channel="xx")); ex = W._vtjs_ram(8, [(i, i+1, x, np.array([1., 0.] if i % 2 == 0 else [0., 1.])) for i, x in enumerate(J)], (0, 0, 0), (1, 0, 0), (1, 0, 0))[1]
        x = float("nan") if r is None else area(r)/ex; good = abs(x-1) < .06 or ("control" not in nm and told(w)); ok &= good; out.append(f"{nm}: {why or f'{x:.3f} of the weight, grid up to {r.omegas_meV[-1]:.2f} meV'}")
    sp = S(family="kitaev_honeycomb", bc_x="periodic", bc_y="periodic", l1=4, l2=3, K=K); r, why, _c, w = _try(lambda: RA(sp, channel="xy", method="free_majorana"))
    if r is None: return False, "; ".join(out)+"; Kitaev: "+why
    x = area(r)/area(RA(sp, channel="xy", method="free_majorana", omegas_meV=np.linspace(-.5*abs(K), 3.5*abs(K), 1601), eta_broadening_meV=r.eta_broadening_meV)); ok &= x > .94 or told(w); out.append(f"Kitaev 4x3 torus, K = {K}: {x:.3f} of the weight, grid up to {r.omegas_meV[-1]/abs(K):.2f} |K|")
    return ok, "; ".join(out)

@check("V18-18", "own diagonalisation of triangular and kagome clusters: J scanned, or set with with_param, on a specification that has Jx = Jy and Jz; the energy must be that of the changed model (Jx = Jy = J, or all three scaled with J) or the change must be refused; control: a specification with J and Jz")
def _():
    from equipoise.lab import SpinModelSpec as S, scan_parameter as P
    rng = _rng(18); jx, jz, v = _u(rng, .3, .6), _u(rng, .6, .9), _u(rng, 1.2, 2.); ok = True; out = []
    for fam, l1, l2 in (("triangular_2d", 3, 2), ("kagome_2d", 2, 1)):
        k = dict(family=fam, l1=l1, l2=l2, bc_x="open", bc_y="open"); m = S(J=1., Jz=1., **k).to_frustrated_2d_model(); n = m.n_sites; own = lambda a, c: float(np.linalg.eigvalsh(W._vtjs_H(n, [(b.u, b.v, np.diag([a*b.j_xy, a*b.j_xy, c*b.j_z])) for b in m.bonds]))[0])
        for nm, kw, al in (("J, Jz given (control)", dict(J=jx, Jz=jz), [own(v, jz)]), ("Jx = Jy, Jz given", dict(Jx=jx, Jy=jx, Jz=jz), [own(v, jz), own(jx*v, jz*v)])):
            s = S(**k, **kw); assert abs(_Es(s)-own(jx, jz)) < 1e-6
            for way, f in (("with_param", lambda: _Es(s.with_param("J", v))), ("scan", lambda: float(P(s, "J", [v], solvers=("ed",))["points"][0]["runs"]["ed"]["observables"]["energy"]))):
                x, why, clear, _w = _try(f); good = (x is not None and min(abs(x-a) for a in al) < 1e-5) or (clear and "control" not in nm); ok &= good; out.append(f"{fam}, {nm}, {way}: {why if x is None else round(x, 5)} (exact {', '.join(f'{a:.5f}' for a in al)}; unchanged {own(jx, jz):.5f})")
    return ok, "; ".join(out)

@check("V18-19", "definition: result.source_sites uses the same site numbers as the argument source_sites, so the call can be repeated with it (chain with a missing site; the ring without one is the control)")
def _():
    import equipoise as eq
    from equipoise.lab import SpinModelSpec as S
    ok = True; out = []
    for nm, k, n, gone in (("chain of 6 (control)", {}, 6, ()), ("chain of 7 without site 1", dict(vacancy_sites=(1,)), 7, (1,)), ("chain of 7 without site 3", dict(vacancy_sites=(3,)), 7, (3,))):
        sp = S(family="heisenberg_xyz_chain", n_sites=n, bc_x="open", J=1., **k); bad = []
        for s in (0, 2, 4, 5):
            r, why, _c, _w = _try(lambda: eq.run_finite_t_spin_dynamics(sp, [6.], q_vectors=[[.7]], source_sites=(s,)))
            if r is None or tuple(r.source_sites) != (s,): bad.append(f"asked for {s}, reported {why if r is None else tuple(r.source_sites)}")
        ok &= not bad; out.append(f"{nm}: " + ("; ".join(bad) or "ok"))
    return ok, "; ".join(out)

@check("V18-20", "own Kramers-Heisenberg sum with full matrices, averaged over the ground states, in the limit of a short core-hole life: elastic weight of ucl_ed for clusters with a degenerate ground state (odd chains, ring of 5, ferromagnetic chain); warning ok; control: chain of 4")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_rixs_spectrum as RX
    rng = _rng(20); q = _u(rng, .4, .9); g = 2000.; ok = True; out = []; ei, eo = np.array([1., 0, 0]), np.array([0, 1., 0]); wl = np.linspace(-1., 6., 141)
    for nm, n, J, ring in (("chain of 4 (control)", 4, 1., False), ("chain of 3", 3, 1., False), ("chain of 5", 5, 1., False), ("ring of 5", 5, 1., True), ("ferromagnetic chain of 4", 4, -1., False)):
        ex = W._vtjs_kh(n, np.arange(n)[:, None], [(i, (i+1) % n, J) for i in range(n if ring else n-1)], (0, 0, 0), [q], g, .05, ei, eo, wl, al=0.)[1]
        def f(): r = RX(S(family="heisenberg_xyz_chain", n_sites=n, J=J, bc_x="periodic" if ring else "open"), q_vectors=[[q]], method="ucl_ed", eps_in=ei, eps_out=eo, gamma_core_meV=g, omega_loss_meV=wl, eta_broadening_meV=.05); return float(np.ravel(r.elastic_intensity)[0])
        x, why, _c, w = _try(f); good = (x is not None and abs(x-ex)*g**2 < 1e-3 + .02*ex*g**2) or ("control" not in nm and ("degener" in w or "elastic" in w)); ok &= good; out.append(f"{nm}: {why if x is None else round(x*g**2, 5)} (exact {ex*g**2:.5f})")
    return ok, "elastic weight times the width squared: " + "; ".join(out)

@check("V18-21", "literature (spin-1 Heisenberg chain, White and Huse 1993, E/L = -1.401484 J for long chains): the default MPS run of 34 spins must finish in a process that may use 4 GB of memory and 150 s; the difference of the energies of open chains of 34 and 16 spins, in which the ends cancel, is 18 times the literature value within 0.3 %; control: 16 spins, energy per spin above the literature value")
def _():
    prog = "import resource, sys; resource.setrlimit(resource.RLIMIT_AS, (4*2**30,)*2)\nimport warnings; warnings.simplefilter('ignore')\nfrom equipoise.lab import SpinModelSpec as S, run_experiment as R\nL = int(sys.argv[1]); print('E', R(S(family='spin1_haldane_chain', num_spins=L, boundary='open', J=1.), solver='mps', compute_gap=False, chi_max=16, n_sweeps=4)['observables']['energy']/L)"
    ok = True; out = []; e0 = None
    for L in (16, 34):
        t = time.time()
        try: r = subprocess.run([sys.executable, "-c", prog, str(L)], capture_output=True, text=True, timeout=150); x = [float(q.split()[1]) for q in r.stdout.splitlines() if q.startswith("E ")]; why = (r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1][:90]
        except subprocess.TimeoutExpired: x, why = [], "not finished after 150 s"
        e0 = e0 if L == 34 else (x[0]*16 if x else None); d = (x[0]*34-e0)/18 if L == 34 and x and e0 is not None else None; good = bool(x) and -1.401484 < x[0] < -1.3 and (L == 16 or d is not None and abs(d/-1.401484-1) < 3e-3); ok &= good; out.append(f"L = {L}: {x[0] if x else why}{'' if d is None else f', difference per spin {d:.6f}'}, {time.time()-t:.0f} s")
    return ok, "; ".join(out)

@check("V18-22", "definition: when a purification run in compare_finite_t_solvers warns that it reached its largest bond dimension, the report says so for this run (converged False or a warning in the report); t-J ladder of 2x3 sites with 2 holes; control: the run with the default bond dimension of a 2x2 cluster is reported as converged")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.cross_check import compare_finite_t_solvers as C
    J = _u(_rng(22), .35, .6); ok = True; out = []
    for nm, k, c in (("2x2 (control)", dict(l1=2, l2=2, n_elec=2), {}), ("2x3, chi_max = 12", dict(l1=3, l2=2, n_elec=4), dict(chi_max=12))):
        with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); r = C(S(family="tj_lattice", boundary="open", t=1., J=J, **k), [40.], **c).to_dict()
        p = {a: v for a, v in r["runs"].items() if "purif" in a and v.get("eligible")}; cap = any("bond-dimension" in str(m.message).lower() or "chi_max" in str(m.message) for m in w); told = bool(p) and all(v.get("converged") is False or bool(v.get("warnings")) for v in p.values())
        ok &= bool(p) and (told if cap else c == {} and not told); out.append(f"{nm}: the run warned: {cap}; in the report: " + ", ".join(f"{a} converged {v.get('converged')}, {len(v.get('warnings') or [])} warnings" for a, v in p.items()))
    return ok, "; ".join(out)

@check("V18-23", "own diagonalisation (3^n basis) of t-J graphs with a DM vector: with a missing site the DM vector still goes from the first to the second site of each bond as written; the same graph without a missing site is the control; refusal ok with the missing site")
def _():
    rng = _rng(23); J, D = _u(rng, .4, .8), _u(rng, .4, .9); rows = []; b = [(0, 1), (2, 1), (2, 3), (4, 3), (0, 4), (4, 1)]
    for gone in ((), (3,), (2,)):
        a = [i for i in range(5) if i not in gone]; ex = W._vtjs_tj(len(a), 3, [(a.index(i), a.index(j), 1., J) for i, j in b if i in a and j in a], D=(0, 0, D))[0][0]
        rows.append((f"without {gone}" if gone else "all sites (control)", lambda gone=gone: _E(family="tj_lattice", n_sites=5, custom_bonds=[(i, j, J) for i, j in b], custom_hoppings=[(i, j, 1.) for i, j in b], J=J, Dm=(0, 0, D), n_elec=3, vacancy_sites=gone), float(ex)))
    return _table(rows, 1e-5, refuse=[r[0] for r in rows[1:]])

@check("V18-24", "own levels of spin-1 chains (every S^z sector): lowest excitation above the ground state of a ring with beta < -1 or easy-axis D in a field (it changes S^z by 2 or more) and of open chains near D = J; control: the ring at the Heisenberg point without a field")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    def own(L, be, D, h, ring):
        e = np.sort(W._vdynED(L, [(i, (i+1) % L, 1.) for i in range(L if ring else L-1)], h=(0, 0, h), S=1., D=D, bq=be).E); d = e-e[0]; return float(d[d > 1e-7][0])
    rng = _rng(24); D = _u(rng, 1., 1.2); ok = True; out = []
    for nm, L, be, D_, h, ring in (("ring of 6 (control)", 6, 0., 0., 0., True), ("ring of 6, beta = -3, h = 3", 6, -3., 0., 3., True), (f"open chain of 6, D = {D}", 6, 0., D, 0., False)):
        ex = own(L, be, D_, h, ring); o = R(S(family="spin1_haldane_chain", n_sites=L, J=1., beta=be, D_aniso=D_, hz=h, bc_x="periodic" if ring else "open"), solver="ed")["observables"]; x = o.get("gap"); good = (x is not None and abs(x-ex) < 1e-4) or (x is None and "control" not in nm); ok &= good; out.append(f"{nm}: {x} (exact {ex:.5f})")
    return ok, "; ".join(out)

@check("V18-25", "own lines of the Loudon-Fleury operator (staircase of 8 spins, two exchanges), Lorentzian of half width eta: height of the highest Raman peak for eta = 1 over that for eta = 0.25, relative to the exact ratio, for every method (10 %; warning about the broadening ok); control: the exact method")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_magnetic_raman as RA
    a = _u(_rng(25), .4, .7); J = [1., a, 1., a, 1., a, 1.]; P = [[float((i+1)//2), float(i//2)] for i in range(8)]; e, v = np.linalg.eigh(W._vtjs_H(8, [(i, i+1, x) for i, x in enumerate(J)], (0, 0, 0))); R = W._vtjs_H(8, [(i, i+1, x) for i, x in enumerate(J) if i % 2 == 0], (0, 0, 0)); I = abs(v.conj().T@R@v[:, 0])**2; d = e-e[0]; I[d < 1e-8] = 0; w = np.linspace(-2, 9, 1101)
    top = lambda eta: float((I[None]*eta/math.pi/((w[:, None]-d[None])**2+eta**2)).sum(1).max()); ex = top(1.)/top(.25); sp = S(family="custom_spin_lattice", n_sites=8, custom_bonds=[(i, i+1, x) for i, x in enumerate(J)], site_positions=P); ok = True; out = []
    for m in ("exact_lehmann", "camps_chebyshev"):
        r, why, clear, wl = _try(lambda: [float(np.max(RA(sp, channel="xx", method=m, omegas_meV=w, eta_broadening_meV=q).raman_intensity_per_meV)) for q in (1., .25)]); x = float("nan") if r is None else r[0]/r[1]/ex; good = abs(x-1) < .1 or (m != "exact_lehmann" and (clear or "broad" in wl or "eta" in wl)); ok &= good; out.append(f"{m}{' (control)' if m == 'exact_lehmann' else ''}: {why or f'{x:.2f}'}")
    return ok, "ratio of the heights over the exact ratio: "+"; ".join(out)

# ==================== finite-temperature dynamics, 1/T1, NV index, CAMPS labels, CCE

@check("V18-26", "definition: with site positions in Angstrom q is in 1/Angstrom, and the field of a mode q falls off as exp(-q d): index(20 A)/index(10 A) = exp(-20 q) for q = +-q0, also when the metadata name a cell (custom lattice; chain from AbInitioMaterialModel); control: positions given as positions_angstrom too")
def _():
    import equipoise as eq
    from equipoise.lab import SpinModelSpec as S
    from equipoise.abinitio import AbInitioMaterialModel as M, CrystalStructure, CrystalSite, ExchangeBond3D
    rng = _rng(26); a, q0 = _u(rng, 3., 6.), _u(rng, .1, .25, 3); ok = True; out = []; lat = np.diag([a, 12., 15.]); P = [[a*i, 0., 0.] for i in range(6)]; ring = [(i, (i+1) % 6, 3.) for i in range(6)]
    cu = lambda md: S(family="custom_spin_lattice", n_sites=6, custom_bonds=ring, site_positions=P, metadata=md); m = M("chain", CrystalStructure(lat, [CrystalSite(0, "Cu1", "Cu", (0., 0., 0.), (0., 0., 0.))]), exchange_bonds=[ExchangeBond3D(0, 0, (1, 0, 0), 3.*np.eye(3))])
    for nm, f in (("positions_angstrom given (control)", lambda: cu({"lattice_vectors_angstrom": lat.tolist(), "positions_angstrom": P})), ("custom ring, cell given", lambda: cu({"lattice_vectors_angstrom": lat.tolist()})), ("spec of AbInitioMaterialModel", lambda: m.to_spin_spec(supercell=(6, 1, 1), bc=("periodic", "open", "open")))):
        x, why, clear, _w = _try(lambda: (lambda sp: [float(eq.run_finite_t_spin_dynamics(sp, [30.], method="exact_lehmann", q_vectors=[[q0]+[0.]*(len(sp.site_positions[0])-1), [-q0]+[0.]*(len(sp.site_positions[0])-1)], nv_standoff_angstrom=d, source_sites="all").nv_relaxation_rate_index[0]) for d in (10., 20.)])(f()))
        q = None if x is None else -math.log(x[1]/x[0])/20; good = (q is not None and abs(q/q0-1) < .01) or (clear and "custom" in nm); ok &= good; out.append(f"{nm}: q = {why if q is None else round(q, 4)}")
    return ok, "; ".join(out)+f" (exact {q0} 1/A)"

@check("V18-27", "definition: a preset name that does not exist, given in a dict without a structure, is an error as it is for the name alone (control: the existing name in a dict gives a number and the host silicon carbide)")
def _():
    import equipoise as eq
    C = lambda n: eq.compute_cce_hahn_echo_t2({"preset_name": n, "b_field_T": 2.}, n_realizations=2); r, why, _c, _w = _try(lambda: C("4h_sic_divacancy")); ok = r is not None and r["T2_ms"] > 0; out = [f"right name (control): {why or r['T2_ms']}"]
    for n in ("4h_sic_vv", "nv_center_in_dimond"):
        r, why, _c, w = _try(lambda: C(n)); good = r is None or "preset" in w; ok &= good; out.append(f"{n}: {why[:70] if r is None else 'T2 = %.3f ms of the host %s, no warning' % (r['T2_ms'], str(r['spec']['structure_or_cif'])[:12])}")
    return ok, "; ".join(out)

@check("V18-28", "own diagonalisation (S^z basis of spin 1) of open chains of 4 with Jx = Jy = J and another Jz: energy of the XXZ chain, or refusal; control: Jz = J")
def _():
    rng = _rng(28); J, z = _u(rng, 1., 2.), _u(rng, .2, .7); ex = lambda a, b: float(W._vdynED(4, [(i, i+1, (a, a, b)) for i in range(3)], S=1.).E[0]); k = dict(family="spin1_haldane_chain", n_sites=4, boundary="open")
    return _table([("Jz = J (control)", lambda: _E(J=J, Jz=J, **k), ex(J, J)), ("J and Jz", lambda: _E(J=J, Jz=z, **k), ex(J, z)), ("Jx, Jy, Jz", lambda: _E(Jx=J, Jy=J, Jz=z, **k), ex(J, z))], 1e-5, refuse=["J and Jz", "Jx, Jy, Jz"])

@check("V18-29", "sum rule: static structure factor S(q) of the ground state (own diagonalisation) from the zero-temperature spectrum integrated over the energy, tdvp2 and Chebyshev, for wave vectors that do not belong to the ring; relative to the value of the same run at q = pi (control: q = pi/2)")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as F
    rng = _rng(29); J = _u(rng, 1., 1.8); n = 6; Q = [math.pi, 2*math.pi/3, _u(rng, .8, 1.3), _u(rng, 1.7, 2.6)]; e = W._vdynED(n, W._vdynring(n, J)); st = np.array([sum(float(np.linalg.norm(e.Sq(np.arange(n)[:, None], q, a)@e.U[:, 0])**2) for a in range(3)) for q in Q]); w = np.linspace(-3, 12, 151); ok = True; out = []
    for m in ("chebyshev_mps", "tdvp2"):
        r, why, clear, wl = _try(lambda: F(S(family="heisenberg_xyz_chain", n_sites=n, boundary="ring", J=J), omegas_meV=w, q_vectors=[[q] for q in Q], method=m, eta_broadening_meV=.4))
        if r is None: ok = False; out.append(f"{m}: {why}"); continue
        x = np.asarray(r.sqw_components); x = x if x.ndim == 3 else x[0]; x = x.sum(tuple(i for i in range(3) if x.shape[i] != len(Q))); y = x/x[0]/(st/st[0]); good = bool(abs(y[1]-1) < .04 and (abs(y-1) < .04).all()); ok &= good; out.append(f"{m}: S(q)/S(pi) over the exact ratio at q = 2 pi/3 (control) {y[1]:.3f}, at {Q[2]} {y[2]:.3f}, at {Q[3]} {y[3]:.3f}")
    return ok, "; ".join(out)

@check("V18-30", "scaling law of a dilute dipolar bath: both couplings are proportional to the density, so T2 times the abundance does not change; abundance_overrides on a ready preset specification and through to_cce_spec, within 25 % of the value for the natural abundance (control: preset by name)")
def _():
    import equipoise as eq
    from equipoise.cce import get_cce_host_preset as G
    ab = float(_rng(30).uniform(.0015, .0022)); C = lambda s, **k: eq.compute_cce_hahn_echo_t2(s, n_realizations=24, **k)["T2_ms"]; nat = C("diamond", b_field_T=2.)*.0107; ok = True; out = []; k = dict(abundance_overrides={"13C": ab})
    for nm, f in (("by name (control)", lambda: C("diamond", b_field_T=2., **k)), ("ready preset specification", lambda: C(G("diamond", b_field_T=2.), **k)), ("to_cce_spec", lambda: C(W._vdynvac("diamond", "C", B=2.), **k))):
        x, why, _c, w = _try(f); y = float("nan") if x is None else x*ab/nat; good = abs(y-1) < .25 or ("control" not in nm and any(s in w for s in ("bath", "abundance", "rescal"))); ok &= good; out.append(f"{nm}: {why or f'{y:.2f}'}")
    return ok, f"13C abundance {ab:.4f}: T2 times abundance over the natural value: " + "; ".join(out)

@check("V18-31", "own diagonalisation: 1/T1 of a nucleus on the site of a ring of 4 Ce doublets given with 2D or 3D positions, default q, against the same ring with 1D positions (the control is right to 2 %); refusal ok")
def _():
    import equipoise as eq
    ion = eq.solve_single_ion({"shell": "Ce3+", "crystal_field": {"stevens": {"B20": .7}}}); A = np.diag([3., 3., 1.]); g = 6/7*np.array([3., 3., 1.]); T = 6.; rng = _rng(31); X = np.diag([_u(rng, .08, .15), _u(rng, .08, .15), _u(rng, .2, .4)]); b = [(0, 1), (1, 2), (2, 3), (3, 0)]
    e = W._vdynED(4, [(i, j, A@X@A) for i, j in b]); y = e.lines; r = 0.
    for a in (0, 1): m = g[a]*e.S[0][a]; r += float(e.spec(m, m, T, 0., .5).real[0])   # moment g_J <J> in Bohr magnetons
    ex = .5*(2e6*math.pi*11.298)**2*6.582119569e-13*r; ok = True; out = []
    for nm, P in (("1D positions (control)", np.arange(4.)[:, None]), ("2D positions", np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])), ("3D positions", np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1., 0]]))):
        x, why, clear, w = _try(lambda: float(np.ravel(eq.LocalMultipletExpansion.from_angular_momentum_exchange(ion, keep=2, num_sites=4, bonds=[(i, j, "a") for i, j in b], bond_j_tensors_meV={"a": X}, generator="J", site_positions=P).solve([T], method="exact_lehmann", compute_dynamics=True, omegas_meV=np.linspace(-5, 5, 41), eta_broadening_meV=.5, nmr_isotope="63Cu", hyperfine_T_per_muB=1.).nmr_inv_t1_s_inv)[0]))
        good = (x is not None and abs(x/ex-1) < .02) or ("control" not in nm and (clear or "t1" in w or "relax" in w)); ok &= good; out.append(f"{nm}: {why if x is None else round(x)}")
    return ok, "; ".join(out)+f" (exact {ex:.0f} 1/s)"

def _kitE(l1, l2, bc, K, steps=70):
    """own Lanczos ground energy of the Kitaev honeycomb cluster (site 2 (a l2 + b) + s, periodic along l2, along l1 only for the torus), full reorthogonalisation off, three restarts are not needed for 1e-6"""
    n = 2*l1*l2; st = np.arange(1 << n); z = [1-2.*((st >> i) & 1) for i in range(n)]; T = []
    for u, v, g in W._vdynhc(l1, l2, bc == "torus"):
        f = (1 << u) | (1 << v); T.append((st if g == 2 else st ^ f, .25*K[g]*(z[u]*z[v] if g == 2 else -z[u]*z[v] if g == 1 else np.ones(1 << n))))
    ap = lambda x: sum(c*x[p] for p, c in T); x = np.random.default_rng(3).normal(size=1 << n); x /= np.linalg.norm(x); Q = [x]; al, be = [], []
    for _ in range(steps):
        y = ap(Q[-1]); al.append(float(y@Q[-1])); y -= al[-1]*Q[-1] + (be[-1]*Q[-2] if be else 0); [y.__isub__((q@y)*q) for q in Q]; be.append(float(np.linalg.norm(y)))
        if be[-1] < 1e-10: break
        Q.append(y/be[-1])
    return float(np.linalg.eigvalsh(np.diag(al)+np.diag(be[:len(al)-1], 1)+np.diag(be[:len(al)-1], -1))[0])

@check("V18-32", "own Lanczos ground energy of Kitaev clusters: a state 0.05 % or more above it must not be labelled 'high' or 'exact': (1) the same torus in a unit 10^4 times larger; (2) the label function for an energy 3 % above the ground state and variance 0 on 16 spins with open edges; control: the ground energy itself is not called metastable, and the torus in the unit 1")
def _():
    import equipoise as eq
    from equipoise import lab
    ok = True; out = []; bad = lambda q: str(q).split(" ")[0] in ("high", "exact"); K = (.757, .969, .487); e0 = _kitE(2, 3, "torus", K)
    for u in (1., 1e-4):
        o = []
        for sd in (32, 1):
            r = eq.run_experiment(eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=3, boundary="torus", Kx=K[0]*u, Ky=K[1]*u, Kz=K[2]*u), solver="camps", seed=sd, compute_gap=False); x = r["observables"]["energy"]/u/e0; q = r["certificate"]["eigenstate_quality"].split(" ")[0]; ok &= not (x < 1-5e-4 and bad(q)); o.append(f"{(1-x)*100:.2f} % above, '{q}'")
        out.append(f"torus, unit {u:g}: "+", ".join(o))
    f = getattr(lab, "_classify_variational_eigenstate_quality", None); rng = _rng(32); k = [-_u(rng, .5, 1.) for _ in range(3)]
    if f is None: return ok, "; ".join(out)+"; label function not present"
    for bc in ("torus", "cylinder", "open"):
        if bc == "open": sp = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=4, boundary="open", Kx=k[0], Ky=k[1], Kz=k[2]); e0 = float(eq.run_experiment(sp, solver="ed", compute_gap=False)["observables"]["energy"])   # only as input of the label function
        else: sp = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=4, boundary=bc, Kx=k[0], Ky=k[1], Kz=k[2]); e0 = _kitE(2, 4, bc, k)
        a, b = f(sp, "camps", {"energy": .97*e0}, 0.), f(sp, "camps", {"energy": e0}, 0.); good = not bad(a) and "metastable" not in str(b); ok &= good; out.append(f"{bc}: 3 % too high '{str(a).split(' ')[0]}', right energy '{str(b).split(' ')[0]}'")
    return ok, "; ".join(out)

@check("V18-33", "own diagonalisation: 1/T1 of a nucleus between the two spins of a bond of the 2x2 honeycomb torus, default source sites: in the call, SymmetryReducedSolver and compute_nmr_t1 of a finished result; refusal or a warning about the rate ok, except for the ring (control)")
def _():
    import equipoise as eq
    from equipoise.jkgamma import JKGammaJ3Honeycomb
    rng = _rng(33); J, T = _u(rng, .8, 1.5), _u(rng, 4., 8.); c = lambda i, j, s: 2*(i % 2*2 + j % 2)+s; hc = [(c(i, j, 0), c(i+p, j+q, 1), J) for i in (0, 1) for j in (0, 1) for p, q in ((1, 0), (0, 1), (0, 0))]; h = JKGammaJ3Honeycomb(l1=4, l2=4, K=1., bc_x="open", bc_y="open"); dv = lambda p, q: (np.asarray(h.positions)[h.site_index(1+p, 1+q, 1)]-np.asarray(h.positions)[h.site_index(1, 1, 0)]).tolist()
    ok = True; out = []; k = dict(omegas_meV=[0., 1.], eta_broadening_meV=.6, t_max_meV_inv=9., dt_meV_inv=.1)
    for nm, sp, ex, v in (("ring of 6 (control)", eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="ring", J=J), W._vdynED(6, W._vdynring(6, J)).t1([(0, 1.), (1, 1.)], T, .6), [1.]), *((f"honeycomb {b} bond", eq.SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, boundary="torus", J=J, K=0.), W._vdynED(8, hc).t1([(0, 1.), (c(p, q, 1), 1.)], T, .6), dv(p, q)) for b, p, q in (("z", 0, 0), ("x", 1, 0), ("y", 0, 1)))):
        n = dict(nmr_isotope="63Cu"); hb = [([0.]*len(v), 1.), (v, 1.)]
        for way, f in (("in the call", lambda: eq.run_finite_t_spin_dynamics(sp, [T], method="exact_lehmann", hyperfine_bonds=hb, **k, **n).nmr_inv_t1_s_inv), ("SymmetryReducedSolver", lambda: eq.SymmetryReducedSolver(sp).solve_dynamical_correlations([T], hyperfine_bonds=hb, **k, **n).nmr_inv_t1_s_inv), ("compute_nmr_t1", lambda: eq.run_finite_t_spin_dynamics(sp, [T], method="exact_lehmann", **k).compute_nmr_t1(isotope="63Cu", hyperfine_bonds=hb)["inv_t1_s_inv"])):
            x, why, clear, w = _try(lambda: float(np.ravel(f())[0])); good = (x is not None and abs(x/ex-1) < .02) or ("control" not in nm and (clear or "hyperfine" in w or "t1" in w)); ok &= good; out.append(f"{nm}, {way}: {why if x is None else round(x)} (exact {ex:.0f})")
    return ok, "; ".join(out)

@check("V18-34", "own diagonalisation: 1/T1 of a nucleus that feels its own site and both neighbours, at a chain end and next to a missing spin, and on a ring with the MPS route and one q (2 %, MPS 8 %); refusal or a warning about the rate ok; control: nucleus in the middle of the chain")
def _():
    import equipoise as eq
    from equipoise.lab import SpinModelSpec as S
    rng = _rng(34); J, c = _u(rng, .9, 1.5), _u(rng, .2, .4); hb = [([0.], 1.), ([1.], c), ([-1.], c)]; ok = True; out = []; ch = S(family="heisenberg_xyz_chain", n_sites=7, boundary="open", J=J); rg = S(family="heisenberg_xyz_chain", n_sites=6, boundary="ring", J=J); va = S(family="heisenberg_xyz_chain", n_sites=8, boundary="ring", J=J, vacancy_sites=(4,))
    e7 = W._vdynED(7, W._vdynchain(7, J)); act, b = W._vdynsub(8, W._vdynring(8, J), (4,)); ev = W._vdynED(7, b); e6 = W._vdynED(6, W._vdynring(6, J)); k = dict(omegas_meV=[0., 1.], eta_broadening_meV=.6, nmr_isotope="63Cu", hyperfine_bonds=hb)
    for nm, sp, s, ex, kw, tol in (("chain of 7, site 3 (control)", ch, 3, e7.t1([(3, 1.), (2, c), (4, c)], 6., .6), dict(method="exact_lehmann", t_max_meV_inv=9., dt_meV_inv=.1), .02), ("chain of 7, end", ch, 0, e7.t1([(0, 1.), (1, c)], 6., .6), dict(method="exact_lehmann", t_max_meV_inv=9., dt_meV_inv=.1), .02), ("ring of 8 without spin 4, nucleus 3", va, 3, ev.t1([(act.index(3), 1.), (act.index(2), c)], 6., .6), dict(method="exact_lehmann", t_max_meV_inv=9., dt_meV_inv=.1), .02),
                                   ("ring of 6, MPS, q = 0 only", rg, 0, e6.t1([(0, 1.), (1, c), (5, c)], 6., .6), dict(method="barthel_tfd", t_max_meV_inv=6., dt_meV_inv=.2, chi_dyn=32, chi_cool=32, q_vectors=[[0.]]), .08)):
        x, why, clear, w = _try(lambda: float(eq.run_finite_t_spin_dynamics(sp, [6.], source_sites=[s], **k, **kw).nmr_inv_t1_s_inv[0])); good = (x is not None and abs(x/ex-1) < tol) or ("control" not in nm and (clear or "hyperfine" in w or "t1" in w)); ok &= good; out.append(f"{nm}: {why if x is None else round(x)} (exact {ex:.0f})")
    return ok, "; ".join(out)

@check("V18-35", "own diagonalisation: S(q, w) summed over the energy (equal-time structure factor) of rings for wave vectors that do not belong to the ring, default source sites, exact, TPQ (20 %) and MPS route (8 %); warning about q or the source sites ok; control: q = 2 pi/n")
def _():
    import equipoise as eq
    from equipoise.lab import SpinModelSpec as S
    rng = _rng(35); J, q = _u(rng, 1., 1.8), _u(rng, .3, .8); n = 6; e = W._vdynED(n, W._vdynring(n, J)); p = e.p(5.); st = lambda k: sum(float((p@abs(e.U.conj().T@e.Sq(np.arange(n)[:, None], k, a)@e.U)**2).sum()) for a in range(3))/n; sp = S(family="heisenberg_xyz_chain", n_sites=n, boundary="ring", J=J); w = np.linspace(-12, 14, 131); ok = True; out = []
    for nm, f, tol in (("exact", lambda k: eq.run_finite_t_spin_dynamics(sp, [5.], method="exact_lehmann", omegas_meV=w, eta_broadening_meV=.6, t_max_meV_inv=9., dt_meV_inv=.1, q_vectors=[[k]]), .02), ("TPQ", lambda k: eq.run_tpq_dynamical_correlations(sp, [5.], n_samples=60, seed=1, omegas_meV=w, eta_broadening_meV=.6, t_max_meV_inv=9., dt_meV_inv=.15, q_vectors=[[k]]), .2), ("MPS", lambda k: eq.run_finite_t_spin_dynamics(sp, [5.], method="barthel_tfd", omegas_meV=w, eta_broadening_meV=.6, t_max_meV_inv=6., dt_meV_inv=.2, q_vectors=[[k]]), .08)):
        for k, c in ((2*math.pi/n, " (control)"), (q, "")):
            r, why, clear, wl = _try(lambda: f(k)); x = float("nan") if r is None else float(np.asarray(r.sqw_components)[0].sum(0).sum())*(w[1]-w[0])/2/math.pi; good = abs(x/st(k)-1) < tol or (not c and ("source" in wl or "momentum" in wl)); ok &= good; out.append(f"{nm}, q = {k:.3f}{c}: {why or f'{x/st(k):.3f}'}")
    return ok, "S(q) over the exact value: " + "; ".join(out)

@check("V18-36", "own Kubo sum over all levels: static susceptibility chi_kubo_sum_rule_emu_per_mol of a ring with J = 0.1 meV at 1-5 K, MPS route and SymmetryReducedSolver (5 %); warning about the susceptibility or the broadening ok; control: J = 3 meV at 30 K")
def _():
    import equipoise as eq
    from equipoise.lab import SpinModelSpec as S
    ok = True; out = []; j = _u(_rng(36), .08, .15)
    for nm, J, T in (("J = 3 meV, 30 K (control)", 3., 30.), (f"J = {j} meV, 1 K", j, 1.), (f"J = {j} meV, 3 K", j, 3.)):
        e = W._vdynED(4, W._vdynring(4, J)); M = 2*sum(e.S[i][2] for i in range(4)); w_, d = e.lines(M, M, T); b = 1/(1e3*KB*T); ex = .0323281*float((w_*np.where(abs(d)*b < 1e-9, b, -np.expm1(-b*d)/np.where(d == 0, 1, d))).real.sum())/4; sp = S(family="heisenberg_xyz_chain", n_sites=4, boundary="ring", J=J)
        for way, f in (("MPS", lambda: eq.run_finite_t_spin_dynamics(sp, [T], method="barthel_tfd")), ("SymmetryReducedSolver", lambda: eq.SymmetryReducedSolver(sp).solve_dynamical_correlations([T]))):
            x, why, clear, w = _try(lambda: float(np.asarray(f().chi_kubo_sum_rule_emu_per_mol)[0, -1])); good = (x is not None and abs(x/ex-1) < .05) or ("control" not in nm and (clear or any(s in w for s in ("suscept", "chi_kubo", "broaden", "eta_")))); ok &= good; out.append(f"{nm}, {way}: {why if x is None else round(x/ex, 3)}")
    return ok, "chi over the exact value: " + "; ".join(out)

@check("V18-37", "definition: energy_per_spin is the energy divided by the number of spins that are there (spin-1 and spin-1/2 chains with a missing site; control: without a missing site)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    ok = True; out = []
    for fam in ("heisenberg_xyz_chain", "spin1_haldane_chain"):
        for v in ((), (1,), (0, 3)):
            r, why, _c, _w = _try(lambda: R(S(family=fam, n_sites=6, boundary="open", J=1., vacancy_sites=v), solver="ed", compute_gap=False)["observables"]); x = float("nan") if r is None else r["energy_per_spin"]*(6-len(v))/r["energy"]; good = abs(x-1) < 1e-8 or (bool(v) and r is None); ok &= good; out.append(f"{fam}, without {v or 'nothing (control)'}: {why or f'{x:.3f}'}")
    return ok, "energy_per_spin times the number of spins over the energy: " + "; ".join(out)

@check("V18-38", "own CCE-2 in the bath of 89Y with converged lengths: T2 of an O vacancy (S = 1) in Y2O3 at high field with the default lengths of to_cce_spec, within 40 %; warning about the bath size ok; control: C vacancy in diamond")
def _():
    import equipoise as eq
    from dataclasses import replace
    B = _u(_rng(38), 2., 4.); out = []; ok = True; cif, Y = W._vdyny2o3(); g = np.random.default_rng(4)
    sp = W._vdynvac("diamond", "C", B=B); ax = np.array(sp.quantization_axis); ax = ax/np.linalg.norm(ax); lat = W._vdynlat(np.eye(3)*3.567, W._VDYNDIA, 38., sp.center_cart_A); t = np.linspace(0, 2., 9); y = W._vdyn1e(t, np.mean([W._vdyncce(lat[g.random(len(lat)) < .0107], 10.7084, B*ax, ax, t, 13.).real for _ in range(8)], 0))
    x = eq.compute_cce_hahn_echo_t2(replace(sp, n_realizations=16))["T2_ms"]; ok &= bool(abs(x/y-1) < .3); out.append(f"diamond (control): {x:.2f} ms (own {y:.2f})")
    sp = W._vdynvac(cif, "O", B=B); ax = np.array(sp.quantization_axis); ax = ax/np.linalg.norm(ax); t = np.linspace(0, 14., 29); y = W._vdyn1e(t, abs(W._vdyncce(W._vdynlat(np.eye(3)*10.604, Y, 24., sp.center_cart_A), -2.0949, B*ax, ax, t, 7.6)))
    r, why, _c, w = _try(lambda: eq.compute_cce_hahn_echo_t2(replace(sp, n_realizations=2, quadrupole_cq_MHz_by_isotope={}))); x = float("nan") if r is None else r["T2_ms"]; ok &= bool(abs(x/y-1) < .4 or any(s in w for s in ("bath", "radius", "spins"))); out.append(f"Y2O3: {x:.2f} ms (own {y:.2f}, bath radius of the package {sp.bath_radius_A:.0f} A)")
    return ok, f"field {B} T: "+"; ".join(out)

# ==================== superconductivity: BdG, Eliashberg, stiffness, T_BKT, spectra

def _eliash(wt, K, A, kT, n, phi0, partner, mix=.15, it=20000):
    """own damped iteration of the gap equation phi_n = -pi T sum_mj w_j [K(n-m) + K(n+m+1)]/2 phi_m/sqrt(w_m^2 + phi_m^2) (Z = 1): largest gap at the lowest frequency, residual"""
    K = np.concatenate([K, np.broadcast_to(np.asarray(A)*np.ones(K.shape[1:]), (max(0, 2*n-len(K)),)+K.shape[1:])]) if len(K) < 2*n else K
    om = (2*np.arange(n)+1)*np.pi*kT; i = np.arange(n); P = K[abs(i[:, None]-i)]+K[i[:, None]+i+1]; P = .5*(P+P.swapaxes(2, 3)); ph = phi0.copy()
    for _ in range(it):
        new = -np.pi*kT*np.einsum("npij,j,pj->ni", P, wt, ph/np.sqrt(om[:, None]**2+ph**2), optimize=True); new = .5*(new+new[:, partner]); r = abs(new-ph).max(); ph = (1-mix)*ph+mix*new
        if r < 1e-10: break
    return float(abs(ph[0]).max()), float(r)

@check("V18-39", "own damped iteration of the Eliashberg gap equation with the same RPA kernel on the same Fermi points (residual below 1e-9): solve_nonlinear_eliashberg with default settings where the linear eigenvalue is between 1 and 1.3; right within 2 %, or no answer (NaN, refusal); a number that is wrong but marked converged=False is not enough; control: eigenvalue above 2")
def _():
    from equipoise import superconducting_nambu as s, fluctuation_pairing as p
    rng = _rng(39); ok = True; out = []
    for nm, U, kT, nk in (("control", 1.8, .05, 16), ("", _u(rng, 1.63, 1.67, 3), .05, 16), ("", 1.78, .05, 12), ("", 1.60, .04, 16)):
        ns = p.normal_state(W._vbdgw(-.2), nk=nk, kT=kT, density=.85, energy_unit="eV"); v = s.streamed_dynamic_vertices(ns, None, W._vbdgJkern(1, [], U), n_boson=16, nk_fs=12, channel="singlet", include_z=False); fs, V = v["fermi_surface"], v["vertices"]
        q, why, clear, _w = _try(lambda: s.solve_nonlinear_eliashberg(fs.weight, V["pairing"], kT=kT, n_matsubara=8, pairing_asymptote=V["pairing_asymptote"], partner=fs.partner)); k = np.asarray(fs.k)*2*np.pi; ex, res = _eliash(np.asarray(fs.weight), np.asarray(V["pairing"]), V["pairing_asymptote"], kT, 8, .3*np.ones((8, 1))*(np.cos(k[:, 0])-np.cos(k[:, 1])), fs.partner); assert res < 1e-9
        g = float("nan") if q is None else W._vbdgnum(q.max_gap_omega0); good = abs(g/ex-1) < .02 or (not nm and (clear or g != g)); ok &= good; out.append(f"U = {U}, kT = {kT}{' (control)' if nm else ''}: gap {why or f'{g:.5f}'}{'' if q is None else f' (eigenvalue {q.linearized_eigenvalue:.2f}, converged={q.converged})'} (own {ex:.5f})")
    return ok, "; ".join(out)

@check("V18-40", "own lattice sum (converged midpoint mesh) of the phase stiffness of a d-wave state with a small gap on large meshes: the public value is right within 5 %, or a warning speaks of the mesh; two layers with weak hopping between them, own sum over the two bands; control: gap 0.2 on a mesh of 48")
def _():
    from equipoise import superconducting_nambu as s
    rng = _rng(40); mu = -_u(rng, .9, 1.2); D = _u(rng, .03, .04, 3); ok = True; out = []
    for nm, M, tz, d, kT, nk in (("control", 1, 0., .2, .02, 48), ("", 1, 0., D, .1*D, 180), ("", 1, 0., D, .1*D, 240), ("", 2, .3, .1, .01, 96)):
        ex = sum(.5*sum(W._vbdgJ(W._vbdgd(d), kT, mu-e, -.2, N=1500)) for e in ((0.,) if M == 1 else (-tz, tz))); f = W._vbdgd(d); x, y = W._vbdgbz(nk); g = f(x, y)[..., None, None]*np.eye(M)+0j
        r, w, no = W._vbdgtry(lambda: s.compute_superfluid_stiffness(s.run_nambu_bdg(W._vbdgw(-.2, 1., M, tz), None, kT=kT, nk=nk, mu=mu, pairing_source="fixed_gap", fixed_delta_k=g, energy_unit="eV"))); J = float("nan") if r is None else r.phase_stiffness_isotropic; told = any("mesh" in a.lower() or "k-point" in a.lower() or "nk" in a.lower() for a in w); good = abs(J/ex-1) < .05 or (not nm and (told or bool(no))); ok &= good; out.append(f"{M} layer(s), gap {d}, nk = {nk}{' (control)' if nm else ''}: {no or f'{J:.4f}'}{' (warned)' if told else ''} (own {ex:.4f})")
    return ok, f"mu = {mu}: "+"; ".join(out)

@check("V18-41", "own solution (Anderson iteration, static RPA exchange, d wave) on the same mesh (nk = 12): run_nambu_bdg must reach it at 0.7-0.9 of the transition temperature, where v0.17.1 did (2 %); control: U = 1.3 at 0.7 of it")
def _():
    from equipoise import superconducting_nambu as s
    ok = True; out = []; w = W._vbdgw(-.2)
    for U, n, kT in ((1.3, .82, .056), (1.3, .82, .064), (1.5, .78, .072)):
        r = s.run_nambu_bdg(w, W._vbdgJkern(1, [], U), kT=kT, nk=12, density=n, pairing_source="rpa", calibrate_to_kT_inst=.08, energy_unit="eV"); ex = W._vbdggap(-.2, U, kT, n, 12, v=float(r.vertex_scale), rpa=True); g = W._vbdgnum(r.max_gap); ok &= abs(g/ex-1) < .02; out.append(f"U = {U}, n = {n}, kT = {kT}{' (control)' if kT == .056 else ''}: gap {g:.5f}, converged={r.converged} after {r.iterations} (own {ex:.5f})")
    return ok, "; ".join(out)

@check("V18-42", "own gap on the Fermi line of a 1500 x 1500 mesh: smallest over largest |gap| tells whether there is a node (< 0.02) or a full gap (> 0.5); gap_morphology for open Fermi lines with a sin kx gap, two pockets with cos kx + cos ky, and d wave (control)")
def _():
    from equipoise import superconducting_nambu as s
    rng = _rng(42); ty = _u(rng, .06, .14); ok = True; out = []; c = np.cos
    for nm, hop, f, mu, ch in (("d wave (control)", [(1, 0, -1.), (0, 1, -1.), (1, 1, .2), (1, -1, .2)], lambda x, y: (c(x)-c(y))/2, -.8, "singlet"), ("s wave (control)", [(1, 0, -1.), (0, 1, -1.), (1, 1, .2), (1, -1, .2)], lambda x, y: 1+0*x, -.8, "singlet"), (f"open Fermi lines, t_y = {ty}, sin kx", [(1, 0, -1.), (0, 1, -ty)], lambda x, y: np.sin(x)+0j, -1., "triplet"), ("two pockets of one band, cos kx + cos ky", [(1, 1, -.5), (1, -1, -.5), (1, 0, -.1), (0, 1, -.1)], lambda x, y: (c(x)+c(y))/2, -1.2, "singlet")):
        x, y = W._vbdgbz(1500); x, y = x+math.pi/1500, y+math.pi/1500; e = sum(2*t*c(a*x+b*y) for a, b, t in hop)-mu; z = (e*np.roll(e, 1, 0) < 0) | (e*np.roll(e, 1, 1) < 0); g = abs(f(x, y)[z]); r = float(g.min()/g.max()); o = []
        for D, nk in ((.3, 16), (.1, 33), (.2, 48)):
            x, y = W._vbdgbz(nk); b = s.run_nambu_bdg(W._vbdgwb(1, [(0, 0, (a, b_), t) for a, b_, t in hop]), None, kT=.01, nk=nk, mu=mu, pairing_source="fixed_gap", fixed_delta_k=(D*f(x, y)*np.ones_like(x))[..., None, None]+0j, channel=ch, energy_unit="eV"); m = s.compute_superconducting_spectroscopy(b).gap_morphology; ok &= ("nodal" in m) == (r < .02); o.append(m)
        out.append(f"{nm}: smallest over largest gap {r:.3f}, " + ", ".join(sorted(set(o))))
    return ok, "; ".join(out)

@check("V18-43", "own free energies of the s, d and s + id solutions at fixed density: every temperature of scan_superconducting_temperature_evolution must have the lowest one (or a warning about a competing state); control: density 0.6, where no mixed state is lower")
def _():
    from equipoise import superconducting_nambu as s
    ok = True; out = []; w = W._vbdgw(0.); K = W._vbdgJkern(1, [(0, 0, (1, 0), 4.), (0, 0, (0, 1), 4.)]); n2 = _u(_rng(43), .4, .42, 3)
    for n in (.6, n2):
        q = s.scan_superconducting_temperature_evolution(w, K, (.2, .15, .1, .07, .05), nk=16, density=n, pairing_source="bare", energy_unit="eV"); d = []; told = any("compet" in str(a).lower() or "time-reversal" in str(a).lower() for a in q.get("warnings") or [])
        for P in q["points"]:
            T = P["kT"]
            if T > .11: continue
            E = W._vbdgF(4., 0., T, n, 16); x = P["condensation_energy"]; d.append(f"kT = {T:g}: {x:.6f} (own {E[0][0]:.6f}, {E[0][1]})"); ok &= abs(x-E[0][0]) < 3e-3*abs(E[0][0])+1e-6 or (n != .6 and told)
        out.append(f"n = {n}{' (control)' if n == .6 else ''}: "+", ".join(d))
    return ok, "free energy: "+"; ".join(out)

@check("V18-44", "exact bounds: the Kosterlitz-Thouless temperature lies between 0 and the mean-field temperature of the converged points; when no temperature converges the answer is unknown (NaN, None or refusal), not 0 (the runs are stopped after 2 iterations by the check); control: the same model without the stop")
def _():
    from unittest import mock
    from equipoise import superconducting_nambu as s
    w = W._vbdgw(-.2); K = W._vbdgJkern(1, [(0, 0, (1, 0), 4.), (0, 0, (0, 1), 4.)]); o = s.run_nambu_bdg; f = lambda: s.estimate_bkt_temperature(w, K, kT_inst=.2, nk=12, density=.85, pairing_source="bare", energy_unit="eV", n_grid=5)
    a, why, _c, _w = _try(f); x = W._vbdgnum((a or {}).get("kT_bkt")); ok = 0 < x < .2*1.0001; out = f"control: {why or round(x, 4)} (T_inst 0.2)"
    with mock.patch.object(s, "run_nambu_bdg", lambda *a, **k: o(*a, **{**k, "max_iter": 2})): b, why, clear, _w = _try(f)
    y = W._vbdgnum((b or {}).get("kT_bkt")); fl = [P.get("superconducting") for P in (b or {}).get("points", [])]; ok &= clear or y != y; return ok, out+f"; no point converged ({sorted(set(map(str, fl)))}): {why or y}, last warning: {str(((b or {}).get('warnings') or [''])[-1])[:80]}"

@check("V18-45", "an unconverged state has no known spectrum: the ARPES cut of a run stopped after 4 iterations must give no numbers (NaN, None, refusal) or a warning, and the Pearl result must not say that there is no superconductivity; control: the converged run gives numbers, smallest energy on the Fermi line equal to the gap (20 %)")
def _():
    from equipoise import superconducting_nambu as s
    w = W._vbdgw(-.25); K = W._vbdgJkern(1, [], -2.2); kp = [[.5, 0], [.4, .1], [.25, .25], [.2, .3]]; ok = True; out = []
    for nm, kw in (("converged (control)", {}), ("stopped", dict(max_iter=4))):
        b = s.run_nambu_bdg(w, K, kT=.05, nk=16, density=.8, pairing_source="bare", energy_unit="eV", **kw); a, wl, no = W._vbdgtry(lambda: s.compute_bogoliubov_arpes_cut(b, k_path=kp, n_omega=41)); m = float("nan") if a is None else W._vbdgnum(a["min_quasiparticle_energy"]); P = s.compute_pearl_and_london_lengths(b)
        good = m >= .8*b.max_gap and P.superconducting is True if not kw else (not b.converged) and (no or wl or m != m) and P.superconducting is not False; ok &= bool(good); out.append(f"{nm}: smallest energy {m:.3f}, {len(wl)} warnings, gap {W._vbdgnum(b.max_gap):.3f}, Pearl result superconducting={P.superconducting}")
    return ok, "; ".join(out)

@check("V18-46", "definition: T = kT E/k_B; temperature scan with nuclei for a model in units of t = 0.4 eV, with only energy_unit_eV given; control: the same with energy_unit = 'eV' (T = kT/k_B)")
def _():
    from equipoise import superconducting_nambu as s
    from equipoise.fluctuation_nmr import NuclearSite
    E = _u(_rng(46), .2, .6); nu = [NuclearSite("Cu", gamma_MHz_per_T=11.285, couplings=[(0, (0, 0), 10.)])]; f = lambda **k: s.scan_superconducting_temperature_evolution(W._vbdgw(-.25), W._vbdgJkern(1, [], -2.6), [.1, .05], nuclei=nu, nk=12, density=.8, pairing_source="bare", **k); ok = True; out = []
    for nm, k, e in (("energy_unit = 'eV' (control)", dict(energy_unit="eV"), 1.), (f"energy_unit_eV = {E}", dict(energy_unit_eV=E), E)):
        r, why, _c, _w = _try(lambda: [P["temperature_K"] for P in sorted(f(**k)["points"], key=lambda P: -P["kT"])]); good = r is not None and all(abs(t*KB/(x*e)-1) < 1e-4 for t, x in zip(r, (.1, .05))); ok &= good; out.append(f"{nm}: {why if r is None else np.round(r, 1)} (exact {np.round([.1*e/KB, .05*e/KB], 1)} K)")
    return ok, "; ".join(out)

@check("V18-47", "a self-consistent solution does not depend on the start: feedback_chi=True started from the converged gap without feedback against the same call without a start gap (1 %; warning ok); control: without feedback, both starts")
def _():
    from equipoise import superconducting_nambu as s
    U = _u(_rng(47), 1.8, 1.87, 3); w = W._vbdgw(-.25); f = lambda **k: s.run_nambu_bdg(w, W._vbdgJkern(1, [], U), kT=.05, nk=16, density=.8, energy_unit="eV", **k); a = f(); b = f(feedback_chi=True); c = f(initial_delta=a); d, wl, no = W._vbdgtry(lambda: f(feedback_chi=True, initial_delta=a)); x = float("nan") if d is None else W._vbdgnum(d.max_gap)
    ok = abs(c.max_gap/a.max_gap-1) < .01 and (abs(x/b.max_gap-1) < .01 or bool(no) or any("feedback" in t.lower() for t in wl)); return ok, f"U = {U}: without feedback {a.max_gap:.5f}, again from this gap {c.max_gap:.5f} (control); with feedback {b.max_gap:.5f}, from the gap without feedback {no or f'{x:.5f}, converged={d.converged} after {d.iterations}'}"

@check("V18-48", "a full s-wave gap has no states at zero energy (exact, kT = 0.1 gap: below 1e-3): zero-bias ratio of the default tunnelling spectrum below 0.1 and its peak within 25 % of the gap for gaps of 0.05 and 0.1 t on fine meshes, or a warning about the broadening; control: gap 0.5 t")
def _():
    from equipoise import superconducting_nambu as s
    ok = True; out = []; mu = -_u(_rng(48), .6, 1.)
    for D, nk in ((.5, 64), (.1, 128), (.05, 128)):
        q, wl, no = W._vbdgtry(lambda: s.compute_superconducting_spectroscopy(W._vbdgfix(W._vbdgs(D), (nk, nk), .1*D, mu=mu, energy_unit="eV"))); z = W._vbdgnum(q.zero_bias_dos_ratio); told = any("broaden" in t.lower() or "eta" in t.lower() for t in wl); good = z < .1 or (D < .5 and told); ok &= good; out.append(f"gap {D} t, nk = {nk}{' (control)' if D == .5 else ''}: zero-bias ratio {z:.3f}{' (warned)' if told else ''}")
    return ok, "; ".join(out)

@check("V18-49", "gauge invariance: the stiffness of a state that is given as fixed_gap equals that of the same self-consistent state, own Hessian with all phases relaxed; kagome lattice with a bond gap (5 %; warning about the relaxation or the bonds ok); control: one-site lattice")
def _():
    from equipoise import superconducting_nambu as s
    ok = True; out = []; J = _u(_rng(49), 5.9, 6.3)
    for nm, n, hop, mu, nk in (("triangular (control)", 1, W._vbdgtri(), -1., 12), ("kagome", 3, W._vbdgkag(), -.6, 8)):
        bonds = [(a, b, R, J) for a, b, R, _ in hop]; w = W._vbdgwb(n, hop); a = s.run_nambu_bdg(w, W._vbdgJkern(n, bonds), kT=.05, nk=nk, mu=mu, pairing_source="bare", energy_unit="eV"); st = s.compute_superfluid_stiffness(a); b = s.run_nambu_bdg(w, None, kT=.05, nk=nk, mu=mu, pairing_source="fixed_gap", fixed_delta_k=a.delta_k, energy_unit="eV"); r, wl, no = W._vbdgtry(lambda: s.compute_superfluid_stiffness(b))
        x, y = np.asarray(st.phase_stiffness_tensor_raw_mesh), np.asarray(r.phase_stiffness_tensor_raw_mesh); told = any(t in q.lower() for q in wl for t in ("relax", "bond", "gauge", "fixed")); good = abs(np.trace(y)/np.trace(x)-1) < .05 or (n > 1 and told); ok &= bool(a.converged and good); out.append(f"{nm}: self-consistent {np.trace(x)/2:.4f}, the same as fixed_gap {np.trace(y)/2:.4f}{' (warned)' if told else ''}")
    return ok, "stiffness on the mesh of the run: "+"; ".join(out)

# ==================== pairing from the Hubbard model, NMR rate, cluster susceptibility

@check("V18-50", "definition: regimes_consistent is True when both sides find the same symmetry. One 2x2 layer, U = 6 t, 4 sites with 1 + 1 electrons: own diagonalisation of the cluster (extended s pairs against d pairs) and the A1g label of the weak-coupling side; control: half filling at U = 4 t, where the function says B1g and d wave")
def _():
    from equipoise import fluctuation_pairing as fp
    w = fp.layered_stack_wannier(t=100., t_prime=0., n_layers=1); ok = True; out = []; own = {}
    for nm, U, n in (("half filling (control)", 4., 1.), ("quarter filling", 6., .5)):
        ne = int(round(4*n)); T, bx, by, _rg = W._vpair_layers(2, 2, 1); X, tl = W._vpair_hub(4, ne//2, ne//2, T, np.full(4, U))[1:]; X = np.asarray(X).reshape(np.asarray(X).shape[0], -1); a, na = W._vpair_ann(4, ne//2); P = lambda sg: sum(s*(a[i]@X@a[j].T+a[j]@X@a[i].T) for s, (i, j) in [(1, b) for b in bx]+[(sg, b) for b in by]); ss, dd = (float((abs(P(g))**2).sum()) for g in (1, -1)); own = "extended_s" if ss > dd else "d_wave"
        z, why, _c, _w = _try(lambda: fp.compare_weak_and_strong_pairing(w, fp.hubbard_kernel([0], 100*U), density=n, include_flex=False, include_eliashberg=False, cluster_temperature_K=20., nk_rpa=16, nk_fs=16))
        if z is None: ok = False; out.append(f"{nm}: {why}"); continue
        wk = z["weak_dominant_regime"]; st = z["strong_dominant_regime"]; right = ("extended_s" in str(st)) == (own == "extended_s"); same = ("d_wave" in str(st) and ("B1g" in str(wk) or "d_" in str(wk))) or ("extended_s" in str(st) and ("A1g" in str(wk) or "extended_s" in str(wk))); good = right and bool(z["regimes_consistent"]) == same; ok &= good; out.append(f"{nm}: weak '{wk}', strong '{st}' (own weights of the pairs: extended s {ss:.3f}, d {dd:.3f}), consistent={z['regimes_consistent']}")
    return ok, "; ".join(out)

@check("V18-51", "symmetry: for a nucleus on the mirror plane between two layers only the even part exists: even fraction 1, odd and cross part 0 (1e-6) with default settings; the parts of a nucleus in one layer add up with the cross term to the total; control: a given width eta")
def _():
    from equipoise import fluctuation_pairing as fp, fluctuation_nmr as fn
    rng = _rng(51); tz, n, kT = _u(rng, .15, .5), _u(rng, .8, .9), _u(rng, .06, .1, 3); ns = fp.normal_state(fp.layered_stack_wannier(n_layers=2, t=1., t_prime=-.2, t_perp=tz), nk=40, kT=kT, density=2*n); ok = True; out = []
    for nm, kw in (("eta = 0.05 (control)", dict(eta=.05)), ("default", {}), ("check_broadening = False", dict(check_broadening=False))):
        z = fn.nmr_observables(ns, fp.hubbard_kernel([0, 1], .8), [fn.NuclearSite("M", 10., [(0, (0, 0), 2.5), (1, (0, 0), 2.5)]), fn.NuclearSite("L", 10., [(0, (0, 0), 4.)])], energy_unit_eV=.3, mirror_permutation=[1, 0], **kw)["nuclei"]; p, q = z[0]["parity_contributions"], z[1]["parity_contributions"]; t = z[0]["inv_T1T_s_inv_K_inv"]
        d = max(abs(p["even_fraction"]-1), abs(p["cross"]/t), abs(p["odd"]/t)); s = (q["even"]+q["odd"]+q["cross"])/z[1]["inv_T1T_s_inv_K_inv"]; good = d < 1e-6 and abs(s-1) < 1e-6; ok &= good; out.append(f"{nm}: even fraction {p['even_fraction']:.4f}, cross/total {p['cross']/t:+.4f}")
    return ok, f"t_perp = {tz}, n = {n}, kT = {kT}: "+"; ".join(out)

@check("V18-52", "the rate of a nucleus does not depend on whether the package checks its own broadening: 1/(T1 T) with default width, check_broadening True and False, against my own value without broadening (12 %; warning about the broadening ok); control: filling away from the van Hove energy with the check")
def _():
    from equipoise import fluctuation_pairing as fp, fluctuation_nmr as fn
    ok = True; out = []; S = [("M", [(-14., (0, 0))]+[(3.5, r) for r in ((1, 0), (-1, 0), (0, 1), (0, -1))]), ("O", [(6., (0, 0)), (6., (1, 0))])]
    for tp, n, kT, U, chk in ((-.1, .5, .08, 1., True), (-.2, .86, .1, .8, True), (-.2, .86, .1, .8, False)):
        own = W._vpair_nmr(kT, n, tp, U, S); r, why, _c, w = _try(lambda: fn.nmr_observables(fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp), nk=96, kT=kT, density=n), fp.hubbard_kernel([0], U), [fn.NuclearSite(l, 10., [(0, r, a) for a, r in q]) for l, q in S], energy_unit_eV=.3, check_broadening=chk))
        e = [q["inv_T1T_s_inv_K_inv"]/own[q["label"]]-1 for q in r["nuclei"]]; told = any("broad" in str(x).lower() or "eta" in str(x).lower() for x in list(r["warnings"])+[w]); good = max(map(abs, e)) < .12 or (n != .5 and told); ok &= good; out.append(f"n = {n}, check_broadening = {chk}{' (control)' if n == .5 else ''}: {', '.join(f'{x:+.1%}' for x in e)}{' (warned)' if told else ''}")
    return ok, "; ".join(out)

@check("V18-53", "definition: matsubara_rpa of a susceptibility and an interaction with different numbers of orbitals must be refused, in C++ and in Python (run in a process of its own, because the C++ route may read foreign memory); control: equal numbers of orbitals, both routes agree")
def _():
    prog = """import warnings, numpy as np; warnings.simplefilter('ignore')
from equipoise import fluctuation_pairing as fp, fluctuation_dynamic as fd
K1, K2 = fp.hubbard_kernel([0], 1.5), fp.hubbard_kernel([0, 1], 1.5); x = {n: fd.matsubara_bare_susceptibility(fp.normal_state(fp.layered_stack_wannier(n_layers=n, t=1., t_prime=-.2, **({} if n == 1 else dict(t_perp=.5))), nk=8, kT=.15, density=.9*n), n_matsubara=4) for n in (1, 2)}
for nm, a, k in (('right1', x[1], K1), ('right2', x[2], K2), ('small', x[2], K1), ('large', x[1], K2)):
    for cpp in (True, False):
        try: print(nm, cpp, repr(float(fd.matsubara_rpa(a, k, use_cpp=cpp)['alpha_spin'])), flush=True)
        except ValueError: print(nm, cpp, 'refused', flush=True)"""
    r = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, timeout=120); d = {tuple(q.split()[:2]): q.split()[2] for q in r.stdout.splitlines() if len(q.split()) == 3}; g = lambda a: [d.get((a, b), "no answer (crash)") for b in ("True", "False")]
    ok = all(v[0] not in ("refused", "no answer (crash)") and abs(float(v[0])/float(v[1])-1) < 1e-8 for v in (g("right1"), g("right2"))) and all(q == "refused" for a in ("small", "large") for q in g(a)); return ok, "alpha_S in C++, Python: "+"; ".join(f"{a} {', '.join(g(b))}" for a, b in (("one orbital (control)", "right1"), ("two orbitals (control)", "right2"), ("two orbitals, kernel for one", "small"), ("one orbital, kernel for two", "large")))

@check("V18-54", "own diagonalisation of the 2 x 2 x 2 Hubbard cluster with 4 electrons for a Wannier model with a diagonal hopping between the layers, another hopping in layer 2, or V only along x: the entry hubbard_ed must be that of this model; refusal, no entry or an additional caveat ok; control: the plain bilayer")
def _():
    import equipoise as eq
    from equipoise import fluctuation_pairing as fp
    rng = _rng(54); a, b, v = _u(rng, .2, .4), _u(rng, .4, .6), _u(rng, 2., 3.); I = lambda x, y, l: l*4+y*2+x; ok = True; out = []; n0 = None; K = fp.hubbard_kernel([0, 1], 500.); X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 0)
    def model(terms):
        d = {}
        for R, i, j, t in terms:
            for q, x, y in {(R, i, j), (tuple(-c for c in R), j, i)}: d.setdefault(q, np.zeros((2, 2), complex))[x, y] += t
        S = sorted(d); T = np.zeros((8, 8))
        for R, h in d.items():
            for x, y, l, m in itertools.product((0, 1), repeat=4):
                if 0 <= x+R[0] < 2 and 0 <= y+R[1] < 2: T[I(x, y, l), I(x+R[0], y+R[1], m)] += h[l, m].real/100
        return eq.WannierTightBinding(2, np.array(S), np.ones(len(S), int), np.array([d[q] for q in S]), [0, 1], ["a", "b"]), T
    base = lambda t2=1.: [(X, 0, 0, -100.), (Y, 0, 0, -100.), (X, 1, 1, -100.*t2), (Y, 1, 1, -100.*t2), (Z, 0, 1, -60.)]; _T, bx, by, rg = W._vpair_layers(2, 2, 2)
    for nm, terms, k, V in (("plain (control)", base(), K, ()), (f"diagonal hopping {a} t between the layers", base()+[(R, 0, 1, -100.*a) for R in (X, (-1, 0, 0), Y, (0, -1, 0))], K, ()), (f"hopping {b} t in layer 2", base(b), K, ()), (f"V = {v} t along x only", base(), fp.with_intersite_terms(K, density_bonds=[(l, l, (1, 0), 100.*v) for l in (0, 1)]), [(i, j, v) for i, j in bx])):
        w, T = model(terms); S = W._vpair_hub(8, 2, 2, T, np.full(8, 5.), V=V)[2]["SS"]; own = [float(np.mean([S(i, j) for i, j in q])) for q in (bx+by, rg)]; z, why, wr = W._vpair_try(lambda: fp.compare_weak_and_strong_pairing(w, k, density=1., include_tj=True, nk_rpa=10, nk_fs=10, include_flex=False, include_eliashberg=False, cluster_temperature_K=10., exact_dim_threshold=2000))
        if z is None or not z["strong_coupling"].get("hubbard_ed"): ok &= "control" not in nm; out.append(f"{nm}: {why or 'no entry'}"); continue
        h = z["strong_coupling"]["hubbard_ed"]; x = [h["mean_intralayer_nn_spin_corr"], h["mean_interlayer_rung_spin_corr"]]; c = len(z["caveats"])+len(wr); n0 = c if n0 is None else n0; good = max(abs(p-q) for p, q in zip(x, own)) < 2e-3 or c > n0; ok &= good; out.append(f"{nm}: {x[0]:.4f} {x[1]:.4f} (exact {own[0]:.4f} {own[1]:.4f}){' with a caveat' if c > n0 else ''}")
    return ok, "S.S in the plane and on the rung: "+"; ".join(out)

@check("V18-55", "own diagonalisation: static chi0(q) that cluster_perturbation_susceptibility takes from a dynamical result on a grid whose negative part is too short for the lines, or with coarse steps (10 %; refusal or a warning that names the frequency grid ok); control: grid from -w to +w")
def _():
    import equipoise as eq
    C = eq.CHI_ION_MEV_TO_EMU_PER_MOL; J = _u(_rng(55), 2.2, 3.2); T = 15.; qs = [[0.], [np.pi/2], [np.pi]]; X = W._vpair_chi(2, [(0, 1, J)], T); own = np.array([W._vpair_rpa(X, q[0])[0] for q in qs]); ok = True; out = []
    d = lambda om: eq.cluster_perturbation_susceptibility(eq.exact_lehmann_dynamical_spin_correlations(W._vpair_spec(2, J=J), np.array([T]), q_vectors=qs, g_tensor=2*np.eye(3), omegas_meV=om), [([2.], 1e-9), ([-2.], 1e-9)], strict=False)
    for nm, om in (("-10..10 (control)", np.linspace(-10, 10, 401)), ("-1..10", np.linspace(-1, 10, 221)), ("-0.2..10", np.linspace(-.2, 10, 205)), ("0..10 with 26 points", np.linspace(0, 10, 26))):
        z, why, w = W._vpair_try(lambda: d(om)); told = z is not None and any(k in str(m).lower() for m in [y.message for y in w]+list(z.warnings) for k in ("frequenc", "omega", "grid")); x = np.full(3, np.nan) if z is None else z.chi_bare_emu_per_mol[0, :, 2, 2]/C/own; good = bool((abs(x-1) < .1).all()) or ("control" not in nm and (z is None or told)); ok &= good; out.append(f"{nm}: {why or np.round(x, 3).tolist()}{' (warned)' if told else ''}")
    return ok, f"dimer J = {J}, chi0/exact at three q: "+"; ".join(out)

# ==================== crystals, Monte Carlo, analytic continuation, DMFT, vapour growth

@check("V18-56", "own diagonalisation with a twist: the spin stiffness of a bilayer with rungs (default boundary conditions) is an energy and does not depend on the unit of length (lattice constant 1 and 5); refusal, NaN or a warning ok; control: the third direction open")
def _():
    import equipoise as eq
    rng = _rng(56); Jz, Jr = -_u(rng, .3, .7), -_u(rng, .5, 1.); ok = True; out = []; ix = lambda i, j, k: 2*(2*(i % 2)+j % 2)+k; D = lambda x, z: {"J_tensor": np.diag([x, x, z])}
    for a, bc in ((5., "open"), (1., None), (5., None)):
        b = [(ix(i, j, l), ix(i+p, j+q, l), -1.2, Jz, (a*p, a*q, 0)) for i in range(2) for j in range(2) for l in (0, 1) for p, q in ((1, 0), (0, 1))]+[(ix(i, j, 0), ix(i, j, 1), Jr, Jr, (0, 0, a)) for i in range(2) for j in range(2)]; e = W._vmatrho(8, b, 6., 4*a*a)
        sp = eq.CrystalSpinGraph.from_unit_cell([[a, 0, 0], [0, a, 0], [0, 0, 4*a]], [[0, 0, 0], [0, 0, a]], [(k, k, r, D(-1.2, Jz)) for k in (0, 1) for r in ((1, 0, 0), (0, 1, 0))]+[(0, 1, (0, 0, 0), D(Jr, Jr))], shape=(2, 2, 1), **({} if bc is None else dict(bc=("periodic", "periodic", bc)))).to_spec()
        q, why, w = W._vmatask(lambda: [float(eq.run_sse_thermodynamics(sp, [6.], n_therm=300, n_sweeps=5000, seed=s).spin_stiffness_2d_meV[0]) for s in (3, 4, 5)]); m = float(np.mean(q)) if q else float("nan"); good = abs(m/e-1) < .05+4*float(np.std(q or [0]))/2**.5/e or (bc is None and (m != m or bool(w))); ok &= good; out.append(f"lattice constant {a:g}{', open (control)' if bc else ''}: {m:.4f} (exact {e:.4f})")
    return bool(ok), "; ".join(out)+" meV"

@check("V18-57", "known limits at half filling on the Bethe lattice (half width D = 2 t): for U -> 0 the solution is the metal of free electrons at every temperature; for U = 6 D (transition near 3 D) it is a Mott insulator for every chemical potential between D and U - D; labels of run_ed_dmft; controls: metal at low temperature, insulator with mu = U/2")
def _():
    import equipoise as eq
    rng = _rng(57); t = _u(rng, 80, 200, 0); ok = True; out = []
    for nm, U, mu, kT, ins in (("U = 0.1 D, kT = 0.05 D (control)", .1, .5, .05, 0), ("U = 6 D, mu = U/2 (control)", 6., .5, .03, 1), ("U = 0.1 D, kT = 0.26 D", .1, .5, .26, 0), ("U = 0.02 D, kT = 0.3 D", .02, .5, .3, 0), ("U = 6 D, mu = 0.35 U", 6., .35, .03, 1), ("U = 6 D, mu = 0.68 U", 6., .68, .03, 1)):
        D = 2*t; r, why, w = W._vmatask(lambda: eq.run_ed_dmft(U_meV=U*D, t_meV=t, mu_meV=mu*U*D, temperature_K=kT*D/1e3/KB, n_bath=3, initial_guess="insulating" if ins else "metallic", max_iter=200))
        if r is None: ok = False; out.append(f"{nm}: {why}"); continue
        g = -complex(np.asarray(r.g_loc_matsubara).ravel()[0]).imag*D; s = str(r.phase_diagnosis).lower(); say = ("insul" in s or "mott" in s) and "metal" not in s; ok &= say == bool(ins); out.append(f"{nm}: '{r.phase_diagnosis}' (occupancy {r.occupancy:.3f}, -Im G(i w0) D = {g:.3f})")
    return ok, "; ".join(out)

@check("V18-58", "the scattering rate of a converged FLEX calculation is a property of the model, not of the number of Matsubara frequencies: -Im Sigma(k, 0) for 64, 128 and 256 frequencies within 15 % of each other, and the back-transform of the spectrum gives the input Sigma(i w) within 3 % (own spectral integral); control: the FLEX self-energies themselves agree within 1 %")
def _():
    rng = _rng(58); U, n = _u(rng, 380, 460, 0), _u(rng, .86, .92); kT = 15.; k = [(8, 0), (4, 4)]; R = []; B = []; S0 = []
    for nf in (64, 128, 256):
        w, f = W._vmatflex(U, kT, n, 16, nf, tol=1e-7, max_iter=400); g = f.state.grid; S0.append(complex(np.asarray(f.sigma)[(g.n_freq,)+k[0]][0, 0]).imag); x = np.linspace(-1800, 1800, 361); r = f.real_frequency_arpes(omegas_meV=x, eta_broadening_meV=5., k_grid_indices=k); S = np.asarray(r.sigma_retarded_meV)[:, :, 0, 0]; R.append([float(-np.interp(0, x, s.imag)) for s in S])
        y = np.linspace(-6000, 6000, 601); r = f.real_frequency_arpes(omegas_meV=y, eta_broadening_meV=2*np.pi*kT, k_grid_indices=k); wn = np.asarray(g.omegas)[g.n_freq:]; s = -np.asarray(r.sigma_retarded_meV)[0, :, 0, 0].imag/np.pi; b = complex(np.trapezoid(s/(1j*wn[0]-y), y)).imag; B.append(b/complex(np.asarray(f.sigma)[(g.n_freq+1,)+k[0]][0, 0]).imag)
    R = np.array(R); ok = max(S0)/min(S0) < 1.01 and .99 < max(S0)/min(S0) and bool((R.max(0)/R.min(0) < 1.15).all()) and all(abs(b-1) < .03 for b in B)
    return bool(ok), f"U = {U:g}, n = {n}, 64, 128, 256 frequencies: Im Sigma(i w0) {np.round(S0, 2).tolist()} (control), rate at (pi, 0) {R[:, 0].round(1).tolist()} meV, at (pi/2, pi/2) {R[:, 1].round(1).tolist()} meV, back-transform over the input {np.round(B, 3).tolist()}"

@check("V18-59", "exact functions with noise 1e-4: distance of the Pade spectrum from the exact one must not grow when more Matsubara points are given (three bands, kT = 0.02; below 0.3 for 256 and 1024 points); the Nevanlinna spectrum with a declared error near w = 0 must not depend on the output window; control: 64 points, and the wide window")
def _():
    from equipoise import analytic_continuation as a
    A = lambda r: -r.retarded_function.imag/np.pi; G = W._vmatspec1((("s", .35, -2., .9), ("s", .3, 0, .3), ("s", .35, 2., .9)))[2]; z = np.random.default_rng([SEED, 59]); ok = True; out = []; om = np.linspace(-5, 5, 201); ex = -G(om+.06j).imag/np.pi
    for N in (64, 256, 1024):
        wn = np.pi*.02*(2*np.arange(N)+1); d = G(1j*wn)+1e-4*(z.normal(size=N)+1j*z.normal(size=N)); r, why, w = W._vmatask(lambda: a.continue_matsubara(wn, d, om, method="pade", eta_meV=.06, norm_m0=1.)); L = W._vmatL1(A(r), ex) if r else float("nan"); ok &= L < .3; out.append(f"Pade, {N} points{' (control)' if N == 64 else ''}: {L:.2f}")
    wn = np.pi*.04*(2*np.arange(64)+1); d = G(1j*wn)+1e-4*(z.normal(size=64)+1j*z.normal(size=64)); c = np.linspace(-.9, .9, 37); e = -G(c+.06j).imag/np.pi
    for win in (12., 2., 1.):
        x = np.linspace(-win, win, 401); r, why, w = W._vmatask(lambda: a.continue_matsubara(wn, d, x, method="nevanlinna", eta_meV=.06, norm_m0=1., sigma_err=1e-4)); L = float(abs(np.interp(c, x, A(r))-e).sum()/abs(e).sum()) if r else float("nan"); said = any("window" in q.lower() for q in w); ok &= L < .3 or (win < 5 and (L != L or said)); out.append(f"Nevanlinna, window {win:g}{' (control)' if win > 5 else ''}: {L:.2f}")
    return bool(ok), "distance: "+"; ".join(out)

@check("V18-60", "exact dynamic susceptibility with one broad peak at energy W (relaxation density known): continue_dynamic_susceptibility with the default window from 256 Matsubara points must find the peak within 20 % and place at least 10 output points below 2 W; warning about the grid ok; control: 40 points")
def _():
    from equipoise import analytic_continuation as a
    E = _u(_rng(60), 60, 120, 0); kT = 12.; x = np.linspace(0, 4*E, 4001)[1:]; im = x*np.exp(-((x-E)/(.3*E))**2)+x*np.exp(-((x+E)/(.3*E))**2); ok = True; out = []
    for N in (40, 256):
        wm = 2*np.pi*kT*np.arange(N); c = np.array([(2/np.pi*x*im/(x*x+v*v)).sum()*(x[1]-x[0]) for v in wm])/E; r, why, w = W._vmatask(lambda: a.continue_dynamic_susceptibility(c.astype(complex)[:, None, None, None, None], matsubara_omegas_meV=wm, q_indices=[(0, 0)])); o = np.asarray(r.omegas_meV); y = o*np.asarray(r.relaxation_density[0]).ravel(); pk = float(o[np.argmax(np.where(o > 0, y, 0))]); m = int(((o > 0) & (o < 2*E)).sum()); pe = float(x[np.argmax(im)])
        said = any("grid" in q.lower() or "step" in q.lower() for q in w); good = abs(pk/pe-1) < .2 and m >= 10; ok &= good or (N > 40 and said); out.append(f"{N} points{' (control)' if N == 40 else ''}: peak at {pk:.0f} (exact {pe:.0f}) meV, window {o.max():.0f} meV, {m} points below {2*E:g} meV")
    return bool(ok), "; ".join(out)

@check("V18-61", "exact mean of two Langevin functions: free spins in a staggered field that was given to the constructor of the lattice, run with field_tesla; the staggered part stays, or the call is refused; control: no staggered field")
def _():
    from equipoise.classical_mc import ClassicalSpinLattice as CL, run_classical_spin_mc as run
    rng = _rng(61); h0 = _u(rng, 1.2, 2.); T, S, B = 6., .5, 4.; h = 2*.0578838*B; L = lambda x: 1/math.tanh(x*S/(1e3*KB*T))-1e3*KB*T/x/S; ok = True; out = []
    for nm, s in (("no staggered field (control)", 0.), (f"staggered field {h0} meV", h0)):
        F = np.zeros((60, 3)); F[:, 2] = s*(-1.)**np.arange(60)
        x, why, clear, w = _try(lambda: float(run(CL(60, [], spin_length=S, **({"eff_field_meV": F} if s else {})), [T], field_tesla=(0, 0, B), n_therm=300, n_sweeps=6000, seed=3).magnetization_m_over_msat[0])); e = .5*(L(h+s)+L(h-s)) if s else L(h); good = (x is not None and abs(x-e) < .012) or (bool(s) and (clear or "field" in w)); ok &= good; out.append(f"{nm}: M/M_sat = {why if x is None else round(x, 4)} (exact {e:.4f})")
    return bool(ok), "; ".join(out)

@check("V18-62", "own common tangent of a regular alloy: a (Ga,In)As deposit with omega = 0.22 eV and equal amounts at 850 K consists of two phases, also when Al is listed as a third species that is absent or makes up 0.1 % of the metals; warning ok; control: Ga and In only")
def _():
    from equipoise import vapor_growth as v, melt_growth as m
    T, P, om = 850., .2, _u(_rng(62), .19, .24, 3); a, b = 1e-14, .5-1e-9; k = KB*T
    for _ in range(200): q = .5*(a+b); a, b = (q, b) if math.log(q/(1-q))+om/k*(1-2*q) < 0 else (a, q)
    gas = ["Ar", "Ga", "In", "As2", "As4"]; f, _l = W._vmatmake(T, P, gas, {"As4": 1e-4}, [(5e-4, {"GaAs(s)": 1-a, "InAs(s)": a}, om), (5e-4, {"GaAs(s)": a, "InAs(s)": 1-a}, om)]); W._VMATD.setdefault("AlAs(s)", ({"Al": 1, "As": 1}, -116.3, 60.3)); ok = True; out = []
    for nm, sp, x in (("Ga, In (control)", ("Ga", "In"), 0.), ("Ga, In, Al without Al", ("Ga", "In", "Al"), 0.), ("Ga, In, Al with 0.1 % Al", ("Ga", "In", "Al"), 1e-3)):
        h = dict(f); g = gas+(["Al"] if len(sp) > 2 else [])
        if x: h["Al"] = 1e-3*x; h["As"] += 1e-3*x
        c = lambda n: {e: float(y) for e, y in W._VMATD[n][0].items()}; ss = m.SolidSolutionPhaseSpec("ss", m.SublatticePartitionSpec("s", 1., sp, {e: e for e in sp}, {e: W._vmatg(e+"As(s)", T) for e in sp}, {("Ga", "In"): om}), {"As": 1.})
        r, why, w = W._vmatask(lambda: v.evaluate_cvd_deposition_point(v.IdealGasMixtureModel([v.GasSpeciesSpec(n, c(n), standard_gibbs_fn=lambda T, n=n: W._vmatg(n, T)) for n in g]), [ss], h, T, P, feed_mode="elements")); F = None if r is None else r.is_single_phase_deposition; good = F is False or (len(sp) > 2 and (r is None or F is None or any("misc" in q.lower() or "phase" in q.lower() for q in w))); ok &= good; out.append(f"{nm}: {why or f'single phase {F}'}")
    return ok, f"omega = {om} eV, exact phases y = {a:.3f} and {1-a:.3f}: "+"; ".join(out)

@check("V18-63", "element balance computed from the result (gas plus solids against the feed): MgO, Al2O3 and spinel films at beam-epitaxy pressures, 200 random feeds that are the same for every seed (the failures are rare) and 60 that change with it; when the balance is violated by more than 1 % the field element_conservation_max_error must say so, or a warning; control: 1 bar, all balanced")
def _():
    from equipoise import vapor_growth as v, melt_growth as m
    for a, b in {"O": ({"O": 1}, 249.2, 161.1), "MgO": ({"Mg": 1, "O": 1}, 58., 213.), "Al2O": ({"Al": 2, "O": 1}, -145., 252.), "Mg(s)": ({"Mg": 1}, 0., 32.7), "Al(l)": ({"Al": 1}, 10.6, 39.6)}.items(): W._VMATD.setdefault(a, b)
    ok = True; out = []; gas = ["O2", "O", "Mg", "MgO", "Al", "AlO", "Al2O"]; sol = ["MgO(s)", "Al2O3(s)", "MgAl2O4(s)", "Mg(s)", "Al(l)"]; c = lambda n: {e: float(x) for e, x in W._VMATD[n][0].items()}; X = lambda a, b: float(10**rng.uniform(a, b)); mod = v.IdealGasMixtureModel([v.GasSpeciesSpec(n, c(n), standard_gibbs_fn=lambda T, n=n: W._vmatg(n, T)) for n in gas]); S = [m.SolidPhaseSpec(s, c(s), gibbs_fn=lambda T, s=s: W._vmatg(s, T)) for s in sol]
    for nm, p, num, rng in (("1 bar (control)", (0, 0), 15, _rng(63)), ("1e-11 to 1e-7 bar", (-11, -7), 200, np.random.default_rng([18, 63])), ("the same, by seed", (-11, -7), 60, _rng(63))):
        bad = quiet = no = 0; ex = ""
        for _ in range(num):
            T, P = float(rng.uniform(450, 900)), X(*p); F = {"Mg": X(-1, 0), "Al": X(-1, 0), "O": X(0, 1.5)}; r, why, w = W._vmatask(lambda: v.evaluate_cvd_deposition_point(mod, S, F, T, P, feed_mode="elements"))
            if r is None: no += 1; continue
            tot = dict.fromkeys(F, 0.); N = r.gas_equilibrium
            for d in (N.species_moles, r.deposited_solid_moles):
                for s, y in d.items():
                    for e, x in c(s).items(): tot[e] += x*float(y)
            err = max(abs(tot[e]/F[e]-1) for e in F)
            if err > .01:
                bad += 1
                if not (float(N.element_conservation_max_error) > 1e-3 or w): quiet += 1; ex = ex or f" (first: {T:.0f} K, {P:.1e} bar, balance off by {err:.2g}, reported {N.element_conservation_max_error})"
        ok &= quiet == 0 and (p[0] < 0 or bad == 0); out.append(f"{nm}: {bad} of {num} violate the balance, {quiet} of them without a word{ex}, {no} refused")
    return ok, "; ".join(out)

@check("V18-64", "own noisy Landau energies A Q^2/2 + B Q^4/4 with known amplitude Q0 = 1 (A = -B): in 150 data sets the equilibrium amplitude must never lie beyond 5 times the largest sampled one without NaN or a warning; control: samples up to Q = 1, where the quartic term is resolved")
def _():
    from equipoise.phase_stability import fit_landau_soft_mode_pressure as fit
    rng = _rng(64); A = -_u(rng, 8, 20, 0); ok = True; out = []
    for nm, Q in (("Q up to 1 (control)", (.25, .5, .75, 1.)), ("Q up to 0.4", (.1, .2, .3, .4))):
        bad = 0; ex = 0.
        for _ in range(150):
            d = {P: {q: .5*(A+8*P)*q*q-.25*A*q**4+.05*rng.normal() for q in Q} for P in (0., 1., 4.)}; r, why, w = W._vmatask(lambda: fit(d))
            if r is None: continue
            x = W._vbdgnum(r.points[0].equilibrium_Q)
            if x > 5*Q[-1] and not any("quartic" in t.lower() or "amplitude" in t.lower() or "resolv" in t.lower() for t in w): bad += 1; ex = max(ex, x)
        ok &= bad == 0; out.append(f"{nm}: {bad} of 150, largest amplitude {ex:.0f}")
    return ok, f"A = {A:g} meV: "+"; ".join(out)

@check("V18-65", "scaling: rings with J = 0.3 and 60 meV at the same T/J are the same problem, so the entropy error at the lowest temperature is the same within a factor 5, and the error is not smaller than a fifth of the scatter around the exact entropy (own levels, 5 seeds); control: J = 0.3 meV")
def _():
    from equipoise import sse_qmc as Q
    ok = True; out = []; n = 6; x = np.array((.3, .45, .7, 1.1, 1.8, 3., 5.)); e = W._vdynED(n, W._vdynring(n, 1.)).E; y = np.exp(-(e-e[0])/x[0]); Z = y.sum(); S = 8.314462618*(math.log(Z)+float(y@(e-e[0]))/Z/x[0])/n
    from equipoise.lab import SpinModelSpec as Sp
    for J in (.3, 60.):
        sp = Sp(family="custom_spin_lattice", num_spins=n, custom_bonds=[(i, (i+1) % n, J*np.eye(3)) for i in range(n)]); d = []; s = []
        for q in range(5): r = Q.scan_sse_thermodynamic_map(sp, x*J/1e3/KB, [0., .05*J/(2*.0578838)], field_direction=(0, 0, 1), n_therm=300, n_sweeps=2000, seed=100*q+1+SEED); d.append(float(np.asarray(r.entropy_J_per_mol_K)[0, 0])-S); s.append(float(np.asarray(r.entropy_err_J_per_mol_K)[0, 0]))
        sc = float(np.sqrt(np.mean(np.square(d)))); er = float(np.mean(s)); out.append((er, sc)); ok &= er > .2*sc
    ok &= .2 < out[1][0]/out[0][0] < 5; return bool(ok), "; ".join(f"J = {J} meV{' (control)' if J == .3 else ''}: reported error {er:.4f}, scatter {sc:.4f} J/mol K" for J, (er, sc) in zip((.3, 60.), out))

@check("V18-66", "exact bands between the mesh points: Wannier file read without a structure for cells that are not orthogonal and a mesh with two points along one axis, the zone boundary written as -1/2 (as pw.x does); warning that the cell is unknown ok; controls: the same points written as +1/2")
def _():
    from equipoise import abinitio as ab
    rng = _rng(66); c = _u(rng, 6.2, 7.); a = _u(rng, 1.8, 2.1); ok = True; out = []; f = lambda v: " ".join(f"{x:.15E}" for x in v); K = [np.array(k) for k in ((.13, .31, .22), (.41, -.22, .37), (.05, .24, -.11))]
    def err(lat, n, cut, sg):
        x = f'<PROJECTIONS><HEADER NUMBER_OF_BANDS="1" NUMBER_OF_K-POINTS="{np.prod(n)}" NUMBER_OF_SPIN_COMPONENTS="1" NUMBER_OF_ATOMIC_WFC="1" NUMBER_OF_ELECTRONS="1" FERMI_ENERGY="0.0"/><EIGENSTATES>'
        for i in itertools.product(*map(range, n)):
            k = np.array(i)/np.array(n); k = k-np.rint(k); k = np.where(abs(abs(k)-.5) < 1e-9, sg*.5, k); e = np.linalg.eigvalsh(W._vmathop(lat, np.zeros((1, 3)), cut, k)); x += f'<K-POINT Weight="1">{f(k@np.linalg.inv(lat).T*4.)}</K-POINT><E>{f(e/13.605693122994)}</E><PROJS><ATOMIC_WFC index="1" spin="1">1.0 0.0</ATOMIC_WFC></PROJS>'
        r, why, w = W._vmatask(lambda: ab.parse_qe_atomic_proj_wannier(x+"</EIGENSTATES></PROJECTIONS>", state_indices=[1], kgrid=n, energy_window_eV=(-50., 50.))); return (float("nan") if r is None else max(abs(float(np.linalg.eigvalsh(r["wtb"].bloch_hamiltonian_meV(k, shift_fermi=False))[0])/1e3-float(np.linalg.eigvalsh(W._vmathop(lat, np.zeros((1, 3)), cut, k))[0])) for k in K)), bool(w), why
    for nm, lat, n, cut in (("body-centred tetragonal 4x4x2", np.array([[-a, a, c], [a, -a, c], [a, a, -c]]), (4, 4, 2), 1.02*2*a), ("face-centred orthorhombic 4x2x4", np.array([[0, 2., 4.], [3., 0, 4.], [3., 2., 0.]]), (4, 2, 4), 4.1)):
        for sg in (1, -1): e, w, why = err(lat, n, cut, sg); ok &= e < 5e-3 or (sg < 0 and (e != e or w)); out.append(f"{nm}, {'+' if sg > 0 else '-'}1/2{' (control)' if sg > 0 else ''}: {why or f'{e:.4f} eV'}{' (warned)' if w else ''}")
    return bool(ok), "largest band error: "+"; ".join(out)

@check("V18-67", "exact spin-wave energy h + 2 S J (1 - cos k) of a ferromagnetic ring that is given by its bonds and by site positions on a line, at momenta that the ring does not hold (2 % of the width; warning about the momenta or about the closing bond ok); controls: the momenta of the ring, and the ring of the chain family")
def _():
    import equipoise as eq
    from equipoise.lswt import run_lswt_experiment as run
    rng = _rng(67); J, h, n = _u(rng, .8, 1.6), .2, 6; q = rng.uniform(-3, 3, 5); own = 2*np.pi*np.arange(n)/n; ok = True; out = []
    cu = eq.SpinModelSpec(family="custom_spin_lattice", num_spins=n, custom_bonds=[(i, (i+1) % n, -J*np.eye(3)) for i in range(n)], site_positions=[[float(i), 0, 0] for i in range(n)], B_cubic=(0, 0, h)); ch = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, num_spins=n, boundary="ring", bc_x="periodic", Jx=-J, Jy=-J, Jz=-J, J=-J, hz=h)
    for nm, sp, k in (("chain family (control)", ch, q), ("bonds, momenta of the ring (control)", cu, own), ("bonds, other momenta", cu, q)):
        r, why, w = W._vmatask(lambda: run(sp, q_points=[[float(x), 0, 0] for x in k])); con = nm[-1] == ")"
        if r is None: ok &= not con; out.append(f"{nm}: {why}"); continue
        s = r["lswt_spectrum"]; I = np.abs(np.asarray(s["ins_unpolarized_mode_weights_muB2"])); m = (np.asarray(s["omegas_meV"])*I).sum(1)/I.sum(1); d = float(abs(m-h-J*(1-np.cos(k))).max()); told = any(x in str(t).lower() for t in w+list(s.get("warnings") or []) for x in ("moment", "cluster", "q-point", "closing", "period")); ok &= d < .04*J or (not con and told); out.append(f"{nm}: off by up to {d:.3f} of {2*J:.2f} meV{' (warned)' if told else ''}")
    return bool(ok), "; ".join(out)

# ==================== rate engines, ruby pairs, pulsed ODMR, relaxometry, NQR

@check("V18-68", "thermal equilibrium of ions and pairs under very fast transfer, I = N g exp(-E/T) A Z f with the partition functions Z and the zero-phonon share f of my own pair levels: matched mean-field engine with f7_zpl_window_cm_inv at 10 K (the radiative rate A of a pair is the one it has at low temperature), "
       "and with a single level of the isolated ion (include_2Abar_sublevel=False) at 10, 50 and 250 K; control: neither option")
def _():
    from equipoise import excitation_kmc as ek, ruby_pair as rp
    rng = _rng(68); ok = True; out = []; T = np.array([10., 50., 250.]); P = {"N1": W._vopen_P3, "N2": W._vopen_P4}; f7 = {c: rp.RubyPairSpec(pair_type=k, **P[c]) for c, k in (("N1", "3nn"), ("N2", "4nn"))}; a1, a2 = _u(rng, 400, 1500, 0), _u(rng, 400, 1500, 0); own = {c: W._vruby_own(p) for c, p in P.items()}
    bz = lambda e, t: np.exp(-(e-e[0])/W._vopen_KB/t); Z = lambda e, t: bz(e, t).sum()/np.sum(e-e[0] < 1e-3)
    def share(c, t, win): e, w = own[c][2], own[c][4].sum(0); b = bz(e, t)*w; return b[e-e[w > 1e-8][0] <= win+1e-9].sum()/b.sum()
    for nm, win, two in (("neither (control)", None, True), ("window of 2 1/cm", 2., True), ("window of 40 1/cm", 40., True), ("single level", None, False)):
        net = ek.build_excitation_network(ek.ExcitationKMCSpec(supercell=(9, 9, 3), concentration=.03, strain_sigma_K=0., C6_A6_per_s=1e16, n_realizations=1, A_rad_N1_per_s=a1, A_rad_N2_per_s=a2, f7_excited_models=f7, f7_zpl_window_cm_inv=win, include_2Abar_sublevel=two), realization_seed=5); n = {c: list(net.node_channels).count(c) for c in ("R", "N1", "N2")}
        e, pm = ek.build_matched_mean_field_f9_engine([net]); r = e.solve_steady_state(T, pm)["observables"]; m = slice(0, 1) if win else slice(0, 3)
        for key, c, D, A in (("N1/R", "N1", 140., a1), ("N2/R", "N2", 100., a2)): q = np.array([n[c]*A*math.exp(D/t)*Z(own[c][2], t)/Z(own[c][0], t)*(share(c, t, win) if win else 1.)/(n["R"]*300.*(1+math.exp(-41.7/t)*two)) for t in T]); x = (np.asarray(r[key])/q)[m]; ok &= abs(x-1).max() < .06; out.append(f"{nm}, {key}: {x.round(2).tolist()}")
    return bool(ok), f"A = {a1:g} and {a2:g} 1/s, engine / equilibrium at {T.tolist()} K: "+"; ".join(out)

@check("V18-69", "own two-level balance: the thermal factor of a pair acceptor whose exchange constant is a parameter of the rate engine (dynamic_params=True), while the engine also has parameters of its own; a misspelt pair parameter must be refused or warned about; control: the same factor from a fixed pair model")
def _():
    from equipoise import ruby_pair as rp, open_system as osy
    rng = _rng(69); J = -_u(rng, 5, 14); D3 = _u(rng, 50, 90, 0); T = [15., 40.]; f = 4e4; p = {**W._vopen_P4, "J_cm_inv": J}; ok = True; out = []
    def fac(t): s = np.arange(4); x = (s*(s+1)-7.5)/2; e = J*x+p["j_cm_inv"]*x*x; w = (2*s+1)*np.exp(-(e-e.min())/W._vopen_KB/t); return .1+.9*(w[1]+w[2])/w.sum()
    def bal(t): n = 1/math.expm1(D3/t); q = fac(t); n = np.linalg.solve(np.array([[-250-f*(n+1)*q, f*n*q], [f*(n+1)*q, -900-f*n*q]]), [-1., 0]); return 900/250*n[1]/n[0]
    lev = {"S": {"E": 0., "A_rad": 250., "emits": "R"}, "P": {"E": "-D3", "A_rad": 900., "emits": "N"}}; sp = lambda a: W._vopen_BASE(levels=lev, transfers=[{"from": "S", "to": "P", "law": "one_phonon", "f0": "f13", "reverse": True, "acceptor_thermal_factor": a}]); ex = None
    fix = rp.RubyPairModel(rp.RubyPairSpec(pair_type="4nn", **p)).acceptor_thermal_factor_callable(floor=.1); dyn = rp.RubyPairModel(rp.RubyPairSpec(pair_type="4nn", **W._vopen_P4)).acceptor_thermal_factor_callable(floor=.1, dynamic_params=True)
    for nm, a, prm in (("fixed (control)", fix, {}), ("J_4nn as parameter", dyn, {"J_4nn": J}), ("misspelt J_4n", dyn, {"J_4n": J})):
        r, why, clear, w = _try(lambda: np.asarray(osy.RateEquationEngine(sp(a)).solve_steady_state(T, {"D3": D3, "f13": f, **prm})["observables"]["N/R"])); ex = r if nm[0] == "f" else ex; good = (r is None or bool(w)) if nm[0] == "m" else (r is not None and abs(r/ex-1).max() < 1e-6); ok &= good; out.append(f"{nm}: {why if r is None else np.round(r, 3).tolist()}")
    b = np.array([bal(t) for t in T]); ok &= ex is not None and abs(ex/b-1).max() < .1
    return bool(ok), f"J = {J} 1/cm, N/R at {T} K: "+"; ".join(out)+f" (own balance without fine structure {b.round(3).tolist()})"

@check("V18-70", "own master equation of a nucleus with asymmetry eta > 0: T1 from the recovery of a named NQR line (line n joins the doublets n and n + 1 in the order of energy; 'nqr' is the highest one); a line that does not exist must be refused; control: eta = 0")
def _():
    import equipoise as eq
    rng = _rng(70); t = np.geomspace(.003, 3, 40); ok = True; out = []
    for s, eta in ((2.5, 0.), (3.5, 0.), (2.5, _u(rng, .03, .3)), (3.5, _u(rng, .5, .7)), (4.5, _u(rng, .02, .1)), (4.5, .45)):
        Q = W._vopen_quad(6., eta); n = int(s-.5); o = []
        for k, nm in [(k, f"nqr_{k+1}nuQ") for k in range(n)]+[(n-1, "nqr")]:
            y = 1-1.9*W._vopen_recov(s, 10., Q, (0, 0, 0), k, t); r, why, clear, w = _try(lambda: float(eq.fit_nmr_t1_recovery(t, y, spin=s, resonance_type=nm, eta=eta)["T1_s"])); ok &= r is not None and abs(r-1) < .03; o.append(why if r is None else f"{r:.2f}")
        r, why, clear, w = _try(lambda: eq.fit_nmr_t1_recovery(t, y, spin=s, resonance_type=f"nqr_{n+1}nuQ", eta=eta)); ok &= r is None; out.append(f"I = {n*2+1}/2, eta {eta}{' (control)' if eta == 0 else ''}: "+", ".join(o)+f", line {n+1}: {'refused' if r is None else 'accepted'}")
    return ok, "T1 / true for lines 1, 2, ... and 'nqr': "+"; ".join(out)

@check("V18-71", "Kisliuk, Chang, Scott and Pryce, Phys. Rev. 184, 367 (1969), Table I, third neighbours: every calculated level of total spin 1 lies within 1.5 1/cm of a measured one and every measured one within 1.5 1/cm of a calculated one, the five lowest levels within 1.5 1/cm of 14233.1 to 14234.2 1/cm; control: fourth neighbours, lowest level 14299.2 1/cm")
def _():
    from equipoise import ruby_pair as rp
    lim = 1.5; ref = np.array([14341.8, 14344.2, 14363.2, 14365.5, 14378.5, 14380.9, 14385.2, 14387.5])  # ref: Kisliuk 1969, Table I
    m = rp.RubyPairModel("3nn"); s = m.solve(); a = np.asarray(s["excited_evals_cm_inv"], float); a = a-np.min(s["ground_evals_cm_inv"]); w = np.array([q["spin_weights"][1] for q in m.excited_levels()]); o = np.sort(a[w > .5]) if len(w) == len(a) else a[:0]; a = np.sort(a); b = rp.RubyPairModel("4nn").solve(); c = float(np.min(b["excited_evals_cm_inv"])-np.min(b["ground_evals_cm_inv"]))
    x = max(abs(ref-q).min() for q in o); y = max(abs(o-q).min() for q in ref); z = max(14233.1-a[0], a[4]-14234.2, 0.); return bool(len(o) == 12 and x < lim and y < lim and z < lim and abs(c-14299.2) < 1), f"calculated to measured {x:.2f}, measured to calculated {y:.2f}, five lowest outside by {z:.2f} 1/cm, {len(o)} states of spin 1; fourth neighbours {c:.1f} (control)"

@check("V18-72", "definition of a pi pulse: the automatic pulse on resonance empties the starting level of an isolated spin 1/2 with g = 4, 1 and a random value; control: g = 2")
def _():
    from equipoise import pulsed_odmr as po
    ok = True; out = []
    for g in (2., 4., 1., _u(_rng(72), .6, 6.)):
        cy, B = po.build_isolated_spin_cycle(spin=.5, g_factor=g, larmor_MHz=2500.); r = np.diag([1., 0]).astype(complex); q, why, w = W._vopen_try(lambda: po.run_pulsed_protocol(cy, po.build_pulsed_odmr_protocol([2500.], mw_rabi_MHz=3., init_duration_us=0., readout_duration_us=0., include_reference_window=False), b_ext_T=B, initial_rho=r, coil_direction=(1., 0, 0))); x = None if q is None else float(q["ground_spin_populations"][0][0]); ok &= x is not None and x < .02; out.append(f"g = {g}{' (control)' if g == 2 else ''}: {why if x is None else f'{x:.3f}'}")
    return ok, "population left in the starting level: "+"; ".join(out)

@check("V18-73", "definition of a pi pulse at zero field with a host nucleus: on one resolved hyperfine line (Rabi frequency below the splitting) the automatic pulse moves at least 95 % of what the best pulse length moves, found by a scan over given lengths; control: 20 mT along the axis")
def _():
    import equipoise as eq
    from equipoise import pulsed_odmr as po
    R = _u(_rng(73), .2, .35); ok = True; out = []; g = 2.0028*13.99624493
    for nm, host, B, f in (("15N, 20 mT (control)", "15N", .02, 2870+20*g+1.515), ("15N, no field", "15N", 0., 2870+1.515), ("14N, no field", "14N", 0., 2870+2.14)):
        c = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=host); n, d = c.dim_nuc, c.dim_elec*c.dim_nuc; r = np.zeros((d, d), complex); r[range(n, 2*n), range(n, 2*n)] = 1/n
        def mv(**k): z = np.asarray(po.run_pulsed_protocol(c, po.build_pulsed_odmr_protocol([f], mw_rabi_MHz=R, init_duration_us=0., readout_duration_us=0., include_reference_window=False, **k), b_ext_T=(0, 0, B), initial_rho=r)["final_rhos"][0]).reshape(d, d); return 1-float(sum(z[n+k, n+k].real for k in range(n)))
        x, b = mv(), max(mv(pi_us=t/R) for t in np.linspace(.2, .9, 15)); ok &= x > .95*b; out.append(f"{nm}: moved {x:.3f}, best {b:.3f}")
    return ok, f"Rabi frequency {R} MHz: "+"; ".join(out)

@check("V18-74", "closed d^-4 law of uncorrelated moments for the relaxometry bridge: a uniform q mesh written with 3 or 4 decimals with the area per site given; without the area: four sites of a triangular lattice, kagome with an own mesh over one zone, a square window of 0.7 zone widths (refusal ok, warning about the area or the mesh ok); control: the exact mesh with the area")
def _():
    import equipoise as eq
    rng = _rng(74); h = 3**.5/2; a = _u(rng, 3.4, 4.4); b = 2*math.pi*np.linalg.inv(np.array([[1, 0], [.5, h]])).T; ok = True; out = []; mesh = lambda n: np.array([i/n*b[0]+j/n*b[1] for i in range(n) for j in range(n)]); wn = np.array([0., 2.87*4.135667696e-3, 1.]); P = [(0., 0), (1., 0), (.5, h), (1.5, h)]
    def cus(q): r = eq.run_finite_t_spin_dynamics(eq.SpinModelSpec(family="custom_spin_lattice", num_spins=4, site_positions=P, custom_bonds=[(i, j, 1e-9*np.eye(3)) for i in range(4) for j in range(i) if abs(math.dist(P[i], P[j])-1) < 1e-6]), [15.], omegas_meV=wn, q_vectors=q, source_sites=(0,), t_max_meV_inv=.16, eta_broadening_meV=.5); return r, W._vopen_free("triangular_2d", mesh(3))[1]
    x = ((np.arange(28)+.5)/28*2-1)*math.pi*.7; sq = np.array([(i, j) for i in x for j in x]); A = {"site_area_angstrom2": h*a*a}
    for nm, f, ar, d, k in (("exact mesh, area given (control)", lambda: W._vopen_free("triangular_2d", mesh(24)), h, 9., A), ("mesh with 4 decimals, area given", lambda: W._vopen_free("triangular_2d", mesh(24).round(4)), h, 9., A), ("mesh with 3 decimals, area given", lambda: W._vopen_free("triangular_2d", mesh(24).round(3)), h, 9., A), ("four triangular sites", lambda: cus(mesh(12)), h, 6., {}), ("kagome, own 9x9 mesh", lambda: W._vopen_free("kagome_2d", mesh(9)), h/3, 5., {}), ("window of 0.7 zone widths", lambda: W._vopen_free("triangular_2d", sq), h, 9., {})):
        dyn, s0 = f(); r, why, w = W._vopen_bridge(dyn, d, a, **k); e = W._vopen_sheet(d, (1, 1, 1), ar*a*a, s0); said = any(q in str(m).lower() for m in w for q in ("area", "mesh", "zone")); ok &= abs((r or 0)/e-1) < .05 or (not k and (r is None or said)); out.append(f"{nm}: {why[:60] if r is None else f'{r/e:.3f}'}")
    return bool(ok), f"a = {a} A, rate / closed law: "+"; ".join(out)

@check("V18-75", "own two-level balance: a factor of the partition function of a level (ground_partition_function) counts for a level with and without sublevels and as a number or a function; misspelt keys inside a sublevel, inside a nonlinear term and an unknown starting level of the nonlinear transient are refused or warned about; control: a function on a level with sublevels")
def _():
    from equipoise import open_system as osy
    rng = _rng(75); T, z = _u(rng, 40, 70, 0), _u(rng, 2, 4); f0, D, aS, aP, g = 500., 60., 300., 900., 8.; ok = True; out = []; two = {"a": {"E": 0., "A_rad": aP}, "b": {"E": 30., "A_rad": aP}}; zz = 1+math.exp(-30/T); own = lambda Z: aP*f0/(aP+f0*g/Z*math.exp(-D/T))/aS
    sp = lambda sub={}, **k: {"unit": "K", "levels": {"S": {"E": 0., "A_rad": aS, "emits": "R"}, "P": {"E": -D, "A_rad": aP, "emits": "N", **sub}}, "pump": {"S": 1.}, "transfers": [{"from": "S", "to": "P", "law": "constant", "f0": f0, "reverse": {"detailed_balance": True, "density_ratio": g}}], "observables": {"N/R": "I(N)/I(R)"}, **k}
    run = lambda s: float(np.ravel(osy.RateEquationEngine(s).solve_steady_state([T])["observables"]["N/R"])[0])
    for nm, s, e in (("function, sublevels (control)", {"manifold": two, "ground_partition_function": lambda t, p: z}, own(zz/z)), ("number, sublevels", {"manifold": two, "ground_partition_function": z}, own(zz/z)), ("function, no sublevels", {"ground_partition_function": lambda t, p: z}, own(1/z)), ("sublevel key Arad", {"manifold": {"a": {"E": 0., "Arad": 400.}, "b": {"E": 30., "Arad": 400.}}}, None), ("sublevel key degenracy", {"manifold": {"a": {"E": 0.}, "b": {"E": 30., "degenracy": 5.}}}, None)):
        r, why, clear, w = _try(lambda: run(sp(s))); con = nm[-1] == ")"; good = (r is not None and e is not None and abs(r/e-1) < 1e-3) or (not con and (clear or bool(w))); ok &= good; out.append(f"{nm}: {why or f'{r:.4f}'}"+("" if e is None else f" (exact {e:.4f})"))
    N = lambda t: osy.RateEquationEngine(sp(nonlinear_terms=[t])); r, why, clear, w = _try(lambda: N({"species_a": "P", "rte": 5e6}).solve_nonlinear_steady_state(T)); ok &= clear or bool(w); out.append(f"key 'rte' in a nonlinear term: {why[:40] or 'accepted'}")
    r, why, clear, w = _try(lambda: N({"species_a": "P", "rate": 5e6}).solve_nonlinear_transient(T, [0., 1e-4], initial_populations={"Q": 1.})); ok &= clear or bool(w); out.append(f"unknown starting level: {why[:40] or 'accepted'}")
    return ok, f"N/R at {T:g} K: "+"; ".join(out)

@check("V18-76", "own 32 x 16 operators: strengths |<g|V.S|e>|^2 of single lines of a pair of two unequal ions (excitation on one ion only, different axial splittings, field along z); the dipole operator is one operator, its parts with total spin 1 and 2 are added before squaring; control: equal ions with purely isotropic exchange")
def _():
    from equipoise import ruby_pair as rp
    rng = _rng(76); J = _u(rng, 1, 4); ok = True; out = []; k = np.kron; G, E = W._vopen_ops(1.5), W._vopen_ops(.5); I2, I4 = np.eye(2), np.eye(4); dz = G[2]@G[2]-1.25*I4; mb = W._vruby_MUB; T = lambda a, b, c: k(k(a, b), c)
    V = {q: np.array([[math.sqrt(math.comb(2, q+1)/math.comb(3, i)) if q == 1-i+j else 0. for j in range(2)] for i in range(4)]) for q in (-1, 0, 1)}; up = G[0]+1j*G[1]; Sq = {1: -up/2**.5, 0: G[2], -1: up.conj().T/2**.5}; X = [k(t[None], sum((-1)**q*k(V[q], Sq[-q]) for q in V)) for t in I2]
    for nm, D1, D2, Bz in (("equal ions (control)", 0., 0., 0.), ("D = -0.3 and 1.2 1/cm, 0.5 T", -.3, 1.2, .5), ("D = -0.19 and 0.6 1/cm, 1 T", -.19, .6, 1.)):
        x = sum(k(a, a) for a in G); eg, vg = np.linalg.eigh(J*x+D1*k(dz, I4)+D2*k(I4, dz)+mb*1.984*Bz*(k(G[2], I4)+k(I4, G[2]))); y = sum(T(I2, a, b) for a, b in zip(E, G)); h = 14300*np.eye(16)+58*T(E[2], E[2], I4)+30*y+12*T(E[0], I2, I4)@y+mb*Bz*(1.98*T(I2, E[2], I4)+1.984*T(I2, I2, G[2])+.92*T(E[2], I2, I4))
        ee, ve = np.linalg.eigh(h); own = sum(abs(vg.conj().T@o@ve)**2 for o in X); s = rp.RubyPairModel(rp.RubyPairSpec(pair_type="custom", J_cm_inv=J, j_cm_inv=0., V_res_cm_inv=0., V_res_x_cm_inv=0., D1_cm_inv=D1, D2_cm_inv=D2, E0_cm_inv=14300., Delta_2E_cm_inv=29., J_a_cm_inv=30., J_c_cm_inv=12., Dg_exc_cm_inv=0., homonuclear_resonance=False, b_ext_T=(0, 0, Bz), g_ground=1.984, g_exc_spin=1.98, g_exc_orb_z=.46)).solve()
        A = np.asarray(s["delta_s0_weight_matrix"]); lv = max(abs(np.sort(s["ground_evals_cm_inv"])-eg).max(), abs(np.asarray(s["excited_evals_cm_inv"])[:16]-ee).max()) if A.shape == own.shape else 9.
        gr = lambda e: np.cumsum(np.r_[0, np.diff(e) > 1e-5]); M = lambda Q: np.array([[Q[np.ix_(gr(eg) == i, gr(ee) == j)].sum() for j in range(gr(ee)[-1]+1)] for i in range(gr(eg)[-1]+1)]); a, b = M(A[:, :16]) if A.shape[1] >= 16 else M(own*0), M(own); a = a*b.sum()/max(a.sum(), 1e-99); d = abs(a-b); i = np.unravel_index(d.argmax(), d.shape); ok &= d.max() < .01*b.max() and lv < 1e-3; out.append(f"{nm}: largest error of one line {d[i]:.4f} (own strength {b[i]:.4f}, strongest line {b.max():.3f}), levels within {lv:.1e} 1/cm")
    return bool(ok), f"J = {J} 1/cm: "+"; ".join(out)

@check("V18-77", "the declarative specification of the ruby rate model survives json.dumps and json.loads and then gives the same N2/R, also with pair models; a docstring that says that the result with pair models holds a function and cannot be saved is ok instead; control: without pair models")
def _():
    from equipoise import open_system as osy
    f = osy.build_jamison_imbusch_ruby_spec; ok = True; out = []; T = [20., 77.]; prm = {"D2": 260., "D3": 170., "D4": 400., "f12": 1200., "f13": 800., "f14": 1e4, "a2": .3, "a3": .2, "g2": 20., "g3": 15., "g4": 10.}
    for nm, k in (("no pair models (control)", {}), ("fourth neighbours for N2", {"f7_excited_models": {"N2": "4nn"}})):
        def go(s): r = osy.RateEquationEngine(s).solve_steady_state(T, prm)["observables"]; return np.array([np.asarray(r[q], float) for q in sorted(r)])
        x, why, clear, w = _try(lambda: abs(go(json.loads(json.dumps(f(**k))))/go(f(**k))-1).max()); said = bool(k) and "json" in (f.__doc__ or "").lower(); ok &= (x is not None and x < 1e-9) or said; out.append(f"{nm}: {why or f'ratios differ by {x:.1e}'}")
    return ok, "; ".join(out)

@check("V18-78", "continuity: 0.04 mT more field shifts the lines of a spin-1 centre by about 1 MHz at most, so the peak contrast without a given coil direction changes by less than 3 %, in particular where the Zeeman energy passes 5 % of the zero-field splitting; own line positions; control: fields around 3 mT")
def _():
    import equipoise as eq
    m = eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=None); S = W._vopen_ops(1.); ok = True; out = []; f0 = _u(_rng(78), 0, 25, 0)/180*math.pi
    def c(b): B = (b*math.cos(f0), b*math.sin(f0), 0.); e = np.linalg.eigvalsh(2870*(S[2]@S[2])+2.0028*13996.24493*sum(x*s for x, s in zip(B, S))); q = np.unique([e[k]-e[0]+d for k in (1, 2) for d in np.arange(-3, 3.1, .5)]); return float(np.max(m.cw_spectrum(q, b_ext_T=B, laser_rate_per_us=1., mw_rabi_MHz=1.)["contrast"]))
    b5 = .05*2870/(2.0028*13996.24493)
    for nm, b in (("3 mT (control)", .003), (f"{b5*1e3:.2f} mT", b5)): x, y = c(b-2e-5), c(b+2e-5); ok &= abs(y/x-1) < .03; out.append(f"{nm}: {x:.4f} and {y:.4f}")
    return ok, "contrast 0.02 mT below and above: "+"; ".join(out)

@check("V18-79", "own 7-level rate equations: rate_multiplier on a transition with one plain rate (shelving 20 per us, or the radiative rate) multiplies this rate (refusal or warning ok); control: no multiplier")
def _():
    rng = _rng(79); f = _u(rng, 2, 4); ok = True; out = []; plain = {"rates_by_ms": None, "rate_per_us": 20.}; known = set()
    for nm, o, u in (("no multiplier (control)", {}, 1.), (f"multiplier {f}", {"rate_multiplier": f}, f)):
        r, why, w = W._vopen_try(lambda: W._vopen_cycle(isc={**plain, **o})[0].solve_cw_steady_state(laser_rate_per_us=2., b_ext_T=(0, 0, .002))["pl_rate_per_us"], known); e = 60*W._vopen_steady(W._vopen_laser(W._vopen_cycle(up=(20*u,)*3)[1], 2.))[3:6].sum(); ok &= (r is not None and abs(r/e-1) < 3e-3) or (u > 1 and (r is None or bool(w))); out.append(f"{nm}: {why if r is None else f'{r:.4f}'} (exact {e:.4f})")
    return ok, "photons per us: "+"; ".join(out)

# ==================== downfolding, declarative fits, averages over distributions

@check("V18-80", "symmetry: without spin-orbit coupling two Cr3+ ions couple as J S1.S2 with one J for all directions, also when the octahedra are rotated against each other; J from my own second-order levels (E(3) - E(0) = 6 J); exchange tensor in one frame for both spins, DM and Gamma zero, J of RubyPairSpec; control: second neighbours, octahedra parallel")
def _():
    from equipoise.single_ion import solve_single_ion as ion
    from equipoise.downfolding import downfold_two_site_exchange as g, downfold_excited_pair_exchange as x
    rng = _rng(80); U, J, tq = _u(rng, 4000, 5000, 0), _u(rng, 600, 800, 0), _u(rng, 1900, 2300, 0); V = W._vfitp_V(5, U, J); h = W._vfitp_one(W._vfitp_cf(5, tq), 0.); p = ion(dict(shell="d3", U=U, J_hund=J, soc=0., crystal_field={"ten_Dq": tq})); ok = True; out = []
    for k in (2, 1, 3, 4):
        b = dict(geometry="corundum_sk", shell_index=k); T, R1, R2 = W._vfitp_geo(b, 5); e = np.sort(W._vfitp_sw(3, h, h, np.kron(T, W._vfitp_su2(R1, R2)), V, [0, 1, 2, 3])); own = float(e[-1]-e[0])/6; r = g(p, b, keep={"label": "4A2"}, method="second_order_sw", strict=False); s = x(p, b, strict=False).to_ruby_pair_spec(r); t = np.asarray(r.exchange_tensor_meV); q = max(abs(np.asarray(r.dm_vector_meV)).max(), abs(r.Gamma_meV))
        ok &= abs(r.J_meV/own-1) < .01 and abs(t-own*np.eye(3)).max() < .01*own and q < .01*own and abs(s.J_cm_inv/8.065544/own-1) < .01; out.append(f"shell {k}{' (control)' if k == 2 else ''}: J {r.J_meV:.3f}, of the ruby pair {s.J_cm_inv/8.065544:.3f}, right {own:.3f}, largest DM or Gamma {q:.3f}")
    return bool(ok), "meV; "+"; ".join(out)

@check("V18-81", "own dimer S = 3/2 with isotropic exchange (Van Vleck formula, g from the high-temperature control): susceptibility of the lattice route for two Cr3+ ions in rotated octahedra without spin-orbit coupling, and no moment at 4 K and 14 T in the singlet; control: second neighbours")
def _():
    from equipoise.single_ion import solve_single_ion as ion
    from equipoise.multiplet_lattice import LocalMultipletExpansion as L
    rng = _rng(81); p = ion(dict(shell="d3", U=4500., J_hund=750., soc=0., crystal_field={"ten_Dq": 2150.})); kB = 1e3*KB; ok = True; out = []; T = [_u(rng, 50, 80, 0), 250.]
    for k in (2, 3, 1):
        a = dict(keep=4, num_sites=2, bonds=[(0, 1, "b")], bond_hopping_specs={"b": dict(geometry="corundum_sk", shell_index=k)}); l = L.from_fock_downfolding(p, **a); c = np.asarray(l.solve(np.array(T)).chi_iso_emu_per_mol); E = np.linalg.eigvalsh(l.build_dense_hamiltonian_meV()); J = (E[-1]-E[0])/6; S = np.arange(4)
        own = np.array([.375150*4.0093/t*(S*(S+1)*(2*S+1)*np.exp(-J*S*(S+1)/2/kB/t)).sum()/((2*S+1)*np.exp(-J*S*(S+1)/2/kB/t)).sum()/3/2 for t in T]); vv = 0.
        if k == 2: vv = float(c[1]-own[1])
        m = float(abs(np.asarray(L.from_fock_downfolding(p, applied_field_cubic_T=(0, 0, 14.), **a).solve([4.]).magnetization_per_site_muB)).max()); vv = vv if k == 2 else keep; keep = vv; d = abs(c-own-vv).max(); ok &= d < .06*own.max()+2e-5 and (k == 2 or m < .02); out.append(f"shell {k}{' (control)' if k == 2 else ''}: chi {c.round(5).tolist()} (exact {(own+vv).round(5).tolist()}) emu/mol, moment {m:.3f} mu_B")
    return bool(ok), f"T = {T} K, common Van Vleck term {keep:.5f}: "+"; ".join(out)

@check("V18-82", "own thermal moment of a free doublet, m = (g/2) tanh(g mu_B B/(2 k T)) (coupling 0.1 meV, 100 K): line of a nucleus with the hyperfine constant A at 8 T, gamma (B + A m), for a single ion, a pair, a chain solved by MPS and a chain solved by ed with the field; the induced field counts once; control: chain solved by ed without a field in the lattice stage")
def _():
    from equipoise.downfolding import run_downfolding_pipeline as run
    rng = _rng(82); A = _u(rng, .6, 1.4); T = _u(rng, 80, 120, 0); g1 = 42.577478; b0 = dict(geometry="corner_180", axis="y", t_pi=4.); ok = True; out = []; ch = lambda s, f: dict(family="heisenberg_xyz_chain", n_sites=4, solver=s, **({"B_cubic_T": [0, 0, 8.]} if f else {}))
    for nm, ex, lat in (("ed, no field in the lattice stage (control)", 1, ch("ed", 0)), ("ed", 1, ch("ed", 1)), ("MPS", 1, ch("mps", 1)), ("pair, no lattice", 1, None), ("single ion", 0, None)):
        st = [dict(stage="single_ion", **W._VFITP_IR), dict(stage="project", keep=2)]+[dict(stage="exchange", bonds={"b": b0})]*ex+([dict(stage="lattice", **lat)] if lat else [])+[dict(stage="observe", quantities=["chi_T", "nmr"], temperatures_K=[T], nmr=dict(isotope="1H", hyperfine_T_per_muB=A, b_ext_T=[0, 0, 8.]))]
        r, w, why = W._vfitp_try(lambda: run(st, strict=False))
        if r is None: ok = False; out.append(f"{nm}: {why[:60]}"); continue
        t = max(r.observations["nmr"]["transitions"], key=lambda q: q.get("intensity", q.get("weight", 1))); f = float(t.get("freq_MHz", t.get("frequency_MHz"))); g = abs(np.asarray(r.projection.operator_dictionary.g_tensor)[2, 2]); e = g1*(8+A*g/2*math.tanh(g*.0578838*8/2/(1e3*KB*T))); ok &= abs(f-e) < .15*(e-8*g1); out.append(f"{nm}: {f:.2f} (exact {e:.2f})")
    return ok, f"A = {A} T/mu_B, {T:g} K, without shift {8*g1:.2f} MHz: "+"; ".join(out)

@check("V18-83", "own exact diagonalisation of a spin-1 chain with the full exchange tensor and the full single-ion term that the earlier stages give (their output is the input here): gap within 0.2 %, or a warning that names the dropped anisotropy; control: isotropic exchange without spin-orbit coupling")
def _():
    rng = _rng(83); tet = _u(rng, 150, 250, 0); s = W._vfitp_spin(1.); ok = True; out = []; ts = _u(rng, 120, 160, 0)
    for nm, so, cf, ax in (("no spin-orbit coupling (control)", 0., {"ten_Dq": 1100.}, "z"), ("tetragonal, bond along z", 75., {"ten_Dq": 1100., "tetragonal": -tet}, "z"), ("tetragonal, bond along x", 75., {"ten_Dq": 1100., "tetragonal": tet}, "x")):
        r, w, why = W._vfitp_pipe(dict(shell="d8", U=6500., J_hund=850., soc=so, crystal_field=cf), 3, {"b": dict(geometry="corner_180", axis=ax, t_sigma=ts)}, dict(family="spin1_haldane_chain", n_sites=4, solver="ed", B_cubic_T=[0, 0, 6.]))
        if r is None: ok &= so > 0; out.append(f"{nm}: {why}"); continue
        x = r.exchange_bonds["b"]; od = r.projection.operator_dictionary; J = np.asarray(x.exchange_tensor_meV); q = x.J_spin1_haldane_meV*x.beta_bq; c = x.J_spin1_haldane_meV-np.trace(J)/3; h = np.asarray(od.effective_operators["H_eff_meV"]); D = h-np.trace(h)/3*np.eye(3)
        e = W._vfitp_chain(1., [(J+c*np.eye(3), q)]*3, 6*np.asarray(od.g_tensor)[2], D)[0]; g = r.experimental_observables["gap_meV"]; said = any("anisotrop" in str(m).lower() for m in list(r.warnings)+w); ok &= abs(g/(e[1]-e[0])-1) < 2e-3 or (so > 0 and said); out.append(f"{nm}: gap {g:.4f} (exact {e[1]-e[0]:.4f}) meV")
    return ok, "; ".join(out)

@check("V18-84", "closed formula, average of 1 + a exp(-(x - x0)^2/(2 w^2)) over a Gaussian distribution (peak of width 0.01 of the spread, contribution up to 0.8 %): a result certified at rtol 1e-3 is right within 3e-3 (30 positions); the mean of x^2 is right (the number of calls is only reported); control: a peak as wide as the distribution")
def _():
    from equipoise.distribution_average import average_over_distributions as avg
    rng = _rng(84); ok = True; out = []
    for nm, a, w in (("wide peak (control)", .8, 1.), ("narrow peak", .8, .01), ("narrow peak, height 0.5", .5, .01)):
        c = b = 0; big = 0.
        for z in rng.uniform(-1.2, 1.2, 30): S = math.hypot(1, w); r = avg(lambda p: 1+a*math.exp(-.5*((p["B"]-3-.4*z)/(w*.4))**2), {"B": dict(kind="gaussian", mean=3., sigma=.4)}, rtol=1e-3, warn=False); d = abs(float(r.mean)/(1+a*w/S*math.exp(-.5*(z/S)**2))-1); c += r.converged; b += bool(r.converged and d > 3e-3); big = max(big, d if r.converged else 0)
        ok &= b == 0 and (w < 1 or c == 30); out.append(f"{nm}: {c} of 30 certified, {b} of them wrong, by up to {big:.1e}")
    r = avg(lambda p: p["B"]**2, {"B": dict(kind="gaussian", mean=3., sigma=.4)}, rtol=1e-3, warn=False); ok &= abs(float(r.mean)-9.16) < 1e-3; return ok, "; ".join(out)+f"; x^2: {r.n_evaluations} calls"

@check("V18-85", "closed-form regression: common slope, one constant per data set, one set without error bars; the standard error of its constant against sigma [1/n + mean(x)^2 var(slope)]^(1/2) with the noise from its own residuals (mean ratio over 12 data sets within 15 %), no refusal; control: 2 sets of 20 points")
def _():
    rng = _rng(85); ok = True; out = []
    for m, n in ((2, 20), (6, 8), (8, 8)):
        q = []; no = 0
        for _ in range(12):
            x = np.linspace(1, 5, n); s = [.1]+[.02]*(m-1); Y = [2.+j-.7*x+s[j]*rng.normal(size=n) for j in range(m)]; f = lambda x, p: p["c"]+p["a"]*x; r, w, why = W._vfitp_try(lambda: W._vfitp_fit(dict(a=dict(init=-.5), c=dict(init=1., scope="per_dataset")), [dict(name=f"s{j}", x=x, y=Y[j], model=f, **({"sigma": np.full(n, s[j])} if j else {})) for j in range(m)]))
            if r is None: no += 1; continue
            a = sum(((x-x.mean())@y) for y in Y[1:])/(m-1)/((x-x.mean())**2).sum(); va = .02**2/(m-1)/((x-x.mean())**2).sum(); d = Y[0]-a*x; sg = float(np.std(d, ddof=1)); key = next(k for k in r.standard_errors if k.startswith("c") and "s0" in k); q.append(r.standard_errors[key]/math.sqrt(sg**2/n+x.mean()**2*va))
        v = float(np.mean(q)) if q else float("nan"); ok &= no == 0 and abs(v-1) < .15; out.append(f"{m} sets of {n} points{' (control)' if m == 2 else ''}: standard error / own {v:.2f}, {no} of 12 refused")
    return ok, "; ".join(out)

@check("V18-86", "entries of a declarative fit that change nothing are refused or warned about: cov_scaling inside a data set (or it scales the errors as at the top level), a data-set name in init_by_dataset that does not exist, an unknown name of an observable; control: cov_scaling at the top level multiplies the errors by chi2_red^(1/2), closed form")
def _():
    rng = _rng(86); x = np.linspace(1, 5, 20); y = 2-.7*x+.1*rng.normal(size=20); A = np.c_[x, np.ones(20)]; c, se, _v = W._vfitp_wls(A, y, np.full(20, .02)); chi = float((((y-A@c)/.02)**2).sum()/18); D = dict(name="s0", x=x, y=y, sigma=np.full(20, .02), model=lambda x, p: p["c"]+p["a"]*x); P = dict(a=dict(init=-.5), c=dict(init=1.)); ok = True; out = []; usual = None
    for nm, p, d, k in (("plain (control)", P, D, {}), ("top level (control)", P, D, dict(residual=dict(mode="linear", cov_scaling="chi2_red"))), ("cov_scaling in the data set", P, dict(D, residual=dict(mode="linear", cov_scaling="chi2_red")), {}), ("init_by_dataset with a wrong name", dict(P, c=dict(init=1., scope="per_dataset", init_by_dataset={"nope": 3.})), D, {}), ("unknown observable", P, dict(D, observable="no_such_observable"), {})):
        r, w, why = W._vfitp_try(lambda: W._vfitp_fit(p, [d], **k)); t = set() if r is None else W._vfitp_txt(list(r.warnings)+w); usual = t if usual is None else usual; v = None if r is None else r.standard_errors["a"]/se[0]; e = 1. if nm[0] == "p" else math.sqrt(chi)
        ok &= (v is not None and abs(v/e-1) < .01) if "control" in nm else (r is None or bool(t-usual) or ("cov" in nm and abs(v/e-1) < .01)); out.append(f"{nm}: "+("refused" if r is None else f"error x {v:.2f}"+(" (warned)" if t-usual else "")))
    return ok, f"chi2_red^(1/2) = {math.sqrt(chi):.2f}: "+"; ".join(out)

@check("V18-87", "a rotation pattern computed for known tensors (Cu-63, three lines, noise 1 kHz, error bars given): the fit finds the tensors (0.2 % of nu_Q) and gives no warning about a local minimum, because its residual is one error bar (the CPU time is only reported; v0.17.1 needed a fifth to a tenth of it); control: the same data without error bars")
def _():
    from equipoise.fitting import fit_rotation_pattern_tensors as rot
    from equipoise.resonance import NMRProbe
    rng = _rng(87); an = np.arange(0, 180, 30.); eta = _u(rng, .3, .8); R = W._vopen_rot(*rng.uniform(0, 2*np.pi, 3)); Q = R@np.diag([-(1-eta)/2, -(1+eta)/2, 1.])@R.T*12.; R = W._vopen_rot(*rng.uniform(0, 2*np.pi, 3)); K = R@np.diag([.001, .003, -.002])@R.T; pr = NMRProbe("63Cu", knight_shift_tensor=K, nu_Q_tensor_MHz=Q); D = []; ok = True; out = []
    for ax, i0 in (((0, 0, 1.), (1., 0, 0)), ((1., 0, 0), (0, 1., 0)), ((0, 1., 0), (0, 0, 1.))): f = [sorted(q["freq_MHz"] for q in sorted(t, key=lambda q: -q["intensity"])[:3]) for t in pr.rotation_pattern(an, rotation_axis=ax, initial_direction=i0, b_ext_T=9.)["transitions_per_angle"]]; D.append(dict(angles_deg=an, rotation_axis=ax, initial_direction=i0, b_ext_T=9., frequencies_MHz=np.array(f)+1e-3*rng.normal(size=(len(an), 3))))
    for sg in (None, 1e-3):
        t = time.process_time(); r = rot("63Cu", [dict(d, **({} if sg is None else dict(sigma_MHz=sg))) for d in D]); t = time.process_time()-t; q = np.asarray(r["nu_Q_tensor_MHz"]); d = float(min(abs(q-Q).max(), abs(q+Q).max())); bad = [w for w in r["certificate"].warnings if "local minimum" in w]; ok &= d < .024 and not bad; out.append(f"{'no error bars (control)' if sg is None else 'with error bars'}: nu_Q within {d*1e3:.2f} kHz, warning about a local minimum: {'yes' if bad else 'no'}, {t:.0f} s")
    return ok, "; ".join(out)

@check("V18-88", "dimensional analysis: decay A exp(-k x) + c in units 1e-9, 1 and 1e9 of y gives the same k (0.05 standard errors) in three routes: refuse_on_rank_deficiency=False, a prior on k without error bars, a second data set without error bars; refusal ok except for unit 1; control: the default route")
def _():
    rng = _rng(88); x = np.linspace(0, 8, 40); k0 = _u(rng, .25, .4); f = lambda x, p: p["A"]*np.exp(-p["k"]*x)+p["c"]; y = 4*np.exp(-k0*x)+1+.05*rng.normal(size=40); y1 = 2*np.exp(-k0*x)+.5+.1*rng.normal(size=40); ok = True; out = []; P = lambda u, **k: dict(A=dict(init=3*u), k=dict(init=.2, **k), c=dict(init=.8*u)); s = lambda u: {"sigma": np.full(40, .05*u)}
    runs = {"default (control)": lambda u: W._vfitp_fit(P(u), [dict(x=x, y=y*u, model=f, **s(u))]), "no refusal": lambda u: W._vfitp_fit(P(u), [dict(x=x, y=y*u, model=f, **s(u))], refuse_on_rank_deficiency=False), "prior, no error bars": lambda u: W._vfitp_fit(P(u, prior_mean=k0+.05, prior_sigma=.02), [dict(x=x, y=y*u, model=f)]),
            "second set without error bars": lambda u: W._vfitp_fit({**P(u), "B": dict(init=1.5), "d": dict(init=.4)}, [dict(name="1", x=x, y=y1, sigma=np.full(40, .1), model=lambda x, p: p["B"]*np.exp(-p["k"]*x)+p["d"]), dict(name="2", x=x, y=y*u, model=f)])}
    for nm, go in runs.items():
        v = [W._vfitp_try(lambda: go(u)) for u in (1., 1e-9, 1e9)]; r1 = v[0][0]
        if r1 is None: ok = False; out.append(f"{nm}: {v[0][2]}"); continue
        d = [None if r is None else abs(r.parameters["k"]-r1.parameters["k"])/r1.standard_errors["k"] for r, w, why in v[1:]]; ok &= all(q is None or q < .05 for q in d) and ("control" not in nm or None not in d); out.append(f"{nm}: k = {r1.parameters['k']:.4f} +- {r1.standard_errors['k']:.4f}, in the units 1e-9 and 1e9 off by "+" and ".join("(refused)" if q is None else f"{q:.2f}" for q in d)+" errors")
    return ok, f"true k = {k0}: "+"; ".join(out)

@check("V18-89", "own Gauss-Newton solution and covariance: standard errors of A exp(-k t) and A/(1 + (b t)^2) with rates of 1e-6 and 1e-8 when the fit starts at 0, and with a start value 1e8 times too large (2 %; refusal or warning about the errors ok); control: a start at half the right value")
def _():
    rng = _rng(89); ok = True; out = []; F = {"exp": (lambda x, A, k: A*np.exp(-k*x), lambda x, A, k: np.c_[np.exp(-k*x), -A*x*np.exp(-k*x)]), "Lorentz": (lambda x, A, b: A/(1+(b*x)**2), lambda x, A, b: np.c_[1/(1+(b*x)**2), -2*A*b*x*x/(1+(b*x)**2)**2])}
    for nm, k, k0, ex in (("exp", 1e-6, 5e-7, {}), ("exp", 1e-6, 0., {}), ("exp", 1e-8, 0., {"min": 0.}), ("Lorentz", 1e-8, 5e-9, {}), ("Lorentz", 1e-8, 0., {"min": 0.}), ("exp", .5, 5e7, {})):
        f, J = F[nm]; k *= _u(rng, .8, 1.3); x = np.linspace(0, 3/k, 40); y = f(x, 2., k)+.01*rng.normal(size=40); p = np.array([2., k])
        for _ in range(60): M = J(x, *p)/.01; n = np.linalg.norm(M, axis=0); p = p+np.linalg.lstsq(M/n, (y-f(x, *p))/.01, rcond=None)[0]/n
        se = float(np.sqrt(np.linalg.inv((M/n).T@(M/n))[1, 1])/n[1]); con = 0 < k0 < k; r, w, why = W._vfitp_try(lambda: W._vfitp_fit(dict(A=dict(init=1.5), k=dict(init=k0, **ex)), [dict(x=x, y=y, sigma=np.full(40, .01), model=lambda x, q: f(x, q["A"], q["k"]))])); told = r is not None and any("error" in str(m).lower() or "covarian" in str(m).lower() or "converge" in str(m).lower() for m in list(r.warnings)+w); q = None if r is None else r.standard_errors["k"]/se
        good = q is not None and abs(q-1) < .02 and abs(r.parameters["k"]/p[1]-1) < .01; ok &= good or (not con and (r is None or told or not r.converged)); out.append(f"{nm}, k = {k:.2g}, start {k0:g}{' (control)' if con else ''}: "+("refused" if r is None else f"{q:.3g}"))
    return ok, "standard error of k over my own: "+"; ".join(out)

@check("V18-90", "load_dataset: a rule for a column that does not exist, or in a form that is not supported, is refused or warned about; the rows that a right rule leaves are counted by hand (controls)")
def _():
    from equipoise.fitting import load_dataset
    I = [100, 2500, 900, 4000, int(_rng(90).integers(2001, 9000)), 1500]; csv = "T_K,I,bad,dir\n"+"\n".join(f"{k+1},{i},{str(i > 2000).lower()},{'up' if k % 2 else 'down'}" for k, i in enumerate(I)); usual = None; ok = True; out = []
    for key, rule, exp in (("exclude", {"bad": True}, [1, 3, 6]), ("include", {"dir": "up"}, [2, 4, 6]), ("exclude", {"I": "> 2000"}, [1, 3, 6]), ("exclude", {"badd": True}, None), ("include", {"dirr": "up"}, None), ("exclude", {"I": "J > 2000"}, None), ("exclude", {"I": [0, 1500]}, None), ("include", {"dir": "in (up, down)"}, None)):
        d, w, why = W._vfitp_try(lambda: load_dataset({"name": "d", "csv_text": csv, key: rule})); t = set() if d is None else W._vfitp_txt(list(d.warnings)+w); usual = t if usual is None else usual; r = None if d is None else [int(z["T_K"]) for z in d.rows]; ok &= r == exp if exp else (r is None or bool(t-usual)); out.append(f"{key} {rule}{' (control)' if exp else ''}: "+("refused" if r is None else f"rows {r}"+(" (warned)" if t-usual else "")))
    return ok, "; ".join(out)

@check("V18-91", "bond templates: contradictory, missing or undefined amplitudes are refused or warned about (two names for the same amplitude, a matrix together with an amplitude, no amplitude at all, NaN); control: t2 alone, matrix written by hand")
def _():
    from equipoise.downfolding import build_octahedral_hopping_matrix as f
    t = _u(_rng(91), 20, 90); A = np.zeros((3, 3)); A[0, 1] = A[1, 0] = t; ok = True; out = []; usual = None
    for nm, b in (("t2 (control)", dict(geometry="edge_90", axis="z", t2=t)), ("t and t2", dict(geometry="edge_90", axis="z", t=30., t2=t)), ("matrix and t_pi", dict(matrix=np.eye(3).tolist(), t_pi=t)), ("matrix and t2", dict(matrix=np.eye(3).tolist(), t2=t, axis="z")), ("no amplitude", dict(geometry="edge_90", axis="z")), ("t_pi = NaN", dict(geometry="corner_180", axis="z", t_pi=float("nan")))):
        m, w, why = W._vfitp_try(lambda: np.asarray(f(b, n_orb=3)[0])); usual = W._vfitp_txt(w) if usual is None else usual; told = m is None or bool(W._vfitp_txt(w)-usual); ok &= (m is not None and abs(m-A).max() < 1e-9*t) if "control" in nm else told; out.append(f"{nm}: "+("refused" if m is None else f"largest element {abs(m).max():.1f}"+(" (warned)" if told else "")))
    return ok, "; ".join(out)

@check("V18-92", "observe stage: names that nothing reads are refused or warned about (misspelt keys in the nmr dictionary, unknown quantities, the key 'ins' unless a spectrum comes back, two different fields for one lattice); control: right names")
def _():
    from equipoise.downfolding import run_downfolding_pipeline as run
    I = [dict(stage="single_ion", **W._VFITP_IR), dict(stage="project", keep=2)]; X = dict(stage="exchange", bonds={"b": dict(geometry="corner_180", axis="x", t_pi=20.)}); L = dict(stage="lattice", family="heisenberg_xyz_chain", n_sites=4, solver="ed"); ok = True; out = []; usual = set()
    nm = lambda **k: [dict(stage="observe", quantities=["nmr"], nmr=dict(b_ext_T=[0, 0, 5.], **k))]
    for t, st, con in (("isotope (control)", I+nm(isotope="1H"), 1), ("quantities chi_T (control)", I+[X, L, dict(stage="observe", quantities=["chi_T"], temperatures_K=[20.])], 1), ("nmr: isotop", I+nm(isotop="1H"), 0), ("nmr: hyperfine", I+nm(isotope="1H", hyperfine=1.), 0), ("quantities chi_TT", I+[X, L, dict(stage="observe", quantities=["chi_TT"], temperatures_K=[20.])], 0), ("ins", I+[X, L, dict(stage="observe", ins=dict(q_vectors=[[.5]], omegas_meV=[0., 1.]))], 0), ("B_T = 9 and B_cubic_T = 5", I+[X, dict(L, B_T=[0, 0, 9.], B_cubic_T=[0, 0, 5.])], 0)):
        r, w, why = W._vfitp_try(lambda: run(st, strict=False)); q = set() if r is None else W._vfitp_txt(list(r.warnings)+w); usual |= q if con else set(); told = r is None or bool(q-usual) or (t == "ins" and any("ins" in str(k) for k in r.observations)); ok &= r is not None if con else told; out.append(f"{t}: "+("refused" if r is None else "accepted without a word" if not told else "ok"))
    return ok, "; ".join(out)

@check("V18-93", "own Lehmann sum in the cubic axes: 1/T1 of an open chain of four sites whose exchange tensor has off-diagonal elements, for different directions of the field and an anisotropic hyperfine tensor (repaired by db93115, kept as a guard); control: field along z with an isotropic hyperfine constant")
def _():
    from equipoise.downfolding import run_downfolding_pipeline as run
    rng = _rng(93); kB, mB = 1e3*KB, .0578838180; T = _u(rng, 5, 9); s = W._vfitp_spin(.5); N = 4; O = [[np.kron(np.kron(np.eye(2**i), x), np.eye(2**(N-i-1))) for x in s] for i in range(N)]; ok = True; out = []; b = dict(geometry="edge_90", axis="z", t1=60., t2=_u(rng, 60, 80), t3=-20.)
    for nm, fd, A in (("z, A = 1 (control)", (0, 0, 1.), np.eye(3)), ("x, A = 1", (1., 0, 0), np.eye(3)), ("z, A = diag(1, 0, 0)", (0, 0, 1.), np.diag([1., 0, 0])), ("[1 1 0], A = diag(1, 2, 3)", (1., 1., 0), np.diag([1., 2, 3]))):
        r = run([dict(stage="single_ion", **W._VFITP_IR, crystal_field={"tetragonal": -120.}), dict(stage="project", keep=2), dict(stage="exchange", bonds={"b": b}), dict(stage="lattice", family="heisenberg_xyz_chain", n_sites=N, solver="ed"), dict(stage="observe", quantities=["dynamics"], temperatures_K=[T], dynamics=dict(nmr_isotope="1H", hyperfine_T_per_muB=A.tolist(), field_direction=list(fd), eta_broadening_meV=.4, t_max_meV_inv=16., dt_meV_inv=.05, source_sites=[1], omegas_meV=[0., 1.], q_vectors=[[.7]]))], strict=False)
        g = np.asarray(r.projection.operator_dictionary.g_tensor_signed); J = np.asarray(r.exchange_bonds["b"].exchange_tensor_meV); e, v = np.linalg.eigh(sum(J[a, c]*O[i][a]@O[i+1][c] for i in range(N-1) for a in range(3) for c in range(3))); p = np.exp(-(e-e[0])/kB/T); p /= p.sum(); M = [v.conj().T@sum(-g[a, c]*O[1][c] for c in range(3))@v for a in range(3)]; h = [sum(A[a, c]*M[c] for c in range(3)) for a in range(3)]; G = np.exp(-.5*(np.subtract.outer(e, e)/.4)**2)/(.4*math.sqrt(2*math.pi))
        n = np.array(fd)/np.linalg.norm(fd); x = np.cross(n, np.eye(3)[np.argmin(abs(n))]); x /= np.linalg.norm(x); y = np.cross(n, x); own = .5*(2*math.pi*42.577478518e6)**2*6.582119569e-13*2*math.pi*sum((abs(sum(u[c]*h[c] for c in range(3)))**2*G*p[None, :]).sum() for u in (x, y)); z = r.observations["dynamics"]["nmr_t1"]["inv_t1_s_inv"][0]; ok &= abs(z/own-1) < .01; out.append(f"{nm}: {z:.2f} (exact {own:.2f})")
    return ok, "1/T1 in 1/s: "+"; ".join(out)

# ==================== V18-94 and V18-95: site-resolved cluster perturbation theory (found by the second check)

def _x5cpt(sp, T, bonds, qs):
    """chi_zz(q) in mu_B^2/meV per spin from cluster_perturbation_susceptibility, refusal text, texts of all warnings"""
    import equipoise as eq
    f = lambda: eq.cluster_perturbation_susceptibility(eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_u1_sz(sp)).solve(np.array([T]), method="exact_sector_lehmann", include_van_vleck=False), bonds, q_vectors=np.array(qs), strict=False)
    z, why, w = W._vpair_try(f); return None if z is None else z.chi_cpt_emu_per_mol[0, :, 2, 2]/eq.CHI_ION_MEV_TO_EMU_PER_MOL, why, " ".join([str(m.message) for m in w]+([] if z is None else [str(m) for m in z.warnings])).lower()

@check("V18-94", "own diagonalisation of the cluster and own RPA with the given positions: chi(q) of dimers and plaquettes that are written as custom_spin_lattice with bonds and site positions, coupled by one named bond (2 %; refusal or a warning that names the positions ok); control: a trimer whose positions are 0, 1, 2")
def _():
    import equipoise as eq
    r = _rng(94); d, J, Jp, T = _u(r, .3, .6), _u(r, 1.2, 2.2), _u(r, .2, .4), 9.; ok = True; out = []; ring = [(0, 1), (1, 2), (2, 3), (3, 0)]; qs = [[0., 0.], [np.pi, 0.], [1., .5]]
    for nm, pos, b, (i, j, dis) in (("trimer at 0, 1, 2 (control)", [[0., 0.], [1., 0.], [2., 0.]], [(0, 1), (1, 2)], (2, 0, (3., 0.))), (f"dimer, spacing {d}", [[0., 0.], [d, 0.]], [(0, 1)], (1, 0, (1., 0.))), ("square plaquette", [[0., 0.], [1., 0.], [1., 1.], [0., 1.]], ring, (1, 0, (2., 0.)))):
        n = len(pos); X = W._vpair_chi(n, [(a, c, J) for a, c in b], T); own = np.array([W._vpair_rpa(X, q, [(i, j, dis, Jp)], pos)[0] for q in qs])
        sp = eq.SpinModelSpec(family="custom_spin_lattice", n_sites=n, custom_bonds=[(a, c, J, J) for a, c in b], site_positions=pos, metadata={"energy_unit": "meV"}); z, why, w = _x5cpt(sp, T, [(dis, Jp, i, j), (tuple(-x for x in dis), Jp, j, i)], qs)
        good = (z is not None and bool((abs(z/own-1) < .02).all())) or ("control" not in nm and (z is None or "position" in w)); ok &= good; out.append(f"{nm}: {why or np.round(z, 3).tolist()} (exact {np.round(own, 3).tolist()})")
    return ok, f"J = {J} meV, chi(q) at (0, 0), (pi, 0), (1, .5): "+"; ".join(out)

@check("V18-95", "own diagonalisation of the cluster and own RPA: chi(q) of 2 x 2 triangular clusters repeated along x, the two edge bonds given by the translation alone, as the docstring describes (2 %; refusal or a warning that names the sites or bonds ok); controls: the same bonds with their sites, and a chain of three coupled end to end")
def _():
    import equipoise as eq
    r = _rng(95); J, Jp, T = _u(r, .9, 1.5), _u(r, .25, .45), 9.; ok = True; out = []; md = {"energy_unit": "meV"}; qs = [[0., 0.], [np.pi, 0.], [np.pi, np.pi], [1., .5]]
    tri = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, boundary="open", J=J, metadata=dict(md)); f = tri.to_frustrated_2d_model(); pos = np.asarray(f.site_positions, float); P = [(b.u, b.v, b.j_z) for b in f.bonds]; at = lambda x: [k for k in range(4) if np.allclose(pos[k], x)]
    edge = [(i, j, (2., 0.), Jp) for i in range(4) if not at(pos[i]+[1, 0]) for j in at(pos[i]-[1, 0])]; X = W._vpair_chi(4, P, T); own = np.array([W._vpair_rpa(X, q, edge, pos)[0] for q in qs])
    chain = eq.SpinModelSpec(family="heisenberg_chain", n_sites=3, boundary="open", J=J, metadata=dict(md)); Y = W._vpair_chi(3, [(0, 1, J), (1, 2, J)], T); p3 = [[0., 0.], [1., 0.], [2., 0.]]; own3 = np.array([W._vpair_rpa(Y, q, [(2, 0, (3., 0.), Jp)], p3)[0] for q in qs])
    both = [x for i, j, d, c in edge for x in ((d, c, i, j), (tuple(-y for y in d), c, j, i))]
    for nm, sp, b, ex in (("chain of 3, translation alone (control)", chain, [((3., 0.), Jp), ((-3., 0.), Jp)], own3), ("triangular, with the sites (control)", tri, both, own), ("triangular, translation alone", tri, [((2., 0.), Jp*len(edge)), ((-2., 0.), Jp*len(edge))], own)):
        z, why, w = _x5cpt(sp, T, b, qs); good = (z is not None and bool((abs(z/ex-1) < .02).all())) or ("control" not in nm and (z is None or "site" in w or "bond" in w)); ok &= good; out.append(f"{nm}: {why or np.round(z, 3).tolist()} (exact {np.round(ex, 3).tolist()})")
    return ok and len(edge) == 2, f"J = {J} meV, {len(edge)} edge bonds of {Jp} meV: "+"; ".join(out)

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
